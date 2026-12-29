"""Numerical and graph replay coverage for the SAIL FA3 QSA overload."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.qwen_sparse_attn_backend import (
    SailQwenSparseAttnBackend,
)
from sglang.srt.layers.attention.attention_registry import create_qsa_backend
from sglang.srt.layers.attention.qsa.mqa import (
    tilelang_qsa_mqa_decode,
    torch_qsa_mqa_decode,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


class TestSailQSADecode(CustomTestCase):
    def test_four_head_tilelang_decode_graph(self):
        # Small integral operands make the four-head sum exactly representable.
        torch.manual_seed(42)
        q = torch.randint(-3, 4, (2, 4, 128), device="cuda").to(torch.bfloat16)
        k = torch.randint(-3, 4, (4, 16, 1, 128), device="cuda").to(q.dtype)
        pages = torch.tensor([[1, 0], [3, 2]], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([17, 29], device="cuda", dtype=torch.int32)

        def decode():
            return tilelang_qsa_mqa_decode(q, k, pages, lengths, 32, 1.0)

        def check(output):
            expected = torch_qsa_mqa_decode(q, k, pages, lengths, 32, 1.0)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            eager = decode()
        torch.cuda.current_stream().wait_stream(stream)
        check(eager)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = decode()
        graph.replay()
        check(output)
        lengths.copy_(torch.tensor([32, 7], device="cuda", dtype=torch.int32))
        graph.replay()
        check(output)


class TestSailQSAKernel(CustomTestCase):
    def setUp(self):
        torch.manual_seed(43)
        self.k = torch.randn(32, 1, 256, device="cuda", dtype=torch.bfloat16)
        self.v = torch.randn_like(self.k)
        self.table = torch.randperm(32, device="cuda", dtype=torch.int32).view(4, 8)
        self.layer = SimpleNamespace(
            layer_id=0, tp_q_head_num=6, head_dim=256, scaling=1 / 16
        )
        with envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.override(True):
            self.backend = create_qsa_backend(None)
        self.assertIsInstance(self.backend, SailQwenSparseAttnBackend)
        self.assertIsNotNone(self.backend._sail_qsa)
        self.assertIsNotNone(
            self.backend._sail_qsa._fa3, "Requires QSA-enabled SAIL FA3"
        )
        self.backend.token_to_kv_pool = routed(
            SimpleNamespace(
                get_key_buffer=lambda _: self.k,
                get_value_buffer=lambda _: self.v,
                set_kv_buffer=self._store,
            )
        )

    def _store(self, layer, loc, k, v):
        self.k[loc] = k
        self.v[loc] = v

    def _check(self, output, q, selected_slots):
        expected = torch.zeros_like(q)
        for row, slots in enumerate(selected_slots):
            scores = q[row].float() @ self.k[slots, 0].float().T / 16
            expected[row] = scores.softmax(-1) @ self.v[slots, 0].float()
        torch.testing.assert_close(output, expected.flatten(1), atol=0.02, rtol=0.02)
        self.assertIsNotNone(self.backend._sail_qsa._fa3)

    def test_chunked_prefill_with_padding(self):
        # Two new rows after a cached prefix and one fresh request. The fourth
        # query is DP padding and must never become a page-table row.
        q = torch.randn(4, 6, 256, device="cuda", dtype=self.k.dtype)
        metadata = QwenSparseAttnMetadata(
            sequence_lengths=torch.tensor([4, 1], device="cuda", dtype=torch.int32),
            token_to_batch_idx=torch.tensor([0, 0, 1], device="cuda"),
            token_slot_table=self.table[:2],
            indexer_metadata=None,
        )
        self.backend.req_to_token_pool = SimpleNamespace(req_to_token=self.table)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.arange(2, device="cuda"),
            extend_seq_lens=torch.tensor([2, 1], device="cuda", dtype=torch.int32),
            extend_seq_lens_cpu=[2, 1],
            seq_lens_cpu=[4, 1],
            out_cache_loc=torch.cat([self.table[0, 2:4], self.table[1, :1]]).long(),
        )
        idx = torch.full((3, 2048), -1, device="cuda", dtype=torch.int32)
        idx[0, :2] = torch.tensor([0, 2], device="cuda")
        idx[1, :3] = torch.tensor([0, 1, 3], device="cuda")
        idx[2, 0] = 0
        k, v = torch.randn_like(self.k[:3]), torch.randn_like(self.v[:3])
        # Without prepared metadata the shared paged fallback must read the
        # same physical slots without trying to initialize the indexer.
        for prepared in (metadata, None):
            with self.subTest(has_metadata=prepared is not None):
                self.backend.forward_metadata = prepared
                out = self.backend.forward_extend(
                    q, k, v, self.layer, batch, topk_indices=idx
                )
                self.assertIs(self.backend.forward_metadata, prepared)
                self._check(
                    out,
                    q,
                    [
                        self.table[0, [0, 2]],
                        self.table[0, [0, 1, 3]],
                        self.table[1, :1],
                    ],
                )

    def test_verify_and_decode_graph(self):
        q = torch.randn(3, 6, 256, device="cuda", dtype=self.k.dtype)
        idx = torch.full((3, 2051), -1, device="cuda", dtype=torch.int32)
        idx[:, 0] = 0
        lengths = torch.arange(1, 4, device="cuda", dtype=torch.int32)
        req = torch.zeros(3, device="cuda", dtype=torch.int32)
        counts = torch.full((4,), -1, device="cuda", dtype=torch.int32)
        self.backend.forward_metadata = QwenSparseAttnMetadata(
            sequence_lengths=lengths,
            token_to_batch_idx=torch.arange(4, device="cuda"),
            token_slot_table=torch.zeros(3, 1, device="cuda", dtype=torch.int32),
            indexer_metadata=None,
            req_to_token=self.table,
            row_req_pool_indices=req,
            is_cuda_graph=True,
            topk_valid_counts=counts,
            fa2_cu_seqlens_q=torch.arange(5, device="cuda", dtype=torch.int32),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        out = self.backend.forward_extend(
            q, None, None, self.layer, batch, save_kv_cache=False, topk_indices=idx
        )
        self._check(out, q, [self.table[0, :1]] * 3)
        self.assertEqual(counts.tolist(), [1, 1, 1, -1])

        def decode():
            return self.backend.forward_decode(
                q, None, None, self.layer, None, save_kv_cache=False, topk_indices=idx
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                decode()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = decode()
        for ids in ([2, 1, 0], [1, 3, 2]):
            # Keep the captured allocation but remap the physical KV slots.
            self.table.copy_(self.table.roll(1, dims=1))
            req.copy_(torch.tensor(ids, device="cuda"))
            lengths.copy_(torch.tensor([8, 3, 1], device="cuda"))
            idx[0, 1] = 7
            idx[1, 1] = 2
            counts.fill_(-1)
            graph.replay()
            self.assertEqual(counts.tolist(), [2, 2, 1, -1])
            self._check(
                output,
                q,
                [
                    self.table[ids[0], [0, 7]],
                    self.table[ids[1], [0, 2]],
                    self.table[ids[2], :1],
                ],
            )


if __name__ == "__main__":
    unittest.main()

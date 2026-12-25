# SPDX-License-Identifier: Apache-2.0
"""1-GPU Sail/PPU device tests for native small-head FlashMLA sparse attention."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time={"sm89": 90, "sm80": 15}, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail(),
    "Requires Sail/PPU device",
)
class TestSailSmallHeadSparseMlaFallbackDevice(CustomTestCase):
    """Runs on both SM80 (OAM-810E) and SM89 (ZW-M890P) to validate pad-64 fallback."""

    def test_sm80_and_flag_off_fallback_with_non_divisor_heads_and_sink(self):
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        torch.manual_seed(29)
        batch, s_kv, topk, d_qk, d_v = 8, 512, 128, 576, 512
        scale = d_qk**-0.5
        kv = torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device="cuda") * 0.25
        page_table = torch.randint(
            0, s_kv, (batch, topk), dtype=torch.int32, device="cuda"
        )
        lengths = torch.full((batch,), topk, dtype=torch.int32, device="cuda")

        backend = SailDeepseekSparseAttnBackend.__new__(SailDeepseekSparseAttnBackend)
        backend.device_capability = (8, 0)
        backend.device_sm_major = 8
        backend.dsa_index_kpool = 1
        backend.flashmla_padding = 64
        backend.kimi_k31 = False
        backend.sparse_prefill_small_heads = False
        backend._sink_pad_cache = {}

        for num_heads in (1, 12):
            q = (
                torch.randn(
                    (batch, num_heads, d_qk), dtype=torch.bfloat16, device="cuda"
                )
                * 0.25
            )
            sink = torch.randn((num_heads,), dtype=torch.float32, device="cuda") * 0.2
            selected = kv[page_table.long(), 0]  # [B, topk, d_qk]
            logits = torch.einsum("bhd,bkd->bhk", q.float(), selected.float()) * scale

            probs_no_sink = torch.softmax(logits, dim=-1)
            ref_no_sink = torch.einsum(
                "bhk,bkd->bhd", probs_no_sink, selected[..., :d_v].float()
            ).to(torch.bfloat16)

            sink_logits = sink.view(1, num_heads, 1).expand(batch, num_heads, 1)
            probs_sink = torch.softmax(
                torch.cat([logits, sink_logits], dim=-1), dim=-1
            )[..., :topk]
            ref_sink = torch.einsum(
                "bhk,bkd->bhd", probs_sink, selected[..., :d_v].float()
            ).to(torch.bfloat16)

            out_no_sink = backend._forward_flashmla_sparse(
                q_all=q,
                kv_cache=kv,
                v_head_dim=d_v,
                page_table_1=page_table,
                sm_scale=scale,
                topk_length=lengths,
                attn_sink=None,
            )
            out_sink = backend._forward_flashmla_sparse(
                q_all=q,
                kv_cache=kv,
                v_head_dim=d_v,
                page_table_1=page_table,
                sm_scale=scale,
                topk_length=lengths,
                attn_sink=sink,
            )
            self.assertEqual(tuple(out_no_sink.shape), (batch, num_heads, d_v))
            self.assertEqual(tuple(out_sink.shape), (batch, num_heads, d_v))
            torch.testing.assert_close(out_no_sink, ref_no_sink, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_sink, ref_sink, rtol=2e-2, atol=2e-2)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_sail()
    and torch.cuda.get_device_capability() == (8, 9),
    "Requires Sail/PPU ZW-M890P (cc 8.9) device",
)
class TestSailSmallHeadSparseMlaDevice(CustomTestCase):
    """1-GPU Sail/PPU hardware accuracy and CUDA Graph tests."""

    def test_native_small_head_matches_padded_h64_across_heads_dims_topk(self):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_sparse_fwd,
        )

        torch.manual_seed(7)
        s_kv, d_v = 4096, 512

        for d_qk in (512, 576):
            kv = (
                torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device="cuda") * 0.25
            )
            scale = d_qk**-0.5
            for topk in (128, 2048):
                for num_heads in (1, 4, 8, 12, 16):
                    for batch in (1, 4, 16, 64):
                        q = (
                            torch.randn(
                                (batch, num_heads, d_qk),
                                dtype=torch.bfloat16,
                                device="cuda",
                            )
                            * 0.25
                        )
                        indices = torch.randint(
                            0, s_kv, (batch, 1, topk), dtype=torch.int32, device="cuda"
                        )
                        lengths = torch.randint(
                            64, topk + 1, (batch,), dtype=torch.int32, device="cuda"
                        )

                        q_pad = q.new_zeros((batch, 64, d_qk))
                        q_pad[:, :num_heads, :] = q
                        o_ref = flash_mla_sparse_fwd(
                            q=q_pad,
                            kv=kv,
                            indices=indices,
                            sm_scale=scale,
                            d_v=d_v,
                            topk_length=lengths,
                        )[0][:, :num_heads, :]

                        o_small = flash_mla_sparse_fwd(
                            q=q,
                            kv=kv,
                            indices=indices,
                            sm_scale=scale,
                            d_v=d_v,
                            topk_length=lengths,
                        )[0]

                        self.assertEqual(tuple(o_small.shape), (batch, num_heads, d_v))
                        self.assertTrue(o_small.is_contiguous())
                        torch.testing.assert_close(o_small, o_ref, rtol=1e-2, atol=2e-3)
                        cos = torch.nn.functional.cosine_similarity(
                            o_ref.float().flatten(),
                            o_small.float().flatten(),
                            dim=0,
                        ).item()
                        self.assertGreater(
                            cos,
                            0.9999,
                            f"d_qk={d_qk} topk={topk} H={num_heads} B={batch} cos={cos}",
                        )

                        # Downstream absorbed value BMM contract check:
                        # [H, B, 512] @ [H, 512, 128]
                        if d_qk == 576 and topk == 2048 and batch == 16:
                            w_vc = (
                                torch.randn(
                                    (num_heads, d_v, 128),
                                    dtype=torch.bfloat16,
                                    device="cuda",
                                )
                                * 0.1
                            )
                            bmm_ref = torch.bmm(o_ref.transpose(0, 1), w_vc)
                            bmm_small = torch.bmm(o_small.transpose(0, 1), w_vc)
                            torch.testing.assert_close(
                                bmm_small, bmm_ref, rtol=1e-2, atol=2e-3
                            )

    def test_native_small_head_with_attn_sink(self):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_sparse_fwd,
        )

        torch.manual_seed(11)
        batch, s_kv, topk, d_qk, d_v = 8, 2048, 1024, 576, 512
        kv = torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device="cuda") * 0.25
        indices = torch.randint(
            0, s_kv, (batch, 1, topk), dtype=torch.int32, device="cuda"
        )
        scale = d_qk**-0.5

        for num_heads in (4, 8, 16):
            q = (
                torch.randn(
                    (batch, num_heads, d_qk), dtype=torch.bfloat16, device="cuda"
                )
                * 0.25
            )
            sink = torch.randn((num_heads,), dtype=torch.float32, device="cuda")

            q_pad = q.new_zeros((batch, 64, d_qk))
            q_pad[:, :num_heads, :] = q
            sink_pad = sink.new_zeros((64,))
            sink_pad[:num_heads] = sink

            o_ref = flash_mla_sparse_fwd(
                q=q_pad,
                kv=kv,
                indices=indices,
                sm_scale=scale,
                d_v=d_v,
                attn_sink=sink_pad,
            )[0][:, :num_heads, :]
            o_small = flash_mla_sparse_fwd(
                q=q,
                kv=kv,
                indices=indices,
                sm_scale=scale,
                d_v=d_v,
                attn_sink=sink,
            )[0]
            torch.testing.assert_close(o_small, o_ref, rtol=1e-2, atol=2e-3)

    def test_native_small_head_cuda_graph_capture_and_mutated_replay(self):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_sparse_fwd,
        )

        torch.manual_seed(19)
        batch, num_heads, s_kv, topk, d_qk, d_v = 16, 8, 4096, 2048, 576, 512
        scale = d_qk**-0.5
        kv = torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device="cuda") * 0.25
        q_buf = torch.zeros(
            (batch, num_heads, d_qk), dtype=torch.bfloat16, device="cuda"
        )
        idx_buf = torch.zeros((batch, 1, topk), dtype=torch.int32, device="cuda")
        lengths_buf = torch.full((batch,), topk, dtype=torch.int32, device="cuda")
        sink = torch.randn((num_heads,), dtype=torch.float32, device="cuda")
        sink_pad = sink.new_zeros((64,))
        sink_pad[:num_heads] = sink

        cap_stream = torch.cuda.Stream()
        cap_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(cap_stream):
            flash_mla_sparse_fwd(
                q=q_buf,
                kv=kv,
                indices=idx_buf,
                sm_scale=scale,
                d_v=d_v,
                attn_sink=sink,
                topk_length=lengths_buf,
            )
        cap_stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            o_graph = flash_mla_sparse_fwd(
                q=q_buf,
                kv=kv,
                indices=idx_buf,
                sm_scale=scale,
                d_v=d_v,
                attn_sink=sink,
                topk_length=lengths_buf,
            )[0]

        for step in range(3):
            torch.manual_seed(100 + step)
            q_step = (
                torch.randn(
                    (batch, num_heads, d_qk), dtype=torch.bfloat16, device="cuda"
                )
                * 0.25
            )
            idx_step = torch.randint(
                0, s_kv, (batch, 1, topk), dtype=torch.int32, device="cuda"
            )
            q_buf.copy_(q_step)
            idx_buf.copy_(idx_step)
            torch.cuda.synchronize()

            with torch.cuda.stream(cap_stream):
                graph.replay()
            cap_stream.synchronize()

            q_pad = q_step.new_zeros((batch, 64, d_qk))
            q_pad[:, :num_heads, :] = q_step
            o_ref = flash_mla_sparse_fwd(
                q=q_pad,
                kv=kv,
                indices=idx_step,
                sm_scale=scale,
                d_v=d_v,
                attn_sink=sink_pad,
                topk_length=lengths_buf,
            )[0][:, :num_heads, :]
            torch.testing.assert_close(o_graph, o_ref, rtol=1e-2, atol=2e-3)

    def test_sail_dsa_backend_forward_flashmla_sparse_device_parity(self):
        from sglang.srt.hardware_backend.sail.attention.dsa_backend import (
            SailDeepseekSparseAttnBackend,
        )

        torch.manual_seed(41)
        s_kv, topk, d_qk, d_v = 2048, 512, 576, 512
        scale = d_qk**-0.5
        kv = torch.randn((s_kv, 1, d_qk), dtype=torch.bfloat16, device="cuda") * 0.25

        backend = SailDeepseekSparseAttnBackend.__new__(SailDeepseekSparseAttnBackend)
        backend.device_capability = torch.cuda.get_device_capability()
        backend.device_sm_major = backend.device_capability[0]
        backend.dsa_index_kpool = 1
        backend.flashmla_padding = 64
        backend.kimi_k31 = False
        backend.sparse_prefill_small_heads = False
        backend._sink_pad_cache = {}

        for num_heads in (4, 8, 12, 16):
            batch = 16
            q = (
                torch.randn(
                    (batch, num_heads, d_qk), dtype=torch.bfloat16, device="cuda"
                )
                * 0.25
            )
            page_table = torch.randint(
                0, s_kv, (batch, topk), dtype=torch.int32, device="cuda"
            )
            lengths = torch.randint(
                64, topk + 1, (batch,), dtype=torch.int32, device="cuda"
            )
            sink = torch.randn((num_heads,), dtype=torch.float32, device="cuda") * 0.2

            for attn_sink in (None, sink):
                with envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(False):
                    o_ref = backend._forward_flashmla_sparse(
                        q_all=q,
                        kv_cache=kv,
                        v_head_dim=d_v,
                        page_table_1=page_table,
                        sm_scale=scale,
                        topk_length=lengths,
                        attn_sink=attn_sink,
                    )
                with envs.SGLANG_OPT_SAIL_FLASHMLA_SMALL_HEADS.override(True):
                    o_opt = backend._forward_flashmla_sparse(
                        q_all=q,
                        kv_cache=kv,
                        v_head_dim=d_v,
                        page_table_1=page_table,
                        sm_scale=scale,
                        topk_length=lengths,
                        attn_sink=attn_sink,
                    )
                self.assertEqual(tuple(o_opt.shape), (batch, num_heads, d_v))
                torch.testing.assert_close(o_opt, o_ref, rtol=1e-2, atol=2e-3)


if __name__ == "__main__":
    unittest.main()

"""CPU checks for selecting and consuming SAIL QSA prefill logits."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention import sail_qsa
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import qsa_indexer as sail
from sglang.srt.layers.attention.qsa import glue, mqa, qsa_indexer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _indexer():
    config = SimpleNamespace(
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hidden_size=2560,
    )
    with (
        patch.object(glue, "is_sail", return_value=True),
        patch.object(qsa_indexer, "ReplicatedLinear", return_value=torch.nn.Identity()),
        patch.object(qsa_indexer, "GemmaRMSNorm", return_value=torch.nn.Identity()),
    ):
        return glue.build_qsa_indexer(
            config, layer_id=0, rotary_emb=SimpleNamespace(rotary_dim=64)
        )


class TestSailQSAIndexer(CustomTestCase):
    def test_decode_mqa_zero_pads_to_sail_mma_width(self):
        # TileLang rejects the eight-head CUDA layout on SAIL. The extra heads
        # must not contribute to the indexer's sum over heads.
        q = torch.ones(2, 4, 128, dtype=torch.bfloat16)
        k = torch.ones(2, 16, 1, 128, dtype=q.dtype)
        pages = torch.tensor([[0], [1]], dtype=torch.int32)
        lengths = torch.tensor([8, 12], dtype=torch.int32)

        def kernel(query, cache, table, lens, logits, scale):
            self.assertEqual(query.shape, (2, 1, 16, 128))
            logits.copy_(
                mqa.torch_qsa_mqa_decode(query[:, 0], cache, table, lens, 16, scale)
            )

        with (
            patch.object(mqa, "is_sail", return_value=True),
            patch.object(mqa, "is_hip", return_value=False),
            patch.object(mqa, "HAS_TILELANG", True),
            patch.object(mqa, "_decode_ctas_per_row", return_value=1),
            patch.object(
                mqa, "_tilelang_qsa_mqa_decode_kernel", return_value=kernel, create=True
            ),
        ):
            actual = mqa.tilelang_qsa_mqa_decode(q, k, pages, lengths, 16, 1.0)
        expected = mqa.torch_qsa_mqa_decode(q, k, pages, lengths, 16, 1.0)
        torch.testing.assert_close(actual, expected)

    def test_native_binding_uses_per_row_scales(self):
        q = torch.ones(3, 4, 128, dtype=torch.bfloat16)
        k = torch.ones(7, 1, 128, dtype=q.dtype)
        bounds = torch.zeros(3, dtype=torch.long)
        expected = torch.empty(3, 5)
        native = Mock(return_value=expected)

        def quantize(x):
            return x.to(torch.float8_e4m3fn), torch.ones(x.shape[0])

        with (
            patch.object(sail_qsa, "can_use_fp8_avg_mqa", return_value=True),
            patch.object(sail_qsa, "_resolve_fp8_avg_mqa_logits", return_value=native),
            patch.object(sail_qsa, "_quantize_rows", quantize),
        ):
            for capacity in (None, 0, -1, 1.5):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    sail_qsa.qsa_fp8_avg_mqa_prefill(q, k, bounds, bounds, capacity)
            result = sail_qsa.qsa_fp8_avg_mqa_prefill(q, k, bounds, bounds, 5)
        self.assertIs(result, expected)
        q8, (k8, scales), starts, ends = native.call_args.args
        self.assertEqual(q8.shape, (3, 4, 128))
        self.assertEqual(k8.shape, (7, 128))
        self.assertEqual(scales.shape, (7,))
        self.assertEqual(starts.dtype, torch.int32)
        self.assertEqual(ends.dtype, torch.int32)
        kwargs = native.call_args.kwargs
        self.assertEqual(kwargs["q_scale"].shape, (3,))
        self.assertEqual(kwargs["max_seqlen_k"], 5)
        self.assertEqual(kwargs["logits_dtype"], torch.float32)
        self.assertNotIn("clean_logits", kwargs)

    def test_resolver_requires_m890_and_compressed_api(self):
        def native():
            pass

        native.__doc__ = (
            "fp8_mqa_avg_logits(q, kv_s, ks, ke, max_seqlen_k, q_scale, logits_dtype)"
        )
        module = SimpleNamespace(fp8_mqa_avg_logits=native)
        resolve = sail_qsa._resolve_fp8_avg_mqa_logits.__wrapped__
        with (
            patch.dict(sys.modules, {"deep_gemm": module}),
            patch.object(sail_qsa, "current_arch") as arch,
            patch.object(sail_qsa, "is_sail_runtime", return_value=False) as platform,
        ):
            self.assertIsNone(resolve())
            platform.return_value = True
            arch.return_value.is_sm.return_value = False
            self.assertIsNone(resolve())
            arch.return_value.is_sm.return_value = True
            self.assertIs(resolve(), native)
            native.__doc__ += " clean_logits"
            self.assertIsNone(resolve())
            native.__doc__ = None
            self.assertIsNone(resolve())
            del module.fp8_mqa_avg_logits
            self.assertIsNone(resolve())

    def test_input_contract(self):
        def tensor(shape, dtype=torch.bfloat16):
            return SimpleNamespace(
                shape=shape, ndim=len(shape), dtype=dtype, device="cuda", is_cuda=True
            )

        with patch.object(sail_qsa, "_resolve_fp8_avg_mqa_logits", return_value=Mock()):
            for heads, dim, supported in (
                (4, 64, True),
                (4, 128, True),
                (8, 128, False),
                (4, 32, False),
                (4, 256, False),
            ):
                q, k = tensor((3, heads, dim)), tensor((10, 1, dim))
                self.assertEqual(sail_qsa.can_use_fp8_avg_mqa(q, k), supported)
            q, k = tensor((3, 4, 128)), tensor((10, 1, 128))
            for dtype in (torch.float16, torch.float8_e4m3fn):
                self.assertFalse(
                    sail_qsa.can_use_fp8_avg_mqa(q, tensor(k.shape, dtype))
                )
                self.assertFalse(
                    sail_qsa.can_use_fp8_avg_mqa(tensor(q.shape, dtype), k)
                )

    def test_packed_windows_and_chunk_budget(self):
        indexer = _indexer()
        self.assertIsInstance(indexer, sail.SailQSAIndexer)
        q = torch.ones(6, 4, 128, dtype=torch.bfloat16)
        k = torch.arange(14, dtype=torch.bfloat16)[:, None, None].expand(-1, 1, 128)
        starts = torch.tensor([0, 0, 0, 6, 6, 6], dtype=torch.int32)
        ends = torch.tensor([0, 1, 6, 6, 9, 14], dtype=torch.int32)
        positions = torch.tensor([0, 3, 23, 0, 11, 31])
        lengths = torch.tensor([24, 24, 24, 32, 32, 32], dtype=torch.int32)
        inputs = (q, k, starts, ends, positions, lengths)
        with envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(False):
            expected = indexer.select_prefill_tokens(*inputs)
            expected_blocks = indexer.select_prefill_tokens(
                *inputs, defer_expansion=True
            )

        def relative(query, keys, ks, ke, width):
            scores = mqa.torch_qsa_mqa_prefill(query, keys, ks, ke)
            padded = torch.full((query.shape[0], width + 37), float("nan"))
            for row, (lo, hi) in enumerate(zip(ks.tolist(), ke.tolist())):
                padded[row, : hi - lo] = scores[row, lo:hi]
            return padded[:, :width]

        with (
            envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(True),
            patch.object(sail, "can_use_fp8_avg_mqa", return_value=True),
            patch.object(
                sail, "qsa_fp8_avg_mqa_prefill", side_effect=relative
            ) as score,
            patch.object(
                qsa_indexer, "_qsa_prefill_row_chunk_size", return_value=2
            ) as chunk,
        ):
            actual = indexer.select_prefill_tokens(*inputs, max_row_keys=8)
            chunk.assert_called_once_with(6, 256, 4)
            self.assertEqual(score.call_count, 3)
            torch.testing.assert_close(actual, expected)
            blocks = indexer.select_prefill_tokens(*inputs, defer_expansion=True)
            torch.testing.assert_close(blocks, expected_blocks)

    def test_fallback_and_empty_keys(self):
        indexer = _indexer()
        q = torch.ones(2, 4, 128, dtype=torch.bfloat16)
        k = torch.ones(4, 1, 128, dtype=q.dtype)
        starts = torch.tensor([0, 1], dtype=torch.int32)
        ends = torch.tensor([1, 4], dtype=torch.int32)
        positions = torch.tensor([3, 11])
        lengths = positions + 1
        inputs = (q, k, starts, ends, positions, lengths)
        with (
            envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(False),
            patch.object(sail, "can_use_fp8_avg_mqa", side_effect=AssertionError),
        ):
            expected = indexer.select_prefill_tokens(*inputs)
        with (
            envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(True),
            patch.object(sail, "can_use_fp8_avg_mqa", return_value=False),
        ):
            torch.testing.assert_close(indexer.select_prefill_tokens(*inputs), expected)
            empty = indexer.select_prefill_tokens(
                q, k[:0], starts, starts, positions, lengths, defer_expansion=True
            )
            self.assertTrue((empty == -1).all())

    def test_unsupported_modes_keep_the_relative_scorer(self):
        class Query(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        indexer = _indexer()
        q = torch.ones(2, 4, 128, dtype=torch.bfloat16).as_subclass(Query)
        k = torch.ones(4, 1, 128, dtype=q.dtype)
        starts = torch.tensor([0, 1], dtype=torch.int32)
        ends = torch.tensor([1, 4], dtype=torch.int32)
        positions = torch.tensor([3, 11])
        # Give the second request increasing scores in local columns 0..2.
        logits = torch.tensor([[5.0, 99.0, 99.0], [1.0, 2.0, 3.0]])
        with (
            envs.SGLANG_SAIL_QSA_INDEXER_FP8_AVG_LOGITS.override(True),
            patch.object(sail, "can_use_fp8_avg_mqa", side_effect=AssertionError),
            patch.object(sail, "is_batch_invariant_mode_enabled") as invariant,
            patch.object(qsa_indexer, "HAS_TILELANG", True),
            patch.object(qsa_indexer, "qsa_mqa_prefill_relative", return_value=logits),
        ):
            for topk, deterministic in ((512, True), (2048, False)):
                indexer.block_topk = topk
                invariant.return_value = deterministic
                blocks = indexer.select_prefill_tokens(
                    q,
                    k,
                    starts,
                    ends,
                    positions,
                    positions + 1,
                    max_row_keys=3,
                    defer_expansion=True,
                )
                self.assertEqual(blocks.shape, (2, topk))
                self.assertEqual(blocks[0, :2].tolist(), [0, -1])
                self.assertEqual(blocks[1, :4].tolist(), [2, 1, 0, -1])


if __name__ == "__main__":
    unittest.main()

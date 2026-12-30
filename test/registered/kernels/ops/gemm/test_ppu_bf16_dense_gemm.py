"""Numerical tests for the PPU DeepGEMM BF16 dense GEMM used by unquantized layers.

Validates the routed kernel wrapper (`_ppu_bf16_dense_linear`) against the
acblas path on the shapes the 810E rollout exercises. Registered for the PPU
suite: the routing logic itself is covered by the CPU-side unit tests in
test/registered/unit/layers/quantization/test_ppu_bf16_dense_deepgemm.py.

Bulk precompilation is disabled for the whole fixture: the first call per
(N, K) pair would otherwise sweep every M in `_BUILTIN_M_LIST` (1..16384)
instead of compiling the tested shapes, which does not fit the suite budget.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.deep_gemm_wrapper.compile_utils as compile_utils
import sglang.srt.layers.quantization.unquant as unquant
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time={"sm89": 40, "sm80": 99.5}, suite="extra-test-1-gpu-ppu")

# (M, N, K): decode-sized, prefill-sized and the lm-head-like wide N.
_SHAPES = ((16, 8192, 4096), (2048, 8192, 4096), (256, 32768, 4096))


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_sail()
    and unquant.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM,
    "requires a PPU device with the DeepGEMM JIT enabled",
)
class TestPpuBf16DenseGemmNumerics(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self._saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, logged_hit=0, fallback=0, error=0)
        # `_maybe_compile_deep_gemm_one_type_all` starts a full precompile for
        # the first call of every (kernel_type, N, K, num_groups) key, sweeping
        # all 16384 Ms of `_BUILTIN_M_LIST`. compile_utils snapshots the env at
        # import time, so the cached flag is the thing to flip; the kernels for
        # the tested shapes still JIT-compile on demand.
        precompile = patch.object(
            compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False
        )
        precompile.start()
        self.addCleanup(precompile.stop)

    def tearDown(self):
        unquant._ppu_bf16_dense_stats().update(self._saved_stats)

    def test_bulk_precompile_stays_disabled(self):
        # Regression guard: re-enabling it here means a 16k-shape sweep per
        # (N, K) pair on a cold cache inside a 120s-registered test.
        self.assertFalse(compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE)

    def test_matches_acblas_within_bf16_tolerance(self):
        for m, n, k in _SHAPES:
            with self.subTest(m=m, n=n, k=k):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)

                actual = unquant._ppu_bf16_dense_linear(x, weight)
                reference = F.linear(x, weight)

                self.assertEqual(actual.shape, reference.shape)
                self.assertEqual(actual.dtype, torch.bfloat16)
                torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-1)
                # A kernel error would have silently served this shape from
                # acblas and made the comparison above vacuous.
                self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)

        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], len(_SHAPES))

    def test_leading_dims_are_preserved(self):
        m, n, k = 2, 1024, 4096
        x = torch.randn((3, m, k), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)

        actual = unquant._ppu_bf16_dense_linear(x, weight)

        self.assertEqual(actual.shape, (3, m, n))
        torch.testing.assert_close(actual, F.linear(x, weight), rtol=2e-2, atol=2e-1)

    def test_lm_head_opt_in_bf16_and_fp32_out_hit_deepgemm(self):
        import sglang.srt.layers.logits_processor as lp

        if unquant._PPU_BF16_DENSE_DEVICE_SM < 89:
            self.skipTest("the lm_head DeepGEMM route requires SM89+")
        n, k = 65536, 4096
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        x_default = torch.randn((8, k), device="cuda", dtype=torch.bfloat16)
        # Default OFF: returns None without hitting DeepGEMM.
        with lp.envs.SGLANG_SAIL_DEEPGEMM_LM_HEAD.override(False):
            self.assertIsNone(lp.sail_deepgemm_lm_head(x_default, weight))
            self.assertIsNone(
                lp.sail_deepgemm_lm_head(x_default, weight, fp32_out=True)
            )
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 0)

        with lp.envs.SGLANG_SAIL_DEEPGEMM_LM_HEAD.override(True):
            for m in (1, 32):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                actual = lp.sail_deepgemm_lm_head(x, weight, out=out)
                self.assertIs(actual, out)
                torch.testing.assert_close(
                    actual, F.linear(x, weight), rtol=2e-2, atol=2e-1
                )
            for m in (8, 32):
                x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
                out = torch.empty((m, n), device="cuda", dtype=torch.float32)
                actual = lp.sail_deepgemm_lm_head(x, weight, out=out, fp32_out=True)
                self.assertIs(actual, out)
                reference = torch.mm(x, weight.t(), out_dtype=torch.float32)
                torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-3)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 4)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)

    def test_lm_head_caller_out_cuda_graph_replay_both_dtypes(self):
        # A caller-supplied out buffer must stay the graph's write target:
        # capture the routed GEMM for both output dtypes, then mutate the
        # static input, replay, and check the buffer holds the new result.
        import sglang.srt.layers.logits_processor as lp

        if unquant._PPU_BF16_DENSE_DEVICE_SM < 89:
            self.skipTest("the lm_head DeepGEMM route requires SM89+")
        n, k, m = 65536, 4096, 8
        weight = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
        x_static = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
        with lp.envs.SGLANG_SAIL_DEEPGEMM_LM_HEAD.override(True):
            for out_dtype, fp32_out in (
                (torch.bfloat16, False),
                (torch.float32, True),
            ):
                with self.subTest(out_dtype=out_dtype):
                    out_static = torch.empty((m, n), device="cuda", dtype=out_dtype)
                    # Eager warmup JIT-compiles the kernel before capture.
                    got = lp.sail_deepgemm_lm_head(
                        x_static, weight, out=out_static, fp32_out=fp32_out
                    )
                    self.assertIs(got, out_static)

                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        got = lp.sail_deepgemm_lm_head(
                            x_static, weight, out=out_static, fp32_out=fp32_out
                        )
                    self.assertIs(got, out_static)

                    x_static.copy_(torch.randn_like(x_static))
                    out_static.zero_()
                    graph.replay()
                    torch.cuda.synchronize()
                    if fp32_out:
                        reference = torch.mm(
                            x_static, weight.t(), out_dtype=torch.float32
                        )
                        torch.testing.assert_close(
                            out_static, reference, rtol=1e-4, atol=1e-3
                        )
                    else:
                        torch.testing.assert_close(
                            out_static,
                            F.linear(x_static, weight),
                            rtol=2e-2,
                            atol=2e-1,
                        )
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)

    def test_indexer_weights_proj_shape_hits_deepgemm(self):
        # The indexer's narrow-N (32, 5120) projection must reach DeepGEMM
        # through the real SAIL route on device, not just mocked CPU gates:
        # a failed narrow-N kernel must not pass silently as an acblas fallback.
        import sglang.srt.layers.attention.dsv4.dsv41_sparse as dsv41_sparse
        from sglang.srt.utils import get_device_sm

        if not (
            is_sail()
            and get_device_sm() >= 89
            and unquant.get_bf16_gemm_backend().is_auto()
            and not dsv41_sparse.is_batch_invariant_mode_enabled()
            and dsv41_sparse.envs.SGLANG_SAIL_OPT_DSV41_INDEXER_WEIGHTS_DEEPGEMM.get()
        ):
            self.skipTest("the indexer DeepGEMM route is not active on this config")
        weight = torch.randn((32, 5120), device="cuda", dtype=torch.bfloat16)
        # Decode-sized and prefill-sized row counts through the default-on route.
        for m in (1, 32, 4096):
            with self.subTest(m=m):
                x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16)
                before = unquant._ppu_bf16_dense_stats()["hit"]
                actual = dsv41_sparse._sail_deepgemm_bf16_linear(x, weight)
                self.assertIsNotNone(actual, "indexer route declined the shape")
                torch.testing.assert_close(
                    actual, F.linear(x, weight), rtol=2e-2, atol=2e-1
                )
                stats = unquant._ppu_bf16_dense_stats()
                self.assertEqual(stats["hit"], before + 1)
                self.assertEqual(stats["fallback"], 0)
                self.assertEqual(stats["error"], 0)


if __name__ == "__main__":
    unittest.main()

"""PPU acceptance for the DeepGEMM mHC prenorm projection.

The independent coefficient path (the boundaries MegaMHC cannot fuse: L0, the
Engram layers L1/L14, and any boundary that declines the fused post) must run
its mix GEMM through a single ``tf32_hc_prenorm_gemm`` call on SAIL SM89. The
PPU kernel consumes the FP32 mix weight, rounds it to TF32 on load, and emits
both the projection and the row square sums, so the coefficients still carry
the RMS scale, Sinkhorn and the shifted pre/post/comb contract.

The single call is TF32-weight accurate rather than hi/lo-compensated: the
pre/post/comb triplet stays within a bounded relative deviation of the FP32
Triton reference, and within a tight bound of that reference evaluated with a
TF32-rounded weight.

SAIL SM80 has no single-call ABI and keeps the production compensated hi/lo
two-call projection through the real weight cache; its test runs the real
``mix_stats`` dispatch and only observes (never replaces) the DeepGEMM compute.
The SM89-only single-call tests skip explicitly on SM80.

Run on PPU SM80+ with a DeepGEMM build that exports ``tf32_hc_prenorm_gemm``.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

HIDDEN = 5120
HC = 4
MIX = (2 + HC) * HC
K = HC * HIDDEN
ITERS = 10
RMS_EPS = 1e-6
EPS = 1e-6

# Measured single-call deviation from the FP32 ``hc_mix_stats`` reference
# (Triton tf32x3 dot) at 256..16384 rows: <= 8e-5 relative Frobenius.
SINGLE_CALL_FP32_TOL = 3e-4
# TF32-weight discrimination, calibrated on ZW-M890P sm8.9 at 4096 rows: the
# single-call result stays within ~3.7e-6 relative Frobenius of the
# TF32-rounded-weight reference, while the full-precision (fp32) weight
# reference is >=3.3e-5 away. The bounds below therefore make the fp32-weight
# projection fail while the rounded-weight reference is the closer one.
TF32_CLOSE_TOL = 2e-5
FP32_WEIGHT_MIN = 2e-5
TF32_DISCRIMINATION_RATIO = 3.0
# SM80 keeps the compensated hi/lo two-call projection (split_tf32_hc_weight),
# which reproduces the FP32 Triton reference to <=2e-6 relative Frobenius at
# 1024..16384 rows (measured on PPU-ZW810E, sm80).
SM80_HI_LO_TOL = 5e-5


def _tf32_round(weight):
    import torch

    ints = weight.view(torch.int32)
    return ((ints + 0x1000) & -8192).view(torch.float32)


class TestMhcPrenormPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() // 10 != 8:
            raise unittest.SkipTest("SAIL SM89+ is required")
        if not ENABLE_JIT_DEEPGEMM:
            raise unittest.SkipTest("JIT DeepGEMM is required")
        import deep_gemm

        if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
            raise unittest.SkipTest("deep_gemm.tf32_hc_prenorm_gemm is required")
        cls.torch = torch
        cls.sm89 = get_device_sm() == 89

    def make_inputs(self, rows):
        torch = self.torch
        torch.manual_seed(9061 + rows)
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        x = rand((rows, K)).bfloat16()
        fn = rand((MIX, K)) * 0.02
        scale = torch.tensor([0.5, 0.25, 0.25], device="cuda")
        base = rand((MIX,))
        return x, fn, scale, base

    def reference(self, x, fn, scale, base):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats,
            hc_split_sinkhorn,
        )

        mixes = hc_mix_stats(x, fn, RMS_EPS).unsqueeze(1)
        pre, post, comb = hc_split_sinkhorn(mixes, scale, base, HC, ITERS, EPS)
        return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)

    def assert_triplet_close(self, actual, expected, tol):
        torch = self.torch
        for name, got, want in zip(("pre", "post", "comb"), actual, expected):
            with self.subTest(output=name):
                self.assertEqual(got.shape, want.shape)
                self.assertTrue(torch.isfinite(got).all().item())
                got, want = got.double(), want.double()
                diff = (
                    (
                        (got - want).square().sum()
                        / (got.square() + want.square()).sum().clamp_min(1e-30)
                    )
                    .sqrt()
                    .item()
                )
                self.assertLess(diff, tol)

    def _frob(self, got, want):
        got, want = got.double(), want.double()
        num = (got - want).square().sum()
        den = (got.square() + want.square()).sum().clamp_min(1e-30)
        return (num / den).sqrt().item()

    def _triplet_frob(self, actual, expected):
        return {
            name: self._frob(got, want)
            for name, got, want in zip(("pre", "post", "comb"), actual, expected)
        }

    def test_single_call_matches_triton_coefficients(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        with torch.no_grad():
            # 256 = BS64 target verify rows, then the prefill chunk shapes.
            for rows in (256, 1024, 4096, 8192, 16384):
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows)
                    actual = hc_mix_stats_sinkhorn_deepgemm(
                        x,
                        fn,
                        scale,
                        base,
                        ITERS,
                        RMS_EPS,
                        EPS,
                    )
                    self.assert_triplet_close(
                        actual,
                        self.reference(x, fn, scale, base),
                        SINGLE_CALL_FP32_TOL,
                    )

    def test_single_call_uses_tf32_weight_semantics(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        with torch.no_grad():
            x, fn, scale, base = self.make_inputs(4096)
            actual = hc_mix_stats_sinkhorn_deepgemm(
                x, fn, scale, base, ITERS, RMS_EPS, EPS
            )
            # Dual reference: the result must track the TF32-rounded weight much
            # more closely than the full-precision weight, which distinguishes
            # the kernel's in-register TF32 rounding from an fp32 projection.
            err_tf32 = self._triplet_frob(
                actual, self.reference(x, _tf32_round(fn), scale, base)
            )
            err_fp32 = self._triplet_frob(actual, self.reference(x, fn, scale, base))
            print(f"[tf32-weight] err_tf32={err_tf32} err_fp32={err_fp32}")
            for name in ("pre", "post", "comb"):
                with self.subTest(output=name):
                    # The fp32-weight projection would fail TF32_CLOSE_TOL ...
                    self.assertGreater(err_fp32[name], FP32_WEIGHT_MIN)
                    # ... while the rounded-weight reference is the closer one.
                    self.assertLess(err_tf32[name], TF32_CLOSE_TOL)
                    self.assertGreater(
                        err_fp32[name], TF32_DISCRIMINATION_RATIO * err_tf32[name]
                    )

    def test_single_call_cuda_graph_replay_varied_inputs(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        rows = 1024  # >=1024 selects the independent DeepGEMM path in prefill graphs
        x, fn, scale, base = self.make_inputs(rows)
        with torch.no_grad():
            # Warm up the JIT/config so capture only records kernel launches.
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):
                    hc_mix_stats_sinkhorn_deepgemm(
                        x, fn, scale, base, ITERS, RMS_EPS, EPS
                    )
            torch.cuda.current_stream().wait_stream(warm)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = hc_mix_stats_sinkhorn_deepgemm(
                    x, fn, scale, base, ITERS, RMS_EPS, EPS
                )
            torch.cuda.synchronize()

            # Replay the SAME captured graph with in-place input changes: all
            # zeros, a different nonzero tensor, then back to the original. Each
            # replay must match the independent Triton reference elementwise.
            original = x.clone()
            variants = (
                ("zeros", torch.zeros_like(x)),
                ("nonzero", (torch.randn_like(x.float()) * 2.0).bfloat16()),
                ("original", original),
            )
            for name, values in variants:
                with self.subTest(replay=name):
                    x.copy_(values)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.assert_triplet_close(
                        captured,
                        self.reference(x, fn, scale, base),
                        SINGLE_CALL_FP32_TOL,
                    )

    def test_single_call_kernel_overwrites_dirty_scratch(self):
        import deep_gemm

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        rows = 1024
        x, fn, scale, base = self.make_inputs(rows)
        dev = x.device
        with torch.no_grad():
            xf = x.float()
            out_ref = xf @ _tf32_round(fn).t()
            sq_ref = (xf * xf).sum(dim=1)
            del xf
        # Dirty initial scratch. NaN proves every element is rewritten (any
        # skipped store would leak NaN); a large sentinel and a value would leak
        # through if the kernel accumulated instead of overwriting.
        inits = (("zero", 0.0), ("nan", float("nan")), ("large", 1e30), ("value", 1.25))
        got = {}
        for name, init in inits:
            out = torch.full((1, rows, MIX), init, dtype=torch.float32, device=dev)
            sq = torch.full((1, rows), init, dtype=torch.float32, device=dev)
            deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sq, num_splits=1)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.isfinite(out).all().item(),
                f"out not fully overwritten (init={name})",
            )
            self.assertTrue(
                torch.isfinite(sq).all().item(),
                f"sq not fully overwritten (init={name})",
            )
            got[name] = (out[0].clone(), sq[0].clone())
        base_out, base_sq = got["zero"]
        for name in ("nan", "large", "value"):
            with self.subTest(init=name):
                o, s = got[name]
                # Output independent of initial scratch => overwrite, not accumulate.
                self.assertLess((o - base_out).abs().max().item(), 1e-6)
                self.assertLess((s - base_sq).abs().max().item(), 1e-6)
        # Zero-init result matches the TF32-weight references.
        self.assertLess(self._frob(base_out, out_ref), 1e-3)
        self.assertLess(self._frob(base_sq, sq_ref), 1e-4)

    def test_build_tf32_parts(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch
        fn = torch.randn((MIX, K), device="cuda")
        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn)
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
            # The single call takes the FP32 parameter storage as-is.
            self.assertTrue(torch.equal(layer._hc_attn_tf32_parts, fn))
            self.assertEqual(layer._hc_attn_tf32_parts.data_ptr(), fn.data_ptr())
            self.assertEqual(layer._hc_ffn_tf32_parts.data_ptr(), fn.data_ptr())

        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn)
        with patch.object(hooks, "_sail_single_call_supported", return_value=False):
            hooks._build_tf32_parts(layer)
            high, low = layer._hc_attn_tf32_parts
            self.assertTrue(torch.equal(high + low, fn))

    def _gate(self, is_sail, device_sm):
        # Exercise the real predicate through get_platform; do not patch it.
        from sglang.kernels.ops.layernorm import mhc as kernels

        platform = SimpleNamespace(is_sail=is_sail, device_sm=device_sm)
        with patch.object(kernels, "get_platform", return_value=platform):
            return kernels.sail_single_call_prenorm_supported()

    def test_single_call_gate_requires_sail_sm89(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        # 89 and greater pass; 80 (ZW810E) and non-SAIL are rejected.
        self.assertTrue(self._gate(True, 89))
        self.assertTrue(self._gate(True, 90))
        self.assertTrue(self._gate(True, 100))
        self.assertFalse(self._gate(True, 80))
        self.assertFalse(self._gate(False, 89))
        # The runtime weight-cache gate must reuse the same predicate.
        from sglang.kernels.ops.layernorm import mhc as kernels

        for is_sail, device_sm, want in (
            (True, 89, True),
            (True, 80, False),
            (False, 89, False),
        ):
            platform = SimpleNamespace(is_sail=is_sail, device_sm=device_sm)
            with patch.object(kernels, "get_platform", return_value=platform):
                self.assertEqual(hooks._sail_single_call_supported(), want)

    def test_helper_rejects_single_tensor_when_gate_false(self):
        from sglang.kernels.ops.layernorm import mhc as kernels

        torch = self.torch
        x = torch.zeros((4, K), dtype=torch.bfloat16)
        fn = torch.zeros((MIX, K), dtype=torch.float32)
        scale = torch.zeros((3,), dtype=torch.float32)
        base = torch.zeros((MIX,), dtype=torch.float32)
        # A single FP32 weight on SM80 (or non-SAIL) must not silently enter the
        # torch.empty single-call branch; it has to be rejected up front.
        for is_sail, device_sm in ((True, 80), (False, 89)):
            with self.subTest(is_sail=is_sail, device_sm=device_sm):
                platform = SimpleNamespace(is_sail=is_sail, device_sm=device_sm)
                with patch.object(kernels, "get_platform", return_value=platform):
                    with self.assertRaises(ValueError) as ctx:
                        kernels.hc_mix_stats_sinkhorn_deepgemm(
                            x, fn, scale, base, ITERS, RMS_EPS, EPS
                        )
                # Explicit platform error (survives `python -O`); mentions only
                # the threshold and the hi/lo tuple fallback.
                self.assertIn("device_sm >= 89", str(ctx.exception))
                self.assertIn("hi/lo", str(ctx.exception))

    def test_dispatch_uses_deepgemm_on_ppu(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang.srt.runtime_context import get_platform

        HookRegistry.apply_hooks()
        self.assertTrue(get_platform().is_sail)
        torch = self.torch
        x, fn, scale, base = self.make_inputs(1024)
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            SimpleNamespace(),
            # SM89 dispatches the single-call FP32 weight; SM80 the hi/lo tuple.
            fn if self.sm89 else kernels.split_tf32_hc_weight(fn),
            None,
        )
        # Spy the real DeepGEMM entry point (not the high-level helper): the
        # single-call path must issue exactly one tf32_hc_prenorm_gemm call, the
        # compensated hi/lo path exactly two. The real compute still runs.
        real = dg_entry.tf32_hc_prenorm_gemm
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            actual = model_mhc._mix_stats_impl(hc, x.view(1024, HC, HIDDEN))
        expected_calls = 1 if self.sm89 else 2
        self.assertEqual(
            op.call_count,
            expected_calls,
            f"expected {expected_calls} tf32_hc_prenorm_gemm call(s)",
        )
        self.assert_triplet_close(
            actual,
            self.reference(x, fn, scale, base),
            SINGLE_CALL_FP32_TOL if self.sm89 else SM80_HI_LO_TOL,
        )

    def test_compensated_hi_lo_calls_deepgemm_twice(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.kernels.ops.layernorm import mhc as kernels

        torch = self.torch
        x, fn, scale, base = self.make_inputs(1024)
        parts = kernels.split_tf32_hc_weight(fn)
        real = dg_entry.tf32_hc_prenorm_gemm
        with (
            torch.no_grad(),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            actual = kernels.hc_mix_stats_sinkhorn_deepgemm(
                x, parts, scale, base, ITERS, RMS_EPS, EPS
            )
        # The compensated hi/lo projection must issue two real DeepGEMM calls.
        # This runs on SAIL SM89 too, so the SM89 machine measures the two-call
        # helper directly; the SM80-native dispatch is covered by the SM80-only
        # test and awaits an SM80 CI/resource slot.
        self.assertEqual(op.call_count, 2, "compensated path must call DeepGEMM twice")
        self.assert_triplet_close(
            actual, self.reference(x, fn, scale, base), SM80_HI_LO_TOL
        )

    def test_sm89_stats_projection_follows_forward_mode(self):
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        if not model_mhc.supports_sail_decode_stats():
            self.skipTest("SAIL SM89 is required")
        HookRegistry.apply_hooks()
        for mode, rows, kernel in (
            (ForwardMode.DECODE, 8, "hc_mix_stats_sinkhorn"),
            (ForwardMode.TARGET_VERIFY, 32, "hc_mix_stats_sinkhorn_bf16x3"),
            (ForwardMode.TARGET_VERIFY, 256, "hc_mix_stats_sinkhorn_bf16x3"),
            (ForwardMode.EXTEND, 4096, "hc_mix_stats_sinkhorn_deepgemm"),
            (ForwardMode.EXTEND, 8192, "hc_mix_stats_sinkhorn_deepgemm"),
            (ForwardMode.EXTEND, 16384, "hc_mix_stats_sinkhorn_deepgemm"),
        ):
            with self.subTest(mode=mode, rows=rows), self.torch.no_grad():
                x, fn, scale, base = self.make_inputs(rows)
                hc = model_mhc.HcSubLayer(
                    model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
                    fn,
                    scale,
                    base,
                    SimpleNamespace(),
                    fn,
                    kernels.split_bf16_hc_weight(fn),
                )
                with patch.object(
                    kernels, kernel, wraps=getattr(kernels, kernel)
                ) as op:
                    actual = model_mhc.mix_stats(
                        hc, x.view(rows, HC, HIDDEN), forward_mode=mode
                    )
                op.assert_called_once()
                self.assert_triplet_close(
                    actual, self.reference(x, fn, scale, base), 3e-4
                )

    def test_small_rows_fall_back_to_triton(self):
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        torch = self.torch
        x, fn, scale, base = self.make_inputs(512)
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            SimpleNamespace(),
            fn,
            None,
        )
        with envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True), torch.no_grad():
            with (
                patch.object(kernels, "hc_mix_stats_sinkhorn_deepgemm") as deepgemm,
                patch.object(
                    kernels, "hc_mix_stats", wraps=kernels.hc_mix_stats
                ) as triton,
            ):
                actual = model_mhc.mix_stats(
                    hc, x.view(512, HC, HIDDEN), forward_mode=ForwardMode.EXTEND
                )
        deepgemm.assert_not_called()
        triton.assert_called_once()
        self.assert_triplet_close(actual, self.reference(x, fn, scale, base), 5e-5)

    def test_batch_invariant_falls_back_to_triton(self):
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        torch = self.torch
        x, fn, scale, base = self.make_inputs(4096)
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            SimpleNamespace(),
            fn,
            None,
        )
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
            patch(
                "sglang.srt.batch_invariant_ops.is_batch_invariant_mode_enabled",
                return_value=True,
            ),
            patch.object(kernels, "hc_mix_stats_sinkhorn_deepgemm") as deepgemm,
            patch.object(kernels, "hc_mix_stats", wraps=kernels.hc_mix_stats) as triton,
        ):
            actual = model_mhc.mix_stats(
                hc, x.view(4096, HC, HIDDEN), forward_mode=ForwardMode.EXTEND
            )
        deepgemm.assert_not_called()
        triton.assert_called_once()
        # The fallback must return correct coefficients, not just skip DeepGEMM.
        self.assert_triplet_close(actual, self.reference(x, fn, scale, base), 5e-5)

    def test_sm80_hi_lo_compensated_matches_triton_coefficients(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang.srt.utils.device import get_device_sm

        if get_device_sm() != 80:
            self.skipTest("SM80 hi/lo compensated path requires SAIL SM80")
        HookRegistry.apply_hooks()
        torch = self.torch
        with torch.no_grad():
            # 1024+ rows select the independent DeepGEMM path; on SM80 that must
            # be the compensated hi/lo two-call projection, not a single call.
            for rows in (1024, 4096, 8192, 16384):
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows)
                    # Real weight-cache builder: SM80 yields the (high, low) tuple.
                    holder = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn)
                    hooks._build_tf32_parts(holder)
                    tf32_parts = holder._hc_attn_tf32_parts
                    self.assertIsInstance(tf32_parts, tuple)
                    self.assertEqual(len(tf32_parts), 2)
                    hc = model_mhc.HcSubLayer(
                        model_mhc.HcConfig(
                            HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False
                        ),
                        fn,
                        scale,
                        base,
                        SimpleNamespace(),
                        tf32_parts,
                        None,
                    )
                    # Observe the real DeepGEMM compute; do not replace it.
                    real = dg_entry.tf32_hc_prenorm_gemm
                    with (
                        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
                        patch.object(
                            kernels,
                            "hc_mix_stats_sinkhorn_deepgemm",
                            wraps=kernels.hc_mix_stats_sinkhorn_deepgemm,
                        ) as op,
                        patch.object(
                            dg_entry, "tf32_hc_prenorm_gemm", wraps=real
                        ) as dg,
                    ):
                        actual = model_mhc.mix_stats(
                            hc,
                            x.view(rows, HC, HIDDEN),
                            forward_mode=ForwardMode.EXTEND,
                        )
                    # DeepGEMM must receive the hi/lo tuple (compensation path)
                    # and issue two real tf32_hc_prenorm_gemm calls.
                    op.assert_called_once()
                    seen = op.call_args.args[1]
                    self.assertIsInstance(seen, tuple)
                    self.assertEqual(len(seen), 2)
                    self.assertEqual(
                        dg.call_count, 2, "SM80 hi/lo path must call DeepGEMM twice"
                    )
                    self.assert_triplet_close(
                        actual, self.reference(x, fn, scale, base), SM80_HI_LO_TOL
                    )


if __name__ == "__main__":
    unittest.main()

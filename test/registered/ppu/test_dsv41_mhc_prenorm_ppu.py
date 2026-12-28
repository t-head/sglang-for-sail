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

The single-call width is not pinned to N=24: it is ``N = hc_mult * (hc_mult + 2)``
and ``K = hc_mult * hidden``, and the wheel dispatches an (N, K) weight only when
``N <= 32`` with ``N % 8 == 0`` and ``K % 64 == 0``. The production hc_mult=4
(N=24) is covered alongside hc_mult=2 (N=8); an unsupported width such as
hc_mult=3 (N=15) must be rejected by an explicit check and fall back to Triton
before the kernel is reached.

Run on PPU SM80+ with a DeepGEMM build that exports ``tf32_hc_prenorm_gemm``.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

HIDDEN = 5120
HC = 4
MIX = (2 + HC) * HC
K = HC * HIDDEN
# hc_mult=2 -> N = hc_mult * (hc_mult + 2) = 8: a second wheel-supported width,
# distinct from the production hc_mult=4 (N=24), used to prove the size is
# derived from hc_mult rather than pinned to 24.
HC2 = 2
MIX2 = (2 + HC2) * HC2
K2 = HC2 * HIDDEN
# hc_mult=3 -> N = 15: not `n <= 32 and n % 8 == 0`, so the wheel rejects it and
# production must fall back to Triton before calling the kernel.
HC_BAD = 3
MIX_BAD = (2 + HC_BAD) * HC_BAD
K_BAD = HC_BAD * HIDDEN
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

    def make_inputs(self, rows, hc=HC):
        torch = self.torch
        k = hc * HIDDEN
        mix = (2 + hc) * hc
        # Preserve the calibrated N=24 (hc=4) seed; offset other widths.
        torch.manual_seed(9061 + rows if hc == HC else 9061 + rows + 17 * hc)
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        x = rand((rows, k)).bfloat16()
        fn = rand((mix, k)) * 0.02
        scale = torch.tensor([0.5, 0.25, 0.25], device="cuda")
        base = rand((mix,))
        return x, fn, scale, base

    def reference(self, x, fn, scale, base, hc=HC):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats,
            hc_split_sinkhorn,
        )

        mixes = hc_mix_stats(x, fn, RMS_EPS).unsqueeze(1)
        pre, post, comb = hc_split_sinkhorn(mixes, scale, base, hc, ITERS, EPS)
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

    def test_splitk_prenorm_5120_with_rmsnorm(self):
        from contextlib import nullcontext

        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.runtime_context import get_parallel

        torch = self.torch
        with (
            get_parallel().override(tp_group=None),
            patch.object(kernels, "use_symmetric_memory", return_value=nullcontext()),
            patch.object(kernels, "is_allocation_symmetric", return_value=False),
            torch.no_grad(),
        ):
            self.assertFalse(kernels._use_deep_gemm_hc_prenorm())
            for rows in (1, 65):
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows)
                    residual = x.view(rows, HC, HIDDEN)
                    weight = torch.ones(HIDDEN, dtype=x.dtype, device=x.device)
                    post, comb, out = kernels.mhc_pre(
                        residual,
                        fn,
                        scale,
                        base,
                        rms_eps=RMS_EPS,
                        hc_pre_eps=EPS,
                        hc_sinkhorn_eps=EPS,
                        hc_post_mult_value=2.0,
                        sinkhorn_repeat=ITERS,
                        n_splits_pre=32,
                        norm_weight=weight,
                        norm_eps=RMS_EPS,
                    )
                    pre, ref_post, ref_comb = self.reference(x, fn, scale, base)
                    mixed = (pre.unsqueeze(-1) * residual.float()).sum(1)
                    ref_out = torch.nn.functional.rms_norm(
                        mixed, (HIDDEN,), weight.float(), RMS_EPS
                    )
                    torch.testing.assert_close(
                        post.squeeze(-1), ref_post, rtol=2e-3, atol=2e-3
                    )
                    torch.testing.assert_close(comb, ref_comb, rtol=2e-3, atol=2e-3)
                    torch.testing.assert_close(
                        out.float(), ref_out, rtol=2e-2, atol=2e-2
                    )

    def test_sm89_splitk_prewarm_covers_prefill_cutoff(self):
        from sglang.kernels.ops.layernorm import mhc as kernels

        torch = self.torch
        template = torch.empty((1, HC, 4096), dtype=torch.bfloat16, device="cuda")
        for chunk, expected in ((32, [32]), (2048, [64]), (8192, [64, 2049])):
            with (
                self.subTest(chunk=chunk),
                patch.object(
                    kernels, "get_platform", return_value=SimpleNamespace(device_sm=89)
                ),
                patch(
                    "sglang.srt.runtime_context.get_schedule",
                    return_value=SimpleNamespace(chunked_prefill_size=chunk),
                ),
                patch.object(kernels, "mhc_pre") as project,
            ):
                kernels.prewarm_mhc_pre(
                    template,
                    None,
                    None,
                    None,
                    RMS_EPS,
                    EPS,
                    EPS,
                    2.0,
                    ITERS,
                    n_splits=1,
                    n_splits_pre=32,
                    norm_weight=None,
                    norm_eps=None,
                )
                self.assertEqual(
                    [call.args[0].shape[0] for call in project.call_args_list], expected
                )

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
        rows = (
            1024  # production prefill chunk size; the single-call path is row-agnostic
        )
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

    # ------------------------------------------------------------------
    # Small and non-aligned row counts: the single-call path is selected by
    # operator/weight/device constraints, not by a row threshold; it must
    # fully overwrite its scratch and stay correct across graph replays.
    # ------------------------------------------------------------------

    SMALL_ROWS = (1, 7, 8, 31, 33, 63, 65, 127, 129, 511, 581, 936, 1023, 1024)

    def test_single_call_matches_triton_small_and_boundary_rows(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        with torch.no_grad():
            for rows in self.SMALL_ROWS:
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows)
                    actual = hc_mix_stats_sinkhorn_deepgemm(
                        x, fn, scale, base, ITERS, RMS_EPS, EPS
                    )
                    self.assert_triplet_close(
                        actual,
                        self.reference(x, fn, scale, base),
                        SINGLE_CALL_FP32_TOL,
                    )

    def test_small_rows_kernel_overwrites_dirty_scratch(self):
        import deep_gemm

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        dev = torch.device("cuda")
        for rows in (1, 7, 63, 65, 1023):
            x, fn, scale, base = self.make_inputs(rows)
            del scale, base
            with torch.no_grad():
                xf = x.float()
                out_ref = xf @ _tf32_round(fn).t()
                sq_ref = (xf * xf).sum(dim=1)
                del xf
            inits = (
                ("zero", 0.0),
                ("nan", float("nan")),
                ("large", 1e30),
                ("value", 1.25),
            )
            got = {}
            for name, init in inits:
                out = torch.full((1, rows, MIX), init, dtype=torch.float32, device=dev)
                sq = torch.full((1, rows), init, dtype=torch.float32, device=dev)
                deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sq, num_splits=1)
                torch.cuda.synchronize()
                self.assertTrue(
                    torch.isfinite(out).all().item(),
                    f"out not fully overwritten (rows={rows}, init={name})",
                )
                self.assertTrue(
                    torch.isfinite(sq).all().item(),
                    f"sq not fully overwritten (rows={rows}, init={name})",
                )
                got[name] = (out[0].clone(), sq[0].clone())
            base_out, base_sq = got["zero"]
            for name in ("nan", "large", "value"):
                with self.subTest(rows=rows, init=name):
                    o, s = got[name]
                    self.assertLess((o - base_out).abs().max().item(), 1e-6)
                    self.assertLess((s - base_sq).abs().max().item(), 1e-6)
            with self.subTest(rows=rows, reference=True):
                self.assertLess(self._frob(base_out, out_ref), 1e-3)
                self.assertLess(self._frob(base_sq, sq_ref), 1e-4)

    def test_small_rows_cuda_graph_replay_varied_inputs(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        rows = 63  # non-aligned, below the old fixed row threshold
        x, fn, scale, base = self.make_inputs(rows)
        with torch.no_grad():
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

    def test_small_rows_dispatch_uses_single_call(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        HookRegistry.apply_hooks()
        torch = self.torch
        real = dg_entry.tf32_hc_prenorm_gemm
        for rows in (1, 8, 63, 581, 936, 1023, 1024):
            with self.subTest(rows=rows):
                x, fn, scale, base = self.make_inputs(rows)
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
                    patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
                ):
                    actual = model_mhc._mix_stats_impl(
                        hc,
                        x.view(rows, HC, HIDDEN),
                        forward_mode=ForwardMode.EXTEND,
                    )
                self.assertEqual(
                    op.call_count,
                    1,
                    f"rows={rows} must dispatch the single-call kernel",
                )
                self.assert_triplet_close(
                    actual,
                    self.reference(x, fn, scale, base),
                    SINGLE_CALL_FP32_TOL,
                )

        # Empty batches still take the same dispatch safely and return empty
        # coefficient tensors rather than calling the kernel with m=0.
        x, fn, scale, base = self.make_inputs(0)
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
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            empty = model_mhc._mix_stats_impl(
                hc, x.view(0, HC, HIDDEN), forward_mode=ForwardMode.EXTEND
            )
        self.assertEqual(op.call_count, 0)
        self.assertEqual(
            [tuple(o.shape) for o in empty], [(0, HC), (0, HC), (0, HC, HC)]
        )

    def test_small_rows_invalid_parts_still_fall_back(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        torch = self.torch
        rows = 63
        x, fn, scale, base = self.make_inputs(rows, hc=HC2)
        bad_parts = torch.randn((MIX_BAD, K2), device="cuda") * 0.02
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC2, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            SimpleNamespace(),
            bad_parts,
            None,
        )
        real = dg_entry.tf32_hc_prenorm_gemm
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            actual = model_mhc._mix_stats_impl(
                hc, x.view(rows, HC2, HIDDEN), forward_mode=ForwardMode.EXTEND
            )
        op.assert_not_called()
        self.assert_triplet_close(
            actual, self.reference(x, fn, scale, base, hc=HC2), 5e-5
        )

    # ------------------------------------------------------------------
    # N is derived from hc_mult: exercise the second supported width (N=8)
    # and the unsupported-size fallback instead of the pinned N=24.
    # ------------------------------------------------------------------

    def test_shape_support_predicate(self):
        from sglang.kernels.ops.layernorm.mhc import (
            sail_single_call_prenorm_shape_supported as ok,
        )

        # Reachable widths for N = hc_mult * (hc_mult + 2): 8 (hc=2), 24 (hc=4).
        self.assertTrue(ok(MIX2, K2))
        self.assertTrue(ok(MIX, K))
        # Any 8-aligned N <= 32 and 64-aligned K is accepted by the wheel.
        self.assertTrue(ok(16, 2048))
        self.assertTrue(ok(32, 64))
        # N not 8-aligned or larger than 32 is rejected.
        self.assertFalse(ok(MIX_BAD, K_BAD))  # 15
        self.assertFalse(ok(30, 20480))
        self.assertFalse(ok(35, 20480))
        self.assertFalse(ok(0, 20480))
        # K not a multiple of the kernel's 64-wide block is rejected.
        self.assertFalse(ok(MIX, K - 1))
        self.assertFalse(ok(MIX, K - 32))

    def test_single_call_hc2_matches_triton_coefficients(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        with torch.no_grad():
            for rows in (1, 63, 256, 1024, 4096):
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows, hc=HC2)
                    self.assertEqual(fn.shape, (MIX2, K2))
                    actual = hc_mix_stats_sinkhorn_deepgemm(
                        x, fn, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC2
                    )
                    self.assert_triplet_close(
                        actual,
                        self.reference(x, fn, scale, base, hc=HC2),
                        SINGLE_CALL_FP32_TOL,
                    )

    def test_single_call_hc2_uses_tf32_weight_semantics(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        with torch.no_grad():
            x, fn, scale, base = self.make_inputs(4096, hc=HC2)
            actual = hc_mix_stats_sinkhorn_deepgemm(
                x, fn, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC2
            )
            err_tf32 = self._triplet_frob(
                actual, self.reference(x, _tf32_round(fn), scale, base, hc=HC2)
            )
            err_fp32 = self._triplet_frob(
                actual, self.reference(x, fn, scale, base, hc=HC2)
            )
            print(f"[tf32-weight hc2] err_tf32={err_tf32} err_fp32={err_fp32}")
            for name in ("pre", "post", "comb"):
                with self.subTest(output=name):
                    # The result tracks the TF32-rounded weight closely ...
                    self.assertLess(err_tf32[name], TF32_CLOSE_TOL)
                    # ... and is a fixed multiple farther from the full-precision
                    # weight, proving the kernel rounds to TF32. N=8 discriminates
                    # by ratio even though its absolute fp32 gap is smaller than
                    # the N=24 calibration, so the ratio is the shape-robust claim.
                    self.assertGreater(
                        err_fp32[name], TF32_DISCRIMINATION_RATIO * err_tf32[name]
                    )

    def test_single_call_hc2_kernel_overwrites_dirty_scratch(self):
        import deep_gemm

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        rows = 1024
        x, fn, scale, base = self.make_inputs(rows, hc=HC2)
        dev = x.device
        with torch.no_grad():
            xf = x.float()
            out_ref = xf @ _tf32_round(fn).t()
            sq_ref = (xf * xf).sum(dim=1)
            del xf
        inits = (("zero", 0.0), ("nan", float("nan")), ("large", 1e30), ("value", 1.25))
        got = {}
        for name, init in inits:
            out = torch.full((1, rows, MIX2), init, dtype=torch.float32, device=dev)
            sq = torch.full((1, rows), init, dtype=torch.float32, device=dev)
            deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sq, num_splits=1)
            torch.cuda.synchronize()
            self.assertTrue(
                torch.isfinite(out).all().item(), f"out not overwritten {name}"
            )
            self.assertTrue(
                torch.isfinite(sq).all().item(), f"sq not overwritten {name}"
            )
            got[name] = (out[0].clone(), sq[0].clone())
        base_out, base_sq = got["zero"]
        for name in ("nan", "large", "value"):
            with self.subTest(init=name):
                o, s = got[name]
                self.assertLess((o - base_out).abs().max().item(), 1e-6)
                self.assertLess((s - base_sq).abs().max().item(), 1e-6)
        self.assertLess(self._frob(base_out, out_ref), 1e-3)
        self.assertLess(self._frob(base_sq, sq_ref), 1e-4)

    def test_single_call_hc2_cuda_graph_replay(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        torch = self.torch
        rows = 1024
        x, fn, scale, base = self.make_inputs(rows, hc=HC2)

        def run():
            return hc_mix_stats_sinkhorn_deepgemm(
                x, fn, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC2
            )

        with torch.no_grad():
            warm = torch.cuda.Stream()
            warm.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(warm):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(warm)
            torch.cuda.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run()
            torch.cuda.synchronize()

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
                        self.reference(x, fn, scale, base, hc=HC2),
                        SINGLE_CALL_FP32_TOL,
                    )

    def test_unsupported_size_direct_call_raises(self):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        torch = self.torch
        x, fn, scale, base = self.make_inputs(1024, hc=HC_BAD)
        with torch.no_grad():
            with self.assertRaises(ValueError) as ctx:
                hc_mix_stats_sinkhorn_deepgemm(
                    x, fn, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC_BAD
                )
        msg = str(ctx.exception)
        if self.sm89:
            # Survives `python -O`; shape failures recommend the Triton path and
            # do not suggest the hi/lo tuple (which hits the same shape check).
            self.assertIn("Triton", msg)
            self.assertNotIn("hi/lo", msg)
            self.assertIn("mix <= 32", msg)
        else:
            # ZW810E (SM80) is rejected by the architecture gate before the
            # shape check and points callers at the hi/lo tuple instead.
            self.assertIn("hi/lo", msg)
            self.assertNotIn("Triton", msg)

    def test_build_tf32_parts_validates_attn_ffn_separately(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch
        # Production field names: hc_mult and hidden_size drive the expected (N, K).
        cfg = {"hc_mult": HC, "hidden_size": HIDDEN}
        fn_attn = torch.randn((MIX, K), device="cuda")
        fn_ffn = torch.randn((MIX_BAD, K_BAD), device="cuda")
        layer = SimpleNamespace(hc_attn_fn=fn_attn, hc_ffn_fn=fn_ffn, **cfg)
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
        # Attention weight matches the config-derived (N, K) -> cached as FP32.
        self.assertEqual(layer._hc_attn_tf32_parts.data_ptr(), fn_attn.data_ptr())
        # FFN weight does not match (N, K) -> left empty to force Triton.
        self.assertIsNone(layer._hc_ffn_tf32_parts)

        # Both unsupported: every entry stays empty.
        layer = SimpleNamespace(hc_attn_fn=fn_ffn, hc_ffn_fn=fn_ffn, **cfg)
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
        self.assertIsNone(layer._hc_attn_tf32_parts)
        self.assertIsNone(layer._hc_ffn_tf32_parts)

        # A weight whose own shape is valid but disagrees with the config (N=8
        # weight under hc_mult=4) must also be rejected, not trusted blindly.
        fn_wrong_n = torch.randn((MIX2, K2), device="cuda")
        layer = SimpleNamespace(hc_attn_fn=fn_wrong_n, hc_ffn_fn=fn_wrong_n, **cfg)
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
        self.assertIsNone(layer._hc_attn_tf32_parts)
        self.assertIsNone(layer._hc_ffn_tf32_parts)

    def test_unsupported_size_falls_back_to_triton_via_hook(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        torch = self.torch
        rows = 1024
        # The real weight is a valid N=8 (hc_mult=2) weight so the Triton
        # fallback is computable; the *cached* TF32 part is shaped to mismatch the
        # runtime (N from hc_mult, K from x). A legitimate-parameter mismatch must
        # fall back to Triton before the kernel, never calling DeepGEMM.
        x, fn, scale, base = self.make_inputs(rows, hc=HC2)
        mismatches = (
            # N mismatch: N=15 aligned weight under a hc_mult=2 (N=8) layer.
            ("n_mismatch", torch.randn((MIX_BAD, K2), device="cuda") * 0.02),
            # Positive-K mismatch: K=2*K2 (aligned) but the rows need K=K2.
            ("k_mismatch", torch.randn((MIX2, 2 * K2), device="cuda") * 0.02),
        )
        for label, bad_parts in mismatches:
            with self.subTest(case=label):
                hc = model_mhc.HcSubLayer(
                    model_mhc.HcConfig(HC2, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
                    fn,
                    scale,
                    base,
                    SimpleNamespace(),
                    bad_parts,
                    None,
                )
                real = dg_entry.tf32_hc_prenorm_gemm
                with (
                    envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
                    torch.no_grad(),
                    patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
                ):
                    actual = model_mhc._mix_stats_impl(
                        hc, x.view(rows, HC2, HIDDEN), forward_mode=ForwardMode.EXTEND
                    )
                op.assert_not_called()
                self.assert_triplet_close(
                    actual, self.reference(x, fn, scale, base, hc=HC2), 5e-5
                )

    def test_runtime_parts_gate(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.float32, device="cuda")

        def bf(rows, hc, hidden):
            return torch.zeros((rows, hc, hidden), dtype=torch.bfloat16, device="cuda")

        x2 = bf(8, HC2, HIDDEN)  # hc_mult=2 -> N=8, K=10240
        x4 = bf(8, HC, HIDDEN)  # hc_mult=4 -> N=24, K=20480
        ok = hooks._runtime_parts_supported
        # Matching single FP32 weights (N from hc_mult, K from x).
        self.assertTrue(ok(zeros(MIX2, K2), HC2, x2))
        self.assertTrue(ok(zeros(MIX, K), HC, x4))
        # Matching (high, low) tuple.
        self.assertTrue(ok((zeros(MIX, K), zeros(MIX, K)), HC, x4))
        # N mismatch: weight N=15 != hc_mult-derived N=8.
        self.assertFalse(ok(zeros(MIX_BAD, K2), HC2, x2))
        # N mismatch: an N=8 weight under hc_mult=4 (expected N=24).
        self.assertFalse(ok(zeros(MIX2, K2), HC, x4))
        # Positive-K mismatch: both K aligned (10240 and 16384) but not equal.
        x_k4 = bf(8, HC2, 8192)  # k = 2*8192 = 16384
        self.assertFalse(ok(zeros(MIX2, K2), HC2, x_k4))
        # K == 0 must be rejected even though 0 % 64 == 0.
        x_k0 = bf(8, HC2, 0)
        self.assertFalse(ok(zeros(MIX2, 0), HC2, x_k0))
        # One half of the tuple mismatching rejects the pair.
        self.assertFalse(ok((zeros(MIX2, K2), zeros(MIX_BAD, K2)), HC2, x2))

    def test_ffn_only_cache_rebinds_and_consumes(self):
        import types

        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.models.deepseek_v4 import DeepseekV4DecoderLayerBase
        from sglang.srt.plugins.hook_registry import HookRegistry

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        HookRegistry.apply_hooks()
        torch = self.torch
        # FFN weight is a valid N=8 (hc_mult=2) weight; the attention weight is a
        # non-dispatchable N=15 shape. Only the FFN cache should be built, and the
        # hook rebind must still refresh ffn_hc so its consumer can use it.
        hc_mult = HC2
        k = hc_mult * HIDDEN
        # Real FFN-shaped weights from the same calibrated generator as the N=8
        # numerical test; only the attention weight is a non-dispatchable shape.
        x, ffn_fn, scale, base = self.make_inputs(1024, hc=hc_mult)
        attn_fn = torch.randn((MIX_BAD, k), device="cuda")
        layer = SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"),
            hc_pre_from_prev_sublayer=True,
            hc_mult=hc_mult,
            hidden_size=HIDDEN,
            hc_attn_fn=attn_fn,
            hc_ffn_fn=ffn_fn,
            hc_attn_scale=scale,
            hc_ffn_scale=scale,
            hc_attn_base=base,
            hc_ffn_base=base,
            input_layernorm=SimpleNamespace(),
            post_attention_layernorm=SimpleNamespace(),
            hc_cfg=model_mhc.HcConfig(
                hc_mult, ITERS, EPS, RMS_EPS, HIDDEN, True, False
            ),
            _hc_attn_tf32_parts=None,
            _hc_ffn_tf32_parts=None,
            _hc_attn_bf16_parts=None,
            _hc_ffn_bf16_parts=None,
            attn_hc=None,
            ffn_hc=None,
        )
        # Use the real binder so the assertion exercises the actual HcSubLayer.
        layer._init_hyper_connections = types.MethodType(
            DeepseekV4DecoderLayerBase._init_hyper_connections, layer
        )

        def original_fn(self):
            # Mirrors the start of refresh_mhc_norm_weight_cache: clear the caches.
            self._hc_attn_tf32_parts = self._hc_ffn_tf32_parts = None
            self._hc_attn_bf16_parts = self._hc_ffn_bf16_parts = None

        with envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True):
            hooks._ppu_build_tf32_parts(original_fn, layer)

        self.assertIsNone(layer._hc_attn_tf32_parts)
        self.assertIsNotNone(layer._hc_ffn_tf32_parts)
        self.assertEqual(layer._hc_ffn_tf32_parts.data_ptr(), ffn_fn.data_ptr())
        # The rebind fired for the FFN-only cache: the consumer carries the part.
        self.assertIsNotNone(layer.ffn_hc)
        self.assertEqual(layer.ffn_hc.tf32_parts.data_ptr(), ffn_fn.data_ptr())
        self.assertIsNone(layer.attn_hc.tf32_parts)

        # The rebound FFN consumer actually dispatches the single-call kernel.
        real = dg_entry.tf32_hc_prenorm_gemm
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            actual = model_mhc._mix_stats_impl(
                layer.ffn_hc,
                x.view(1024, hc_mult, HIDDEN),
                forward_mode=ForwardMode.EXTEND,
            )
        self.assertEqual(op.call_count, 1)
        self.assert_triplet_close(
            actual,
            self.reference(x, ffn_fn, scale, base, hc=hc_mult),
            SINGLE_CALL_FP32_TOL,
        )

    def test_dispatch_n8_uses_single_call(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        if not self.sm89:
            self.skipTest("single-call FP32-weight ABI is validated on SAIL SM89 only")
        HookRegistry.apply_hooks()
        torch = self.torch
        rows = 1024
        x, fn, scale, base = self.make_inputs(rows, hc=HC2)
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC2, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            SimpleNamespace(),
            fn,
            None,
        )
        real = dg_entry.tf32_hc_prenorm_gemm
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm", wraps=real) as op,
        ):
            actual = model_mhc._mix_stats_impl(
                hc, x.view(rows, HC2, HIDDEN), forward_mode=ForwardMode.EXTEND
            )
        # hc_mult=2 -> N=8: derived from hc_mult, so the single-call path must
        # issue exactly one DeepGEMM call and match the Triton reference.
        self.assertEqual(
            op.call_count, 1, "hc_mult=2 single-call must call DeepGEMM once"
        )
        self.assert_triplet_close(
            actual, self.reference(x, fn, scale, base, hc=HC2), SINGLE_CALL_FP32_TOL
        )

    def test_build_tf32_parts(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch
        fn = torch.randn((MIX, K), device="cuda")
        cfg = {"hc_mult": HC, "hidden_size": HIDDEN}
        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn, **cfg)
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
            # The single call takes the FP32 parameter storage as-is.
            self.assertTrue(torch.equal(layer._hc_attn_tf32_parts, fn))
            self.assertEqual(layer._hc_attn_tf32_parts.data_ptr(), fn.data_ptr())
            self.assertEqual(layer._hc_ffn_tf32_parts.data_ptr(), fn.data_ptr())

        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn, **cfg)
        with patch.object(hooks, "_sail_single_call_supported", return_value=False):
            hooks._build_tf32_parts(layer)
            # SM80 hi/lo stays on the baseline shape (24, 4*5120).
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

        # Only architecture major 8 with SM >= 89 passes; 80 (ZW810E),
        # SM90/SM100 and non-SAIL are rejected.
        self.assertTrue(self._gate(True, 89))
        self.assertFalse(self._gate(True, 80))
        self.assertFalse(self._gate(True, 90))
        self.assertFalse(self._gate(True, 100))
        self.assertFalse(self._gate(False, 89))
        # The runtime weight-cache gate must reuse the same predicate.
        from sglang.kernels.ops.layernorm import mhc as kernels

        for is_sail, device_sm, want in (
            (True, 89, True),
            (True, 80, False),
            (True, 90, False),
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
        for is_sail, device_sm in ((True, 80), (True, 90), (False, 89)):
            with self.subTest(is_sail=is_sail, device_sm=device_sm):
                platform = SimpleNamespace(is_sail=is_sail, device_sm=device_sm)
                with patch.object(kernels, "get_platform", return_value=platform):
                    with self.assertRaises(ValueError) as ctx:
                        kernels.hc_mix_stats_sinkhorn_deepgemm(
                            x, fn, scale, base, ITERS, RMS_EPS, EPS
                        )
                # Explicit platform error (survives `python -O`); mentions the
                # major-8 bound, the SM threshold and the hi/lo tuple fallback.
                self.assertIn("major 8", str(ctx.exception))
                self.assertIn("device_sm >= 89", str(ctx.exception))
                self.assertIn("hi/lo", str(ctx.exception))

    def test_single_call_invalid_weight_raises(self):
        import sglang.srt.layers.deep_gemm_wrapper.entrypoint as dg_entry
        from sglang.kernels.ops.layernorm import mhc as kernels

        torch = self.torch
        # A small wheel-supported size (mix=8, k=128) passes the platform and
        # size gates, so only the weight dtype/shape/contiguity check can
        # reject; CPU tensors suffice because validation must fail before any
        # kernel launch.
        mix, k = MIX2, 128
        x = torch.zeros((4, k), dtype=torch.bfloat16)
        scale = torch.zeros((3,), dtype=torch.float32)
        base = torch.zeros((mix,), dtype=torch.float32)
        good = torch.zeros((mix, k), dtype=torch.float32)
        bad_weights = {
            "bf16_dtype": good.bfloat16(),
            "wrong_n": torch.zeros((MIX, k), dtype=torch.float32),
            "wrong_k": torch.zeros((mix, k // 2), dtype=torch.float32),
            "non_contiguous": torch.zeros((mix, 2 * k), dtype=torch.float32)[:, :k],
        }
        platform = SimpleNamespace(is_sail=True, device_sm=89)
        for name, fn in bad_weights.items():
            with self.subTest(weight=name):
                with (
                    patch.object(kernels, "get_platform", return_value=platform),
                    patch.object(dg_entry, "tf32_hc_prenorm_gemm") as op,
                ):
                    with self.assertRaises(ValueError) as ctx:
                        kernels.hc_mix_stats_sinkhorn_deepgemm(
                            x, fn, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC2
                        )
                op.assert_not_called()
                # Explicit weight error (survives `python -O`); names the
                # contract and the expected shape.
                self.assertIn("contiguous FP32", str(ctx.exception))
                self.assertIn(f"({mix}, {k})", str(ctx.exception))
        # A valid weight passes the same check and reaches the single call.
        with (
            patch.object(kernels, "get_platform", return_value=platform),
            patch.object(dg_entry, "tf32_hc_prenorm_gemm") as op,
            patch.object(kernels, "_hc_mix_reduce_sinkhorn_kernel"),
        ):
            kernels.hc_mix_stats_sinkhorn_deepgemm(
                x, good, scale, base, ITERS, RMS_EPS, EPS, hc_mult=HC2
            )
        self.assertEqual(op.call_count, 1)

    def test_online_update_guard_exempts_parameter_alias(self):
        from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        torch = self.torch

        class Layer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hc_mult = HC2
                self.hidden_size = HIDDEN
                self.hc_attn_fn = torch.nn.Parameter(torch.randn((MIX2, K2)))
                self.hc_ffn_fn = torch.nn.Parameter(torch.randn((MIX2, K2)))

        layer = Layer()
        with patch.object(hooks, "_sail_single_call_supported", return_value=True):
            hooks._build_tf32_parts(layer)
        # The single-call cache is the parameter's own storage, not a copy.
        self.assertEqual(
            layer._hc_attn_tf32_parts.data_ptr(), layer.hc_attn_fn.data_ptr()
        )
        self.assertEqual(
            layer._hc_ffn_tf32_parts.data_ptr(), layer.hc_ffn_fn.data_ptr()
        )

        def rejected():
            error = _unsupported_derived_weight_cache_error(layer)
            self.assertIsNotNone(error)
            self.assertIn("compensated mHC", error)

        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            # Verified parameter aliases keep online updates supported: an
            # in-place loader write is visible through the cache.
            self.assertIsNone(_unsupported_derived_weight_cache_error(layer))
            attn_alias = layer._hc_attn_tf32_parts
            with torch.no_grad():
                layer.hc_attn_fn.add_(1.0)
            self.assertTrue(torch.equal(attn_alias, layer.hc_attn_fn.data))

            # A same-shape FP32 clone is a derived copy, not an alias.
            layer._hc_attn_tf32_parts = attn_alias.clone()
            rejected()

            # A same-storage view with a different shape/stride is not a full
            # alias either.
            layer._hc_attn_tf32_parts = layer.hc_attn_fn.data[:, : K2 // 2]
            rejected()

            # hi/lo compensated tuples stay rejected.
            layer._hc_attn_tf32_parts = split_tf32_hc_weight(layer.hc_attn_fn.data)
            rejected()

            # BF16 derived splits stay rejected even alongside valid aliases.
            layer._hc_attn_tf32_parts = attn_alias
            layer._hc_attn_bf16_parts = (torch.zeros((MIX2, K2)),)
            rejected()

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

    def test_sm80_hi_lo_small_rows_fall_back_to_triton(self):
        # The 890 single-call ABI dropped its row gate (covered by the
        # test_small_rows_* single-call tests); the 810E compensated hi/lo tuple
        # keeps its existing small-row crossover to Triton.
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
        for rows in (63, 512, 1023):
            with self.subTest(rows=rows):
                x, fn, scale, base = self.make_inputs(rows)
                holder = SimpleNamespace(
                    hc_attn_fn=fn,
                    hc_ffn_fn=fn,
                    hc_mult=HC,
                    hidden_size=HIDDEN,
                )
                hooks._build_tf32_parts(holder)
                tf32_parts = holder._hc_attn_tf32_parts
                self.assertIsInstance(tf32_parts, tuple)
                hc = model_mhc.HcSubLayer(
                    model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
                    fn,
                    scale,
                    base,
                    SimpleNamespace(),
                    tf32_parts,
                    None,
                )
                with (
                    envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
                    torch.no_grad(),
                ):
                    with (
                        patch.object(
                            kernels, "hc_mix_stats_sinkhorn_deepgemm"
                        ) as deepgemm,
                        patch.object(
                            kernels, "hc_mix_stats", wraps=kernels.hc_mix_stats
                        ) as triton,
                    ):
                        actual = model_mhc.mix_stats(
                            hc,
                            x.view(rows, HC, HIDDEN),
                            forward_mode=ForwardMode.EXTEND,
                        )
                deepgemm.assert_not_called()
                self.assertEqual(
                    triton.call_count, 1 if torch.version.cuda is not None else 0
                )
                self.assert_triplet_close(
                    actual, self.reference(x, fn, scale, base), 5e-5
                )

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
        self.assertEqual(triton.call_count, 1 if torch.version.cuda is not None else 0)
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
                    # Real weight-cache builder: SM80 yields the (high, low) tuple
                    # for the baseline (hc_mult=4, hidden=5120) shape.
                    holder = SimpleNamespace(
                        hc_attn_fn=fn,
                        hc_ffn_fn=fn,
                        hc_mult=HC,
                        hidden_size=HIDDEN,
                    )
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

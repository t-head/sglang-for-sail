"""PPU acceptance for the fused hc_combine_norm dispatch on SAIL.

On SAIL SM89+ the mHC combine must fuse the pre-weighted collapse and RMSNorm
through ``hc_combine_norm``, while quantized callers, batch-invariant mode, and
a forced fused-op backend keep the native ``mhc_combine`` + RMSNorm fallback.

Run on PPU SM89+; skips elsewhere (including 810E).
"""

import unittest

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

HIDDEN = 5120
HC = 4
RMS_EPS = 1e-6


class TestMhcCombineNormPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() < 89:
            raise unittest.SkipTest("SAIL SM89+ is required")
        cls.torch = torch

    def make_inputs(self, rows, seed):
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models import deepseek_v4_mhc as model_mhc

        torch = self.torch
        torch.manual_seed(seed + rows)
        x = torch.randn(rows, HC, HIDDEN, device="cuda", dtype=torch.bfloat16)
        pre = torch.rand(rows, HC, device="cuda")
        norm = RMSNorm(HIDDEN, eps=RMS_EPS).cuda().bfloat16()
        # Non-constant weights so a wrong weight index cannot pass unnoticed.
        with torch.no_grad():
            norm.weight.copy_(1.0 + 0.2 * torch.randn(HIDDEN, device="cuda"))
        hc = model_mhc.HcSubLayer(
            model_mhc.HcConfig(HC, 20, 1e-6, RMS_EPS, HIDDEN, True, False),
            None,
            None,
            None,
            norm,
        )
        return hc, x, pre, norm

    def reference(self, x, pre, norm):
        from sglang.kernels.ops.layernorm.mhc import mhc_combine

        return norm(mhc_combine(x.flatten(1), pre, HC, x.dtype))

    def spy_on_fused(self):
        from sglang.kernels.ops.layernorm import hc_combine_norm as fused_mod

        calls = []
        original = fused_mod.hc_combine_norm

        def spy(*args, **kwargs):
            calls.append(args[0].shape[0])
            return original(*args, **kwargs)

        fused_mod.hc_combine_norm = spy
        self.addCleanup(setattr, fused_mod, "hc_combine_norm", original)
        return calls

    def forbid_fused(self):
        from sglang.kernels.ops.layernorm import hc_combine_norm as fused_mod

        def fail(*args, **kwargs):
            raise AssertionError("this dispatch must not reach a fused combine")

        for name in ("hc_combine_norm", "hc_combine_norm_mxfp8"):
            original = getattr(fused_mod, name)
            setattr(fused_mod, name, fail)
            self.addCleanup(setattr, fused_mod, name, original)

    def assert_matches_reference(self, actual, x, pre, norm):
        self.torch.testing.assert_close(
            actual, self.reference(x, pre, norm), rtol=1 / 128, atol=1e-5
        )

    def test_fused_dispatch_matches_native_reference(self):
        from sglang.srt.models import deepseek_v4_mhc as model_mhc

        torch = self.torch
        for rows in (0, 1, 4, 16, 32, 64, 4096):
            with self.subTest(rows=rows), torch.no_grad():
                hc, x, pre, norm = self.make_inputs(rows, seed=139)
                calls = self.spy_on_fused()
                actual = model_mhc.combine(hc, model_mhc.HcState(x, pre))
                if rows == 0:
                    self.assertEqual(calls, [])
                    self.assertEqual(actual.shape, (0, HIDDEN))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    continue
                self.assertEqual(calls, [rows])
                self.assert_matches_reference(actual, x, pre, norm)

    def test_quantized_caller_replays_native_combine(self):
        from sglang.srt.models import deepseek_v4_mhc as model_mhc

        torch = self.torch
        for rows in (0, 1, 4, 64, 4096):
            with self.subTest(rows=rows), torch.no_grad():
                hc, x, pre, norm = self.make_inputs(rows, seed=239)
                self.forbid_fused()
                quantized = []
                actual = model_mhc.combine(hc, model_mhc.HcState(x, pre), quantized)
                self.assertEqual(quantized, [])
                if rows == 0:
                    self.assertEqual(actual.shape, (0, HIDDEN))
                    self.assertEqual(actual.dtype, torch.bfloat16)
                    continue
                self.assert_matches_reference(actual, x, pre, norm)

    def test_batch_invariant_mode_keeps_native_fallback(self):
        from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.runtime_context import get_context

        torch = self.torch
        for rows in (1, 64, 4096):
            with self.subTest(rows=rows), torch.no_grad():
                hc, x, pre, norm = self.make_inputs(rows, seed=339)
                calls = self.spy_on_fused()
                # The native RMSNorm fallback reads the exec config, so publish
                # a scoped dummy config with the fsdp RL target and restore it.
                with (
                    get_context().override_server_args(rl_on_policy_target="fsdp"),
                    set_batch_invariant_mode(True),
                ):
                    actual = model_mhc.combine(hc, model_mhc.HcState(x, pre))
                    self.assertEqual(calls, [])
                    self.assert_matches_reference(actual, x, pre, norm)

    def test_forced_torch_backend_keeps_native_fallback(self):
        from sglang.kernels.fused_op import (
            get_fused_op_backend,
            set_fused_op_backend,
        )
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.environ import envs
        from sglang.srt.models import deepseek_v4_mhc as model_mhc

        torch = self.torch
        previous = get_fused_op_backend()
        for rows in (1, 16, 64, 4096):
            with self.subTest(rows=rows), torch.no_grad():
                hc, x, pre, norm = self.make_inputs(rows, seed=439)
                calls = self.spy_on_fused()
                with envs.SGLANG_FORCE_FUSED_OP_BACKEND.override("torch"):
                    set_fused_op_backend(KernelBackend.TORCH)
                    try:
                        actual = model_mhc.combine(hc, model_mhc.HcState(x, pre))
                    finally:
                        set_fused_op_backend(previous)
                self.assertEqual(calls, [])
                self.assert_matches_reference(actual, x, pre, norm)


if __name__ == "__main__":
    unittest.main()

"""Verify SAIL mHC coefficients, the upstream TF32 guard and SM89 decode paths."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

HIDDEN = 5120
HC = 4
ITERS = 10
RMS_EPS = 1e-6
EPS = 1e-6


class TestMhcPrenormPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() // 10 != 8:
            raise unittest.SkipTest("SAIL SM89+ is required")
        cls.torch = torch

    def make_inputs(self, rows):
        torch = self.torch
        torch.manual_seed(9061 + rows)
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        x = rand((rows, HC * HIDDEN)).bfloat16()
        fn = rand((24, HC * HIDDEN)) * 0.02
        scale = torch.tensor([0.5, 0.25, 0.25], device="cuda")
        base = rand((24,))
        return x, fn, scale, base

    def reference(self, x, fn, scale, base):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats,
            hc_split_sinkhorn,
        )

        mixes = hc_mix_stats(x, fn, RMS_EPS).unsqueeze(1)
        pre, post, comb = hc_split_sinkhorn(mixes, scale, base, HC, ITERS, EPS)
        return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)

    def assert_triplet_close(self, actual, expected):
        torch = self.torch
        for name, got, want in zip(("pre", "post", "comb"), actual, expected):
            with self.subTest(output=name):
                self.assertEqual(got.shape, want.shape)
                self.assertTrue(torch.isfinite(got).all().item())
                got, want = got.double(), want.double()
                diff = (
                    (got - want).square().sum()
                    / (got.square() + want.square()).sum().clamp_min(1e-30)
                ).item()
                self.assertLess(diff, 5e-5)

    def test_upstream_guard_avoids_tf32_parts(self):
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch
        fn = torch.randn((24, HC * HIDDEN), device="cuda")
        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn)
        hooks._build_tf32_parts(layer)
        self.assertFalse(hasattr(layer, "_hc_attn_tf32_parts"))
        self.assertFalse(hasattr(layer, "_hc_ffn_tf32_parts"))

    def test_dispatch_respects_upstream_tf32_guard_on_ppu(self):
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
            kernels.split_tf32_hc_weight(fn),
            None,
        )

        with (
            patch.object(kernels, "hc_mix_stats_sinkhorn_deepgemm") as unsupported,
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            torch.no_grad(),
        ):
            actual = model_mhc._mix_stats_impl(hc, x.view(1024, HC, HIDDEN))
        unsupported.assert_not_called()
        self.assert_triplet_close(actual, self.reference(x, fn, scale, base))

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
            (ForwardMode.EXTEND, 4096, "hc_mix_stats"),
        ):
            with self.subTest(mode=mode, rows=rows), self.torch.no_grad():
                x, fn, scale, base = self.make_inputs(rows)
                hc = model_mhc.HcSubLayer(
                    model_mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
                    fn,
                    scale,
                    base,
                    SimpleNamespace(),
                    kernels.split_tf32_hc_weight(fn),
                    kernels.split_bf16_hc_weight(fn),
                )
                with patch.object(
                    kernels, kernel, wraps=getattr(kernels, kernel)
                ) as op:
                    actual = model_mhc.mix_stats(
                        hc, x.view(rows, HC, HIDDEN), forward_mode=mode
                    )
                op.assert_called_once()
                self.assert_triplet_close(actual, self.reference(x, fn, scale, base))


if __name__ == "__main__":
    unittest.main()

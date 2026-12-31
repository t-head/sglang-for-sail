"""PPU acceptance for the independent mHC prenorm projections.

Check both single-split DeepGEMM and V900P BF16x3 projections against
the Triton ``hc_mix_stats`` + ``hc_split_sinkhorn`` coefficients.

Run on PPU SM89+. Only TF32 tests require DeepGEMM prenorm support.
"""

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
        from sglang.srt.utils import get_device_sm, is_sail

        cls.sm = get_device_sm() if is_sail() else 0
        if cls.sm // 10 != 8 and cls.sm != 90:
            raise unittest.SkipTest("SAIL SM89+ is required")
        cls.torch = torch

    def require_tf32(self):
        if self.sm == 90:
            self.skipTest("V900P uses BF16x3")
        from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

        if not ENABLE_JIT_DEEPGEMM:
            raise unittest.SkipTest("JIT DeepGEMM is required")
        import deep_gemm

        if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
            raise unittest.SkipTest("deep_gemm.tf32_hc_prenorm_gemm is required")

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

    def test_deepgemm_matches_triton_coefficients(self):
        self.require_tf32()
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
            split_tf32_hc_weight,
        )

        torch = self.torch
        with torch.no_grad():
            for rows in (1024, 4096, 16384):
                with self.subTest(rows=rows):
                    x, fn, scale, base = self.make_inputs(rows)
                    actual = hc_mix_stats_sinkhorn_deepgemm(
                        x,
                        split_tf32_hc_weight(fn),
                        scale,
                        base,
                        ITERS,
                        RMS_EPS,
                        EPS,
                    )
                    self.assert_triplet_close(
                        actual, self.reference(x, fn, scale, base)
                    )

    def test_build_tf32_parts(self):
        self.require_tf32()
        from sglang.kernels.ops.layernorm.mhc import (
            ppu_single_call_hc_prenorm_supported,
        )
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )

        torch = self.torch
        fn = torch.randn((24, HC * HIDDEN), device="cuda")
        layer = SimpleNamespace(hc_attn_fn=fn, hc_ffn_fn=fn)
        hooks._build_tf32_parts(layer)
        if ppu_single_call_hc_prenorm_supported():
            self.assertEqual(layer._hc_attn_tf32_parts.data_ptr(), fn.data_ptr())
            self.assertEqual(layer._hc_ffn_tf32_parts.data_ptr(), fn.data_ptr())
        else:
            high, low = layer._hc_attn_tf32_parts
            self.assertTrue(torch.equal(high + low, fn))

    def test_single_call_matches_triton_coefficients(self):
        self.require_tf32()
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
            ppu_single_call_hc_prenorm_supported,
        )
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint

        if not ppu_single_call_hc_prenorm_supported():
            self.skipTest("PPU SM89 is required")
        for rows in (1024, 4096, 16384):
            with self.subTest(rows=rows):
                x, fn, scale, base = self.make_inputs(rows)
                with patch.object(
                    entrypoint,
                    "tf32_hc_prenorm_gemm",
                    wraps=entrypoint.tf32_hc_prenorm_gemm,
                ) as gemm:
                    actual = hc_mix_stats_sinkhorn_deepgemm(
                        x, fn, scale, base, ITERS, RMS_EPS, EPS
                    )
                gemm.assert_called_once()
                self.assert_triplet_close(actual, self.reference(x, fn, scale, base))

    def test_v900p_prewarm(self):
        if self.sm != 90:
            self.skipTest("V900P is required")
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.models import deepseek_v4 as model
        from sglang.srt.models import deepseek_v4_mhc as mhc
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.apply_hooks()
        _, fn, scale, base = self.make_inputs(1)
        hc = mhc.HcSubLayer(
            mhc.HcConfig(HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False),
            fn,
            scale,
            base,
            None,
            bf16_parts=kernels.split_bf16_hc_weight(fn),
        )
        layer = SimpleNamespace(
            attn_hc=hc, hc_mult=HC, hidden_size=HIDDEN, hc_attn_fn=fn
        )
        runner = SimpleNamespace(
            model=SimpleNamespace(layers=[layer]), _mhc_prewarmed_at_load=False
        )
        with (
            envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(True),
            patch.object(model, "DeepseekV4DecoderLayer", SimpleNamespace),
            patch.object(model, "get_parallel") as parallel,
            patch.object(mhc, "post"),
            patch.object(kernels, "prewarm_mhc_pre") as generic,
            patch.object(
                kernels,
                "hc_mix_stats_sinkhorn_bf16x3",
                wraps=kernels.hc_mix_stats_sinkhorn_bf16x3,
            ) as project,
        ):
            self.assertFalse(kernels._use_deep_gemm_hc_prenorm())
            for _ in range(2):
                model.DeepseekV4ForCausalLM._prewarm_mhc_kernels(runner)
            generic.assert_not_called()
            self.assertEqual(
                [call.args[0].shape[0] for call in project.call_args_list], [1024, 4096]
            )
            parallel.return_value.tp_group.barrier.assert_called_once()

    def test_v900p_attention_and_ffn_bf16x3(self):
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (
            ppu_mhc_prenorm_hooks as hooks,
        )
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang.srt.runtime_context import get_platform

        if get_platform().device_sm != 90:
            self.skipTest("V900P is required")
        HookRegistry.apply_hooks()
        with envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True), self.torch.no_grad():
            for layer_id, rows in ((0, 1024), (14, 4096), (39, 2049)):
                x, fn, scale, base = self.make_inputs(rows)
                layer = SimpleNamespace(
                    config=SimpleNamespace(model_type="deepseek_v41"),
                    hc_pre_from_prev_sublayer=True,
                    hc_attn_fn=fn,
                    hc_ffn_fn=-fn,
                    _hc_attn_bf16_parts=None,
                    _hc_ffn_bf16_parts=None,
                    layer_id=layer_id,
                    _init_hyper_connections=lambda: None,
                )
                hooks._ppu_build_tf32_parts(lambda _: None, layer)
                for sublayer in ("attn", "ffn"):
                    weight = getattr(layer, f"hc_{sublayer}_fn")
                    hc = model_mhc.HcSubLayer(
                        model_mhc.HcConfig(
                            HC, ITERS, EPS, RMS_EPS, HIDDEN, True, False
                        ),
                        weight,
                        scale,
                        base,
                        SimpleNamespace(),
                        None,
                        getattr(layer, f"_hc_{sublayer}_bf16_parts"),
                    )
                    with (
                        self.subTest(layer=layer_id, sublayer=sublayer),
                        patch.object(
                            kernels,
                            "hc_mix_stats_sinkhorn_bf16x3",
                            wraps=kernels.hc_mix_stats_sinkhorn_bf16x3,
                        ) as project,
                    ):
                        actual = model_mhc._mix_stats_impl(hc, x.view(rows, HC, HIDDEN))
                        project.assert_called_once()
                        self.assert_triplet_close(
                            actual, self.reference(x, weight, scale, base)
                        )

    def test_dispatch_uses_deepgemm_on_other_ppus(self):
        self.require_tf32()
        from sglang.kernels.ops.layernorm import mhc as kernels
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.models import deepseek_v4_mhc as model_mhc
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang.srt.runtime_context import get_platform

        HookRegistry.apply_hooks()
        if get_platform().device_sm == 90:
            self.skipTest("V900P uses BF16x3")
        self.assertTrue(get_platform().is_ppu)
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

        calls = []
        original = kernels.hc_mix_stats_sinkhorn_deepgemm

        def spy(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        kernels.hc_mix_stats_sinkhorn_deepgemm = spy
        self.addCleanup(setattr, kernels, "hc_mix_stats_sinkhorn_deepgemm", original)
        with envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True), torch.no_grad():
            model_mhc._mix_stats_impl(hc, x.view(1024, HC, HIDDEN))
        self.assertEqual(len(calls), 1, "PPU must dispatch to the DeepGEMM path")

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

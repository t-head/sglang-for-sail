"""SAIL/PPU hardware accuracy, graph-replay reload, and validation tests for OnlineChannelwiseFp8LinearMethod."""

import os
import unittest
from unittest.mock import patch

# Disable full-range (16K M) DeepGEMM precompile during single-PPU unit tests.
os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")

import torch
import torch.nn as nn

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.quantization.online_channelwise_fp8 import (
    OnlineChannelwiseFp8LinearMethod,
    host_staged_reload_context,
    sail_enable_kimi_dense_fp8,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


def _device() -> torch.device:
    if not (is_sail() and torch.accelerator.is_available()):
        raise unittest.SkipTest("SAIL/PPU accelerator is required")
    if get_device_sm() < 89:
        raise unittest.SkipTest("SAIL SM >= 89 FP8 support is required")
    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        raise unittest.SkipTest("SAIL JIT DeepGEMM is required")
    return torch.accelerator.current_accelerator()


@unittest.skipUnless(
    is_sail()
    and torch.accelerator.is_available()
    and get_device_sm() >= 89
    and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM,
    "Requires SAIL/PPU SM >= 89 with JIT DeepGEMM (skip on SM80 / OAM-810E)",
)
class TestOnlineChannelwiseFp8(CustomTestCase):
    def test_quantize_apply_and_apply_into_accuracy_and_dtype_checks(self):
        device = _device()
        torch.manual_seed(42)
        for m_dim, n_dim, k_dim in (
            (16, 128, 256),
            (64, 1536, 3584),
            (256, 3584, 1792),
        ):
            with self.subTest(m=m_dim, n=n_dim, k=k_dim):
                layer = nn.Linear(
                    k_dim, n_dim, bias=False, device=device, dtype=torch.bfloat16
                )
                w_ref = layer.weight.detach().clone()
                qm = OnlineChannelwiseFp8LinearMethod()
                qm.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                self.assertTrue(hasattr(layer, "channel_scale"))

                x = torch.randn((m_dim, k_dim), device=device, dtype=torch.bfloat16)
                bias = torch.randn((n_dim,), device=device, dtype=torch.bfloat16)
                y = qm.apply(layer, x, bias=bias)
                y_ref = x @ w_ref.T + bias
                cos = torch.nn.functional.cosine_similarity(
                    y.float().flatten(), y_ref.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.995)

                # Non-contiguous output slice through apply_into.
                out_backing = torch.empty(
                    (m_dim, n_dim + 32), device=device, dtype=torch.bfloat16
                )
                out_view = out_backing[:, :n_dim]
                qm.apply_into(layer, x, out_view, bias=bias)
                self.assertTrue(torch.equal(out_view, y))

                # Empty token batch is a no-op.
                empty_out = torch.empty((0, n_dim), device=device, dtype=torch.bfloat16)
                ret = qm.apply_into(layer, x[:0], empty_out)
                self.assertIs(ret, empty_out)

        # Non-bfloat16 inputs or outputs must be rejected explicitly.
        layer = nn.Linear(128, 64, bias=False, device=device, dtype=torch.bfloat16)
        qm = OnlineChannelwiseFp8LinearMethod()
        qm.process_weights_after_loading(layer)
        x_fp16 = torch.randn((8, 128), device=device, dtype=torch.float16)
        x_bf16 = torch.randn((8, 128), device=device, dtype=torch.bfloat16)
        out_fp16 = torch.empty((8, 64), device=device, dtype=torch.float16)
        out_bf16 = torch.empty((8, 64), device=device, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "bfloat16 input"):
            qm.apply(layer, x_fp16)
        with self.assertRaisesRegex(ValueError, "bfloat16 input"):
            qm.apply_into(layer, x_fp16, out_bf16)
        with self.assertRaisesRegex(ValueError, "bfloat16 output"):
            qm.apply_into(layer, x_bf16, out_fp16)

    def test_host_staged_reload_preserves_pointers_and_graph_replay(self):
        device = _device()
        torch.manual_seed(7)

        class _SingleProj(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = nn.Linear(
                    512, 256, bias=False, device=device, dtype=torch.bfloat16
                )
                self.proj.quant_method = OnlineChannelwiseFp8LinearMethod()

        model = _SingleProj()
        layer = model.proj
        qm = layer.quant_method
        DefaultModelLoader.postprocess_weights(model, device)
        w_ptr = layer.weight.data_ptr()
        s_ptr = layer.channel_scale.data_ptr()

        # Capture once and replay across two host-staged disk reloads.
        static_x = torch.randn((16, 512), device=device, dtype=torch.bfloat16)
        static_out = torch.empty((16, 256), device=device, dtype=torch.bfloat16)
        # Warmup before capture
        qm.apply_into(layer, static_x, static_out)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            qm.apply_into(layer, static_x, static_out)
        torch.cuda.synchronize()

        for seed in (101, 202):
            torch.manual_seed(seed)
            new_w = torch.randn((256, 512), dtype=torch.bfloat16)
            with host_staged_reload_context(model, device):
                DefaultModelLoader.restore_weights_before_loading(model, device)
                self.assertEqual(layer.weight.device.type, "cpu")
                self.assertEqual(layer.weight.dtype, torch.bfloat16)
                layer.weight.data.copy_(new_w)
                DefaultModelLoader.postprocess_weights(model, device)

            self.assertEqual(layer.weight.device.type, device.type)
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(layer.weight.data_ptr(), w_ptr)
            self.assertEqual(layer.channel_scale.data_ptr(), s_ptr)
            self.assertFalse(qm.is_reload_staged_on_host(layer))

            static_out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            eager = qm.apply(layer, static_x)
            self.assertTrue(torch.equal(static_out, eager))
            y_ref = static_x @ new_w.to(device).T
            cos = torch.nn.functional.cosine_similarity(
                static_out.float().flatten(), y_ref.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.995)

    def test_apply_prequantized_and_kimi_k3_latent_norm_up_proj(self):
        from types import SimpleNamespace

        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.layers.layernorm import RMSNorm
        from sglang.srt.models.kimi_k3 import KimiK3MoE

        device = _device()
        torch.manual_seed(23)
        k_dim, n_dim = 3584, 7168

        class _ReplicatedOnlineLinear(nn.Module):
            def __init__(self, *, with_bias: bool, skip_bias_add: bool = False):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.randn((n_dim, k_dim), device=device, dtype=torch.bfloat16)
                    * 0.02,
                    requires_grad=False,
                )
                self.bias = (
                    nn.Parameter(
                        torch.randn((n_dim,), device=device, dtype=torch.bfloat16)
                        * 0.05,
                        requires_grad=False,
                    )
                    if with_bias
                    else None
                )
                self.skip_bias_add = skip_bias_add
                self.quant_method = OnlineChannelwiseFp8LinearMethod()
                self.quant_method.process_weights_after_loading(self)

            def forward(self, x):
                bias = None if self.skip_bias_add else self.bias
                return self.quant_method.apply(self, x, bias=bias), (
                    self.bias if self.skip_bias_add else None
                )

        # 1. Direct apply_prequantized parity (2D, 3D, with/without bias, empty).
        for with_bias in (False, True):
            layer = _ReplicatedOnlineLinear(with_bias=with_bias)
            qm = layer.quant_method
            for shape in ((16, k_dim), (2, 8, k_dim)):
                x = torch.randn(shape, device=device, dtype=torch.bfloat16)
                expected = qm.apply(layer, x, bias=layer.bias)
                q, scale = sglang_per_token_quant_fp8(x.reshape(-1, k_dim))
                actual = qm.apply_prequantized(
                    layer, q, scale, (*shape[:-1], n_dim), bias=layer.bias
                )
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(actual, expected))

            empty_q = torch.empty((0, k_dim), device=device, dtype=torch.float8_e4m3fn)
            empty_s = torch.empty((0, 1), device=device, dtype=torch.float32)
            empty_out = qm.apply_prequantized(
                layer, empty_q, empty_s, (0, n_dim), bias=layer.bias
            )
            self.assertEqual(empty_out.shape, (0, n_dim))
            self.assertEqual(empty_out.dtype, torch.bfloat16)

        # 2. KimiK3MoE._latent_norm_up_proj fused path parity (with/without bias,
        # skip_bias_add, 3D input, and misaligned row stride).
        norm = RMSNorm(k_dim, eps=1e-6).to(device=device, dtype=torch.bfloat16)
        norm.weight.data.copy_(
            torch.randn((k_dim,), device=device, dtype=torch.bfloat16) * 0.1 + 1.0
        )
        for with_bias, skip_bias_add in (
            (False, False),
            (True, False),
            (True, True),
        ):
            up_proj = _ReplicatedOnlineLinear(
                with_bias=with_bias, skip_bias_add=skip_bias_add
            )
            owner = SimpleNamespace(
                routed_expert_norm=norm,
                routed_expert_up_proj=up_proj,
            )
            owner._latent_norm = lambda value: KimiK3MoE._latent_norm(owner, value)

            for x in (
                torch.randn((16, k_dim), device=device, dtype=torch.bfloat16),
                torch.randn((2, 8, k_dim), device=device, dtype=torch.bfloat16),
                torch.randn((4, k_dim + 1), device=device, dtype=torch.bfloat16)[
                    :, :k_dim
                ],
            ):
                fused_out = KimiK3MoE._latent_norm_up_proj(owner, x)
                ref_out, _ = up_proj(norm(x.contiguous()))
                self.assertEqual(fused_out.shape, ref_out.shape)
                cos = torch.nn.functional.cosine_similarity(
                    fused_out.float().flatten(), ref_out.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.9999)
                torch.testing.assert_close(fused_out, ref_out, rtol=2e-2, atol=2e-2)

        # 3. Fallback paths (no norm, non-online linear, empty batch, H % 16 != 0).
        up_proj = _ReplicatedOnlineLinear(with_bias=False)
        x_small = torch.randn((8, k_dim), device=device, dtype=torch.bfloat16)
        no_norm_owner = SimpleNamespace(
            routed_expert_norm=None, routed_expert_up_proj=up_proj
        )
        no_norm_owner._latent_norm = lambda value: KimiK3MoE._latent_norm(
            no_norm_owner, value
        )
        expected_no_norm, _ = up_proj(x_small)
        self.assertTrue(
            torch.equal(
                KimiK3MoE._latent_norm_up_proj(no_norm_owner, x_small), expected_no_norm
            )
        )

        empty_owner = SimpleNamespace(
            routed_expert_norm=norm, routed_expert_up_proj=up_proj
        )
        empty_owner._latent_norm = lambda value: KimiK3MoE._latent_norm(
            empty_owner, value
        )
        empty_x = torch.empty((0, k_dim), device=device, dtype=torch.bfloat16)
        empty_fused = KimiK3MoE._latent_norm_up_proj(empty_owner, empty_x)
        self.assertEqual(empty_fused.shape, (0, n_dim))

        unquant_proj = nn.Linear(
            k_dim, 64, bias=False, device=device, dtype=torch.bfloat16
        )

        class _WrapLinear(nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, inp):
                return self.inner(inp), None

        wrap_proj = _WrapLinear(unquant_proj)
        fallback_owner = SimpleNamespace(
            routed_expert_norm=norm, routed_expert_up_proj=wrap_proj
        )
        fallback_owner._latent_norm = lambda value: KimiK3MoE._latent_norm(
            fallback_owner, value
        )
        expected_fb, _ = wrap_proj(norm(x_small))
        self.assertTrue(
            torch.equal(
                KimiK3MoE._latent_norm_up_proj(fallback_owner, x_small), expected_fb
            )
        )

    def test_host_staged_reload_rolls_back_on_exception(self):
        device = _device()
        torch.manual_seed(11)

        class _TwoProjs(nn.Module):
            def __init__(self):
                super().__init__()
                self.proj0 = nn.Linear(
                    512, 256, bias=False, device=device, dtype=torch.bfloat16
                )
                self.proj1 = nn.Linear(
                    512, 256, bias=False, device=device, dtype=torch.bfloat16
                )
                self.proj0.quant_method = OnlineChannelwiseFp8LinearMethod()
                self.proj1.quant_method = OnlineChannelwiseFp8LinearMethod()

        model = _TwoProjs()
        layers = (model.proj0, model.proj1)
        DefaultModelLoader.postprocess_weights(model, device)
        w_ptrs = [layer.weight.data_ptr() for layer in layers]
        s_ptrs = [layer.channel_scale.data_ptr() for layer in layers]
        orig_weights = [layer.weight.detach().clone() for layer in layers]
        orig_scales = [layer.channel_scale.detach().clone() for layer in layers]
        x = torch.randn((8, 512), device=device, dtype=torch.bfloat16)
        before = [layer.quant_method.apply(layer, x).clone() for layer in layers]

        # 1. Failure during disk load before postprocess.
        with self.assertRaisesRegex(RuntimeError, "simulated disk failure"):
            with host_staged_reload_context(model, device):
                for layer in layers:
                    self.assertEqual(layer.weight.device.type, "cpu")
                    self.assertTrue(layer.quant_method.is_reload_staged_on_host(layer))
                raise RuntimeError("simulated disk failure")

        # 2. Failure mid-requantization after proj0 fully overwrote its device
        #    buffers and proj1 already overwrote its first tile.
        torch.manual_seed(99)
        new_w0 = torch.randn((256, 512), dtype=torch.bfloat16) * 3.0
        new_w1 = torch.randn((256, 512), dtype=torch.bfloat16) * 5.0
        from sglang.srt.layers.quantization import online_channelwise_fp8 as fp8_mod

        real_quant = fp8_mod.sglang_per_token_quant_fp8
        call_count = 0

        def _fail_on_fourth_tile(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            # With 2 tiles per layer, calls 1-2 finish proj0 and call 3 writes
            # tile 0 of proj1 before call 4 fails mid-layer.
            if call_count == 4:
                raise RuntimeError("simulated mid-tile requant failure")
            return real_quant(*args, **kwargs)

        with (
            patch.object(
                OnlineChannelwiseFp8LinearMethod, "_reload_tile_elements", 128 * 512
            ),
            patch.object(
                fp8_mod, "sglang_per_token_quant_fp8", side_effect=_fail_on_fourth_tile
            ),
            self.assertRaisesRegex(RuntimeError, "simulated mid-tile requant failure"),
        ):
            with host_staged_reload_context(model, device):
                DefaultModelLoader.restore_weights_before_loading(model, device)
                model.proj0.weight.data.copy_(new_w0)
                model.proj1.weight.data.copy_(new_w1)
                DefaultModelLoader.postprocess_weights(model, device)

        self.assertEqual(call_count, 4)
        for layer, w_ptr, s_ptr, orig_w, orig_s, y_before in zip(
            layers, w_ptrs, s_ptrs, orig_weights, orig_scales, before
        ):
            self.assertEqual(layer.weight.device.type, device.type)
            self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
            self.assertEqual(layer.weight.data_ptr(), w_ptr)
            self.assertEqual(layer.channel_scale.data_ptr(), s_ptr)
            self.assertFalse(layer.quant_method.is_reload_staged_on_host(layer))
            self.assertFalse(hasattr(layer, "_reload_fp8_weight"))
            self.assertFalse(hasattr(layer, "_reload_backup_fp8_weight"))
            self.assertFalse(hasattr(layer, "_reload_backup_channel_scale"))
            self.assertTrue(torch.equal(layer.weight.detach(), orig_w))
            self.assertTrue(torch.equal(layer.channel_scale.detach(), orig_s))
            self.assertTrue(torch.equal(layer.quant_method.apply(layer, x), y_before))

    def test_sail_enable_kimi_dense_fp8_selection_and_validation_rules(self):
        device = _device()

        class _DummyLinear(nn.Module):
            def __init__(self, out_f, in_f, dtype=torch.bfloat16):
                super().__init__()
                self.weight = nn.Parameter(
                    torch.empty((out_f, in_f), device=device, dtype=dtype)
                )
                self.quant_method = UnquantizedLinearMethod()

        block = nn.Module()
        block.q_proj = _DummyLinear(256, 512)
        block.o_proj = _DummyLinear(256, 512)
        block.routed_expert_up_proj = _DummyLinear(256, 512)
        block._gemm_ag_up_eligible = True
        block.indexer = nn.Module()
        block.indexer.q_proj = _DummyLinear(256, 512)
        # Recognized projection names with unsupported shapes/dtypes:
        block.small = nn.Module()
        block.small.q_proj = _DummyLinear(32, 512)
        block.unaligned = nn.Module()
        block.unaligned.o_proj = _DummyLinear(256, 500)
        block.fp16_wrap = nn.Module()
        block.fp16_wrap.gate_up_proj = _DummyLinear(256, 512, dtype=torch.float16)
        block.lm_head = _DummyLinear(256, 512)
        layers = nn.ModuleList([block])

        # Reject outside SAIL DeepGEMM.
        with (
            override_platform(is_sail=False),
            self.assertRaisesRegex(ValueError, "SAIL DeepGEMM"),
        ):
            sail_enable_kimi_dense_fp8(layers)

        # Reject when JIT DeepGEMM is disabled.
        with (
            patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False),
            self.assertRaisesRegex(ValueError, "ENABLE_JIT_DEEPGEMM"),
        ):
            sail_enable_kimi_dense_fp8(layers)

        # Reject when deterministic inference is enabled.
        det_override = get_context().override_server_args(
            enable_deterministic_inference=True
        )
        det_override.install()
        try:
            with self.assertRaisesRegex(ValueError, "deterministic"):
                sail_enable_kimi_dense_fp8(layers)
        finally:
            det_override.restore()

        with get_parallel().override(dcp_enabled=False, dcp_replicate_q_proj=False):
            sail_enable_kimi_dense_fp8(layers)

        self.assertIs(type(block.q_proj.quant_method), OnlineChannelwiseFp8LinearMethod)
        self.assertIs(type(block.o_proj.quant_method), OnlineChannelwiseFp8LinearMethod)
        self.assertIs(
            type(block.routed_expert_up_proj.quant_method),
            OnlineChannelwiseFp8LinearMethod,
        )
        self.assertFalse(block._gemm_ag_up_eligible)
        self.assertIs(type(block.indexer.q_proj.quant_method), UnquantizedLinearMethod)
        self.assertIs(type(block.small.q_proj.quant_method), UnquantizedLinearMethod)
        self.assertIs(
            type(block.unaligned.o_proj.quant_method), UnquantizedLinearMethod
        )
        self.assertIs(
            type(block.fp16_wrap.gate_up_proj.quant_method), UnquantizedLinearMethod
        )
        self.assertIs(type(block.lm_head.quant_method), UnquantizedLinearMethod)


if __name__ == "__main__":
    unittest.main()

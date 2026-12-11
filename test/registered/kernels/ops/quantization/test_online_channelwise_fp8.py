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

    def test_host_staged_reload_rolls_back_on_exception(self):
        device = _device()
        torch.manual_seed(11)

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
        x = torch.randn((8, 512), device=device, dtype=torch.bfloat16)
        before = qm.apply(layer, x).clone()

        with self.assertRaisesRegex(RuntimeError, "simulated disk failure"):
            with host_staged_reload_context(model, device):
                self.assertEqual(layer.weight.device.type, "cpu")
                self.assertTrue(qm.is_reload_staged_on_host(layer))
                raise RuntimeError("simulated disk failure")

        self.assertEqual(layer.weight.device.type, device.type)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.channel_scale.data_ptr(), s_ptr)
        self.assertFalse(qm.is_reload_staged_on_host(layer))
        self.assertFalse(hasattr(layer, "_reload_fp8_weight"))
        self.assertTrue(torch.equal(qm.apply(layer, x), before))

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

"""PPU hardware accuracy and reload-invariance tests for KimiPPUDenseFP8Method."""

import unittest

import torch
import torch.nn as nn

from sglang.srt.layers.quantization.kimi_ppu_fp8 import (
    KimiPPUDenseFP8Method,
    enable_kimi_dense_fp8,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


def _device() -> torch.device:
    if not (is_sail() and torch.accelerator.is_available()):
        raise unittest.SkipTest("PPU accelerator is required")
    return torch.accelerator.current_accelerator()


class TestKimiPPUDenseFP8(CustomTestCase):
    def test_quantize_apply_and_apply_into_accuracy(self):
        device = _device()
        torch.manual_seed(42)
        for m_dim, n_dim, k_dim in ((16, 128, 256), (64, 1536, 3584), (256, 3584, 1792)):
            with self.subTest(m=m_dim, n=n_dim, k=k_dim):
                layer = nn.Linear(k_dim, n_dim, bias=False, device=device, dtype=torch.bfloat16)
                w_ref = layer.weight.detach().clone()
                qm = KimiPPUDenseFP8Method()
                qm.process_weights_after_loading(layer)
                self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
                self.assertTrue(hasattr(layer, "ppu_channel_scale"))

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

    def test_device_and_host_staged_reload_preserve_pointers(self):
        device = _device()
        torch.manual_seed(7)
        layer = nn.Linear(512, 256, bias=False, device=device, dtype=torch.bfloat16)
        qm = KimiPPUDenseFP8Method()
        qm.process_weights_after_loading(layer)
        w_ptr = layer.weight.data_ptr()
        s_ptr = layer.ppu_channel_scale.data_ptr()

        # Device restore -> overwrite -> requantize preserves FP8 buffers in-place.
        qm.restore_weights_before_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        new_w = torch.randn((256, 512), device=device, dtype=torch.bfloat16)
        layer.weight.data.copy_(new_w)
        qm.process_weights_after_loading(layer)
        self.assertEqual(layer.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.ppu_channel_scale.data_ptr(), s_ptr)

        # Host-staged tiled reload preserves FP8 buffers in-place as well.
        qm.stage_reload_on_host(layer)
        self.assertEqual(layer.weight.device.type, "cpu")
        self.assertEqual(layer.weight.dtype, torch.bfloat16)
        new_w2 = torch.randn((256, 512), dtype=torch.bfloat16)
        layer.weight.data.copy_(new_w2)
        qm.finish_reload_from_host(layer, device)
        self.assertEqual(layer.weight.device.type, device.type)
        self.assertEqual(layer.weight.data_ptr(), w_ptr)
        self.assertEqual(layer.ppu_channel_scale.data_ptr(), s_ptr)

        x = torch.randn((16, 512), device=device, dtype=torch.bfloat16)
        y = qm.apply(layer, x)
        y_ref = x @ new_w2.to(device).T
        cos = torch.nn.functional.cosine_similarity(
            y.float().flatten(), y_ref.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.995)

    def test_enable_kimi_dense_fp8_selection_rules(self):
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
        block.indexer = nn.Module()
        block.indexer.q_proj = _DummyLinear(256, 512)
        block.small_proj = _DummyLinear(32, 512)
        block.lm_head = _DummyLinear(256, 512)
        layers = nn.ModuleList([block])

        with get_parallel().override(dcp_enabled=False, dcp_replicate_q_proj=False):
            enable_kimi_dense_fp8(layers)
        self.assertIsInstance(block.q_proj.quant_method, KimiPPUDenseFP8Method)
        self.assertIsInstance(block.o_proj.quant_method, KimiPPUDenseFP8Method)
        self.assertIsInstance(block.indexer.q_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(block.small_proj.quant_method, UnquantizedLinearMethod)
        self.assertIsInstance(block.lm_head.quant_method, UnquantizedLinearMethod)


if __name__ == "__main__":
    unittest.main()

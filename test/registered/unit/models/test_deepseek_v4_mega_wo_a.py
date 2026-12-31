"""SAIL MegaAttention projection and padded query/sink contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.deepseek_v4_mega_backend import prepare_sail_wo_a
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMegaWoA(CustomTestCase):
    def setUp(self):
        self.groups, self.rank, self.dim = 2, 4, 4096
        self.weight = (
            torch.arange(8 * self.dim).reshape(8, self.dim).remainder(31) - 15
        ).to(torch.float8_e4m3fn)
        self.scale = torch.arange(1, 9, dtype=torch.float32).view(8, 1) / 128

    def assert_prepared(self, weight, scale):
        actual_w, actual_s = prepare_sail_wo_a(weight, scale, self.groups, self.rank)
        # Independent column-index oracle: [head, tile, lane] -> [tile, head, lane].
        cols = torch.tensor(
            [
                head * 512 + tile * 32 + lane
                for tile in range(16)
                for head in range(8)
                for lane in range(32)
            ]
        )
        expected = self.weight.view(torch.uint8)[:, cols].reshape(
            self.groups, self.rank, self.dim
        )
        self.assertTrue(torch.equal(actual_w.view(torch.uint8), expected))
        self.assertTrue(
            torch.equal(actual_s, self.scale.reshape(self.groups, self.rank, 1))
        )
        self.assertNotEqual(actual_s.data_ptr(), scale.data_ptr())
        self.assertNotEqual(actual_w.data_ptr(), weight.data_ptr())

    def test_checkpoint_and_processed_layouts(self):
        for name, weight, scale in (
            ("checkpoint", self.weight, self.scale),
            ("transpose_view", self.weight.t(), self.scale.t()),
            ("transpose_contiguous", self.weight.t().contiguous(), self.scale.t()),
        ):
            with self.subTest(layout=name):
                self.assert_prepared(weight, scale)

    def test_strided_checkpoint_and_processed_layouts(self):
        storage = torch.empty(8, self.dim * 2, dtype=torch.uint8)
        storage[:, ::2].copy_(self.weight.view(torch.uint8))
        weight = storage[:, ::2].view(torch.float8_e4m3fn)
        for processed in (False, True):
            with self.subTest(processed=processed):
                self.assert_prepared(weight.t() if processed else weight, self.scale)

    def test_square_checkpoint_and_transpose_view(self):
        # Both orientations have the same shape: removing every stride check
        # would silently treat a transpose view as checkpoint rows.
        self.groups, self.rank = 4, 1024
        rows = self.groups * self.rank
        row = torch.arange(rows, dtype=torch.int16)[:, None]
        col = torch.arange(self.dim, dtype=torch.int16)[None]
        self.weight = ((3 * row + col).remainder(31) - 15).to(torch.float8_e4m3fn)
        self.scale = torch.arange(1, rows + 1, dtype=torch.float32).view(rows, 1)
        for processed in (False, True):
            with self.subTest(processed=processed):
                self.assert_prepared(
                    self.weight.t() if processed else self.weight, self.scale
                )

    def test_fp8_does_not_requantize(self):
        with patch(
            "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
            side_effect=AssertionError("FP8 weights must not be requantized"),
        ):
            self.assert_prepared(self.weight, self.scale)

    def test_missing_or_non_channelwise_scales_fail(self):
        for scale in (None, torch.ones(1), torch.ones(8, 32), self.scale.bfloat16()):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "one FP32 weight_scale"):
                    prepare_sail_wo_a(self.weight, scale, 2, 4)

    def test_invalid_weight_layout_fails(self):
        for weight in (self.weight[:, :2048], self.weight[:4], self.weight.int()):
            with self.subTest(shape=weight.shape, dtype=weight.dtype):
                with self.assertRaises(ValueError):
                    prepare_sail_wo_a(weight, self.scale, 2, 4)

    def test_setup_reload_preserves_graph_buffer_addresses(self):
        layer = SimpleNamespace(
            use_mega_attention=True,
            n_local_heads=8,
            n_local_groups=self.groups,
            o_lora_rank=self.rank,
            wo_a=SimpleNamespace(weight=self.weight.clone(), weight_scale=self.scale),
            mega_wo_a=None,
        )
        with patch.object(deepseek_v4, "_is_sail", True):
            deepseek_v4.MQALayer.setup_mega_attention(layer)
            ptrs = tuple(t.data_ptr() for t in layer.mega_wo_a)
            layer.wo_a.weight = self.weight.t()
            layer.wo_a.weight_scale = self.scale.t() * 2
            deepseek_v4.MQALayer.setup_mega_attention(layer)
        self.assertEqual(ptrs, tuple(t.data_ptr() for t in layer.mega_wo_a))
        self.assertTrue(
            torch.equal(layer.mega_wo_a[1], self.scale.reshape(2, 4, 1) * 2)
        )
        self.assertEqual(layer.mega_wo_a_recipe, (1, 1, 4096))


class TestMegaSink(CustomTestCase):
    def test_sail_mega_sink_matches_packed_query_heads(self):
        """TP-local queries padded to the global width must not use a global sink."""
        global_heads = 64
        for tp_size in (1, 4):
            local_heads = global_heads // tp_size
            for rank in range(tp_size):
                with self.subTest(tp_size=tp_size, rank=rank):
                    layer = deepseek_v4.MQALayer.__new__(deepseek_v4.MQALayer)
                    torch.nn.Module.__init__(layer)
                    layer.n_heads = global_heads
                    layer.n_local_heads = local_heads
                    layer.attn_tp_size = tp_size
                    layer.attn_tp_rank = rank
                    layer.attn_sink = torch.nn.Parameter(
                        torch.arange(1, global_heads + 1, dtype=torch.float32),
                        requires_grad=False,
                    )
                    layer._attn_sink_local = None
                    layer.mega_wq_b_permuted = False
                    # Observe the real pack/dispatch boundary without a PPU kernel.
                    layer._mega_core = lambda q, sink, *args, **kwargs: (q, sink)
                    backend = SimpleNamespace(packed_query_buffer=lambda **kwargs: None)
                    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
                    q = torch.arange(local_heads * 512, dtype=torch.float32).view(
                        1, local_heads, 512
                    )
                    expected = torch.zeros(global_heads)
                    start = rank * local_heads
                    expected[:local_heads] = layer.attn_sink[
                        start : start + local_heads
                    ]

                    with patch.object(deepseek_v4, "_is_sail", True):
                        packed, sink = layer._forward_mega(
                            q, global_heads, layer.attn_sink, batch, backend
                        )
                        self.assertTrue(torch.equal(sink, expected))
                        unpacked = packed.view(1, 32, global_heads, 16).transpose(1, 2)
                        self.assertTrue(
                            torch.equal(unpacked[:, :local_heads].reshape_as(q), q)
                        )
                        self.assertEqual(unpacked[:, local_heads:].count_nonzero(), 0)

                        # The local sink may be captured in a graph. A reload
                        # must update the useful entries without changing its address.
                        ptr = sink.data_ptr()
                        layer.attn_sink.data.add_(10)
                        layer.refresh_attn_sink_cache()
                        _, refreshed = layer._forward_mega(
                            q, global_heads, layer.attn_sink, batch, backend
                        )
                        expected[:local_heads] += 10
                        self.assertEqual(refreshed.data_ptr(), ptr)
                        self.assertTrue(torch.equal(refreshed, expected))


if __name__ == "__main__":
    unittest.main()

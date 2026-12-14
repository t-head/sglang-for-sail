"""Bitwise parity for Draft BF16 RoPE followed by direct E4M3FN output."""

import unittest

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestDraftQRopeFP8(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not (
            is_sail_runtime()
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (8, 9)
        ):
            self.skipTest("Requires PPU SM89")

    def test_graph_replay(self):
        x = torch.randn((192, 64, 512), dtype=torch.bfloat16, device="cuda")
        pos = torch.arange(192, device="cuda", dtype=torch.int32) // 3
        angle = torch.randn((96, 32), dtype=torch.float32, device="cuda")
        freqs = torch.complex(angle.cos(), angle.sin())
        baseline = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        fused = torch.empty_like(baseline)

        def run():
            fused_q_norm_rope(x, baseline, None, freqs, pos)
            fused_q_norm_rope(x, fused, None, freqs, pos, allow_direct_fp8=True)

        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for offset in (1, 9, 19):
            x.normal_()
            pos.add_(offset)
            graph.replay()
            self.assertTrue(
                torch.equal(baseline.view(torch.uint8), fused.view(torch.uint8))
            )

    def test_saturating_copy_edges(self):
        # Exhaust every BF16 encoding in nonrotated columns, where the
        # reference is exactly the PPU BF16 -> FP8 tensor copy.
        raw = torch.arange(1 << 16, dtype=torch.int32, device="cuda").to(torch.int16)
        x = torch.zeros((1, 148, 512), dtype=torch.bfloat16, device="cuda")
        expanded = torch.zeros((148 * 448,), dtype=torch.bfloat16, device="cuda")
        expanded[: raw.numel()].copy_(raw.view(torch.bfloat16))
        x[0, :, :448] = expanded.view(148, 448)
        freqs = torch.ones((1, 32), dtype=torch.complex64, device="cuda")
        pos = torch.zeros((1,), dtype=torch.int64, device="cuda")
        baseline = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        fused = torch.empty_like(baseline)
        fused_q_norm_rope(x, baseline, None, freqs, pos)
        fused_q_norm_rope(x, fused, None, freqs, pos, allow_direct_fp8=True)
        self.assertTrue(
            torch.equal(baseline.view(torch.uint8), fused.view(torch.uint8))
        )


if __name__ == "__main__":
    unittest.main()

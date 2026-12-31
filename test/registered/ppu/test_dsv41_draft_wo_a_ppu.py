"""Keep the Draft wo_a layout and BF16 values stable under Graph replay."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.srt.models import deepseek_v4_dspark as dspark
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestDSV41DraftWoA(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not (is_sail_runtime() and torch.cuda.get_device_capability() == (8, 9)):
            self.skipTest("Requires PPU SM89")

    @torch.inference_mode()
    def test_token_major_graph_replay(self):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        w = torch.randn((8, 1024, 4096), **kw)
        for rows in (1, 24, 192, 256):
            with self.subTest(rows=rows):
                x = torch.randn((rows, 8, 4096), **kw)

                def run():
                    return dspark._apply_dspark_wo_a(
                        x, w, is_dsv41=True, is_decode=False, is_target_verify=True
                    )

                with patch.object(
                    dspark, "_apply_wo_a_bf16_matmul", side_effect=AssertionError
                ):
                    warm = run()
                    self.assertTrue(warm.is_contiguous())
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        result = run()
                self.assertTrue(result.is_contiguous())
                for std in (0.25, 0.75, 1.0):
                    x.normal_(std=std)
                    graph.replay()
                    expected = torch.einsum("tgd,grd->tgr", x, w).reshape(rows, -1)
                    self.assertTrue(torch.equal(result.view(rows, -1), expected))

    def test_unvalidated_inputs_use_fallback(self):
        kw = dict(device="cuda", dtype=torch.bfloat16)
        w = torch.empty((8, 1024, 4096), **kw)
        x = torch.empty((257, 8, 4096), **kw)
        for view, weight, dsv41, verify in (
            (x, w, True, True),
            (x[:24], w, True, False),
            (x[:24], w, False, True),
            (x[:48:2], w, True, True),
            (x[:24, :4], w[:4], True, True),
        ):
            with patch.object(dspark, "_apply_wo_a_bf16_matmul") as fallback:
                self.assertIs(
                    dspark._apply_dspark_wo_a(
                        view,
                        weight,
                        is_dsv41=dsv41,
                        is_decode=False,
                        is_target_verify=verify,
                    ),
                    fallback.return_value,
                )


if __name__ == "__main__":
    unittest.main()

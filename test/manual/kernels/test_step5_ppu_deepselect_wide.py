"""PPU smoke regression for wide Step5 DeepSelect scores and graph replay.

Run with SGLANG_SAIL_USE_DEEPSELECT=1 and the extended DeepSelect SAIL wheel.
"""

import unittest

import torch

from sglang.kernels.ops.attention.step5.selection_ppu import (
    allocate_step5_ppu_selector_workspace,
    step5_select_regions_ppu,
)
from sglang.test.test_utils import CustomTestCase


class TestStep5PpuDeepSelectWide(CustomTestCase):
    def test_unsupported_width_falls_back(self):
        workspace = allocate_step5_ppu_selector_workspace(
            rows=16,
            width=262145,
            device=torch.device("cuda"),
        )
        self.assertFalse(workspace.deepselect)

    def check_result(self, scores, lengths, output):
        for row, length in enumerate(lengths.cpu().tolist()):
            count = min(length, 512)
            indices = output[row, :count].long()
            self.assertEqual(indices.unique().numel(), count)
            if count:
                self.assertTrue(bool(((indices >= 0) & (indices < length)).all()))
                expected = scores[row, :length].topk(count).values.sort().values
                actual = scores[row, indices].sort().values
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(bool((output[row, count:] == -1).all()))

    def test_wide_rows_and_graph(self):
        torch.manual_seed(42)
        rows = 16
        for width in (131072, 131073, 131080, 147456, 262144):
            # Exercise contiguous odd strides and misaligned row bases, plus
            # aligned strides on the wide route that must avoid bounded kernels.
            for shifted in (False, True):
                with self.subTest(width=width, shifted=shifted):
                    storage = torch.randn(rows * width + int(shifted), device="cuda")
                    scores = storage[int(shifted) :].view(rows, width)
                    lengths = torch.tensor(
                        [0, 1, 511, 512, 513, 621, 4096, 10241] * 2,
                        device="cuda",
                        dtype=torch.int32,
                    )
                    workspace = allocate_step5_ppu_selector_workspace(
                        rows=rows,
                        width=width,
                        device=scores.device,
                    )
                    self.assertTrue(workspace.deepselect, "unexpected radix fallback")
                    # Invalid tails may contain stale NaNs; only end[row] is live.
                    columns = torch.arange(width, device="cuda")
                    scores.masked_fill_(
                        columns[None, :] >= lengths[:, None], float("nan")
                    )
                    select = lambda: step5_select_regions_ppu(
                        scores,
                        history_lengths=lengths,
                        workspace=workspace,
                    )
                    output = select()
                    self.check_result(scores, lengths, output)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        select()
                    # Replay must read updated ends through the same pointers,
                    # including full-width histories above the previous limit.
                    scores.normal_()
                    lengths.fill_(width)
                    graph.replay()
                    torch.cuda.synchronize()
                    self.check_result(scores, lengths, output)
                    scores.zero_()
                    graph.replay()
                    torch.cuda.synchronize()
                    self.check_result(scores, lengths, output)


if __name__ == "__main__":
    unittest.main()

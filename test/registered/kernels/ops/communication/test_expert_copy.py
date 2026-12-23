"""Single-device contract for stream-ordered expert copies."""

import unittest

import torch

from sglang.kernels.ops.communication.expert_copy import enqueue_expert_copies
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestExpertCopy(CustomTestCase):
    def test_copy_slices_on_supplied_stream(self):
        src = torch.arange(512, dtype=torch.uint8, device="cuda")
        dst = torch.empty_like(src)
        stream = torch.cuda.Stream()
        other = torch.cuda.Stream()
        offsets = [(5, 17, 1), (21, 33, 127), (243, 171, 257)]
        sources = [src.data_ptr() + i for i, _, _ in offsets]
        targets = [dst.data_ptr() + j for _, j, _ in offsets]
        sizes = [n for _, _, n in offsets]

        # Load the extension before capture. Only operations enqueued on
        # the supplied stream should be replayed, even with another current.
        enqueue_expert_copies([], [], [], stream.cuda_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            dst.fill_(0xA5)
            with torch.cuda.stream(other):
                enqueue_expert_copies(sources, targets, sizes, stream.cuda_stream)
            observed = dst.clone()

        for value in (7, 19):
            src.add_(value)
            graph.replay()
            expected = torch.full_like(dst, 0xA5)
            for i, j, n in offsets:
                expected[j : j + n].copy_(src[i : i + n])
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    def test_reject_invalid_batch_before_any_copy(self):
        src = torch.ones(2, device="cuda", dtype=torch.uint8)
        dst = torch.zeros_like(src)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        a, b, handle = src.data_ptr(), dst.data_ptr(), stream.cuda_stream
        for sources, targets, sizes, token in (
            ([a], [b], [1], 0),
            ([], [b], [1], handle),
            ([a], [], [1], handle),
            ([a], [b], [], handle),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid EPLB copy batch"):
                enqueue_expert_copies(sources, targets, sizes, token)

        for x, y, n in ((0, b + 1, 1), (a + 1, 0, 1), (a, a, 1), (a, b, 0), (a, b, -1)):
            with self.assertRaisesRegex(
                RuntimeError, "invalid expert slice at index 1"
            ):
                enqueue_expert_copies([a, x], [b, y], [1, n], handle)
        stream.synchronize()
        self.assertEqual(dst.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main()

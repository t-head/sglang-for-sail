"""CPU checks for the private SWA page-clear warmup buffers."""

import unittest

import torch

from sglang.srt.model_executor.swa_page_clear_warmup import private_swa_inputs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestPrivateSwaInputs(CustomTestCase):
    def test_layout_matches_paged_clear_signature(self):
        for page_size, pages in ((1, 257), (64, 5), (128, 3), (256, 2)):
            for dtype in (torch.int32, torch.int64):
                for contiguous in (False, True):
                    with self.subTest(page=page_size, dtype=dtype, dense=contiguous):
                        reps, mapping = private_swa_inputs(
                            page_size, dtype, contiguous=contiguous, device="cpu"
                        )
                        self.assertEqual(reps.dtype, dtype)
                        self.assertEqual(
                            reps.stride(), (1 if contiguous else page_size,)
                        )
                        self.assertEqual(reps.numel(), pages)
                        self.assertEqual(mapping.dtype, torch.int64)
                        self.assertEqual(mapping.stride(), (1,))
                        self.assertEqual(
                            reps.tolist(),
                            list(range(page_size, (pages + 1) * page_size, page_size)),
                        )
                        slot_ids = reps.long()[:, None] + torch.arange(page_size)
                        expected_peers = torch.arange(pages + 2, 2 * pages + 2)
                        self.assertTrue(
                            torch.equal(
                                mapping[slot_ids] // page_size,
                                expected_peers[:, None].expand(-1, page_size),
                            )
                        )
                        self.assertEqual(mapping[:page_size].tolist(), [0] * page_size)
                        self.assertEqual(mapping[-1].item(), -1)


if __name__ == "__main__":
    unittest.main()

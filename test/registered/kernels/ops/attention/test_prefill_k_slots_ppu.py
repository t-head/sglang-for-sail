import unittest

import torch

from sglang.kernels.ops.attention.dsv4.fp4_indexer import build_prefill_k_slots
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import prefill_k_slots
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestPrefillKSlots(CustomTestCase):
    def test_registration(self):
        self.assertIs(
            get_kernel("attention.build_prefill_k_slots", KernelBackend.TRITON),
            build_prefill_k_slots,
        )

    def test_gather(self):
        for ratio in (1, 2, 4):
            for dtype in (torch.int32, torch.int64):
                for sizes in ([0], [0, 1, 255, 257, 515], [0, 0, 0, 0, 515]):
                    with self.subTest(ratio=ratio, dtype=dtype, sizes=sizes):
                        self._check(sizes, dtype, ratio)

    def _check(self, sizes, dtype, ratio):
        table = torch.arange(6 * 1032, dtype=dtype, device="cuda")
        table = table.view(6, 1032)[:, ::2]
        table[:, 0] = -1
        rows = [3, 1, 3, -1, 0][: len(sizes)]
        actual = prefill_k_slots(
            req_to_token=table,
            req_pool_indices=torch.tensor(rows, dtype=dtype, device="cuda"),
            seq_lens_cpu=sizes,
            ratio=ratio,
        )
        expected = torch.cat(
            [
                table[row, : (size // ratio) * ratio : ratio].long() // ratio
                for row, size in zip(rows, sizes, strict=True)
            ]
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

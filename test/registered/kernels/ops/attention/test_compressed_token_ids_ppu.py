import unittest

import torch

from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    build_compressed_token_ids,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestCompressedTokenIds(CustomTestCase):
    def test_packed_slots(self):
        for page in (32, 64, 128):
            for dtype in (torch.int32, torch.int64):
                for sizes in ([0], [1, 0, page - 1, page, page + 1, 257], [131072]):
                    with self.subTest(page=page, dtype=dtype, sizes=sizes):
                        self._check(page, dtype, sizes)

    def _check(self, page, dtype, sizes):
        n = len(sizes)
        cols = max(1, (max(sizes) + page - 1) // page)
        table = torch.arange(4 * n * cols, device="cuda", dtype=dtype)
        table = table.view(2 * n, 2 * cols)[:, ::2]
        table[0, 0] = -1
        first = torch.arange(n, device="cuda") * 2
        lengths = torch.tensor(sizes, device="cuda", dtype=torch.int32)
        bases = lengths.cumsum(0, dtype=torch.int32) - lengths
        actual = build_compressed_token_ids(
            table, first, lengths, bases, sum(sizes), max(sizes), page
        )
        req = torch.repeat_interleave(torch.arange(n, device="cuda"), lengths)
        pos = torch.arange(sum(sizes), device="cuda") - bases[req]
        pages = table[first[req], pos // page]
        expected = (pages * page + pos % page).int().clamp_min_(0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

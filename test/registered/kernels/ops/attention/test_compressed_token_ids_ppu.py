import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    build_compressed_token_ids,
)
from sglang.kernels.selector import get_kernel
from sglang.kernels.spec import KernelBackend
from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestCompressedTokenIds(CustomTestCase):
    def test_registration(self):
        self.assertIs(
            get_kernel("attention.build_compressed_token_ids", KernelBackend.TRITON),
            build_compressed_token_ids,
        )

    def test_ensure_compressed_dispatch(self):
        for sizes, fast in (
            ([0], False),
            ([0, 1, 31, 32, 33], True),
            ([1] * 65535, True),
            ([1] * 65536, False),
            ([16, 1, 1, 1, 1], True),  # longest * n == 4 * total
            ([17, 1, 1, 1, 1], False),
            ([257, 1, 1, 1, 1], False),
        ):
            with self.subTest(requests=len(sizes), longest=max(sizes)):
                self._check_dispatch(sizes, fast)

    def _check_dispatch(self, sizes, fast):
        page, ratio = 32, 2
        n = len(sizes)
        cols = max(1, (max(sizes) + page - 1) // page)
        table = torch.arange(n * cols * 2, device="cuda", dtype=torch.int32)
        table = table.view(n, -1)[:, ::2]
        # One query per request. An odd sequence can have zero compressed rows.
        seq_cpu = [size * ratio + 1 for size in sizes]
        seq = torch.tensor(seq_cpu, device="cuda", dtype=torch.int32)
        starts = torch.arange(n + 1, device="cuda", dtype=torch.int32)
        cache = sparse_prefill_utils.SparsePrefillChunkCache(
            num_reqs=n,
            num_qo_tokens=n,
            max_seq_len=max(seq_cpu),
            swa_window_size=1,
            swa_page_size=page,
            seq_lens=seq,
            query_start_loc=starts,
            query_pos=seq - 1,
            swa_token_ids=starts[:-1],
            swa_first_pos=seq - 1,
            swa_gather_lens=torch.ones_like(seq),
            swa_offsets=starts,
            seq_lens_cpu=seq_cpu,
            query_lens_cpu=[1] * n,
        )
        with patch.object(
            sparse_prefill_utils,
            "build_compressed_token_ids",
            wraps=build_compressed_token_ids,
        ) as launch:
            actual = cache.ensure_compressed(ratio, table, page)
            self.assertIs(cache.ensure_compressed(ratio, table, page), actual)
            self.assertEqual(launch.call_count, int(fast))

        pos = torch.arange(cols * page, device="cuda")
        slots = table[:, pos // page] * page + pos % page
        lengths = seq // ratio
        expected = slots[pos[None, :] < lengths[:, None]].int()
        torch.testing.assert_close(actual.flat_token_ids, expected, rtol=0, atol=0)
        bases = lengths.cumsum(0, dtype=torch.int32) - lengths
        torch.testing.assert_close(actual.compressed_base, bases, rtol=0, atol=0)
        torch.testing.assert_close(actual.swa_base, starts[:-1] + sum(sizes))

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

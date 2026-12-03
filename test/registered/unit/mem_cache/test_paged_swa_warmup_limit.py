"""Compare the paged SWA startup bound with normal empty-pool admission."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import utils as cp_utils
from sglang.srt.mem_cache import prefill_budget
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPagedSwaWarmupLimit(CustomTestCase):
    def setUp(self):
        # No real pool or device: the test compares both pricing paths with
        # fixed capacities, with every configured page initially available.
        self.allocator = SWATokenToKVPoolAllocator.__new__(SWATokenToKVPoolAllocator)
        self.allocator.page_size = 4
        self.allocator._size_swa = 16
        self.allocator._size_full = 256
        self.allocator.full_available_size = lambda: self.allocator._size_full
        self.allocator.swa_available_size = lambda: self.allocator._size_swa
        self.cache = SimpleNamespace(
            sliding_window_size=16,
            full_evictable_size=lambda: 0,
            window_evictable_size=lambda _: 0,
        )
        for module in (cp_base, prefill_budget):
            patcher = patch.object(module, "is_cp_sharded_padded", return_value=False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def ceiling(self, rows, *, chunk=None, align=None, cached=False):
        return self.allocator.max_new_tokens_for_memory(
            rows,
            1,
            token_capacity=256,
            sliding_window_size=self.cache.sliding_window_size,
            chunk_size=chunk,
            prefill_retire_lag=0,
            eviction_interval=1,
            chunk_align=align,
            allow_cached_prefill=cached,
        )

    def admit(self, rows, *, prefix=0, chunk=None, align=None):
        budget = self.allocator.create_prefill_budget(self.cache)
        return budget.check_prefill(
            extend_input_len=rows - prefix,
            total_tokens=rows - prefix + 1 + budget.page_size,
            max_new_tokens=1,
            input_tokens=rows,
            chunk_limit=chunk,
            chunk_align=align,
        )[0]

    def test_cold_limit_matches_online_admission_on_an_empty_pool(self):
        for chunk, align in ((None, None), (8, None), (16, 12), (16, 16)):
            for rows in (4, 7, 8, 9, 12, 16, 24, 48):
                with self.subTest(chunk=chunk, align=align, rows=rows):
                    self.assertEqual(
                        self.ceiling(rows, chunk=chunk, align=align) == 1,
                        self.admit(rows, chunk=chunk, align=align),
                    )
        self.assertEqual(self.ceiling(8), 1)
        self.assertIsNone(self.ceiling(9))

    def test_cached_prefix_can_admit_same_prompt_that_cold_start_cannot(self):
        self.assertFalse(self.admit(16))
        self.assertIsNone(self.ceiling(16))
        self.allocator.swa_available_size = lambda: 12  # One page held by the hit.
        self.assertTrue(self.admit(16, prefix=12))
        self.assertEqual(self.ceiling(16, cached=True), 1)
        self.assertIsNone(self.ceiling(256, cached=True))  # FULL limit still applies.

    def test_cp_uses_global_group_not_one_local_page(self):
        strategy = SimpleNamespace(cp_size=4)
        with (
            patch.object(cp_base, "is_cp_sharded_padded", return_value=True),
            patch.object(prefill_budget, "is_cp_sharded_padded", return_value=True),
            patch.object(prefill_budget, "get_cp_strategy", return_value=strategy),
            patch.object(cp_utils, "get_cp_strategy", return_value=strategy),
            patch.object(
                cp_utils, "get_schedule", return_value=SimpleNamespace(page_size=4)
            ),
        ):
            self.allocator._size_swa = 12  # 48 global tokens, page group of 16.
            self.assertTrue(self.admit(16))
            self.assertEqual(self.ceiling(16), 1)
            self.assertFalse(self.admit(17))
            self.assertIsNone(self.ceiling(17))


if __name__ == "__main__":
    unittest.main()

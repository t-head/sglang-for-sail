"""CPU unit tests for the LayerSplit batch-page transport helpers.

``layer_split_batch_pages`` deliberately has no SGLang imports, so the page
plan builder and the pack/collective/scatter plan can be exercised with plain
CPU tensors here. Coverage follows the review follow-up list: union of
request pages, partially filled last pages, padding-column exclusion, the
mandatory page-zero refresh, the cross-rank bitmap union collective, the
verify-mode exhaustive check, negative geometry errors, and the address-
preserving broadcast plan (workspace reuse and byte/collective counters).

Run directly on CPU:
    python -m pytest test/registered/unit/mem_cache/test_layer_split_batch_pages.py
"""

import unittest
import unittest.mock

import torch
import torch.distributed as dist

from sglang.srt.mem_cache.layer_split_batch_pages import (
    BatchPageBroadcastPlan,
    build_batch_page_ids,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

PAGE = 4


class TestBuildBatchPageIds(CustomTestCase):
    def _build(self, table, seq_lens, num_pages=16, group=None, verify=False):
        return build_batch_page_ids(
            torch.tensor(table, dtype=torch.int64),
            torch.tensor(seq_lens, dtype=torch.int32),
            PAGE,
            num_pages,
            group=group,
            verify=verify,
        ).tolist()

    def test_union_of_two_requests_with_shared_prefix(self):
        # Row 0 (len 6): slots 0 and 4 -> tokens 0 (page 0), 8 (page 2).
        # Row 1 (len 5): slots 0 and 4 -> tokens 0 (page 0, shared) and 4
        # (page 1). The union deduplicates the shared page and stays sorted.
        self.assertEqual(
            self._build([[0, 1, 2, 3, 8, 9, 0, 0], [0, 1, 2, 3, 4, 5, 0, 0]], [6, 5]),
            [0, 1, 2],
        )

    def test_partial_last_page_is_included(self):
        # Row ends mid-page: token 8 sits on page 2 with only two valid
        # tokens on it; the page must still enter the plan.
        self.assertEqual(self._build([[0, 0, 0, 0, 8, 9]], [6]), [0, 2])

    def test_padding_columns_never_enter_the_plan(self):
        # Garbage in padded columns (tokens 60/61 -> pages 15) must be
        # excluded by the seq_lens mask; only the masked-in slot 0 counts.
        self.assertEqual(self._build([[0, 1, 2, 3, 60, 61, 62, 63]], [4]), [0])

    def test_page_zero_always_flushed(self):
        # Zero valid tokens still refreshes page 0 (padding/dummy accesses).
        self.assertEqual(self._build([[5, 5, 5, 5]], [0]), [0])

    def test_group_union_merges_peer_bitmap(self):
        # A fake Gloo all_reduce (MAX) that ORs in a peer's pages must widen
        # the plan: local {0,2} union peer page 5 -> [0, 2, 5].
        peer_pages = {5}

        def fake_all_reduce(tensor, op=None, group=None):
            self.assertIs(op, dist.ReduceOp.MAX)
            for p in peer_pages:
                tensor[p] = 1

        table = torch.tensor([[0, 1, 2, 3, 8, 9]], dtype=torch.int64)
        seq_lens = torch.tensor([6], dtype=torch.int32)
        with unittest.mock.patch.object(dist, "all_reduce", fake_all_reduce):
            out = build_batch_page_ids(
                table, seq_lens, PAGE, 16, group=object(), verify=False
            ).tolist()
        self.assertEqual(out, [0, 2, 5])

    def test_verify_accepts_aligned_table(self):
        # All sampled windows stay inside one page: the exhaustive re-scan
        # must agree and the call returns the same plan.
        self.assertEqual(self._build([[4, 5, 6, 7]], [4], verify=True), [0, 1])

    def test_verify_detects_straddled_page(self):
        # Tokens 5..8 straddle the page-1/page-2 boundary; page-aligned
        # sampling alone sees only page 1, so verify mode must raise.
        with self.assertRaisesRegex(RuntimeError, "does not cover"):
            self._build([[5, 6, 7, 8]], [4], verify=True)
        # Without verify the same input silently under-covers page 2.
        self.assertEqual(self._build([[5, 6, 7, 8]], [4], verify=False), [0, 1])

    def test_negative_geometry_raises(self):
        table = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
        lens = torch.tensor([4], dtype=torch.int32)
        with self.assertRaises(ValueError):
            build_batch_page_ids(table, lens, 0, 16)
        with self.assertRaises(ValueError):
            build_batch_page_ids(table, lens, PAGE, 0)
        with self.assertRaises(ValueError):
            build_batch_page_ids(table.flatten(), lens, PAGE, 16)
        with self.assertRaises(ValueError):
            build_batch_page_ids(table, lens.unsqueeze(1), PAGE, 16)
        with self.assertRaises(ValueError):
            build_batch_page_ids(
                table, torch.tensor([4, 4], dtype=torch.int32), PAGE, 16
            )


class TestBatchPageBroadcastPlan(CustomTestCase):
    def test_scatter_preserves_destination_address_and_rows(self):
        pages = torch.tensor([1, 3], dtype=torch.int64)
        plan = BatchPageBroadcastPlan(pages)
        dst = torch.zeros((6, 4))
        src = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        dst_ptr = dst.data_ptr()
        seen = []

        def collective(packed):
            seen.append(packed.shape)
            packed.fill_(7.0)  # stand in for the owner broadcast payload

        plan.broadcast(dst, src, collective)
        self.assertEqual(dst.data_ptr(), dst_ptr)  # in-place, address stable
        self.assertEqual(seen, [(2, 4)])
        self.assertTrue(torch.equal(dst[1], torch.full((4,), 7.0)))
        self.assertTrue(torch.equal(dst[3], torch.full((4,), 7.0)))
        for row in (0, 2, 4, 5):
            self.assertTrue(torch.equal(dst[row], torch.zeros(4)))

    def test_non_owner_source_none_still_scatters(self):
        pages = torch.tensor([2], dtype=torch.int64)
        plan = BatchPageBroadcastPlan(pages)
        dst = torch.zeros((4, 2))

        def collective(packed):
            packed.copy_(torch.tensor([[1.5, 2.5]]))

        plan.broadcast(dst, None, collective)
        self.assertTrue(torch.equal(dst[2], torch.tensor([1.5, 2.5])))

    def test_workspace_reuse_and_counters(self):
        pages = torch.tensor([0, 1], dtype=torch.int64)
        plan = BatchPageBroadcastPlan(pages)
        dst = torch.zeros((3, 5))
        src = torch.ones((3, 5))

        def identity(packed):  # owner payload arrives via packed
            return None

        plan.broadcast(dst, src, identity)
        first_ws = plan.workspaces[(torch.float32, (5,))]
        plan.broadcast(dst, src, identity)
        self.assertIs(plan.workspaces[(torch.float32, (5,))], first_ws)
        self.assertEqual(plan.collectives, 2)
        self.assertEqual(plan.transferred_bytes, 2 * 2 * 5 * 4)
        self.assertEqual(plan.full_buffer_bytes, 2 * 3 * 5 * 4)


if __name__ == "__main__":
    unittest.main()

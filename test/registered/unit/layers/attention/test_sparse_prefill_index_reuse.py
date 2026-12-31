"""CPU checks for sparse prefill's per-chunk TopK + SWA scratch."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as sparse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSparsePrefillIndexReuse(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.raw = torch.tensor([[0, 1, 2, -1]], dtype=torch.int32)
        self.core = SimpleNamespace(
            page_table=object(), sparse_raw_indices=lambda ratio: self.raw
        )
        self.cache = self.make_cache()
        mock = patch.object(
            sparse, "combine_topk_swa_indices", side_effect=self.combine_cpu
        )
        self.combine = mock.start()
        self.addCleanup(mock.stop)

    @staticmethod
    def combine_cpu(
        *,
        topk_indices,
        compressed_base,
        compress_ratio,
        out_indices,
        out_lens,
        **kwargs,
    ):
        # A four-token request with empty SWA. -1 holes count in the scanned prefix.
        width = 4 // compress_ratio
        raw = topk_indices[:, :width]
        out_indices.fill_(-1)
        out_indices[:, :width] = torch.where(
            raw >= 0, raw + compressed_base[:, None], -1
        )
        out_lens.fill_(width)
        return out_indices, out_lens

    @staticmethod
    def make_cache():
        cache = sparse.SparsePrefillChunkCache(
            1, 1, 4, 128, 64, torch.tensor([4]), None, None, None, None, None, None
        )
        for ratio in (1, 2):
            cache.compressed[ratio] = sparse.CompressedGather(
                torch.arange(4 // ratio), torch.tensor([10 * ratio]), None
            )
        return cache

    def run_layer(self, layer, ratio=1, page=64, sources=frozenset({2, 5})):
        result = self.cache.layer_inputs(
            ratio, self.core, page, layer_id=layer, index_sources=sources
        )
        # Force recomputation into fresh storage without counting the reference.
        with patch.object(sparse, "combine_topk_swa_indices", self.combine_cpu):
            expected = self.make_cache().layer_inputs(ratio, self.core, page)
        for actual, ref in zip(result, expected):
            torch.testing.assert_close(actual, ref, rtol=0, atol=0)
        return result

    def test_adjacent_consumers_and_in_place_source(self):
        first = self.run_layer(2)
        for layer in (3, 4):
            for a, b in zip(first, self.run_layer(layer)):
                self.assertIs(a, b)
        self.assertEqual(self.combine.call_count, 1)
        self.raw[0, 1:] = -1
        self.run_layer(5)
        self.run_layer(6)
        self.assertEqual(self.combine.call_count, 2)

    def test_ratio_switch_and_direct_workspace_write(self):
        _, indices, _ = self.run_layer(2)
        self.assertIs(self.run_layer(3, ratio=2)[1], indices)
        self.run_layer(4)
        self.assertEqual(self.combine.call_count, 3)
        self.cache.combine_compressed(2, torch.full_like(self.raw, -1))
        self.run_layer(5, sources=frozenset({2}))
        self.assertEqual(self.combine.call_count, 5)

    def test_gaps_page_changes_and_new_chunk(self):
        self.run_layer(2)
        self.run_layer(4)
        self.run_layer(5, page=32, sources=frozenset({2}))
        self.cache = self.make_cache()
        self.run_layer(6, page=32)
        self.assertEqual(self.combine.call_count, 4)

    def test_replaced_raw_indices_and_fallback(self):
        self.run_layer(2)
        self.raw = self.raw.flip(1)
        self.run_layer(3)
        self.run_layer(4, sources=frozenset())
        self.run_layer(5, sources=frozenset({2}))
        self.cache.layer_inputs(1, self.core, 64)
        self.run_layer(6)
        self.assertEqual(self.combine.call_count, 6)


if __name__ == "__main__":
    unittest.main()

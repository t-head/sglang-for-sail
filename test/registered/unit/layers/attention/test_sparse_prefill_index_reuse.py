"""CPU checks for sparse prefill's per-chunk TopK + SWA scratch."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.layers.attention.dsv4 import sparse_prefill_utils as sparse
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSparsePrefillIndexReuse(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.raw = MagicMock()
        self.raw.__getitem__.return_value.shape = (1, 512)
        self.core = SimpleNamespace(
            page_table=object(), sparse_raw_indices=lambda ratio: self.raw
        )
        self.cache = self.make_cache()
        mock = patch.object(sparse, "combine_topk_swa_indices")
        self.combine = mock.start()
        self.addCleanup(mock.stop)
        self.combine.side_effect = lambda **kw: (kw["out_indices"], kw["out_lens"])

    @staticmethod
    def make_cache():
        cache = sparse.SparsePrefillChunkCache(
            1, 1, 512, 128, 64, None, None, None, None, None, None, None
        )
        for ratio in (1, 2):
            cache.compressed[ratio] = sparse.CompressedGather(
                object(), None, None, object(), object()
            )
        return cache

    def run_layer(self, layer, ratio=1, page=64, sources=frozenset({2, 5})):
        return self.cache.layer_inputs(
            ratio, self.core, page, layer_id=layer, index_sources=sources
        )

    def test_adjacent_consumers_and_in_place_source(self):
        first = self.run_layer(2)
        for layer in (3, 4):
            for a, b in zip(first, self.run_layer(layer)):
                self.assertIs(a, b)
        self.assertEqual(self.combine.call_count, 1)
        self.run_layer(5)
        self.run_layer(6)
        self.assertEqual(self.combine.call_count, 2)

    def test_ratio_switch_and_direct_workspace_write(self):
        _, indices, _ = self.run_layer(2)
        self.assertIs(self.run_layer(3, ratio=2)[1], indices)
        self.run_layer(4)
        self.assertEqual(self.combine.call_count, 3)
        self.cache.combine_compressed(2, self.raw[:1])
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
        self.raw = MagicMock()
        self.raw.__getitem__.return_value.shape = (1, 512)
        self.run_layer(3)
        self.run_layer(4, sources=frozenset())
        self.run_layer(5, sources=frozenset({2}))
        self.cache.layer_inputs(1, self.core, 64)
        self.run_layer(6)
        self.assertEqual(self.combine.call_count, 6)


if __name__ == "__main__":
    unittest.main()

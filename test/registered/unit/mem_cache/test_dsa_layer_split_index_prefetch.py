"""CPU regressions for LayerSplitIndexKeyCache unified latent-KV prefetch."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import dsa_cache_layer_split as split_mod
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitIndexKeyCache
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSALayerSplitIndexPrefetch(CustomTestCase):
    def test_get_buffer_prefetches_and_preserves_transfer_order(self):
        for fp4 in (False, True, None):
            with self.subTest(use_fp4_indexer=fp4):
                calls = []
                cache = LayerSplitIndexKeyCache.__new__(LayerSplitIndexKeyCache)
                pool_kwargs = dict(
                    start_layer=100,
                    layer_transfer_counter=SimpleNamespace(
                        wait_until=lambda layer, calls=calls: calls.append(
                            ("loaded", layer)
                        )
                    ),
                    prefetch_kv_buffer=lambda layer, calls=calls: calls.append(
                        ("prefetch", layer)
                    ),
                )
                if fp4 is not None:
                    pool_kwargs["use_fp4_indexer"] = fp4
                cache.pool = SimpleNamespace(**pool_kwargs)
                cache.get_broadcastable_buffer = lambda layer: (
                    calls.append("index-broadcast") or "bytes"
                )
                self.assertEqual(cache.get_buffer(102), "bytes")
                self.assertEqual(
                    calls, [("loaded", 2), "index-broadcast", ("prefetch", 102)]
                )

    def test_get_k_and_scale_prefetches_once_for_each_index_format(self):
        with patch.object(
            split_mod.dsa_index_k_cache.GetKAndS,
            "execute",
            return_value="decoded",
        ):
            for fp4 in (False, True, None):
                with self.subTest(use_fp4_indexer=fp4):
                    calls = []
                    cache = LayerSplitIndexKeyCache.__new__(LayerSplitIndexKeyCache)
                    pool_kwargs = dict(
                        start_layer=0,
                        layer_transfer_counter=None,
                        prefetch_kv_buffer=lambda layer, calls=calls: calls.append(
                            layer
                        ),
                    )
                    if fp4 is not None:
                        pool_kwargs["use_fp4_indexer"] = fp4
                    cache.pool = SimpleNamespace(**pool_kwargs)
                    cache.get_broadcastable_buffer = lambda layer: "bytes"
                    self.assertEqual(
                        cache.get_k_and_scale(2, None, None, 0, 0), "decoded"
                    )
                    self.assertEqual(calls, [2])


if __name__ == "__main__":
    unittest.main()

"""CPU regressions for LayerSplit HiCache H2D sync in prefetch_kv_buffer."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace

from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDSALayerSplitHiCacheSync(CustomTestCase):
    def _make_prefetch_pool(self, *, asynchronous: bool = False):
        calls = []
        pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        pool.start_layer = 100
        pool.remote_kv_layer_id = None
        pool.pending_remote_kv_layer_id = None
        pool.pending_remote_kv_broadcast = False
        pool.remote_kv_buffer = object()
        pool.kv_buffer = [object(), object(), object()]
        pool._is_layer_owned = lambda layer_id: True
        pool.layer_transfer_counter = SimpleNamespace(
            wait_until=lambda layer, calls=calls: calls.append(("loaded", layer))
        )
        pool.layer_broadcast_comm = object() if asynchronous else None
        pool._broadcast_tensor_from_owner = lambda *a, **kw: calls.append("broadcast")
        pool._finalize_pending_kv_broadcast = lambda **kw: calls.append("finalize")
        pool.kv_broadcast_stream = SimpleNamespace(
            wait_stream=lambda stream: calls.append("producer")
        )

        @contextmanager
        def stream_scope(stream):
            calls.append("enter-broadcast-stream")
            yield

        pool.device_module = SimpleNamespace(current_stream=object, stream=stream_scope)
        return pool, calls

    def test_prefetch_waits_for_pool_counter_before_sync_and_async_reads(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pool, calls = self._make_prefetch_pool(asynchronous=asynchronous)
                pool.prefetch_kv_buffer(102)
                self.assertLess(calls.index(("loaded", 2)), calls.index("broadcast"))
                if asynchronous:
                    self.assertLess(
                        calls.index("enter-broadcast-stream"),
                        calls.index(("loaded", 2)),
                    )
                self.assertEqual(pool.pending_remote_kv_broadcast, asynchronous)

    def test_explicit_prefetch_coordinates_override_fallback(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pool, calls = self._make_prefetch_pool(asynchronous=asynchronous)
                explicit = SimpleNamespace(
                    wait_until=lambda layer, calls=calls: calls.append(
                        ("explicit", layer)
                    )
                )
                pool.prefetch_kv_buffer(102, explicit, 7)
                self.assertIn(("explicit", 7), calls)
                self.assertNotIn(("loaded", 2), calls)

    def test_partly_unspecified_prefetch_coordinates(self):
        pool, calls = self._make_prefetch_pool()
        pool.prefetch_kv_buffer(102, layer_transfer_idx=1)
        self.assertIn(("loaded", 1), calls)

        pool, calls = self._make_prefetch_pool()
        explicit = SimpleNamespace(
            wait_until=lambda layer, calls=calls: calls.append(("explicit", layer))
        )
        pool.prefetch_kv_buffer(102, layer_transfer_counter=explicit)
        self.assertIn(("explicit", 2), calls)

    def test_prefetch_no_counter_and_cached_layer(self):
        pool, calls = self._make_prefetch_pool()
        pool.layer_transfer_counter = None
        pool.prefetch_kv_buffer(102)
        self.assertEqual(calls, ["broadcast"])
        pool.prefetch_kv_buffer(102)
        self.assertEqual(calls, ["broadcast"])


if __name__ == "__main__":
    unittest.main()

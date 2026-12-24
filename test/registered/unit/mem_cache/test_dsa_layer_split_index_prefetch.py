"""CPU regressions for LayerSplitIndexKeyCache unified latent-KV prefetch."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import dsa_cache_layer_split as split_mod
from sglang.srt.mem_cache.dsa_cache_layer_split import (
    LayerSplitDSATokenToKVPool,
    LayerSplitIndexKeyCache,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_simulated_pool(*, start_layer: int = 0, asynchronous: bool = True):
    """Build a LayerSplit pool + index cache running real prefetch/read logic.

    Only the low-level transport (_broadcast_tensor_from_owner) and streams are
    simulated on CPU so repeated-read idempotence, pending-state cleanup, sync
    fallback, and cross-layer readback execute the real bookkeeping code.
    """
    events = []
    owner_kv = {
        start_layer + i: torch.full((4, 1, 2), float(i + 1), dtype=torch.float32)
        for i in range(4)
    }
    owner_idx = {
        start_layer + i: torch.full((2, 4), i + 10, dtype=torch.uint8) for i in range(4)
    }

    pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
    pool.start_layer = start_layer
    pool.layer_num = 4
    pool.layer_shard_rank = 0
    pool.layer_shard_size = 2
    pool.store_dtype = torch.float32
    pool.dtype = torch.float32
    pool.kv_buffer = [owner_kv[start_layer + i].clone() for i in range(4)]
    pool.remote_kv_buffer = torch.full((4, 1, 2), -1.0, dtype=torch.float32)
    pool.remote_kv_layer_id = None
    pool.pending_remote_kv_layer_id = None
    pool.pending_remote_kv_broadcast = False
    pool.layer_transfer_counter = SimpleNamespace(
        wait_until=lambda idx: events.append(("loaded", idx))
    )
    pool.layer_broadcast_comm = object() if asynchronous else None

    state = {"in_broadcast_stream": False}
    main_stream = SimpleNamespace(
        wait_stream=lambda stream: events.append("wait-broadcast-stream")
    )
    pool.kv_broadcast_stream = SimpleNamespace(
        wait_stream=lambda stream: events.append("wait-main-stream")
    )

    @contextmanager
    def stream_scope(stream):
        prev = state["in_broadcast_stream"]
        state["in_broadcast_stream"] = stream is pool.kv_broadcast_stream
        try:
            yield
        finally:
            state["in_broadcast_stream"] = prev

    pool.device_module = SimpleNamespace(
        current_stream=lambda: main_stream,
        stream=stream_scope,
    )

    index_cache = LayerSplitIndexKeyCache.__new__(LayerSplitIndexKeyCache)
    index_cache.pool = pool
    index_cache.buffer = [owner_idx[start_layer + i].clone() for i in range(4)]
    index_cache.remote_buffer = torch.full((2, 4), 255, dtype=torch.uint8)
    index_cache.remote_layer_id = None
    pool.index_key_cache = index_cache

    kv_broadcasts = []

    def broadcast_from_owner(
        tensor, layer_id, *, src_tensor=None, use_layer_broadcast_comm=False
    ):
        if tensor is pool.remote_kv_buffer:
            kv_broadcasts.append((layer_id, state["in_broadcast_stream"]))
            events.append(("kv-broadcast", layer_id))
            tensor.copy_(owner_kv[layer_id])
        elif tensor is index_cache.remote_buffer:
            events.append(("index-broadcast", layer_id))
            tensor.copy_(owner_idx[layer_id])
        else:
            raise AssertionError("Unexpected broadcast destination")
        return tensor

    pool._broadcast_tensor_from_owner = broadcast_from_owner
    return pool, index_cache, owner_kv, owner_idx, events, kv_broadcasts


class TestDSALayerSplitIndexPrefetch(CustomTestCase):
    def test_get_buffer_prefetches_and_preserves_transfer_order(self):
        pool, index_cache, owner_kv, owner_idx, events, kv_broadcasts = (
            _make_simulated_pool(start_layer=100, asynchronous=True)
        )
        buf = index_cache.get_buffer(102)
        self.assertTrue(torch.equal(buf, owner_idx[102]))
        self.assertLess(
            events.index(("loaded", 2)), events.index(("index-broadcast", 102))
        )
        self.assertLess(
            events.index(("index-broadcast", 102)), events.index(("kv-broadcast", 102))
        )
        self.assertTrue(pool.pending_remote_kv_broadcast)
        self.assertEqual(pool.pending_remote_kv_layer_id, 102)

        kv = pool.get_key_buffer(102)
        self.assertTrue(torch.equal(kv, owner_kv[102]))
        self.assertEqual(kv_broadcasts, [(102, True)])
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertEqual(pool.remote_kv_layer_id, 102)

    def test_repeated_get_buffer_mixed_get_k_and_scale_and_preinitiated_prefetch(self):
        # 1. Repeated direct get_buffer reads on the same layer broadcast KV once.
        pool, index_cache, owner_kv, owner_idx, _, kv_broadcasts = _make_simulated_pool(
            asynchronous=True
        )
        first = index_cache.get_buffer(2)
        second = index_cache.get_buffer(2)
        self.assertIs(first, second)
        self.assertTrue(torch.equal(first, owner_idx[2]))
        self.assertEqual(kv_broadcasts, [(2, True)])
        self.assertTrue(torch.equal(pool.get_key_buffer(2), owner_kv[2]))
        self.assertEqual(kv_broadcasts, [(2, True)])
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertEqual(pool.remote_kv_layer_id, 2)

        # 2. Mixed get_buffer + get_k_and_scale broadcasts KV once and forwards buf.
        pool, index_cache, owner_kv, owner_idx, _, kv_broadcasts = _make_simulated_pool(
            asynchronous=True
        )
        forwarded = {}

        def fake_execute(exec_pool, buf, **kwargs):
            forwarded["pool"] = exec_pool
            forwarded["buf"] = buf
            return "decoded"

        with patch.object(
            split_mod.dsa_index_k_cache.GetKAndS,
            "execute",
            side_effect=fake_execute,
        ):
            direct = index_cache.get_buffer(1)
            decoded = index_cache.get_k_and_scale(1, None, None, 0, 0)
            self.assertEqual(decoded, "decoded")
            self.assertIs(forwarded["pool"], pool)
            self.assertIs(forwarded["buf"], direct)
            self.assertTrue(torch.equal(forwarded["buf"], owner_idx[1]))
            self.assertEqual(kv_broadcasts, [(1, True)])
            self.assertTrue(torch.equal(pool.get_key_buffer(1), owner_kv[1]))
            self.assertEqual(kv_broadcasts, [(1, True)])
            self.assertFalse(pool.pending_remote_kv_broadcast)
            self.assertIsNone(pool.pending_remote_kv_layer_id)
            self.assertEqual(pool.remote_kv_layer_id, 1)

        # 3. Pre-initiated prefetch from previous layer is reused without duplicate broadcast.
        pool, index_cache, owner_kv, owner_idx, _, kv_broadcasts = _make_simulated_pool(
            asynchronous=True
        )
        pool.prefetch_kv_buffer(3)
        self.assertEqual(kv_broadcasts, [(3, True)])
        self.assertTrue(pool.pending_remote_kv_broadcast)
        self.assertTrue(torch.equal(index_cache.get_buffer(3), owner_idx[3]))
        self.assertEqual(kv_broadcasts, [(3, True)])
        self.assertTrue(torch.equal(pool.get_key_buffer(3), owner_kv[3]))
        self.assertEqual(kv_broadcasts, [(3, True)])
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertEqual(pool.remote_kv_layer_id, 3)

    def test_sync_fallback_without_dedicated_communicator(self):
        pool, index_cache, owner_kv, owner_idx, _, kv_broadcasts = _make_simulated_pool(
            asynchronous=False
        )
        buf = index_cache.get_buffer(2)
        self.assertTrue(torch.equal(buf, owner_idx[2]))
        self.assertFalse(pool.pending_remote_kv_broadcast)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertEqual(pool.remote_kv_layer_id, 2)
        self.assertEqual(kv_broadcasts, [(2, False)])

        # Repeated index read and KV read reuse the cached remote buffer.
        index_cache.get_buffer(2)
        self.assertTrue(torch.equal(pool.get_key_buffer(2), owner_kv[2]))
        self.assertEqual(kv_broadcasts, [(2, False)])

    def test_cross_layer_readback_after_index_prefetch_returns_requested_layer(self):
        """get_key_buffer(0) -> get_broadcastable_index_k_with_scale_buffer(1) -> get_key_buffer(0)
        must invalidate remote_kv_layer_id before overwriting remote_kv_buffer."""
        for asynchronous in (True, False):
            with self.subTest(asynchronous=asynchronous):
                pool, _, owner_kv, owner_idx, _, kv_broadcasts = _make_simulated_pool(
                    asynchronous=asynchronous
                )
                kv0_first = pool.get_key_buffer(0).clone()
                self.assertTrue(torch.equal(kv0_first, owner_kv[0]))
                self.assertEqual(pool.remote_kv_layer_id, 0)

                idx1 = pool.get_broadcastable_index_k_with_scale_buffer(1)
                self.assertTrue(torch.equal(idx1, owner_idx[1]))
                if asynchronous:
                    self.assertIsNone(pool.remote_kv_layer_id)
                    self.assertTrue(pool.pending_remote_kv_broadcast)
                    self.assertEqual(pool.pending_remote_kv_layer_id, 1)
                else:
                    self.assertEqual(pool.remote_kv_layer_id, 1)

                kv0_second = pool.get_key_buffer(0)
                self.assertTrue(torch.equal(kv0_second, owner_kv[0]))
                self.assertEqual(pool.remote_kv_layer_id, 0)
                self.assertFalse(pool.pending_remote_kv_broadcast)
                self.assertIsNone(pool.pending_remote_kv_layer_id)
                self.assertEqual([layer for layer, _ in kv_broadcasts], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()

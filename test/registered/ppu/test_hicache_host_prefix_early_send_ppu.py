"""Exercise a delayed HiCache copy up to the Mooncake transport boundary on SAIL."""

import sys
import unittest
from functools import partial
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.environ import envs
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


def _fixtures():
    # CI executes the test file directly. Reuse the CPU scheduler and peer fixtures.
    root = str(Path(__file__).resolve().parents[2])
    if root not in sys.path:
        sys.path.insert(0, root)
    from registered.unit.disaggregation import (
        test_hicache_host_prefix_early_send as hicache,
    )
    from registered.unit.disaggregation import (
        test_mooncake_transfer_batching as mooncake,
    )

    manager, _ = mooncake.TestMooncakeEarlySend()._worker(None)
    queue = SimpleQueue()
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.kv_shard_size = 1
    manager.kv_shard_rank = 0
    manager.enable_all_cp_ranks_for_transfer = manager.is_dummy_cp_rank = False
    manager._dcp_pack_max_tokens = None
    manager.prepare_send_state_indices = lambda ids: ids
    manager.transfer_queues = [queue]
    manager.transfer_infos[1] = {"peer:1": manager.transfer_infos[1]["peer"]}
    manager.send_record = Mock(return_value=None)
    manager.note_send_enqueued = Mock()
    manager.add_transfer_request = partial(
        MooncakeKVManager.add_transfer_request, manager
    )
    return hicache, manager, queue


class TestHiCachePrefixCopy(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires a device stream")
    def test_delayed_h2d_matches_regular_prefix(self):
        source = torch.arange(64, dtype=torch.int32, pin_memory=True)
        baseline = self._transfer(source, early=False)
        torch.testing.assert_close(baseline, source)
        torch.testing.assert_close(self._transfer(source, early=True), baseline)

    def _transfer(self, source, *, early):
        hicache, manager, queue = _fixtures()
        device_kv = torch.full_like(source, -1, device="cuda")
        reads = []

        def read_prefix(session, pages, *args, **kwargs):
            # Capture readiness before a device read can introduce its own sync.
            reads.append(
                (completion.finish_event.query(), list(pages), device_kv.cpu())
            )
            return 0

        manager.send_kvcache.side_effect = read_prefix
        engine = L2TransferEngine("direct")
        sched = hicache._RunBatchHarness(
            h2d_stream=engine.host_to_device_stream,
            cur_stream=torch.cuda.current_stream(),
            ack_queue=[],
            tree_core=hicache._FakeTreeCore({10: (10,)}),
            req_to_token=torch.arange(256).view(1, -1),
        )
        sched.device_module = torch.cuda
        controller = sched.tree_cache.cache_controller
        controller.l2_transfer_engine = engine
        req = hicache._FakeReq(
            prefix_len=64,
            host_hit_length=64,
            host_loaded_length=64,
            disagg_kv_sender=hicache._make_sender(manager, room=1),
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
            hicache_consumer_index=0,
            reqs=[req],
            get_model_worker_batch=lambda: SimpleNamespace(),
        )
        host_pool = SimpleNamespace(
            prepare_transfer_indices=lambda host, device, backend: (host, device),
            load_to_device_per_layer_physical=lambda dst, *a, **kw: dst.copy_(
                source, non_blocking=True
            ),
        )
        ids = torch.arange(64)
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(early),
            envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.override(200_000_000),
        ):
            completion = engine.submit_host_to_device(
                [L2Transfer(host_pool, device_kv, ids, ids)], transfer_layer_id_max=1
            )
            controller.ack_load_queue.append(
                SimpleNamespace(node_ids=[10], finish_event=completion.finish_event)
            )
            sched.run_batch(batch)
            if early:
                # A fast copy can finish before the worker starts. The event
                # must still travel with this chunk when a load was submitted.
                chunk = queue.get_nowait()
                self.assertIsNotNone(chunk.wait_event)
                queue.put(chunk)
            else:
                self.assertTrue(queue.empty())
                completion.finish_event.synchronize()
                sched.send_kv_chunk(req, last_chunk=False, end_idx=64)
            self.assertEqual(req.start_send_idx, 64)
            queue.put(None)
            MooncakeKVManager.transfer_worker(manager, queue, executor=None)
        self.assertEqual(len(reads), 1)
        ready, pages, values = reads[0]
        self.assertTrue(ready, "Mooncake read the prefix before H2D completion")
        self.assertEqual(pages, [0])
        return values


if __name__ == "__main__":
    unittest.main()

"""CPU unit and Scheduler.run_batch integration tests for HiCache host-prefix early RDMA send."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeReq(FakeReq):
    def __init__(self, **overrides):
        super().__init__()
        self.rid = "req-1"
        self.origin_input_ids = list(range(384))
        self.pending_bootstrap = False
        self.disagg_kv_sender = SimpleNamespace(_early_send_wait_event=None)
        self.prefix_len = 256
        self.host_hit_length = 128
        self.host_loaded_length = 0
        self.last_node = 10
        self.early_send_prefix_end = None
        self.start_send_idx = 0
        self.disagg_decode_prefix_len = 0
        self.skip_radix_cache_insert = False
        self.kv = SimpleNamespace(cache_protected_len=256, req_pool_idx=0)
        for k, v in overrides.items():
            setattr(self, k, v)


class _FakeAck:
    def __init__(self, node_ids, *, finished: bool = False):
        self.node_ids = list(node_ids)
        self.finish_event = SimpleNamespace(query=lambda: finished)


class _FakeTreeCore:
    """Minimal root-to-node path lookup matching UnifiedTreeCore.collect_path_info."""

    def __init__(self, paths: dict[int, tuple[int, ...]]):
        self._paths = paths

    def collect_path_info(self, end_node_ids):
        result = []
        for nid in end_node_ids:
            if nid not in self._paths:
                raise KeyError(nid)
            result.append(tuple(SimpleNamespace(node_id=x) for x in self._paths[nid]))
        return tuple(result)


class _HiCacheEarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(
        self,
        *,
        enable_staging=False,
        enable_overlap=False,
        cache_owned=True,
        h2d_on_current=False,
        ack_queue=(),
        tree_core=None,
    ):
        super().__init__()
        self.recorded_streams = []
        self.h2d_stream = object()
        self.cur_stream = object()
        self.forward_stream = object()

        class _Event:
            def record(ev_self, stream):
                self.recorded_streams.append(stream)

        self._event_cls = _Event
        self.device_module = SimpleNamespace(
            Event=_Event,
            current_stream=lambda: self.cur_stream,
        )
        self.enable_staging = enable_staging
        self.enable_overlap = enable_overlap
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=64)
        tree_cache_attrs = dict(
            load_back_is_cache_owned=lambda: cache_owned,
            cache_controller=SimpleNamespace(
                ack_load_queue=list(ack_queue),
                l2_transfer_engine=SimpleNamespace(
                    host_to_device_stream=self.h2d_stream,
                    _h2d_on_current_stream=h2d_on_current,
                ),
            ),
        )
        if tree_core is not None:
            tree_cache_attrs["tree_core"] = tree_core
        self.tree_cache = SimpleNamespace(**tree_cache_attrs)
        self.send_kv_chunk = Mock()


class _StreamOrderedEvent:
    """Thread-backed stand-in for a device Event bound to a stream gate."""

    def __init__(self):
        self._gate: threading.Event | None = None
        self.recorded_stream = None

    def record(self, stream):
        self.recorded_stream = stream
        self._gate = stream.gate

    def synchronize(self):
        if self._gate is not None:
            self._gate.wait(timeout=5.0)

    def query(self) -> bool:
        return self._gate is None or self._gate.is_set()


class _FakeTransferManager:
    """Runs queued KV transfers on a background worker thread, mirroring real RDMA workers."""

    def __init__(self, page_kv_storage: dict[int, int]):
        self.page_kv_storage = page_kv_storage
        self.kv_shard_size = 1
        self.kv_shard_rank = 0
        self.enable_all_cp_ranks_for_transfer = False
        self.is_dummy_cp_rank = False
        self._dcp_pack_max_tokens = None
        self.received_chunks: dict[int, list[tuple[tuple[int, int], list[int]]]] = {}
        self.received_wait_events: dict[int, list[object]] = {}
        self.chunk_done: dict[int, threading.Event] = {}
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def prepare_send_state_indices(self, state_indices):
        return state_indices

    def add_transfer_request(
        self,
        bootstrap_room,
        kv_indices,
        index_slice,
        is_last_chunk,
        aux_index=None,
        state_indices=None,
        num_kv_tokens=None,
        wait_event=None,
        indices_event=None,
        trace_ctx=None,
    ):
        pages = (
            kv_indices.tolist() if hasattr(kv_indices, "tolist") else list(kv_indices)
        )
        with self._lock:
            done = self.chunk_done.setdefault(bootstrap_room, threading.Event())
            self.received_wait_events.setdefault(bootstrap_room, []).append(wait_event)

        def _worker():
            if wait_event is not None:
                wait_event.synchronize()
            snapshot = [self.page_kv_storage[p] for p in pages]
            with self._lock:
                self.received_chunks.setdefault(bootstrap_room, []).append(
                    ((index_slice.start, index_slice.stop), snapshot)
                )
            done.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        self._threads.append(t)

    def join_all(self):
        for t in self._threads:
            t.join(timeout=5.0)


class _RunBatchHarness(SchedulerDisaggregationPrefillMixin):
    """Drives the real Scheduler.run_batch + maybe_send_cached_prefix_chunk + send_kv_chunk."""

    run_batch = Scheduler.run_batch

    def __init__(self, *, h2d_stream, cur_stream, ack_queue, tree_core, req_to_token):
        super().__init__()
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.enable_staging = False
        self.enable_overlap = False
        self.is_generation = False
        self.scheduler_stage_metrics = None
        self.forward_sleep_time = None
        self.enable_unified_cache_external_linker = False
        self.future_map = None
        self.kv_checksum_computer = None
        self._on_step_launch = Mock(return_value=None)
        self.resolve_forward_inputs = Mock()
        self._maybe_report_active_ranks = Mock()
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=64,
            translate_kv_indices_for_transfer=lambda x: x,
            storage=SimpleNamespace(record_network_transfer=lambda *a, **k: None),
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        self.device_module = SimpleNamespace(
            Event=_StreamOrderedEvent,
            current_stream=lambda: cur_stream,
        )
        self.tree_cache = SimpleNamespace(
            load_back_is_cache_owned=lambda: True,
            supports_prefix_sharing=lambda: True,
            tree_core=tree_core,
            cache_controller=SimpleNamespace(
                ack_load_queue=list(ack_queue),
                l2_transfer_engine=SimpleNamespace(
                    host_to_device_stream=h2d_stream,
                    _h2d_on_current_stream=False,
                ),
            ),
        )
        self.tp_worker = SimpleNamespace(
            forward_batch_embedding=Mock(
                return_value=(
                    SimpleNamespace(embeddings=None, pooled_hidden_states=None),
                    False,
                )
            )
        )
        self._get_pp_proxy_tensors = Mock(return_value=None)


class TestHiCacheHostPrefixEarlySend(CustomTestCase):
    def test_env_flag_defaults_false(self):
        flag = envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX
        self.assertFalse(flag.get())
        with flag.override(True):
            self.assertTrue(flag.get())
        self.assertFalse(flag.get())

    def test_default_flag_off_preserves_blocking_and_overlap_contract(self):
        sched = _HiCacheEarlySendScheduler()
        self.assertEqual(
            sched._record_hicache_prefix_early_send_event(True), (None, None)
        )
        req = _FakeReq(prefix_len=256, host_hit_length=128)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            sched.maybe_send_cached_prefix_chunk(req, allow_send=False)
        sched.send_kv_chunk.assert_not_called()

        overlap_sched = _HiCacheEarlySendScheduler(enable_overlap=True)
        with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
            overlap_sched.maybe_send_cached_prefix_chunk(req, allow_send=True)
        self.assertIsInstance(
            req.disagg_kv_sender._early_send_wait_event, overlap_sched._event_cls
        )
        overlap_sched.send_kv_chunk.assert_called_once_with(
            req, last_chunk=False, end_idx=128
        )

    def test_enabled_records_h2d_event_and_clears_in_finally(self):
        tree_core = _FakeTreeCore({10: (1, 10)})
        sched = _HiCacheEarlySendScheduler(
            ack_queue=[_FakeAck([10])], tree_core=tree_core
        )
        req = _FakeReq(
            prefix_len=320,
            host_hit_length=192,
            host_loaded_length=192,
            last_node=10,
            kv=SimpleNamespace(cache_protected_len=256, req_pool_idx=0),
        )
        seen_event_during_send = []

        def _capture_send(r, last_chunk=False, end_idx=None):
            seen_event_during_send.append(
                (r.disagg_kv_sender._early_send_wait_event, last_chunk, end_idx)
            )

        sched.send_kv_chunk = Mock(side_effect=_capture_send)
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            ev, inflight_nodes = sched._record_hicache_prefix_early_send_event(
                load_pending=True
            )
            self.assertIsNotNone(ev)
            self.assertEqual(inflight_nodes, {1, 10})
            self.assertEqual(sched.recorded_streams, [sched.h2d_stream])
            sched.maybe_send_cached_prefix_chunk(
                req, allow_send=True, load_wait_event=ev, include_host_prefix=True
            )

        self.assertEqual(seen_event_during_send, [(ev, False, 256)])
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)

        sched.send_kv_chunk = Mock(side_effect=RuntimeError("rdma err"))
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            with self.assertRaises(RuntimeError):
                sched.maybe_send_cached_prefix_chunk(
                    req, allow_send=True, load_wait_event=ev, include_host_prefix=True
                )
        self.assertIsNone(req.disagg_kv_sender._early_send_wait_event)

    def test_event_guards_for_staging_overlap_unowned_finished_and_current_stream(self):
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            self.assertEqual(
                _HiCacheEarlySendScheduler(
                    enable_staging=True
                )._record_hicache_prefix_early_send_event(True),
                (None, None),
            )
            self.assertEqual(
                _HiCacheEarlySendScheduler(
                    enable_overlap=True
                )._record_hicache_prefix_early_send_event(True),
                (None, None),
            )
            self.assertEqual(
                _HiCacheEarlySendScheduler(
                    cache_owned=False
                )._record_hicache_prefix_early_send_event(True),
                (None, None),
            )
            self.assertEqual(
                _HiCacheEarlySendScheduler()._record_hicache_prefix_early_send_event(
                    False
                ),
                (None, None),
            )
            # Finished acks in ack_load_queue do not trigger an unnecessary fence.
            self.assertEqual(
                _HiCacheEarlySendScheduler(
                    ack_queue=[_FakeAck([10], finished=True)]
                )._record_hicache_prefix_early_send_event(False),
                (None, None),
            )
            cur_sched = _HiCacheEarlySendScheduler(
                h2d_on_current=True, ack_queue=[_FakeAck([10])]
            )
            ev, inflight_nodes = cur_sched._record_hicache_prefix_early_send_event(
                False
            )
            self.assertIsNotNone(ev)
            self.assertIsNone(inflight_nodes)
            self.assertEqual(cur_sched.recorded_streams, [cur_sched.cur_stream])

    def test_buffer_only_load_ids_fence_all_without_tree_lookup(self):
        """Synthetic load IDs cannot name a tree path, even in a merged ACK."""
        req = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=20)
        for node_ids in ([-1], [10, -2]):
            with (
                self.subTest(node_ids=node_ids),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
                envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
            ):
                tree_core = Mock()
                tree_core.collect_path_info.side_effect = OverflowError(
                    "negative load ID cannot be converted to usize"
                )
                sched = _HiCacheEarlySendScheduler(
                    ack_queue=[_FakeAck(node_ids)], tree_core=tree_core
                )
                ev, nodes = sched._record_hicache_prefix_early_send_event(False)
                self.assertIsNotNone(ev)
                self.assertEqual(sched.recorded_streams, [sched.h2d_stream])
                self.assertIsNone(nodes)
                self.assertTrue(sched._req_depends_on_inflight_hicache_load(req, nodes))
                tree_core.collect_path_info.assert_not_called()

    def test_per_request_dependency_skips_unrelated_device_prefix_and_fences_overlap(
        self,
    ):
        # Tree:
        #   root -> 1 -> 10 (inflight load anchor)
        #   root -> 1 -> 10 -> 11 (descendant of inflight load)
        #   root -> 2 -> 20 (disjoint device-resident branch)
        tree_core = _FakeTreeCore(
            {
                1: (1,),
                10: (1, 10),
                11: (1, 10, 11),
                20: (2, 20),
            }
        )
        sched = _HiCacheEarlySendScheduler(
            ack_queue=[_FakeAck([10])], tree_core=tree_core
        )
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            ev, inflight_nodes = sched._record_hicache_prefix_early_send_event(False)

        self.assertIsNotNone(ev)
        self.assertEqual(inflight_nodes, {1, 10})

        independent = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=20)
        same_node = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=10)
        split_ancestor = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=1)
        descendant = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=11)
        host_loaded = _FakeReq(host_hit_length=0, host_loaded_length=64, last_node=20)
        missing_node = _FakeReq(host_hit_length=0, host_loaded_length=0, last_node=999)

        self.assertFalse(
            sched._req_depends_on_inflight_hicache_load(independent, inflight_nodes)
        )
        self.assertTrue(
            sched._req_depends_on_inflight_hicache_load(same_node, inflight_nodes)
        )
        self.assertTrue(
            sched._req_depends_on_inflight_hicache_load(split_ancestor, inflight_nodes)
        )
        self.assertTrue(
            sched._req_depends_on_inflight_hicache_load(descendant, inflight_nodes)
        )
        self.assertTrue(
            sched._req_depends_on_inflight_hicache_load(host_loaded, inflight_nodes)
        )
        # Missing node ID falls back conservatively to fencing.
        self.assertTrue(
            sched._req_depends_on_inflight_hicache_load(missing_node, inflight_nodes)
        )
        # Missing inflight node set (e.g. evicted ack anchor or no tree_core) fences conservatively.
        self.assertTrue(sched._req_depends_on_inflight_hicache_load(independent, None))

    def test_run_batch_fences_delayed_h2d_sender_without_blocking_independent_req(self):
        # Simulated device KV pages (page_size=64):
        #   pages [0, 1] (tokens 0..127): host-loaded prefix for req_host (stale=-1 until H2D finishes)
        #   pages [2, 3] (tokens 128..255): device-resident prefix for req_indep (valid=1002, 1003)
        page_kv_storage = {0: -1, 1: -1, 2: 1002, 3: 1003}
        req_to_token = torch.zeros((2, 256), dtype=torch.int64)
        req_to_token[0, :128] = torch.arange(0, 128)
        req_to_token[1, :128] = torch.arange(128, 256)

        h2d_done = threading.Event()
        h2d_stream = SimpleNamespace(gate=h2d_done)
        cur_stream = SimpleNamespace(gate=threading.Event())
        cur_stream.gate.set()

        ack = SimpleNamespace(
            node_ids=[10],
            finish_event=SimpleNamespace(query=lambda: h2d_done.is_set()),
        )
        tree_core = _FakeTreeCore({10: (1, 10), 20: (2, 20)})
        harness = _RunBatchHarness(
            h2d_stream=h2d_stream,
            cur_stream=cur_stream,
            ack_queue=[ack],
            tree_core=tree_core,
            req_to_token=req_to_token,
        )

        kv_mgr = _FakeTransferManager(page_kv_storage)

        def _make_sender(room: int):
            sender = CommonKVSender.__new__(CommonKVSender)
            sender.kv_mgr = kv_mgr
            sender.bootstrap_room = room
            sender.aux_index = None
            sender.conclude_state = None
            sender.num_kv_indices = 4
            sender.curr_idx = 0
            sender._transfer_start_time = None
            sender._transfer_num_kv_indices = 0
            sender._transfer_num_state_indices = 0
            sender._early_send_wait_event = None
            sender.trace_ctx = SimpleNamespace(copy_for_thread=lambda: None)
            return sender

        req_host = _FakeReq(
            rid="req-host",
            prefix_len=128,
            host_hit_length=128,
            host_loaded_length=128,
            last_node=10,
            kv=SimpleNamespace(cache_protected_len=128, req_pool_idx=0),
            disagg_kv_sender=_make_sender(room=101),
        )
        req_indep = _FakeReq(
            rid="req-indep",
            prefix_len=128,
            host_hit_length=0,
            host_loaded_length=0,
            last_node=20,
            kv=SimpleNamespace(cache_protected_len=128, req_pool_idx=1),
            disagg_kv_sender=_make_sender(room=202),
        )

        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
            hicache_consumer_index=0,
            reqs=[req_host, req_indep],
            get_model_worker_batch=lambda: SimpleNamespace(),
        )

        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            harness.run_batch(batch)

        # Independent device-resident prefix must complete WITHOUT waiting on the blocked H2D gate.
        self.assertTrue(
            kv_mgr.chunk_done[202].wait(timeout=2.0),
            "independent device-resident prefix was blocked by unrelated H2D event",
        )
        self.assertEqual(kv_mgr.received_wait_events[202], [None])
        self.assertEqual(kv_mgr.received_chunks[202], [((0, 2), [1002, 1003])])

        # Host-loaded request must wait on the H2D event before reading KV.
        self.assertFalse(kv_mgr.chunk_done[101].is_set())
        self.assertEqual(len(kv_mgr.received_wait_events[101]), 1)
        self.assertIs(kv_mgr.received_wait_events[101][0].recorded_stream, h2d_stream)
        # Sender event slot must be cleared after submission.
        self.assertIsNone(req_host.disagg_kv_sender._early_send_wait_event)

        # Also exercise a follow-up batch with load_pending=False while the prior
        # H2D ack is still unfinished: an overlapping device-matched request must
        # still be fenced, while a disjoint branch sends immediately.
        req_overlap = _FakeReq(
            rid="req-overlap",
            prefix_len=128,
            host_hit_length=0,
            host_loaded_length=0,
            last_node=1,
            kv=SimpleNamespace(cache_protected_len=128, req_pool_idx=0),
            disagg_kv_sender=_make_sender(room=303),
        )
        req_indep2 = _FakeReq(
            rid="req-indep-2",
            prefix_len=128,
            host_hit_length=0,
            host_loaded_length=0,
            last_node=20,
            kv=SimpleNamespace(cache_protected_len=128, req_pool_idx=1),
            disagg_kv_sender=_make_sender(room=404),
        )
        followup_batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
            hicache_consumer_index=-1,
            reqs=[req_overlap, req_indep2],
            get_model_worker_batch=lambda: SimpleNamespace(),
        )
        with (
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True),
            envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_HICACHE_PREFIX.override(True),
        ):
            harness.run_batch(followup_batch)

        self.assertTrue(
            kv_mgr.chunk_done[404].wait(timeout=2.0),
            "disjoint follow-up request was blocked by unfinished ack_load_queue entry",
        )
        self.assertEqual(kv_mgr.received_wait_events[404], [None])
        self.assertFalse(kv_mgr.chunk_done[303].is_set())
        self.assertIs(kv_mgr.received_wait_events[303][0].recorded_stream, h2d_stream)

        # Simulate delayed H2D completion writing the real prefix KV pages, then signal the event.
        page_kv_storage[0] = 5000
        page_kv_storage[1] = 5001
        h2d_done.set()

        self.assertTrue(kv_mgr.chunk_done[101].wait(timeout=2.0))
        self.assertTrue(kv_mgr.chunk_done[303].wait(timeout=2.0))
        kv_mgr.join_all()
        self.assertEqual(kv_mgr.received_chunks[101], [((0, 2), [5000, 5001])])
        self.assertEqual(kv_mgr.received_chunks[303], [((0, 2), [5000, 5001])])
        self.assertEqual(req_host.start_send_idx, 128)
        self.assertEqual(req_indep.start_send_idx, 128)
        self.assertEqual(req_overlap.start_send_idx, 128)
        self.assertEqual(req_indep2.start_send_idx, 128)


if __name__ == "__main__":
    unittest.main()

import queue
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, Mock, patch

import numpy as np

from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mori_stub import mori_stub
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def make_sender(manager_type, room=42, *, sender_type=CommonKVSender):
    manager = object.__new__(manager_type)
    manager.disaggregation_mode = DisaggregationMode.PREFILL
    manager.request_status = {}
    manager.transfer_infos = {room: {"127.0.0.1:1234": SimpleNamespace(dst_port=1234)}}
    manager.is_dummy_cp_rank = False
    manager.enable_all_cp_ranks_for_transfer = False
    manager.attn_cp_size = 1
    manager.attn_cp_rank = 0
    manager.enable_staging = False
    manager._staging_outstanding = {}
    manager._deferred_ack_targets = {}
    manager._deferred_ack_poisoned_rooms = set()
    manager._num_shards = 1
    manager.transfer_queues = [queue.Queue()]
    manager._transfer_queues = manager.transfer_queues
    with get_context().override_server_args(dp_size=1, enable_trace=False):
        sender = sender_type(manager, "unused", room)
    return sender, manager, manager.transfer_queues[0]


class FakePPStatus(dict):
    """PP rank 0's request_status: local statuses plus one peer stage."""

    def __init__(self, local, peer):
        super().__init__(local)
        self.peer = peer

    def collect(self, room):
        return [self.get(room), self.peer.get(room)]


class TestCommonSenderLifecycle(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        # These tests exercise Mori's Python queue adapter, not its RDMA engine.
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        cls.mori_manager = MoriKVManager

    def test_two_chunks_keep_backend_queue_contracts(self):
        for manager_type in (MooncakeKVManager, self.mori_manager, NixlKVManager):
            with self.subTest(backend=manager_type.__name__):
                sender, manager, chunks = make_sender(manager_type)
                sender.init(4, aux_index=9)
                sender.send(np.array([10, 11], dtype=np.int32), num_kv_tokens=128)
                sender.send(
                    np.array([12, 13], dtype=np.int32),
                    state_indices=[[3, 4], None],
                    num_kv_tokens=100,
                )
                first, last = chunks.get_nowait(), chunks.get_nowait()
                np.testing.assert_array_equal(first.prefill_kv_indices, [10, 11])
                self.assertEqual(first.index_slice, slice(0, 2))
                self.assertFalse(first.is_last_chunk)
                self.assertIsNone(first.prefill_aux_index)
                self.assertIsNone(first.state_indices)
                np.testing.assert_array_equal(last.prefill_kv_indices, [12, 13])
                self.assertEqual(last.index_slice, slice(2, 4))
                self.assertTrue(last.is_last_chunk)
                self.assertEqual(last.prefill_aux_index, 9)
                np.testing.assert_array_equal(last.state_indices[0], [3, 4])
                self.assertIsNone(last.state_indices[1])
                self.assertEqual(last.num_kv_tokens, 100)
                self.assertEqual(sender._transfer_num_kv_indices, 4)
                self.assertEqual(sender._transfer_num_state_indices, 2)

    def test_mori_consumes_early_event_once_and_skips_cp_replicated_state(self):
        sender, manager, chunks = make_sender(self.mori_manager)
        manager.attn_cp_size = 2
        manager.attn_cp_rank = 1
        sender.init(2, aux_index=9)
        event = object()
        sender._early_send_wait_event = event
        with get_context().override_server_args(enable_dsa_cache_layer_split=False):
            sender.send(np.array([10], dtype=np.int32))
            sender.send(np.array([11], dtype=np.int32), state_indices=[[3]])
        first, last = chunks.get_nowait(), chunks.get_nowait()
        self.assertIs(first.wait_event, event)
        self.assertIsNone(last.wait_event)
        self.assertIsNone(last.state_indices)
        self.assertEqual(sender._transfer_num_state_indices, 0)

    def test_success_waits_for_deferred_staging_chunk(self):
        sender, manager, _ = make_sender(MooncakeKVManager)
        manager.request_status[42] = KVPoll.Success
        manager._staging_outstanding[42] = 1
        self.assertEqual(sender.poll(), KVPoll.Transferring)
        manager._staging_outstanding[42] = 0
        self.assertEqual(sender.poll(), KVPoll.Success)

    def test_pp_consensus_poll_concludes_on_the_slowest_stage(self):
        sender, manager, _ = make_sender(MooncakeKVManager)
        manager.bootstrap_timeout = 300
        peer = {}
        manager.request_status = FakePPStatus(manager.request_status, peer)
        manager.request_status[42] = KVPoll.Success
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Bootstrapping)
        peer[42] = KVPoll.Transferring
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Transferring)
        peer[42] = KVPoll.Success
        manager._staging_outstanding[42] = 1
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Transferring)
        manager._staging_outstanding[42] = 0
        self.assertEqual(sender.poll_pp_consensus(), KVPoll.Success)
        self.assertEqual(sender.conclude_state, KVPoll.Success)

    def test_mooncake_trace_context_reaches_worker_and_finishes(self):
        trace = Mock(tracing_enable=True)
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.get_observability",
                return_value=SimpleNamespace(enable_trace=True),
            ),
            patch(
                "sglang.srt.disaggregation.common.conn.TraceReqContext",
                return_value=trace,
            ),
        ):
            sender, manager, chunks = make_sender(
                MooncakeKVManager, sender_type=MooncakeKVSender
            )
        sender.init(1, aux_index=9)
        sender.send(np.array([1], dtype=np.int32))
        self.assertIs(chunks.get_nowait().trace_ctx, trace.copy_for_thread.return_value)
        trace.trace_req_start.assert_called_once()
        trace.trace_slice_start.assert_called_once_with("mooncake_send", 1, ANY)
        trace.trace_slice_end.assert_called_once_with("mooncake_send", 1)
        manager.request_status[42] = KVPoll.Success
        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(sender.poll(), KVPoll.Success)
        trace.trace_req_finish.assert_called_once()

    def test_failed_pp_send_drains_before_releasing_private_pages(self):
        for peer_failure in (False, True):
            with self.subTest(peer_failure=peer_failure):
                sender, manager, _ = make_sender(MooncakeKVManager)
                manager.req_to_decode_prefix_len = {42: 0}
                manager.failure_records = {}
                manager.failure_lock = threading.Lock()
                manager.request_status[42] = KVPoll.Transferring
                manager._staging_outstanding[42] = 1
                req = SimpleNamespace(
                    rid="r",
                    bootstrap_room=42,
                    disagg_kv_sender=sender,
                    _pp_deferred_prefill_checkpoint=True,
                    kv=SimpleNamespace(holds_kv=True),
                    metadata_buffer_index=7,
                    to_finish=None,
                    finished_reason=FINISH_ABORT(),
                    time_stats=Mock(),
                )
                scheduler = SchedulerDisaggregationPrefillMixin()
                scheduler.req_to_metadata_buffer_idx_allocator = Mock()
                scheduler.request_retirer = Mock()
                scheduler.metrics_reporter = Mock(enable_metrics=False)

                def finish_read(_):
                    self.assertEqual(manager.request_status[42], KVPoll.Failed)
                    self.assertEqual(req.metadata_buffer_index, 7)
                    scheduler.request_retirer.release.assert_not_called()
                    manager._staging_outstanding[42] = 0

                with (
                    published_topology(pp_size=2),
                    patch(
                        "sglang.srt.disaggregation.common.conn.time.sleep",
                        side_effect=finish_read,
                    ) as wait,
                ):
                    if peer_failure:
                        scheduler.handle_inflight_transfer_failure(req)
                    else:
                        self.assertTrue(scheduler._retire_aborted_prefill_result(req))
                        scheduler.req_to_metadata_buffer_idx_allocator.free.assert_called_once_with(
                            7
                        )
                wait.assert_called_once()
                self.assertNotIn(42, manager.request_status)
                scheduler.request_retirer.release.assert_called_once_with(
                    req, checkpoint=False
                )

    def test_unsettled_pp_send_cannot_release_metadata(self):
        sender, manager, _ = make_sender(MooncakeKVManager)
        manager.failure_records = {}
        manager.failure_lock = threading.Lock()
        req = SimpleNamespace(
            rid="r",
            disagg_kv_sender=sender,
            metadata_buffer_index=7,
            _pp_deferred_prefill_checkpoint=True,
        )
        scheduler = SchedulerDisaggregationPrefillMixin()
        scheduler.req_to_metadata_buffer_idx_allocator = Mock()
        manager._staging_outstanding[42] = 1
        with (
            envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT.override(0.0),
            self.assertRaises(TimeoutError),
        ):
            scheduler.release_prefill_sender(req, abort_sender=True)
        manager.poison_deferred_ack_room(42)
        manager._staging_outstanding[42] = 0
        with self.assertRaisesRegex(RuntimeError, "still be reading"):
            scheduler.release_prefill_sender(req, abort_sender=True)
        self.assertEqual(req.metadata_buffer_index, 7)
        scheduler.req_to_metadata_buffer_idx_allocator.free.assert_not_called()

    def test_prefill_abort_release_clears_room_state(self):
        for abort_fails in (False, True):
            with self.subTest(abort_fails=abort_fails):
                sender, manager, _ = make_sender(
                    MooncakeKVManager, sender_type=MooncakeKVSender
                )
                manager.deferred_bootstrap = None
                manager.req_to_decode_prefix_len = {42: 0}
                manager.failure_records = {}
                manager.failure_lock = threading.Lock()
                manager._staging_ctx = None
                manager._maybe_ack_drained_abort = Mock()
                if abort_fails:
                    sender.abort = Mock(side_effect=RuntimeError("transport down"))
                req = SimpleNamespace(
                    rid="r", disagg_kv_sender=sender, pending_bootstrap=True
                )
                scheduler = SimpleNamespace(
                    clear_pending_chunk_send=Mock(),
                    req_to_metadata_buffer_idx_allocator=None,
                )
                with patch(
                    "sglang.srt.disaggregation.prefill.maybe_release_metadata_buffer"
                ):
                    SchedulerDisaggregationPrefillMixin.release_prefill_sender(
                        scheduler, req, abort_sender=True
                    )
                self.assertNotIn(42, manager.request_status)
                self.assertNotIn(42, manager.transfer_infos)
                self.assertNotIn(42, manager.req_to_decode_prefix_len)
                self.assertNotIn(42, manager.failure_records)
                manager._maybe_ack_drained_abort.assert_called_once_with(42)


if __name__ == "__main__":
    unittest.main()

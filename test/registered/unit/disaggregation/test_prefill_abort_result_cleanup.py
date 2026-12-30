from array import array
from queue import SimpleQueue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, MooncakeKVSender
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


class _Req(FakeReq):
    def __init__(self, *, allocated: bool = True):
        self.rid = "aborted-prefill"
        self.cache_request_handle = CacheRequestHandle(self.rid, 0)
        self.kv = ReqKvInfo(
            req_pool_idx=1 if allocated else None,
            kv_allocated_len=1 if allocated else 0,
            mamba_pool_idx=object() if allocated else None,
        )
        self.metadata_buffer_index = 7 if allocated else -1
        self.pending_bootstrap = allocated
        self.disagg_kv_sender = Mock()
        self.to_finish = FINISH_ABORT() if allocated else None
        self.finished_reason = None if allocated else FINISH_ABORT()
        self.discard_output_reason = None
        self.session = None
        self.get_mm_token_counts = Mock()
        self.release_mm_inputs_on_abort = Mock()
        self.return_logprob = False
        self.return_sampling_mask = False
        self.grammar = None
        self.output_ids = []
        self.origin_input_ids = list(range(100))
        self.extend_end = None
        self.time_stats = SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_last_chunked_prefill_finish_time=Mock(),
            set_completion_time=Mock(),
        )

    def finished(self):
        return self.finished_reason is not None

    def update_finish_state(self):
        self.finished_reason = self.to_finish
        self.to_finish = None


class _Scheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self):
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.tree_cache = Mock()
        self.request_retirer = release_only_retirer(self.tree_cache)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.send_kv_chunk = Mock()
        self.output_streamer = Mock()
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.req_to_metadata_buffer_idx_allocator = Mock()
        self.enable_hicache_storage = True
        self.chunked_req = None


def _batch(req):
    return SimpleNamespace(
        reqs=[req],
        chunked_req=None,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _result():
    return GenerationBatchResult(next_token_ids=torch.tensor([11]))


def _free_req(req, _tree_cache, *, checkpoint):
    assert checkpoint is False
    req.kv.req_pool_idx = None
    req.kv.mark_kv_released()
    req.kv.mamba_pool_idx = None


@pytest.mark.parametrize(
    "capacity,customized_info,error",
    [
        (4096, {1: ["x" * 8192]}, "exceeds"),
        (4096, {"scores": [lambda: None]}, "Invalid customized_info"),
        (4096, {1: [0.5]}, "Expected `str`"),
        (4096, {"scores": 1}, "Expected `array`"),
        (0, {"scores": [0.5]}, "SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES"),
    ],
    ids=["overflow", "encoding", "non-string-key", "non-list-value", "disabled"],
)
def test_customized_info_failure_is_request_local(capacity, customized_info, error):
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.enable_staging = False
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=1,
        translate_kv_indices_for_transfer=lambda indices: indices,
        storage=None,
    )
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor([[0]]))
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
        )
    )
    with envs.SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES.override(capacity):
        scheduler.disagg_metadata_buffers = MetadataBuffers(
            size=1,
            hidden_size=1,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=1,
        )
    valid_info = {"scores": [0.5]} if capacity else None
    for index, payload in enumerate((customized_info, valid_info)):
        req = Req(f"customized-info-{index}", "", array("q", [1]), SamplingParams())
        req.kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=1)
        req.metadata_buffer_index = 0
        req.extend_end = 1
        req.output_ids.append(2)
        req.customized_info = payload
        req.disagg_kv_sender = Mock()
        req.disagg_kv_sender.supports_host_tensor_indices = False
        req.disagg_kv_sender.get_max_transfer_tokens.return_value = None

        scheduler._send_kv_chunk(req, last_chunk=True)

        if index == 0:
            assert isinstance(req.finished_reason, FINISH_ABORT)
            assert req.finished_reason.status_code == 500
            assert error in req.finished_reason.message
            req.disagg_kv_sender.abort.assert_called_once_with()
            req.disagg_kv_sender.send.assert_not_called()
            assert req.customized_info is None
        else:
            assert not req.finished()
            req.disagg_kv_sender.abort.assert_not_called()
            req.disagg_kv_sender.send.assert_called_once()
            assert (
                scheduler.disagg_metadata_buffers.get_customized_info(0)
                == req.customized_info
            )

    with (
        patch.object(
            scheduler.disagg_metadata_buffers,
            "set_buf",
            side_effect=RuntimeError("device failure"),
        ),
        pytest.raises(RuntimeError, match="device failure"),
    ):
        scheduler._send_kv_chunk(req, last_chunk=True)


class TestPP0Handoff(CustomTestCase):
    def _handoff(self, *, on_send=None):
        scheduler = _Scheduler()
        scheduler.send_kv_chunk.side_effect = on_send
        outputs = []
        scheduler.output_streamer = SchedulerOutputStreamer(
            send_to_detokenizer=SimpleNamespace(send_output=outputs.append),
            tree_cache=None,
            server_args=SimpleNamespace(enable_lmcache=False),
            is_generation=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            disaggregation_mode=DisaggregationMode.PREFILL,
            skip_tokenizer_init=False,
            enable_hicache_storage=lambda: False,
        )
        req = Req("handoff", "", array("q", [1]), SamplingParams())
        req.bootstrap_host = "localhost"
        req.disagg_kv_sender = Mock()
        req.disagg_kv_sender.can_ack_handoff.return_value = True
        req.extend_end = 1
        move([req], scheduler.prefill_launched_reqs)
        with patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache"):
            scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        return scheduler, req, outputs

    def test_handoff_does_not_retire_or_mask_peer_failure(self):
        for failed in (False, True):
            with (
                self.subTest(failed=failed),
                published_topology(pp_size=2),
                envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(True),
            ):
                scheduler, req, outputs = self._handoff()
                self.assertEqual(len(outputs), 1)
                self.assertEqual(
                    outputs[0].finished_reasons, [FINISH_LENGTH(0).to_json()]
                )
                self.assertIn(req, scheduler.disagg_prefill_transfer_queue)
                self.assertFalse(req.finished())
                self.assertTrue(req.finished_output)
                self.assertFalse(req.time_stats.completion_time)

                scheduler.scheduler_stage_metrics = None
                scheduler.attn_cp_cpu_group = scheduler.attn_tp_cpu_group = None
                scheduler.metrics_reporter.enable_metrics = False
                scheduler._release_mm_inputs = Mock()
                scheduler.request_retirer = Mock()
                with patch(
                    "sglang.srt.disaggregation.prefill.poll_and_all_reduce_attn_cp_tp_group",
                    return_value=[KVPoll.Success],
                ):
                    done = scheduler.process_disagg_prefill_transfer_queue(
                        {req.rid: failed}
                    )
                self.assertEqual(done, [req])
                self.assertIsInstance(
                    req.finished_reason, FINISH_ABORT if failed else FINISH_LENGTH
                )
                self.assertGreater(req.time_stats.completion_time, 0)
                self.assertEqual(len(outputs), 1)

    def test_mooncake_handoff_requires_an_accepted_final_chunk(self):
        """A rejected final enqueue must leave the HTTP response to consensus."""
        for case in (
            "accepted",
            "partial",
            "failed",
            "cleared",
            "missing_peer",
            "worker_failure",
        ):
            with (
                self.subTest(case=case),
                published_topology(pp_size=2),
                envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(True),
            ):
                # Use the real sender and enqueue path, without starting RDMA workers.
                mgr = object.__new__(MooncakeKVManager)
                mgr.disaggregation_mode = DisaggregationMode.PREFILL
                mgr.sender_trace_module = None
                mgr.deferred_bootstrap = None
                mgr.is_dummy_cp_rank = mgr.enable_all_cp_ranks_for_transfer = False
                mgr.kv_shard_size = 1
                mgr.request_status = {1: KVPoll.WaitingForInput}
                mgr.transfer_infos = {1: {"127.0.0.1:80": object()}}
                mgr.transfer_queues = [SimpleQueue()]
                mgr._send_records = None
                sender = MooncakeKVSender(mgr, "localhost", 1)
                sender.init(num_kv_indices=2, aux_index=0)
                sender.send([0])
                self.assertFalse(mgr.transfer_queues[0].get_nowait().is_last_chunk)

                def submit(req, *, last_chunk):
                    self.assertTrue(last_chunk)
                    req.disagg_kv_sender = sender
                    if case == "partial":
                        return
                    if case == "failed":
                        mgr.request_status[1] = KVPoll.Failed
                    elif case == "cleared":
                        mgr.request_status.clear()
                    elif case == "missing_peer":
                        mgr.transfer_infos.clear()
                    sender.send([1])
                    if case == "worker_failure":
                        mgr.request_status[1] = KVPoll.Failed

                scheduler, req, outputs = self._handoff(on_send=submit)
                self.assertEqual(
                    mgr.transfer_queues[0].qsize(),
                    int(case in ("accepted", "worker_failure")),
                )
                self.assertEqual(len(outputs), int(case == "accepted"))
                self.assertEqual(bool(req.finished_output), case == "accepted")
                self.assertIn(req, scheduler.disagg_prefill_transfer_queue)
                self.assertFalse(req.finished())
                self.assertIsNone(sender.conclude_state)

    def test_send_abort_never_acknowledged_as_success(self):
        def abort(req, *, last_chunk):
            req.finish_outside_step(FINISH_ABORT("metadata error"))

        with (
            published_topology(pp_size=2),
            envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(True),
        ):
            _, req, outputs = self._handoff(on_send=abort)
            self.assertIsInstance(req.finished_reason, FINISH_ABORT)
            self.assertFalse(req.finished_output)
            self.assertEqual(outputs, [])

    def test_ordinary_responses_wait_for_consensus(self):
        for enabled, size, rank in ((False, 2, 0), (True, 1, 0), (True, 2, 1)):
            with (
                self.subTest(enabled=enabled, size=size, rank=rank),
                published_topology(pp_size=size, ranks={"world_rank": rank}),
                envs.SGLANG_PP0_EARLY_HTTP_RESPONSE.override(enabled),
            ):
                scheduler, req, outputs = self._handoff()
                self.assertIn(req, scheduler.disagg_prefill_transfer_queue)
                self.assertFalse(req.finished_output)
                self.assertEqual(outputs, [])


class TestPrefillCompleteResult(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            disaggregation_decode_allocation_policy="prefill_complete"
        )
        override.install()
        self.addCleanup(override.restore)

    @patch("sglang.srt.disaggregation.prefill.checkpoint_kv_cache")
    def test_ready_observes_accepted_token_and_speculative_sidecars(self, cache):
        scheduler = _Scheduler()
        scheduler.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        req = _Req()
        req.to_finish = None
        req.time_stats.set_prefill_transfer_queue_entry_time = Mock()
        draft = SimpleNamespace(
            hidden_states=torch.tensor([[1.0, 2.0]]),
            topk_p=torch.tensor([[0.75, 0.25]]),
            topk_index=torch.tensor([[3, 4]]),
            dsa_topk_indices=torch.tensor([[5, 6]]),
        )
        batch = _batch(req)
        batch.spec_info = draft
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([11]), next_draft_input=draft
        )
        observed = []

        def ready():
            observed.append(
                (
                    list(req.output_ids),
                    req.hidden_states_tensor.tolist(),
                    req.output_dsa_topk_indices.tolist(),
                    req in scheduler.disagg_prefill_transfer_queue,
                )
            )

        req.disagg_kv_sender.mark_prefill_complete.side_effect = ready
        move([req], scheduler.prefill_launched_reqs)
        scheduler.process_batch_result_disagg_prefill(batch, result)
        self.assertEqual(observed, [([11], [1.0, 2.0], [5, 6], True)])
        self.assertTrue(req.pending_bootstrap)
        scheduler.send_kv_chunk.assert_not_called()

    @patch(
        "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
        side_effect=_free_req,
    )
    def test_aborted_final_result_never_publishes_ready(self, release):
        scheduler = _Scheduler()
        req = _Req()
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertTrue(req.finished())
        self.assertFalse(req.kv.holds_kv)
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        release.assert_called_once_with(req, scheduler.tree_cache, checkpoint=False)
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()

    @patch("sglang.srt.disaggregation.prefill.should_force_retry", return_value=True)
    def test_discarded_attempt_never_publishes_ready(self, force_retry):
        scheduler = _Scheduler()
        req = _Req()
        req.to_finish = None
        retried = []
        scheduler.optimistic_release_and_requeue = lambda r: retried.append(r)
        scheduler.process_batch_result_disagg_prefill(_batch(req), _result())
        self.assertEqual(retried, [req])
        self.assertEqual(req.output_ids, [])
        self.assertEqual(list(scheduler.disagg_prefill_transfer_queue), [])
        req.disagg_kv_sender.mark_prefill_complete.assert_not_called()


class _EarlySendScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, device_module):
        self.device_module = device_module
        self.enable_staging = False
        self.enable_overlap = True
        self.forward_stream = object()
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=4)
        self.send_kv_chunk = Mock()


def test_early_send_wait_event_comes_from_the_scheduler_device_module():
    """The early-send event is created on the scheduler's device.

    forward_stream is built from that same device, and an event of one accelerator
    cannot record against another's stream. Resolving the module from the process
    default instead reinstates that mismatch whenever --device names something
    other than the default accelerator.
    """
    recorded = []

    class _Event:
        def record(self, stream):
            recorded.append(stream)

    scheduler = _EarlySendScheduler(SimpleNamespace(Event=_Event))
    req = SimpleNamespace(
        pending_bootstrap=False,
        prefix_len=8,
        host_hit_length=0,
        early_send_prefix_end=None,
        start_send_idx=0,
        disagg_kv_sender=SimpleNamespace(_early_send_wait_event=None),
    )

    with envs.SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX.override(True):
        scheduler.maybe_send_cached_prefix_chunk(req)

    assert isinstance(req.disagg_kv_sender._early_send_wait_event, _Event)
    assert recorded == [scheduler.forward_stream]
    scheduler.send_kv_chunk.assert_called_once()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""CPU unit tests for PP disaggregated prefill early KV transfer and grammar advancement."""

from __future__ import annotations

import os
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.common.conn import CommonKVSender
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.environ import _handle_deprecated_envs, envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeTimeStats:
    def __init__(self):
        self.prefill_finished = 0
        self.transfer_queue_entry = 0
        self.completion = 0
        self.trace_ctx = SimpleNamespace(abort=lambda **kwargs: None)

    def set_prefill_finished_time(self):
        self.prefill_finished += 1

    def set_prefill_transfer_queue_entry_time(self):
        self.transfer_queue_entry += 1

    def set_completion_time(self):
        self.completion += 1


class _FakeReq(FakeReq):
    def __init__(self, rid: str = "req-1", *, prompt_len: int = 128, **overrides):
        super().__init__()
        self.rid = rid
        self.origin_input_ids = list(range(prompt_len))
        self.extend_end = prompt_len
        self.start_send_idx = 0
        self.skip_radix_cache_insert = False
        self.kv = SimpleNamespace(cache_protected_len=0)
        self.pending_bootstrap = False
        self.bootstrap_host = "10.0.0.1"
        self.beam_group = None
        self.to_finish = None
        self.finished_reason = None
        self.discard_output_reason = None
        self.grammar = None
        self.return_logprob = False
        self.return_routed_experts = False
        self.return_hidden_states = False
        self.return_indexer_topk = False
        self.return_sampling_mask = False
        self.finished_output = None
        self.output_ids = []
        self.hidden_states_tensor = None
        self.output_dsa_topk_indices = None
        self.disagg_kv_sender = SimpleNamespace(
            _early_send_wait_event=None,
            mark_prefill_complete=Mock(),
        )
        self.metadata_buffer_index = 0
        self.time_stats = _FakeTimeStats()
        self.queue_membership = None
        for k, v in overrides.items():
            setattr(self, k, v)

    def finished(self) -> bool:
        return self.finished_reason is not None

    def finish_outside_step(self, reason) -> None:
        self.finished_reason = reason

    def request_finish(self, reason) -> None:
        self.finished_reason = reason


class _PPDisaggScheduler(SchedulerPPMixin, SchedulerDisaggregationPrefillMixin):
    def __init__(
        self,
        *,
        is_first_rank: bool,
        is_last_rank: bool,
        pp_size: int = 2,
        pp_async_batch_depth: int = 0,
        page_size: int = 64,
        supports_prefix_sharing: bool = True,
        output_customized_info=None,
    ):
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.pp_group = SimpleNamespace(
            is_first_rank=is_first_rank,
            is_last_rank=is_last_rank,
        )
        self.pp_loop_size = pp_size + pp_async_batch_depth
        self.mbs = [None] * self.pp_loop_size
        self.mb_metadata = [None] * self.pp_loop_size
        self._pp_last_rank_early_send_pending = None
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: False)
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.disagg_metadata_buffers = SimpleNamespace(
            output_customized_info=output_customized_info
        )
        self.tree_cache = SimpleNamespace(
            supports_prefix_sharing=lambda: supports_prefix_sharing
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(page_size=page_size)
        self.send_kv_chunk = Mock()
        self.checkpoint_disagg_prefill = Mock()
        self.output_streamer = SimpleNamespace(stream_output=Mock())
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=lambda b, r: None,
            move_logprobs_to_cpu=lambda **kwargs: None,
            _maybe_collect_customized_info=lambda i, req, lo: None,
        )
        self._retire_aborted_prefill_result = Mock(return_value=True)
        self._pp_send_dict_to_next_stage = Mock(return_value=[])
        self.enable_overlap = False
        self.enable_staging = False
        self.chunked_req = None


def _make_batch_and_result(reqs, next_token_ids):
    forward_mode = SimpleNamespace(is_prebuilt=lambda: False, is_idle=lambda: False)
    batch = SimpleNamespace(
        reqs=reqs,
        chunked_req=None,
        forward_mode=forward_mode,
        return_logprob=False,
        spec_info=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )
    result = SimpleNamespace(
        logits_output=None,
        next_token_ids=torch.tensor(next_token_ids, dtype=torch.int64),
        extend_input_len_per_req=None,
        extend_logprob_start_len_per_req=None,
        copy_done=None,
        auxiliary_host_output=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
        next_draft_input=None,
        can_run_cuda_graph=False,
    )
    return batch, result


class TestPP2EarlySendAndGrammar(CustomTestCase):
    def test_env_flags_default_false(self):
        for flag in (
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV,
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_GRAMMAR,
        ):
            self.assertFalse(flag.get())
            with flag.override(True):
                self.assertTrue(flag.get())
            self.assertFalse(flag.get())

    def test_legacy_pp2_flags_enable_the_corresponding_options(self):
        with patch.dict(
            os.environ,
            {"SGLANG_PP2_EARLY_SEND_KV": "1", "SGLANG_PP2_EARLY_SEND_GRAMMAR": "0"},
        ):
            with self.assertWarns(UserWarning):
                _handle_deprecated_envs()
            self.assertTrue(envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.get())
            self.assertFalse(envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_GRAMMAR.get())

    def test_stash_gated_on_flag_and_prefill_mode(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        req = _FakeReq()
        batch, _ = _make_batch_and_result([req], [42])
        pp_out = SimpleNamespace(tensors={"next_token_ids": torch.tensor([42])})
        ev = Mock()

        q = deque([(ev, pp_out)])
        sched._pp_send_output_to_next_stage(0, [batch], q, None)
        self.assertIsNone(sched._pp_last_rank_early_send_pending)

        sched.disaggregation_mode = DisaggregationMode.NULL
        with envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True):
            q = deque([(ev, pp_out)])
            sched._pp_send_output_to_next_stage(0, [batch], q, None)
            self.assertIsNone(sched._pp_last_rank_early_send_pending)

        sched.disaggregation_mode = DisaggregationMode.PREFILL
        with envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True):
            q = deque([(ev, pp_out)])
            sched._pp_send_output_to_next_stage(0, [batch], q, None)
            self.assertEqual(
                sched._pp_last_rank_early_send_pending, (batch, ev, pp_out)
            )

    def test_non_last_early_send_reserves_final_page_without_early_checkpoint_and_skips_cancelled(
        self,
    ):
        sched = _PPDisaggScheduler(
            is_first_rank=True, is_last_rank=False, pp_size=2, page_size=64
        )
        events = []

        def record_checkpoint(req):
            events.append(("checkpoint", req.rid))
            req.kv.cache_protected_len = req.extend_end

        def record_send(req, **kwargs):
            events.append(("send", req.rid, kwargs))
            req.start_send_idx = kwargs.get("end_idx", req.extend_end)

        sched.checkpoint_disagg_prefill.side_effect = record_checkpoint
        sched.send_kv_chunk.side_effect = record_send

        # 128 tokens (2 full pages): must reserve final page -> end_idx=64
        page_aligned = _FakeReq("aligned", prompt_len=128)
        # 64 tokens (1 page): reserving final page leaves 0 -> no early send
        one_page = _FakeReq("one_page", prompt_len=64)
        chunked = _FakeReq("chunked", prompt_len=128)
        pending = _FakeReq("pending", prompt_len=128, pending_bootstrap=True)
        cancelled = _FakeReq(
            "cancelled", prompt_len=128, to_finish=FINISH_ABORT("client cancelled")
        )
        discarded = _FakeReq(
            "discarded", prompt_len=128, discard_output_reason=FINISH_ABORT("dropped")
        )
        batch, result = _make_batch_and_result(
            [page_aligned, one_page, chunked, pending, cancelled, discarded],
            [1, 2, 3, 4, 5, 6],
        )
        batch.chunked_req = chunked
        fwd_event = Mock()
        sched.mbs[0] = batch
        sched.mb_metadata[0] = SimpleNamespace(forward_done=fwd_event)

        disagg_cfg = SimpleNamespace(disaggregation_decode_allocation_policy="early")
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=disagg_cfg,
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=disagg_cfg,
            ),
            published_topology(pp_size=2),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True),
        ):
            sched._pp_run_early_kv_send(mb_id=1)
            fwd_event.synchronize.assert_called_once()
            # Must NOT checkpoint inside _pp_run_early_kv_send (avoids stream-0
            # write-through D2H / Mamba copy stalling behind cur_batch).
            sched.checkpoint_disagg_prefill.assert_not_called()
            self.assertEqual(
                events,
                [
                    ("send", "aligned", {"last_chunk": False, "end_idx": 64}),
                ],
            )
            self.assertEqual(page_aligned.start_send_idx, 64)
            self.assertEqual(one_page.start_send_idx, 0)
            self.assertEqual(cancelled.start_send_idx, 0)

            # Verify CommonKVSender._prepare_send_indices treats the reserved
            # 1-of-2 page send as non-final and the trailing page as final.
            sender = object.__new__(CommonKVSender)
            sender.curr_idx = 0
            sender.num_kv_indices = 2
            sender.kv_mgr = SimpleNamespace(
                kv_shard_size=1,
                enable_all_cp_ranks_for_transfer=False,
                is_dummy_cp_rank=False,
            )
            _, _, is_last_early, skip_early = sender._prepare_send_indices(
                np.array([10], dtype=np.int32)
            )
            self.assertFalse(is_last_early)
            self.assertFalse(skip_early)
            _, _, is_last_final, skip_final = sender._prepare_send_indices(
                np.array([11], dtype=np.int32)
            )
            self.assertTrue(is_last_final)
            self.assertFalse(skip_final)

            # Re-invoking early send for the same microbatch is idempotent.
            sched._pp_run_early_kv_send(mb_id=1)
            self.assertEqual(sched.send_kv_chunk.call_count, 1)
            fwd_event.synchronize.assert_called_once()

            # The pipeline still owns these pages until transfer consensus.
            batch_no_chunk, result_no_chunk = _make_batch_and_result(
                [page_aligned, one_page], [1, 2]
            )
            sched.process_batch_result_disagg_prefill(batch_no_chunk, result_no_chunk)
            sched.checkpoint_disagg_prefill.assert_not_called()

    def test_early_send_requires_transport_drain_tracking(self):
        batch, result = _make_batch_and_result([_FakeReq()], [1])
        for last in (False, True):
            sched = _PPDisaggScheduler(is_first_rank=not last, is_last_rank=last)
            sched.mbs[0] = batch
            sched.mb_metadata[0] = SimpleNamespace(forward_done=Mock())
            sched._pp_last_rank_early_send_pending = (
                batch,
                Mock(),
                SimpleNamespace(tensors={"next_token_ids": result.next_token_ids}),
            )
            with (
                self.subTest(last=last),
                published_topology(pp_size=2),
                envs.SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE.override(False),
                envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True),
            ):
                sched._pp_run_early_kv_send(mb_id=1)
                sched.send_kv_chunk.assert_not_called()
                self.assertIsNone(sched._pp_last_rank_early_send_pending)

    def test_pp1_early_send_defers_checkpoint_and_handles_grammar_fallback(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True, pp_size=2)
        events = []
        sched.checkpoint_disagg_prefill.side_effect = lambda req: events.append(
            ("checkpoint", req.rid)
        )
        sched.send_kv_chunk.side_effect = lambda req, **kw: events.append(
            ("send", req.rid, kw["last_chunk"])
        )

        good_grammar = SimpleNamespace(accept_token=Mock(), finished=False)
        bad_grammar = SimpleNamespace(
            accept_token=Mock(side_effect=ValueError("invalid token")),
            finished=False,
        )
        req_plain = _FakeReq("plain")
        req_good_g = _FakeReq("good_g", grammar=good_grammar)
        req_bad_g = _FakeReq("bad_g", grammar=bad_grammar)
        req_cancelled = _FakeReq(
            "cancelled",
            grammar=SimpleNamespace(accept_token=Mock(), finished=False),
            to_finish=FINISH_ABORT("cancelled in flight"),
        )

        batch, result = _make_batch_and_result(
            [req_plain, req_good_g, req_bad_g, req_cancelled], [10, 20, 30, 40]
        )
        ev = Mock()
        pp_out = SimpleNamespace(
            tensors={"next_token_ids": torch.tensor([10, 20, 30, 40])}
        )
        # In PP2 (pp_loop_size=2), mb_id=0 has next_mb_id=1.
        sched.mbs[1] = batch
        sched._pp_last_rank_early_send_pending = (batch, ev, pp_out)

        disagg_cfg = SimpleNamespace(disaggregation_decode_allocation_policy="early")
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=disagg_cfg,
            ),
            patch(
                "sglang.srt.disaggregation.prefill.get_disagg",
                return_value=disagg_cfg,
            ),
            published_topology(pp_size=2, ranks={"world_rank": 1}),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_GRAMMAR.override(True),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
            ev.synchronize.assert_called_once()
            self.assertIsNone(sched._pp_last_rank_early_send_pending)

            # Early send must NOT call checkpoint_disagg_prefill during forward
            # overlap; bad_grammar / cancelled reqs must not send early.
            sched.checkpoint_disagg_prefill.assert_not_called()
            self.assertEqual(
                events,
                [
                    ("send", "plain", True),
                    ("send", "good_g", True),
                ],
            )
            self.assertEqual(req_plain.output_ids, [10])
            self.assertEqual(req_good_g.output_ids, [20])
            self.assertEqual(req_bad_g.output_ids, [])
            self.assertEqual(req_cancelled.output_ids, [])
            req_cancelled.grammar.accept_token.assert_not_called()
            self.assertTrue(getattr(req_plain, "_pp_early_kv_sent", False))
            self.assertTrue(getattr(req_good_g, "_pp_early_kv_sent", False))
            self.assertTrue(getattr(req_good_g, "_pp_early_grammar_accepted", False))
            self.assertFalse(getattr(req_bad_g, "_pp_early_kv_sent", False))
            good_grammar.accept_token.assert_called_once_with(20)
            bad_grammar.accept_token.assert_called_once_with(30)

            sched.process_batch_result_disagg_prefill(batch, result)
            self.assertEqual(req_plain.output_ids, [10])
            self.assertEqual(req_good_g.output_ids, [20])
            self.assertEqual(req_bad_g.output_ids, [30])
            self.assertEqual(req_cancelled.output_ids, [])
            good_grammar.accept_token.assert_called_once_with(20)
            self.assertEqual(bad_grammar.accept_token.call_count, 2)
            # The pages are still in flight until PP consensus.
            sched.checkpoint_disagg_prefill.assert_not_called()
            self.assertEqual(sched.send_kv_chunk.call_count, 2)
            self.assertEqual(req_plain.time_stats.transfer_queue_entry, 1)
            self.assertEqual(req_good_g.time_stats.transfer_queue_entry, 1)
            self.assertIsInstance(req_bad_g.finished_reason, FINISH_ABORT)
            self.assertEqual(
                list(sched.disagg_prefill_transfer_queue), [req_plain, req_good_g]
            )
            sched.output_streamer.stream_output.assert_called_once_with(
                [req_bad_g, req_cancelled], False
            )

    def test_pp_last_rank_skips_early_send_when_customized_info_enabled(self):
        sched = _PPDisaggScheduler(
            is_first_rank=False,
            is_last_rank=True,
            output_customized_info=torch.zeros((1, 16), dtype=torch.uint8),
        )
        req = _FakeReq("r")
        batch, _ = _make_batch_and_result([req], [7])
        sched.mbs[1] = batch
        sched._pp_last_rank_early_send_pending = (
            batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([7])}),
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_allocation_policy="early"
            ),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
        self.assertIsNone(sched._pp_last_rank_early_send_pending)
        sched.send_kv_chunk.assert_not_called()
        sched.checkpoint_disagg_prefill.assert_not_called()

    def test_pp2_async_depth_1_early_send_overlaps_without_checkpoint_stall(self):
        # pp_size=2, pp_async_batch_depth=1 -> pp_loop_size=3.
        # At mb_id=1: prev_mb_id=0, next_first_rank_mb_id=(1+2)%3=0, next_mb_id=2.
        # Both PP0 and PP1 early-send mbs[0] WITHOUT calling checkpoint_disagg_prefill
        # inside _pp_run_early_kv_send (avoiding stream-0 sync behind cur_batch).
        def _make_reqs():
            grammar = SimpleNamespace(accept_token=Mock(), finished=False)
            return [
                _FakeReq("normal", prompt_len=192),
                _FakeReq("grammar", prompt_len=192, grammar=grammar),
                _FakeReq("hidden", prompt_len=192, return_hidden_states=True),
            ]

        pp0_reqs = _make_reqs()
        pp1_reqs = _make_reqs()
        pp0_batch, _ = _make_batch_and_result(pp0_reqs, [11, 22, 33])
        pp1_batch, _ = _make_batch_and_result(pp1_reqs, [11, 22, 33])

        pp0 = _PPDisaggScheduler(
            is_first_rank=True,
            is_last_rank=False,
            pp_size=2,
            pp_async_batch_depth=1,
            supports_prefix_sharing=True,
        )
        pp0.mbs[0] = pp0_batch
        pp0.mb_metadata[0] = SimpleNamespace(forward_done=Mock())

        pp1 = _PPDisaggScheduler(
            is_first_rank=False,
            is_last_rank=True,
            pp_size=2,
            pp_async_batch_depth=1,
            supports_prefix_sharing=True,
        )
        pp1.mbs[0] = pp1_batch
        pp1._pp_last_rank_early_send_pending = (
            pp1_batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([11, 22, 33])}),
        )

        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_GRAMMAR.override(True),
        ):
            pp0._pp_run_early_kv_send(mb_id=1)
            pp1._pp_run_early_kv_send(mb_id=1)

        # Neither stage checkpoints inside _pp_run_early_kv_send.
        pp0.checkpoint_disagg_prefill.assert_not_called()
        pp1.checkpoint_disagg_prefill.assert_not_called()

        # PP1 early-sends final chunk for normal + grammar (hidden skipped).
        self.assertEqual(pp1.send_kv_chunk.call_count, 2)
        pp1_sent_rids = [c.args[0].rid for c in pp1.send_kv_chunk.call_args_list]
        self.assertEqual(pp1_sent_rids, ["normal", "grammar"])
        self.assertTrue(pp1_reqs[0]._pp_early_kv_sent)
        self.assertTrue(pp1_reqs[1]._pp_early_kv_sent)
        self.assertFalse(getattr(pp1_reqs[2], "_pp_early_kv_sent", False))
        self.assertEqual(pp1_reqs[0].output_ids, [11])
        self.assertEqual(pp1_reqs[1].output_ids, [22])
        pp1_reqs[1].grammar.accept_token.assert_called_once_with(22)

        # PP0 sends non-final chunk reserving the final page (192 -> 128).
        pp0_send_by_rid = {
            c.args[0].rid: c.kwargs for c in pp0.send_kv_chunk.call_args_list
        }
        self.assertEqual(
            pp0_send_by_rid["normal"], {"last_chunk": False, "end_idx": 128}
        )

    def test_pp1_skips_grammar_when_grammar_flag_disabled(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        grammar = SimpleNamespace(accept_token=Mock(), finished=False)
        req_g = _FakeReq("g", grammar=grammar)
        batch, _ = _make_batch_and_result([req_g], [99])
        sched.mbs[1] = batch
        sched._pp_last_rank_early_send_pending = (
            batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([99])}),
        )
        with (
            patch(
                "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_KV.override(True),
            envs.SGLANG_OPT_PP_DISAGG_PREFILL_EARLY_SEND_GRAMMAR.override(False),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
        grammar.accept_token.assert_not_called()
        sched.send_kv_chunk.assert_not_called()
        self.assertEqual(req_g.output_ids, [])

    def test_prefill_complete_policy_skips_early_send(self):
        sched = _PPDisaggScheduler(is_first_rank=False, is_last_rank=True)
        req = _FakeReq("r")
        batch, _ = _make_batch_and_result([req], [7])
        sched.mbs[1] = batch
        sched._pp_last_rank_early_send_pending = (
            batch,
            Mock(),
            SimpleNamespace(tensors={"next_token_ids": torch.tensor([7])}),
        )
        with patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_disagg",
            return_value=SimpleNamespace(
                disaggregation_decode_allocation_policy="prefill_complete"
            ),
        ):
            sched._pp_run_early_kv_send(mb_id=0)
        self.assertIsNone(sched._pp_last_rank_early_send_pending)
        sched.send_kv_chunk.assert_not_called()


if __name__ == "__main__":
    unittest.main()

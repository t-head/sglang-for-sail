"""Routing regressions for the optional PPU Draft FlashInfer Graph4."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import flashinfer_dspark_q64_kv4 as candidate
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.model_executor.runner import decode_cuda_graph_runner as graph_runner
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase


register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestDSparkDraftQ64KV4(CustomTestCase):
    def setUp(self):
        self.batch = SimpleNamespace(
            batch_size=4,
            positions=torch.zeros(20, dtype=torch.int64),
            forward_mode=ForwardMode.TARGET_VERIFY,
            actual_forward_mode=ForwardMode.TARGET_VERIFY,
            num_padding=0,
            encoder_lens=None,
            seq_lens_cpu=torch.tensor([6, 128, 2048, 65536], dtype=torch.int64),
            spec_info=SimpleNamespace(
                spec_input_type=SpecInputType.DFLASH_VERIFY,
                num_tokens_per_req=5,
                draft_token_num=5,
                custom_mask=None,
                ragged_verify_layout=None,
            ),
        )
        self.attn = Mock()
        self.attn.workspace_buffer = torch.empty(1)
        self.key = ShapeKey(4, attention_variant=candidate.GRAPH_VARIANT)
        self.wrappers = [object()]
        self.cpu_group = object()
        self.reduce_fallback = Mock()
        self.runner = SimpleNamespace(
            attn_backend=self.attn,
            _dspark_q64_kv4=candidate,
            _dspark_q64_kv4_key=self.key,
            _dspark_q64_kv4_wrappers=self.wrappers,
        )

    def try_replay(self, raw_bs=4, graph_size=4):
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=self.cpu_group))
        with (
            patch.object(graph_runner, "get_parallel", return_value=parallel),
            patch.object(torch.distributed, "all_reduce", self.reduce_fallback),
        ):
            return DecodeCudaGraphRunner._try_dspark_draft_graph4_replay(
                self.runner, self.attn, self.batch, raw_bs, graph_size
            )

    def test_disabled_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop("SGLANG_SAIL_OPT_DSPARK_DRAFT_Q64_KV4", None)
            self.assertFalse(envs.SGLANG_SAIL_OPT_DSPARK_DRAFT_Q64_KV4.get())
        self.runner._dspark_q64_kv4_key = None
        self.assertIsNone(self.try_replay())
        self.attn.init_forward_metadata_out_graph.assert_not_called()

    def test_ineligible_local_rank_still_votes_in_tp_group(self):
        model = SimpleNamespace(
            is_draft_worker=True,
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
        )
        vote = Mock(return_value=[(False, None), (True, None)])
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(world_size=2, all_gather_object=vote)
        )
        self.runner._dspark_q64_kv4 = None
        with (
            patch.object(graph_runner, "get_parallel", return_value=parallel),
            envs.SGLANG_SAIL_OPT_DSPARK_DRAFT_Q64_KV4.override(False),
        ):
            DecodeCudaGraphRunner._configure_dspark_draft_graph4(self.runner, model)
        vote.assert_called_once_with((False, None))
        self.assertIsNone(self.runner._dspark_q64_kv4)

    def test_qualified_replay_prepares_candidate_metadata(self):
        self.assertIs(self.try_replay(), self.key)
        self.attn.init_forward_metadata_out_graph.assert_called_once_with(
            self.batch, verify_wrappers=self.wrappers
        )
        (vote,), kwargs = self.reduce_fallback.call_args
        self.assertEqual(vote.item(), 0)
        self.assertEqual(vote.device.type, "cpu")
        self.assertEqual(
            kwargs, {"op": torch.distributed.ReduceOp.MAX, "group": self.cpu_group}
        )

    def test_padded_and_other_graph_sizes_use_native(self):
        self.assertIsNone(self.try_replay(raw_bs=3))
        self.assertIsNone(self.try_replay(graph_size=8))
        self.batch.num_padding = 1
        self.assertIsNone(self.try_replay())
        self.attn.init_forward_metadata_out_graph.assert_not_called()
        self.reduce_fallback.assert_called_once()

    def test_other_verify_profiles_use_native(self):
        profiles = [
            (self.batch, "actual_forward_mode", ForwardMode.IDLE),
            (self.batch.spec_info, "num_tokens_per_req", 4),
            (self.batch.spec_info, "draft_token_num", 4),
            (self.batch.spec_info, "custom_mask", object()),
            (self.batch.spec_info, "ragged_verify_layout", object()),
        ]
        for obj, field, value in profiles:
            with self.subTest(field=field), patch.object(obj, field, value):
                self.assertIsNone(self.try_replay())
        self.attn.init_forward_metadata_out_graph.assert_not_called()

    def test_rejected_plan_returns_native_selection(self):
        self.attn.init_forward_metadata_out_graph.side_effect = (
            candidate.UnsupportedGraph4("test plan layout mismatch")
        )
        self.assertIsNone(self.try_replay())
        (vote,), _ = self.reduce_fallback.call_args
        self.assertEqual(vote.item(), 1)

    def test_peer_rejection_returns_native_after_local_plan_succeeds(self):
        def reduce_with_peer_failure(vote, **kwargs):
            self.assertEqual(vote.item(), 0)
            vote.fill_(1)

        self.reduce_fallback.side_effect = reduce_with_peer_failure
        self.assertIsNone(self.try_replay())
        self.reduce_fallback.assert_called_once()
        self.attn.init_forward_metadata_out_graph.assert_called_once_with(
            self.batch, verify_wrappers=self.wrappers
        )

    def test_capture_setup_errors_select_native_on_both_ranks(self):
        """任一 rank 的候选准备失败时，两方必须协商选择 native 图。"""
        self.batch.seq_lens_cpu = torch.ones(4, dtype=torch.int64)
        self.attn.prefill_cuda_graph_metadata = {4: self.wrappers}
        for phase in ("metadata", "load", "install"):
            for error_type in (RuntimeError, TypeError, ValueError):
                with self.subTest(phase=phase, error_type=error_type):
                    errors = []

                    def gather(local_error):
                        errors.append(local_error)
                        return [errors[0], None]

                    parallel = SimpleNamespace(
                        tp_group=SimpleNamespace(all_gather_object=gather)
                    )
                    with (
                        patch.object(
                            graph_runner, "get_parallel", return_value=parallel
                        ),
                        patch.object(candidate, "load_module") as load,
                        patch.object(candidate, "install_wrapper") as install,
                    ):
                        fault = {
                            "metadata": self.attn.init_forward_metadata_out_graph,
                            "load": load,
                            "install": install,
                        }[phase]
                        fault.side_effect = error_type("candidate setup failed")
                        result = (
                            DecodeCudaGraphRunner._prepare_dspark_draft_graph4_capture(
                                self.runner, self.batch, self.attn
                            )
                        )
                        self.assertIsNone(result)
                        self.assertEqual(len(errors), 1)
                        self.assertIn("candidate setup failed", errors[0])
                        fault.side_effect = None
                        peer_result = (
                            DecodeCudaGraphRunner._prepare_dspark_draft_graph4_capture(
                                self.runner, self.batch, self.attn
                            )
                        )
                        self.assertIsNone(peer_result)
                        self.assertEqual(errors[1], None)

    def test_missing_capture_wrapper_selects_native(self):
        """查找候选 wrapper 的错误也必须进入 rank 协商。"""
        self.batch.seq_lens_cpu = torch.ones(4, dtype=torch.int64)
        self.attn.prefill_cuda_graph_metadata = {}
        parallel = SimpleNamespace(
            tp_group=SimpleNamespace(all_gather_object=lambda error: [error, None])
        )
        with patch.object(graph_runner, "get_parallel", return_value=parallel):
            self.assertIsNone(
                DecodeCudaGraphRunner._prepare_dspark_draft_graph4_capture(
                    self.runner, self.batch, self.attn
                )
            )

    def test_candidate_workspace_oom_restores_native_state_on_both_ranks(self):
        self.batch.seq_lens_cpu.fill_(1)
        self.attn.prefill_cuda_graph_metadata = {4: self.wrappers}
        native_workspace = self.attn.workspace_buffer
        native_metadata = self.attn.forward_metadata
        candidate_wrappers = [object()]

        def init_metadata(batch, *, in_capture):
            self.attn.prefill_cuda_graph_metadata[4] = candidate_wrappers
            self.attn.forward_metadata = object()

        self.attn.init_forward_metadata_out_graph.side_effect = init_metadata
        self.runner.capture_one_shape = Mock(
            side_effect=lambda *args, **kwargs: self.assertIsNone(
                DecodeCudaGraphRunner._prepare_dspark_draft_graph4_capture(
                    self.runner, self.batch, self.attn
                )
            )
        )
        error = "OutOfMemoryError: candidate workspace OOM"
        gather = Mock(return_value=[error, None])
        parallel = SimpleNamespace(tp_group=SimpleNamespace(all_gather_object=gather))
        with (
            patch.object(graph_runner, "get_parallel", return_value=parallel),
            patch.object(candidate, "load_module"),
            patch.object(candidate, "install_wrapper"),
            patch.object(torch, "empty_like", wraps=torch.empty_like) as allocate,
        ):
            for rank in (0, 1):
                allocate.side_effect = (
                    torch.OutOfMemoryError("candidate workspace OOM")
                    if rank == 0
                    else None
                )
                DecodeCudaGraphRunner._capture_dspark_draft_graph4(self.runner, Mock())
                self.assertIs(self.attn.workspace_buffer, native_workspace)
                self.assertIs(self.attn.forward_metadata, native_metadata)
                self.assertIs(self.attn.prefill_cuda_graph_metadata[4], self.wrappers)
        self.assertEqual(
            [call.args[0] for call in gather.call_args_list], [error, None]
        )
        self.attn.init_forward_metadata_out_graph.assert_called_once()

    def test_ffi_plan_errors_return_native_selection(self):
        """FFI replay plan 失败不得阻断 native 图选择。"""
        stock = [0] * 15
        stock[0], stock[1], stock[3], stock[13], stock[14] = 19, 20, 128, 1, 1
        plan = stock.copy()
        plan[3], plan[11] = 64, 7
        for error_type in (RuntimeError, TypeError, ValueError):
            with self.subTest(error_type=error_type):
                wrapper = SimpleNamespace(
                    is_cuda_graph_enabled=True,
                    _backend="fa2",
                    _kv_layout="NHD",
                    _jit_module=None,
                    _custom_mask_buf=None,
                    _mask_indptr_buf=None,
                    _max_total_num_rows=20,
                    _plan_info=stock,
                    _float_workspace_buffer=torch.empty(1),
                    _int_workspace_buffer=torch.empty(1, dtype=torch.int32),
                    _pin_memory_int_workspace_buffer=torch.empty(1, dtype=torch.int32),
                )
                module = Mock()
                module.plan.side_effect = [plan, error_type("FFI plan failed")]
                candidate.install_wrapper(wrapper, self.batch, module)
                self.runner._dspark_q64_kv4_wrappers = [wrapper]
                self.attn.init_forward_metadata_out_graph.side_effect = (
                    lambda batch, verify_wrappers: verify_wrappers[
                        0
                    ]._cached_module.plan()
                )
                self.assertIsNone(self.try_replay())
                self.assertEqual(wrapper._plan_info, plan)
                module.plan.side_effect = None
                module.plan.return_value = plan
                self.assertIs(self.try_replay(), self.key)


if __name__ == "__main__":
    unittest.main()

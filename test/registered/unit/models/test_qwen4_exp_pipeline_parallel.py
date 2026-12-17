import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    enable_tc_piecewise_cuda_graph,
)
from sglang.srt.models import qwen4_exp, qwen4_exp_mtp
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwenExpContextParallelRows(CustomTestCase):
    def setUp(self):
        self.hidden = torch.arange(8).reshape(4, 2)
        self.positions = torch.arange(4)
        self.batch = SimpleNamespace(mm_input_embeds=None)
        self.model = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=False),
            has_ple=False,
            start_layer=0,
            end_layer=0,
            _terminal_qsa_rows=Mock(return_value=None),
        )
        self.enterContext(
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=True)
        )
        self.shard = self.enterContext(
            patch.object(qwen4_exp, "cp_shard_hidden_states", side_effect=self._shard)
        )
        self.shard_positions = self.enterContext(
            patch.object(qwen4_exp, "cp_shard_position_ids", side_effect=self._shard)
        )
        residual = self.enterContext(patch.object(qwen4_exp, "residual_batch"))
        residual.to_pp.side_effect = lambda rows, batch: {"hidden_states": rows}

    @staticmethod
    def _shard(rows, batch):
        return rows[::2]

    def forward(self, **kwargs):
        return qwen4_exp.Qwen4ExpModel.forward(
            self.model, self.positions, self.positions, self.batch, **kwargs
        )["hidden_states"]

    def test_later_pipeline_stage_keeps_proxy_rows(self):
        self.model.pp_group.is_first_rank = False
        local_rows = self._shard(self.hidden, self.batch)
        from_pp = Mock(return_value=local_rows)
        self.model.layers = [
            SimpleNamespace(attn_boundary=SimpleNamespace(from_pp=from_pp))
        ]
        proxy = SimpleNamespace(tensors={"hidden_states": local_rows})

        result = self.forward(pp_proxy_tensors=proxy)

        from_pp.assert_called_once_with(proxy, self.batch)
        self.shard.assert_not_called()
        self.shard_positions.assert_called_once_with(self.positions, self.batch)
        self.assertIs(result, local_rows)

    def test_mtp_fuses_matching_local_rows(self):
        target = self.hidden + 100
        self.batch.spec_info = SimpleNamespace(hidden_states=target)
        fuse = Mock(side_effect=torch.add)

        result = self.forward(inputs_embeds=self.hidden, mtp_input_fusion=fuse)

        fuse.assert_called_once()
        embeddings, target_states = fuse.call_args.args
        torch.testing.assert_close(embeddings, self.hidden[::2])
        torch.testing.assert_close(target_states, target[::2])
        torch.testing.assert_close(result, (self.hidden + target)[::2])

    def test_mtp_graph_input_embeds_uses_token_width(self):
        """The replay input is the pre-fusion token stream, not the HC stream."""
        config = SimpleNamespace(
            hidden_size=8,
            hc_count=4,
            num_hidden_layers=1,
            layer_types=[],
            full_attention_interval=1,
            ple_layer_ids=[],
            vocab_size=32,
            rms_norm_eps=1e-6,
        )
        with (
            patch.object(qwen4_exp_mtp, "Qwen4ExpModel"),
            patch.object(qwen4_exp_mtp, "ParallelLMHead"),
            patch.object(qwen4_exp_mtp, "LogitsProcessor"),
            patch.object(qwen4_exp_mtp, "get_parallel") as parallel,
        ):
            parallel.return_value.pp_group = SimpleNamespace(is_last_rank=False)
            parallel.return_value.enable_dp_lm_head = False
            model = qwen4_exp_mtp.Qwen4ExpForCausalLMMTP(config)

        self.assertEqual(model.input_embeds_hidden_size, config.hidden_size)


class TestQwen4ExpTerminalQsaRows(CustomTestCase):
    def setUp(self):
        last_layer = object.__new__(qwen4_exp.Qwen4ExpAttentionDecoderLayer)
        last_layer.is_qsa = True
        last_layer.ple = None
        self.model = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            layers=[last_layer],
            end_layer=1,
        )
        self.hidden = SimpleNamespace(is_cuda=True, shape=(6, 2))
        self.model._terminal_qsa_quant_safe = True
        self.enterContext(get_context().override_server_args(model_path="dummy"))
        self.enterContext(get_parallel().override(attn_dp_size=1, attn_cp_size=1))
        self.enterContext(
            get_forward().scoped(sp_active=False, attn_input_scattered=False)
        )
        self.enterContext(get_flags().sp.override(enabled=False))
        self.recorder_state = SimpleNamespace(recording=False)
        self.moe_scattered = self.enterContext(
            patch.object(
                qwen4_exp,
                "is_moe_input_scattered_across_dp_ranks",
                return_value=False,
            )
        )
        self.enterContext(
            patch.object(qwen4_exp, "get_is_capture_mode", return_value=False)
        )
        self.enterContext(
            patch.object(qwen4_exp, "is_in_breakable_cuda_graph", return_value=False)
        )
        self.enterContext(
            patch.object(
                qwen4_exp,
                "get_global_expert_distribution_recorder",
                return_value=self.recorder_state,
            )
        )

    @staticmethod
    def _batch():
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            spec_info=None,
            return_logprob=False,
            capture_hidden_mode=SimpleNamespace(need_capture=lambda: False),
            return_hidden_states_before_norm=False,
            return_pooled_hidden_states=False,
            is_prefill_only=False,
            tbo_split_seq_index=None,
            lora_ids=[None, None],
            full_prefill_cuda_graph_capture=False,
            extend_seq_lens_cpu=[4, 2],
            extend_seq_lens=torch.tensor([4, 2], dtype=torch.int32),
        )

    def rows(self, batch):
        return qwen4_exp.Qwen4ExpModel._terminal_qsa_rows(
            self.model, self.hidden, batch
        )

    def test_terminal_rows_select_each_request_output(self):
        torch.testing.assert_close(
            self.rows(self._batch()), torch.tensor([3, 5], dtype=torch.int64)
        )

    def test_sp_decision_before_stage_entry(self):
        with get_flags().sp.override(enabled=True):
            self.assertFalse(get_forward().sp_active)
            with get_parallel().override(layernorm_sp_min_tokens=5):
                self.assertIsNone(self.rows(self._batch()))
            with get_parallel().override(layernorm_sp_min_tokens=6):
                self.assertIsNotNone(self.rows(self._batch()))

    def test_piecewise_capture_and_replay_keep_full_rows(self):
        for phase in ("capture", "replay"):
            with self.subTest(phase=phase), enable_tc_piecewise_cuda_graph():
                self.assertIsNone(self.rows(self._batch()))
        self.assertIsNotNone(self.rows(self._batch()))

    def test_dynamic_fp8_keeps_the_full_activation_scale(self):
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config

        supported = qwen4_exp._supports_terminal_qsa_quantization
        self.assertTrue(supported(None))
        self.assertTrue(supported(Mxfp4Config()))
        self.model._terminal_qsa_quant_safe = supported(
            Fp8Config(activation_scheme="dynamic")
        )
        self.assertIsNone(self.rows(self._batch()))

    def test_terminal_rows_reject_incompatible_layouts_and_outputs(self):
        batch = self._batch()
        with self.subTest("active LoRA"):
            batch.lora_ids = ["adapter", None]
            self.assertIsNone(self.rows(batch))
            batch.lora_ids = [None, None]
        with self.subTest("TBO"):
            batch.tbo_split_seq_index = 1
            self.assertIsNone(self.rows(batch))
            batch.tbo_split_seq_index = None
        with get_forward().scoped(sp_active=True):
            self.assertIsNone(self.rows(batch))
        with get_forward().scoped(attn_input_scattered=True):
            self.assertIsNone(self.rows(batch))
        with self.subTest("MoE input scattered"):
            self.moe_scattered.return_value = True
            self.assertIsNone(self.rows(batch))
            self.moe_scattered.return_value = False
        with get_exec().features.override(enable_return_routed_experts=True):
            self.assertIsNone(self.rows(batch))
        with self.subTest("expert distribution recording"):
            self.recorder_state.recording = True
            self.assertIsNone(self.rows(batch))


if __name__ == "__main__":
    unittest.main()

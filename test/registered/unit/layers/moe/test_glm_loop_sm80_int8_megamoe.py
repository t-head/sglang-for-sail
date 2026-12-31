import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import mega_moe_hook
from sglang.srt.layers.moe import mega_moe_sm80
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config, W8A8Int8MoEMethod
from sglang.srt.model_loader.loader import _modules_with_quant_method
from sglang.srt.models import glm5_next, glm_loop, glm_loop_nextn
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGlmLoopSm80Int8MegaMoE(CustomTestCase):
    def _validate(self, cfg, capacity, *, draft=False, fp4=False):
        arch = "GlmLoopForConditionalGeneration"
        target_model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[arch], model_type="glm_loop"),
            hf_quant_config={},
            quantization=cfg.quantization,
            # A DeepEP target does not have to pass the draft's INT8 checks.
            is_fp4_experts=cfg.moe_a2a_backend != "megamoe" or (fp4 and not draft),
        )
        draft_model = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=[arch + "NextN"], model_type="glm_loop"
            ),
            quantization=cfg.quantization,
            is_fp4_experts=fp4,
        )
        from sglang.srt.configs.model_config import ModelConfig

        with (
            patch.object(
                ModelConfig, "from_server_args", return_value=draft_model
            ) as build_draft,
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            patch.object(
                mega_moe_hook, "model_config_of", return_value=target_model
            ) as target,
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80, is_hip=False),
            ),
            patch.object(mega_moe_sm80, "require_sm80_int8_mega_moe_apis") as require,
            mega_moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                capacity
            ),
        ):
            mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)
            require.assert_called_once()
            target.assert_called_once_with(cfg)
            if draft:
                build_draft.assert_called_once_with(
                    cfg,
                    model_path=cfg.speculative_draft_model_path or cfg.model_path,
                    model_revision=cfg.speculative_draft_model_revision,
                    is_draft_model=True,
                )
            else:
                build_draft.assert_not_called()

    def _prefill(self):
        return SimpleNamespace(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="auto",
            quantization="w8a8_int8",
            disaggregation_mode="prefill",
            pp_size=1,
            enable_prefill_cp=True,
            cp_strategy="interleave",
            attn_cp_size=16,
            chunked_prefill_size=32768,
            max_prefill_tokens=16384,
            cuda_graph_config=None,
        )

    def test_cp_prefill_requires_int8_and_sufficient_capacity(self):
        cfg = self._prefill()
        self._validate(cfg, 4096)
        self._validate(cfg, 2048)
        with self.assertRaisesRegex(ValueError, "required_per_rank=2048"):
            self._validate(cfg, 2047)
        with self.assertRaisesRegex(ValueError, "requires GLM"):
            self._validate(cfg, 2048, fp4=True)
        cfg.quantization = "fp8"
        with self.assertRaisesRegex(ValueError, "requires GLM"):
            self._validate(cfg, 2048)

    def test_cp_physical_rows_and_unsharded_batches(self):
        cfg = self._prefill()
        cfg.chunked_prefill_size = 32752
        with self.assertRaisesRegex(ValueError, "required_per_rank=2048"):
            self._validate(cfg, 2047)
        self._validate(cfg, 2048)
        cfg.chunked_prefill_size = cfg.max_prefill_tokens = 15
        with self.assertRaisesRegex(ValueError, "required_per_rank=15"):
            self._validate(cfg, 14)
        self._validate(cfg, 15)
        cfg.cp_strategy = "zigzag"
        cfg.chunked_prefill_size = 32768
        with self.assertRaisesRegex(ValueError, "required_per_rank=32768"):
            self._validate(cfg, 4096)

    def test_loop_rejects_unsafe_loaders(self):
        cfg = self._prefill()
        for fmt in ("remote", "presharded", "sharded_state", "dummy"):
            cfg.load_format = fmt
            with (
                self.subTest(fmt=fmt),
                self.assertRaisesRegex(ValueError, "INT8 MegaMoE"),
            ):
                self._validate(cfg, 4096)
        cfg.load_format = "auto"
        cfg.model_path = "s3://bucket/model"
        with self.assertRaisesRegex(ValueError, "local INT8"):
            self._validate(cfg, 4096)

    def test_draft_load_format_and_backend_inheritance(self):
        cfg = self._prefill()
        cfg.speculative_algorithm = "EAGLE"
        cfg.speculative_draft_model_path = None
        cfg.speculative_draft_load_format = None
        cfg.speculative_draft_model_revision = None
        self._validate(cfg, 4096, draft=True)
        with self.assertRaisesRegex(ValueError, "requires GLM"):
            self._validate(cfg, 4096, draft=True, fp4=True)
        cfg.speculative_draft_load_format = "dummy"
        with self.assertRaisesRegex(ValueError, "local INT8"):
            self._validate(cfg, 4096, draft=True)
        cfg.speculative_draft_load_format = None
        cfg.speculative_draft_model_path = "instance://draft"
        with self.assertRaisesRegex(ValueError, "remote instance"):
            self._validate(cfg, 4096, draft=True)
        cfg.speculative_moe_a2a_backend = "deepep"
        self._validate(cfg, 4096)

    def test_draft_only_megamoe_bounds_verify_rows(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="megamoe",
            speculative_draft_model_path="/draft",
            speculative_draft_model_revision="draft-revision",
            speculative_draft_load_format="safetensors",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="auto",
            quantization="w8a8_int8",
            disaggregation_mode="decode",
            tp_size=16,
            attn_dp_size=16,
            max_running_requests=192,
            cuda_graph_config=None,
            speculative_algorithm="EAGLE",
            speculative_adaptive=False,
            speculative_num_draft_tokens=3,
            speculative_eagle_topk=1,
        )
        cfg.load_format = "presharded"
        self._validate(cfg, 36, draft=True)
        cfg.speculative_draft_load_format = None
        with self.assertRaisesRegex(ValueError, "local INT8"):
            self._validate(cfg, 36, draft=True)
        cfg.load_format = "auto"
        cfg.speculative_draft_load_format = "remote"
        with self.assertRaisesRegex(ValueError, "local INT8"):
            self._validate(cfg, 36, draft=True)
        cfg.speculative_draft_load_format = "auto"
        with self.assertRaisesRegex(ValueError, "requires GLM"):
            self._validate(cfg, 36, draft=True, fp4=True)
        with self.assertRaisesRegex(ValueError, "required_per_rank=36"):
            self._validate(cfg, 35, draft=True)

    def _block(self):
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        experts = block.mlp.experts = torch.nn.Module()
        experts.quant_method = W8A8Int8MoEMethod.__new__(W8A8Int8MoEMethod)
        experts.quant_method.use_sm80_mega_moe = True
        experts.uses_expert_location = experts.is_draft = False
        experts._mega_moe_weights_built = False
        experts.num_global_routed_experts = 1
        experts._weight_loader_expert_ids = FusedMoE._weight_loader_expert_ids.__get__(
            experts
        )
        experts._map_global_expert_id_to_local_expert_id = lambda i: i
        for name, shape in (("w13_weight", (1, 8, 8)), ("w2_weight", (1, 8, 4))):
            for suffix, size, dtype in (
                ("", shape, torch.int8),
                ("_scale", (*shape[:2], 1), torch.float32),
            ):
                param = torch.nn.Parameter(torch.empty(size, dtype=dtype), False)
                param.weight_loader = Mock()
                setattr(experts, name + suffix, param)
        return block

    def _weights(self, layer):
        prefix = f"model.language_model.layers.{layer}.mlp.experts.0"
        for projection, shape in (
            ("gate_proj", (4, 8)),
            ("up_proj", (4, 8)),
            ("down_proj", (8, 4)),
        ):
            yield f"{prefix}.{projection}.weight", torch.ones(shape, dtype=torch.int8)
            yield f"{prefix}.{projection}.weight_scale", torch.ones(shape[0])

    def _model(self, cls):
        model = cls.__new__(cls)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            n_routed_experts=1, num_hidden_layers=2, num_nextn_predict_layers=1
        )
        model.quant_config = W8A8Int8Config({})
        model.num_fused_shared_experts = 0
        model.model = torch.nn.Module()
        return model

    def test_loop_validates_owner_once_and_rejects_missing_scale(self):
        model = self._model(glm_loop.GlmLoopForConditionalGeneration)
        model.loop_layout = SimpleNamespace(
            cycles=2,
            first_cycle_start=0,
            loop_layers=1,
            physical_layers=1,
            alias_pairs=[(1, 0)],
        )
        src, alias = self._block(), self._block()
        glm_loop.alias_module_parameters(alias, src)
        model.model.layers = torch.nn.ModuleList([src, alias])
        model.model.shared_slots = glm_loop.GlmLoopSharedSlots(
            model.model.layers, model.loop_layout
        )
        weights = list(self._weights(0))
        weights.extend(
            (f"loop_region_gate_1_{i}.{leaf}", torch.ones(1))
            for i in range(2)
            for leaf in ("weight", "bias")
        )
        with (
            patch.object(glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"),
            patch.object(model, "_prepare_fused_decode_layers"),
        ):
            model.load_weights(weights)
            self.assertTrue(
                alias.mlp.experts.w13_weight._sm80_int8_checkpoint_validated
            )
            self.assertEqual(
                [layer for layer, _ in _modules_with_quant_method(model)],
                [src.mlp.experts],
            )
            weights.pop(3)  # up_proj.weight_scale
            with self.assertRaisesRegex(
                ValueError, "missing expert shards.*w13_weight_scale"
            ):
                model.load_weights(weights)
            self.assertFalse(src.mlp.experts.w13_weight._sm80_int8_checkpoint_validated)

    def test_biasless_expert_buffers_are_not_checkpoint_shards(self):
        model = self._model(glm_loop_nextn.GlmLoopForConditionalGenerationNextN)
        model.model.decoder = self._block()
        experts = model.model.decoder.mlp.experts
        experts.quant_method.use_sm80_mega_moe = False
        experts.w13_weight_bias = torch.nn.Parameter(torch.zeros(1, 8))
        experts.w2_weight_bias = torch.nn.Parameter(torch.zeros(1, 8))
        layout = SimpleNamespace(physical_layers=1, effective_layers=2)
        with patch.object(glm_loop_nextn, "_require_layout", return_value=layout):
            experts.with_bias = False
            model.load_weights(list(self._weights(1)))
            experts.with_bias = True
            with self.assertRaisesRegex(ValueError, "w13_weight_bias.*w2_weight_bias"):
                model.load_weights(list(self._weights(1)))

    def test_non_megamoe_draft_requires_each_expert_scale_shard(self):
        """The generic loader must also catch a missing half of a fused scale."""
        model = self._model(glm_loop_nextn.GlmLoopForConditionalGenerationNextN)
        model.model.decoder = self._block()
        experts = model.model.decoder.mlp.experts
        experts.quant_method.use_sm80_mega_moe = False
        layout = SimpleNamespace(physical_layers=1, effective_layers=2)
        with patch.object(glm_loop_nextn, "_require_layout", return_value=layout):
            weights = list(self._weights(1))
            model.load_weights(weights)
            weights[3] = weights[1]  # Duplicate gate scale cannot replace up scale.
            with self.assertRaisesRegex(ValueError, "w13_weight_scale"):
                model.load_weights(weights)

    def test_partial_alias_cannot_skip_scale_validation(self):
        src, alias = self._block(), self._block()
        independent_scale = alias.mlp.experts.w2_weight_scale
        glm_loop.alias_module_parameters(alias, src)
        alias.mlp.experts.w2_weight_scale = independent_scale
        layers = torch.nn.ModuleList([src, alias])
        glm_loop.GlmLoopSharedSlots(layers, SimpleNamespace(alias_pairs=[(1, 0)]))
        with self.assertRaisesRegex(ValueError, "no matching owner"):
            mega_moe_sm80.Sm80Int8ExpertCheckpointValidator(layers.named_modules())

    def test_nextn_validates_remapped_physical_draft(self):
        model = self._model(glm_loop_nextn.GlmLoopForConditionalGenerationNextN)
        model.model.decoder = self._block()
        layout = SimpleNamespace(physical_layers=1, effective_layers=2)
        with patch.object(glm_loop_nextn, "_require_layout", return_value=layout):
            model.load_weights([*self._weights(0), *self._weights(1)])
        experts = model.model.decoder.mlp.experts
        self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
        self.assertEqual(experts.w13_weight.weight_loader.call_count, 2)
        self.assertEqual(
            experts.w2_weight_scale.weight_loader.call_args.args[1].shape, (8, 1)
        )


if __name__ == "__main__":
    unittest.main()

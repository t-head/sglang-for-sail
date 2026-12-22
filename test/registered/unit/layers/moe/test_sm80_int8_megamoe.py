import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.srt.arg_groups import mega_moe_hook
from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend, mega_moe_sm80
from sglang.srt.layers.moe.fused_moe_triton import layer as layer_module
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.utils import resolve_shared_experts_config
from sglang.srt.layers.quantization import w8a8_int8
from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
from sglang.srt.model_loader import loader as model_loader
from sglang.srt.models import (
    deepseek_nextn,
    deepseek_v4,
    glm4_moe,
    glm5_next,
    glm5_next_nextn,
)
from sglang.srt.models.deepseek_common import deepseek_weight_loader
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSM80INT8MegaMoE(CustomTestCase):
    def test_minimax_native_experts_skip_the_swizzled_deepgemm_runner(self):
        config = MoeRunnerConfig(gemm1_alpha=1.702, gemm1_clamp_limit=7.0)
        with (
            patch.object(w8a8_int8, "_is_sail", True),
            patch.object(w8a8_int8, "get_device_sm", return_value=80),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            ),
        ):
            method = w8a8_int8.W8A8Int8MoEMethod(W8A8Int8Config({}))
            method.create_moe_runner(None, config)
        self.assertIsNone(method.get_moe_runner_backend(None))

    def test_draft_backend_runs_the_platform_gate(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="megamoe",
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            override_platform(is_sail=True, device_sm=88, is_hip=False),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "--speculative-moe-a2a-backend megamoe on PPU requires SM89",
            ):
                mega_moe_hook.check_mega_moe_compat(None)
        # Neither the target nor the draft uses megamoe: the gate stays out.
        cfg.speculative_moe_a2a_backend = "none"
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            override_platform(is_sail=True, device_sm=88, is_hip=False),
        ):
            mega_moe_hook.check_mega_moe_compat(None)

    def test_startup_validates_eager_decode_capacity(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="auto",
            quantization="w8a8_int8",
            disaggregation_mode="decode",
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=32)),
            max_running_requests=128,
            attn_dp_size=1,
            tp_size=1,
            speculative_algorithm=None,
            speculative_adaptive=False,
            speculative_moe_a2a_backend="none",
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                model_type="deepseek_v41", architectures=["DeepseekV4ForCausalLM"]
            ),
            quantization="w8a8_int8",
            is_fp4_experts=False,
            hf_quant_config={},
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80, is_hip=False),
            ),
            patch.object(mega_moe_hook, "model_config_of", return_value=model_config),
            patch.object(mega_moe_sm80, "require_sm80_int8_mega_moe_apis"),
            mega_moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                64
            ),
        ):
            with self.assertRaisesRegex(ValueError, "required_per_rank=128"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)
            cfg.max_running_requests = 64
            mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)
            cfg.speculative_algorithm = "EAGLE"
            cfg.speculative_num_draft_tokens = 2
            cfg.speculative_eagle_topk = 4
            with self.assertRaisesRegex(ValueError, "required_per_rank=256"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)
            cfg.load_format = "remote_instance"
            with self.assertRaisesRegex(ValueError, "remote instance loading"):
                mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)

    def test_startup_rejects_presharded_before_loading_model_config(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            model_path="/checkpoint",
            load_format="presharded",
            speculative_moe_a2a_backend="none",
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", return_value=cfg),
            override_platform(is_sail=True, device_sm=80, is_hip=False),
            patch.object(mega_moe_hook, "model_config_of") as load_config,
            self.assertRaisesRegex(ValueError, "postprocessed sharded checkpoints"),
        ):
            mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)
        load_config.assert_not_called()

    def test_checkpoint_experts_are_validated_before_loading_and_packing(self):
        prefix = "model.layers.0.mlp.experts"
        params = {}
        for suffix in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
        ):
            param = torch.nn.Parameter(torch.empty(1), requires_grad=False)
            param.weight_loader = Mock()
            params[f"{prefix}.{suffix}"] = param
        model = SimpleNamespace(
            model=SimpleNamespace(start_layer=0, end_layer=1, layers=[]),
            config=SimpleNamespace(
                n_routed_experts=1,
                num_hidden_layers=1,
                model_type="deepseek_v41",
                moe_intermediate_size=4,
                hidden_size=8,
            ),
            num_fused_shared_experts=0,
            num_layers=1,
            vision=None,
            wo_a_fp8=True,
            use_npu_arch35_mxfp8_wo_a=False,
            quant_config=W8A8Int8Config({}),
            named_parameters=params.items,
            remap_weight_name_to_dpsk_hf_format=lambda name, **kwargs: name,
            pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
            post_load_weights=Mock(),
            _prewarm_mhc_kernels=Mock(),
        )
        weights = []
        for projection, shape in (
            ("gate_proj", (4, 8)),
            ("up_proj", (4, 8)),
            ("down_proj", (8, 4)),
        ):
            name = f"{prefix}.0.{projection}"
            weights.append((f"{name}.weight", torch.zeros(shape, dtype=torch.int8)))
            weights.append((f"{name}.weight_scale", torch.ones(shape[0])))
        with (
            patch.object(deepseek_v4, "_is_sail", True),
            patch.object(deepseek_v4, "get_device_sm", return_value=80),
            patch.object(deepseek_v4, "get_moe_a2a_backend") as backend,
        ):
            backend.return_value.is_megamoe.return_value = True
            name, tensor = weights[0]
            with self.assertRaisesRegex(ValueError, "INT8 weight"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [(name, tensor.to(torch.bfloat16)), *weights[1:]]
                )
            params[f"{prefix}.w13_weight"].weight_loader.assert_not_called()
            with self.assertRaisesRegex(ValueError, "floating-point channel scale"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(
                    model, [weights[0], (weights[1][0], torch.ones(1)), *weights[2:]]
                )
            with self.assertRaisesRegex(ValueError, "missing expert shards"):
                deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights[:-1])
            model.post_load_weights.assert_not_called()
            deepseek_v4.DeepseekV4ForCausalLM.load_weights(model, weights)
        model.post_load_weights.assert_called_once()
        self.assertTrue(params[f"{prefix}.w13_weight"]._sm80_int8_checkpoint_validated)
        scale_call = params[f"{prefix}.w2_weight_scale"].weight_loader.call_args
        self.assertEqual(scale_call.args[1].shape, (8, 1))

    def test_minimax_packs_only_after_all_expert_weights_and_scales_load(self):
        from sglang.srt.models.minimax_m3 import _validate_int8_megamoe_loaders

        experts = SimpleNamespace()
        for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
            setattr(experts, name, SimpleNamespace(weight_loader=Mock()))
        down_scale_loader = experts.w2_weight_scale.weight_loader
        config = SimpleNamespace(
            num_local_experts=1, intermediate_size=4, hidden_size=8
        )
        _validate_int8_megamoe_loaders(experts, config, num_fused_shared_experts=0)

        def load(name, shard, tensor):
            param = getattr(experts, name)
            param.weight_loader(param, tensor, name, shard_id=shard, expert_id=0)

        with self.assertRaisesRegex(ValueError, "INT8 weight"):
            load("w13_weight", "w1", torch.zeros(4, 8))
        for shard in ("w1", "w3"):
            load("w13_weight", shard, torch.zeros(4, 8, dtype=torch.int8))
            load("w13_weight_scale", shard, torch.ones(4))
        for _ in range(2):
            load("w2_weight", "w2", torch.zeros(8, 4, dtype=torch.int8))
        with self.assertRaisesRegex(ValueError, "channel scale"):
            load("w2_weight_scale", "w2", torch.ones(4))
        self.assertFalse(
            getattr(experts.w13_weight, "_sm80_int8_checkpoint_validated", False)
        )
        load("w2_weight_scale", "w2", torch.ones(8))
        self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
        self.assertEqual(down_scale_loader.call_args.args[1].shape, (8, 1))

    def test_packing_declares_export_and_online_update_guards(self):
        experts = torch.nn.Module()
        for name in ("w13_weight", "w2_weight"):
            setattr(
                experts, name, torch.nn.Parameter(torch.zeros(1, requires_grad=False))
            )
            setattr(experts, f"{name}_scale", torch.nn.Parameter(torch.ones(1, 1)))
        transform = Mock(side_effect=lambda l1, l2: (l1, l2))
        with patch.dict(
            "sys.modules",
            {"deep_gemm": SimpleNamespace(transform_weights_for_mega_moe=transform)},
        ):
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
            mega_moe_sm80.build_sm80_mega_moe_experts_weights(experts)
        transform.assert_called_once()
        self.assertIn("cannot be exported", experts._weight_export_error)
        self.assertIn("Online weight updates", experts._derived_weight_cache_error)

    def test_shared_expert_fusion_respects_projection_precision(self):
        prefix = "model.layers.0.mlp.shared_experts"
        self.assertTrue(W8A8Int8Config({}).can_fuse_shared_expert_at(prefix))
        for ignored in (f"{prefix}.gate_proj", r"re:.*\.shared_experts\.down_proj$"):
            with self.subTest(ignored=ignored):
                config = W8A8Int8Config({"ignore": [ignored]})
                self.assertFalse(config.can_fuse_shared_expert_at(prefix))


class TestFullGlmSm80Int8MegaMoe(CustomTestCase):
    """Registered full target/draft loaders must validate before INT8 packing."""

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_context().override_server_args(model_path="dummy"))
        stack.enter_context(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        stack.enter_context(
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            )
        )
        stack.enter_context(patch.object(w8a8_int8, "_is_sail", True))
        stack.enter_context(patch.object(w8a8_int8, "get_device_sm", return_value=80))
        stack.enter_context(
            patch.object(
                glm4_moe,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80),
            )
        )
        stack.enter_context(
            patch.object(
                layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(
                    quant_config={}, set_quant_config=MagicMock()
                ),
            )
        )
        self.quant = W8A8Int8Config({})

    def _experts(self, num_experts=2):
        return layer_module.FusedMoE(
            num_experts=num_experts,
            hidden_size=2048,
            intermediate_size=256,
            layer_id=0,
            top_k=2,
            quant_config=self.quant,
            params_dtype=torch.bfloat16,
        )

    @staticmethod
    def _loader_fixture(model_cls):
        """Keep the actual loader MRO without allocating the full model."""

        class LoaderFixture(model_cls):
            def __init__(self):
                torch.nn.Module.__init__(self)

        return LoaderFixture()

    def _model(self, nextn=False):
        cls = (
            glm4_moe.GlmMoeDsaForCausalLMNextN
            if nextn
            else glm4_moe.GlmMoeDsaForCausalLM
        )
        owner = self._loader_fixture(cls)
        owner.config = SimpleNamespace(
            n_routed_experts=2,
            hidden_size=2048,
            moe_intermediate_size=256,
            num_hidden_layers=2,
            num_nextn_predict_layers=1,
        )
        owner.quant_config = self.quant
        owner.num_fused_shared_experts = 0
        owner.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        owner.layer_selection = SimpleNamespace(start_layer=0, end_layer=1)
        owner.model = torch.nn.Module()
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        block.mlp.experts = self._experts()
        if nextn:
            owner.model.decoder = block
        else:
            owner.model.layers = torch.nn.ModuleList([block])
        return owner, block.mlp.experts

    def _checkpoint(self, nextn=False):
        prefix = "model.layers.2" if nextn else "model.layers.0"
        for expert in range(2):
            for projection, channels, width in (
                ("gate_proj", 256, 2048),
                ("up_proj", 256, 2048),
                ("down_proj", 2048, 256),
            ):
                name = f"{prefix}.mlp.experts.{expert}.{projection}"
                yield (
                    name + ".weight",
                    torch.full((channels, width), expert + 1, dtype=torch.int8),
                )
                yield (
                    name + ".weight_scale",
                    torch.full((channels,), (expert + 1) / 128, dtype=torch.float16),
                )

    def _load(self, owner, weights, nextn=False):
        with (
            patch.object(
                deepseek_weight_loader, "should_async_load", return_value=True
            ),
            patch.object(
                deepseek_weight_loader.DeepseekV2WeightLoaderMixin, "post_load_weights"
            ),
        ):
            owner.load_weights(weights)

    def test_target_and_nextn_validate_before_packing(self):
        for nextn in (False, True):
            with self.subTest(nextn=nextn):
                owner, experts = self._model(nextn)
                self._load(owner, self._checkpoint(nextn), nextn)
                self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
                self.assertIsNone(experts.runner)
                self.assertIsNone(experts.runner_backend)
                self.assertTrue(torch.all(experts.w13_weight[1] == 2))
                self.assertTrue(torch.all(experts.w2_weight_scale[1] == 2 / 128))
                self.assertEqual(experts.w13_weight_scale.dtype, torch.float32)

    def test_invalid_or_missing_payload_cannot_be_cast_or_packed(self):
        for corruption in ("weight_dtype", "scale_shape", "missing_up_scale"):
            with self.subTest(corruption=corruption):
                owner, experts = self._model()
                weights = list(self._checkpoint())
                if corruption == "weight_dtype":
                    weights[0] = (weights[0][0], weights[0][1].bfloat16())
                    error = "INT8 weight"
                elif corruption == "scale_shape":
                    weights[1] = (weights[1][0], torch.ones(1))
                    error = "channel scale"
                else:
                    weights.pop(3)
                    error = "missing expert shards"
                with self.assertRaisesRegex(ValueError, error):
                    self._load(owner, weights)
                self.assertFalse(experts.w13_weight._sm80_int8_checkpoint_validated)
                with get_context().override_server_args(load_format="safetensors"):
                    with self.assertRaisesRegex(ValueError, "validates checkpoint"):
                        experts.quant_method.process_weights_after_loading(experts)

    def test_packing_preserves_parameters_and_rejects_reload_and_fallback(self):
        owner, experts = self._model()
        self._load(owner, self._checkpoint())
        parameters = dict(experts.named_parameters())
        transform = Mock(
            side_effect=lambda l1, l2: ((l1[0].clone(), l1[1].clone()), l2)
        )
        with patch.dict(
            "sys.modules",
            {"deep_gemm": SimpleNamespace(transform_weights_for_mega_moe=transform)},
        ):
            for _ in range(2):
                experts.quant_method.process_weights_after_loading(experts)
        transform.assert_called_once()
        for name, param in parameters.items():
            self.assertIs(dict(experts.named_parameters())[name], param)
        self.assertIn("cannot be exported", experts._weight_export_error)
        with self.assertRaisesRegex(RuntimeError, "require the MegaMoE path"):
            experts.quant_method.apply(experts, None)
        with self.assertRaisesRegex(ValueError, "Online weight updates"):
            self._load(owner, self._checkpoint())

    def test_shared_experts_remain_separate_even_when_enforced(self):
        with get_context().override_server_args(enforce_shared_experts_fusion=True):
            for cls in (
                glm4_moe.GlmMoeDsaForCausalLM,
                glm4_moe.GlmMoeDsaForCausalLMNextN,
            ):
                config = SimpleNamespace(n_shared_experts=1)
                layout = resolve_shared_experts_config(cls, config, self.quant)
                self.assertTrue(layout.fusion_disabled)
                self.assertEqual(layout.num_fused_shared_experts, 0)

    def test_ep_validation_requires_only_owned_experts(self):
        with get_parallel().override(
            tp_size=2,
            tp_rank=1,
            attn_tp_size=2,
            attn_tp_rank=1,
            moe_ep_size=2,
            moe_ep_rank=1,
        ):
            for nextn in (False, True):
                owner, experts = self._model(nextn)
                weights = [
                    (name, tensor)
                    for name, tensor in self._checkpoint(nextn)
                    if ".experts.1." in name
                ]
                self._load(owner, weights, nextn)
                self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
                self.assertTrue(torch.all(experts.w13_weight == 2))
                owner, experts = self._model(nextn)
                with self.assertRaisesRegex(ValueError, "missing expert shards"):
                    self._load(owner, weights[:-1], nextn)
                self.assertFalse(experts.w13_weight._sm80_int8_checkpoint_validated)

    def test_eplb_replicas_are_covered_by_logical_checkpoint(self):
        metadata = SimpleNamespace(
            num_logical_experts=2,
            logical_to_all_physical=lambda layer, logical, global_experts=False: (
                [2, 3] if logical == 0 else [0, 1]
            ),
        )
        with (
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_ep_size=2,
                moe_ep_rank=1,
            ),
            patch.object(
                layer_module,
                "get_global_expert_location_metadata",
                return_value=metadata,
            ),
            patch(
                "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
                return_value=metadata,
            ),
        ):
            owner, _ = self._model()
            experts = self._experts(num_experts=4)
            owner.model.layers[0].mlp.experts = experts
            weights = [
                (name, tensor)
                for name, tensor in self._checkpoint()
                if ".experts.0." in name
            ]
            self._load(owner, weights)
            self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
            self.assertTrue(torch.all(experts.w13_weight == 1))
            self.assertTrue(torch.all(experts.w2_weight_scale == 1 / 128))

    def test_async_loader_failure_does_not_authorize_packing(self):
        owner, experts = self._model()
        with patch.object(
            experts.w13_weight, "weight_loader", side_effect=RuntimeError("load failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                self._load(owner, self._checkpoint())
        self.assertFalse(experts.w13_weight._sm80_int8_checkpoint_validated)

    def test_nextn_fusion_gate_preserves_other_backends(self):
        with (
            get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
            patch.object(
                glm4_moe.DeepseekV3ForCausalLMNextN,
                "shared_experts_fusion_disable_reason",
                return_value="parent fusion contract",
            ),
        ):
            reason = (
                glm4_moe.GlmMoeDsaForCausalLMNextN.shared_experts_fusion_disable_reason(
                    SimpleNamespace(n_shared_experts=1, num_hidden_layers=78),
                    self.quant,
                )
            )
        self.assertEqual(reason, "parent fusion contract")

    def test_nextn_quantization_preserves_target_and_checkpoint_precision(self):
        cls = glm4_moe.GlmMoeDsaForCausalLMNextN
        config = SimpleNamespace(num_hidden_layers=78)
        ignore = [
            "lm_head",
            "model.layers.61.mlp.gate",
            "model.layers.78.eh_proj",
            "model.layers.78.mlp.gate",
            "model.layers.78.self_attn.indexer.weights_proj",
        ]
        quant = W8A8Int8Config({"ignore": ignore.copy()})
        owner = self._loader_fixture(cls)
        resolved = owner._resolve_nextn_quant_config(config, quant)
        self.assertEqual(quant.ignore, ignore)
        self.assertIn("model.eh_proj", resolved.ignore)
        self.assertIn("model.decoder.mlp.gate", resolved.ignore)
        self.assertIn("model.decoder.self_attn.indexer.weights_proj", resolved.ignore)
        self.assertIn("model.layers.61.mlp.gate", resolved.ignore)
        self.assertNotIn("model.decoder.self_attn.q_b_proj", resolved.ignore)
        self.assertNotIn("model.decoder.mlp.experts", resolved.ignore)

    def _load_nextn_quant_config(self, config, quant):
        model_config = SimpleNamespace(
            hf_config=config,
            quantization=quant.get_name(),
            dtype=torch.bfloat16,
        )
        with (
            patch.object(
                model_loader,
                "get_model_architecture",
                return_value=(glm4_moe.GlmMoeDsaForCausalLMNextN, "NextN"),
            ),
            patch.object(model_loader, "get_quant_config", return_value=quant),
            patch.object(model_loader, "get_device_capability", return_value=(8, 0)),
        ):
            return model_loader._get_quantization_config(
                model_config, SimpleNamespace()
            )

    def test_loader_preserves_quark_exclusions_for_nextn_ptpc(self):
        """Loader mapping must not suppress draft FP8 conversion or BF16 exclusions."""
        from sglang.srt.layers.quantization.quark.quark import QuarkConfig

        config = SimpleNamespace(num_hidden_layers=78, num_nextn_predict_layers=1)
        expert = "model.layers.78.mlp.experts.0.gate_proj"
        names = [expert, "model.layers.78.eh_proj"]
        owner = self._loader_fixture(glm4_moe.GlmMoeDsaForCausalLMNextN)
        owner.config = config
        for flag in (False, True):
            with self.subTest(ptpc=flag):
                quant = QuarkConfig(
                    {
                        "exclude": names.copy(),
                        "layer_quant_config": {},
                        "packed_modules_mapping": {},
                    },
                    hf_config=config,
                )
                loaded = self._load_nextn_quant_config(config, quant)
                self.assertEqual(loaded.exclude_layers, names)
                with glm4_moe.envs.SGLANG_GLM_NEXTN_MOE_PTPC.override(flag):
                    resolved = owner._resolve_nextn_quant_config(config, loaded)
                    owner.quant_config = resolved
                    weights = list(
                        owner._maybe_quant_glm_nextn_moe_to_ptpc(
                            [
                                (
                                    expert + ".weight",
                                    torch.ones(4, 8, dtype=torch.bfloat16),
                                )
                            ]
                        )
                    )
                self.assertEqual(quant.exclude_layers, names)
                self.assertIn("model.eh_proj", resolved.exclude_layers)
                scheme = resolved.quant_config["layer_quant_config"].get(
                    "model.decoder.mlp.experts"
                )
                if flag:
                    self.assertIsNotNone(scheme)
                    self.assertEqual(scheme["weight"]["qscheme"], "per_channel")
                    self.assertNotIn(
                        "model.decoder.mlp.experts", resolved.exclude_layers
                    )
                    self.assertEqual(weights[0][1].dtype, torch.float8_e4m3fn)
                    self.assertEqual(weights[1][0], expert + ".weight_scale")
                else:
                    self.assertIsNone(scheme)
                    self.assertIn("model.decoder.mlp.experts", resolved.exclude_layers)
                    self.assertEqual(len(weights), 1)
                    self.assertEqual(weights[0][1].dtype, torch.bfloat16)

    def test_loader_nextn_int8_exclusions_preserve_bf16_projections(self):
        """Standalone layer-0 and embedded drafts must allocate excluded weights in BF16."""
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        owner = self._loader_fixture(glm4_moe.GlmMoeDsaForCausalLMNextN)
        for num_layers, checkpoint_layer in ((1, 0), (78, 78)):
            with self.subTest(num_layers=num_layers):
                config = SimpleNamespace(num_hidden_layers=num_layers)
                names = [
                    f"model.layers.{checkpoint_layer}.eh_proj",
                    f"model.layers.{checkpoint_layer}.self_attn.q_b_proj",
                ]
                quant = W8A8Int8Config({"ignore": names.copy()})
                loaded = self._load_nextn_quant_config(config, quant)
                resolved = owner._resolve_nextn_quant_config(config, loaded)
                self.assertEqual(quant.ignore, names)
                for prefix in ("model.eh_proj", "model.decoder.self_attn.q_b_proj"):
                    linear = LinearBase(8, 8, quant_config=resolved, prefix=prefix)
                    self.assertIsInstance(linear.quant_method, UnquantizedLinearMethod)
                linear = LinearBase(
                    8,
                    8,
                    quant_config=resolved,
                    prefix="model.decoder.self_attn.kv_b_proj",
                )
                self.assertIsInstance(
                    linear.quant_method, w8a8_int8.W8A8Int8LinearMethod
                )

    def test_non_sm80_or_non_megamoe_preserves_normal_int8(self):
        for sail, sm, backend in (
            (False, 80, MoeA2ABackend.MEGAMOE),
            (True, 89, MoeA2ABackend.MEGAMOE),
            (True, 80, MoeA2ABackend.NONE),
        ):
            with (
                patch.object(w8a8_int8, "_is_sail", sail),
                patch.object(w8a8_int8, "get_device_sm", return_value=sm),
                get_flags().moe.override(a2a_backend=backend),
            ):
                self.assertFalse(
                    w8a8_int8.W8A8Int8MoEMethod(self.quant).use_sm80_mega_moe
                )


class TestGlm5NextSm80Int8MegaMoe(CustomTestCase):
    """GLM-5.3-Flash ships a custom loader, so it must validate before packing."""

    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_context().override_server_args(model_path="dummy"))
        stack.enter_context(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.AUTO,
                a2a_backend=MoeA2ABackend.MEGAMOE,
            )
        )
        stack.enter_context(
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            )
        )
        stack.enter_context(patch.object(w8a8_int8, "_is_sail", True))
        stack.enter_context(patch.object(w8a8_int8, "get_device_sm", return_value=80))
        stack.enter_context(
            patch.object(
                glm5_next,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80),
            )
        )
        stack.enter_context(
            patch.object(
                glm5_next_nextn,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80),
            )
        )
        stack.enter_context(
            patch.object(
                layer_module,
                "create_moe_dispatcher",
                return_value=SimpleNamespace(
                    quant_config={}, set_quant_config=MagicMock()
                ),
            )
        )
        self.quant = W8A8Int8Config({})

    def _experts(self, num_experts=2):
        return layer_module.FusedMoE(
            num_experts=num_experts,
            hidden_size=4096,
            intermediate_size=2048,
            layer_id=0,
            top_k=2,
            quant_config=self.quant,
            params_dtype=torch.bfloat16,
        )

    def _model(self):
        cls = glm5_next.Glm5NextForConditionalGeneration
        owner = TestFullGlmSm80Int8MegaMoe._loader_fixture(cls)
        owner.config = SimpleNamespace(
            n_routed_experts=2,
            hidden_size=4096,
            moe_intermediate_size=2048,
            num_hidden_layers=2,
        )
        owner.quant_config = self.quant
        owner.num_fused_shared_experts = 0
        owner.pp_group = SimpleNamespace(is_last_rank=True)
        owner.model = torch.nn.Module()
        block = torch.nn.Module()
        block.mlp = torch.nn.Module()
        block.mlp.experts = self._experts()
        owner.model.layers = torch.nn.ModuleList([block])
        return owner, block.mlp.experts

    def _checkpoint(self):
        for expert in range(2):
            for projection, channels, width in (
                ("gate_proj", 2048, 4096),
                ("up_proj", 2048, 4096),
                ("down_proj", 4096, 2048),
            ):
                name = f"model.layers.0.mlp.experts.{expert}.{projection}"
                yield (
                    name + ".weight",
                    torch.full((channels, width), expert + 1, dtype=torch.int8),
                )
                yield (
                    name + ".weight_scale",
                    torch.full((channels,), (expert + 1) / 128, dtype=torch.float16),
                )

    def _load(self, owner, weights):
        with (
            patch.object(glm5_next.DeepseekV2WeightLoaderMixin, "post_load_weights"),
            patch.object(
                glm5_next.Glm5NextForConditionalGeneration,
                "_prepare_fused_decode_layers",
            ),
        ):
            owner.load_weights(weights)

    def test_draft_redundant_slots_are_not_required_without_remapping(self):
        # An EAGLE draft allocates EPLB redundant slots but never remaps expert
        # locations, so the checkpoint only fills the routed experts and the
        # replica slots must not be required by finish().
        owner, _ = self._model()
        with get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT)):
            experts = self._experts(num_experts=3)
        owner.model.layers[0].mlp.experts = experts
        self.assertTrue(experts.is_draft)
        self.assertFalse(experts.uses_expert_location)
        with get_exec().moe.override(ep_num_redundant_experts=1):
            self._load(owner, self._checkpoint())
        self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)

    def test_flash_loader_validates_before_packing(self):
        owner, experts = self._model()
        self._load(owner, self._checkpoint())
        self.assertTrue(experts.w13_weight._sm80_int8_checkpoint_validated)
        self.assertIsNone(experts.runner)
        self.assertIsNone(experts.runner_backend)
        self.assertTrue(torch.all(experts.w13_weight[1] == 2))
        self.assertTrue(torch.all(experts.w2_weight_scale[1] == 2 / 128))
        self.assertEqual(experts.w13_weight_scale.dtype, torch.float32)

    def test_invalid_or_missing_payload_cannot_be_cast_or_packed(self):
        for corruption in ("weight_dtype", "scale_shape", "missing_up_scale"):
            with self.subTest(corruption=corruption):
                owner, experts = self._model()
                weights = list(self._checkpoint())
                if corruption == "weight_dtype":
                    weights[0] = (weights[0][0], weights[0][1].bfloat16())
                    error = "INT8 weight"
                elif corruption == "scale_shape":
                    weights[1] = (weights[1][0], torch.ones(1))
                    error = "channel scale"
                else:
                    weights.pop(3)
                    error = "missing expert shards"
                with self.assertRaisesRegex(ValueError, error):
                    self._load(owner, weights)
                self.assertFalse(experts.w13_weight._sm80_int8_checkpoint_validated)
                with get_context().override_server_args(load_format="safetensors"):
                    with self.assertRaisesRegex(ValueError, "validates checkpoint"):
                        experts.quant_method.process_weights_after_loading(experts)

    def test_shared_experts_remain_separate_even_when_enforced(self):
        cls = glm5_next.Glm5NextForConditionalGeneration
        hf_config = SimpleNamespace(n_shared_experts=1)
        with get_context().override_server_args(enforce_shared_experts_fusion=True):
            # Assert the SM80 INT8 reason itself: on CPU the HIP fallback also
            # disables fusion, so a removed SM80 guard would still pass.
            self.assertEqual(
                cls.shared_experts_fusion_disable_reason(hf_config, self.quant),
                "PPU SM80 INT8 MegaMoE requires separate shared experts.",
            )
            layout = resolve_shared_experts_config(cls, hf_config, self.quant)
        self.assertTrue(layout.fusion_disabled)
        self.assertEqual(layout.num_fused_shared_experts, 0)

    def test_fusion_gate_preserves_other_backends(self):
        cls = glm5_next.Glm5NextForConditionalGeneration
        with get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE):
            reason = cls.shared_experts_fusion_disable_reason(
                SimpleNamespace(n_shared_experts=1), self.quant
            )
        self.assertNotIn("MegaMoE", reason or "")

    def test_nextn_draft_keeps_shared_experts_separate(self):
        with get_context().override_server_args(enforce_shared_experts_fusion=True):
            layout = resolve_shared_experts_config(
                glm5_next_nextn.Glm5NextForConditionalGenerationNextN,
                SimpleNamespace(n_shared_experts=1),
                self.quant,
            )
        self.assertTrue(layout.fusion_disabled)
        self.assertEqual(layout.num_fused_shared_experts, 0)

    def test_nextn_fusion_gate_preserves_other_backends(self):
        cls = glm5_next_nextn.Glm5NextForConditionalGenerationNextN
        with (
            get_flags().moe.override(a2a_backend=MoeA2ABackend.NONE),
            patch.object(
                deepseek_nextn.DeepseekV3ForCausalLMNextN,
                "shared_experts_fusion_disable_reason",
                return_value="parent fusion contract",
            ),
        ):
            reason = cls.shared_experts_fusion_disable_reason(
                SimpleNamespace(n_shared_experts=1), self.quant
            )
        self.assertEqual(reason, "parent fusion contract")


class TestSm80Int8MegaMoeCapacity(CustomTestCase):
    def _cfg(self, **overrides):
        fields = dict(
            moe_a2a_backend="megamoe",
            encoder_only=False,
            load_format="auto",
            model_path="dummy",
            quantization="w8a8_int8",
            disaggregation_mode="null",
            tp_size=16,
            attn_dp_size=16,
            attn_cp_size=1,
            max_running_requests=192,
            speculative_algorithm="EAGLE",
            speculative_adaptive=False,
            speculative_num_draft_tokens=6,
            speculative_eagle_topk=1,
            speculative_moe_a2a_backend="none",
            chunked_prefill_size=128,
            max_prefill_tokens=128,
            pp_size=1,
            enable_dynamic_chunking=False,
            enable_prefill_cp=False,
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(max_bs=6),
                prefill=SimpleNamespace(backend="disabled"),
            ),
        )
        fields.update(overrides)
        return SimpleNamespace(**fields)

    def _validate(self, cfg, capacity, architecture="GlmMoeDsaForCausalLM"):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=[architecture], model_type="glm_moe_dsa"
            ),
            quantization="w8a8_int8",
            hf_quant_config={},
            is_fp4_experts=False,
        )
        with (
            patch.object(
                mega_moe_hook, "resolving_view", side_effect=lambda args: args
            ),
            patch.object(mega_moe_hook, "model_config_of", return_value=model),
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_sail=True, device_sm=80, is_hip=False),
            ),
            patch.object(
                mega_moe_hook, "attn_dp_enabled_of", return_value=cfg.attn_dp_size > 1
            ),
            patch.object(mega_moe_sm80, "require_sm80_int8_mega_moe_apis"),
            mega_moe_hook.envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(
                capacity
            ),
        ):
            mega_moe_hook.validate_mega_moe_token_budget_for_model(cfg)

    def test_draft_backend_is_validated_without_a_megamoe_target(self):
        cfg = self._cfg(
            moe_a2a_backend="deepep",
            speculative_moe_a2a_backend="megamoe",
        )
        self._validate(cfg, 8192)
        with self.assertRaisesRegex(ValueError, "required_per_rank=72"):
            self._validate(cfg, 71)
        # Neither the target nor the draft uses megamoe: validation stays out.
        self._validate(self._cfg(moe_a2a_backend="deepep"), 8192)

    def test_full_target_and_draft_architectures_are_admitted(self):
        for architecture in (
            "GlmMoeDsaForCausalLM",
            "GlmMoeDsaForCausalLMNextN",
            "Glm5NextForConditionalGeneration",
        ):
            self._validate(self._cfg(), 8192, architecture)
        with self.assertRaisesRegex(ValueError, "requires GLM"):
            self._validate(self._cfg(), 8192, "DeepseekV3ForCausalLM")

    def test_eager_verify_and_draft_topk_are_bounded_without_graphs(self):
        for draft_tokens, topk in ((6, 1), (1, 6)):
            cfg = self._cfg(
                speculative_num_draft_tokens=draft_tokens,
                speculative_eagle_topk=topk,
                disaggregation_mode="decode",
                cuda_graph_config=None,
            )
            self._validate(cfg, 72)
            with self.assertRaisesRegex(ValueError, "required_per_rank=72"):
                self._validate(cfg, 71)
        with self.assertRaisesRegex(ValueError, "max-running-requests"):
            self._validate(self._cfg(max_running_requests=None), 8192)

    def test_dp_prefill_budget_includes_eager_and_graph_rows(self):
        for graph in (False, True):
            cfg = self._cfg(max_prefill_tokens=257 if not graph else 128)
            if graph:
                cfg.cuda_graph_config.prefill = SimpleNamespace(
                    backend="piecewise", max_bs=257, bs=[257]
                )
            self._validate(cfg, 257)
            with self.assertRaisesRegex(ValueError, "required_per_rank=257"):
                self._validate(cfg, 256)

    def test_unbounded_loading_and_dynamic_chunking_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "remote instance"):
            self._validate(self._cfg(load_format="remote_instance"), 8192)
        for load_format in ("presharded", "sharded_state"):
            with self.assertRaisesRegex(ValueError, "postprocessed sharded"):
                self._validate(self._cfg(load_format=load_format), 8192)
        with self.assertRaisesRegex(ValueError, "dynamic chunking"):
            self._validate(self._cfg(pp_size=2, enable_dynamic_chunking=True), 8192)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for the model-override machinery: whitelist metadata, registry,
gate, publish wiring, and the per-arch golden diffs for migrated families."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import dataclasses
import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from sglang.srt.arg_groups import model_override_base as base_module
from sglang.srt.arg_groups.arg_utils import A, Arg, resolvable_fields
from sglang.srt.arg_groups.model_override_base import register_model_override
from sglang.srt.arg_groups.model_overrides import beam as beam_module
from sglang.srt.arg_groups.model_overrides import qwen3_vl as qwen3_vl_module
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.configs.minicpm import MiniCPMHybridConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_context,
    get_server_args,
    override_platform,
    reset_context,
)
from sglang.test.test_utils import CustomTestCase


@dataclasses.dataclass
class _FakeArgs:
    plain: A[int, "help text only"] = 0
    resolved_by_model: A[str, Arg(help="x", resolvable=True)] = "auto"
    also_resolved: A[Optional[int], Arg(help="y", resolvable=True)] = None
    metadata_but_not_overridable: A[bool, Arg(help="z")] = False


class TestBoundaryParallelismResolution(CustomTestCase):
    def config(self, **options):
        return SimpleNamespace(
            **dict(
                dict(
                    model_path="dummy",
                    attn_cp_size=1,
                    enable_prefill_cp=False,
                    enable_attn_tp_input_scattered=False,
                    moe_dp_size=1,
                    cp_strategy=None,
                    cp_kv_layout=None,
                    enable_unified_memory=False,
                    tp_size=4,
                    dp_size=1,
                    attn_dp_size=1,
                    enable_aiter_allreduce_fusion=False,
                ),
                **options,
            )
        )

    def test_input_scattered_is_resolved_only_for_forwards_without_the_scope(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.parallel_hook import handle_context_parallelism

        for model_type in (
            "nemotron_h",
            "nemotron_h_puzzle",
            "longcat_flash",
            "deepseek_v3",
        ):
            with self.subTest(model_type=model_type):
                cfg = self.config(enable_attn_tp_input_scattered=True)
                model = SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["TestModel"]),
                    hf_text_config=SimpleNamespace(model_type=model_type),
                )
                with (
                    patch("sglang.srt.arg_groups.parallel_hook.run_hook"),
                    patch(
                        "sglang.srt.arg_groups.parallel_hook.model_config_of",
                        return_value=model,
                    ),
                    patch("sglang.srt.layers.cp.base.init_cp_strategy"),
                ):
                    handle_context_parallelism(cfg)
                self.assertTrue(cfg.enable_attn_tp_input_scattered)
                self.assertEqual(
                    resolving_view(cfg).enable_attn_tp_input_scattered,
                    model_type == "deepseek_v3",
                )


class TestV4BoundaryReduction(CustomTestCase):
    def test_auto_preserves_v4_defaults_without_changing_other_families(self):
        from sglang.srt.arg_groups.boundary_reduction import model_boundary_reduction

        for fixed_rs in (False, True):
            v4_default = "rs+rsv" if fixed_rs else "rsv"
            cases = [
                (SimpleNamespace(model_type="deepseek_v4"), v4_default),
                (SimpleNamespace(model_type="deepseek_v41"), v4_default),
                (
                    SimpleNamespace(
                        text_config=SimpleNamespace(model_type="deepseek_v41")
                    ),
                    v4_default,
                ),
                (SimpleNamespace(model_type="qwen3"), "ar"),
                (SimpleNamespace(model_type="deepseek_v3"), "rs+rsv"),
            ]
            with envs.SGLANG_DP_USE_REDUCE_SCATTER.override(fixed_rs):
                for config, expected in cases:
                    with self.subTest(fixed_rs=fixed_rs, config=config):
                        self.assertEqual(model_boundary_reduction(config), expected)

    def test_explicit_policy_and_independent_draft_defaults(self):
        from sglang.srt.arg_groups import boundary_reduction as reduction

        view = SimpleNamespace(
            model_path="target",
            speculative_draft_model_path="draft",
            speculative_algorithm="STANDALONE",
            decrypted_draft_config_file=None,
            trust_remote_code=False,
            speculative_draft_model_revision=None,
            json_model_override_args="{}",
            boundary_reduction="auto",
        )
        for fixed_rs in (False, True):
            v4_default = "rs+rsv" if fixed_rs else "rsv"
            for target_type, draft_type, defaults in (
                ("deepseek_v4", "qwen3", (v4_default, "ar")),
                ("qwen3", "deepseek_v41", ("ar", v4_default)),
            ):
                with (
                    envs.SGLANG_DP_USE_REDUCE_SCATTER.override(fixed_rs),
                    patch.object(
                        reduction,
                        "model_config_of",
                        return_value=SimpleNamespace(
                            hf_config=SimpleNamespace(model_type=target_type)
                        ),
                    ),
                    patch(
                        "sglang.srt.hf_transformers.get_config",
                        return_value=SimpleNamespace(model_type=draft_type),
                    ),
                ):
                    for requested in ("auto", "ar", "rs", "rsv", "rs+rsv"):
                        view.boundary_reduction = requested
                        with self.subTest(
                            fixed_rs=fixed_rs, target=target_type, requested=requested
                        ):
                            resolved = reduction.resolve_boundary_reduction(view)
                            self.assertEqual(
                                (
                                    resolved["boundary_reduction"],
                                    resolved["speculative_boundary_reduction"],
                                ),
                                defaults
                                if requested == "auto"
                                else (requested, requested),
                            )
                    view.boundary_reduction = "auto"
                    view.speculative_draft_model_path = view.model_path
                    resolved = reduction.resolve_boundary_reduction(view)
                    self.assertEqual(
                        resolved["speculative_boundary_reduction"], defaults[0]
                    )
                    view.speculative_draft_model_path = "draft"


class TestModelOverridableWhitelist(CustomTestCase):
    def test_whitelist_derivation_from_annotated_metadata(self):
        self.assertEqual(
            resolvable_fields(_FakeArgs),
            frozenset({"resolved_by_model", "also_resolved"}),
        )

    def test_server_args_whitelist_is_exactly_the_migrated_fields(self):
        # Fields are whitelisted one family at a time by the migration
        # sweeps. This pin makes accidental tagging visible — extend it in
        # the same commit that tags a new field.
        from sglang.srt.server_args import ServerArgs

        self.assertEqual(
            resolvable_fields(ServerArgs),
            frozenset(
                {
                    "dtype",
                    "enable_tf32_matmul",
                    "enable_multi_layer_eagle",
                    "swa_full_tokens_ratio",
                    "disable_hybrid_swa_memory",
                    "sampling_backend",
                    "attention_backend",
                    "prefill_kv_cache_dequant_dtype",
                    "page_size",
                    "max_prefill_tokens",
                    "moe_runner_backend",
                    "quantization",
                    "dp_size",
                    "attn_dp_size",
                    "enable_attn_tp_input_scattered",
                    "disable_attn_tp_gather",
                    "enable_dp_lm_head",
                    "enable_tp_lm_head_all_to_all",
                    "moe_a2a_backend",
                    "ep_size",
                    "moe_dense_tp_size",
                    "attn_cp_size",
                    "dcp_comm_backend",
                    "dcp_replicate_q_proj",
                    "enable_cp_tp_group_sharing",
                    "disable_overlap_schedule",
                    "num_continuous_decode_steps",
                    "disable_radix_cache",
                    "uses_mamba_radix_cache",
                    "decode_state_free_radix_default",
                    "mamba_radix_cache_strategy",
                    "mamba_full_memory_ratio",
                    "ple_offload_embedding",
                    "speculative_moe_runner_backend",
                    "speculative_moe_a2a_backend",
                    "disable_shared_experts_fusion",
                    "kv_cache_dtype",
                    "reasoning_parser",
                    "tool_call_parser",
                    "dsa_prefill_backend",
                    "dsa_decode_backend",
                    "dsv4_attn_backend",
                    "enable_decoder_swa_bounded_replay",
                    "dsa_topk_backend",
                    "enable_dsa_fused_indexer",
                    "enable_fused_qk_norm_rope",
                    "prefill_attention_backend",
                    "decode_attention_backend",
                    "flashinfer_allreduce_fusion_backend",
                    "fp8_gemm_runner_backend",
                    "fp4_gemm_runner_backend",
                    "disable_custom_all_reduce",
                    "enable_p2p_check",
                    "boundary_reduction",
                    "speculative_boundary_reduction",
                    "enable_aiter_allreduce_fusion",
                    "disable_aiter_allreduce_fusion_in_prefill",
                    "disable_aiter_allreduce_fusion_in_decode",
                    "enable_symm_mem",
                    "speculative_attention_mode",
                    "speculative_draft_attention_backend",
                    "speculative_draft_kv_cache_dtype",
                    "speculative_draft_model_quantization",
                    "speculative_dspark_lm_head_dtype",
                    "speculative_dflash_draft_kv_ring",
                    "aux_hidden_state_capture",
                    "watermark_context_window",
                    "watermark_default_enabled",
                    "watermark_enforce_all",
                    "watermark_key",
                    "watermark_key_b",
                    "watermark_max_probability",
                    "watermark_mixing_probability",
                    "watermark_keys",
                    "watermark_ngram_len",
                    "watermark_num_candidates",
                    "watermark_context_history_size",
                    "watermark_skip_first_ngram_calls",
                    "prefill_decode_interval",
                    "radix_eviction_policy",
                    "mm_preprocess_cache_size_mb",
                    "mm_feature_transport",
                    "mm_enable_dp_encoder",
                    "enable_flashmla_prefill_token_packing",
                    "hicache_host_memory_mode",
                    "hicache_size",
                }
            ),
        )


class _IsolatedRegistry(CustomTestCase):
    """Run each test against empty registries (they are process-global)."""

    def setUp(self):
        super().setUp()
        # The registries live in `model_override_base`; that is the one address
        # to isolate, because the registrars and the collector both use it.
        self._patches = [
            patch.dict(base_module.MODEL_OVERRIDES, clear=True),
            patch.dict(base_module._MODEL_OVERRIDE_FNS, clear=True),
            patch.object(base_module, "_PREDICATE_OVERRIDE_FNS", []),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        super().tearDown()


class TestNemotronLabsDiffusionDefaults(CustomTestCase):
    def test_default_does_not_change_ar(self):
        args = SimpleNamespace(
            dllm_algorithm=None,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
        )
        with override_platform(is_cuda=True, is_hip=False, is_sail=False):
            declarations = collect_model_override_declarations(
                "NemotronLabsDiffusionModel", args, None
            )
        self.assertEqual(declarations, [])


class TestModelOverrideRegistry(_IsolatedRegistry):
    def test_const_then_callables_in_registration_order(self):
        base_module.MODEL_OVERRIDES["FakeForCausalLM"] = {"a": 1}

        @register_model_override("FakeForCausalLM")
        def _first(server_args, hf_config):
            return {"b": server_args.base + 1}

        @register_model_override("FakeForCausalLM")
        def _second(server_args, hf_config):
            return {"a": 3}

        declarations = collect_model_override_declarations(
            "FakeForCausalLM", SimpleNamespace(base=10), hf_config=None
        )
        self.assertEqual(
            declarations,
            [
                ("MODEL_OVERRIDES['FakeForCausalLM']", {"a": 1}),
                (_first.__qualname__, {"b": 11}),
                (_second.__qualname__, {"a": 3}),
            ],
        )

    def test_unknown_architecture_yields_nothing(self):
        self.assertEqual(
            collect_model_override_declarations("NoSuchArch", None, None), []
        )

    def test_empty_declarations_are_dropped(self):
        @register_model_override("FakeForCausalLM")
        def _nothing_applies(server_args, hf_config):
            return {}

        self.assertEqual(
            collect_model_override_declarations("FakeForCausalLM", None, None), []
        )

    def test_non_dict_return_is_rejected(self):
        @register_model_override("FakeForCausalLM")
        def _bad(server_args, hf_config):
            return None

        with self.assertRaises(TypeError):
            collect_model_override_declarations("FakeForCausalLM", None, None)

    def test_predicate_keyed_provider(self):
        from sglang.srt.arg_groups.model_override_base import (
            register_model_override_predicate,
        )

        @register_model_override("FakeStep9ForCausalLM")
        def _exact(server_args, hf_config):
            return {"a": 1}

        @register_model_override_predicate(lambda arch: "Step9" in arch)
        def _by_predicate(server_args, hf_config):
            return {"b": 2}

        # matching arch: exact-keyed first, then predicate-keyed
        self.assertEqual(
            collect_model_override_declarations("FakeStep9ForCausalLM", None, None),
            [(_exact.__qualname__, {"a": 1}), (_by_predicate.__qualname__, {"b": 2})],
        )
        # non-matching arch: predicate does not fire
        self.assertEqual(
            collect_model_override_declarations("OtherForCausalLM", None, None), []
        )


class TestResolvedViewAndPasses(CustomTestCase):
    """Pipeline skeleton: read-only view semantics + transition invocation."""

    def test_view_forwards_reads_and_rejects_writes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        live = SimpleNamespace(a=1, method=lambda: "m")
        view = ResolvedView(live)
        self.assertEqual(view.a, 1)
        self.assertEqual(view.method(), "m")  # method forwarding
        live.a = 2
        self.assertEqual(view.a, 2)  # live, not a snapshot
        with self.assertRaises(AttributeError):
            view.a = 3

    def test_view_overlay_wins(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView

        view = ResolvedView(SimpleNamespace(a=1, b=2), overlay={"a": 10})
        self.assertEqual(view.a, 10)
        self.assertEqual(view.b, 2)

    def test_run_pass_appends_stash_and_stays_pristine(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        live = SimpleNamespace(x=None, _resolved_overrides=[])

        def _fill_x(view):
            return {"x": "filled"} if view.x is None else {}

        run_post_process_pass(live, _fill_x)
        self.assertIsNone(live.x)  # never applied in place
        self.assertEqual(
            live._resolved_overrides, [(_fill_x.__qualname__, {"x": "filled"})]
        )
        # the next invocation sees the declared value through the overlay
        run_post_process_pass(live, _fill_x)
        self.assertEqual(len(live._resolved_overrides), 1)

    def test_run_pass_rejects_non_dict(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        with self.assertRaises(TypeError):
            run_post_process_pass(
                SimpleNamespace(_resolved_overrides=[]), lambda view: None
            )


class _IsolatedPublish(CustomTestCase):
    """Publishing writes the process-global context; save/restore around it."""

    def setUp(self):
        super().setUp()
        self._saved_server_args = get_context()._server_args

    def tearDown(self):
        reset_context()
        if self._saved_server_args is not None:
            get_context()._server_args = self._saved_server_args
        super().tearDown()


class TestPublishInstallsSlot(_IsolatedPublish):
    """Publish wiring: set_server_args installs the already-resolved object
    into the context-owned slot (no transformation at publish time)."""

    def test_dummy_fixture_publishes_the_object_it_resolved(self):
        from sglang.srt.server_args import (
            ServerArgs,
            set_global_server_args_for_scheduler,
        )

        sa = ServerArgs(model_path="dummy")  # construction resolves nothing
        self.assertFalse(hasattr(sa, "_resolved_overrides"))
        set_global_server_args_for_scheduler(sa)
        self.assertIs(get_server_args(), sa)
        # Publishing is what resolved it; the handlers ahead of the dummy
        # short-circuit still declare. What they decided is the projection --
        # the fields keep what the caller passed.
        from sglang.srt.arg_groups.overrides import resolution_result

        self.assertTrue(sa._resolved_overrides, "publishing declared nothing")
        for source, declared in sa._resolved_overrides:
            for field, value in declared.items():
                self.assertEqual(
                    resolution_result(sa, field), value, f"{source}: {field}"
                )


class TestGoldenModelOverrides(_IsolatedPublish):
    """Per-arch golden diff for migrated families: the declarative path must
    reproduce the legacy imperative writes byte-identically in the resolution
    result; the publish round-trip returns the same object.

    `_resolved` is how the assertions read it. A model-specific override only
    declares -- it does not write the field -- so the record keeps what the
    caller passed and the projection carries the override.
    """

    def _resolved(self, server_args, field):
        from sglang.srt.arg_groups.overrides import resolution_result

        return resolution_result(server_args, field)

    def _leaf(self, field):
        """The published value of `field`, whichever bag owns it.

        The publish round-trip is checked on the bags: the record the process
        publishes is the raw input, and the leaf is what every reader reads.
        """
        from sglang.srt.runtime_context import get_context

        return get_context().config_leaf(field)

    _MINI_CONFIG = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "vocab_size": 512,
        "max_position_embeddings": 128,
        "rms_norm_eps": 1e-5,
        "torch_dtype": "bfloat16",
        # MLA shape fields (required by the MistralLarge3/Pixtral arch
        # family; inert extras for non-MLA control arches).
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
    }

    @staticmethod
    def _minicpm_overrides(
        architecture,
        *,
        sparse_attention=False,
        lightning_attention=False,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        disaggregation_mode="null",
        attn_dp_size=1,
        enable_hierarchical_cache=False,
        enable_unified_memory=False,
    ):
        args = SimpleNamespace(
            attention_backend=attention_backend,
            prefill_attention_backend=prefill_attention_backend,
            decode_attention_backend=decode_attention_backend,
            disaggregation_mode=disaggregation_mode,
            attn_dp_size=attn_dp_size,
            ep_join_mode=None,
            enable_hierarchical_cache=enable_hierarchical_cache,
            enable_unified_memory=enable_unified_memory,
        )
        mixer_types = []
        if sparse_attention:
            mixer_types.append("minicpm4")
        if lightning_attention:
            mixer_types.append("lightning-attn")
        if not mixer_types:
            mixer_types.append("minicpm4")
        declarations = collect_model_override_declarations(
            architecture,
            args,
            hf_config=MiniCPMHybridConfig(
                num_hidden_layers=len(mixer_types),
                num_attention_heads=1,
                num_key_value_heads=1,
                mixer_types=mixer_types,
                sparse_config={} if sparse_attention else None,
            ),
        )
        return {
            field: value
            for _, declaration in declarations
            for field, value in declaration.items()
        }

    def _construct(self, arch, model_type, config_extra=None, **server_kwargs):
        from sglang.srt.server_args import ServerArgs

        # Golden resolution must be host-independent: accelerator-less CI
        # runners resolve only the base platform, where get_device() raises.
        server_kwargs.setdefault("device", "cuda")
        config = dict(self._MINI_CONFIG, architectures=[arch], model_type=model_type)
        config.update(config_extra or {})
        config_dir = tempfile.mkdtemp(prefix="golden_override_")
        self.addCleanup(shutil.rmtree, config_dir, ignore_errors=True)
        with open(os.path.join(config_dir, "config.json"), "w") as f:
            json.dump(config, f)
        server_args = ServerArgs(model_path=config_dir, **server_kwargs)
        server_args.resolve_once()
        return server_args

    def _publish(self, server_args):
        from sglang.srt.server_args import (
            set_global_server_args_for_scheduler,
        )

        set_global_server_args_for_scheduler(server_args)
        return get_server_args()

    def test_explicit_extra_buffer_without_mamba_state_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "needs mamba state"):
            self._construct(
                "LlamaForCausalLM", "llama", mamba_radix_cache_strategy="extra_buffer"
            )

    def test_explicit_extra_buffer_is_harmless_with_radix_cache_disabled(self):
        sa = self._construct(
            "LlamaForCausalLM",
            "llama",
            mamba_radix_cache_strategy="extra_buffer",
            disable_radix_cache=True,
        )
        self.assertFalse(self._resolved(sa, "uses_mamba_radix_cache"))

    def test_explicit_extra_buffer_accepts_predicate_registered_mamba_state(self):
        from transformers import LlamaConfig

        from sglang.srt.configs import linear_attn_model_registry as registry

        spec = registry.LinearAttnModelSpec(
            config_class=LlamaConfig,
            backend_class_name="pkg.mod.Backend",
            config_predicate=lambda cfg: getattr(cfg, "linear_attn", False),
            support_mamba_cache_extra_buffer=True,
        )
        with (
            patch.object(registry, "_LINEAR_ATTN_MODEL_REGISTRY", [spec]),
            override_platform(is_cuda=True),
        ):
            sa = self._construct(
                "LlamaForCausalLM",
                "llama",
                config_extra={"linear_attn": True},
                mamba_radix_cache_strategy="extra_buffer",
            )
        self.assertTrue(self._resolved(sa, "uses_mamba_radix_cache"))

    def test_sm100_leaves_awq_gptq_quantization_to_the_loader(self):
        # ModelConfig converts awq/gptq checkpoints to awq_marlin/gptq_marlin only
        # when --quantization is unset or names a Marlin method; CUDA registers no
        # plain gptq method.
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.layers.quantization.awq import AWQMarlinConfig
        from sglang.srt.layers.quantization.gptq import GPTQMarlinConfig

        checkpoints = {
            "gptq": {
                "quant_method": "gptq",
                "bits": 4,
                "group_size": 128,
                "sym": True,
                "desc_act": False,
            },
            "awq": {
                "quant_method": "awq",
                "bits": 4,
                "group_size": 128,
                "zero_point": True,
                "version": "gemm",
            },
        }
        arches = (
            ("Qwen3MoeForCausalLM", "qwen3_moe"),
            ("Glm4MoeForCausalLM", "glm4_moe"),
            ("DeepseekV3ForCausalLM", "deepseek_v3"),
        )
        for arch, model_type in arches:
            for method, quant_cfg in checkpoints.items():
                with self.subTest(arch=arch, method=method):
                    # Marlin support is probed on the device; answer as a GPU would.
                    with (
                        override_platform(is_sm100=True, is_blackwell=True),
                        patch.object(
                            AWQMarlinConfig,
                            "is_awq_marlin_compatible",
                            side_effect=lambda cfg: cfg["quant_method"] == "awq",
                        ),
                        patch.object(
                            GPTQMarlinConfig,
                            "is_gptq_marlin_compatible",
                            side_effect=lambda cfg: cfg["quant_method"] == "gptq",
                        ),
                    ):
                        sa = self._construct(
                            arch,
                            model_type,
                            config_extra={"quantization_config": quant_cfg},
                        )
                        self.assertIsNone(self._resolved(sa, "quantization"))
                        self.assertEqual(
                            ModelConfig.from_server_args(sa).quantization,
                            f"{method}_marlin",
                        )

    def test_minimax_m3_leaves_awq_gptq_quantization_to_the_loader(self):
        from sglang.srt.arg_groups.model_overrides.minimax_m3 import (
            _minimax_m3_overrides,
        )

        for method in ("awq", "gptq"):
            with (
                self.subTest(method=method),
                override_platform(is_cuda=True, is_hip=False, is_sm100=False),
            ):
                overrides = _minimax_m3_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        attention_backend=None,
                        moe_runner_backend="auto",
                        moe_a2a_backend="none",
                        kv_cache_dtype="auto",
                        page_size=None,
                        ep_size=1,
                    ),
                    SimpleNamespace(
                        architectures=["MiniMaxM3SparseForCausalLM"],
                        quantization_config={"quant_method": method},
                    ),
                )
                self.assertNotIn("quantization", overrides)

    def test_mistral_large3_forces_bfloat16(self):
        sa = self._construct("MistralLarge3ForCausalLM", "mistral")
        self.assertEqual(
            self._resolved(sa, "dtype"), "bfloat16"
        )  # materialized at end of resolution
        self.assertIn(
            ("MODEL_OVERRIDES['MistralLarge3ForCausalLM']", {"dtype": "bfloat16"}),
            sa._resolved_overrides,
        )
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "bfloat16")

    def test_user_requested_dtype_is_still_overridden(self):
        # Legacy fidelity: the arch branch overwrote dtype unconditionally,
        # so the declaration must too. The request survives on the record; the
        # projection carries the override.
        sa = self._construct("MistralLarge3ForCausalLM", "mistral", dtype="float16")
        self.assertEqual(self._resolved(sa, "dtype"), "bfloat16")
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "bfloat16")

    def test_control_arch_keeps_pristine_dtype(self):
        sa = self._construct("LlamaForCausalLM", "llama")
        self.assertEqual(self._resolved(sa, "dtype"), "auto")
        self.assertIsNone(self._resolved(sa, "ple_offload_embedding"))
        declared = {f for _s, d in sa._resolved_overrides for f in d}
        self.assertNotIn("dtype", declared)  # no arch declaration for Llama
        # publish still projects the whitelisted leaf with the pristine
        # value: readers only ever read flags.
        self.assertEqual((self._publish(sa), self._leaf("dtype"))[1], "auto")

    def test_qwen4_pd_support_and_remaining_limits(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            for mode in ("prefill", "decode"):
                with self.subTest(mode=mode):
                    self._construct(*qwen4, disaggregation_mode=mode)

            with self.assertRaisesRegex(ValueError, "enable-unified-memory"):
                self._construct(*qwen4, enable_unified_memory=True)
            with self.assertRaisesRegex(ValueError, "MORI requires --pp-size 1"):
                self._construct(
                    *qwen4,
                    disaggregation_mode="prefill",
                    disaggregation_transfer_backend="mori",
                    pp_size=2,
                )

    def test_qwen4_ple_file_requires_offload(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            sa = self._construct(
                *qwen4,
                ple_offload_embedding=True,
                ple_offload_backend="file",
                ple_offload_dir="/tmp/ple",
            )
            self.assertEqual(self._resolved(sa, "ple_offload_backend"), "file")
            self.assertEqual(self._resolved(sa, "ple_offload_dir"), "/tmp/ple")
            with self.assertRaisesRegex(ValueError, "requires --ple-offload-embedding"):
                self._construct(
                    *qwen4, ple_offload_embedding=False, ple_offload_backend="file"
                )

    def test_qwen4_ple_offload_default(self):
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        with override_platform(is_cuda=True):
            for kwargs, expected in (
                ({}, True),
                ({"dtype": "float16"}, False),
                ({"ple_offload_embedding": False}, False),
                ({"ple_offload_embedding": False, "cpu_offload_gb": 1}, False),
            ):
                with self.subTest(kwargs=kwargs):
                    self.assertEqual(
                        self._resolved(
                            self._construct(*qwen4, **kwargs),
                            "ple_offload_embedding",
                        ),
                        expected,
                    )
            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                self._construct(*qwen4, cpu_offload_gb=1)
        with override_platform(is_cuda=False, is_hip=True):
            self.assertFalse(
                self._resolved(self._construct(*qwen4), "ple_offload_embedding")
            )

    def test_qwen4_fp8_indexer_dtype_platform_gate(self):
        """fp8_e4m3 needs CUDA SM90/SM100/SM120 and a compressed QSA indexer.
        The bf16 spellings never consult the platform."""
        qwen4 = ("Qwen4ExpForConditionalGeneration", "qwen4_exp")
        compressed = {
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
        }
        with override_platform(is_cuda=True, is_sm100=True):
            sa = self._construct(
                *qwen4, config_extra=compressed, qsa_indexer_dtype="fp8_e4m3"
            )
            self.assertEqual(self._resolved(sa, "qsa_indexer_dtype"), "fp8_e4m3")
            # No compressed indexer fields: no QSA profile, nothing to store in fp8.
            with self.assertRaisesRegex(ValueError, "compressed QSA indexer"):
                self._construct(*qwen4, qsa_indexer_dtype="fp8_e4m3")
        with override_platform(
            is_cuda=True, is_sm90=False, is_sm100=False, is_sm120=True
        ):
            sa = self._construct(
                *qwen4, config_extra=compressed, qsa_indexer_dtype="fp8_e4m3"
            )
            self.assertEqual(self._resolved(sa, "qsa_indexer_dtype"), "fp8_e4m3")
        with override_platform(
            is_cuda=False, is_hip=True, is_sm90=False, is_sm100=False, is_sm120=False
        ):
            with self.assertRaisesRegex(ValueError, "SM90/SM100/SM120"):
                self._construct(
                    *qwen4, config_extra=compressed, qsa_indexer_dtype="fp8_e4m3"
                )
            for name in ("auto", "bfloat16"):
                sa = self._construct(
                    *qwen4, config_extra=compressed, qsa_indexer_dtype=name
                )
                self.assertEqual(self._resolved(sa, "qsa_indexer_dtype"), name)

    def test_nemotron3_embedding_rejects_rocm(self):
        """The ROCm default attention backend ignores ENCODER_ONLY layers, so
        Nemotron-3-Embed must fail at startup there, not return causal embeddings."""
        # The checkpoint is a bare Ministral3Model; ModelConfig renames it.
        nemotron3 = ("Ministral3Model", "ministral3")
        embedding_fields = {"is_causal": False, "pooling": "avg"}
        with override_platform(is_cuda=True):
            self._construct(*nemotron3, config_extra=embedding_fields)
        with override_platform(is_cuda=False, is_hip=True):
            with self.assertRaisesRegex(ValueError, "not supported on ROCm"):
                self._construct(*nemotron3, config_extra=embedding_fields)
            # Generative Ministral3 checkpoints are unaffected.
            self._construct(*nemotron3)

    def test_minimax_m2_enables_tf32_matmul(self):
        sa = self._construct("MiniMaxM2ForCausalLM", "llama")
        self.assertTrue(self._resolved(sa, "enable_tf32_matmul"))
        self.assertIn(
            ("_minimax_m2_overrides", {"enable_tf32_matmul": True}),
            sa._resolved_overrides,
        )
        flags = self._publish(sa)
        self.assertTrue(self._leaf("enable_tf32_matmul"))
        self.assertFalse(self._leaf("enable_multi_layer_eagle"))  # the pristine value

    def test_minimax_m2_sm10x_nvfp4_uses_routed_trtllm(self):
        """MiniMax-M2 NVFP4 auto must avoid the unsupported plain TRT-LLM path."""
        # Every module that asks: the attention handler validates what the
        # override family picks, and each holds its own import.
        with override_platform(is_sm100=True), override_platform(is_sm100=True):
            explicit = self._construct(
                "MiniMaxM2ForCausalLM",
                "llama",
                quantization="modelopt_fp4",
                moe_runner_backend="flashinfer_cutlass",
            )
            non_nvfp4 = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="fp8"
            )
            nvfp4 = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="modelopt_fp4"
            )

        self.assertEqual(
            self._resolved(explicit, "moe_runner_backend"), "flashinfer_cutlass"
        )
        self.assertEqual(self._resolved(non_nvfp4, "moe_runner_backend"), "auto")
        self.assertEqual(
            self._resolved(nvfp4, "moe_runner_backend"), "flashinfer_trtllm_routed"
        )
        self.assertTrue(self._resolved(nvfp4, "disable_shared_experts_fusion"))
        self.assertIn(
            (
                "_minimax_m2_overrides",
                {
                    "enable_tf32_matmul": True,
                    "moe_runner_backend": "flashinfer_trtllm_routed",
                },
            ),
            nvfp4._resolved_overrides,
        )
        self.assertIn(
            ("_moe_runner_fusion_disable", {"disable_shared_experts_fusion": True}),
            nvfp4._resolved_overrides,
        )

        # Thor (SM110) and other architectures keep the existing auto behavior.
        with (
            override_platform(is_sm100=False),
            override_platform(is_sm120=False),
        ):
            non_sm10x = self._construct(
                "MiniMaxM2ForCausalLM", "llama", quantization="modelopt_fp4"
            )
        self.assertEqual(self._resolved(non_sm10x, "moe_runner_backend"), "auto")

        self._publish(nvfp4)
        self.assertEqual(get_exec().moe.moe_runner_backend, "flashinfer_trtllm_routed")

    # ---- Command-A-Plus (Cohere2Moe) MoE runner gate ----

    _NVFP4_QUANT = {
        "quant_method": "compressed-tensors",
        "format": "nvfp4-pack-quantized",
        "config_groups": {"group_0": {"targets": ["Linear"]}},
    }
    _FP8_QUANT = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {"group_0": {"format": "float-quantized"}},
    }

    def test_inkling2_mxfp8_kv_on_sm90(self):
        """MXFP8 KV on SM90 reads scales interleaved per 128-token page, so a bare
        launch defaults the page size to 128, and rejects compact ragged verify;
        BF16 on SM90, Blackwell FA4 and an explicit page size keep theirs."""
        from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides

        def page_size(sm=90, kv_cache_dtype="mxfp8", page_size=None, spec=None):
            hf = SimpleNamespace(architectures=["Inkling2ForConditionalGeneration"])
            args = SimpleNamespace(
                tool_call_parser="inkling2",
                reasoning_parser="inkling",
                tp_size=1,
                moe_dp_size=1,
                ep_size=1,
                attn_dp_size=1,
                moe_a2a_backend="none",
                kv_cache_dtype=kv_cache_dtype,
                page_size=page_size,
                speculative_algorithm=spec,
                swa_full_tokens_ratio=0.1,
                mamba_full_memory_ratio=0.1,
                mamba_radix_cache_strategy="extra_buffer",
                disable_radix_cache=False,
                attention_backend="fa4",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
            with override_platform(
                is_cuda=True, device_sm=sm, is_sm90=sm == 90, is_sm120=False
            ):
                return _inkling_overrides(args, hf).get("page_size", page_size)

        self.assertEqual(page_size(), 128)
        self.assertIsNone(page_size(kv_cache_dtype="auto"))
        self.assertIsNone(page_size(sm=100))
        self.assertEqual(page_size(page_size=256), 256)
        # The MXFP8 verify kernel gives every request the same draft count.
        self.assertEqual(page_size(spec="DSPARK"), 128)
        with (
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            self.assertRaisesRegex(ValueError, "SGLANG_RAGGED_VERIFY_MODE"),
        ):
            page_size(spec="DSPARK")

    def _nemotron_h_args(self, *, quantized_layers):
        hf_config = SimpleNamespace(
            architectures=["NemotronHForCausalLM"],
            mlp_hidden_act="relu2",
            quantization_config={
                "quant_algo": "MIXED_PRECISION",
                "quant_method": "modelopt_mixed",
                "quantized_layers": quantized_layers,
            },
        )
        model_config = SimpleNamespace(
            quantization="modelopt_mixed", hf_config=hf_config
        )
        return (
            SimpleNamespace(
                quantization="modelopt_fp4",
                moe_runner_backend="auto",
                moe_a2a_backend="none",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_algorithm=None,
                speculative_eagle_topk=None,
                speculative_draft_attention_backend=None,
                page_size=None,
                mamba_radix_cache_strategy="auto",
                enable_eplb=False,
                ep_num_redundant_experts=0,
                init_expert_location="trivial",
                _model_config=model_config,
            ),
            hf_config,
        )

    def _nemotron_h_omni_args(self, architecture, quant_algo, quantized_layers=None):
        quantization_config = {"quant_algo": quant_algo}
        if quantized_layers is not None:
            quantization_config["quantized_layers"] = quantized_layers
        outer_config = SimpleNamespace(
            architectures=[architecture],
            quantization_config=quantization_config,
        )
        model_config = SimpleNamespace(
            quantization="modelopt",
            hf_config=outer_config,
            hf_text_config=SimpleNamespace(mlp_hidden_act="relu2"),
        )
        server_args = SimpleNamespace(
            quantization=None,
            moe_runner_backend="auto",
            moe_a2a_backend="none",
            attention_backend=None,
            enable_eplb=False,
            ep_num_redundant_experts=0,
            init_expert_location="trivial",
            _model_config=model_config,
        )
        return server_args, outer_config

    # The mini config's two layers: one sliding-window layer, one full layer.
    _SWA_MIX = {
        "layer_types": ["sliding_attention", "full_attention"],
        "sliding_window": 64,
    }

    def test_deterministic_inference_forces_pytorch_sampling(self):
        sa = self._construct(
            "LlamaForCausalLM", "llama", enable_deterministic_inference=True
        )
        # two pass writers chain: default fill, then the deterministic force --
        # last writer wins. The end state lives in the stash, which is what the
        # projection reads and the bags are built from; the field still holds
        # what the caller passed.
        self.assertEqual(resolution_result(sa, "sampling_backend"), "pytorch")
        flags = self._publish(sa)
        self.assertEqual(self._leaf("sampling_backend"), "pytorch")
        # the deterministic attention fill declared a compatible backend and
        # the compatibility default-fill then had nothing to do
        deterministic_fills = [
            decl["attention_backend"]
            for source, decl in sa._resolved_overrides
            if source == "_deterministic_attention_backend"
        ]
        self.assertEqual(len(deterministic_fills), 1)
        self.assertEqual(
            resolution_result(sa, "attention_backend"), deterministic_fills[0]
        )
        self.assertEqual(self._leaf("attention_backend"), deterministic_fills[0])

    def test_deterministic_inference_disables_mixed_chunk(self):
        """A mixed batch runs decode tokens through the extend kernels, so deterministic
        mode must not put prefill and decode tokens in one batch."""
        sa = self._construct(
            "LlamaForCausalLM",
            "llama",
            enable_deterministic_inference=True,
            enable_mixed_chunk=True,
        )
        self.assertFalse(resolution_result(sa, "enable_mixed_chunk"))
        self.assertTrue(
            resolution_result(
                self._construct("LlamaForCausalLM", "llama", enable_mixed_chunk=True),
                "enable_mixed_chunk",
            )
        )

    def test_deterministic_incompatible_backend_raises(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        view = ResolvedView(
            SimpleNamespace(
                enable_deterministic_inference=True,
                attention_backend="flashmla",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
        )
        with self.assertRaises(ValueError):
            _deterministic_attention_backend(view)

    def test_deterministic_incompatible_phase_backend_raises(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deterministic_attention_backend

        # A per-phase backend overrides --attention-backend for its phase, so a
        # non-deterministic one must be refused even when the main backend is fine.
        for field in ("prefill_attention_backend", "decode_attention_backend"):
            with (
                self.subTest(field=field),
                patch(
                    "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                    return_value=False,
                ),
            ):
                phases = {
                    "prefill_attention_backend": None,
                    "decode_attention_backend": None,
                    field: "aiter",
                }
                view = ResolvedView(
                    SimpleNamespace(
                        enable_deterministic_inference=True,
                        attention_backend="triton",
                        **phases,
                    )
                )
                with self.assertRaisesRegex(ValueError, field.replace("_", "-")):
                    _deterministic_attention_backend(view)

    def test_nemotron_diffusion_preserves_split_attention_backends(self):
        """Phase backends must survive resolution unless denoising would ignore them."""
        for sm100, global_backend, prefill, decode, expected_global in (
            (True, None, None, None, "flashinfer"),
            (True, "fa4", None, None, "fa4"),
            (True, None, "fa4", None, "flashinfer"),
            (True, None, None, "fa4", None),
            (True, "fa4", None, "flashinfer", None),
            (True, "flashinfer", "fa4", None, "flashinfer"),
            (False, None, "fa4", None, "flashinfer"),
            (False, None, None, "fa4", None),
        ):
            with (
                self.subTest(
                    sm100=sm100,
                    global_backend=global_backend,
                    prefill=prefill,
                    decode=decode,
                ),
                override_platform(
                    is_cuda=True,
                    is_hip=False,
                    is_sail=False,
                    is_sm100=sm100,
                    device_sm=100 if sm100 else 90,
                ),
                patch(
                    "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.get_device_sm",
                    return_value=100 if sm100 else 90,
                ),
            ):
                construct = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=global_backend,
                    prefill_attention_backend=prefill,
                    decode_attention_backend=decode,
                )
                if expected_global is None:
                    with self.assertRaisesRegex(ValueError, "prefill attention"):
                        construct()
                    continue
                args = construct()
                self.assertEqual(
                    self._resolved(args, "attention_backend"), expected_global
                )
                self.assertEqual(
                    self._resolved(args, "prefill_attention_backend"), prefill
                )
                self.assertEqual(
                    self._resolved(args, "decode_attention_backend"), decode
                )
        for facts, backend, err in (
            ({"is_cuda": False, "is_hip": True, "is_sail": False}, None, "NVIDIA CUDA"),
            ({"is_cuda": False, "is_hip": False, "is_sail": True}, None, "NVIDIA CUDA"),
            ({"is_cuda": True, "is_hip": False, "is_sail": True}, None, "NVIDIA CUDA"),
            (
                {
                    "is_cuda": True,
                    "is_hip": False,
                    "is_sail": False,
                    "is_sm100": False,
                    "device_sm": 80,
                },
                "fa4",
                "Hopper",
            ),
        ):
            with (
                self.subTest(facts=facts, backend=backend),
                override_platform(**facts),
                patch(
                    "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.get_device_sm",
                    return_value=facts.get("device_sm", 90),
                ),
                self.assertRaisesRegex(ValueError, err),
            ):
                self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=backend,
                )
        with override_platform(
            is_cuda=True, is_hip=False, is_sail=False, is_sm100=False, device_sm=80
        ):
            args = self._construct(
                "NemotronLabsDiffusionModel",
                "nemotron_labs_diffusion",
                config_extra={"head_dim": 16},
                dllm_algorithm="NemotronFastDiffuser",
            )
            self.assertEqual(self._resolved(args, "attention_backend"), "flashinfer")
        for caps, base_gpu_id, tp_size, dp_size, gpu_id_step, allowed in (
            ((80, 90), 0, 1, 1, 1, False),
            ((80, 90), 1, 1, 1, 1, True),
            ((90, 80), 0, 1, 1, 1, True),
            ((90, 80), 1, 1, 1, 1, False),
            ((90, 80), 0, 2, 1, 1, False),
            ((80, 90, 90), 1, 2, 1, 1, True),
            ((80, 90, 90), 1, 1, 2, 1, True),
            ((90, 90, 80), 1, 1, 2, 1, False),
            ((80, 90, 80, 90), 1, 1, 2, 2, True),
            ((90, 90, 90, 80), 1, 1, 2, 2, False),
        ):
            fake_nvml = SimpleNamespace(
                nvmlInit=lambda: None,
                nvmlShutdown=lambda: None,
                nvmlDeviceGetHandleByIndex=lambda idx: idx,
                nvmlDeviceGetCudaComputeCapability=lambda h, c=caps: (
                    c[h] // 10,
                    c[h] % 10,
                ),
            )
            with (
                self.subTest(
                    caps=caps,
                    base_gpu_id=base_gpu_id,
                    tp_size=tp_size,
                    dp_size=dp_size,
                    gpu_id_step=gpu_id_step,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch.dict("sys.modules", {"pynvml": fake_nvml}),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=False),
                patch("torch.cuda.device_count", return_value=len(caps)),
                patch("torch.cuda._get_nvml_device_index", side_effect=lambda i: i),
            ):
                build = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    base_gpu_id=base_gpu_id,
                    tp_size=tp_size,
                    dp_size=dp_size,
                    gpu_id_step=gpu_id_step,
                )
                if allowed:
                    args = build()
                    self.assertEqual(self._resolved(args, "attention_backend"), "fa4")
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        build()
        for caps, allowed in (
            ((80, 90), False),
            ((90, 80), True),
        ):
            with (
                self.subTest(initialized_singleton_caps=caps),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=caps: (
                        c[1 if dev is None else dev] // 10,
                        c[1 if dev is None else dev] % 10,
                    ),
                ),
            ):
                build_singleton = lambda: self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                )
                if allowed:
                    args = build_singleton()
                    self.assertEqual(self._resolved(args, "attention_backend"), "fa4")
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        build_singleton()
        from sglang.srt.utils.device import get_device_capability, get_device_sm

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_initialized", return_value=True),
            patch(
                "torch.cuda.get_device_capability",
                side_effect=lambda dev=None: (12, 0) if dev in (None, 1) else (9, 0),
            ),
        ):
            self.assertEqual(get_device_sm(), 120)
            self.assertEqual(get_device_sm(0), 90)
            self.assertEqual(get_device_sm(1), 120)
            self.assertEqual(get_device_capability(), (12, 0))
            self.assertEqual(get_device_capability(0), (9, 0))
            self.assertEqual(get_device_capability(1), (12, 0))
        from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import (
            NemotronFastDiffuser,
        )
        from sglang.srt.managers.tp_worker import TpModelWorker

        for driver_caps, worker_gpu, dev_count, worker_caps, allowed in (
            ((80, 90), 1, 2, (80, 90), True),
            ((90, 80), 1, 2, (90, 80), False),
            ((90, 80), 0, 2, (90, 80), True),
            ((80, 90), 1, 1, (90,), True),
            ((90, 80), 1, 1, (80,), False),
        ):
            ray_args = None
            with (
                self.subTest(
                    ray_driver_caps=driver_caps,
                    worker_gpu=worker_gpu,
                    dev_count=dev_count,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=driver_caps: (
                        c[0 if dev is None else dev] // 10,
                        c[0 if dev is None else dev] % 10,
                    ),
                ),
            ):
                ray_args = self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    use_ray=True,
                )
                self.assertEqual(self._resolved(ray_args, "attention_backend"), "fa4")
            if ray_args is None:
                continue
            with (
                self.subTest(
                    ray_worker_gpu=worker_gpu,
                    worker_caps=worker_caps,
                    allowed=allowed,
                ),
                override_platform(
                    is_cuda=True, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch("torch.cuda.device_count", return_value=dev_count),
                patch(
                    "torch.cuda.get_device_capability",
                    side_effect=lambda dev=None, c=worker_caps: (
                        c[0 if dev is None else dev] // 10,
                        c[0 if dev is None else dev] % 10,
                    ),
                ),
            ):
                if allowed:
                    NemotronFastDiffuser.validate_worker_device(ray_args, worker_gpu)
                else:
                    with self.assertRaisesRegex(ValueError, "Hopper"):
                        NemotronFastDiffuser.validate_worker_device(
                            ray_args, worker_gpu
                        )
                    runner_called = []

                    def _fail_if_runner_reached():
                        runner_called.append(True)
                        raise RuntimeError("reached_model_runner")

                    with (
                        patch(
                            "sglang.srt.managers.tp_worker.get_exec",
                            return_value=SimpleNamespace(
                                dllm=SimpleNamespace(
                                    dllm_algorithm="NemotronFastDiffuser"
                                )
                            ),
                        ),
                        patch.object(TpModelWorker, "_init_model_config"),
                        patch.object(
                            TpModelWorker,
                            "_init_model_runner",
                            side_effect=_fail_if_runner_reached,
                        ),
                        self.assertRaisesRegex(ValueError, "Hopper"),
                    ):
                        TpModelWorker(ray_args, gpu_id=worker_gpu, nccl_port=0)
                    self.assertEqual(runner_called, [])
        for req_backend, req_prefill, expected_backend, expected_prefill in (
            (None, None, "flashinfer", None),
            (None, "fa4", "flashinfer", "fa4"),
            ("flashinfer", None, "flashinfer", None),
            ("fa4", None, "fa4", None),
        ):
            cpu_ray_args = None
            with (
                self.subTest(
                    cpu_ray_driver_backend=req_backend,
                    cpu_ray_driver_prefill=req_prefill,
                ),
                override_platform(
                    is_cuda=False, is_hip=False, is_sail=False, is_sm100=False
                ),
            ):
                cpu_ray_args = self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend=req_backend,
                    prefill_attention_backend=req_prefill,
                    device="cuda",
                    use_ray=True,
                )
                self.assertEqual(
                    self._resolved(cpu_ray_args, "attention_backend"),
                    expected_backend,
                )
                self.assertEqual(
                    self._resolved(cpu_ray_args, "prefill_attention_backend"),
                    expected_prefill,
                )
            if cpu_ray_args is None:
                continue
            for bad_facts in (
                {"is_cuda": False, "is_hip": False, "is_sail": False},
                {"is_cuda": False, "is_hip": True, "is_sail": False},
                {"is_cuda": True, "is_hip": False, "is_sail": True},
            ):
                with (
                    self.subTest(
                        worker_non_cuda=bad_facts,
                        worker_backend=expected_backend,
                    ),
                    override_platform(**bad_facts),
                    self.assertRaisesRegex(ValueError, "NVIDIA CUDA"),
                ):
                    NemotronFastDiffuser.validate_worker_device(cpu_ray_args, 0)
        for bad_driver in (
            {"is_cuda": False, "is_hip": False, "is_sail": False, "use_ray": False},
            {"is_cuda": False, "is_hip": True, "is_sail": False, "use_ray": True},
            {"is_cuda": True, "is_hip": False, "is_sail": True, "use_ray": True},
        ):
            with (
                self.subTest(bad_ray_driver=bad_driver),
                override_platform(
                    is_cuda=bad_driver["is_cuda"],
                    is_hip=bad_driver["is_hip"],
                    is_sail=bad_driver["is_sail"],
                ),
                self.assertRaisesRegex(ValueError, "NVIDIA CUDA"),
            ):
                self._construct(
                    "NemotronLabsDiffusionModel",
                    "nemotron_labs_diffusion",
                    config_extra={"head_dim": 16},
                    dllm_algorithm="NemotronFastDiffuser",
                    device="cuda",
                    use_ray=bad_driver["use_ray"],
                )
        import importlib.util
        import json
        import sys
        import tempfile
        import types

        from sglang.srt.entrypoints.engine import Engine

        ray_stubs = {}
        if importlib.util.find_spec("ray") is None:
            fake_ray = types.ModuleType("ray")
            fake_ray.remote = lambda obj: obj
            fake_util = types.ModuleType("ray.util")
            fake_pg = types.ModuleType("ray.util.placement_group")
            fake_pg.PlacementGroup = object
            fake_sched = types.ModuleType("ray.util.scheduling_strategies")
            fake_sched.PlacementGroupSchedulingStrategy = object
            ray_stubs = {
                "ray": fake_ray,
                "ray.util": fake_util,
                "ray.util.placement_group": fake_pg,
                "ray.util.scheduling_strategies": fake_sched,
            }

        with tempfile.TemporaryDirectory() as tmp_model_dir:
            with open(f"{tmp_model_dir}/config.json", "w") as f:
                json.dump(
                    {
                        "architectures": ["NemotronLabsDiffusionModel"],
                        "model_type": "nemotron_labs_diffusion",
                        "head_dim": 16,
                        "hidden_size": 32,
                        "num_attention_heads": 2,
                        "num_hidden_layers": 1,
                        "vocab_size": 128,
                    },
                    f,
                )
            captured_ray_args = []
            with (
                self.subTest(ray_engine_default_use_ray=True),
                patch.dict(sys.modules, ray_stubs),
                override_platform(
                    is_cuda=False, is_hip=False, is_sail=False, is_sm100=False
                ),
                patch("torch.cuda.is_available", return_value=True),
                patch("torch.cuda.is_initialized", return_value=True),
                patch("torch.cuda.get_device_capability", return_value=(8, 0)),
                patch.object(
                    Engine,
                    "__init__",
                    lambda _self, server_args: captured_ray_args.append(server_args),
                ),
            ):
                from sglang.srt.ray.engine import RayEngine

                RayEngine(
                    model_path=tmp_model_dir,
                    dllm_algorithm="NemotronFastDiffuser",
                    attention_backend="fa4",
                    device="cuda",
                )
                RayEngine(
                    model_path=tmp_model_dir,
                    device="cuda",
                    nnodes=2,
                    pp_size=2,
                )
            if ray_stubs:
                for mod_name in list(sys.modules):
                    if mod_name == "sglang.srt.ray" or mod_name.startswith(
                        "sglang.srt.ray."
                    ):
                        sys.modules.pop(mod_name, None)
            self.assertEqual(len(captured_ray_args), 2)
            self.assertTrue(captured_ray_args[0].use_ray)
            self.assertEqual(
                self._resolved(captured_ray_args[0], "attention_backend"), "fa4"
            )
            self.assertFalse(captured_ray_args[1].use_ray)
        from sglang.srt.layers.attention.attention_registry import (
            create_flashattention_v4_backend,
        )

        # Stub the whole module; importing the real one loads sgl_kernel,
        # which fails on CPU-only runners.
        fake_fa_module = types.ModuleType(
            "sglang.srt.layers.attention.flashattention_backend"
        )
        fake_fa_module.FlashAttentionBackend = lambda runner, fa_impl_ver=None: (
            "fa",
            fa_impl_ver,
        )
        with (
            self.subTest(fa4_null_architectures=True),
            patch.dict(
                sys.modules,
                {"sglang.srt.layers.attention.flashattention_backend": fake_fa_module},
            ),
        ):
            runner = SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=None)
                )
            )
            self.assertEqual(create_flashattention_v4_backend(runner), ("fa", 4))

    def test_attention_backend_leaf_materializes_end_state(self):
        # The default-fill pass declares the platform-selected backend; the
        # leaf must equal the last declared value while the server_args field
        # stays pristine (dual-apply retired).
        sa = self._construct("LlamaForCausalLM", "llama")
        declared_values = [
            d["attention_backend"]
            for _s, d in sa._resolved_overrides
            if "attention_backend" in d
        ]
        self.assertTrue(declared_values)  # default fill declared
        self.assertEqual(
            self._resolved(sa, "attention_backend"), declared_values[-1]
        )  # materialized
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], declared_values[-1]
        )

    def test_a_pass_after_resolution_declares_without_writing(self):
        from sglang.srt.arg_groups.overrides import run_post_process_pass

        sa = self._construct("LlamaForCausalLM", "llama")
        raw_before = sa.attention_backend

        def _force_triton(view):
            return {"attention_backend": "triton"}

        run_post_process_pass(sa, _force_triton)

        self.assertEqual("triton", self._resolved(sa, "attention_backend"))
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "triton"
        )
        self.assertEqual(
            raw_before,
            sa.attention_backend,
            "the pass wrote the field, so the record stopped answering with the "
            "operator's input",
        )

    def test_a_pass_that_declares_nothing_runs_on_the_published_record(self):
        """A validation slot has to survive a rebuild on the same record.

        `Engine.shutdown()` leaves the launch published, and `Engine(server_args=sa)`
        with the same instance calls `check_server_args()` again before
        republishing. `_hisparse_validation` reaches the pass runner from there
        and returns nothing, so refusing on identity alone would fail the
        second launch.
        """
        from sglang.srt.arg_groups.overrides import run_post_process_pass
        from sglang.srt.runtime_context import publish, reset_context

        sa = self._construct("LlamaForCausalLM", "llama")
        self.addCleanup(reset_context)
        publish(sa, role="scheduler")

        def _declares_nothing(view):
            return {}

        run_post_process_pass(sa, _declares_nothing)  # must not raise

        def _declares_something(view):
            return {"attention_backend": "triton"}

        with self.assertRaisesRegex(ValueError, r"on the published config"):
            run_post_process_pass(sa, _declares_something)

    def test_attention_backend_user_choice_declares_nothing_extra(self):
        sa = self._construct("LlamaForCausalLM", "llama", attention_backend="triton")
        self.assertEqual(self._resolved(sa, "attention_backend"), "triton")
        self.assertEqual(
            (self._publish(sa), self._leaf("attention_backend"))[1], "triton"
        )

    def test_mamba_radix_cache_resolution_reads_registry_specs(self):
        """A spec registered by config predicate (archs=[]) drives the leaves
        exactly like an arch-registered one, and the spec's
        `support_mamba_cache_extra_buffer` gates the extra_buffer strategy."""
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _mamba_radix_cache_resolution,
            supports_mamba_cache_extra_buffer,
        )
        from sglang.srt.configs import linear_attn_model_registry as registry

        class _PredicateConfig:
            def __init__(self, linear_attn):
                self.architectures = ["PredicateHybridForCausalLM"]
                self.linear_attn = linear_attn

        class _ArchConfig:
            architectures = ["ArchHybridForCausalLM"]

        def _view(hf, **kw):
            defaults = dict(
                disable_radix_cache=False,
                mamba_radix_cache_strategy="auto",
                disable_overlap_schedule=False,
                page_size=None,
                linear_attn_backend="triton",
                linear_attn_prefill_backend=None,
            )
            defaults.update(kw)
            return ResolvedView(
                SimpleNamespace(_model_config=SimpleNamespace(hf_config=hf), **defaults)
            )

        by_predicate = registry.LinearAttnModelSpec(
            config_class=_PredicateConfig,
            backend_class_name="pkg.mod.Backend",
            config_predicate=lambda cfg: cfg.linear_attn,
            support_mamba_cache_extra_buffer=True,
        )
        by_arch = registry.LinearAttnModelSpec(
            config_class=_ArchConfig,
            backend_class_name="pkg.mod.Backend",
            arch_names=["ArchHybridForCausalLM"],
        )
        with patch.object(registry, "_LINEAR_ATTN_MODEL_REGISTRY", []):
            registry.register_linear_attn_model(by_predicate)
            registry.register_linear_attn_model(by_arch)

            # predicate hit: the leaf is declared and the spec opts into
            # extra_buffer on the triton linear-attn backend only
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_PredicateConfig(True))),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "extra_buffer",
                },
            )
            self.assertEqual(
                _mamba_radix_cache_resolution(
                    _view(_PredicateConfig(True), linear_attn_backend="fla")
                ),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "no_buffer",
                    "disable_overlap_schedule": True,
                },
            )
            self.assertTrue(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"),
                    _PredicateConfig(True),
                )
            )
            # predicate miss: not a hybrid model at all
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_PredicateConfig(False))), {}
            )
            self.assertFalse(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"),
                    _PredicateConfig(False),
                )
            )
            # arch-registered spec without the opt-in: unchanged, no_buffer
            self.assertEqual(
                _mamba_radix_cache_resolution(_view(_ArchConfig())),
                {
                    "uses_mamba_radix_cache": True,
                    "mamba_radix_cache_strategy": "no_buffer",
                    "disable_overlap_schedule": True,
                },
            )
            self.assertFalse(
                supports_mamba_cache_extra_buffer(
                    SimpleNamespace(linear_attn_backend="triton"), _ArchConfig()
                )
            )
            # hard-coded archs do not need a spec
            self.assertEqual(
                _mamba_radix_cache_resolution(
                    _view(SimpleNamespace(architectures=["Qwen3NextForCausalLM"]))
                )["mamba_radix_cache_strategy"],
                "extra_buffer",
            )

    def test_qwen4_defaults_fp4_kv_cache_on_blackwell(self):
        from sglang.srt.arg_groups.model_overrides.qwen4_exp import (
            _qwen4_exp_overrides,
        )

        def kv_dtype(
            source_model_type="qwen4_moe",
            blackwell=True,
            profile=object(),
            quantization_config=None,
            **kw,
        ):
            fields = dict(
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                pp_size=1,
                enable_unified_memory=False,
                ple_offload_embedding=False,
                enable_layernorm_sp=False,
                moe_dense_tp_size=None,
                attention_backend="triton",
                qsa_indexer_dtype=None,
                kv_cache_dtype="auto",
                attn_cp_size=1,
                enable_nvidia_megakernel=False,
                enable_hierarchical_cache=False,
                enable_lmcache=False,
                prefill_only_disable_kv_cache=False,
                dcp_size=1,
                speculative_algorithm=None,
                speculative_draft_kv_cache_dtype=None,
            )
            fields.update(kw)
            hf_config = SimpleNamespace(
                quantization_config=quantization_config,
                text_config=SimpleNamespace(
                    source_model_type=source_model_type, num_experts=None
                ),
            )
            with (
                override_platform(is_cuda=True, is_blackwell=blackwell, is_sm100=False),
                patch(
                    "sglang.srt.layers.attention.qsa.config.parse_qsa_profile",
                    return_value=profile,
                ),
            ):
                return _qwen4_exp_overrides(SimpleNamespace(**fields), hf_config).get(
                    "kv_cache_dtype"
                )

        self.assertEqual(kv_dtype(), "fp4_e4m3_block16")
        self.assertEqual(kv_dtype("qwen4"), "fp4_e4m3_block16")
        self.assertIsNone(kv_dtype(None))
        self.assertIsNone(kv_dtype(blackwell=False))
        self.assertIsNone(kv_dtype(kv_cache_dtype="bfloat16"))
        self.assertEqual(kv_dtype(speculative_algorithm="NEXTN"), "fp4_e4m3_block16")
        self.assertEqual(
            kv_dtype(speculative_draft_kv_cache_dtype="auto"), "fp4_e4m3_block16"
        )
        self.assertEqual(
            kv_dtype(speculative_draft_kv_cache_dtype="fp4_e4m3_block16"),
            "fp4_e4m3_block16",
        )
        self.assertIsNone(kv_dtype(profile=None))
        self.assertIsNone(kv_dtype(quantization_config={"kv_cache_quant_algo": "FP8"}))
        self.assertIsNone(
            kv_dtype(
                quantization_config={"quantization": {"kv_cache_quant_algo": "FP8"}}
            )
        )
        self.assertIsNone(kv_dtype(speculative_draft_kv_cache_dtype="bfloat16"))
        for feature in (
            dict(attn_cp_size=2),
            dict(enable_nvidia_megakernel=True),
            dict(disaggregation_mode="prefill"),
            dict(enable_hierarchical_cache=True),
            dict(enable_lmcache=True),
            dict(prefill_only_disable_kv_cache=True),
            dict(dcp_size=2),
        ):
            with self.subTest(**feature):
                self.assertIsNone(kv_dtype(**feature))
        with self.assertRaisesRegex(ValueError, "requires a Blackwell GPU"):
            kv_dtype(blackwell=False, kv_cache_dtype="fp4_e4m3_block16")

    def test_qwen3_5_hybrid_coupled_declaration(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_5 import (
            _qwen3_5_hybrid_overrides,
        )

        def _args(default_backend, **kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                mamba_radix_cache_strategy="auto",
                disable_radix_cache=False,
                speculative_algorithm=None,
            )
            defaults.update(kw)
            args = SimpleNamespace(**defaults)
            args.default_backend_for_test = default_backend
            args._model_config = SimpleNamespace(attention_arch=AttentionArch.MHA)
            return args

        with (
            override_platform(is_sm100=True),
            patch.object(
                qwen3_5_module,
                "get_default_attn_backend",
                lambda server_args, **_: server_args.default_backend_for_test,
            ),
        ):
            # radix on + no extra buffer + no spec -> page_size=1 path
            self.assertEqual(
                _qwen3_5_hybrid_overrides(_args("trtllm_mha"), None),
                {"attention_backend": "triton", "page_size": 1},
            )
            # spec decoding present -> trtllm_mha + page 64 (coupled)
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args("trtllm_mha", speculative_algorithm="EAGLE"), None
                ),
                {"attention_backend": "trtllm_mha", "page_size": 64},
            )
            # user-set backend: nothing declared
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args("trtllm_mha", attention_backend="fa3"), None
                ),
                {},
            )
            # the mamba pass ran before this dispatch and stashed the
            # extra-buffer strategy: the callable must see it through the
            # view (SM100 hybrid keeps trtllm_mha + page 64)
            self.assertEqual(
                _qwen3_5_hybrid_overrides(
                    _args(
                        "trtllm_mha",
                        _resolved_overrides=[
                            (
                                "_mamba_radix_cache_declarations",
                                {"mamba_radix_cache_strategy": "extra_buffer"},
                            )
                        ],
                    ),
                    None,
                ),
                {"attention_backend": "trtllm_mha", "page_size": 64},
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_qwen3_5_hybrid_overrides(_args("fa3"), None), {})

    def test_qwen3vl_page_size(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_vl import _qwen3vl_overrides

        with override_platform(is_hip=True):
            with patch("sglang.srt.environ.envs.SGLANG_USE_AITER_UNIFIED_ATTN") as e:
                e.get.return_value = True
                self.assertEqual(
                    _qwen3vl_overrides(SimpleNamespace(page_size=None), None),
                    {"page_size": 16},
                )
                self.assertEqual(
                    _qwen3vl_overrides(SimpleNamespace(page_size=64), None), {}
                )

    def test_moe_runner_quant_constraint_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _moe_runner_backend_quant_constraints,
        )

        def _view(**kw):
            defaults = dict(
                quantization=None,
                moe_runner_backend="auto",
                moe_a2a_backend="none",
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_sm100=True):
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    _view(quantization="nvfp4_online")
                ),
                {"moe_runner_backend": "flashinfer_trtllm"},
            )
            with self.assertRaises(ValueError):  # incompatible explicit backend
                _moe_runner_backend_quant_constraints(
                    _view(quantization="nvfp4_online", moe_runner_backend="triton")
                )
        self.assertEqual(
            _moe_runner_backend_quant_constraints(_view(quantization="mxfp8")),
            {"moe_runner_backend": "flashinfer_trtllm"},
        )
        # gfx950 accepts --moe-runner-backend aiter for MXFP8 only with aiter enabled
        with (
            override_platform(is_hip=True),
            patch(
                "sglang.srt.arg_groups.overrides.is_gfx95_supported",
                return_value=True,
            ),
        ):
            aiter_view = dict(quantization="mxfp8", moe_runner_backend="aiter")
            with envs.SGLANG_USE_AITER.override(True):
                self.assertEqual(
                    _moe_runner_backend_quant_constraints(_view(**aiter_view)), {}
                )
            with envs.SGLANG_USE_AITER.override(False):
                self.assertEqual(
                    _moe_runner_backend_quant_constraints(_view(**aiter_view)),
                    {"moe_runner_backend": "triton"},
                )
        with override_platform(is_sm120=True):
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    _view(quantization="modelopt_fp4")
                ),
                {"moe_runner_backend": "flashinfer_cutlass"},
            )
        self.assertEqual(_moe_runner_backend_quant_constraints(_view()), {})

    def test_gguf_quantization_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _gguf_quantization

        with patch(
            "sglang.srt.hf_transformers.check_gguf_file",
            return_value=True,
        ):
            self.assertEqual(
                _gguf_quantization(
                    ResolvedView(
                        SimpleNamespace(load_format="auto", model_path="x.gguf")
                    )
                ),
                {"quantization": "gguf"},
            )
            self.assertEqual(
                _gguf_quantization(
                    ResolvedView(
                        SimpleNamespace(load_format="safetensors", model_path="x")
                    )
                ),
                {},
            )

    def test_m3_fp8_attn_gemm_resolution(self):
        from sglang.srt.arg_groups.model_overrides.minimax_m3 import (
            _minimax_m3_overrides,
        )
        from sglang.srt.server_args import m3_fp8_attn_gemm_enabled

        def _args(**kw):
            defaults = dict(
                attention_backend="trtllm_mha",
                kv_cache_dtype="fp8_e4m3",
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(is_sm100=True):
            # e4m3 + trtllm_mha + SM100: mode active
            self.assertTrue(m3_fp8_attn_gemm_enabled(_args()))
            # fa4 dense backend: mode inactive (no fp8-q GEMM path)
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(attention_backend="fa4")))
            # bf16 KV: mode inactive
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(kv_cache_dtype="auto")))
            # e5m2: mode inactive (fmha_sm100's variant lookup would silently
            # dispatch the e4m3 kernel)
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args(kv_cache_dtype="fp8_e5m2")))
            # SGLANG_DISABLE_M3_FP8_ATTN_GEMM kill switch wins over an
            # otherwise-active config
            with envs.SGLANG_DISABLE_M3_FP8_ATTN_GEMM.override(True):
                self.assertFalse(m3_fp8_attn_gemm_enabled(_args()))
        with override_platform(is_sm100=False):
            # non-SM100: mode inactive
            self.assertFalse(m3_fp8_attn_gemm_enabled(_args()))

        def _m3_args(**kw):
            defaults = dict(
                quantization=None,
                _quantization_explicitly_unset=True,
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                page_size=None,
                moe_runner_backend="auto",
                kv_cache_dtype="auto",
            )
            defaults.update(kw)
            ns = SimpleNamespace(**defaults)
            return ns

        hf = SimpleNamespace()
        # `hf` carries no `quantization_config`, which is what an unquantized
        # checkpoint looks like -- no stub needed to say so.
        with override_platform(is_hip=False), override_platform(is_sm100=True):
            # fp8_e4m3 KV: SM100 backend default flips to trtllm_mha (the only
            # dense backend with the fp8-q GEMM path); page snaps to 128
            ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e4m3"), hf)
            self.assertEqual(ov["attention_backend"], "trtllm_mha")
            self.assertEqual(ov["page_size"], 128)
            # auto KV: fa4 stays the SM100 default
            ov = _minimax_m3_overrides(_m3_args(), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertEqual(ov["page_size"], 128)
            # e5m2 KV: stays on fa4 + the widening Triton path, and warns
            with self.assertLogs(
                "sglang.srt.arg_groups.model_overrides.minimax_m3", level="WARNING"
            ) as logs:
                ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e5m2"), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertIn("fp8_e5m2", "\n".join(logs.output))
            # explicit backend choice is never overridden
            ov = _minimax_m3_overrides(
                _m3_args(kv_cache_dtype="fp8_e4m3", attention_backend="fa4"), hf
            )
            self.assertNotIn("attention_backend", ov)
            # kill switch also reverts the SM100 backend default to fa4
            with envs.SGLANG_DISABLE_M3_FP8_ATTN_GEMM.override(True):
                ov = _minimax_m3_overrides(_m3_args(kv_cache_dtype="fp8_e4m3"), hf)
            self.assertEqual(ov["attention_backend"], "fa4")
            self.assertEqual(ov["page_size"], 128)

    def test_page_constraint_passes_at_callable_level(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _fa4_page_constraint,
            _intel_xpu_page_constraint,
            _mla_backend_page_constraints,
        )

        def _view(**kw):
            defaults = dict(
                attention_backend=None,
                decode_attention_backend=None,
                prefill_attention_backend=None,
                speculative_draft_attention_backend=None,
                page_size=1,
                # `use_mla_backend` reads the model configuration; a non-MLA
                # one keeps these assertions about the page constraints.
                _model_config=SimpleNamespace(
                    attention_arch=None, hf_config=SimpleNamespace(architectures=[])
                ),
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        # flashmla snaps to 64 (unconditional within the backend match)
        self.assertEqual(
            _mla_backend_page_constraints(_view(attention_backend="flashmla")),
            {"page_size": 64},
        )
        # trtllm_mla with already-valid page: no declaration
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mla", page_size=32)
            ),
            {},
        )
        # chained: flashmla via decode -> 64, then trtllm_mha accepts 64
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(
                    decode_attention_backend="flashmla",
                    prefill_attention_backend="trtllm_mha",
                )
            ),
            {"page_size": 64},
        )
        # trtllm_mha accepts 128 (trtllm-gen dynamic tokens-per-page kernels)
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mha", page_size=128)
            ),
            {},
        )
        # trtllm_mha with an unsupported page still snaps to 64
        self.assertEqual(
            _mla_backend_page_constraints(
                _view(attention_backend="trtllm_mha", page_size=256)
            ),
            {"page_size": 64},
        )
        # no matching backend: nothing declared
        self.assertEqual(_mla_backend_page_constraints(_view()), {})

        with override_platform(is_sm100=True):
            self.assertEqual(
                _fa4_page_constraint(
                    _view(
                        attention_backend="fa4",
                        speculative_eagle_topk=None,
                    )
                ),
                {"page_size": 128},
            )
            self.assertEqual(
                _fa4_page_constraint(
                    _view(
                        attention_backend="fa4",
                        speculative_eagle_topk=2,  # EAGLE topk>1 keeps default
                    )
                ),
                {},
            )

        # page_size 1 is accepted: the flat page table runs the non-paged varlen
        # kernel.
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                )
            ),
            {},
        )
        # an unsupported page still snaps to 128
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    page_size=32,  # non-MLA accepts only 1, 64, 128
                )
            ),
            {"page_size": 128},
        )
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    _model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
                    page_size=16,  # MLA decode accepts 16
                )
            ),
            {},
        )
        # MLA does not inherit MHA's page_size 1: mla_decode has no page_size 1 path.
        self.assertEqual(
            _intel_xpu_page_constraint(
                _view(
                    decode_attention_backend="intel_xpu",
                    _model_config=SimpleNamespace(attention_arch=AttentionArch.MLA),
                    page_size=1,
                )
            ),
            {"page_size": 128},
        )

    def test_monolith_attention_families_at_callable_level(self):
        from sglang.srt.arg_groups.model_overrides.falcon_h1 import (
            _falcon_h1_jet_overrides,
        )
        from sglang.srt.arg_groups.model_overrides.gemma4 import _gemma4_overrides
        from sglang.srt.arg_groups.model_overrides.glm4_moe import _glm4_moe_overrides
        from sglang.srt.arg_groups.model_overrides.granitemoehybrid import (
            _granite_moe_hybrid_overrides,
        )
        from sglang.srt.arg_groups.model_overrides.lfm2 import _lfm2_overrides
        from sglang.srt.arg_groups.model_overrides.llama4 import _llama4_overrides
        from sglang.srt.arg_groups.model_overrides.minicpmv import (
            _minicpm_v4_6_overrides,
        )

        def _args(**kw):
            defaults = dict(
                device="cuda",
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                # keep the (now-absorbed) quant/moe blocks inert so these
                # assertions stay attention-only
                moe_runner_backend="triton",
                quantization=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        with override_platform(is_sm100=True):
            self.assertEqual(
                _llama4_overrides(_args(), None), {"attention_backend": "trtllm_mha"}
            )
            self.assertEqual(_llama4_overrides(_args(device="cpu"), None), {})
            self.assertEqual(
                _llama4_overrides(_args(attention_backend="fa3"), None), {}
            )
            self.assertEqual(
                _gemma4_overrides(_args(), None), {"attention_backend": "trtllm_mha"}
            )
            self.assertEqual(
                _minicpm_v4_6_overrides(_args(), None),
                {"attention_backend": "triton"},
            )
            self.assertEqual(
                _falcon_h1_jet_overrides(_args(), None),
                {"attention_backend": "triton"},
            )
            self.assertEqual(
                _granite_moe_hybrid_overrides(
                    _args(), SimpleNamespace(layer_types=["mamba", "attention"])
                ),
                {"attention_backend": "flashinfer"},
            )
            self.assertEqual(
                _granite_moe_hybrid_overrides(
                    _args(), SimpleNamespace(layer_types=["attention"])
                ),
                {},
            )
            self.assertEqual(
                _lfm2_overrides(_args(), None), {"attention_backend": "flashinfer"}
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_minicpm_v4_6_overrides(_args(), None), {})
            with override_platform(is_sm90=True):
                self.assertEqual(
                    _llama4_overrides(_args(), None), {"attention_backend": "fa3"}
                )
            self.assertEqual(
                _gemma4_overrides(_args(), None), {"attention_backend": "triton"}
            )
        # Glm4Moe: unconditional tf32 declaration + (sm100) quant/moe absorption
        with override_platform(is_sm100=False):
            self.assertEqual(
                _glm4_moe_overrides(None, None), {"enable_tf32_matmul": True}
            )
        with override_platform(is_sm100=True):
            self.assertEqual(
                _glm4_moe_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        moe_a2a_backend="none",
                        moe_runner_backend="auto",
                    ),
                    SimpleNamespace(
                        quantization_config={"quant_method": "modelopt_fp4"}
                    ),
                ),
                {
                    "quantization": "modelopt_fp4",
                    "moe_runner_backend": "flashinfer_trtllm",
                    "enable_tf32_matmul": True,
                },
            )

    def test_gemma4_uses_oot_platform_attention_backend(self):
        from sglang.srt.arg_groups.model_overrides.gemma4 import (
            _gemma4_overrides,
            gemma4_attention_backends,
        )

        def _args(**kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                moe_runner_backend="triton",
                quantization=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        platform = Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_default_attention_backend.return_value = "custom_attention"

        with patch.object(gemma4_module, "current_platform", platform):
            self.assertEqual(
                _gemma4_overrides(_args(), None),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(_args(attention_backend="triton"), None), {}
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(prefill_attention_backend="custom_attention"), None
                ),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(decode_attention_backend="custom_attention"), None
                ),
                {"attention_backend": "custom_attention"},
            )
            self.assertEqual(
                _gemma4_overrides(
                    _args(),
                    SimpleNamespace(architectures=["DiffusionGemmaForBlockDiffusion"]),
                ),
                {"attention_backend": "triton"},
            )
            self.assertIn("custom_attention", gemma4_attention_backends())
            self.assertIn("fa4", gemma4_attention_backends())

    def test_gemma4_explicit_builtin_backend_does_not_require_oot_default(self):
        from sglang.srt.arg_groups.model_overrides.gemma4 import (
            _gemma4_overrides,
            gemma4_attention_backends,
        )

        args = SimpleNamespace(
            attention_backend="triton",
            prefill_attention_backend=None,
            decode_attention_backend=None,
            moe_runner_backend="triton",
            quantization=None,
        )
        split_args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend="triton",
            decode_attention_backend="triton",
            moe_runner_backend="triton",
            quantization=None,
        )
        platform = Mock(spec=SRTPlatform)
        platform.is_out_of_tree.return_value = True
        platform.get_default_attention_backend.side_effect = NotImplementedError

        with patch.object(gemma4_module, "current_platform", platform):
            self.assertEqual(_gemma4_overrides(args, None), {})
            self.assertEqual(_gemma4_overrides(split_args, None), {})
            platform.get_default_attention_backend.assert_not_called()
            self.assertIn("triton", gemma4_attention_backends())
            platform.get_default_attention_backend.assert_called_once()

    def test_deepseek_moe_quant_slot_pass(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_moe_quant_resolution

        def _view(arch="DeepseekV32ForCausalLM", quant_cfg=None, **kw):
            defaults = dict(
                quantization=None,
                _quantization_explicitly_unset=False,
                moe_a2a_backend="none",
                moe_runner_backend="auto",
                _model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(
                        architectures=[arch], quantization_config=quant_cfg
                    )
                ),
            )
            defaults.update(kw)
            return ResolvedView(SimpleNamespace(**defaults))

        with override_platform(is_sm100=True):
            with patch.object(
                overrides_module, "get_quantization_config", return_value="fp8"
            ):
                # config-declared quant: detected + moe runner
                self.assertEqual(
                    _deepseek_moe_quant_resolution(_view()),
                    {
                        "quantization": "fp8",
                        "moe_runner_backend": "flashinfer_trtllm",
                    },
                )
            # non-deepseek arch guard (end-state list execution safety)
            self.assertEqual(
                _deepseek_moe_quant_resolution(_view(arch="LlamaForCausalLM")), {}
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_deepseek_moe_quant_resolution(_view()), {})

    def test_data_parallelism_and_a2a_passes(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _a2a_ep_size,
            _data_parallelism_defaults,
        )

        self.assertEqual(
            _data_parallelism_defaults(
                ResolvedView(
                    SimpleNamespace(dp_size=1, attn_dp_size=1, ep_join_mode=None)
                )
            ),
            {"enable_dp_lm_head": False},
        )
        for dp_size, attn_dp_size in ((2, 1), (1, 2)):
            with self.subTest(dp_size=dp_size, attn_dp_size=attn_dp_size):
                self.assertEqual(
                    _data_parallelism_defaults(
                        ResolvedView(
                            SimpleNamespace(
                                dp_size=dp_size,
                                attn_dp_size=attn_dp_size,
                                ep_join_mode=None,
                            )
                        )
                    ),
                    {},
                )

        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(moe_a2a_backend="deepep", ep_size=1, tp_size=8)
                )
            ),
            {"ep_size": 8},
        )
        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(
                        moe_a2a_backend="none",
                        speculative_moe_a2a_backend=None,
                        ep_size=1,
                        tp_size=8,
                    )
                )
            ),
            {},
        )
        self.assertEqual(
            _a2a_ep_size(
                ResolvedView(
                    SimpleNamespace(
                        moe_a2a_backend="none",
                        speculative_moe_a2a_backend="ascend_ops",
                        ep_size=1,
                        tp_size=8,
                    )
                )
            ),
            {},
        )

    def test_deepseek_family_order_safe_declarations(self):
        from sglang.srt.arg_groups.model_overrides.deepseek_v2 import (
            _deepseek_family_overrides,
        )

        def _args(**kw):
            defaults = dict(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                enable_prefill_cp=False,
                dcp_size=1,
                attn_cp_size=1,
                moe_dense_tp_size=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        # DSA path on CUDA: dsa fill + page 64
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
        ):
            with override_platform(is_npu=False):
                with override_platform(is_xpu=False):
                    with override_platform(is_hip=False):
                        self.assertEqual(
                            _deepseek_family_overrides(_args(), None),
                            {"attention_backend": "dsa", "page_size": 64},
                        )
                        for arch in ("HYV4ForCausalLM", "HYV4ForCausalLMNextN"):
                            hf_config = SimpleNamespace(architectures=[arch])
                            with self.subTest(arch=arch, prefill_cp=True):
                                with self.assertRaisesRegex(
                                    ValueError, "--enable-prefill-cp.*HYV4"
                                ):
                                    _deepseek_family_overrides(
                                        _args(enable_prefill_cp=True), hf_config
                                    )
                            with self.subTest(arch=arch, dcp_size=2):
                                with self.assertRaisesRegex(
                                    ValueError, "--dcp-size > 1.*HYV4"
                                ):
                                    _deepseek_family_overrides(
                                        _args(dcp_size=2), hf_config
                                    )
                    # HIP without the preshuffle path: page 1
                    with override_platform(is_hip=True):
                        with patch(
                            "sglang.srt.layers.attention.dsa.utils.aiter_can_use_preshuffle_paged_mqa",
                            return_value=False,
                        ):
                            self.assertEqual(
                                _deepseek_family_overrides(_args(), None),
                                {"attention_backend": "dsa", "page_size": 1},
                            )
        # DSA CP (zigzag): the coupled parallel-field declaration
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True
        ):
            with override_platform(is_npu=False):
                with override_platform(is_xpu=False):
                    with override_platform(is_hip=False):
                        result = _deepseek_family_overrides(
                            _args(
                                enable_prefill_cp=True,
                                cp_strategy="zigzag",
                                tp_size=8,
                                dp_size=1,
                                attn_dp_size=1,
                                ep_size=1,
                                moe_a2a_backend="none",
                                kv_cache_dtype="auto",
                            ),
                            None,
                        )
                        self.assertEqual(
                            result,
                            {
                                "attention_backend": "dsa",
                                "page_size": 64,
                                "moe_dense_tp_size": 1,
                                "moe_a2a_backend": "deepep",
                                "ep_size": 8,
                                "attn_cp_size": 8,
                            },
                        )
                        # Interleave keeps attention DP and the configured dense TP.
                        for attn_dp_size, dense_tp_size, cp_size, expected_cp in (
                            (1, None, 1, 8),
                            (2, 8, 1, 4),
                            (2, 1, 1, 4),
                            # An explicit CP2 leaves two attention-TP ranks
                            # within each DP group; it must not become CP4.
                            (2, 8, 2, 2),
                        ):
                            result = _deepseek_family_overrides(
                                _args(
                                    enable_prefill_cp=True,
                                    cp_strategy="interleave",
                                    tp_size=8,
                                    dp_size=1,
                                    attn_dp_size=attn_dp_size,
                                    attn_cp_size=cp_size,
                                    moe_dense_tp_size=dense_tp_size,
                                    ep_size=1,
                                    moe_a2a_backend="none",
                                    kv_cache_dtype="auto",
                                ),
                                None,
                            )
                            self.assertEqual(result["attn_cp_size"], expected_cp)
                            self.assertNotIn("moe_dense_tp_size", result)
                            self.assertNotIn("ep_size", result)
                            self.assertNotIn("moe_a2a_backend", result)
                        # --dp-size N no longer means attention DP here.
                        with self.assertRaisesRegex(ValueError, "use --attn-dp-size 2"):
                            _deepseek_family_overrides(
                                _args(
                                    enable_prefill_cp=True,
                                    cp_strategy="interleave",
                                    tp_size=8,
                                    dp_size=2,
                                    attn_dp_size=1,
                                ),
                                None,
                            )

        # MLA path on sm100: trtllm_mla fill (all three backends unset)
        with patch(
            "sglang.srt.configs.model_config.is_deepseek_dsa", return_value=False
        ):
            with override_platform(is_sm100=True):
                self.assertEqual(
                    _deepseek_family_overrides(_args(), None),
                    {"attention_backend": "trtllm_mla"},
                )
                self.assertEqual(
                    _deepseek_family_overrides(
                        _args(decode_attention_backend="fa3"), None
                    ),
                    {},
                )
            with override_platform(is_sm100=False):
                self.assertEqual(_deepseek_family_overrides(_args(), None), {})

    def test_qwen3_moe_family_quant_absorption(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        with override_platform(is_sm100=True):
            self.assertEqual(
                _qwen3_moe_family_overrides(
                    SimpleNamespace(
                        quantization=None,
                        _quantization_explicitly_unset=False,
                        moe_a2a_backend="none",
                        moe_runner_backend="auto",
                    ),
                    _hf("fp8", architectures=["Qwen3MoeForCausalLM"]),
                ),
                {
                    "quantization": "fp8",
                    "moe_runner_backend": "flashinfer_trtllm",
                },
            )
        with override_platform(is_sm100=False):
            self.assertEqual(_qwen3_moe_family_overrides(None, None), {})

    def test_qwen3_moe_family_covers_text_only_qwen3_5(self):
        """Text-only Qwen3.5 checkpoints (Qwen3.8-2.4T-A95B ships as
        Qwen3_5MoeForCausalLM) take the family's SM100 MoE runner rule, as their
        multimodal siblings do. Under auto, ModelOpt NVFP4 MoE weights were
        otherwise prepared for another runner than the kernel takes (#48108)."""
        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
        for arch in ("Qwen3_5MoeForCausalLM", "Qwen3_5ForCausalLM"):
            hf_config = SimpleNamespace(
                architectures=[arch],
                quantization_config={
                    "quant_algo": "MIXED_PRECISION",
                    "quantized_layers": {
                        "model.layers.0.mlp.experts": {"quant_algo": "NVFP4"}
                    },
                },
            )
            with self.subTest(arch=arch), override_platform(is_sm100=True):
                self.assertEqual(
                    collect_model_override_declarations(arch, args, hf_config),
                    [
                        (
                            "_qwen3_moe_family_overrides",
                            {"moe_runner_backend": "flashinfer_trtllm"},
                        )
                    ],
                )

    def test_qwen3_moe_family_mixed_precision_moe_runner(self):
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        def _mixed(expert_algo):
            return SimpleNamespace(
                architectures=["Qwen4ExpForConditionalGeneration"],
                quantization_config={
                    "quant_method": "modelopt_mixed",
                    "quantized_layers": {
                        "model.language_model.layers.0.mlp.experts": {
                            "quant_algo": expert_algo
                        }
                    },
                },
            )

        args = SimpleNamespace(
            quantization="modelopt_mixed",
            _quantization_explicitly_unset=False,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        )
        with override_platform(is_sm100=True):
            # W4A4 experts take trtllm-gen like modelopt_fp4; W4A16 has no
            # trtllm-gen kernel and goes to marlin.
            self.assertEqual(
                _qwen3_moe_family_overrides(args, _mixed("NVFP4")),
                {"moe_runner_backend": "flashinfer_trtllm"},
            )
            self.assertEqual(
                _qwen3_moe_family_overrides(args, _mixed("W4A16_NVFP4")),
                {"moe_runner_backend": "marlin"},
            )

    def test_qwen3_moe_family_w4a16_explicit_runner(self):
        """Keep opted-in CuTe DSL v2 W4A16 accepted and auto routed to Marlin."""
        from sglang.srt.arg_groups.model_overrides.qwen3_moe import (
            _qwen3_moe_family_overrides,
        )

        hf_config = SimpleNamespace(
            architectures=["Qwen4ExpForConditionalGeneration"],
            quantization_config={
                "quant_method": "modelopt_mixed",
                "quantized_layers": {
                    "model.language_model.layers.0.mlp.experts": {
                        "quant_algo": "W4A16_NVFP4"
                    }
                },
            },
        )
        cases = [
            ("auto", "none", False, {"moe_runner_backend": "marlin"}),
            ("auto", "none", True, {"moe_runner_backend": "marlin"}),
            ("marlin", "none", False, {}),
            ("marlin", "none", True, {}),
            ("flashinfer_cutedsl", "none", True, {}),
            ("flashinfer_cutedsl", "flashinfer_nvlink_one_sided", True, {}),
            ("flashinfer_cutedsl", "none", False, None),
            ("flashinfer_cutedsl", "flashinfer_nvlink_one_sided", False, None),
            ("flashinfer_cutedsl", "deepep", True, None),
            ("flashinfer_cutlass", "none", True, None),
            ("flashinfer_trtllm", "none", True, None),
        ]
        for runner, a2a, w4a16_enabled, expected in cases:
            with (
                self.subTest(runner=runner, a2a=a2a, w4a16=w4a16_enabled),
                override_platform(is_sm100=True),
                envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16.override(w4a16_enabled),
            ):
                args = SimpleNamespace(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    moe_a2a_backend=a2a,
                    moe_runner_backend=runner,
                )
                if expected is None:
                    with self.assertRaisesRegex(ValueError, "W4A16_NVFP4"):
                        _qwen3_moe_family_overrides(args, hf_config)
                else:
                    self.assertEqual(
                        _qwen3_moe_family_overrides(args, hf_config),
                        {"quantization": "modelopt_mixed", **expected},
                    )

    def test_step3p_declarations_at_callable_level(self):
        from sglang.srt.arg_groups.overrides import _step3p_overrides

        def _args(**kw):
            defaults = dict(
                speculative_algorithm=None,
                enable_hierarchical_cache=False,
                attention_backend="triton",
                prefill_attention_backend=None,
                decode_attention_backend=None,
            )
            defaults.update(kw)
            return SimpleNamespace(**defaults)

        self.assertEqual(
            _step3p_overrides(_args(speculative_algorithm="EAGLE"), None),
            {"enable_multi_layer_eagle": True},
        )
        self.assertEqual(
            _step3p_overrides(_args(enable_hierarchical_cache=True), None),
            {"swa_full_tokens_ratio": 1.0, "disable_hybrid_swa_memory": True},
        )
        self.assertEqual(_step3p_overrides(_args(), None), {})


class TestDeclarationValidation(CustomTestCase):
    def test_declarations_never_mutate_server_args(self):
        args = _FakeArgs()
        declarations = [("src", {"resolved_by_model": "dsv4", "also_resolved": 7})]
        validate_declarations(args, declarations)
        # validation is a pure whitelist check: the fields stay untouched
        self.assertEqual(args.resolved_by_model, _FakeArgs.resolved_by_model)
        self.assertEqual(args.also_resolved, _FakeArgs.also_resolved)

    def test_validation_rejects_unknown_fields(self):
        args = _FakeArgs()
        with self.assertRaises(ValueError):
            validate_declarations(args, [("src", {"nope": 1})])


class TestQwen3VLHopperServingOverrides(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(envs.SGLANG_VLM_CACHE_SIZE_MB.clear)
        self.addCleanup(envs.SGLANG_MM_FEATURE_CACHE_MB.clear)
        envs.SGLANG_VLM_CACHE_SIZE_MB.clear()
        envs.SGLANG_MM_FEATURE_CACHE_MB.clear()

    @staticmethod
    def _args(**overrides):
        from sglang.srt.server_args import ServerArgs

        values = {
            "mm_preprocess_cache_size_mb": None,
            "mm_feature_transport": None,
            "max_running_requests": 400,
            "radix_eviction_policy": "lru",
            "prefill_decode_interval": None,
            "attention_backend": None,
            "decode_attention_backend": None,
        }
        values.update(overrides)
        return ServerArgs(model_path="dummy", **values)

    @patch.object(
        qwen3_vl_module,
        "large_hopper_qwen3_vl_model_type",
        return_value="qwen3_vl",
    )
    def test_profiled_defaults_are_valid_model_overrides(self, _mock_model_type):
        server_args = self._args()
        updates = qwen3_vl_module._qwen3vl_hopper_serving_overrides(server_args, None)

        self.assertEqual(
            updates,
            {
                "mm_preprocess_cache_size_mb": 0,
                "mm_feature_transport": "cuda_ipc",
                "radix_eviction_policy": "priority",
                "prefill_decode_interval": 22,
                "decode_attention_backend": "flashinfer",
            },
        )
        validate_declarations(
            server_args,
            [("_qwen3vl_hopper_serving_overrides", updates)],
        )
        self.assertEqual(envs.SGLANG_VLM_CACHE_SIZE_MB.get(), 0)
        self.assertEqual(envs.SGLANG_MM_FEATURE_CACHE_MB.get(), 3 * 1024)


def _sm100_head_dim_model_config(head_dim, v_head_dim=None, *, swa_head_dim=None):
    v_head_dim = head_dim if v_head_dim is None else v_head_dim
    swa_head_dim = head_dim if swa_head_dim is None else swa_head_dim
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        swa_head_dim=swa_head_dim,
        swa_v_head_dim=swa_head_dim,
        has_asymmetric_kv=head_dim != v_head_dim,
        has_attention_sinks=False,
    )


class TestSm100DefaultAttnBackendHeadDims(CustomTestCase):
    """SM100 default MHA backend leaves trtllm_mha when trtllm-gen has no kernel for the head dims."""

    def _default(self, model_config):
        server_args = SimpleNamespace(
            speculative_algorithm=None, speculative_eagle_topk=None
        )
        with override_platform(
            is_sail=False,
            is_hopper_with_cuda_12_3=False,
            is_sm100=True,
            is_hip=False,
            has_flashinfer=True,
        ):
            return base_module.get_default_attn_backend(
                server_args, use_mla_backend=False, model_config=model_config
            )

    def test_trtllm_gen_head_dims_keep_trtllm_mha(self):
        for head_dim in (64, 128, 256, 512):
            with self.subTest(head_dim=head_dim):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "trtllm_mha"
                )

    def test_other_head_dims_fall_back_to_fa4(self):
        cases = {
            "32 (bge-small, MiniLM)": 32,
            "80 (Phi-2; trtllm-gen has context but no decode kernels)": 80,
            "96 (Phi-3-mini)": 96,
            "112": 112,
        }
        for label, head_dim in cases.items():
            with self.subTest(label):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "fa4"
                )

    def test_head_dims_neither_serves_fall_back_to_triton(self):
        # fa4 on SM100 takes 8..128 in steps of 8 (plus 192/128 and 256/256).
        cases = {"above 128": 160, "not a multiple of 8": 76}
        for label, head_dim in cases.items():
            with self.subTest(label):
                self.assertEqual(
                    self._default(_sm100_head_dim_model_config(head_dim)), "triton"
                )

    def test_swa_layer_head_dims_are_checked_and_logged(self):
        with self.assertLogs(base_module.logger.name, level="INFO") as logs:
            backend = self._default(_sm100_head_dim_model_config(128, swa_head_dim=96))
        self.assertEqual(backend, "fa4")
        self.assertIn("(96, 96); using fa4", "\n".join(logs.output))

    def test_asymmetric_kv_still_uses_fa4(self):
        self.assertEqual(self._default(_sm100_head_dim_model_config(192, 128)), "fa4")


class TestNemotron35RerankerPlatformOverride(CustomTestCase):
    def test_rocm_guard_is_registered_and_scoped_to_the_supported_layout(self):
        """Reject ROCm instead of silently returning causal reranker scores."""
        from transformers import Mistral3Config

        config = Mistral3Config(
            architectures=["Mistral3ForSequenceClassification"],
            text_config={
                "model_type": "ministral3",
                "is_causal": False,
                "pooling": "avg",
            },
            vision_config={"model_type": "pixtral"},
            is_causal=False,
            pooling="avg",
            num_labels=1,
        )
        args = SimpleNamespace()
        architecture = "Mistral3ForSequenceClassification"
        with override_platform(is_cuda=True, is_hip=False):
            self.assertEqual(
                collect_model_override_declarations(architecture, args, config), []
            )
        with override_platform(is_cuda=False, is_hip=True):
            with self.assertRaisesRegex(ValueError, "not supported on ROCm"):
                collect_model_override_declarations(architecture, args, config)
            config.pooling = "last"
            self.assertEqual(
                collect_model_override_declarations(architecture, args, config), []
            )


class TestBeamMoeRunnerDefaults(CustomTestCase):
    @staticmethod
    def _overrides(
        *,
        moe_runner_backend="auto",
        moe_a2a_backend="none",
        kv_cache_dtype="auto",
        enable_deterministic_inference=False,
        rl_on_policy_target=None,
        **platform,
    ):
        args = SimpleNamespace(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            kv_cache_dtype=kv_cache_dtype,
            enable_deterministic_inference=enable_deterministic_inference,
            rl_on_policy_target=rl_on_policy_target,
            quantization=None,
            moe_runner_backend=moe_runner_backend,
            moe_a2a_backend=moe_a2a_backend,
        )
        hf_config = SimpleNamespace(
            quantization_config={"quant_method": "modelopt", "quant_algo": "NVFP4"}
        )
        facts = {"is_sm90": False, "is_sm100": False, "is_sm120": False}
        facts.update(platform)
        with override_platform(**facts):
            return beam_module._beam_overrides(args, hf_config)

    def test_nvfp4_runner_follows_the_architecture(self):
        from sglang.srt.models.beam import get_beam_supported_moe_runners

        for platform, runner in (
            ({"is_sm100": True}, "flashinfer_trtllm"),
            ({"is_sm120": True}, "flashinfer_cutlass"),
        ):
            with self.subTest(platform=platform):
                overrides = self._overrides(**platform)
                self.assertEqual(overrides["moe_runner_backend"], runner)
                self.assertEqual(overrides["attention_backend"], "trtllm_mha")
                with override_platform(is_sm120=platform.get("is_sm120", False)):
                    self.assertIn(runner, get_beam_supported_moe_runners("nvfp4"))

    def test_nvfp4_runner_is_left_alone_elsewhere_or_when_explicit(self):
        self.assertNotIn("moe_runner_backend", self._overrides(is_sm90=True))
        self.assertNotIn(
            "moe_runner_backend",
            self._overrides(is_sm120=True, moe_runner_backend="triton"),
        )
        self.assertNotIn(
            "moe_runner_backend",
            self._overrides(is_sm100=True, moe_a2a_backend="flashinfer_megamoe"),
        )

    def test_sm120_fp8_kv_cache_prefills_on_flashinfer(self):
        overrides = self._overrides(is_sm120=True, kv_cache_dtype="fp8_e4m3")
        self.assertNotIn("attention_backend", overrides)
        self.assertEqual(overrides["prefill_attention_backend"], "flashinfer")
        self.assertEqual(overrides["decode_attention_backend"], "trtllm_mha")
        # Only SM120's FMHA-v2 prefill rejects an FP8 KV cache.
        overrides = self._overrides(is_sm100=True, kv_cache_dtype="fp8_e4m3")
        self.assertEqual(overrides["attention_backend"], "trtllm_mha")

    def test_deterministic_inference_leaves_attention_to_its_resolver(self):
        # --rl-on-policy-target enables deterministic inference after model
        # overrides run, so Beam must treat it the same way.
        for platform in ({"is_sm90": True}, {"is_sm100": True}, {"is_sm120": True}):
            for flag in (
                {"enable_deterministic_inference": True},
                {"rl_on_policy_target": "fsdp"},
            ):
                with self.subTest(platform=platform, flag=flag):
                    overrides = self._overrides(
                        kv_cache_dtype="fp8_e4m3", **flag, **platform
                    )
                    for field in (
                        "attention_backend",
                        "prefill_attention_backend",
                        "decode_attention_backend",
                    ):
                        self.assertNotIn(field, overrides)

    def test_sm120_nvfp4_kv_cache_points_to_fp8(self):
        with self.assertRaisesRegex(ValueError, "--kv-cache-dtype fp8_e4m3"):
            self._overrides(is_sm120=True, kv_cache_dtype="nvfp4")
        # SM100 reads an NVFP4 KV cache natively in trtllm_mha.
        overrides = self._overrides(is_sm100=True, kv_cache_dtype="nvfp4")
        self.assertEqual(overrides["attention_backend"], "trtllm_mha")


if __name__ == "__main__":
    unittest.main()

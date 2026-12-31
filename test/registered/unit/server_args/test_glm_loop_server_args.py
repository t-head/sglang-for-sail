"""Unit tests for srt/arg_groups/glm_loop_hook: LoopLM deployment validation."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.glm_loop_hook import (
    apply_glm_loop_autotune_skips,
    validate_glm_loop_server_args,
)
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.arg_groups.platform_hook import handle_ppu_backends
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_hf_config(**overrides):
    text_config = SimpleNamespace(
        loop_prelude_layers=26,
        loop_layers=28,
        loop_cycles=2,
        loop_coda_layers=24,
        loop_swa_window=128,
        index_topk=2048,
        num_attention_heads=64,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
    )
    for key, value in overrides.items():
        setattr(text_config, key, value)
    return SimpleNamespace(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        index_topk=2048,
        text_config=text_config,
    )


def make_server_args(**overrides):
    args = SimpleNamespace(
        encoder_only=False,
        tp_size=8,
        attn_dp_size=8,
        page_size=64,
        pp_size=1,
        enable_two_batch_overlap=False,
        enable_prefill_cp=False,
        attn_cp_size=1,
        cp_strategy=None,
        cp_kv_layout=None,
        enable_dsa_cache_layer_split=False,
        enable_kv_cache_sharding=False,
        dcp_size=1,
        enable_eplb=False,
        enable_eplb_async=False,
        load_format="auto",
        init_expert_location="trivial",
        cpu_offload_gb=0,
        enable_flashinfer_allreduce_fusion=False,
        enable_aiter_allreduce_fusion=False,
        attention_backend="dsa",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        dsa_prefill_backend="flashmla_sparse",
        dsa_decode_backend="flashmla_sparse",
        kv_cache_dtype="bfloat16",
        speculative_eagle_topk=1,
        swa_full_tokens_ratio=None,
        disable_hybrid_swa_memory=False,
        disaggregation_mode="null",
        enable_unified_memory=False,
        enable_hierarchical_cache=False,
        enable_hisparse=False,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def resolve_and_validate(args, hf_config):
    """Stash the model declarations, then validate, in model_hook's order."""
    with override_platform(is_npu=False, is_xpu=False, is_hip=False):
        args._resolved_overrides = collect_model_override_declarations(
            "GlmLoopForConditionalGeneration", args, hf_config
        )
    validate_glm_loop_server_args(args, hf_config)
    return {
        key: value
        for _, fields in args._resolved_overrides
        for key, value in fields.items()
    }


class TestGlmLoopServerArgs(CustomTestCase):
    def test_repeated_cycles_require_owner_aware_loading(self):
        for fmt in (
            "presharded",
            "sharded_state",
            "gguf",
            "remote",
            "remote_instance",
            "layered",
            "ipc_cache",
        ):
            with self.subTest(fmt=fmt):
                args = make_server_args(load_format=fmt)
                with self.assertRaisesRegex(ValueError, "--load-format"):
                    validate_glm_loop_server_args(args, make_hf_config())
                validate_glm_loop_server_args(args, make_hf_config(loop_cycles=1))
        for fmt in (
            "auto",
            "pt",
            "safetensors",
            "fastsafetensors",
            "instanttensor",
            "npcache",
            "mistral",
        ):
            with self.subTest(fmt=fmt):
                validate_glm_loop_server_args(
                    make_server_args(load_format=fmt), make_hf_config()
                )

    def test_sm89_glm_loop_platform_defaults_keep_bf16_flashmla_kv_opt_in(self):
        for decode_backend in (None, "flashmla_kv"):
            with self.subTest(decode_backend=decode_backend):
                hf_config = make_hf_config()
                args = make_server_args(
                    dsa_prefill_backend=None,
                    dsa_decode_backend=decode_backend,
                    disable_custom_all_reduce=True,
                    chunked_prefill_size=None,
                    _model_config=SimpleNamespace(hf_config=hf_config),
                )
                with (
                    override_platform(is_sail=True, device_sm=89),
                    patch.dict(os.environ),
                ):
                    handle_ppu_backends(args)
                    self.assertEqual(
                        resolution_result(args, "dsa_decode_backend"),
                        decode_backend,
                    )
                    resolved = resolve_and_validate(args, hf_config)
                self.assertEqual(resolved["dsa_prefill_backend"], "flashmla_sparse")
                if decode_backend is None:
                    self.assertEqual(resolved["dsa_decode_backend"], "flashmla_sparse")

    def test_sm89_flashmla_kv_accepts_bf16_h64(self):
        with override_platform(is_sail=True, device_sm=89):
            args = make_server_args(dsa_decode_backend="flashmla_kv")
            validate_glm_loop_server_args(args, make_hf_config())
            for overrides in (
                dict(attn_dp_size=4),
                dict(page_size=32),
                dict(enable_hisparse=True),
            ):
                with (
                    self.subTest(**overrides),
                    self.assertRaisesRegex(ValueError, "BF16 dual-cache flashmla_kv"),
                ):
                    args = make_server_args(
                        dsa_decode_backend="flashmla_kv", **overrides
                    )
                    validate_glm_loop_server_args(args, make_hf_config())
            hf_config = make_hf_config()
            hf_config.index_kpool = 2
            with self.assertRaisesRegex(ValueError, "unpooled DSA index"):
                validate_glm_loop_server_args(
                    make_server_args(dsa_decode_backend="flashmla_kv"), hf_config
                )

        with override_platform(is_sail=True, device_sm=80):
            with self.assertRaisesRegex(ValueError, "SAIL SM89"):
                validate_glm_loop_server_args(
                    make_server_args(dsa_decode_backend="flashmla_kv"),
                    make_hf_config(),
                )

    def test_dsa_defaults_reach_the_new_architecture(self):
        args = make_server_args(
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            dcp_size=1,
        )
        with override_platform(is_npu=False, is_xpu=False, is_hip=False):
            declarations = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
        resolved = {
            key: value for _, fields in declarations for key, value in fields.items()
        }
        self.assertEqual(resolved["attention_backend"], "dsa")
        self.assertEqual(resolved["page_size"], 64)

    def test_default_launch_resolves_onto_the_dual_bank_route(self):
        """A launch without DSA flags used to pass validation and then fail at
        the first later-cycle forward: the generic Blackwell defaults are an
        fp8 KV cache and the trtllm decode kernel."""
        resolved = resolve_and_validate(
            make_server_args(
                attention_backend=None,
                prefill_attention_backend=None,
                decode_attention_backend=None,
                kv_cache_dtype="auto",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "flashmla_sparse")
        self.assertEqual(resolved["dsa_decode_backend"], "flashmla_sparse")
        self.assertEqual(resolved["kv_cache_dtype"], "bfloat16")

    def test_fp8_kv_cache_defaults_onto_trtllm(self):
        """The two phases of an fp8 launch must read one row layout, so its
        backends default together onto trtllm."""
        resolved = resolve_and_validate(
            make_server_args(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=None,
                dsa_decode_backend=None,
            ),
            make_hf_config(),
        )
        self.assertEqual(resolved["dsa_prefill_backend"], "trtllm")
        self.assertEqual(resolved["dsa_decode_backend"], "trtllm")
        # An explicit choice is never replaced, so an unsupported pair is rejected.
        with self.assertRaises(ValueError):
            resolve_and_validate(
                make_server_args(kv_cache_dtype="fp8_e4m3", dsa_decode_backend=None),
                make_hf_config(),
            )

    def test_recommended_deployment_is_accepted(self):
        validate_glm_loop_server_args(make_server_args(), make_hf_config())
        for overrides in (
            dict(kv_cache_dtype="bf16"),
            dict(dsa_prefill_backend="trtllm", dsa_decode_backend="trtllm"),
            dict(dsa_decode_backend="trtllm"),
            dict(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend="trtllm",
                dsa_decode_backend="trtllm",
            ),
            dict(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend="prims_ts",
                dsa_decode_backend="trtllm",
            ),
            # flashmla_sparse for both phases: the packed rows it dequantizes
            dict(kv_cache_dtype="fp8_e4m3"),
            # flashmla_kv decodes those packed rows in place
            dict(kv_cache_dtype="fp8_e4m3", dsa_decode_backend="flashmla_kv"),
        ):
            with self.subTest(**overrides):
                validate_glm_loop_server_args(
                    make_server_args(**overrides), make_hf_config()
                )

    def test_encoder_only_server_skips_the_language_model_checks(self):
        """An EPD encoder runs the vision tower alone, so nothing about the
        loop region or its attention backends applies to it."""
        args = make_server_args(
            encoder_only=True,
            kv_cache_dtype="auto",
            dsa_prefill_backend=None,
            dsa_decode_backend=None,
            enable_eplb=True,
        )
        resolved = resolve_and_validate(args, make_hf_config())
        self.assertNotIn("kv_cache_dtype", resolved)

    def test_unrelated_model_is_untouched(self):
        """The hook must be inert for every other architecture."""
        other = SimpleNamespace(
            model_type="glm_moe_dsa",
            architectures=["GlmMoeDsaForCausalLM"],
        )
        validate_glm_loop_server_args(make_server_args(pp_size=4), other)

    def test_both_phase_overrides_take_priority(self):
        validate_glm_loop_server_args(
            make_server_args(
                attention_backend="fa3",
                prefill_attention_backend="dsa",
                decode_attention_backend="dsa",
            ),
            make_hf_config(),
        )

    def test_rejected_deployments(self):
        for overrides in (
            dict(pp_size=2),
            dict(enable_two_batch_overlap=True),
            dict(attn_cp_size=8),
            dict(enable_prefill_cp=True, attn_cp_size=8, cp_strategy="zigzag"),
            dict(dcp_size=2),
            dict(cpu_offload_gb=16),
            dict(enable_aiter_allreduce_fusion=True),
            dict(attention_backend="fa3"),
            dict(prefill_attention_backend="fa3"),
            dict(decode_attention_backend="fa3"),
            dict(enable_eplb=True, enable_eplb_async=True),
            dict(load_format="dummy"),
            dict(dsa_prefill_backend="flashmla_kv"),
            dict(kv_cache_dtype="fp8_e4m3", dsa_decode_backend="trtllm"),
            dict(kv_cache_dtype="fp8_e4m3", dsa_prefill_backend="prims_ts"),
            dict(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend="trtllm",
                dsa_decode_backend="flashmla_kv",
            ),
            dict(kv_cache_dtype="fp8_e4m3", enable_hisparse=True),
            dict(kv_cache_dtype="fp8_e4m3", disaggregation_mode="prefill"),
            dict(
                kv_cache_dtype="fp8_e4m3",
                enable_prefill_cp=True,
                attn_cp_size=8,
                cp_strategy="interleave",
            ),
            dict(speculative_eagle_topk=2),
        ):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    validate_glm_loop_server_args(
                        make_server_args(**overrides), make_hf_config()
                    )

    def test_prefill_cp_runs_interleave_over_whole_kv_layers(self):
        """Interleave prefill CP shards the query rows and stores every layer
        whole on each rank, which the dual-bank read needs; a layout that keeps
        a layer or a page range on another rank is rejected at launch rather
        than read from a missing bank. The window sub-pool is whole on each
        rank too, so it runs under CP with the same rejections."""
        cp = dict(enable_prefill_cp=True, attn_cp_size=8, cp_strategy="interleave")
        validate_glm_loop_server_args(make_server_args(**cp), make_hf_config())
        for overrides in (
            dict(enable_dsa_cache_layer_split=True),
            dict(enable_kv_cache_sharding=True),
            dict(cp_kv_layout="sharded"),
        ):
            with self.subTest(**overrides):
                with self.assertRaises(ValueError):
                    validate_glm_loop_server_args(
                        make_server_args(**cp, **overrides), make_hf_config()
                    )

    def test_single_cycle_skips_the_dual_bank_requirements(self):
        """Without a repeat there is no second bank, so the sparse-kernel and
        bf16-KV constraints do not apply."""
        single = make_hf_config(loop_cycles=1, loop_swa_window=None)
        validate_glm_loop_server_args(
            make_server_args(kv_cache_dtype="fp8_e4m3", attention_backend="fa3"),
            single,
        )
        # The layout-independent rejections still hold.
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(make_server_args(pp_size=2), single)

    def test_hybrid_swa_sizes_the_window_sub_pool_small(self):
        """The generic ratio (0.8) sizes the window sub-pool almost like a full
        one, which forfeits the layout's capacity; an explicit ratio stays."""
        resolved = resolve_and_validate(make_server_args(), make_hf_config())
        self.assertEqual(resolved["swa_full_tokens_ratio"], 0.1)
        for overrides in (
            dict(swa_full_tokens_ratio=0.3),
            dict(disable_hybrid_swa_memory=True),
        ):
            resolved = resolve_and_validate(
                make_server_args(**overrides), make_hf_config()
            )
            self.assertNotIn("swa_full_tokens_ratio", resolved)

    def test_autotune_skips_the_fixed_tactic_mla_decode(self):
        """TRTLLM MLA decode has one tactic, and autotuning it with synthetic
        LSE buckets overruns its workspace; the user's own skips stay. The
        launch declares it on a real ServerArgs, whose publish gate also
        admits every model-override field."""
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="dummy", flashinfer_autotune_skip_ops=["bf16_gemm"]
        )
        apply_glm_loop_autotune_skips(args, make_hf_config())
        self.assertEqual(
            resolution_result(args, "flashinfer_autotune_skip_ops"),
            ["bf16_gemm", "trtllm_batch_decode_mla"],
        )
        with override_platform(is_npu=False, is_xpu=False, is_hip=False):
            declarations = collect_model_override_declarations(
                "GlmLoopForConditionalGeneration", args, make_hf_config()
            )
        validate_declarations(args, declarations)

    def test_repeated_cycles_require_local_cache_banks(self):
        for options, flag in (
            (dict(enable_hisparse=True), "--enable-hisparse"),
            (dict(enable_unified_memory=True), "--enable-unified-memory"),
            (dict(enable_hierarchical_cache=True), "--enable-hierarchical-cache"),
            (dict(disaggregation_mode="prefill"), "--disaggregation-mode"),
            (dict(disaggregation_mode="decode"), "--disaggregation-mode"),
        ):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, flag):
                validate_glm_loop_server_args(
                    make_server_args(**options), make_hf_config()
                )
        validate_glm_loop_server_args(
            make_server_args(disable_hybrid_swa_memory=True), make_hf_config()
        )


if __name__ == "__main__":
    unittest.main()

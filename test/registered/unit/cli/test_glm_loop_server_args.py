"""Unit tests for srt/arg_groups/glm_loop_hook: LoopLM deployment validation."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.glm_loop_hook import (
    apply_glm_loop_autotune_skips,
    validate_glm_loop_server_args,
)
from sglang.srt.arg_groups.overrides import (
    collect_model_override_declarations,
    resolution_result,
    validate_declarations,
)
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_encoder_disaggregation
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
            dict(dsa_prefill_backend="flashmla_kv"),
            dict(dsa_decode_backend="flashmla_kv"),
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

    def test_hybrid_swa_rejects_unvalidated_deployments(self):
        """The window layout runs on the static SWA pool, colocated or as a
        prefill/decode pair; a unified-memory launch must fail at startup, and
        --disable-hybrid-swa-memory must still restore the full-length layout."""
        validate_glm_loop_server_args(make_server_args(), make_hf_config())
        for mode in ("prefill", "decode"):
            validate_glm_loop_server_args(
                make_server_args(disaggregation_mode=mode), make_hf_config()
            )
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(
                make_server_args(enable_unified_memory=True), make_hf_config()
            )
        validate_glm_loop_server_args(
            make_server_args(
                enable_unified_memory=True, disable_hybrid_swa_memory=True
            ),
            make_hf_config(),
        )

    def test_hisparse_keeps_later_cycles_in_the_window_sub_pool(self):
        """A HiSparse decode server buffers only the Top-K rows of the full
        sub-pool, so a later cycle's current-bank window must stay in the
        device-resident window sub-pool; folding it into the full-length
        layout must fail at launch."""
        hisparse = dict(enable_hisparse=True, disaggregation_mode="decode")
        validate_glm_loop_server_args(make_server_args(**hisparse), make_hf_config())
        with self.assertRaises(ValueError):
            validate_glm_loop_server_args(
                make_server_args(**hisparse, disable_hybrid_swa_memory=True),
                make_hf_config(),
            )

    def test_language_only_server_and_its_attention_dp_transport(self):
        """A language-only LoopLM server is accepted for encoder
        disaggregation. With attention DP the scheduler-side embedding route
        hung the server: it waits for one delivery per TP rank while a request
        lives on one attention-DP rank."""

        def epd_args(**overrides):
            args = SimpleNamespace(
                language_model_only=False,
                enable_prefix_mm_cache=False,
                enable_token_space_processor=False,
                encoder_only=False,
                language_only=True,
                disaggregation_mode="null",
                disaggregation_transfer_backend="mooncake",
                encoder_transfer_backend="auto",
                encoder_urls=["http://127.0.0.1:30001"],
                tp_size=8,
                attn_dp_size=1,
                _model_config=SimpleNamespace(hf_config=make_hf_config()),
            )
            for key, value in overrides.items():
                setattr(args, key, value)
            return args

        handle_encoder_disaggregation(epd_args())
        handle_encoder_disaggregation(
            epd_args(attn_dp_size=8, encoder_transfer_backend="zmq_to_tokenizer")
        )
        with self.assertRaises(ValueError):
            handle_encoder_disaggregation(epd_args(attn_dp_size=8))

    def test_sm100_ep1_fp8_defaults_to_mxfp8_decode_and_honors_guards(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import _deepseek_moe_quant_resolution
        from sglang.srt.environ import envs

        fp8_block_cfg = {"quant_method": "fp8", "weight_block_size": [128, 128]}

        def make_view(
            *,
            arch="GlmLoopForConditionalGeneration",
            quant_cfg=fp8_block_cfg,
            quantization=None,
            tp_size=8,
            ep_size=1,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        ):
            hf = SimpleNamespace(architectures=[arch], quantization_config=quant_cfg)
            return ResolvedView(
                SimpleNamespace(
                    quantization=quantization,
                    _quantization_explicitly_unset=False,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    moe_a2a_backend=moe_a2a_backend,
                    moe_runner_backend=moe_runner_backend,
                    _model_config=SimpleNamespace(hf_config=hf),
                )
            )

        with (
            override_platform(is_sm100=True),
            envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(None),
        ):
            self.assertEqual(
                _deepseek_moe_quant_resolution(make_view()),
                {
                    "quantization": "fp8",
                    "moe_runner_backend": "flashinfer_trtllm_mxfp8_decode",
                },
            )
            # Explicit --moe-runner-backend is never overridden.
            for explicit in (
                "flashinfer_trtllm",
                "flashinfer_trtllm_fp8_block_decode",
                "megamoe",
            ):
                with self.subTest(explicit=explicit):
                    res = _deepseek_moe_quant_resolution(
                        make_view(moe_runner_backend=explicit)
                    )
                    self.assertNotIn("moe_runner_backend", res)

            # Non-matching topologies, quantizations, and sibling archs keep flashinfer_trtllm.
            for label, kwargs in (
                ("ep8", dict(ep_size=8)),
                ("tp1", dict(tp_size=1)),
                ("per_tensor_fp8", dict(quant_cfg={"quant_method": "fp8"})),
                ("bf16", dict(quant_cfg=None)),
                ("sibling_arch", dict(arch="Glm5NextForConditionalGeneration")),
            ):
                with self.subTest(case=label):
                    res = _deepseek_moe_quant_resolution(make_view(**kwargs))
                    self.assertEqual(res.get("moe_runner_backend"), "flashinfer_trtllm")

            # A2A backends skip the no-a2a default path entirely.
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_moe_quant_resolution(make_view(moe_a2a_backend="megamoe")),
            )

        # Explicit SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8=0 disables MXFP8 default.
        with (
            override_platform(is_sm100=True),
            envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(False),
        ):
            self.assertEqual(
                _deepseek_moe_quant_resolution(make_view()),
                {"quantization": "fp8", "moe_runner_backend": "flashinfer_trtllm"},
            )

        # Non-SM100/SM103 platforms are unaffected.
        with (
            override_platform(is_sm100=False),
            envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(None),
        ):
            self.assertEqual(_deepseek_moe_quant_resolution(make_view()), {})

    def test_native_mxfp8_ep1_defaults_to_flashinfer_trtllm_mxfp8_decode(self):
        from sglang.srt.arg_groups.model_override_base import ResolvedView
        from sglang.srt.arg_groups.overrides import (
            _deepseek_moe_quant_resolution,
            _moe_runner_backend_quant_constraints,
        )
        from sglang.srt.environ import envs

        mxfp8_cfg = {
            "quant_method": "mxfp8",
            "scale_fmt": "ue8m0",
            "weight_block_size": [1, 32],
        }

        def make_view(
            *,
            quant_cfg=mxfp8_cfg,
            tp_size=8,
            ep_size=1,
            moe_a2a_backend="none",
            moe_runner_backend="auto",
        ):
            hf = SimpleNamespace(
                architectures=["GlmLoopForConditionalGeneration"],
                quantization_config=quant_cfg,
            )
            return ResolvedView(
                SimpleNamespace(
                    quantization=None,
                    _quantization_explicitly_unset=False,
                    tp_size=tp_size,
                    ep_size=ep_size,
                    moe_a2a_backend=moe_a2a_backend,
                    moe_runner_backend=moe_runner_backend,
                    _model_config=SimpleNamespace(hf_config=hf),
                )
            )

        with override_platform(is_cuda=True, is_sm100=True, is_hip=False, is_npu=False):
            for cfg in (mxfp8_cfg, {"quant_method": "mxfp8", "scale_fmt": "ue8m0"}):
                self.assertEqual(
                    _deepseek_moe_quant_resolution(make_view(quant_cfg=cfg)),
                    {
                        "quantization": "mxfp8",
                        "moe_runner_backend": "flashinfer_trtllm_mxfp8_decode",
                    },
                )
            self.assertEqual(
                _moe_runner_backend_quant_constraints(
                    SimpleNamespace(
                        quantization="mxfp8",
                        moe_a2a_backend="none",
                        moe_runner_backend="flashinfer_trtllm_mxfp8_decode",
                    )
                ),
                {},
            )
            with envs.SGLANG_OPT_TRTLLM_MOE_BLOCK_FP8_AS_MXFP8.override(False):
                self.assertEqual(
                    _deepseek_moe_quant_resolution(make_view()),
                    {
                        "quantization": "mxfp8",
                        "moe_runner_backend": "flashinfer_trtllm_mxfp8_decode",
                    },
                )
            for label, kwargs in (
                ("ep8", dict(ep_size=8)),
                ("tp1", dict(tp_size=1)),
                (
                    "bad_block_size",
                    dict(
                        quant_cfg={
                            "quant_method": "mxfp8",
                            "weight_block_size": [1, 64],
                        }
                    ),
                ),
            ):
                with self.subTest(case=label):
                    self.assertEqual(
                        _deepseek_moe_quant_resolution(make_view(**kwargs)).get(
                            "moe_runner_backend"
                        ),
                        "flashinfer_trtllm",
                    )
            self.assertNotIn(
                "moe_runner_backend",
                _deepseek_moe_quant_resolution(make_view(moe_a2a_backend="megamoe")),
            )


if __name__ == "__main__":
    unittest.main()

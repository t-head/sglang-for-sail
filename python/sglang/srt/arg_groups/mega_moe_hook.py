from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    max_speculative_num_draft_tokens,
)
from sglang.srt.connector import ConnectorType
from sglang.srt.environ import envs
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.common import ceil_align, ceil_div, parse_connector_type

logger = logging.getLogger(__name__)

# The PPU path drives DeepGEMM's MXFP4 MegaMoE kernels directly instead of the
# MoE runner, so the build has to expose all four entry points.
_PPU_MEGA_MOE_DEEP_GEMM_APIS = (
    "get_symm_buffer_for_mega_moe",
    "mega_moe_pre_dispatch",
    "fp4_fp4_mega_moe",
    "transform_weights_for_mega_moe",
)


def _require_ppu_mega_moe_deep_gemm_apis() -> None:
    try:
        import deep_gemm
    except ImportError as exc:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU requires the PPU DeepGEMM build"
        ) from exc

    missing = [
        name for name in _PPU_MEGA_MOE_DEEP_GEMM_APIS if not hasattr(deep_gemm, name)
    ]
    if missing:
        raise ValueError(
            "--moe-a2a-backend megamoe on PPU requires a DeepGEMM build with the "
            "PPU MegaMoE entry points; missing: " + ", ".join(missing)
        )


def handle_mega_moe(server_args: ServerArgs) -> None:
    handle_moe_runner_backend_alias(server_args)
    check_mega_moe_compat(server_args)


def check_mega_moe_compat(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    # The EAGLE draft selects its own backend and runs the same fused kernel.
    target_megamoe = cfg.moe_a2a_backend == "megamoe"
    draft_megamoe = getattr(cfg, "speculative_moe_a2a_backend", None) == "megamoe"
    if not target_megamoe and not draft_megamoe:
        return
    backend_flag = (
        "--moe-a2a-backend megamoe"
        if target_megamoe
        else "--speculative-moe-a2a-backend megamoe"
    )
    if cfg.enable_two_batch_overlap or cfg.enable_single_batch_overlap:
        # The fused kernel has no dispatch_a / combine_a split for TBO / SBO.
        raise ValueError(
            f"{backend_flag} has no two-batch / single-batch overlap "
            "decomposition; disable --enable-two-batch-overlap and "
            "--enable-single-batch-overlap."
        )
    platform = get_platform()
    if platform.is_sail:
        if platform.device_sm == 80:
            # The SM80 path depends on the resolved model and quantization.
            return
        if platform.device_sm < 89:
            raise ValueError(f"{backend_flag} on PPU requires SM89 or newer.")
        _require_ppu_mega_moe_deep_gemm_apis()
    elif not (
        (platform.is_cuda and (platform.is_sm90 or platform.is_sm100))
        or platform.is_hip
    ):
        raise ValueError(
            f"{backend_flag} needs a CUDA SM90 GPU (block-FP8 experts) "
            "or an SM100-class GPU (MXFP4 / NVFP4 experts); it runs DeepGEMM "
            "kernels over CUDA symmetric memory. On ROCm it runs aiter MegaMoEv2 "
            "(MegaMoEGfx1250 on gfx1250)."
        )


_MINIMAX_M3_ARCHS = (
    "MiniMaxM3SparseForCausalLM",
    "MiniMaxM3SparseForConditionalGeneration",
)


_GLM_LOOP_ARCHS = (
    "GlmLoopForConditionalGeneration",
    "GlmLoopForConditionalGenerationNextN",
)


# MoE blocks with no fused-MoE fallback under megamoe.
MEGA_MOE_NO_FALLBACK_ARCHS = frozenset(
    {
        "DeepseekV4ForCausalLM",
        "KimiK31ForConditionalGeneration",
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5NextForConditionalGeneration",
        *_GLM_LOOP_ARCHS,
        "InternS2PreviewForConditionalGeneration",
        "MellumForCausalLM",
        *_MINIMAX_M3_ARCHS,
        "Qwen2MoeForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3NextForCausalLM",
        "Qwen3VLMoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
    }
)


def mega_moe_needs_token_budget(
    model_arch: str, hf_quant_config: dict, quantization: str | None
) -> bool:
    # NVFP4 experts are repacked into the mega layout at load: no fallback.
    nvfp4_experts = quantization in (
        "modelopt_fp4",
        "minimax_m3_nvfp4",
    ) or "FP4" in str(hf_quant_config.get("quant_algo", ""))
    return model_arch in MEGA_MOE_NO_FALLBACK_ARCHS or nvfp4_experts


def _validate_sm80_glm_loop_runner(
    server_args: ServerArgs, cfg, model, *, draft: bool
) -> None:
    # A NextN runner may use its own loader, checkpoint and quantization even
    # when its communication backend is inherited from the target.
    path, fmt = cfg.model_path, cfg.load_format
    if draft:
        path = cfg.speculative_draft_model_path or path
        fmt = cfg.speculative_draft_load_format or fmt
    connector = parse_connector_type(path)
    if connector == ConnectorType.INSTANCE or fmt == "remote_instance":
        raise ValueError(
            "PPU SM80 INT8 MegaMoE does not support remote instance loading."
        )
    if connector or fmt in ("dummy", "remote", "presharded", "sharded_state"):
        raise ValueError(
            "GLM-5.4 SM80 INT8 MegaMoE requires an original local INT8 checkpoint."
        )
    if draft:
        from sglang.srt.configs.model_config import ModelConfig

        model = ModelConfig.from_server_args(
            server_args,
            model_path=path,
            model_revision=cfg.speculative_draft_model_revision,
            is_draft_model=True,
        )
    if (
        model.hf_config.architectures[0] not in _GLM_LOOP_ARCHS
        or model.quantization != "w8a8_int8"
        or model.is_fp4_experts
    ):
        raise ValueError(
            "MegaMoE on PPU SM80 requires GLM-5.4 LoopLM or NextN "
            "with INT8 experts and --quantization w8a8_int8."
        )


def validate_mega_moe_token_budget_for_model(server_args: ServerArgs) -> None:
    # Runs after speculative resolution so the decode / verify bound is final.
    cfg = resolving_view(server_args)
    # The EAGLE draft selects its own backend, so a megamoe draft needs the
    # same DeepGEMM entry points and per-rank token bound as a megamoe target.
    draft_megamoe = getattr(cfg, "speculative_moe_a2a_backend", None) == "megamoe"
    if (cfg.moe_a2a_backend != "megamoe" and not draft_megamoe) or (cfg.encoder_only):
        return
    validate_flydsl_decode_capacity(server_args)
    platform = get_platform()
    sm80_int8 = platform.is_sail and platform.device_sm == 80
    target_megamoe = cfg.moe_a2a_backend == "megamoe"
    remote_instance = parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE
    if not sm80_int8 and remote_instance:
        return
    # With a separate LoopLM draft, only the runner that packs INT8 experts
    # requires an original checkpoint. Keep the target's early loader checks
    # for all other models and for MegaMoE targets.
    model_config = None
    if sm80_int8 and not target_megamoe:
        model_config = model_config_of(server_args)
    if sm80_int8 and (
        target_megamoe or model_config.hf_config.architectures[0] not in _GLM_LOOP_ARCHS
    ):
        if remote_instance or cfg.load_format == "remote_instance":
            raise ValueError(
                "PPU SM80 INT8 MegaMoE does not support remote instance loading."
            )
        if cfg.load_format in ("presharded", "sharded_state"):
            raise ValueError(
                "PPU SM80 INT8 MegaMoE does not support postprocessed sharded "
                "checkpoints. Use --load-format auto or safetensors with the "
                "original INT8 checkpoint."
            )
    if model_config is None:
        model_config = model_config_of(server_args)
    model_arch = model_config.hf_config.architectures[0]
    if sm80_int8:
        if model_arch in _GLM_LOOP_ARCHS:
            if target_megamoe:
                _validate_sm80_glm_loop_runner(
                    server_args, cfg, model_config, draft=False
                )
            if draft_megamoe or (
                getattr(cfg, "speculative_algorithm", None)
                and getattr(cfg, "speculative_moe_a2a_backend", None) is None
            ):
                _validate_sm80_glm_loop_runner(
                    server_args, cfg, model_config, draft=True
                )
        elif not (
            (
                model_arch
                in (
                    "GlmMoeDsaForCausalLM",
                    "GlmMoeDsaForCausalLMNextN",
                    "Glm5NextForConditionalGeneration",
                )
                or model_config.hf_config.model_type == "deepseek_v41"
                or model_arch in _MINIMAX_M3_ARCHS
            )
            and model_config.quantization == "w8a8_int8"
            and not model_config.is_fp4_experts
        ):
            raise ValueError(
                "--moe-a2a-backend megamoe on PPU SM80 requires GLM-5.3, "
                "GLM-5.3-Flash, DeepSeek-V4.1, or MiniMax-M3 with INT8 experts "
                "and --quantization w8a8_int8."
            )
        from sglang.srt.layers.moe.mega_moe_sm80 import (
            require_sm80_int8_mega_moe_apis,
        )

        require_sm80_int8_mega_moe_apis()

    qwen_interleave = (
        model_arch == "Qwen4ExpForConditionalGeneration"
        and cfg.enable_prefill_cp
        and cfg.cp_strategy == "interleave"
    )
    if qwen_interleave or mega_moe_needs_token_budget(
        model_arch, model_config.hf_quant_config, cfg.quantization
    ):
        validate_mega_moe_token_budget(
            server_args,
            model_arch,
            require_eager_decode_bound=sm80_int8,
            include_draft_backend=draft_megamoe,
        )


def mega_moe_decode_tokens_per_rank(cfg) -> int:
    cg_config = cfg.cuda_graph_config
    decode_max_bs = (cg_config.decode.max_bs if cg_config is not None else 0) or 0
    if cfg.max_running_requests is not None:
        per_rank_requests = ceil_align(
            cfg.max_running_requests // cfg.attn_dp_size,
            cfg.tp_size // cfg.attn_dp_size,
        )
        decode_max_bs = min(decode_max_bs, per_rank_requests)
    num_tokens_per_req = (
        (cfg.speculative_num_draft_tokens or 1) if cfg.speculative_algorithm else 1
    )
    return decode_max_bs * num_tokens_per_req


def flydsl_decode_tokens_per_rank(cfg) -> int | None:
    """Rows of the largest decode-step forward on one rank, or None while the
    request cap is still to be sized from memory.

    Eager batches and decode graph buckets are both capped at the per-rank
    request pool; a request runs at most max(draft tokens, top-k) rows
    (verify and draft extend, draft decode).
    """
    if cfg.max_running_requests is None:
        return None
    requests = cfg.max_running_requests
    if attn_dp_enabled_of(cfg):
        requests //= cfg.attn_dp_size
    tokens_per_req = 1
    if cfg.speculative_algorithm:
        tokens_per_req = max(
            cfg.speculative_num_draft_tokens or 1, cfg.speculative_eagle_topk or 1
        )
    return requests * tokens_per_req


def validate_flydsl_decode_capacity(server_args: ServerArgs) -> None:
    if not get_platform().is_hip:
        return
    decode_mtpr = envs.SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR.get()
    if decode_mtpr <= 0 or decode_mtpr >= envs.SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.get():
        # Off, one merged capacity, or rejected when the capacities are built.
        return
    cfg = resolving_view(server_args)
    if cfg.disaggregation_mode == "prefill":
        return
    if cfg.attn_cp_size > 1:
        raise ValueError(
            "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR is not supported with "
            "attention context parallelism (--attn-cp-size > 1); set it to 0."
        )
    decode_tokens = flydsl_decode_tokens_per_rank(cfg)
    if decode_tokens is None:
        raise ValueError(
            "SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR needs --max-running-requests "
            "to bound the largest decode / verify forward on one rank."
        )
    if decode_tokens > decode_mtpr:
        raise ValueError(
            f"SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR={decode_mtpr} must cover the "
            "largest decode / verify forward on one rank: max running requests "
            f"per DP rank x tokens per request = {decode_tokens}. Raise it to a "
            f"power of two of at least {decode_tokens} or lower "
            "--max-running-requests."
        )


def validate_mega_moe_token_budget(
    server_args: ServerArgs,
    model_label: str,
    *,
    require_eager_decode_bound: bool = False,
    include_draft_backend: bool = False,
) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_a2a_backend != "megamoe" and not (
        include_draft_backend
        and getattr(cfg, "speculative_moe_a2a_backend", None) == "megamoe"
    ):
        return
    if get_platform().is_hip:
        return

    max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    minimax = model_label in _MINIMAX_M3_ARCHS
    if cfg.disaggregation_mode != "prefill":
        decode_tokens = mega_moe_decode_tokens_per_rank(cfg)
        if (minimax or require_eager_decode_bound) and cfg.max_running_requests is None:
            raise ValueError(
                f"{model_label} MegaMoE needs --max-running-requests to bound eager decode / verify rows."
            )
        if (
            minimax
            or require_eager_decode_bound
            or model_label == "KimiK31ForConditionalGeneration"
        ) and cfg.max_running_requests is not None:
            eager_requests = ceil_align(
                max(1, cfg.max_running_requests // cfg.attn_dp_size),
                cfg.tp_size // cfg.attn_dp_size,
            )
            tokens_per_request = (
                (max_speculative_num_draft_tokens(server_args) or 1)
                if cfg.speculative_algorithm
                else 1
            )
            if require_eager_decode_bound and cfg.speculative_algorithm:
                tokens_per_request = max(
                    tokens_per_request, cfg.speculative_eagle_topk or 1
                )
            decode_tokens = max(decode_tokens, eager_requests * tokens_per_request)
        if max_tokens_per_rank < decode_tokens:
            raise ValueError(
                f"{model_label} with MegaMoE requires "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to cover the "
                "largest decode / verify forward on one rank. Current values: "
                f"required_per_rank={decode_tokens}, "
                f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
                f"{max_tokens_per_rank}. Raise the env var to at least "
                f"{decode_tokens} or lower --cuda-graph-max-bs / "
                "--max-running-requests / --speculative-num-draft-tokens."
            )
    if cfg.disaggregation_mode == "decode":
        # decode node will skip the check because decode bs is not relevant with --chunk-prefill-size
        return

    if cfg.pp_size > 1 and cfg.enable_dynamic_chunking:
        if require_eager_decode_bound:
            raise ValueError(
                "PPU SM80 INT8 MegaMoE does not support unbounded PP dynamic chunking."
            )
        return

    if cfg.chunked_prefill_size is None or cfg.chunked_prefill_size <= 0:
        raise ValueError(
            f"{model_label} with MegaMoE requires chunked prefill to be enabled. "
            "Set --chunked-prefill-size to a positive value; "
            "--chunked-prefill-size=-1 is unsafe because MegaMoE's per-rank "
            "token requirement would not have a strict prefill-forward bound."
        )

    prefill_tokens = cfg.chunked_prefill_size
    from sglang.srt.configs.model_config import KIMI_K3_ARCHS

    kimi = model_label in KIMI_K3_ARCHS
    if kimi or minimax or require_eager_decode_bound:
        prefill_tokens = max(prefill_tokens, getattr(cfg, "max_prefill_tokens", 0) or 0)
        graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
        if graph is not None and graph.backend != "disabled":
            prefill_tokens = max(
                prefill_tokens, graph.max_bs or 0, max(graph.bs or [0])
            )
    if kimi:
        # Kimi repacks its experts at load and has no non-mega fallback, so the
        # whole prefill forward must fit the MegaMoE workspace of the EP group.
        ep_capacity = max_tokens_per_rank * (cfg.ep_size or 1)
        if prefill_tokens > ep_capacity:
            raise ValueError(
                f"{model_label} with MegaMoE has no non-mega MoE fallback, so the "
                f"largest prefill forward ({prefill_tokens} tokens, from "
                "--chunked-prefill-size / --max-prefill-tokens / the prefill "
                "CUDA graph buckets) must not exceed "
                "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK x ep_size = "
                f"{max_tokens_per_rank} x {cfg.ep_size or 1} = {ep_capacity}. "
                "Lower --chunked-prefill-size or raise the env var."
            )

    if cfg.enable_prefill_cp:
        token_partition_size = cfg.attn_cp_size
        token_partition_name = "attn_cp_size"
        qwen_interleave = (
            model_label == "Qwen4ExpForConditionalGeneration"
            and cfg.cp_strategy == "interleave"
        )
        token_alignment = token_partition_size if kimi or qwen_interleave else 1
        local_chunked_prefill_size = (
            prefill_tokens + token_partition_size - 1
        ) // token_partition_size
        if require_eager_decode_bound and model_label in _GLM_LOOP_ARCHS:
            # Match CP physical padding. One short sequence can disable
            # zigzag for the full batch. Interleave only skips short batches.
            zigzag = cfg.cp_strategy == "zigzag"
            token_alignment = token_partition_size * (2 if zigzag else 1)
            unsharded = (
                prefill_tokens
                if zigzag
                else min(prefill_tokens, token_partition_size - 1)
            )
            padded = (
                ceil_align(local_chunked_prefill_size, token_alignment)
                if prefill_tokens >= token_alignment
                else 0
            )
            local_chunked_prefill_size = max(padded, unsharded)
            token_alignment = 1
    elif attn_dp_enabled_of(cfg):
        token_partition_size = cfg.attn_dp_size
        token_partition_name = "attn_dp_size (already applied)"
        token_alignment = max(
            cfg.tp_size // cfg.attn_dp_size // cfg.attn_cp_size,
            1,
        )
        local_chunked_prefill_size = (
            prefill_tokens if require_eager_decode_bound else cfg.chunked_prefill_size
        )
        # CP has its own padding and layout; keep its existing budget.
        if cfg.attn_cp_size == 1 and token_alignment > 1:
            graph = cfg.cuda_graph_config.prefill if cfg.cuda_graph_config else None
            if graph is not None and graph.backend != "disabled" and graph.bs:
                local_chunked_prefill_size = max(
                    local_chunked_prefill_size, max(graph.bs)
                )
            token_partition_size, token_alignment = token_alignment, 1
            token_partition_name = "attn_tp_size (after attention DP)"
            local_chunked_prefill_size = ceil_div(
                local_chunked_prefill_size, token_partition_size
            )
    elif kimi and cfg.tp_size // cfg.attn_cp_size > 1:
        token_partition_size = cfg.tp_size // cfg.attn_cp_size
        token_partition_name = "attn_tp_size (SP-MoE rows)"
        token_alignment = 1
        local_chunked_prefill_size = (
            prefill_tokens + token_partition_size - 1
        ) // token_partition_size
    else:
        # Pure TP and PP with static chunking are handled here.
        token_partition_size = 1
        token_partition_name = "none"
        # global_num_tokens will ceil_align to attn_tp_size so the validation needs to do alignment as well
        token_alignment = max(
            cfg.tp_size // token_partition_size // cfg.attn_cp_size,
            1,
        )
        local_chunked_prefill_size = prefill_tokens

    if local_chunked_prefill_size <= 0:
        raise ValueError(
            f"{model_label} with MegaMoE requires a positive effective per-rank "
            "chunked prefill size. "
            f"Current values: chunked_prefill_size="
            f"{cfg.chunked_prefill_size}, "
            f"token_partition={token_partition_name}, "
            f"token_partition_size={token_partition_size}."
        )

    required_tokens_per_rank = (
        (local_chunked_prefill_size + token_alignment - 1)
        // token_alignment
        * token_alignment
    )
    if max_tokens_per_rank < required_tokens_per_rank:
        raise ValueError(
            f"{model_label} with MegaMoE requires "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to "
            "cover each rank's effective prefill token budget. "
            f"Current values: chunked_prefill_size="
            f"{cfg.chunked_prefill_size}, "
            f"token_partition={token_partition_name}, "
            f"token_partition_size={token_partition_size}, "
            f"token_alignment={token_alignment}, "
            f"required_per_rank={required_tokens_per_rank}, "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
            f"{max_tokens_per_rank}. Set "
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK to at "
            f"least {required_tokens_per_rank}, or lower "
            "--chunked-prefill-size until the effective per-rank budget fits."
        )


def handle_moe_runner_backend_alias(server_args: ServerArgs) -> None:
    cfg = resolving_view(server_args)
    if cfg.moe_runner_backend != "megamoe":
        return

    if cfg.moe_a2a_backend not in ("none", "megamoe"):
        logger.warning(
            "--moe-runner-backend megamoe is an alias for "
            "--moe-a2a-backend megamoe; overriding "
            "--moe-a2a-backend %s.",
            cfg.moe_a2a_backend,
        )
    declare_resolution(
        server_args,
        "handle_moe_runner_backend_alias",
        moe_runner_backend="auto",
        moe_a2a_backend="megamoe",
    )

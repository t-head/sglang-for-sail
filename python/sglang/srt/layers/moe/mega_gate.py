from __future__ import annotations

import functools
from contextlib import contextmanager
from typing import NamedTuple, Optional

import torch

from sglang.kernels.ops.moe.mega_gate import bf16_mega_gate
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.moe import get_moe_runner_backend
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKConfig,
    _post_process_topk_ids,
    apply_routing_simulation,
    routing_simulation_enabled,
)
from sglang.srt.models.deepseek_common.utils import _device_sm
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel
from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_info_once

_is_sail = is_sail()
_FALLBACK_MSG = "MegaGate fallback: the regular router keeps routing"
# PPU17 launches multiple token blocks up to mega_gate_layout::kNumMaxTokens.
_PPU17_MEGA_GATE_MAX_ROWS = 1 << 20
# Per-forward cache of the gate's row masks, installed by mega_gate_forward_scope.
_ROW_MASKS_ATTR = "_mega_gate_row_masks"


class MegaGateRouting(NamedTuple):
    topk_weights: Optional[torch.Tensor]
    topk_ids: Optional[torch.Tensor]
    routed_scaling_factor: float
    in_buffer: bool


@functools.lru_cache(maxsize=1)
def _sail_mega_gate_available() -> bool:
    if _device_sm not in (89, 90):
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    fn = getattr(deep_gemm, "bf16_mega_gate", None)
    if not callable(fn):
        return False
    # The target facade always forwards its physical-routing and output kwargs,
    # even when their values are None. Older same-name PPU APIs reject them.
    import inspect
    import re

    required = {
        "use_shared_as_routed",
        "num_shared_experts",
        "routed_scaling_factor",
        "ep_rank",
        "scoring_func",
        "mask",
        "bias",
        "image_bias",
        "image_token_mask",
        "fix_routing_mask",
        "unmapped_topk_idx",
        "to_physical_map",
        "logical_count",
        "out",
    }
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        doc = fn.__doc__ or ""
        return all(re.search(r"\b" + name + r"\b", doc) for name in required)
    return required <= params.keys() or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def ppu_plain_gate(topk, weight, hidden_states):
    """Fuse ungrouped BF16 routing only when no placement work is skipped."""
    if not (_is_sail and _device_sm == 90 and envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()):
        return None
    from sglang.srt.layers.moe.topk import (
        build_precomputed_topk_output,
        precomputed_topk_postprocess_is_noop,
    )

    cfg = topk.topk_config
    bias = cfg.correction_bias
    if (
        not _mega_gate_rows_supported(hidden_states.shape[0])
        or get_exec().deterministic.enable_deterministic_inference
        or get_exec().moe.enable_eplb
        or topk.enable_waterfill
        or not cfg.renormalize
        or cfg.custom_routing_function is not None
        or cfg.torch_native
        or cfg.scoring_func not in ("sigmoid", "softmax")
        or (cfg.scoring_func == "softmax" and bias is not None)
        or (cfg.num_expert_group or 1) != 1
        or (cfg.topk_group or 1) != 1
        or not precomputed_topk_postprocess_is_noop(cfg)
        or hidden_states.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or not hidden_states.is_contiguous()
        or weight.shape[1] % 256
        or weight.shape[0] % 4
        or weight.shape[0] > 1024
        or not 0 < cfg.top_k <= min(32, weight.shape[0])
        or (
            bias is not None
            and (
                bias.dtype != torch.float32
                or not bias.is_contiguous()
                or bias.shape != (weight.shape[0],)
            )
        )
    ):
        return None
    weights, ids = bf16_mega_gate(
        hidden_states,
        weight,
        cfg.top_k,
        ep_rank=get_parallel().moe_ep_rank,
        bias=bias,
        scoring_func=cfg.scoring_func,
        routed_scaling_factor=(
            float(cfg.routed_scaling_factor)
            if cfg.apply_routed_scaling_factor_on_output
            and cfg.routed_scaling_factor is not None
            else 1.0
        ),
    )
    return build_precomputed_topk_output(weights, ids, cfg, topk.layer_id)


def mega_gate_supported(moe) -> bool:
    glm = (
        _is_sail
        and _device_sm == 90
        and moe.config.model_type in ("glm_moe_dsa", "glm5_next_text")
        and envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()
        and not moe.is_hash
    )
    if (
        (not _sail_mega_gate_available() if _is_sail else _device_sm // 10 != 10)
        or (moe.config.model_type != "deepseek_v41" and not glm)
        or moe.topk.enable_waterfill
        or moe.num_fused_shared_experts
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return False
    weight = moe.gate.weight
    num_experts, hidden = weight.shape
    top_k = moe.config.num_experts_per_tok
    if (
        weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or hidden % 256 != 0
        or not 0 < num_experts <= 512
        or num_experts % 4 != 0
        or not 0 < top_k <= min(32, num_experts)
    ):
        return False
    bias_vl = None if moe.is_hash else moe.gate.e_score_correction_bias_vl
    for bias in (moe.gate.e_score_correction_bias, bias_vl):
        if bias is not None and (
            bias.dtype != torch.float32
            or not bias.is_contiguous()
            or bias.shape != (num_experts,)
        ):
            return False
    if moe.is_hash:
        return (
            moe.topk.score_func == "sqrtsoftplus"
            and moe.topk.num_shared_topk_slots == 0
            and moe.topk.topk == top_k
        )
    config = moe.topk.topk_config
    if glm:
        return (
            config.scoring_func == "sigmoid"
            and (config.num_expert_group or 1) == 1
            and (config.topk_group or 1) == 1
            and config.renormalize
            and config.top_k == top_k
            and config.num_shared_topk_slots == 0
            and config.custom_routing_function is None
            and not config.torch_native
        )
    return (
        config.scoring_func == "sqrtsoftplus"
        and config.sqrtsoftplus_log1p
        and config.renormalize
        and config.num_shared_topk_slots == 0
        and config.top_k == top_k
        and not (top_k == 1 and bias_vl is not None)
        and not config.use_grouped_topk
        and config.custom_routing_function is None
        and not config.torch_native
    )


def _mega_gate_rows_supported(rows: int) -> bool:
    limit = _PPU17_MEGA_GATE_MAX_ROWS if _is_sail and _device_sm == 90 else 2048
    return 0 < rows <= limit


def should_use_mega_gate(moe, hidden_states: torch.Tensor, forward_batch) -> bool:
    if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():
        return False
    if forward_batch is None:
        print_info_once(_FALLBACK_MSG)
        return False
    # Prefill, decode and verify; draft extend keeps the regular router. The
    # DeepGEMM kernel covers every row count up to kNumMaxTokens (1 << 20), so
    # SAIL no longer truncates prefill/mixed batches.
    mode = forward_batch.forward_mode
    if mode.is_idle():
        return False
    max_rows = min(
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(), 1 << 20
    )
    supported_mode = mode.is_decode() or mode.is_extend()
    use_mega_gate = (
        supported_mode
        and moe.mega_gate_supported
        and hidden_states.shape[0] <= max_rows
        and _mega_gate_rows_supported(hidden_states.shape[0])
        and not get_forward().sp_active
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )
    if not use_mega_gate:
        print_info_once(_FALLBACK_MSG)
    return use_mega_gate


def _captures_routed_experts(moe) -> bool:
    return (
        not moe.is_hash
        and moe.topk.topk_config.allow_routed_experts_capture
        and get_global_experts_capturer() is not None
    )


@functools.lru_cache
def _ones(num_experts: int, device: torch.device) -> torch.Tensor:
    return torch.ones(num_experts, dtype=torch.int32, device=device)


def _physical_dispatch_maps(info) -> tuple[torch.Tensor, torch.Tensor]:
    if info.mega_gate_maps is not None:
        return info.mega_gate_maps
    if info.ep_dispatch_algorithm == "static":
        rank_map = info.partial_logical_to_rank_dispatch_physical_map
        return rank_map.to(torch.int32)[:, None], _ones(len(rank_map), rank_map.device)
    return (
        info.partial_logical_to_all_physical_map.to(torch.int32),
        info.partial_logical_to_all_physical_map_num_valid.to(torch.int32),
    )


@contextmanager
def mega_gate_forward_scope(forward_batch):
    """One model forward: the gate's row masks are built once and shared by its
    MoE layers. Each forward (eager, warmup or graph capture) builds its own."""
    if forward_batch is None or not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():
        yield
        return
    try:
        setattr(forward_batch, _ROW_MASKS_ATTR, {})
    except (AttributeError, TypeError):
        yield
        return
    try:
        yield
    finally:
        try:
            delattr(forward_batch, _ROW_MASKS_ATTR)
        except AttributeError:
            pass


def _gate_row_masks(moe, num_tokens, bound, image_input_ids, device, forward_batch):
    """(valid-row mask, image-token mask) for the gate, built once per forward."""
    cache = getattr(forward_batch, _ROW_MASKS_ATTR, None)
    key = (
        num_tokens,
        id(bound) if bound is not None else None,
        id(image_input_ids) if image_input_ids is not None else None,
    )
    if isinstance(cache, dict):
        hit = cache.get(key)
        # The cached inputs are held, so their ids cannot be reused this forward.
        if hit is not None and hit[0] is bound and hit[1] is image_input_ids:
            return hit[2], hit[3]
    valid = None
    if bound is not None:
        valid = (
            torch.arange(num_tokens, device=device, dtype=torch.int32)
            < bound.reshape(-1)[:1]
        )
    image = None
    if image_input_ids is not None:
        image = (image_input_ids[:num_tokens] == moe.config.image_token_id).contiguous()
    if isinstance(cache, dict):
        cache[key] = (bound, image_input_ids, valid, image)
    return valid, image


def run_mega_gate(
    moe, hidden_states, input_ids, buf=None, forward_batch=None
) -> Optional[MegaGateRouting]:
    bound, dispatch_info = moe.topk.routing_inputs()
    if dispatch_info is not None and dispatch_info.ep_dispatch_algorithm in (
        "lp",
        "fake",
    ):
        print_info_once(_FALLBACK_MSG)
        return None
    if moe.is_hash and input_ids is None:
        print_info_once(_FALLBACK_MSG)
        return None
    num_tokens = hidden_states.shape[0]
    use_image = (
        not moe.is_hash
        and moe.gate.e_score_correction_bias_vl is not None
        and input_ids is not None
    )
    valid, image = _gate_row_masks(
        moe,
        num_tokens,
        bound,
        input_ids if use_image else None,
        hidden_states.device,
        forward_batch,
    )
    hash_ids = None
    if moe.is_hash:
        token_ids = input_ids[:num_tokens]
        if valid is not None:
            token_ids = torch.where(valid, token_ids, 0)
        hash_ids = moe.topk.tid2eid[token_ids].to(torch.int64)

    routed_scaling_factor = float(moe.routed_scaling_factor)
    fused_in_topk = moe.routed_scaling_factor_fused_in_topk
    in_buffer = buf is not None and not _captures_routed_experts(moe)
    to_physical_map = logical_count = None
    if in_buffer and dispatch_info is not None:
        # NOTE(kpham-sgl): MegaMoE reads physical expert slots from this buffer, so
        # under EPLB the gate must map logical ids in-kernel to stay on this path.
        to_physical_map, logical_count = _physical_dispatch_maps(dispatch_info)
    weights, ids = bf16_mega_gate(
        hidden_states,
        moe.gate.weight,
        moe.config.num_experts_per_tok,
        routed_scaling_factor=(
            routed_scaling_factor if in_buffer or fused_in_topk else 1.0
        ),
        ep_rank=get_parallel().moe_ep_rank,
        scoring_func="sqrtsoftplus"
        if moe.is_hash
        else moe.topk.topk_config.scoring_func,
        bias=moe.gate.e_score_correction_bias,
        image_bias=moe.gate.e_score_correction_bias_vl if image is not None else None,
        image_token_mask=image,
        valid_token_mask=valid,
        hash_topk_ids=hash_ids,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        out=(
            (buf.topk_idx[:num_tokens], buf.topk_weights[:num_tokens])
            if in_buffer
            else None
        ),
    )
    if not moe.is_hash and routing_simulation_enabled():
        top_k = ids.shape[1]
        apply_routing_simulation(
            ids,
            weights,
            moe.gate.weight.shape[0],
            num_routed_topk=top_k,
            top_k=top_k,
            layer_id=moe.layer_id,
            num_token_non_padded=bound,
            weight_scale=(
                routed_scaling_factor if in_buffer and not fused_in_topk else 1.0
            ),
            to_physical_map=to_physical_map,
            logical_count=logical_count,
        )
    if in_buffer:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=buf.topk_idx[:num_tokens]
        )
        return MegaGateRouting(None, None, 1.0, True)

    if moe.is_hash:
        config = TopKConfig(
            top_k=moe.topk.topk,
            routed_scaling_factor=moe.topk.routed_scaling_factor,
            apply_routed_scaling_factor_on_output=moe.topk.apply_routed_scaling_factor_on_output,
            allow_routed_experts_capture=False,
        )
    else:
        config = moe.topk.topk_config
    ids, weights, recorder_ids = _post_process_topk_ids(
        ids,
        weights,
        config,
        hidden_states.new_empty((0, moe.gate.weight.shape[0])),
        moe.layer_id,
        num_token_non_padded=bound,
        expert_location_dispatch_info=dispatch_info,
        padded_rows_masked=True,
    )
    if recorder_ids is not None:
        get_global_expert_distribution_recorder().on_select_experts(
            topk_ids=recorder_ids
        )
    return MegaGateRouting(
        weights, ids, 1.0 if fused_in_topk else routed_scaling_factor, False
    )


def maybe_mega_gate_topk(
    moe,
    hidden_states: torch.Tensor,
    input_ids_global: Optional[torch.Tensor] = None,
) -> Optional[StandardTopKOutput]:
    """Fused gate + top-k for the regular MoE path (no MegaMoE buffer).

    Returns None whenever the routing contract is not covered, so the caller
    keeps the separate gate GEMM and top-k. The weights follow the
    ``select_experts`` convention: already scaled only when the runner fuses
    the routed scale into top-k."""
    if not envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get():
        return None
    if (
        not _is_sail
        or not _mega_gate_rows_supported(hidden_states.shape[0])
        or get_forward().sp_active
    ):
        return None
    if not moe.mega_gate_supported:
        print_info_once(_FALLBACK_MSG)
        return None
    if hidden_states.dtype != torch.bfloat16 or not hidden_states.is_contiguous():
        print_info_once(_FALLBACK_MSG)
        return None
    # --moe-runner-backend auto resolves per quant method without rewriting the
    # global flag, so read the backend the expert layer actually built.
    runner = getattr(getattr(moe, "experts", None), "runner", None)
    backend = getattr(runner, "runner_backend", None) or get_moe_runner_backend()
    if not backend.is_deep_gemm():
        print_info_once(_FALLBACK_MSG)
        return None
    routing = run_mega_gate(moe, hidden_states, input_ids_global)
    if routing is None or routing.in_buffer or routing.topk_ids is None:
        return None
    return StandardTopKOutput(routing.topk_weights, routing.topk_ids, None)

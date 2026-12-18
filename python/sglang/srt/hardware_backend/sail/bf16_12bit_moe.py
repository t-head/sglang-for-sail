"""Thin SGLang SRT integration adapter for ``sinian_ops`` BF16 12-bit MoE.

Connects SGLang's ``SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS`` flag, VRAM-aware
in-place BF16 weight release, reusable prefill unpack scratch buffer, and
``UnquantizedFusedMoEMethod`` hooks to ``sglang.kernels.plugin_kernels.sinian_ops``.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch

try:
    # Prefer external standalone `sinian-ops` wheel when installed
    # (https://github.com/sinian-infra/SinianOps), falling back transparently
    # to the in-tree `sglang.kernels.plugin_kernels.sinian_ops` copy.
    from sinian_ops import (
        MAX_12BIT_MOE_TOKENS,
        PackedMoeBF16_12Bit,
        moe_bf16_w12bit,
        pack_moe,
        supports_moe_shape,
        unpack_moe,
    )
except ImportError:
    from sglang.kernels.plugin_kernels.sinian_ops import (
        MAX_12BIT_MOE_TOKENS,
        PackedMoeBF16_12Bit,
        moe_bf16_w12bit,
        pack_moe,
        supports_moe_shape,
        unpack_moe,
    )
from sglang.srt.hardware_backend.sail.bf16_12bit_weights import (
    is_sail_12bit_bf16_enabled,
)
from sglang.srt.runtime_context import get_buffer, get_exec, get_schedule

logger = logging.getLogger(__name__)

_PREFILL_SCRATCH_BUFFER_NAME = "sail_12bit_moe_prefill_scratch"

__all__ = [
    "clear_sail_12bit_moe_scratch",
    "is_sail_12bit_moe_shape",
    "pack_sail_12bit_moe_weights_inplace",
    "try_sail_12bit_moe_forward",
    "unpack_sail_12bit_moe_weights",
]


def _get_scratch_store() -> dict[tuple[torch.device, int], torch.Tensor]:
    """Return runtime-context-owned per-(device, stream) scratch dictionary.

    Stored via ``runtime_context.get_buffer`` so ``reset_context()`` releases
    fallback workspaces automatically across model lifecycles.
    """
    return get_buffer(_PREFILL_SCRATCH_BUFFER_NAME, dict)


def clear_sail_12bit_moe_scratch() -> None:
    """Release reusable prefill unpack scratch buffers across all devices/streams."""
    _get_scratch_store().clear()


def is_sail_12bit_moe_shape(num_experts: int, inter_dim: int, hidden_size: int) -> bool:
    """Return True if ``(E, I, H)`` satisfies the generalized 12-bit MoE contract."""
    return supports_moe_shape(num_experts, inter_dim, hidden_size)


def _effective_free_vram_bytes(device: torch.device) -> tuple[int, int]:
    free_b, total_b = torch.cuda.mem_get_info(device)
    cached_free_b = max(
        0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    )
    return free_b + cached_free_b, total_b


def _configured_max_decode_bs() -> Optional[int]:
    """Return the largest configured decode / graph batch size if published."""
    max_bs: Optional[int] = None
    try:
        decode_cfg = get_exec().graph.cuda_graph_config.decode
        if decode_cfg.max_bs is not None:
            max_bs = int(decode_cfg.max_bs)
        if decode_cfg.bs:
            bs_top = max(int(b) for b in decode_cfg.bs)
            max_bs = bs_top if max_bs is None else max(max_bs, bs_top)
    except (ValueError, AttributeError):
        pass
    try:
        max_req = get_schedule().max_running_requests
        if max_req is not None:
            max_bs = int(max_req) if max_bs is None else max(max_bs, int(max_req))
    except (ValueError, AttributeError):
        pass
    return max_bs


def _decode_regime_exceeded(layer: torch.nn.Module, num_experts: int) -> bool:
    """Return True if configured decode batches exceed this layer's 12-bit regime."""
    cfg = getattr(layer, "moe_runner_config", None)
    top_k = getattr(cfg, "top_k", None)
    if top_k is None or int(top_k) < 1:
        return False
    configured_bs = _configured_max_decode_bs()
    if configured_bs is None:
        return False
    max_supported_m = min(MAX_12BIT_MOE_TOKENS, (16 * num_experts) // int(top_k))
    return configured_bs > max_supported_m


def pack_sail_12bit_moe_weights_inplace(
    layer: torch.nn.Module,
    *,
    force_release_bf16: bool = False,
) -> bool:
    """Pack eligible BF16 MoE ``w13_weight`` and ``w2_weight`` via ``sinian_ops``."""
    w13 = getattr(layer, "w13_weight", None)
    w2 = getattr(layer, "w2_weight", None)
    if (
        w13 is None
        or w2 is None
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.device != w2.device
        or w13.ndim != 3
        or w2.ndim != 3
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or type(w13.data) is not torch.Tensor
        or type(w2.data) is not torch.Tensor
        or getattr(w13, "_sail_12bit_moe", None) is not None
    ):
        return False
    dev = w13.device
    if not is_sail_12bit_bf16_enabled(dev):
        return False
    num_experts, n13, hidden_size = (
        int(w13.shape[0]),
        int(w13.shape[1]),
        int(w13.shape[2]),
    )
    if n13 % 2 != 0:
        return False
    inter_dim = n13 // 2
    if tuple(w2.shape) != (num_experts, hidden_size, inter_dim):
        return False
    if not supports_moe_shape(num_experts, inter_dim, hidden_size):
        return False

    effective_free_b, _ = _effective_free_vram_bytes(dev)
    packed_need_b = int((w13.numel() + w2.numel()) * 1.5)
    if effective_free_b < packed_need_b + int(2.0 * (1024**3)):
        return False

    try:
        packed = pack_moe(w13, w2, check_accuracy=True)
    except torch.OutOfMemoryError:
        logger.warning(
            "sinian_ops: OOM while packing MoE BF16 weights E=%d I=%d H=%d; "
            "keeping native BF16 weights",
            num_experts,
            inter_dim,
            hidden_size,
        )
        return False
    if packed is None:
        return False

    # Retain raw BF16 only when ample VRAM remains for KV cache; otherwise free
    # raw BF16 storage so 12-bit packing yields net ~25% weight VRAM savings.
    free_after, total_b = _effective_free_vram_bytes(dev)
    kv_reserve_w1 = max(int(total_b * 0.30), 12 * (1024**3))
    kv_reserve_w2 = max(int(total_b * 0.38), 18 * (1024**3))

    keep_w1 = (not force_release_bf16) and (free_after >= kv_reserve_w1)
    keep_w2 = (not force_release_bf16) and (free_after >= kv_reserve_w2)

    # If configured decode / CUDA-graph batches exceed this layer's 12-bit
    # regime (e.g. small-E models at high batch), never release raw BF16
    # storage—doing so would force a full-layer unpack on every high-M decode
    # step. Keep native BF16 alongside 12-bit if VRAM allows, else skip packing.
    if (not force_release_bf16) and _decode_regime_exceeded(layer, num_experts):
        if not (keep_w1 and keep_w2):
            return False

    if keep_w1:
        layer.w13_weight.data = w13.data.contiguous()
        layer.w13_weight._sail_12bit_bf16_kept = True
    else:
        layer.w13_weight.data = torch.zeros(
            (1,), dtype=torch.bfloat16, device=dev
        ).as_strided(tuple(w13.shape), (0, 0, 0))
        layer.w13_weight._sail_12bit_bf16_kept = False

    if keep_w2:
        layer.w2_weight.data = w2.data.contiguous()
        layer.w2_weight._sail_12bit_bf16_kept = True
    else:
        layer.w2_weight.data = torch.zeros(
            (1,), dtype=torch.bfloat16, device=dev
        ).as_strided(tuple(w2.shape), (0, 0, 0))
        layer.w2_weight._sail_12bit_bf16_kept = False

    if not keep_w1 or not keep_w2:
        layer._weight_export_error = (
            "Weight export is not supported while SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS "
            "released raw BF16 MoE weights. Restart with "
            "SGLANG_OPT_SAIL_12BIT_BF16_WEIGHTS=0 to export weights."
        )
        # Pre-reserve the largest single-layer BF16 unpack workspace at load time
        # (before KV-cache sizing) so post-startup large-M prefill fallback
        # cannot OOM.
        release_elems = (0 if keep_w1 else int(w13.numel())) + (
            0 if keep_w2 else int(w2.numel())
        )
        if release_elems > 0:
            _get_prefill_scratch(release_elems, dev)

    layer.w13_weight._sail_12bit_moe = packed
    layer.w2_weight._sail_12bit_moe = packed
    return True


def _get_prefill_scratch(num_elems: int, device: torch.device) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((num_elems,), dtype=torch.bfloat16, device=device)
    store = _get_scratch_store()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (device, stream_id)
    buf = store.get(key)
    if buf is None or buf.numel() < num_elems:
        buf = torch.empty((num_elems,), dtype=torch.bfloat16, device=device)
        store[key] = buf
    return buf[:num_elems]


def unpack_sail_12bit_moe_weights(
    w13: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 ``(w13, w2)`` tensors for large-M prefill fallback."""
    w13_kept = getattr(w13, "_sail_12bit_bf16_kept", True)
    w2_kept = getattr(w2, "_sail_12bit_bf16_kept", True)
    if w13_kept and w2_kept:
        return w13, w2

    packed: PackedMoeBF16_12Bit = w13._sail_12bit_moe
    need_w13 = 0 if w13_kept else int(w13.numel())
    need_w2 = 0 if w2_kept else int(w2.numel())
    scratch = _get_prefill_scratch(need_w13 + need_w2, packed.device)

    w13_dst = None if w13_kept else scratch[:need_w13].view(packed.w13_shape)
    w2_dst = (
        None
        if w2_kept
        else scratch[need_w13 : need_w13 + need_w2].view(packed.w2_shape)
    )
    w13_u, w2_u = unpack_moe(
        packed,
        w13_dst=w13_dst,
        w2_dst=w2_dst,
        unpack_w13=(not w13_kept),
        unpack_w2=(not w2_kept),
    )
    return (w13 if w13_kept else w13_u), (w2 if w2_kept else w2_u)


def try_sail_12bit_moe_forward(
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    activation: str = "silu",
    is_gated: bool = True,
    no_combine: bool = False,
    apply_router_weight_on_input: bool = False,
    routed_scaling_factor: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
) -> Optional[torch.Tensor]:
    """Run generalized ``sinian_ops`` 12-bit BF16 MoE forward when eligible."""
    if not w13_weight.is_cuda or not is_sail_12bit_bf16_enabled(w13_weight.device):
        return None
    packed = getattr(w13_weight, "_sail_12bit_moe", None)
    if not isinstance(packed, PackedMoeBF16_12Bit):
        return None
    if (
        activation != "silu"
        or not is_gated
        or no_combine
        or gemm1_alpha is not None
        or gemm1_clamp_limit is not None
        or swiglu_limit is not None
    ):
        return None
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    return moe_bf16_w12bit(
        hidden_states,
        packed,
        topk_weights,
        topk_ids,
        routed_scaling_factor=scale,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )

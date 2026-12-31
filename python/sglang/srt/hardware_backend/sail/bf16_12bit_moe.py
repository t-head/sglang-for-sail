"""Thin SGLang SRT integration adapter for ``sinian_ops`` BF16 12-bit MoE.

Connects SGLang's ``SGLANG_SAIL_12BIT_BF16_WEIGHTS`` flag, VRAM-aware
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
    is_sail_12bit_bf16_configured,
    is_sail_12bit_bf16_enabled,
)
from sglang.srt.runtime_context import (
    get_buffer,
    get_exec,
    get_parallel,
    get_schedule,
    get_server_args,
    max_speculative_num_draft_tokens,
    remote_instance_transfer_engine_enabled,
)

logger = logging.getLogger(__name__)

_PREFILL_SCRATCH_BUFFER_NAME = "sail_12bit_moe_prefill_scratch"
_PREFILL_SCRATCH_ELEMS_NAME = "sail_12bit_moe_prefill_scratch_elems"

__all__ = [
    "clear_sail_12bit_moe_scratch",
    "finalize_sail_12bit_post_load",
    "is_sail_12bit_moe_shape",
    "materialize_sail_12bit_moe_scratch",
    "pack_sail_12bit_moe_weights_inplace",
    "try_sail_12bit_moe_forward",
    "unpack_sail_12bit_moe_weights",
]


def _get_scratch_store() -> dict[torch.device, list[list[object]]]:
    """Return runtime-context-owned per-device scratch slot list.

    Each entry is ``[stream_or_none, buf_tensor, captured_in_graph]``. Stored
    via ``runtime_context.get_buffer`` so ``reset_context()`` releases fallback
    workspaces automatically across model lifecycles.
    """
    return get_buffer(_PREFILL_SCRATCH_BUFFER_NAME, dict)


def _get_pending_scratch_elems() -> dict[torch.device, int]:
    """Return per-device max unpack element counts deferred until post-load."""
    return get_buffer(_PREFILL_SCRATCH_ELEMS_NAME, dict)


def clear_sail_12bit_moe_scratch(*, force: bool = False) -> None:
    """Release reusable prefill unpack scratch buffers across all devices.

    Slots whose ``data_ptr`` was baked into a captured CUDA Graph are retained
    unless ``force=True`` so graph replays never dereference freed pointers.
    """
    store = _get_scratch_store()
    if force:
        store.clear()
        _get_pending_scratch_elems().clear()
        return
    for dev in list(store.keys()):
        kept = [slot for slot in store[dev] if bool(slot[2])]
        if kept:
            store[dev] = kept
        else:
            store.pop(dev, None)


def is_sail_12bit_moe_shape(num_experts: int, inter_dim: int, hidden_size: int) -> bool:
    """Return True if ``(E, I, H)`` satisfies the generalized 12-bit MoE contract."""
    return supports_moe_shape(num_experts, inter_dim, hidden_size)


def _effective_free_vram_bytes(device: torch.device) -> tuple[int, int]:
    free_b, total_b = torch.cuda.mem_get_info(device)
    cached_free_b = max(
        0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    )
    return free_b + cached_free_b, total_b


def _decode_tokens_per_req() -> int:
    tokens_per_req = 1
    try:
        draft_toks = max_speculative_num_draft_tokens()
        if draft_toks is not None and int(draft_toks) > 1:
            tokens_per_req = max(tokens_per_req, int(draft_toks))
    except (ValueError, AttributeError):
        pass
    try:
        if get_exec().dllm.dllm_algorithm is not None:
            from sglang.srt.dllm.config import DllmConfig

            dllm_cfg = DllmConfig.from_server_args(get_server_args())
            if dllm_cfg is not None and int(dllm_cfg.block_size) > 1:
                tokens_per_req = max(tokens_per_req, int(dllm_cfg.block_size))
    except Exception:
        pass
    return tokens_per_req


def _configured_max_decode_bs() -> Optional[int]:
    """Return the largest configured MoE input token count for decode/verify."""
    attn_dp_size = 1
    try:
        if get_exec().moe.moe_a2a_backend == "none":
            attn_dp_size = max(1, int(get_parallel().attn_dp_size))
    except (ValueError, AttributeError):
        pass

    max_reqs: Optional[int] = None
    try:
        decode_cfg = get_exec().graph.cuda_graph_config.decode
        if decode_cfg.max_bs is not None:
            max_reqs = int(decode_cfg.max_bs) * attn_dp_size
        if decode_cfg.bs:
            bs_top = max(int(b) for b in decode_cfg.bs) * attn_dp_size
            max_reqs = bs_top if max_reqs is None else max(max_reqs, bs_top)
    except (ValueError, AttributeError):
        pass
    try:
        max_req = get_schedule().max_running_requests
        if max_req is not None:
            # max_running_requests in ServerArgs/Schedule is per-DP-worker; when
            # DP-attention gathers across attn_dp_size ranks before Standard MoE,
            # up to max_req * attn_dp_size requests can enter FusedMoE together.
            req_bound = int(max_req) * attn_dp_size
            max_reqs = req_bound if max_reqs is None else max(max_reqs, req_bound)
    except (ValueError, AttributeError):
        pass
    if max_reqs is None:
        return None
    return max_reqs * _decode_tokens_per_req()


def _decode_regime_exceeded(layer: torch.nn.Module, num_experts: int) -> bool:
    """Return True if configured decode batches exceed this layer's 12-bit regime."""
    cfg = getattr(layer, "moe_runner_config", None)
    top_k = getattr(cfg, "top_k", None)
    if top_k is None or int(top_k) < 1:
        return False
    configured_tokens = _configured_max_decode_bs()
    if configured_tokens is None:
        return False
    max_supported_m = min(MAX_12BIT_MOE_TOKENS, (16 * num_experts) // int(top_k))
    return configured_tokens > max_supported_m


def _transfer_engine_seed_enabled() -> bool:
    try:
        if bool(remote_instance_transfer_engine_enabled()):
            return True
    except Exception:
        pass
    try:
        from sglang.srt.runtime_context import get_model

        model_cfg = get_model()
        load_fmt = getattr(model_cfg, "load_format", None)
        ri_backend = getattr(model_cfg, "remote_instance_weight_loader_backend", None)
        if (
            str(getattr(load_fmt, "value", load_fmt) or "").lower() == "remote_instance"
            and str(getattr(ri_backend, "value", ri_backend) or "").lower()
            == "modelexpress"
        ):
            return True
    except Exception:
        pass
    return False


def _agree_moe_pack_across_tp_peers(
    local_ok: bool, must_retain_bf16: bool
) -> tuple[bool, bool]:
    """Ensure all TP/EP peers of the current PP stage make identical decisions."""
    if not torch.distributed.is_initialized():
        return local_ok, must_retain_bf16
    try:
        cpu_group = get_parallel().tp_group.cpu_group
    except Exception:
        return local_ok, must_retain_bf16
    if cpu_group is None:
        return local_ok, must_retain_bf16
    world_size = torch.distributed.get_world_size(group=cpu_group)
    if world_size <= 1:
        return local_ok, must_retain_bf16
    states: list[Optional[tuple[bool, bool]]] = [None] * world_size
    torch.distributed.all_gather_object(
        states, (bool(local_ok), bool(must_retain_bf16)), group=cpu_group
    )
    agreed_ok = all(bool(item and item[0]) for item in states)
    agreed_retain = any(bool(item and item[1]) for item in states)
    return agreed_ok, agreed_retain


def _attempt_local_moe_pack(
    layer: torch.nn.Module,
    *,
    force_release_bf16: bool = False,
) -> tuple[Optional[PackedMoeBF16_12Bit], bool]:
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
        return None, False
    dev = w13.device
    if not is_sail_12bit_bf16_enabled(dev):
        return None, False
    num_experts, n13, hidden_size = (
        int(w13.shape[0]),
        int(w13.shape[1]),
        int(w13.shape[2]),
    )
    if n13 % 2 != 0:
        return None, False
    inter_dim = n13 // 2
    if tuple(w2.shape) != (num_experts, hidden_size, inter_dim):
        return None, False
    if not supports_moe_shape(num_experts, inter_dim, hidden_size):
        return None, False

    effective_free_b, _ = _effective_free_vram_bytes(dev)
    packed_need_b = int((w13.numel() + w2.numel()) * 1.5)
    if effective_free_b < packed_need_b + int(2.0 * (1024**3)):
        return None, False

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
        return None, False
    if packed is None:
        return None, False
    # Retire async pack kernels and temporary LUT/map buffers before measuring
    # free VRAM, dropping raw BF16 storage, or publishing across CUDA streams.
    torch.cuda.current_stream(dev).synchronize()

    # Release raw BF16 storage uniformly across layers and ranks by default so
    # 12-bit packing yields genuine ~25% net MoE weight VRAM savings and keeps
    # export eligibility uniform across TP/EP/PP peers. Retain raw BF16 only for
    # rank-uniform configurations that require native BF16 residency (configured
    # decode batches exceeding the 12-bit regime, or TransferEngine RDMA seeds).
    must_retain_bf16 = (not force_release_bf16) and (
        _decode_regime_exceeded(layer, num_experts) or _transfer_engine_seed_enabled()
    )
    if must_retain_bf16:
        free_after, total_b = _effective_free_vram_bytes(dev)
        kv_reserve = max(int(total_b * 0.30), 12 * (1024**3))
        if free_after < kv_reserve:
            return None, False
    return packed, must_retain_bf16


def pack_sail_12bit_moe_weights_inplace(
    layer: torch.nn.Module,
    *,
    force_release_bf16: bool = False,
    sync_tp_peers: bool = False,
) -> bool:
    """Pack eligible BF16 MoE ``w13_weight`` and ``w2_weight`` via ``sinian_ops``."""
    packed, must_retain_bf16 = _attempt_local_moe_pack(
        layer, force_release_bf16=force_release_bf16
    )
    local_ok = packed is not None
    if sync_tp_peers:
        agreed_ok, must_retain_bf16 = _agree_moe_pack_across_tp_peers(
            local_ok, must_retain_bf16
        )
        if not agreed_ok:
            return False
    elif not local_ok:
        return False

    assert packed is not None
    w13 = layer.w13_weight
    w2 = layer.w2_weight
    dev = w13.device
    keep_w1 = must_retain_bf16
    keep_w2 = must_retain_bf16

    if keep_w1:
        if not w13.data.is_contiguous():
            layer.w13_weight.data = w13.data.contiguous()
        layer.w13_weight._sail_12bit_bf16_kept = True
    else:
        layer.w13_weight.data = torch.zeros(
            (1,), dtype=torch.bfloat16, device=dev
        ).as_strided(tuple(w13.shape), (0, 0, 0))
        layer.w13_weight._sail_12bit_bf16_kept = False
        layer.w13_weight._skip_weight_check = True

    if keep_w2:
        if not w2.data.is_contiguous():
            layer.w2_weight.data = w2.data.contiguous()
        layer.w2_weight._sail_12bit_bf16_kept = True
    else:
        layer.w2_weight.data = torch.zeros(
            (1,), dtype=torch.bfloat16, device=dev
        ).as_strided(tuple(w2.shape), (0, 0, 0))
        layer.w2_weight._sail_12bit_bf16_kept = False
        layer.w2_weight._skip_weight_check = True

    layer._derived_weight_cache_error = (
        "Online weight updates are not supported while "
        "SGLANG_SAIL_12BIT_BF16_WEIGHTS packed 12-bit MoE weights. "
        "Restart with SGLANG_SAIL_12BIT_BF16_WEIGHTS=0 for online reloads."
    )
    if not keep_w1 or not keep_w2:
        layer._weight_export_error = (
            "Weight export is not supported while SGLANG_SAIL_12BIT_BF16_WEIGHTS "
            "released raw BF16 MoE weights. Restart with "
            "SGLANG_SAIL_12BIT_BF16_WEIGHTS=0 to export weights."
        )
        # Record required single-layer BF16 unpack workspace size so
        # materialize_sail_12bit_moe_scratch() allocates it outside the
        # CPU-backed weight region (avoiding multi-GiB CPU backup RAM & D2H/H2D
        # copies) while still sizing it before KV-cache allocation.
        release_elems = (0 if keep_w1 else int(w13.numel())) + (
            0 if keep_w2 else int(w2.numel())
        )
        if release_elems > 0:
            _record_required_prefill_scratch(release_elems, dev)

    layer.w13_weight._sail_12bit_moe = packed
    layer.w2_weight._sail_12bit_moe = packed
    return True


def _record_required_prefill_scratch(num_elems: int, device: torch.device) -> None:
    pending = _get_pending_scratch_elems()
    prev = pending.get(device, 0)
    if num_elems > prev:
        pending[device] = num_elems


def materialize_sail_12bit_moe_scratch(
    *,
    memory_saver_adapter: Optional[object] = None,
    weight_memory_tag: Optional[str] = None,
) -> None:
    """Allocate any recorded prefill unpack workspace before KV-cache sizing."""
    if torch.cuda.is_current_stream_capturing():
        return
    pending = _get_pending_scratch_elems()
    if not pending:
        return
    store = _get_scratch_store()
    alloc_plan: list[tuple[torch.device, int, Optional[list[object]]]] = []
    for dev, num_elems in list(pending.items()):
        if num_elems <= 0:
            continue
        slots = store.setdefault(dev, [])
        if any(slot[1].numel() >= num_elems for slot in slots):
            continue
        # Grow an unclaimed non-captured slot if present; otherwise append one.
        replace_slot: Optional[list[object]] = None
        for slot in slots:
            if slot[0] is None and not bool(slot[2]):
                replace_slot = slot
                break
        alloc_plan.append((dev, num_elems, replace_slot))

    if not alloc_plan:
        return

    def _allocate() -> None:
        for dev, num_elems, replace_slot in alloc_plan:
            buf = torch.empty((num_elems,), dtype=torch.bfloat16, device=dev)
            if replace_slot is not None:
                replace_slot[1] = buf
            else:
                store.setdefault(dev, []).append([None, buf, False])

    if (
        memory_saver_adapter is not None
        and weight_memory_tag is not None
        and hasattr(memory_saver_adapter, "region")
    ):
        with memory_saver_adapter.region(weight_memory_tag, enable_cpu_backup=False):
            _allocate()
    else:
        _allocate()


def finalize_sail_12bit_post_load(
    model: torch.nn.Module,
    *,
    memory_saver_adapter: Optional[object] = None,
    weight_memory_tag: Optional[str] = None,
    is_draft_worker: bool = False,
) -> None:
    """Materialize non-CPU-backed MoE scratch and unify export gating across ranks."""
    if not is_sail_12bit_bf16_configured():
        return
    materialize_sail_12bit_moe_scratch(
        memory_saver_adapter=memory_saver_adapter,
        weight_memory_tag=weight_memory_tag,
    )

    local_reason: Optional[str] = None
    for module in model.modules():
        reason = getattr(module, "_weight_export_error", None)
        if reason is not None:
            local_reason = reason
            break

    skip_world_sync = False
    if not is_draft_worker:
        try:
            moe_exec = get_exec().moe
            skip_world_sync = getattr(
                moe_exec, "elastic_ep_backend", None
            ) is not None or bool(getattr(moe_exec, "is_ep_joiner", False))
        except (ValueError, AttributeError):
            pass

    shared_reason = local_reason
    if torch.distributed.is_initialized() and not skip_world_sync:
        try:
            par = get_parallel()
            cpu_group = (
                par.tp_group.cpu_group if is_draft_worker else par.world_group.cpu_group
            )
        except Exception:
            cpu_group = None
        if cpu_group is not None:
            world_size = torch.distributed.get_world_size(group=cpu_group)
            if world_size > 1:
                reasons: list[Optional[str]] = [None] * world_size
                torch.distributed.all_gather_object(
                    reasons, local_reason, group=cpu_group
                )
                shared_reason = next((r for r in reasons if r is not None), None)

    if shared_reason is not None:
        model._weight_export_error = shared_reason


def _get_prefill_scratch(num_elems: int, device: torch.device) -> torch.Tensor:
    store = _get_scratch_store()
    cur_stream = torch.cuda.current_stream(device)
    cur_id = int(cur_stream.cuda_stream)

    if torch.cuda.is_current_stream_capturing():
        slots_ro = store.get(device)
        if slots_ro:
            for slot in slots_ro:
                slot_stream = slot[0]
                buf: torch.Tensor = slot[1]
                if (
                    slot_stream is not None
                    and int(slot_stream.cuda_stream) == cur_id
                    and buf.numel() >= num_elems
                ):
                    slot[2] = True
                    return buf[:num_elems]
            for slot in slots_ro:
                buf = slot[1]
                if slot[0] is None and buf.numel() >= num_elems:
                    slot[0] = cur_stream
                    slot[2] = True
                    return buf[:num_elems]
        return torch.empty((num_elems,), dtype=torch.bfloat16, device=device)

    slots = store.setdefault(device, [])

    # 1. Exact stream hit.
    for slot in slots:
        slot_stream = slot[0]
        buf = slot[1]
        if slot_stream is not None and int(slot_stream.cuda_stream) == cur_id:
            if buf.numel() >= num_elems:
                return buf[:num_elems]
            if not bool(slot[2]):
                new_buf = torch.empty((num_elems,), dtype=torch.bfloat16, device=device)
                slot[1] = new_buf
                return new_buf[:num_elems]

    # 2. Unclaimed pre-reserved slot.
    for slot in slots:
        buf = slot[1]
        if slot[0] is None and buf.numel() >= num_elems:
            slot[0] = cur_stream
            buf.record_stream(cur_stream)
            return buf[:num_elems]

    # 3. Reclaim an idle stream's slot (e.g. startup _capture_stream / alt_stream
    # after graph capture finishes) without allocating a duplicate multi-GiB buffer,
    # while keeping concurrent active streams (e.g. DBO) isolated.
    for slot in slots:
        slot_stream = slot[0]
        buf = slot[1]
        if slot_stream is not None and buf.numel() >= num_elems and slot_stream.query():
            slot[0] = cur_stream
            buf.record_stream(cur_stream)
            return buf[:num_elems]

    new_buf = torch.empty((num_elems,), dtype=torch.bfloat16, device=device)
    slots.append([cur_stream, new_buf, False])
    return new_buf[:num_elems]


def _record_packed_moe_stream(packed: PackedMoeBF16_12Bit) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    stream = torch.cuda.current_stream(packed.device)
    for buf in (
        packed.w1_lo,
        packed.w1_hi,
        packed.w1_luts,
        packed.w2_lo,
        packed.w2_hi,
        packed.w2_luts,
    ):
        buf.record_stream(stream)


def unpack_sail_12bit_moe_weights(
    w13: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 ``(w13, w2)`` tensors for large-M prefill fallback."""
    w13_kept = getattr(w13, "_sail_12bit_bf16_kept", True)
    w2_kept = getattr(w2, "_sail_12bit_bf16_kept", True)
    if w13_kept and w2_kept:
        return w13, w2

    packed: PackedMoeBF16_12Bit = w13._sail_12bit_moe
    _record_packed_moe_stream(packed)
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
    gemm1_beta: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    swiglu_limit: Optional[float] = None,
    silu_clamp_mode: Optional[str] = None,
    use_tp_all_gather_activation: bool = False,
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
        or use_tp_all_gather_activation
        or gemm1_alpha is not None
        or gemm1_beta is not None
        or gemm1_clamp_limit is not None
        or swiglu_limit is not None
        or silu_clamp_mode is not None
    ):
        return None
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    out = moe_bf16_w12bit(
        hidden_states,
        packed,
        topk_weights,
        topk_ids,
        routed_scaling_factor=scale,
        apply_router_weight_on_input=apply_router_weight_on_input,
    )
    if out is not None:
        _record_packed_moe_stream(packed)
    return out

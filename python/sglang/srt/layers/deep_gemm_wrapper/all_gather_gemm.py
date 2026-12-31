# SPDX-License-Identifier: Apache-2.0
"""Sail/PPU AllGather + GEMM and GEMM + ReduceScatter helpers for SP projections.

Supports two FP8 channelwise execution strategies selected by global token count:
- Small/decode M (32 <= M <= 512): inline BF16-to-FP8 ``deep_gemm.fp8_all_gather_gemm_nt``
  when the installed DeepGEMM library provides it, fusing local quantization,
  peer transfer, and GEMM inside a single kernel. Fixed-shape workspaces are
  created only during CUDA Graph capture warmup (``get_is_capture_mode()``) to
  avoid unbounded symmetric-memory growth in eager mode.
- Medium/large M (M >= 512, or when inline DeepGEMM AG+GEMM is unavailable):
  local per-token FP8 quantization on each rank's token shard followed by FP8
  AllGather (viewed as ``uint8`` for ``pynccl`` graph-capture compatibility,
  halving activation payload bytes) and dense ``gemm_nt_f8f8bf16``.

Also provides ``try_bf16_all_gather_gemm_nt`` and ``try_bf16_gemm_nt_reduce_scatter``
for BF16 sequence-parallel projections using DeepGEMM shared-capacity workspaces.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_disagg, get_exec, get_schedule, get_spec
from sglang.srt.utils import is_sail

logger = logging.getLogger(__name__)

_SUPPORTED_WORLDS = (2, 4, 8)
_FP8_INLINE_MIN_M = 32
_FP8_INLINE_MAX_M = 512
_FP8_INLINE_MAX_K = 8192
_FP8_LOCAL_QUANT_AG_MIN_M = 512
_BF16_AG_GEMM_DECODE_MIN_M = 32
_BF16_AG_GEMM_DECODE_MAX_M = 512
_BF16_AG_GEMM_PREFILL_MIN_M = 2048
# DeepGEMM BF16 GEMM+RS splits M into world_size rank chunks; below 64 rows per
# rank the BF16 MMA tile underutilizes compute and trails HGGC GEMM + pynccl RS
# inside CUDA Graphs. At m_local >= 64 (M >= 512 on TP8, including DFlash
# verify batches and all Prefill chunks), fused GEMM+RS wins decisively.
_BF16_GEMM_RS_MIN_LOCAL_M = 64
_WORKSPACE_MIN_INIT_CAPACITY = 4096
_WORKSPACE_DECODE_MIN_INIT_CAPACITY = 512
_WORKSPACE_MAX_HINT_CAPACITY = 16384

try:
    import deep_gemm as _deep_gemm
except ImportError:
    _deep_gemm = None

_fixed_fp8_workspaces: Dict[Tuple[int, int, int, int, int], Any] = {}
_bf16_workspaces: Dict[Tuple[int, int, int], Any] = {}
_gemm_rs_workspaces: Dict[Tuple[int, int, int], Any] = {}
# Retired workspaces kept alive until group teardown so previously captured
# CUDA graphs retain valid symmetric memory pointers: list of (group_id, ws).
_retired_workspaces: List[Tuple[int, Any]] = []
_workspace_last_stream: Dict[int, Any] = {}
_device_sm_counts: Dict[int, int] = {}


def has_deep_gemm_fp8_ag_gemm() -> bool:
    """Whether the installed DeepGEMM exposes fused FP8 AllGather + GEMM."""
    return bool(
        is_sail()
        and _deep_gemm is not None
        and hasattr(_deep_gemm, "fp8_all_gather_gemm_nt")
        and hasattr(_deep_gemm, "get_workspace_for_all_gather_gemm")
    )


def has_deep_gemm_bf16_ag_gemm() -> bool:
    """Whether the installed DeepGEMM exposes fused BF16 AllGather + GEMM."""
    return bool(
        is_sail()
        and _deep_gemm is not None
        and hasattr(_deep_gemm, "bf16_all_gather_gemm_nt")
        and hasattr(_deep_gemm, "get_workspace_for_all_gather_gemm")
    )


def has_deep_gemm_bf16_gemm_rs() -> bool:
    """Whether the installed DeepGEMM exposes fused BF16 GEMM + ReduceScatter."""
    return bool(
        is_sail()
        and _deep_gemm is not None
        and hasattr(_deep_gemm, "bf16_gemm_nt_reduce_scatter")
        and hasattr(_deep_gemm, "get_workspace_for_gemm_reduce_scatter")
    )


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _next_pow2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _is_tbo_enabled() -> bool:
    """Whether two-batch overlap is active (multi-stream concurrent microbatches)."""
    try:
        return bool(get_exec().overlap.enable_two_batch_overlap)
    except Exception:
        return False


def _initial_workspace_capacity(m_global: int) -> int:
    """Size shared-capacity BF16 workspaces from runtime config when available.

    - Disaggregated decode workers size from ``cuda_graph_config.decode.max_bs``
      times speculative draft tokens (floor 512) instead of prefill chunk sizes.
    - Prefill / colocate workers size from ``chunked_prefill_size`` (capped at
      16384 for the initial hint, floor 4096) so common decode + prefill shapes
      share one allocation without oversizing small-chunk deployments.
    - Standalone callers without a published runtime context fall back to 4096.
    """
    hint = _WORKSPACE_MIN_INIT_CAPACITY
    try:
        disagg_mode = getattr(get_disagg(), "disaggregation_mode", None)
        if disagg_mode == "decode":
            max_bs = getattr(get_exec().graph.cuda_graph_config.decode, "max_bs", 0)
            spec_tokens = getattr(get_spec(), "speculative_num_draft_tokens", 1) or 1
            hint = max(
                _WORKSPACE_DECODE_MIN_INIT_CAPACITY, int(max_bs or 0) * int(spec_tokens)
            )
        else:
            chunked = getattr(get_schedule(), "chunked_prefill_size", 0) or 0
            if chunked > 0:
                hint = max(_WORKSPACE_MIN_INIT_CAPACITY, int(chunked))
        hint = min(hint, _WORKSPACE_MAX_HINT_CAPACITY)
    except Exception:
        hint = _WORKSPACE_MIN_INIT_CAPACITY
    return _next_pow2(max(hint, m_global))


def _is_eplb_active() -> bool:
    """Whether background/overlapping EPLB transfers may run concurrently with forward.

    Synchronous non-incremental EPLB runs between steps and does not contend with
    forward kernels; async or incremental EPLB overlaps expert transfers and
    needs reserved SMs.
    """
    try:
        moe = get_exec().moe
    except Exception:
        return False
    if not (
        getattr(moe, "enable_eplb", False) or getattr(moe, "enable_eplb_async", False)
    ):
        return False
    algo = getattr(moe, "eplb_algorithm", None)
    if algo is not None and not getattr(moe, "enable_eplb_async", False):
        return str(algo).strip().lower() == "incremental"
    return True


def _get_device_sm_count(dev_idx: int) -> int:
    sm_count = _device_sm_counts.get(dev_idx)
    if sm_count is None:
        sm_count = int(torch.cuda.get_device_properties(dev_idx).multi_processor_count)
        _device_sm_counts[dev_idx] = sm_count
    return sm_count


def _eplb_sm_budget(device: torch.device) -> Optional[int]:
    if not _is_eplb_active():
        return None
    if (
        _deep_gemm is None
        or not hasattr(_deep_gemm, "get_num_sms")
        or not hasattr(_deep_gemm, "set_num_sms")
    ):
        return None
    reserved = max(int(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get()), 1)
    phys_sms = _get_device_sm_count(_device_index(device))
    return min(max(1, phys_sms - reserved), _deep_gemm.get_num_sms())


def _run_with_workspace_guards(
    ws: Any,
    device: torch.device,
    fn: Callable[[], None],
) -> None:
    """Run a shared-workspace DeepGEMM collective with stream-epoch & EPLB guards.

    1. Shared workspaces reuse device-side packet epochs across layers; serialize
       cross-stream access in eager mode via ``wait_stream`` while skipping
       cross-stream waits during CUDA Graph capture (avoiding
       ``cudaErrorStreamCaptureIsolation``).
    2. When async/incremental EPLB is active, reserve SMs so full-device fused
       collectives do not starve background expert transfers.
    """
    in_capture = torch.cuda.is_current_stream_capturing()
    ws_id = id(ws)
    stream = None
    if in_capture:
        _workspace_last_stream.pop(ws_id, None)
    elif device.type == "cuda":
        stream = torch.cuda.current_stream(device)
        last_stream = _workspace_last_stream.get(ws_id)
        if last_stream is not None and last_stream != stream:
            stream.wait_stream(last_stream)

    sm_budget = _eplb_sm_budget(device)
    if sm_budget is not None:
        orig_sms = _deep_gemm.get_num_sms()
        _deep_gemm.set_num_sms(sm_budget)
        try:
            fn()
        finally:
            _deep_gemm.set_num_sms(orig_sms)
    else:
        fn()

    if not in_capture and stream is not None:
        _workspace_last_stream[ws_id] = stream


def _get_fp8_inline_workspace(
    device_group,
    m_global: int,
    n_local: int,
    k: int,
    device: torch.device,
):
    dev_idx = _device_index(device)
    key = (id(device_group), m_global, n_local, k, dev_idx)
    ws = _fixed_fp8_workspaces.get(key)
    if ws is not None:
        return ws
    # Never allocate symmetric memory inside CUDA Graph capture, and create new
    # fixed-shape workspaces only during CUDA Graph capture warmup so arbitrary
    # eager batch sizes do not leak unbounded per-M symmetric allocations.
    if torch.cuda.is_current_stream_capturing() or not get_is_capture_mode():
        return None
    # Propagate allocation failures loudly rather than falling back per-rank
    # (which would diverge ranks between DeepGEMM spin-wait and NCCL).
    ws = _deep_gemm.get_workspace_for_all_gather_gemm(
        device_group,
        mode="channelwise",
        fixed_shape=(m_global, n_local, k),
    )
    _fixed_fp8_workspaces[key] = ws
    return ws


def _get_bf16_workspace(
    device_group,
    m_global: int,
    k: int,
    device: torch.device,
):
    dev_idx = _device_index(device)
    group_id = id(device_group)
    key = (group_id, k, dev_idx)
    ws = _bf16_workspaces.get(key)
    if ws is not None and m_global <= ws.num_max_rows:
        return ws
    if torch.cuda.is_current_stream_capturing():
        return None
    capacity = _initial_workspace_capacity(m_global)
    if ws is not None:
        # Keep previous symmetric allocations alive for any already-captured graphs.
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        _retired_workspaces.append((group_id, ws))
    ws = _deep_gemm.get_workspace_for_all_gather_gemm(
        device_group,
        num_max_rows=capacity,
        k=k,
        mode="bf16",
    )
    _bf16_workspaces[key] = ws
    return ws


def fp8_channelwise_all_gather_gemm_nt(
    x_shard: torch.Tensor,
    rhs: Tuple[torch.Tensor, torch.Tensor],
    out: torch.Tensor,
    *,
    group,
    allow_deep_gemm_inline: bool = True,
) -> torch.Tensor:
    """Compute AllGather(x_shard) @ rhs.T into ``out`` for FP8 channelwise weights.

    Args:
        x_shard: Contiguous or non-contiguous BF16 activation shard ``[M_local, K]``.
        rhs: Tuple ``(w_fp8 [N_local, K], w_scale [N_local, 1])``.
        out: Contiguous BF16 output tensor ``[M_local * world_size, N_local]``.
        group: SGLang GroupCoordinator owning ``world_size``, ``device_group``,
            and ``all_gather_into_tensor``.
        allow_deep_gemm_inline: Whether to try DeepGEMM inline BF16->FP8 fusion
            in the decode M range.
    """
    m_local, k = x_shard.shape
    world = group.world_size
    m_global = m_local * world
    n_local = rhs[0].shape[0]
    if m_local == 0:
        return out

    x_contig = x_shard.contiguous()

    # Path A (Decode / small M): fused inline BF16->FP8 AllGather+GEMM kernel.
    # Skip under TBO where two microbatch streams may overlap on one workspace.
    if (
        allow_deep_gemm_inline
        and not _is_tbo_enabled()
        and has_deep_gemm_fp8_ag_gemm()
        and world in _SUPPORTED_WORLDS
        and _FP8_INLINE_MIN_M <= m_global <= _FP8_INLINE_MAX_M
        and x_contig.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and n_local % 2 == 0
        and k % 512 == 0
        and 0 < k <= _FP8_INLINE_MAX_K
        and group.device_group is not None
    ):
        ws = _get_fp8_inline_workspace(
            group.device_group, m_global, n_local, k, x_contig.device
        )
        if ws is not None:
            _run_with_workspace_guards(
                ws,
                x_contig.device,
                lambda: _deep_gemm.fp8_all_gather_gemm_nt(
                    x_contig, rhs, out, workspace=ws
                ),
            )
            return out

    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import gemm_nt_f8f8bf16

    # Path B (Prefill / medium-large M): local per-token FP8 quantization on the
    # rank shard, then AllGather FP8 activations + FP32 scales + dense FP8 GEMM.
    # Halves activation AllGather bytes and cuts quantization work by 1/TP while
    # remaining bit-equivalent to gather-then-quantize (per-token quant is row-independent).
    # View FP8 activations as uint8 for AllGather: pynccl's ncclDataTypeEnum
    # lacks float8_e4m3fn and raises ValueError when active (e.g. CUDA Graph capture).
    if m_global >= _FP8_LOCAL_QUANT_AG_MIN_M and x_contig.dtype == torch.bfloat16:
        qa_shard, sa_shard = sglang_per_token_quant_fp8(x_contig)
        qa_full = qa_shard.new_empty((m_global, k))
        sa_full = sa_shard.new_empty((m_global, sa_shard.shape[1]))
        group.all_gather_into_tensor(
            qa_full.view(torch.uint8), qa_shard.view(torch.uint8)
        )
        group.all_gather_into_tensor(sa_full, sa_shard)
        gemm_nt_f8f8bf16((qa_full, sa_full), rhs, out)
        return out

    # Path C (Tiny M or unsupported dtype): gather BF16 then quantize + dense GEMM.
    x_full = x_contig.new_empty((m_global, k))
    group.all_gather_into_tensor(x_full, x_contig)
    gemm_nt_f8f8bf16(sglang_per_token_quant_fp8(x_full), rhs, out)
    return out


def _bf16_m_eligible(m_global: int, *, include_decode: bool) -> bool:
    if m_global >= _BF16_AG_GEMM_PREFILL_MIN_M:
        return True
    if (
        include_decode
        and _BF16_AG_GEMM_DECODE_MIN_M <= m_global <= _BF16_AG_GEMM_DECODE_MAX_M
    ):
        return True
    return False


def try_bf16_all_gather_gemm_nt(
    x_shard: torch.Tensor,
    weight: torch.Tensor,
    *,
    group,
    num_tokens: Optional[int] = None,
    include_decode: bool = False,
) -> Optional[torch.Tensor]:
    """Try DeepGEMM BF16 AllGather+GEMM for SP input projections.

    Returns ``[num_tokens or M_global, N_local]`` BF16 output on hit, or ``None``
    to let the caller fall back to plain AllGather + GEMM.
    """
    if _is_tbo_enabled() or not has_deep_gemm_bf16_ag_gemm():
        return None
    world = group.world_size
    if world not in _SUPPORTED_WORLDS or group.device_group is None:
        return None
    if x_shard.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x_shard.ndim != 2 or weight.ndim != 2:
        return None
    m_local, k = x_shard.shape
    n_local, w_k = weight.shape
    if w_k != k or k % 64 != 0 or m_local == 0:
        return None
    m_global = m_local * world
    if not _bf16_m_eligible(m_global, include_decode=include_decode):
        return None
    ws = _get_bf16_workspace(group.device_group, m_global, k, x_shard.device)
    if ws is None:
        return None
    x_contig = x_shard.contiguous()
    w_contig = weight.contiguous()
    out = x_contig.new_empty((m_global, n_local))
    _run_with_workspace_guards(
        ws,
        x_contig.device,
        lambda: _deep_gemm.bf16_all_gather_gemm_nt(
            x_contig, w_contig, out, workspace=ws
        ),
    )
    return out if num_tokens is None else out[:num_tokens]


def _get_gemm_rs_workspace(
    device_group,
    m_global: int,
    n_cols: int,
    device: torch.device,
):
    dev_idx = _device_index(device)
    group_id = id(device_group)
    key = (group_id, n_cols, dev_idx)
    ws = _gemm_rs_workspaces.get(key)
    if ws is not None and m_global <= ws.num_max_rows:
        return ws
    # Never allocate symmetric memory inside CUDA Graph capture.
    if torch.cuda.is_current_stream_capturing():
        return None
    capacity = _initial_workspace_capacity(m_global)
    if ws is not None:
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        _retired_workspaces.append((group_id, ws))
    ws = _deep_gemm.get_workspace_for_gemm_reduce_scatter(
        device_group,
        capacity,
        n_cols,
    )
    _gemm_rs_workspaces[key] = ws
    return ws


def try_bf16_gemm_nt_reduce_scatter(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    group,
) -> Optional[torch.Tensor]:
    """Try DeepGEMM BF16 GEMM + ReduceScatter for RowParallelLinear.

    Computes ``ReduceScatter(x[M, K_local] @ weight[N, K_local].T)`` into a
    contiguous BF16 ``[M // world, N]`` shard, or returns ``None`` for fallback.
    """
    if _is_tbo_enabled() or not has_deep_gemm_bf16_gemm_rs():
        return None
    world = group.world_size
    if world not in _SUPPORTED_WORLDS or group.device_group is None:
        return None
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return None
    if x.ndim != 2 or weight.ndim != 2:
        return None
    m_global, k_local = x.shape
    n_cols, w_k = weight.shape
    if (
        w_k != k_local
        or m_global <= 0
        or m_global % world != 0
        or (m_global // world) < _BF16_GEMM_RS_MIN_LOCAL_M
        or n_cols <= 0
        or n_cols % 16 != 0
        or k_local <= 0
    ):
        return None
    ws = _get_gemm_rs_workspace(group.device_group, m_global, n_cols, x.device)
    if ws is None:
        return None
    x_contig = x.contiguous()
    w_contig = weight.contiguous()
    out = x_contig.new_empty((m_global // world, n_cols))
    _run_with_workspace_guards(
        ws,
        x_contig.device,
        lambda: _deep_gemm.bf16_gemm_nt_reduce_scatter(
            x_contig, w_contig, out, workspace=ws
        ),
    )
    return out


def close_all_gather_gemm_workspaces(device_group=None) -> None:
    """Collectively close cached AG+GEMM and GEMM+RS workspaces.

    When ``device_group`` is given, closes only workspaces bound to that
    process group (called from ``GroupCoordinator.destroy`` before tearing down
    the underlying NCCL/PCCL process group). When ``None``, closes all cached
    workspaces across all groups.
    """
    if device_group is None:
        all_ws = (
            list(_fixed_fp8_workspaces.values())
            + list(_bf16_workspaces.values())
            + list(_gemm_rs_workspaces.values())
            + [ws for _, ws in _retired_workspaces]
        )
        _fixed_fp8_workspaces.clear()
        _bf16_workspaces.clear()
        _gemm_rs_workspaces.clear()
        _retired_workspaces.clear()
        _workspace_last_stream.clear()
    else:
        target_gid = id(device_group)
        all_ws = []
        for cache in (_fixed_fp8_workspaces, _bf16_workspaces, _gemm_rs_workspaces):
            for k in [k for k in cache if k[0] == target_gid]:
                ws = cache.pop(k)
                _workspace_last_stream.pop(id(ws), None)
                all_ws.append(ws)
        remaining_retired = []
        for gid, ws in _retired_workspaces:
            if gid == target_gid:
                _workspace_last_stream.pop(id(ws), None)
                all_ws.append(ws)
            else:
                remaining_retired.append((gid, ws))
        _retired_workspaces[:] = remaining_retired
    for ws in all_ws:
        if hasattr(ws, "close"):
            try:
                ws.close()
            except Exception:
                pass

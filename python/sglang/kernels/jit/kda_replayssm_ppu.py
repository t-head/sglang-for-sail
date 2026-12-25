"""PPU0015 KDA compact verification and accepted-prefix state recovery."""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)


@dataclass
class _LazyCommitTable:
    pending_accept: torch.Tensor
    pending_track: torch.Tensor
    pending_track_step: torch.Tensor
    compact_slots: torch.Tensor
    compact_accepts: torch.Tensor
    compact_tracks: torch.Tensor
    compact_track_steps: torch.Tensor
    compact_count: torch.Tensor
    _pending_accept_buf: torch.Tensor
    _pending_track_buf: torch.Tensor
    _pending_track_step_buf: torch.Tensor
    temporal: Optional[torch.Tensor] = None
    correction: Optional[torch.Tensor] = None
    normkey: Optional[torch.Tensor] = None
    decay: Optional[torch.Tensor] = None
    has_pending: bool = False
    ring_mutated_by_lazy_verify: bool = False


@dataclass
class _SailKdaReplaySsmState:
    """Runtime-owned KDA ReplaySSM lazy-commit scratch and async-commit registries.

    Stored on ``runtime_context.get_resources().sail_kda_replayssm_state`` so
    sequential runtime rebuilds drain pending commits and release all GPU
    scratch and pool tensor references on ``reset_context()``.
    """

    lazy_commit_tables: dict[tuple[int, int, int], _LazyCommitTable] = field(
        default_factory=dict
    )
    has_pending_lazy_commit: dict[int, bool] = field(default_factory=dict)
    last_verify_lazy: dict[int, bool] = field(default_factory=dict)
    ring_mutated_by_lazy_verify: dict[int, bool] = field(default_factory=dict)
    lazy_verify_call_count: dict[int, int] = field(default_factory=dict)
    captured_graph_is_lazy: dict[tuple[int, int], bool] = field(default_factory=dict)
    commit_streams: dict[int, Any] = field(default_factory=dict)
    pending_commit_events: dict[int, Any] = field(default_factory=dict)

    def reset(self) -> None:
        """Drain pending async/lazy KDA commits and release all GPU tensor refs."""
        capturing = bool(
            torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        )
        if not capturing:
            for dev_idx in list(self.pending_commit_events):
                ev = self.pending_commit_events.pop(dev_idx, None)
                if ev is not None and torch.cuda.is_available():
                    try:
                        torch.cuda.current_stream(dev_idx).wait_event(ev)
                    except RuntimeError as exc:
                        logger.debug(
                            "Ignoring KDA commit event wait error during context reset: %s",
                            exc,
                        )
            for dev_idx in [
                d
                for d, pending in list(self.has_pending_lazy_commit.items())
                if pending
            ]:
                if not self.ring_mutated_by_lazy_verify.get(dev_idx, False):
                    try:
                        flush_pending_kda_commit(dev_idx)
                    except RuntimeError as exc:
                        logger.debug(
                            "Ignoring KDA lazy-commit flush error during context reset: %s",
                            exc,
                        )
        for tbl in self.lazy_commit_tables.values():
            tbl.has_pending = False
            tbl.ring_mutated_by_lazy_verify = False
            tbl.temporal = None
            tbl.correction = None
            tbl.normkey = None
            tbl.decay = None
        self.lazy_commit_tables.clear()
        self.has_pending_lazy_commit.clear()
        self.last_verify_lazy.clear()
        self.ring_mutated_by_lazy_verify.clear()
        self.lazy_verify_call_count.clear()
        self.captured_graph_is_lazy.clear()
        self.pending_commit_events.clear()
        self.commit_streams.clear()


def _peek_kda_state() -> Optional[_SailKdaReplaySsmState]:
    from sglang.srt.runtime_context import get_resources

    return get_resources().sail_kda_replayssm_state


def get_kda_replayssm_state() -> _SailKdaReplaySsmState:
    from sglang.srt.runtime_context import get_resources

    resources = get_resources()
    state = resources.sail_kda_replayssm_state
    if state is None:
        state = _SailKdaReplaySsmState()
        resources.sail_kda_replayssm_state = state
    return state


def has_any_pending_lazy_commit() -> bool:
    state = _peek_kda_state()
    return state is not None and bool(state.has_pending_lazy_commit)


def _is_pp_gt_1() -> bool:
    try:
        from sglang.srt.runtime_context import get_parallel

        return get_parallel().pp_size > 1
    except Exception:
        return False


def kda_fused_lazy_commit_enabled() -> bool:
    """Whether fused lazy-commit into next-step TC-WY verify is enabled."""
    from sglang.srt.environ import envs

    if not envs.SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT.get():
        return False
    if envs.SGLANG_SAIL_KDA_VERIFY_TC_WY.get() <= 0:
        return False
    if _is_pp_gt_1():
        return False
    return True


def kda_selective_slot_flush_enabled() -> bool:
    """Whether per-slot selective flush is used for KDA lazy-commit slot ops."""
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_KDA_SELECTIVE_SLOT_FLUSH.get()


def kda_fused_lazy_commit_min_bs() -> int:
    """Minimum padded verify batch size for fused lazy-commit.

    Small batches (e.g. bs <= 16) under-fill compute units under the higher
    register pressure of fused lazy-commit, whereas bs >= 24 benefit strongly
    from eliminating the second full-state HBM read.
    """
    from sglang.srt.environ import envs

    return max(1, int(envs.SGLANG_SAIL_KDA_FUSED_LAZY_COMMIT_MIN_BS.get()))


def set_last_verify_lazy(device, enabled: bool) -> None:
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        get_kda_replayssm_state().last_verify_lazy[dev_idx] = bool(enabled)


def clear_last_verify_lazy(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.last_verify_lazy.clear()
        return
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        state.last_verify_lazy.pop(dev_idx, None)


def get_last_verify_lazy(device) -> Optional[bool]:
    state = _peek_kda_state()
    if state is None:
        return None
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is None:
        return None
    return state.last_verify_lazy.get(dev_idx)


def set_ring_mutated_by_lazy_verify(
    device,
    mutated: bool,
    *,
    temporal: Optional[torch.Tensor] = None,
) -> None:
    dev_idx = _resolve_cuda_dev_idx(
        device
        if device is not None
        else (temporal.device if temporal is not None else None)
    )
    if dev_idx is None:
        return
    flag = bool(mutated)
    state = _peek_kda_state()
    if state is None:
        if not flag:
            return
        state = get_kda_replayssm_state()
    target_ptr = (
        int(temporal.untyped_storage().data_ptr()) if temporal is not None else None
    )
    for (k_dev, k_ptr, _), tbl in state.lazy_commit_tables.items():
        if k_dev != dev_idx:
            continue
        if target_ptr is None or k_ptr == target_ptr:
            tbl.ring_mutated_by_lazy_verify = flag
    if flag:
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and tbl.has_pending and tbl.ring_mutated_by_lazy_verify
            for (k_dev, _, _), tbl in state.lazy_commit_tables.items()
        )
    elif target_ptr is None:
        state.ring_mutated_by_lazy_verify[dev_idx] = False
    else:
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and tbl.has_pending and tbl.ring_mutated_by_lazy_verify
            for (k_dev, _, _), tbl in state.lazy_commit_tables.items()
        )


def is_lazy_verify_ring_mutated(
    device=None,
    *,
    temporal: Optional[torch.Tensor] = None,
) -> bool:
    state = _peek_kda_state()
    if state is None:
        return False
    dev_idx = _resolve_cuda_dev_idx(
        device
        if device is not None
        else (temporal.device if temporal is not None else None)
    )
    if dev_idx is None:
        return False
    if temporal is not None:
        target_ptr = int(temporal.untyped_storage().data_ptr())
        for (k_dev, k_ptr, _), tbl in state.lazy_commit_tables.items():
            if (
                k_dev == dev_idx
                and k_ptr == target_ptr
                and tbl.ring_mutated_by_lazy_verify
            ):
                return True
        return False
    return bool(state.ring_mutated_by_lazy_verify.get(dev_idx, False))


def get_lazy_verify_call_count(device=None) -> int:
    state = _peek_kda_state()
    if state is None:
        return 0
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is None:
        return 0
    return int(state.lazy_verify_call_count.get(dev_idx, 0))


def reset_lazy_verify_call_count(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.lazy_verify_call_count.clear()
        return
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        state.lazy_verify_call_count[dev_idx] = 0


def set_captured_graph_is_lazy(device, batch_size: int, is_lazy: bool) -> None:
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is not None:
        get_kda_replayssm_state().captured_graph_is_lazy[(dev_idx, int(batch_size))] = (
            bool(is_lazy)
        )


def get_captured_graph_is_lazy(device, batch_size: int) -> Optional[bool]:
    state = _peek_kda_state()
    if state is None:
        return None
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is None:
        return None
    return state.captured_graph_is_lazy.get((dev_idx, int(batch_size)))


def clear_captured_graph_lazy_state(device=None) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if device is None:
        state.captured_graph_is_lazy.clear()
        return
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is None:
        return
    for key in [k for k in state.captured_graph_is_lazy if k[0] == dev_idx]:
        state.captured_graph_is_lazy.pop(key, None)


def is_kda_lazy_verify_eligible(
    *,
    batch_size: int,
    in_capture: bool = False,
    rewritten_idle: bool = False,
    topk: int = 0,
    is_target_verify: bool = True,
    ragged_verify_layout=None,
    retrieve_parent_token=None,
    verify_backend=None,
    ssm_states: Optional[torch.Tensor] = None,
    native_correction: Optional[torch.Tensor] = None,
    require_native_correction: bool = False,
    draft_token_num: Optional[int] = None,
    require_draft_token_num: bool = False,
    ring_len: Optional[int] = None,
    lower_bound: Optional[float] = None,
    check_lower_bound: bool = False,
    q: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dt_f32: Optional[torch.Tensor] = None,
    device=None,
    check_captured_graph: bool = False,
    allow_lazy: bool = True,
) -> bool:
    """Single deterministic eligibility predicate for fused KDA lazy-verify.

    Shared across pre-verify metadata setup, per-layer KDA backend safety
    checks, and the native PPU verify wrapper so all layers in a verify pass
    (and pre/post-verify hooks) agree on whether fused lazy-verify will run.
    """
    if (
        not allow_lazy
        or in_capture
        or rewritten_idle
        or topk > 1
        or not is_target_verify
        or ragged_verify_layout is not None
        or retrieve_parent_token is not None
    ):
        return False
    if not is_sail() or _is_pp_gt_1():
        return False
    if require_native_correction and native_correction is None:
        return False
    if check_captured_graph:
        dev = device
        if dev is None and ssm_states is not None:
            dev = ssm_states.device
        captured = get_captured_graph_is_lazy(dev, int(batch_size))
        if captured is not None:
            return captured
    if not kda_fused_lazy_commit_enabled():
        return False
    if int(batch_size) < kda_fused_lazy_commit_min_bs():
        return False
    if verify_backend is not None and not verify_backend.is_flashkda():
        return False
    if require_draft_token_num and draft_token_num is None:
        return False
    if draft_token_num is not None and not (1 <= int(draft_token_num) <= 8):
        return False
    if native_correction is not None:
        if ring_len is None:
            ring_len = int(native_correction.shape[-2])
        if (native_correction.data_ptr() % 16) != 0:
            return False
    if ring_len is not None and not (1 <= int(ring_len) <= 8):
        return False
    if ssm_states is not None:
        if (
            not ssm_states.is_cuda
            or ssm_states.dtype != torch.bfloat16
            or ssm_states.ndim < 4
            or ssm_states.shape[-1] != 128
            or ssm_states.shape[-2] != 128
            or (ssm_states.data_ptr() % 16) != 0
        ):
            return False
    if check_lower_bound and lower_bound is None:
        return False
    if q is not None:
        if q.ndim != 4 or q.shape[0] != 1 or q.shape[3] != 128:
            return False
    if out is not None and (out.data_ptr() % 16) != 0:
        return False
    if dt_f32 is not None and (dt_f32.data_ptr() % 16) != 0:
        return False
    return True


def _resolve_cuda_dev_idx(device=None) -> Optional[int]:
    if device is None:
        if not torch.cuda.is_available():
            return None
        return torch.cuda.current_device()
    if isinstance(device, int):
        return device
    dev = torch.device(device)
    if dev.type != "cuda":
        return None
    if dev.index is not None:
        return dev.index
    if not torch.cuda.is_available():
        return None
    return torch.cuda.current_device()


def _refresh_device_pending_flag(dev_idx: int) -> None:
    state = _peek_kda_state()
    if state is None:
        return
    if any(
        k_dev == dev_idx and tbl.has_pending
        for (k_dev, _, _), tbl in state.lazy_commit_tables.items()
    ):
        state.has_pending_lazy_commit[dev_idx] = True
    else:
        state.has_pending_lazy_commit.pop(dev_idx, None)


def get_or_create_lazy_commit_table(
    temporal_tensor: torch.Tensor,
    num_slots: Optional[int] = None,
    *,
    reset: bool = False,
) -> Optional[_LazyCommitTable]:
    """Return static per-pool lazy-commit tables keyed by (dev, storage_ptr, slots).

    All layers of a pool share one underlying storage pointer, so both the
    all-layers tensor ``[Layers, Slots, H, 128, 128]`` and per-layer views
    ``[Slots, H, 128, 128]`` resolve to the exact same static GPU buffers
    (safe for CUDA Graph capture and replay).
    """
    dev = temporal_tensor.device
    if dev.type != "cuda":
        return None
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if num_slots is None:
        slots = int(
            temporal_tensor.shape[1]
            if temporal_tensor.ndim == 5
            else temporal_tensor.shape[0]
        )
    else:
        slots = int(num_slots)
    key = (dev_idx, int(temporal_tensor.untyped_storage().data_ptr()), slots)
    state = get_kda_replayssm_state()
    tbl = state.lazy_commit_tables.get(key)
    if tbl is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        # Allocate 1 trailing sentinel element so sync-free slot clearing can
        # route pad/invalid slot indices to index `slots` without touching slot 0.
        pending_accept_buf = torch.zeros((slots + 1,), dtype=torch.int32, device=dev)
        pending_track_buf = torch.full((slots + 1,), -1, dtype=torch.int32, device=dev)
        pending_track_step_buf = torch.full(
            (slots + 1,), -1, dtype=torch.int32, device=dev
        )
        tbl = _LazyCommitTable(
            pending_accept=pending_accept_buf[:slots],
            pending_track=pending_track_buf[:slots],
            pending_track_step=pending_track_step_buf[:slots],
            compact_slots=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_accepts=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_tracks=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_track_steps=torch.empty((slots,), dtype=torch.int32, device=dev),
            compact_count=torch.zeros((1,), dtype=torch.int32, device=dev),
            _pending_accept_buf=pending_accept_buf,
            _pending_track_buf=pending_track_buf,
            _pending_track_step_buf=pending_track_step_buf,
        )
        state.lazy_commit_tables[key] = tbl
    elif reset and not torch.cuda.is_current_stream_capturing():
        tbl._pending_accept_buf.zero_()
        tbl._pending_track_buf.fill_(-1)
        tbl._pending_track_step_buf.fill_(-1)
        tbl.has_pending = False
        tbl.ring_mutated_by_lazy_verify = False
        tbl.temporal = None
        tbl.correction = None
        tbl.normkey = None
        tbl.decay = None
        _refresh_device_pending_flag(dev_idx)
        state.last_verify_lazy[dev_idx] = False
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and t.ring_mutated_by_lazy_verify
            for (k_dev, _, _), t in state.lazy_commit_tables.items()
        )
    return tbl


def clear_pending_lazy_commit_slots(
    device=None,
    *,
    temporal: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
    reset_all: bool = False,
) -> None:
    """Clear pending lazy-commit entries for freed/reused slots or full pool reset."""
    state = _peek_kda_state()
    if state is None or not state.lazy_commit_tables:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    dev_idx = _resolve_cuda_dev_idx(
        device
        if device is not None
        else (temporal.device if temporal is not None else None)
    )
    if dev_idx is None:
        return
    target_ptr = (
        int(temporal.untyped_storage().data_ptr()) if temporal is not None else None
    )
    matching = [
        tbl
        for (k_dev, k_ptr, _), tbl in list(state.lazy_commit_tables.items())
        if k_dev == dev_idx and (target_ptr is None or k_ptr == target_ptr)
    ]
    if not matching:
        return
    if reset_all:
        for tbl in matching:
            tbl._pending_accept_buf.zero_()
            tbl._pending_track_buf.fill_(-1)
            tbl._pending_track_step_buf.fill_(-1)
            tbl.has_pending = False
            tbl.ring_mutated_by_lazy_verify = False
            tbl.temporal = None
            tbl.correction = None
            tbl.normkey = None
            tbl.decay = None
        _refresh_device_pending_flag(dev_idx)
        state.last_verify_lazy[dev_idx] = False
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and t.ring_mutated_by_lazy_verify
            for (k_dev, _, _), t in state.lazy_commit_tables.items()
        )
        return
    if slots is None or slots.numel() == 0:
        return
    for tbl in matching:
        num_slots = int(tbl.pending_accept.shape[0])
        idx = slots.to(device=tbl.pending_accept.device, dtype=torch.int64).reshape(-1)
        safe_idx = torch.where((idx >= 0) & (idx < num_slots), idx, num_slots)
        tbl._pending_accept_buf.index_fill_(0, safe_idx, 0)
        tbl._pending_track_buf.index_fill_(0, safe_idx, -1)
        tbl._pending_track_step_buf.index_fill_(0, safe_idx, -1)


def can_use_fused_lazy_commit(
    temporal: torch.Tensor,
    correction: Optional[torch.Tensor],
    ring_len: int,
) -> bool:
    return (
        is_sail()
        and kda_fused_lazy_commit_enabled()
        and correction is not None
        and temporal.is_cuda
        and temporal.dtype == torch.bfloat16
        and temporal.ndim >= 4
        and temporal.shape[-1] == 128
        and temporal.shape[-2] == 128
        and 1 <= int(ring_len) <= 8
        and (temporal.data_ptr() % 16) == 0
        and (correction.data_ptr() % 16) == 0
    )


def has_pending_lazy_commit(device=None) -> bool:
    state = _peek_kda_state()
    if state is None or not state.has_pending_lazy_commit:
        return False
    dev_idx = _resolve_cuda_dev_idx(device)
    if dev_idx is None:
        return False
    return bool(state.has_pending_lazy_commit.get(dev_idx, False))


@cache_once
def _jit_module():
    if not is_sail() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("Native KDA ReplaySSM requires PPU0015")
    return load_jit(
        "kda_replayssm_ppu",
        cuda_files=["attention/kda_replayssm_ppu.cuh"],
        cuda_wrappers=[
            ("verify", "replay_verify"),
            ("verify_fast_bf16", "replay_verify_fast_bf16"),
            ("verify_lazy", "replay_verify_lazy"),
            ("verify_lazy_fast_bf16", "replay_verify_lazy_fast_bf16"),
            ("verify_snapshot", "replay_verify_snapshot"),
            ("commit", "replay_commit"),
            ("commit_track", "replay_commit_track"),
            ("record_pending", "replay_record_pending"),
            ("record_pending_track", "replay_record_pending_track"),
            ("flush_pending", "replay_flush_pending"),
            ("flush_pending_slots", "replay_flush_pending_slots"),
        ],
        extra_cuda_cflags=["--use_fast_math", "--no-simt"],
    )


@register_custom_op(mutates_args=["correction", "key", "decay", "out"])
def _verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float,
) -> None:
    _jit_module().verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        correction,
        key,
        decay,
        out,
        lower_bound,
    )


@register_custom_op(mutates_args=["correction", "key", "decay", "out"])
def _verify_fast_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    out: torch.Tensor,
    lower_bound: float,
) -> None:
    _jit_module().verify_fast_bf16(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        correction,
        key,
        decay,
        out,
        lower_bound,
    )


@register_custom_op(mutates_args=["state", "correction", "key", "decay", "out"])
def _verify_lazy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    out: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    lower_bound: float,
) -> None:
    _jit_module().verify_lazy(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        correction,
        key,
        decay,
        out,
        pending_accept,
        pending_track,
        pending_track_step,
        lower_bound,
    )


@register_custom_op(mutates_args=["state", "correction", "key", "decay", "out"])
def _verify_lazy_fast_bf16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    out: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    lower_bound: float,
) -> None:
    _jit_module().verify_lazy_fast_bf16(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        state,
        indices,
        correction,
        key,
        decay,
        out,
        pending_accept,
        pending_track,
        pending_track_step,
        lower_bound,
    )


@register_custom_op(
    mutates_args=["pending_accept", "pending_track", "pending_track_step"]
)
def _record_pending(
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    ring_len: int,
) -> None:
    _jit_module().record_pending(
        pending_accept,
        pending_track,
        pending_track_step,
        indices,
        accepts,
        int(ring_len),
    )


@register_custom_op(
    mutates_args=["pending_accept", "pending_track", "pending_track_step"]
)
def _record_pending_track(
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: torch.Tensor,
    steps: torch.Tensor,
    ring_len: int,
) -> None:
    _jit_module().record_pending_track(
        pending_accept,
        pending_track,
        pending_track_step,
        indices,
        accepts,
        tracks,
        steps,
        int(ring_len),
    )


@register_custom_op(
    mutates_args=[
        "state",
        "pending_accept",
        "pending_track",
        "pending_track_step",
        "compact_slots",
        "compact_accepts",
        "compact_tracks",
        "compact_track_steps",
        "compact_count",
    ]
)
def _flush_pending(
    state: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    compact_slots: torch.Tensor,
    compact_accepts: torch.Tensor,
    compact_tracks: torch.Tensor,
    compact_track_steps: torch.Tensor,
    compact_count: torch.Tensor,
) -> None:
    _jit_module().flush_pending(
        state,
        correction,
        key,
        decay,
        pending_accept,
        pending_track,
        pending_track_step,
        compact_slots,
        compact_accepts,
        compact_tracks,
        compact_track_steps,
        compact_count,
    )


@register_custom_op(
    mutates_args=[
        "state",
        "pending_accept",
        "pending_track",
        "pending_track_step",
        "compact_slots",
        "compact_accepts",
        "compact_tracks",
        "compact_track_steps",
        "compact_count",
    ]
)
def _flush_pending_slots(
    state: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    pending_accept: torch.Tensor,
    pending_track: torch.Tensor,
    pending_track_step: torch.Tensor,
    target_slots: torch.Tensor,
    compact_slots: torch.Tensor,
    compact_accepts: torch.Tensor,
    compact_tracks: torch.Tensor,
    compact_track_steps: torch.Tensor,
    compact_count: torch.Tensor,
) -> None:
    _jit_module().flush_pending_slots(
        state,
        correction,
        key,
        decay,
        pending_accept,
        pending_track,
        pending_track_step,
        target_slots,
        compact_slots,
        compact_accepts,
        compact_tracks,
        compact_track_steps,
        compact_count,
    )


def record_pending_lazy_commit(
    *,
    temporal: torch.Tensor,
    correction: torch.Tensor,
    normkey: torch.Tensor,
    decay: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
) -> _LazyCommitTable:
    if (tracks is None) != (steps is None):
        raise ValueError("ReplaySSM track indices and steps must be paired")
    tbl = get_or_create_lazy_commit_table(temporal, num_slots=temporal.shape[1])
    if tbl is None:
        raise RuntimeError(
            "Lazy-commit table could not be allocated during CUDA Graph capture"
        )
    ring_len = int(correction.shape[-2])
    idx_i32 = (
        indices
        if indices.dtype == torch.int32 and indices.is_contiguous()
        else indices.to(torch.int32).contiguous()
    )
    acc_i32 = (
        accepts
        if accepts.dtype == torch.int32 and accepts.is_contiguous()
        else accepts.to(torch.int32).contiguous()
    )
    if tracks is None:
        _record_pending(
            tbl.pending_accept,
            tbl.pending_track,
            tbl.pending_track_step,
            idx_i32,
            acc_i32,
            ring_len,
        )
    else:
        tr_i32 = (
            tracks
            if tracks.dtype == torch.int32 and tracks.is_contiguous()
            else tracks.to(torch.int32).contiguous()
        )
        st_i32 = (
            steps
            if steps.dtype == torch.int32 and steps.is_contiguous()
            else steps.to(torch.int32).contiguous()
        )
        _record_pending_track(
            tbl.pending_accept,
            tbl.pending_track,
            tbl.pending_track_step,
            idx_i32,
            acc_i32,
            tr_i32,
            st_i32,
            ring_len,
        )
    tbl.temporal = temporal
    tbl.correction = correction
    tbl.normkey = normkey
    tbl.decay = decay
    tbl.has_pending = True
    tbl.ring_mutated_by_lazy_verify = False
    dev_idx = _resolve_cuda_dev_idx(temporal.device)
    if dev_idx is not None:
        state = get_kda_replayssm_state()
        state.has_pending_lazy_commit[dev_idx] = True
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and t.has_pending and t.ring_mutated_by_lazy_verify
            for (k_dev, _, _), t in state.lazy_commit_tables.items()
        )
    return tbl


_MAX_SELECTIVE_FLUSH_SLOTS = 256
_INT_DTYPES = (
    torch.int8,
    torch.uint8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def coerce_integer_slot_indices(slots) -> Optional[torch.Tensor]:
    """Return a 1D integer Tensor of slot IDs, or None for masks/slices/non-integers.

    Returning None signals callers to fall back to a safe full-pool flush rather
    than misinterpreting a boolean mask (e.g. ``torch.bool``) as slot IDs 0/1.
    """
    if slots is None or isinstance(slots, bool):
        return None
    if isinstance(slots, torch.Tensor):
        if slots.dtype not in _INT_DTYPES:
            return None
        return slots.reshape(-1)
    if isinstance(slots, int):
        return torch.tensor([slots], dtype=torch.int64)
    if isinstance(slots, (list, tuple)):
        flat: list[int] = []
        for elem in slots:
            if isinstance(elem, bool):
                return None
            if isinstance(elem, int):
                flat.append(elem)
            elif isinstance(elem, torch.Tensor):
                if elem.dtype not in _INT_DTYPES or elem.numel() != 1:
                    return None
                flat.append(int(elem.item()))
            else:
                return None
        return torch.tensor(flat, dtype=torch.int64)
    return None


def flush_pending_kda_commit(
    device=None,
    *,
    temporal: Optional[torch.Tensor] = None,
    slots: Optional[torch.Tensor] = None,
) -> None:
    """Commit pending lazy KDA updates on ``device`` (0-cost check when idle).

    When ``temporal`` is supplied, only the pool backed by ``temporal``'s
    storage is checked/flushed so unrelated pools on the same device are not
    disturbed. When ``slots`` is also supplied (integer slot IDs with
    ``<= 256`` elements and selective flush enabled), ONLY pending entries whose
    active slot OR ``pending_track`` target intersects ``slots`` are flushed,
    preserving fused lazy-commit for all other active requests in the batch.
    Boolean masks or non-integer indexers fall back safely to a full flush.
    """
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    dev_idx = _resolve_cuda_dev_idx(
        device
        if device is not None
        else (temporal.device if temporal is not None else None)
    )
    if dev_idx is None:
        return

    use_selective = False
    slot_vec: Optional[torch.Tensor] = None
    if slots is not None and kda_selective_slot_flush_enabled():
        slot_vec = coerce_integer_slot_indices(slots)
        if slot_vec is not None:
            if slot_vec.numel() == 0:
                return
            if slot_vec.numel() <= _MAX_SELECTIVE_FLUSH_SLOTS:
                use_selective = True

    state = _peek_kda_state()
    if state is None:
        return

    if temporal is None:
        if not state.has_pending_lazy_commit.get(dev_idx, False):
            if not use_selective:
                for (k_dev, _, _), tbl in list(state.lazy_commit_tables.items()):
                    if k_dev == dev_idx:
                        tbl.ring_mutated_by_lazy_verify = False
                state.last_verify_lazy[dev_idx] = False
                state.ring_mutated_by_lazy_verify[dev_idx] = False
            return
        for (k_dev, _, _), tbl in list(state.lazy_commit_tables.items()):
            if k_dev == dev_idx and tbl.has_pending and tbl.ring_mutated_by_lazy_verify:
                raise RuntimeError(
                    "Cannot flush prior-generation pending KDA commits after fused "
                    "lazy-verify has already mutated the ReplaySSM ring buffer; "
                    "complete record_pending_lazy_commit for the current generation first."
                )
        for (k_dev, _, _), tbl in list(state.lazy_commit_tables.items()):
            if k_dev != dev_idx or not tbl.has_pending:
                continue
            if (
                tbl.temporal is not None
                and tbl.correction is not None
                and tbl.normkey is not None
                and tbl.decay is not None
            ):
                if use_selective and slot_vec is not None:
                    targets_i32 = slot_vec.to(
                        device=tbl.pending_accept.device, dtype=torch.int32
                    ).contiguous()
                    _flush_pending_slots(
                        tbl.temporal,
                        tbl.correction,
                        tbl.normkey,
                        tbl.decay,
                        tbl.pending_accept,
                        tbl.pending_track,
                        tbl.pending_track_step,
                        targets_i32,
                        tbl.compact_slots,
                        tbl.compact_accepts,
                        tbl.compact_tracks,
                        tbl.compact_track_steps,
                        tbl.compact_count,
                    )
                else:
                    _flush_pending(
                        tbl.temporal,
                        tbl.correction,
                        tbl.normkey,
                        tbl.decay,
                        tbl.pending_accept,
                        tbl.pending_track,
                        tbl.pending_track_step,
                        tbl.compact_slots,
                        tbl.compact_accepts,
                        tbl.compact_tracks,
                        tbl.compact_track_steps,
                        tbl.compact_count,
                    )
            if not use_selective:
                tbl.has_pending = False
                tbl.ring_mutated_by_lazy_verify = False
                tbl.temporal = None
                tbl.correction = None
                tbl.normkey = None
                tbl.decay = None
        if not use_selective:
            state.has_pending_lazy_commit.pop(dev_idx, None)
            state.last_verify_lazy[dev_idx] = False
            state.ring_mutated_by_lazy_verify[dev_idx] = False
        return

    if not state.has_pending_lazy_commit.get(dev_idx, False):
        if not use_selective:
            target_ptr = int(temporal.untyped_storage().data_ptr())
            for (k_dev, k_ptr, _), tbl in list(state.lazy_commit_tables.items()):
                if k_dev == dev_idx and k_ptr == target_ptr:
                    tbl.ring_mutated_by_lazy_verify = False
            state.ring_mutated_by_lazy_verify[dev_idx] = any(
                k_dev == dev_idx and t.has_pending and t.ring_mutated_by_lazy_verify
                for (k_dev, _, _), t in state.lazy_commit_tables.items()
            )
        return
    target_ptr = int(temporal.untyped_storage().data_ptr())
    matching = [
        tbl
        for (k_dev, k_ptr, _), tbl in list(state.lazy_commit_tables.items())
        if k_dev == dev_idx and k_ptr == target_ptr and tbl.has_pending
    ]
    if not matching:
        if not use_selective:
            for (k_dev, k_ptr, _), tbl in list(state.lazy_commit_tables.items()):
                if k_dev == dev_idx and k_ptr == target_ptr:
                    tbl.ring_mutated_by_lazy_verify = False
            state.ring_mutated_by_lazy_verify[dev_idx] = any(
                k_dev == dev_idx and t.has_pending and t.ring_mutated_by_lazy_verify
                for (k_dev, _, _), t in state.lazy_commit_tables.items()
            )
        return
    for tbl in matching:
        if tbl.ring_mutated_by_lazy_verify:
            raise RuntimeError(
                "Cannot flush prior-generation pending KDA commits mid-verify: "
                "an earlier layer already executed fused lazy-verify and overwrote "
                "this pool's ReplaySSM ring buffer."
            )
    for tbl in matching:
        if (
            tbl.temporal is not None
            and tbl.correction is not None
            and tbl.normkey is not None
            and tbl.decay is not None
        ):
            if use_selective and slot_vec is not None:
                targets_i32 = slot_vec.to(
                    device=tbl.pending_accept.device, dtype=torch.int32
                ).contiguous()
                _flush_pending_slots(
                    tbl.temporal,
                    tbl.correction,
                    tbl.normkey,
                    tbl.decay,
                    tbl.pending_accept,
                    tbl.pending_track,
                    tbl.pending_track_step,
                    targets_i32,
                    tbl.compact_slots,
                    tbl.compact_accepts,
                    tbl.compact_tracks,
                    tbl.compact_track_steps,
                    tbl.compact_count,
                )
            else:
                _flush_pending(
                    tbl.temporal,
                    tbl.correction,
                    tbl.normkey,
                    tbl.decay,
                    tbl.pending_accept,
                    tbl.pending_track,
                    tbl.pending_track_step,
                    tbl.compact_slots,
                    tbl.compact_accepts,
                    tbl.compact_tracks,
                    tbl.compact_track_steps,
                    tbl.compact_count,
                )
        if not use_selective:
            tbl.has_pending = False
            tbl.ring_mutated_by_lazy_verify = False
            tbl.temporal = None
            tbl.correction = None
            tbl.normkey = None
            tbl.decay = None
    if not use_selective:
        _refresh_device_pending_flag(dev_idx)
        state.last_verify_lazy[dev_idx] = False
        state.ring_mutated_by_lazy_verify[dev_idx] = any(
            k_dev == dev_idx and t.ring_mutated_by_lazy_verify
            for (k_dev, _, _), t in state.lazy_commit_tables.items()
        )


def target_verify(
    *,
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    ssm_states,
    cache_indices,
    correction,
    key,
    decay,
    lower_bound,
    retrieve_parent_token=None,
    fast_bf16: bool = False,
    pending_accept: Optional[torch.Tensor] = None,
    pending_track: Optional[torch.Tensor] = None,
    pending_track_step: Optional[torch.Tensor] = None,
    allow_lazy: bool = True,
):
    """Read the committed state and record one FP32 update per draft token.

    Dense linear chains, equal Q/K/V heads, K=V=128, BF16 activations, and
    BF16/FP32 persistent state are supported. Unsupported layouts fail rather
    than mixing raw-input and correction-record ring formats.
    """
    if retrieve_parent_token is not None or lower_bound is None:
        raise ValueError("Native PPU ReplaySSM requires a linear safe-gate chain")
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    batch_size = int(cache_indices.numel())
    if batch_size == 0:
        return out
    if b.ndim == 3 and b.shape == (1, q.shape[1], q.shape[2]) and b.stride(2) == 1:
        b_view = b
    elif b.ndim == 2 and b.shape == (q.shape[1], q.shape[2]) and b.stride(1) == 1:
        b_view = b.unsqueeze(0)
    else:
        b_view = b.reshape(1, q.shape[1], q.shape[2]).contiguous()
    A_f32 = A_log.reshape(-1).float().contiguous()
    dt_f32 = dt_bias.reshape(q.shape[2], 128).float().contiguous()
    idx_contig = cache_indices.contiguous()

    T = int(q.shape[1]) // batch_size
    L = int(correction.shape[2])
    capturing = torch.cuda.is_current_stream_capturing()

    use_lazy_ptrs = None
    if allow_lazy and pending_accept is not None:
        if pending_track is None or pending_track_step is None:
            raise ValueError("pending_accept/track/track_step must all be provided")
        use_lazy_ptrs = (pending_accept, pending_track, pending_track_step)
    elif allow_lazy and is_kda_lazy_verify_eligible(
        batch_size=batch_size,
        in_capture=False,
        rewritten_idle=False,
        topk=0,
        is_target_verify=True,
        ragged_verify_layout=None,
        retrieve_parent_token=retrieve_parent_token,
        ssm_states=ssm_states,
        native_correction=correction,
        draft_token_num=T,
        ring_len=L,
        lower_bound=lower_bound,
        check_lower_bound=True,
        q=q,
        out=out,
        dt_f32=dt_f32,
        device=ssm_states.device,
        check_captured_graph=False,
        allow_lazy=allow_lazy,
    ):
        tbl = get_or_create_lazy_commit_table(ssm_states, num_slots=ssm_states.shape[0])
        if tbl is None:
            if capturing:
                raise RuntimeError(
                    "ReplaySSM lazy-commit table must be pre-allocated before "
                    "CUDA Graph capture (call get_or_create_lazy_commit_table "
                    "during init_cuda_graph_state)."
                )
        else:
            use_lazy_ptrs = (
                tbl.pending_accept,
                tbl.pending_track,
                tbl.pending_track_step,
            )

    dev_idx = _resolve_cuda_dev_idx(ssm_states.device)
    if use_lazy_ptrs is not None:
        lazy_op = _verify_lazy_fast_bf16 if fast_bf16 else _verify_lazy
        lazy_op(
            q,
            k,
            v,
            a,
            b_view,
            A_f32,
            dt_f32,
            ssm_states,
            idx_contig,
            correction,
            key,
            decay,
            out,
            use_lazy_ptrs[0],
            use_lazy_ptrs[1],
            use_lazy_ptrs[2],
            float(lower_bound),
        )
        if capturing:
            set_captured_graph_is_lazy(ssm_states.device, batch_size, True)
        else:
            set_last_verify_lazy(ssm_states.device, True)
            set_ring_mutated_by_lazy_verify(
                ssm_states.device, True, temporal=ssm_states
            )
            if dev_idx is not None:
                state = get_kda_replayssm_state()
                state.lazy_verify_call_count[dev_idx] = (
                    state.lazy_verify_call_count.get(dev_idx, 0) + 1
                )
        return out

    if capturing:
        set_captured_graph_is_lazy(ssm_states.device, batch_size, False)
    else:
        # Non-lazy path: flush any prior pending commits for THIS pool (fails
        # fast with RuntimeError if an earlier layer already mutated the ring
        # via fused lazy-verify), and mark last verify non-lazy so subsequent
        # commit runs eagerly.
        flush_pending_kda_commit(ssm_states.device, temporal=ssm_states)
        set_ring_mutated_by_lazy_verify(ssm_states.device, False, temporal=ssm_states)
        set_last_verify_lazy(ssm_states.device, False)

    verify_op = _verify_fast_bf16 if fast_bf16 else _verify
    verify_op(
        q,
        k,
        v,
        a,
        b_view,
        A_f32,
        dt_f32,
        ssm_states,
        idx_contig,
        correction,
        key,
        decay,
        out,
        float(lower_bound),
    )
    return out


@register_custom_op(mutates_args=["state"])
def commit(
    state: torch.Tensor,
    correction: torch.Tensor,
    key: torch.Tensor,
    decay: torch.Tensor,
    indices: torch.Tensor,
    accepts: torch.Tensor,
    tracks: Optional[torch.Tensor] = None,
    steps: Optional[torch.Tensor] = None,
) -> None:
    if (tracks is None) != (steps is None):
        raise ValueError("ReplaySSM track indices and steps must be paired")
    from sglang.srt.environ import envs

    max_ctas = max(0, int(envs.SGLANG_SAIL_KDA_COMMIT_MAX_CTAS.get()))
    if tracks is None:
        _jit_module().commit(state, correction, key, decay, indices, accepts, max_ctas)
    else:
        _jit_module().commit_track(
            state, correction, key, decay, indices, accepts, tracks, steps, max_ctas
        )

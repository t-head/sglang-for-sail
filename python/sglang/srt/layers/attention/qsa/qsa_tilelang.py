"""SGLang runtime integration for the PPU1.5 TileLang sparse QSA path."""

from __future__ import annotations

import logging
import math
from typing import Optional

import torch

from sglang.kernels.ops.attention.qsa.tilelang.common import MAX_TOPK, cdiv
from sglang.kernels.ops.attention.qsa.tilelang.op import (
    resolve_tilelang_qsa_configs,
    split_buffers,
)
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_resources
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_warning_once

logger = logging.getLogger(__name__)

_LOGGED_TAGS: set[str] = set()
_EAGER_SPLIT_WORKSPACES_KEY = "qsa_tilelang_split_workspaces"


def _device_matches(buf_device: torch.device, target: torch.device) -> bool:
    if buf_device.type != target.type:
        return False
    if target.index is None or buf_device.index is None:
        return True
    return buf_device.index == target.index


def _eager_split_workspaces() -> dict[
    tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
]:
    """Runtime-context-owned per-(device, stream) eager split-K workspace cache."""
    return get_resources().buffers.setdefault(_EAGER_SPLIT_WORKSPACES_KEY, {})


def clear_split_workspaces() -> None:
    """Release cached eager split-K workspaces from runtime resources."""
    get_resources().buffers.pop(_EAGER_SPLIT_WORKSPACES_KEY, None)


class SplitWorkspace:
    """Backend-owned reusable split-K workspace that retains superseded buffers.

    Intended for CUDA-Graph owners (such as ``QwenSparseAttnBackend``) whose
    captured graphs share one serial replay timeline and must neither alias the
    eager cache nor lose backing storage on resize or ``reset_context()``.
    """

    def __init__(self, *, min_stat_elems: int = 4096, min_cnt_elems: int = 128) -> None:
        self._min_stat_elems = min_stat_elems
        self._min_cnt_elems = min_cnt_elems
        self._current: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
        ) = None
        self._retained: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        ] = []

    def get(
        self,
        num_queries: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        block_q: int,
        num_splits: int,
        device: torch.device,
    ) -> tuple:
        if num_splits == 1:
            return None, None, None, None
        if num_splits not in (2, 4, 8, 16, 32):
            raise ValueError(
                f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
            )
        groups = cdiv(num_queries, block_q)
        rows = block_q * (num_q_heads // num_kv_heads)
        stat_shape = (groups, num_kv_heads, num_splits, rows)
        acc_shape = (*stat_shape, head_dim)
        cnt_shape = (groups, num_kv_heads)
        stat_elems = groups * num_kv_heads * num_splits * rows
        acc_elems = stat_elems * head_dim
        cnt_elems = groups * num_kv_heads

        cached = self._current
        fits = (
            cached is not None
            and _device_matches(cached[0].device, device)
            and cached[0].numel() >= stat_elems
            and cached[2].numel() >= acc_elems
            and cached[3].numel() >= cnt_elems
        )
        if not fits:
            if torch.cuda.is_current_stream_capturing():
                return split_buffers(
                    num_queries,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    block_q,
                    num_splits,
                    device,
                )
            if cached is not None:
                # Retain previously allocated buffers so any graph captured
                # against them stays valid for the lifetime of this workspace.
                self._retained.append(cached)
            prev_stat = cached[0].numel() if cached is not None else 0
            prev_acc = cached[2].numel() if cached is not None else 0
            prev_cnt = cached[3].numel() if cached is not None else 0
            new_stat = max(stat_elems, self._min_stat_elems, prev_stat)
            new_acc = max(acc_elems, new_stat * head_dim, prev_acc)
            new_cnt = max(cnt_elems, self._min_cnt_elems, prev_cnt)
            cached = (
                torch.empty((new_stat,), dtype=torch.float32, device=device),
                torch.empty((new_stat,), dtype=torch.float32, device=device),
                torch.empty((new_acc,), dtype=torch.float32, device=device),
                torch.zeros((new_cnt,), dtype=torch.int32, device=device),
            )
            self._current = cached

        p_max, p_sum, p_acc, counters = cached
        return (
            p_max[:stat_elems].view(stat_shape),
            p_sum[:stat_elems].view(stat_shape),
            p_acc[:acc_elems].view(acc_shape),
            counters[:cnt_elems].view(cnt_shape),
        )


def get_split_workspace(
    num_queries: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_q: int,
    num_splits: int,
    device: torch.device,
) -> tuple:
    """Return reusable ``(PartialMax, PartialSum, PartialAcc, Counters)`` views.

    Stored in ``runtime_context.get_resources().buffers`` so ``reset_context()``
    releases the cached GPU memory. CUDA-Graph safe: allocates graph-private
    buffers during stream capture so captured graphs never alias the mutable
    eager cache across resizes, resets, or cross-stream replays.
    """
    if num_splits == 1:
        return None, None, None, None
    if num_splits not in (2, 4, 8, 16, 32):
        raise ValueError(
            f"num_splits must be one of 1, 2, 4, 8, 16, 32, got {num_splits}"
        )
    if torch.cuda.is_current_stream_capturing():
        return split_buffers(
            num_queries,
            num_q_heads,
            num_kv_heads,
            head_dim,
            block_q,
            num_splits,
            device,
        )
    groups = cdiv(num_queries, block_q)
    rows = block_q * (num_q_heads // num_kv_heads)
    stat_shape = (groups, num_kv_heads, num_splits, rows)
    acc_shape = (*stat_shape, head_dim)
    cnt_shape = (groups, num_kv_heads)
    stat_elems = groups * num_kv_heads * num_splits * rows
    acc_elems = stat_elems * head_dim
    cnt_elems = groups * num_kv_heads

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (dev_idx, stream_id)
    workspaces = _eager_split_workspaces()
    cached = workspaces.get(key)
    fits = (
        cached is not None
        and cached[0].numel() >= stat_elems
        and cached[2].numel() >= acc_elems
        and cached[3].numel() >= cnt_elems
    )
    if not fits:
        new_stat = max(stat_elems, cached[0].numel() if cached is not None else 0)
        new_acc = max(acc_elems, cached[2].numel() if cached is not None else 0)
        new_cnt = max(cnt_elems, cached[3].numel() if cached is not None else 0)
        cached = (
            torch.empty((new_stat,), dtype=torch.float32, device=device),
            torch.empty((new_stat,), dtype=torch.float32, device=device),
            torch.empty((new_acc,), dtype=torch.float32, device=device),
            torch.zeros((new_cnt,), dtype=torch.int32, device=device),
        )
        workspaces[key] = cached

    p_max, p_sum, p_acc, counters = cached
    return (
        p_max[:stat_elems].view(stat_shape),
        p_sum[:stat_elems].view(stat_shape),
        p_acc[:acc_elems].view(acc_shape),
        counters[:cnt_elems].view(cnt_shape),
    )


def tilelang_qsa_supported(
    q: torch.Tensor,
    layer,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    *,
    has_kv_shard_pool: bool = False,
) -> bool:
    """Shape, runtime, and capability gate for PPU1.5 TileLang QSA."""
    if not envs.SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN.get():
        return False
    if is_batch_invariant_mode_enabled():
        return False
    if not is_sail() or not q.is_cuda or has_kv_shard_pool:
        return False
    if (
        q.ndim != 3
        or q.shape[1] != layer.tp_q_head_num
        or q.shape[-1] != layer.head_dim
    ):
        print_warning_once(
            "SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN query shape "
            f"{tuple(q.shape)} does not match layer "
            f"(heads={layer.tp_q_head_num}, head_dim={layer.head_dim}); "
            "falling back."
        )
        return False
    try:
        from sglang.kernels.ops.attention.qsa.tilelang.op import (
            check_tilelang_qsa_support,
        )
    except Exception as exc:
        print_warning_once(
            "SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN could not import the "
            f"TileLang QSA kernel ({exc}); falling back."
        )
        return False
    supported, reason = check_tilelang_qsa_support(q, k_buffer, v_buffer)
    if not supported:
        print_warning_once(
            f"SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN {reason}; falling back."
        )
        return False
    return True


def resolve_paged_tilelang_qsa_args(
    forward_batch,
    metadata,
    req_to_token_table: Optional[torch.Tensor],
) -> Optional[tuple[torch.Tensor, torch.Tensor, int, str]]:
    """Resolve ``(req_pool, req_to_token, queries_per_req, tag)`` for paged QSA."""
    req_to_token = (
        metadata.req_to_token if metadata.is_cuda_graph else req_to_token_table
    )
    req_pool = metadata.row_req_pool_indices
    if req_to_token is None or req_pool is None:
        if metadata.is_cuda_graph:
            raise RuntimeError(
                "QSA graph TileLang requires the live request-to-token mapping"
            )
        print_warning_once(
            "SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN missing the "
            "request slot mapping; falling back."
        )
        return None

    mode = forward_batch.forward_mode
    if mode.is_target_verify():
        spec_info = getattr(forward_batch, "spec_info", None)
        queries_per_req = int(getattr(spec_info, "draft_token_num", 1) or 1)
        tag = "target_verify"
    elif mode.is_draft_extend_v2():
        spec_info = getattr(forward_batch, "spec_info", None)
        num_tokens = int(getattr(spec_info, "num_tokens_per_req", 0) or 0)
        if num_tokens > 0:
            queries_per_req = num_tokens
        else:
            extend_lens = getattr(spec_info, "extend_seq_lens_cpu", None)
            if extend_lens is None or len(extend_lens) == 0:
                extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
            if extend_lens is not None and len(extend_lens) > 0:
                queries_per_req = max(
                    1, sum(int(x) for x in extend_lens) // len(extend_lens)
                )
            else:
                queries_per_req = 1
        tag = "draft_extend"
    else:
        queries_per_req = 1
        tag = "decode"
    if metadata.is_cuda_graph:
        tag = f"{tag}-graph"
    return req_pool, req_to_token, queries_per_req, tag


def forward_tilelang_qsa_sparse(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    layer,
    indices: torch.Tensor,
    token_to_batch: torch.Tensor,
    req_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    *,
    queries_per_req: Optional[int] = None,
    seq_lens: Optional[torch.Tensor] = None,
    split_workspace=None,
    tag: str = "",
) -> Optional[torch.Tensor]:
    """Run TileLang QSA, returning ``None`` (for fallback) on pre-launch compile/contract errors."""
    rows = q.shape[0]
    if rows == 0 or indices.numel() == 0:
        return torch.zeros(
            (rows, q.shape[1] * q.shape[-1]),
            dtype=torch.bfloat16,
            device=q.device,
        )

    from sglang.kernels.ops.attention.qsa.tilelang.common import (
        TileLangQSACompileError,
    )
    from sglang.kernels.ops.attention.qsa.tilelang.op import sparse_qsa_tilelang

    try:
        sm_scale = float(layer.scaling)
        if not (math.isfinite(sm_scale) and sm_scale > 0):
            raise TileLangQSACompileError(
                f"TileLang QSA requires a finite positive sm_scale, got {sm_scale}"
            )
        if indices.ndim == 2 and indices.shape[1] > MAX_TOPK:
            raise TileLangQSACompileError(
                f"topk ({indices.shape[1]}) exceeds MAX_TOPK ({MAX_TOPK})"
            )
        partials = None
        if (
            q.is_cuda
            and q.ndim == 3
            and k_buffer.ndim == 3
            and indices.ndim == 2
            and req_pool.ndim == 1
        ):
            try:
                configs = resolve_tilelang_qsa_configs(
                    q.shape[1],
                    k_buffer.shape[1],
                    rows,
                    k_buffer.dtype,
                    batches=int(req_pool.shape[0]),
                    head_dim=q.shape[-1],
                    queries_per_req=queries_per_req,
                )
            except ValueError as exc:
                raise TileLangQSACompileError(str(exc)) from exc
            if configs.num_splits > 1:
                workspace_fn = (
                    split_workspace.get
                    if split_workspace is not None
                    else get_split_workspace
                )
                partials = workspace_fn(
                    rows,
                    q.shape[1],
                    k_buffer.shape[1],
                    q.shape[-1],
                    configs.block_q,
                    configs.num_splits,
                    q.device,
                )
        output = sparse_qsa_tilelang(
            q,
            k_buffer,
            v_buffer,
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            sm_scale,
            queries_per_req=queries_per_req,
            seq_lens=seq_lens,
            partials=partials,
        )
    except TileLangQSACompileError as exc:
        print_warning_once(
            f"SGLANG_SAIL_QSA_TILELANG_SPARSE_ATTN failed during compile/validation "
            f"({tag or 'sparse'} q={tuple(q.shape)} k={tuple(k_buffer.shape)} "
            f"indices={tuple(indices.shape)} qpr={queries_per_req} "
            f"q_dtype={q.dtype} kv_dtype={k_buffer.dtype}): {exc}; falling back."
        )
        return None

    if tag not in _LOGGED_TAGS:
        logger.info(
            "QSA %s using TileLang multi-query q=%s k=%s indices=%s qpr=%s",
            tag or "sparse",
            tuple(q.shape),
            tuple(k_buffer.shape),
            tuple(indices.shape),
            queries_per_req,
        )
        _LOGGED_TAGS.add(tag)

    return output.reshape(rows, -1)


def forward_paged_tilelang_qsa(
    q: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    layer,
    forward_batch,
    metadata,
    topk_indices: torch.Tensor,
    *,
    req_to_token_table: Optional[torch.Tensor],
    has_kv_shard_pool: bool = False,
    split_workspace=None,
) -> Optional[torch.Tensor]:
    """Run TileLang QSA on decode/verify/draft-extend when supported, else ``None``."""
    if not tilelang_qsa_supported(
        q,
        layer,
        k_buffer,
        v_buffer,
        has_kv_shard_pool=has_kv_shard_pool,
    ):
        return None
    row_to_batch = metadata.token_to_batch_idx
    if row_to_batch.numel() != topk_indices.shape[0]:
        raise ValueError("QSA top-k rows do not match query rows")
    resolved = resolve_paged_tilelang_qsa_args(
        forward_batch, metadata, req_to_token_table
    )
    if resolved is None:
        return None
    req_pool, req_to_token, queries_per_req, tag = resolved
    return forward_tilelang_qsa_sparse(
        q,
        k_buffer,
        v_buffer,
        layer,
        topk_indices,
        row_to_batch,
        req_pool,
        req_to_token,
        queries_per_req=queries_per_req,
        seq_lens=getattr(metadata, "sequence_lengths", None),
        split_workspace=split_workspace if metadata.is_cuda_graph else None,
        tag=tag,
    )

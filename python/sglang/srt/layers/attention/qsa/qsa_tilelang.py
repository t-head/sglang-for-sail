"""SGLang runtime integration for the PPU1.5 TileLang sparse QSA path."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_warning_once

logger = logging.getLogger(__name__)

_LOGGED_TAGS: set[str] = set()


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
        output = sparse_qsa_tilelang(
            q,
            k_buffer,
            v_buffer,
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            float(layer.scaling),
            queries_per_req=queries_per_req,
            seq_lens=seq_lens,
            split_workspace=split_workspace,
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

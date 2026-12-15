# SPDX-License-Identifier: Apache-2.0
"""SAIL DeepSeek-V4.1 indexer adapters: MQA logits, metadata, index-K store, and decode scoring."""

from __future__ import annotations

import functools
import logging
from typing import Iterator, Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.dsv4.config import use_dsv41_int8_indexer
from sglang.srt.layers.attention.mqa_logits_utils import mqa_logits_row_bytes
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import get_device_sm

logger = logging.getLogger(__name__)


def sail_indexer_logits_budget_bytes() -> int:
    """Return the SAIL per-chunk indexer logits memory budget in bytes."""
    max_logits_mb = envs.SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB.get()
    if max_logits_mb <= 0:
        raise ValueError("SGLANG_SPARSE_INDEXER_MAX_LOGITS_MB must be positive")
    return max_logits_mb * 1024 * 1024


def sail_auto_bf16_index_logits() -> bool:
    """SAIL sm89+ uses BF16 index logits with the precompiled DeepSelect wheel."""
    return get_device_sm() >= 89


def sail_index_weights_dtype() -> torch.dtype:
    """DeepGEMM reduces in the head weights' dtype on SAIL."""
    from sglang.kernels.ops.attention.dsv4.index_logits import index_logits_dtype

    if get_device_sm() >= 89:
        return torch.bfloat16
    return index_logits_dtype()


def supports_sail_paged_sparse_mqa_logits(enable_jit_deepgemm: bool) -> bool:
    """Whether installed SAIL DeepGEMM exposes paged sparse MQA logits."""
    sm = get_device_sm()
    # DeepGEMM's int8_paged_sparse_mqa_logits strictly requires capability 8.0 (810E).
    if not enable_jit_deepgemm or (sm != 80 and sm < 89):
        return False
    apis = (
        "get_paged_sparse_mqa_logits_metadata",
        (
            "int8_paged_sparse_mqa_logits"
            if sm == 80
            else "fp8_fp4_paged_sparse_mqa_logits"
        ),
    )
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return all(callable(getattr(deep_gemm, name, None)) for name in apis)


def supports_sail_candidate_sparse_table(
    token_to_kv_pool,
    index_n_heads: int | None = None,
    index_head_dim: int | None = None,
) -> bool:
    """Whether this SAIL board and pool support the V4.1 SparseTableBackend."""
    sm = get_device_sm()
    if not use_dsv41_int8_indexer():
        return sm >= 89
    supports_sparse = (
        sm == 80 and index_n_heads in (None, 32) and index_head_dim in (None, 128)
    )
    if supports_sparse and token_to_kv_pool is not None:
        index_pools = getattr(token_to_kv_pool, "index_pools", None) or {}
        for ratio in (1, 2):
            pool = index_pools.get(ratio)
            if pool is not None and (pool.page_size * 132) % 512 != 0:
                logger.warning(
                    "INT8 sparse indexer requires a 512-byte-aligned "
                    "page stride (got ratio=%d page_size=%d); falling "
                    "back to dense blocks.",
                    ratio,
                    pool.page_size,
                )
                return False
    return supports_sparse


def sail_mqa_logits(q, kv, weights, starts, ends, *, max_seqlen_k: int = 0):
    """SAIL weighted MQA logits: MXFP4 (SM89+) or INT8/FP8."""
    import deep_gemm

    if isinstance(q, tuple):
        if max_seqlen_k <= 0:
            raise ValueError("MXFP4 indexer requires a positive max_seqlen_k")
        q = (q[0].contiguous().view(torch.int8), q[1].contiguous())
        kv = (kv[0].contiguous().view(torch.int8), kv[1].contiguous())
        return deep_gemm.fp8_fp4_mqa_logits(
            q,
            kv,
            weights.to(torch.bfloat16).contiguous(),
            starts,
            ends,
            max_seqlen_k,
        )
    fn = (
        deep_gemm.int8_mqa_logits if q.dtype == torch.int8 else deep_gemm.fp8_mqa_logits
    )
    dtype = weights.dtype if q.dtype == torch.int8 else torch.float32
    return fn(
        q,
        kv,
        weights.to(dtype).contiguous(),
        starts,
        ends,
        clean_logits=False,
        max_seqlen_k=max_seqlen_k,
    )


class SailPagedMQAMetadata:
    """Typed SAIL DeepGEMM schedule metadata with CUDA-graph copy_ validation."""

    def __init__(self, tensor, config, indices=None):
        self.tensor = tensor
        self.config = config
        self.indices = indices

    def copy_(self, other: SailPagedMQAMetadata):
        if self.config != other.config or (self.indices is None) != (
            other.indices is None
        ):
            raise ValueError("SAIL schedule configuration changed during graph replay")
        self.tensor.copy_(other.tensor)
        if self.indices is not None:
            self.indices.copy_(other.indices)


def sail_paged_mqa_metadata(
    context_lens: torch.Tensor,
    page_size: int,
    heads: int,
    head_dim: int,
    qk_dtype: torch.dtype,
    indices: Optional[torch.Tensor] = None,
) -> SailPagedMQAMetadata:
    """Build SAIL DeepGEMM paged MQA logits schedule metadata (weighted next_n=1)."""
    import deep_gemm

    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    if indices is not None:
        indices = indices.to(device=context_lens.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != context_lens.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        dummy_ids = torch.arange(
            -1,
            -context_lens.shape[0] - 1,
            -1,
            device=context_lens.device,
            dtype=torch.int32,
        )
        indices = torch.where(context_lens[:, 0] == 0, dummy_ids, indices)
    num_sms = deep_gemm.get_num_sms()
    tensor = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens,
        page_size,
        num_sms,
        indices=indices,
        metadata_extra=(1, heads, head_dim, qk_dtype),
    )
    return SailPagedMQAMetadata(
        tensor,
        (context_lens.shape[0], page_size, heads, head_dim, qk_dtype, num_sms),
        indices,
    )


def sail_paged_mqa_logits(
    q,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta,
    max_context_len: int,
    *,
    indices: Optional[torch.Tensor] = None,
):
    """Run SAIL DeepGEMM paged MQA logits, reusing validated SailPagedMQAMetadata."""
    import deep_gemm

    packed = isinstance(q, tuple)
    values = q[0] if packed else q
    if values.ndim != 4 or values.shape[1] != 1:
        raise ValueError("SAIL weighted paged indexer requires [Q, 1, H, Dstorage]")
    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    block_table = block_table.to(torch.int32).contiguous()
    if (
        context_lens.shape[0] != values.shape[0]
        or block_table.ndim != 2
        or block_table.shape[0] != values.shape[0]
    ):
        raise ValueError("context lengths and block table must have one row per query")
    if packed:
        if indices is None:
            raise ValueError("MXFP4 paged indexer requires real request indices")
        indices = indices.to(device=values.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != values.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        q = (values.contiguous().view(torch.int8), q[1].contiguous())
        dtype, head_dim = torch.int8, values.shape[-1] * 2
        weights = weights.to(torch.bfloat16).contiguous()
        fn = deep_gemm.fp8_fp4_paged_mqa_logits
    else:
        if indices is not None:
            raise ValueError("FP8/INT8 paged indexer does not accept request indices")
        dtype, head_dim = values.dtype, values.shape[-1]
        weights = weights.to(
            weights.dtype if dtype == torch.int8 else torch.float32
        ).contiguous()
        fn = (
            deep_gemm.int8_paged_mqa_logits
            if dtype == torch.int8
            else deep_gemm.fp8_paged_mqa_logits
        )
    config = (
        values.shape[0],
        kv_cache.shape[1],
        values.shape[2],
        head_dim,
        dtype,
        deep_gemm.get_num_sms(),
    )
    if (
        not isinstance(schedule_meta, SailPagedMQAMetadata)
        or schedule_meta.config != config
        or (schedule_meta.indices is None) != (indices is None)
    ):
        schedule_meta = sail_paged_mqa_metadata(
            context_lens, kv_cache.shape[1], values.shape[2], head_dim, dtype, indices
        )
    indices = schedule_meta.indices
    schedule_meta = schedule_meta.tensor
    return fn(
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        indices=indices,
    )


def sail_sparse_mqa_logits(
    q_fp4: torch.Tensor,
    q_sf: Optional[torch.Tensor],
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    schedule: torch.Tensor,
    topk_blocks: int,
) -> torch.Tensor:
    """Run SAIL DeepGEMM sparse MQA logits for INT8 (SM80) or FP4 (SM89+)."""
    import deep_gemm

    if q_sf is None:
        logits = deep_gemm.int8_paged_sparse_mqa_logits(
            q_fp4.contiguous(),
            k_cache,
            weights.to(torch.bfloat16).contiguous(),
            schedule,
            topk_blocks,
            CANDIDATE_BLOCK_SIZE,
        )
        return logits[:, : topk_blocks * CANDIDATE_BLOCK_SIZE]
    return deep_gemm.fp8_fp4_paged_sparse_mqa_logits(
        (q_fp4, q_sf),
        k_cache,
        weights,
        schedule,
        topk_blocks,
        CANDIDATE_BLOCK_SIZE,
    )


def build_sail_indexer_request_indices(
    req_pool_indices_repeated: torch.Tensor,
    num_tokens: int,
    *,
    cp_active: bool = False,
    cp_metadata=None,
) -> torch.Tensor:
    """Mark padded query rows with unique negative owner IDs for SAIL MXFP4 schedules."""
    row_ids = torch.arange(
        req_pool_indices_repeated.numel(), device=req_pool_indices_repeated.device
    )
    indexer_request_indices = torch.where(
        row_ids < num_tokens, req_pool_indices_repeated, -row_ids - 1
    )
    if cp_active:
        cp_index = cp_metadata.local_index if cp_metadata is not None else None
        if cp_index is None:
            cp_index = slice(
                get_parallel().attn_cp_rank, None, get_parallel().attn_cp_size
            )
        indexer_request_indices = indexer_request_indices[cp_index].contiguous()
    return indexer_request_indices


def sail_paged_indexer_init_kwargs(
    *,
    c_seq_lens: torch.Tensor,
    compress_ratio: int,
    index_n_heads: int,
    index_head_dim: int,
    enable_deepseek_v4_fp4_indexer: bool,
    request_indices: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.dtype, torch.Size]:
    """Compute SAIL-specific arguments for PagedIndexerMetadata."""
    if request_indices is not None:
        if request_indices.ndim != 1 or request_indices.numel() != c_seq_lens.numel():
            raise ValueError("Indexer request owners must match query rows")
        request_indices = request_indices.to(torch.int32).contiguous()
        c_seq_lens = c_seq_lens.masked_fill(request_indices < 0, 0)
    use_int8 = use_dsv41_int8_indexer()
    query_head_dim = index_head_dim
    if not use_int8 and (compress_ratio in (1, 2) or enable_deepseek_v4_fp4_indexer):
        query_head_dim //= 2
    q_dtype = (
        torch.int8
        if compress_ratio in (1, 2) or enable_deepseek_v4_fp4_indexer or use_int8
        else torch.float8_e4m3fn
    )
    heads = (
        max(32, index_n_heads)
        if compress_ratio in (1, 2) and use_int8
        else index_n_heads
    )
    q_fp8_shape = torch.Size((c_seq_lens.shape[0], 1, heads, query_head_dim))
    return c_seq_lens, request_indices, q_dtype, q_fp8_shape


def sail_build_paged_indexer_metadata(metadata) -> None:
    """Populate ``deep_gemm_metadata`` and chunking fields on PagedIndexerMetadata for SAIL."""
    from sglang.srt.layers.attention.dsv4.metadata import plan_indexer_row_chunks

    q_dtype = metadata.q_dtype or torch.float8_e4m3fn
    num_rows = metadata.compressed_seq_lens.numel()
    metadata.mqa_logits_budget_bytes = metadata._mqa_logits_budget(num_rows=num_rows)
    metadata.rows_per_chunk = plan_indexer_row_chunks(
        num_rows=num_rows,
        num_cols=metadata.max_compressed_seq_len,
        budget_bytes=metadata.mqa_logits_budget_bytes,
        sm120_row_cap=None,
    )

    if not metadata.build_paged_mqa_logits_metadata or metadata.q_fp8_shape is None:
        metadata.deep_gemm_metadata = None
        return

    if (
        q_dtype == torch.float8_e4m3fn
        and not metadata.force_deep_gemm_metadata
        and (
            envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()
            or envs.SGLANG_OPT_USE_TILELANG_INDEXER.get()
        )
    ):
        metadata.deep_gemm_metadata = None
        return

    _, _, heads, storage_head_dim = metadata.q_fp8_shape
    is_packed_fp4 = q_dtype == torch.int8 and storage_head_dim == 64
    logical_head_dim = storage_head_dim * 2 if is_packed_fp4 else storage_head_dim
    indices = metadata.request_indices if is_packed_fp4 else None

    def build_schedule(rows: slice):
        if rows.start == rows.stop:
            return None
        return sail_paged_mqa_metadata(
            metadata.compressed_seq_lens[rows],
            metadata.compressed_page_size,
            heads,
            logical_head_dim,
            q_dtype,
            indices[rows] if indices is not None else None,
        )

    if metadata.rows_per_chunk is not None:
        metadata.deep_gemm_metadata = [
            build_schedule(slice(start, min(start + metadata.rows_per_chunk, num_rows)))
            for start in range(0, num_rows, metadata.rows_per_chunk)
        ]
    else:
        metadata.deep_gemm_metadata = build_schedule(slice(0, num_rows))


def sail_mqa_logits_num_cols(num_cols: int) -> int:
    """Convert raw columns into DeepGEMM row-stride-aligned fp32-equivalent columns."""
    return mqa_logits_row_bytes(num_cols) // 4


@functools.cache
def _get_sail_int8_indexer():
    from sglang.srt.hardware_backend.sail.dsv4 import int8_indexer

    return int8_indexer


@functools.cache
def _get_fp4_indexer():
    from sglang.kernels.ops.attention.dsv4 import fp4_indexer

    return fp4_indexer


@functools.cache
def _get_deep_gemm_fp4_paged_mqa_logits():
    from sglang.kernels.ops.attention.dsv4.index_logits import (
        deep_gemm_fp4_paged_mqa_logits,
    )

    return deep_gemm_fp4_paged_mqa_logits


def sail_store_low_ratio_index_k(
    indexer,
    latent: torch.Tensor,
    freqs: torch.Tensor,
    pool,
    layer_id: int,
    slots: torch.Tensor,
    compress_ratio: int,
) -> bool:
    """Store low-ratio V4.1 index keys on SAIL via fused single-launch Triton kernels.

    Returns True if handled, False to fall back to the shared path.
    """
    if getattr(indexer, "use_int8", False):
        if (
            latent.is_cuda
            and latent.dtype == torch.bfloat16
            and indexer.index_head_dim == 128
            and 0 <= indexer.rope_head_dim <= 128
            and indexer.rope_head_dim % 2 == 0
            and slots.dtype == torch.int64
        ):
            _get_sail_int8_indexer().store_index_k_norm_rope_int8(
                indexer.forward_wk(latent),
                indexer.k_norm.weight,
                indexer.k_norm.eps,
                freqs,
                indexer.rope_head_dim,
                cache=pool.get_index_k_with_scale_buffer(layer_id),
                loc=slots,
            )
            return True
        _get_sail_int8_indexer().store_int8_index_k(
            indexer.index_keys(latent, freqs),
            pool.get_index_k_with_scale_buffer(layer_id),
            slots,
            pool.get_index_k_page_size(compress_ratio),
        )
        return True

    if (
        latent.is_cuda
        and latent.dtype == torch.bfloat16
        and indexer.index_head_dim == 128
        and 0 < indexer.rope_head_dim <= 128
        and indexer.rope_head_dim % 2 == 0
        and slots.dtype == torch.int64
        and not pool.low_ratio_index_k_is_split(layer_id)
    ):
        _get_fp4_indexer().store_index_k_norm_rope_fp4(
            indexer.forward_wk(latent),
            indexer.k_norm.weight,
            indexer.k_norm.eps,
            freqs,
            indexer.rope_head_dim,
            cache=pool.get_index_k_with_scale_buffer(layer_id),
            loc=slots,
        )
        return True
    return False


def sail_score_decode_chunks(
    *,
    inputs,
    token_to_kv_pool,
    lens: torch.Tensor,
    lmax: int,
    bs: int,
    q: torch.Tensor,
    weights: torch.Tensor,
    table: torch.Tensor,
    j: torch.Tensor,
    decode_scores_cls,
    get_index_k_cache_fn,
    quantize_index_q_fn,
) -> Iterator:
    """Yield chunked paged decode scores on SAIL (FP4 on SM89+, INT8 on SM80)."""
    deep_gemm_fp4_paged_mqa_logits = _get_deep_gemm_fp4_paged_mqa_logits()
    int8_paged_index_logits = _get_sail_int8_indexer().int8_paged_index_logits

    indexer = inputs.indexer
    metadata = inputs.paged_metadata
    req = inputs.req_rows

    if not getattr(indexer, "use_int8", False):
        q_fp4, q_sf = quantize_index_q_fn(q)
        k_cache = get_index_k_cache_fn(
            token_to_kv_pool=token_to_kv_pool,
            layer_id=inputs.layer_id,
            page_size=metadata.compressed_page_size,
        )

    def score_rows(rows: slice, plan):
        if getattr(indexer, "use_int8", False):
            return int8_paged_index_logits(
                q[rows],
                weights[rows],
                table,
                metadata.compressed_seq_lens[rows],
                metadata.page_table[rows],
                plan,
                metadata.max_compressed_seq_len,
                metadata.compressed_page_size,
                rows_per_request=metadata.rows_per_request,
            )[:, :lmax]
        return deep_gemm_fp4_paged_mqa_logits(
            (q_fp4[rows].unsqueeze(1), q_sf[rows].unsqueeze(1)),
            k_cache,
            weights[rows],
            metadata.compressed_seq_lens[rows],
            metadata.page_table[rows],
            plan,
            metadata.max_compressed_seq_len,
            indices=req[rows],
        )[:, :lmax]

    for rows, plan in metadata.row_chunks():
        rows = slice(rows.start, min(rows.stop, bs))
        if rows.start >= bs:
            break
        scores = score_rows(rows, plan)
        chunk_lens = lens[rows]
        scores.masked_fill_(j[None, :] >= chunk_lens[:, None], -torch.inf)
        yield decode_scores_cls(
            bs=rows.stop - rows.start,
            lmax=lmax,
            lens=chunk_lens,
            slots=None,
            scores=scores,
            page_table=metadata.page_table[rows],
            page_size=metadata.compressed_page_size,
            row_start=rows.start,
        )
        del scores


@functools.cache
def has_dense_int8_indexer() -> bool:
    """Whether the installed SAIL DeepGEMM exposes ``int8_mqa_logits``."""
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return callable(getattr(deep_gemm, "int8_mqa_logits", None))


def sail_use_deep_gemm_prefill(has_dense_fp4_fn) -> bool:
    """Whether SAIL prefill should use DeepGEMM dense MQA logits (INT8 or FP4)."""
    if use_dsv41_int8_indexer():
        return has_dense_int8_indexer()
    return has_dense_fp4_fn()

from typing import Optional

import torch
import triton
import triton.language as tl

_SM_COUNT_CACHE = {}


@triton.jit(do_not_specialize=["CONTEXT", "TABLE_STRIDE", "CACHE_ROWS"])
def _prepare_qsa(
    Q,
    Indices,
    Table,
    RowBatch,
    ReqIds,
    SeqLens,
    Q8,
    Slots,
    Counts,
    QWIDTH: tl.constexpr,
    WIDTH: tl.constexpr,
    CONTEXT,
    TABLE_STRIDE,
    CACHE_ROWS,
    MAPPED: tl.constexpr,
    LIVE_TABLE: tl.constexpr,
    CAST_Q: tl.constexpr,
    QBLOCK: tl.constexpr,
    IBLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if CAST_Q:
        d = tl.arange(0, QBLOCK)
        q = tl.load(Q + row * QWIDTH + d, d < QWIDTH, other=0)
        tl.store(
            Q8 + row * QWIDTH + d,
            q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            d < QWIDTH,
        )
    col = tl.arange(0, IBLOCK)
    idx = tl.load(Indices + row * WIDTH + col, col < WIDTH, other=-1)
    valid = (col < WIDTH) & (idx >= 0)
    if MAPPED:
        batch = tl.load(RowBatch + row)
        if LIVE_TABLE:
            table_row = tl.load(ReqIds + batch).to(tl.int64)
        else:
            table_row = batch.to(tl.int64)
        length = tl.load(SeqLens + batch)
        valid &= (idx < length) & (idx < CONTEXT)
        idx = tl.load(
            Table + table_row * TABLE_STRIDE + tl.maximum(idx, 0), valid, other=-1
        )
    valid &= (idx >= 0) & (idx < CACHE_ROWS)
    dest = tl.maximum(tl.cumsum(valid.to(tl.int32)) - 1, 0)
    tl.store(Slots + row * WIDTH + dest, idx, valid)
    tl.store(Counts + row, tl.sum(valid.to(tl.int32)))


@triton.jit
def _quantize_fa3_fp8_query(
    q,
    out,
    descale,
    kv_descale,
    row_stride: tl.constexpr,
    head_stride: tl.constexpr,
    dim_stride: tl.constexpr,
    KV_HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    head = kv_head * GROUP + lane // DIM
    values = tl.load(
        q + row * row_stride + head * head_stride + (lane % DIM) * dim_stride,
        lane < GROUP * DIM,
        other=0,
    ).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(values), 0) / 448.0, 1e-12)
    quantized = tl.minimum(tl.maximum(values / scale, -448.0), 448.0)
    tl.store(
        out + (row * KV_HEADS + kv_head) * GROUP * DIM + lane,
        quantized,
        lane < GROUP * DIM,
    )
    scale_offset = row * KV_HEADS + kv_head
    tl.store(descale + scale_offset, scale)
    tl.store(kv_descale + scale_offset, 1.0)


def quantize_fa3_query(q, kv_heads):
    """Use a descale per query token and KV head, shared by its GQA group."""
    rows, heads, dim = q.shape
    group = heads // kv_heads
    q8 = torch.empty(q.shape, dtype=torch.float8_e4m3fn, device=q.device)
    descale = torch.empty((rows, kv_heads), dtype=torch.float32, device=q.device)
    kv_descale = torch.empty_like(descale)
    _quantize_fa3_fp8_query[(rows, kv_heads)](
        q,
        q8,
        descale,
        kv_descale,
        *q.stride(),
        kv_heads,
        group,
        dim,
        triton.next_power_of_2(group * dim),
    )
    return q8, descale, kv_descale


def qsa_flashattn_supported(q, k_cache, v_cache, kv_head_base=-1):
    if q.ndim != 3 or k_cache.ndim != 3 or v_cache.shape != k_cache.shape:
        return False
    _, heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    return (
        q.is_cuda
        and k_cache.device == v_cache.device == q.device
        and q.dtype == torch.bfloat16
        and k_cache.dtype == v_cache.dtype
        and k_cache.dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and dim == k_cache.shape[-1] == 256
        and kv_heads > 0
        and heads % kv_heads == 0
        and 1 <= heads // kv_heads <= 32
        and k_cache.shape[0] % 64 == 0
        and k_cache.is_contiguous()
        and v_cache.is_contiguous()
        and (kv_head_base == -1 or (kv_heads == 1 and kv_head_base == 0))
    )


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    count = _SM_COUNT_CACHE.get(idx)
    if count is None:
        count = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT_CACHE[idx] = count
    return count


def recommended_num_splits(
    rows: int,
    kv_heads: int,
    max_seqlen_k: int,
    *,
    device: Optional[torch.device] = None,
    fp8: bool = False,
    sm_count: Optional[int] = None,
    min_tokens_per_split: int = 64,
    max_splits: int = 64,
) -> int:
    """Choose a static CUDA-graph-safe num_splits for SAIL FA3 QSA decode.

    For BF16 with pack_gqa=True, flash_attn_3's num_splits=0 heuristic targets
    only ~64 CTAs, leaving 39-SM devices severely underutilized at small/medium
    batch sizes. On SM89 (head_dim=256, ~1 CTA/SM resident occupancy),
    5 * sm_count (= 195 CTAs on 39 SMs) targets ~5 full hardware waves to hide
    memory latency. When splits >= 3, floor division is used to avoid spilling a
    few straggler CTAs into an extra tail wave on non-power-of-2 buckets (e.g.
    base_ctas in {20, 28, 40}). For FP8, optimal split counts depend on the
    kernel's (q_heads, kv_heads) dispatch, so we defer to 0.
    """
    if rows <= 0 or kv_heads <= 0 or max_seqlen_k <= 0:
        return 1
    if fp8:
        return 0
    if sm_count is None:
        if device is None or device.type != "cuda":
            return 0
        sm_count = _get_sm_count(device)
    if sm_count <= 0:
        return 0
    base_ctas = rows * kv_heads
    target_ctas = 5 * sm_count
    splits = (target_ctas + base_ctas // 2) // base_ctas
    if splits >= 3:
        splits = target_ctas // base_ctas
    cap = min(max_splits, max(1, max_seqlen_k // max(min_tokens_per_split, 1)))
    return max(1, min(cap, splits))


def sparse_qsa_flashattn(
    q,
    k_cache,
    v_cache,
    indices,
    softmax_scale=None,
    kv_head_base=-1,
    *,
    req_to_token=None,
    row_to_batch=None,
    req_indices=None,
    seq_lens=None,
    flash_attn_with_kvcache=None,
    cu_seqlens_q=None,
    dynamic_q_scale: bool = False,
    num_splits: Optional[int] = None,
):
    """Run sparse attention with a QSA-enabled SAIL FlashAttention build.

    Q is BF16 [rows, q_heads, 256]. K/V are contiguous [slots, kv_heads, 256]
    on the same device, with matching BF16 or E4M3FN dtype and slots divisible
    by 64. Q heads divide evenly into at most 32 query heads per KV head.
    With FP8 K/V, Q is rounded to E4M3FN. Q uses unit scale by default or
    a per-token, per-KV-head scale when dynamic_q_scale is enabled.
    K/V use unit scales in both cases.

    The indexer supplies causal selections. Indices are physical slots unless
    req_to_token, row_to_batch and seq_lens are supplied. Without req_indices,
    req_to_token is the eager slot table indexed by batch row. With req_indices,
    batch rows map to request IDs in the live slot table for CUDA graph replay.
    Valid slots are compacted in order for each one-token sequence.
    """
    if flash_attn_with_kvcache is None:
        from flash_attn_interface import flash_attn_with_kvcache

    if not qsa_flashattn_supported(q, k_cache, v_cache, kv_head_base):
        raise ValueError(
            "Unsupported FlashAttention QSA dtype, head mapping or page layout"
        )
    rows, heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    if indices.ndim != 2 or indices.shape[0] != rows or indices.device != q.device:
        raise ValueError(
            "QSA selections must have one row per query on the same device"
        )
    mapping = (req_to_token, row_to_batch, req_indices, seq_lens)
    mapped = req_to_token is not None
    if (row_to_batch is not None) != mapped or (seq_lens is not None) != mapped:
        raise ValueError(
            "Logical QSA addressing requires a slot table, rows and lengths"
        )
    if req_indices is not None and not mapped:
        raise ValueError("QSA request IDs require a slot table")
    if mapped and (
        req_to_token.ndim != 2
        or req_to_token.stride(1) != 1
        or any(
            x is not None and (x.ndim != 1 or not x.is_contiguous())
            for x in mapping[1:]
        )
        or any(x is not None and x.device != q.device for x in mapping)
        or row_to_batch.numel() < rows
    ):
        raise ValueError("Invalid QSA slot mapping")
    if rows == 0 or indices.shape[1] == 0:
        return torch.zeros_like(q)
    indices = indices.contiguous()
    width = indices.shape[1]
    fp8 = k_cache.dtype == torch.float8_e4m3fn
    dynamic_q_scale = fp8 and dynamic_q_scale
    cast_q = fp8 and not dynamic_q_scale
    if not dynamic_q_scale:
        q = q.contiguous()
    query = torch.empty_like(q, dtype=torch.float8_e4m3fn) if cast_q else q
    slots = torch.empty_like(indices, dtype=torch.int32)
    counts = torch.empty(rows, device=q.device, dtype=torch.int32)
    _prepare_qsa[(rows,)](
        q,
        indices,
        *mapping,
        query,
        slots,
        counts,
        heads * dim,
        width,
        req_to_token.shape[1] if mapped else 0,
        req_to_token.stride(0) if mapped else 0,
        k_cache.shape[0],
        mapped,
        req_indices is not None,
        cast_q,
        triton.next_power_of_2(heads * dim),
        triton.next_power_of_2(width),
        num_warps=4,
    )
    if cu_seqlens_q is None:
        cu_seqlens_q = torch.arange(rows + 1, device=q.device, dtype=torch.int32)
    q_descale = kv_descale = None
    if dynamic_q_scale:
        query, q_descale, kv_descale = quantize_fa3_query(q, kv_heads)
    elif cast_q:
        q_descale = kv_descale = torch.ones(
            (rows, kv_heads), device=q.device, dtype=torch.float32
        )
    if num_splits is None:
        num_splits = recommended_num_splits(
            rows, kv_heads, width, device=q.device, fp8=fp8
        )
    return flash_attn_with_kvcache(
        query,
        k_cache.view(-1, 64, kv_heads, dim),
        v_cache.view(-1, 64, kv_heads, dim),
        cache_seqlens=counts,
        page_table=slots[:, None, :],
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=1,
        max_seqlen_k=width,
        softmax_scale=softmax_scale if softmax_scale is not None else dim**-0.5,
        causal=True,
        num_splits=num_splits,
        pack_gqa=True,
        qsa_allow_aiu=False,
        q_descale=q_descale,
        k_descale=kv_descale,
        v_descale=kv_descale,
    )

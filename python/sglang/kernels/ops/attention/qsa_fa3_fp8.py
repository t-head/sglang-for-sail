"""Prepare E4M3 Q and physical sparse slots for SAIL FA3 Decode/VERIFY."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["index_stride", "slot_stride", "slot_width", "pool_size"]
)
def _compact_fa3_fp8_slots(
    indices,
    row_sequences,
    lengths,
    slot_table,
    requests,
    slots,
    counts,
    index_stride,
    slot_stride,
    slot_width,
    pool_size,
    topk: tl.constexpr,
    live_table: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    logical = tl.load(indices + row * index_stride + cols, cols < topk, other=-1)
    sequence = tl.load(row_sequences + row)
    length = tl.load(lengths + sequence)
    if live_table:
        request = tl.load(requests + sequence).to(tl.int64)
    else:
        request = sequence.to(tl.int64)
    valid = (cols < topk) & (logical >= 0) & (logical < length) & (logical < slot_width)
    physical = tl.load(slot_table + request * slot_stride + logical, valid, other=-1)
    valid = valid & (physical >= 0) & (physical < pool_size)
    dest = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(slots + row * topk + dest, physical, valid)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), 0))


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


def fa3_fp8_sparse_attention(q, k, v, indices, metadata, cu_q, scale, attention):
    """Pass one compact physical-slot row per query into native E4M3 FA3."""
    rows, topk = indices.shape
    if rows == 0 or topk == 0:
        return torch.zeros_like(q)
    if metadata.token_to_batch_idx.numel() != rows:
        raise ValueError("QSA top-k rows do not match query rows")
    if metadata.is_cuda_graph:
        table, requests = metadata.req_to_token, metadata.row_req_pool_indices
        if table is None or requests is None:
            raise RuntimeError(
                "QSA graph FA3 requires the live request-to-token mapping"
            )
    else:
        table, requests = metadata.token_slot_table, None

    slots = torch.empty_like(indices, dtype=torch.int32)
    counts = torch.empty(rows, dtype=torch.int32, device=q.device)
    _compact_fa3_fp8_slots[(rows,)](
        indices,
        metadata.token_to_batch_idx,
        metadata.sequence_lengths,
        table,
        requests,
        slots,
        counts,
        indices.stride(0),
        table.stride(0),
        table.shape[1],
        k.shape[0],
        topk,
        metadata.is_cuda_graph,
        triton.next_power_of_2(topk),
    )
    kv_heads = k.shape[1]
    q8, q_descale, kv_descale = quantize_fa3_query(q, kv_heads)
    # This pool stores E4M3 K/V without per-layer normalization.
    return attention(
        q=q8,
        k_cache=k.view(-1, 64, kv_heads, 256),
        v_cache=v.view(-1, 64, kv_heads, 256),
        cache_seqlens=counts,
        page_table=slots.unsqueeze(1),
        cu_seqlens_q=cu_q,
        max_seqlen_q=1,
        max_seqlen_k=topk,
        softmax_scale=scale,
        causal=True,
        num_splits=0,
        pack_gqa=True,
        q_descale=q_descale,
        k_descale=kv_descale,
        v_descale=kv_descale,
        qsa_allow_aiu=False,
    )

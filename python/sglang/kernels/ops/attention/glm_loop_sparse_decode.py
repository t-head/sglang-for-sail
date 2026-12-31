"""Split-K sparse MLA decode over one or two KV banks, with fp32 partials.

A GLM LoopLM later-cycle slot attends two banks in one softmax: the paired cycle-0
slot's KV at its Top-K and the slot's own KV over a causal window. This kernel runs the
splits of both banks in one launch and one reduce combines all of them, so the two
banks merge in fp32 inside the reduce instead of as two rounded outputs. A slot with a
single bank passes ``topk_b == 0``.

Shapes (last dim contiguous):
  q:      [rows, >= H, 576] bf16, the first H heads are read (a head-padded query is fine),
          or [rows, >= H, 512] with its RoPE part in q_rope [rows, >= H, 64]
  kv_*:   [slots, 1, 576] bf16 or fp8 e4m3 at unit scale, V is the first 512 dims of a
          row; fp8 rows widen to bf16 exactly, so the query and the softmax weights stay
          bf16 either way
  idx_*:  [rows, topk_*] int32 physical slots, -1 masked
  out:    [rows, H, 512] bf16

Small row counts only: the split count shrinks with the rows, and past a few dozen
rows FlashMLA's sparse prefill kernel is as fast.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_G = tl.constexpr(128)
_NEG_LARGE = tl.constexpr(-3.4028234663852886e38)
_BLOCK_H = 16
_BLOCK_K = 64
# Target number of programs across all head blocks and splits.
_TARGET_PROGRAMS = 296


@triton.jit
def _split_kernel(
    q_ptr,
    stride_qt,
    stride_qh,
    q_rope_ptr,
    stride_rt,
    stride_rh,
    kv_a_ptr,
    stride_ka,
    idx_a_ptr,
    stride_ia,
    kv_b_ptr,
    stride_kb,
    idx_b_ptr,
    stride_ib,
    lse_ws_ptr,
    acc_ws_ptr,
    qk_scale,
    H: tl.constexpr,
    D_V: tl.constexpr,
    D_TAIL: tl.constexpr,
    SPLITS_A: tl.constexpr,
    SPLITS_B: tl.constexpr,
    TILES_A: tl.constexpr,
    TILES_B: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """grid = (rows, head_blocks, SPLITS_A + SPLITS_B); one (row, head block, split),
    each split ``TILES_*`` tiles of ``BLOCK_K`` keys of its bank."""
    t = tl.program_id(0)
    pid_h = tl.program_id(1)
    s = tl.program_id(2)
    SPLITS: tl.constexpr = SPLITS_A + SPLITS_B

    if s < SPLITS_A:
        kv_ptr = kv_a_ptr
        stride_k = stride_ka
        idx_row = idx_a_ptr + t * stride_ia
        tiles = TILES_A
        tile_start = s * TILES_A
    else:
        kv_ptr = kv_b_ptr
        stride_k = stride_kb
        idx_row = idx_b_ptr + t * stride_ib
        tiles = TILES_B
        tile_start = (s - SPLITS_A) * TILES_B

    h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < H
    g = tl.arange(0, _G)
    dt = tl.arange(0, D_TAIL)
    q_row = q_ptr + t * stride_qt + h_offs[:, None] * stride_qh
    q0 = tl.load(q_row + g[None, :], mask=h_mask[:, None], other=0.0)
    q1 = tl.load(q_row + (_G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q2 = tl.load(q_row + (2 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q3 = tl.load(q_row + (3 * _G + g)[None, :], mask=h_mask[:, None], other=0.0)
    q_rope_row = q_rope_ptr + t * stride_rt + h_offs[:, None] * stride_rh
    q_tail = tl.load(q_rope_row + dt[None, :], mask=h_mask[:, None], other=0.0)

    m_i = tl.full((BLOCK_H,), _NEG_LARGE, dtype=tl.float32)
    l_i = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc1 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)
    acc3 = tl.zeros((BLOCK_H, _G), dtype=tl.float32)

    k_offs = tl.arange(0, BLOCK_K)
    for j in tl.range(tile_start, tile_start + tiles, num_stages=3):
        key = j * BLOCK_K + k_offs
        slot = tl.load(idx_row + key)
        valid = slot >= 0
        kv_base = kv_ptr + tl.where(valid, slot, 0).to(tl.int64)[:, None] * stride_k
        kv0 = tl.load(kv_base + g[None, :], mask=valid[:, None], other=0.0)
        kv1 = tl.load(kv_base + (_G + g)[None, :], mask=valid[:, None], other=0.0)
        kv2 = tl.load(kv_base + (2 * _G + g)[None, :], mask=valid[:, None], other=0.0)
        kv3 = tl.load(kv_base + (3 * _G + g)[None, :], mask=valid[:, None], other=0.0)
        kv_tail = tl.load(kv_base + (D_V + dt)[None, :], mask=valid[:, None], other=0.0)
        kv0 = kv0.to(tl.bfloat16)
        kv1 = kv1.to(tl.bfloat16)
        kv2 = kv2.to(tl.bfloat16)
        kv3 = kv3.to(tl.bfloat16)
        kv_tail = kv_tail.to(tl.bfloat16)

        scores = tl.dot(q0, tl.trans(kv0))
        scores += tl.dot(q1, tl.trans(kv1))
        scores += tl.dot(q2, tl.trans(kv2))
        scores += tl.dot(q3, tl.trans(kv3))
        scores += tl.dot(q_tail, tl.trans(kv_tail))
        scores = tl.where(valid[None, :], scores * qk_scale, _NEG_LARGE)

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2(m_i - m_new)
        p = tl.exp2(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        p_dot = p.to(tl.bfloat16)
        acc0 = acc0 * alpha[:, None] + tl.dot(p_dot, kv0)
        acc1 = acc1 * alpha[:, None] + tl.dot(p_dot, kv1)
        acc2 = acc2 * alpha[:, None] + tl.dot(p_dot, kv2)
        acc3 = acc3 * alpha[:, None] + tl.dot(p_dot, kv3)
        m_i = m_new

    has_data = l_i > 0.0
    inv = 1.0 / tl.where(has_data, l_i, 1.0)
    lse = tl.where(has_data, tl.log2(tl.where(has_data, l_i, 1.0)) + m_i, _NEG_LARGE)
    row = (t * SPLITS + s) * (tl.num_programs(1) * BLOCK_H) + h_offs
    tl.store(lse_ws_ptr + row, lse)
    acc_row = acc_ws_ptr + row[:, None] * D_V
    tl.store(acc_row + g[None, :], acc0 * inv[:, None])
    tl.store(acc_row + (_G + g)[None, :], acc1 * inv[:, None])
    tl.store(acc_row + (2 * _G + g)[None, :], acc2 * inv[:, None])
    tl.store(acc_row + (3 * _G + g)[None, :], acc3 * inv[:, None])


@triton.jit
def _reduce_kernel(
    lse_ws_ptr,
    acc_ws_ptr,
    out_ptr,
    stride_ot,
    stride_oh,
    valid_ptr,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    D_V: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    D_CHUNK: tl.constexpr,
    HAS_VALID: tl.constexpr,
):
    """grid = (rows, H, D_V // D_CHUNK): one softmax over every split of both banks."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    dc = tl.program_id(2)
    s_offs = tl.arange(0, SPLITS_POW2)
    s_mask = s_offs < SPLITS
    d_offs = dc * D_CHUNK + tl.arange(0, D_CHUNK)
    row = (t * SPLITS + s_offs) * H_PAD + h
    lse = tl.load(lse_ws_ptr + row, mask=s_mask, other=_NEG_LARGE)
    acc = tl.load(
        acc_ws_ptr + row[:, None] * D_V + d_offs[None, :],
        mask=s_mask[:, None],
        other=0.0,
    )
    lse_max = tl.max(lse, axis=0)
    w = tl.exp2(lse - lse_max)
    out = tl.sum(acc * w[:, None], axis=0) / tl.sum(w, axis=0)
    if HAS_VALID:
        out = tl.where(tl.load(valid_ptr + t) != 0, out, 0.0)
    tl.store(out_ptr + t * stride_ot + h * stride_oh + d_offs, out.to(tl.bfloat16))


def _tile_splits(tiles: int, target: int) -> int:
    # Each program processes the same number of complete tiles within a bank.
    splits = max(1, min(tiles, target))
    while tiles % splits:
        splits -= 1
    return splits


def _splits(rows: int, head_blocks: int, topk: int) -> int:
    """Splits of a ``topk``-key bank: about _TARGET_PROGRAMS programs in all."""
    per_row = max(1, _TARGET_PROGRAMS // max(1, rows * head_blocks))
    splits = 1 << (per_row.bit_length() - 1)
    return _tile_splits(topk // _BLOCK_K, splits)


def max_workspace_entries(*, rows: int, num_heads: int) -> int:
    head_blocks = triton.cdiv(num_heads, _BLOCK_H)
    splits = 2 * _splits(rows, head_blocks, 2048)
    return rows * splits * head_blocks * _BLOCK_H


def _slot_stride(kv: torch.Tensor) -> int:
    """Elements from one KV slot to the next: the row width on a static pool,
    the whole entry on a unified pool's per-layer view of its arena."""
    assert kv.dim() in (2, 3) and kv.stride(-1) == 1, (
        f"GLM LoopLM sparse decode reads [slots, (1,) {kv.shape[-1]}] rows of "
        f"contiguous values; got shape {tuple(kv.shape)}, stride {kv.stride()}"
    )
    return kv.stride(0)


def sparse_mla_decode(
    *,
    q: torch.Tensor,
    num_heads: int,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    d_v: int,
    lse_ws: torch.Tensor,
    acc_ws: torch.Tensor,
    valid_rows: Optional[torch.Tensor] = None,
    q_rope: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, num_heads, d_v]`` bf16: one softmax over bank a (and bank b)."""
    if q_rope is None:
        q_rope = q[..., d_v:]
    rows = q.shape[0]
    assert q.dtype == q_rope.dtype == torch.bfloat16
    assert q.stride(-1) == 1 and q_rope.stride(-1) == 1
    assert kv_a.dtype in (torch.bfloat16, torch.float8_e4m3fn), kv_a.dtype
    assert kv_b is None or kv_b.dtype == kv_a.dtype
    d_tail = q_rope.shape[-1]
    assert d_v == 512 and d_tail == 64 and kv_a.shape[-1] == d_v + d_tail
    assert idx_a.dtype == torch.int32 and idx_a.stride(-1) == 1
    topk_a = idx_a.shape[1]
    topk_b = 0 if idx_b is None else idx_b.shape[1]
    assert topk_a % _BLOCK_K == 0 and topk_b % _BLOCK_K == 0, (topk_a, topk_b)
    head_blocks = triton.cdiv(num_heads, _BLOCK_H)
    splits_a = _splits(rows, head_blocks, topk_a)
    splits_b = 0
    if topk_b:
        # Aim for equal work per split, bounded by one bank's workspace.
        target = min(splits_a * topk_b // topk_a, _splits(rows, head_blocks, 2048))
        splits_b = _tile_splits(topk_b // _BLOCK_K, target)
    splits = splits_a + splits_b
    h_pad = head_blocks * _BLOCK_H
    entries = rows * splits * h_pad
    if lse_ws.numel() < entries or acc_ws.numel() < entries * d_v:
        raise ValueError("Insufficient partial buffers for split MLA decode")
    lse_ws = lse_ws[:entries]
    acc_ws = acc_ws[: entries * d_v]
    out = torch.empty((rows, num_heads, d_v), dtype=torch.bfloat16, device=q.device)
    if rows == 0:
        return out
    kv_b_arg = kv_a if kv_b is None else kv_b
    idx_b_arg = idx_a if idx_b is None else idx_b
    _split_kernel[(rows, head_blocks, splits)](
        q,
        q.stride(0),
        q.stride(1),
        q_rope,
        q_rope.stride(0),
        q_rope.stride(1),
        kv_a,
        _slot_stride(kv_a),
        idx_a,
        idx_a.stride(0),
        kv_b_arg,
        _slot_stride(kv_b_arg),
        idx_b_arg,
        idx_b_arg.stride(0),
        lse_ws,
        acc_ws,
        float(sm_scale) * _LOG2E,
        H=num_heads,
        D_V=d_v,
        D_TAIL=d_tail,
        SPLITS_A=splits_a,
        SPLITS_B=splits_b,
        TILES_A=topk_a // _BLOCK_K // splits_a,
        TILES_B=topk_b // _BLOCK_K // splits_b if splits_b else 0,
        BLOCK_H=_BLOCK_H,
        BLOCK_K=_BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    d_chunk = 128
    _reduce_kernel[(rows, num_heads, d_v // d_chunk)](
        lse_ws,
        acc_ws,
        out,
        out.stride(0),
        out.stride(1),
        valid_rows if valid_rows is not None else out,
        H=num_heads,
        H_PAD=h_pad,
        D_V=d_v,
        SPLITS=splits,
        SPLITS_POW2=triton.next_power_of_2(splits),
        D_CHUNK=d_chunk,
        HAS_VALID=valid_rows is not None,
        num_warps=4,
    )
    return out

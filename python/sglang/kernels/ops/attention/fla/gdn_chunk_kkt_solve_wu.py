"""Fused BF16 KKT solve and W/U construction for 64-token GDN chunks.

Solve and recompute arithmetic adapted from SGLang for SAIL ba98b340,
sglang/kernels/ops/attention/fla/{chunk_fwd,wy_fast}.py, originally adapted
from fla-org/flash-linear-attention (fla/ops/gated_delta_rule).
Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.chunk_fwd import _MERGE_DOT_PRECISION
from sglang.kernels.ops.attention.fla.op import safe_exp


@triton.jit
def _right_operand(
    x,
    gate,
    beta,
    row,
    col,
    seq,
    heads: tl.constexpr,
    features: tl.constexpr,
    BC: tl.constexpr,
    BF: tl.constexpr,
    DECAY: tl.constexpr,
):
    p = tl.make_block_ptr(
        x, (seq, features), (heads * features, 1), (row, col), (BC, BF), (1, 0)
    )
    y = tl.load(p, boundary_check=(0, 1), padding_option="zero")
    by = y * beta[:, None]
    if DECAY:
        by = by * tl.exp(gate)[:, None]
    return by.to(tl.bfloat16)


@triton.jit
def _store_product(
    dst,
    value,
    row,
    col,
    seq,
    heads: tl.constexpr,
    dim: tl.constexpr,
    BC: tl.constexpr,
    BF: tl.constexpr,
):
    p = tl.make_block_ptr(
        dst, (seq, dim), (heads * dim, 1), (row, col), (BC, BF), (1, 0)
    )
    tl.store(p, value.to(tl.bfloat16), boundary_check=(0, 1))


@triton.jit
def _project(
    inverse,
    src,
    dst,
    gate,
    beta,
    start,
    length,
    HS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BC: tl.constexpr,
    BF: tl.constexpr,
    DECAY: tl.constexpr,
    HALF: tl.constexpr,
):
    # U = inverse @ (beta * V), W = inverse @ (beta * exp(g) * K).
    # The lower triangle is packed in row order: 00, 10, 11, 20, ...
    for tile in tl.static_range(D // BF):
        col = tile * BF
        rhs = ()
        for j in tl.static_range(4):
            value = _right_operand(
                src, gate[j], beta[j], start + j * BC, col, length, HS, D, BC, BF, DECAY
            )
            rhs += (value,)
        for r in tl.static_range(2 if HALF else 4):
            acc = tl.zeros((BC, BF), tl.float32)
            for c in tl.static_range(r + 1):
                a = inverse[r * (r + 1) // 2 + c]
                acc = tl.dot(a, rhs[c], acc, allow_tf32=False)
            _store_product(dst, acc, start + r * BC, col, length, H, D, BC, BF)


@triton.jit
def _masked_row_fragment(values, i):
    # Native SGLang selection of a row from a 16 x 16 lower-triangular tile.
    offsets = tl.arange(0, 16)
    selected = tl.sum(tl.where((offsets == i)[:, None], values, 0.0), 0)
    return tl.where(offsets < i, selected, 0.0)[:, None]


@triton.jit
def _solve_rows(a, row, start, length, GROUP: tl.constexpr):
    # Forward substitution: before row i is updated it still holds -L[i].
    block = tl.arange(0, 16)
    src = _masked_row_fragment(a, row)
    update = a + tl.sum(src * a, 0)[None, :]
    return tl.where(((block == row) & (start + row < length))[:, None], update, a)


@triton.jit
def _load_scalar(x, start, length, H: tl.constexpr, BC: tl.constexpr):
    p = tl.make_block_ptr(x, (length,), (H,), (start,), (BC,), (0,))
    return tl.load(p, boundary_check=(0,), padding_option="zero").to(tl.float32)


@triton.jit
def _load_key(
    k,
    row,
    col,
    length,
    Hg: tl.constexpr,
    D: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.make_block_ptr(k, (length, D), (Hg * D, 1), (row, col), (BC, BK), (1, 0))
    return tl.load(p, boundary_check=(0, 1), padding_option="zero")


@triton.jit
def _short_chunk(
    k,
    v,
    g,
    beta,
    w,
    u,
    start,
    length,
    H: tl.constexpr,
    Hg: tl.constexpr,
    D: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
    BF: tl.constexpr,
):
    # One diagonal tile; no inter-tile products.
    idx = tl.arange(0, BC)
    rows = start + idx
    gate = tl.load(g + rows * H, rows < length, 0.0)
    rate = tl.load(beta + rows * H, rows < length, 0.0)
    gram = tl.zeros((BC, BC), tl.float32)
    for j in range(tl.cdiv(D, BK)):
        key = _load_key(k, start, j * BK, length, Hg, D, BC, BK)
        gram += tl.dot(key, tl.trans(key))
    gram *= safe_exp(gate[:, None] - gate[None, :])
    inv = -tl.where(idx[:, None] > idx[None, :], gram, 0.0) * rate[:, None]
    coeff = tl.where(inv != 0.0, inv, 0.0)
    for i in range(2, length - start):
        line = _masked_row_fragment(coeff, i)
        delta = tl.sum(line * inv, 0)
        inv = tl.where((idx == i)[:, None], inv + delta[None, :], inv)
    a = (inv + (idx[:, None] == idx[None, :])).to(tl.bfloat16)
    for j in tl.range(tl.cdiv(D, BF), num_stages=1):
        col = j * BF
        xk = _right_operand(k, gate, rate, start, col, length, Hg, D, BC, BF, True)
        xv = _right_operand(v, gate, rate, start, col, length, H, D, BC, BF, False)
        _store_product(w, tl.dot(a, xk), start, col, length, H, D, BC, BF)
        _store_product(
            u, tl.dot(a, xv, allow_tf32=False), start, col, length, H, D, BC, BF
        )


@triton.jit
def _merge_dot(a, b):
    return tl.dot(a, b, input_precision=_MERGE_DOT_PRECISION)


@triton.jit
def gdn_chunk_kkt_solve_wu_kernel(
    k,
    v,
    g,
    beta,
    w,
    u,
    cu_seqlens,
    chunk_indices,
    H: tl.constexpr,
    Hg: tl.constexpr,
    D: tl.constexpr,
    HALF: tl.constexpr,
    SHORT_TAILS: tl.constexpr,
    FLAT_GRID: tl.constexpr,
):
    # One warp per (packed chunk, V head). Adjacent heads share a key.
    BC: tl.constexpr = 16
    BK: tl.constexpr = 64
    BF: tl.constexpr = 32
    if FLAT_GRID:
        head = tl.program_id(0) % H
        chunk = tl.program_id(0) // H
    else:
        head, chunk = tl.program_id(0), tl.program_id(1)
    request = tl.load(chunk_indices + 2 * chunk).to(tl.int32)
    start = tl.load(chunk_indices + 2 * chunk + 1).to(tl.int64) * 64
    bos = tl.load(cu_seqlens + request).to(tl.int64)
    T = tl.load(cu_seqlens + request + 1).to(tl.int64) - bos
    if start >= T:
        return

    # Rebase all pointers in int64 before using Triton block-local offsets.
    bos = bos + start
    T = tl.minimum(T - start, 64).to(tl.int32)
    start = tl.full((), 0, tl.int32)
    offset = bos * H + head
    k += (bos * Hg + head // (H // Hg)) * D
    v += offset * D
    w += offset * D
    u += offset * D
    g += offset
    beta += offset
    if SHORT_TAILS:
        if T - start <= BC:
            _short_chunk(k, v, g, beta, w, u, start, T, H, Hg, D, BC, BK, BF)
            return

    # Four 16-row tiles form the lower triangle of K @ K.T.
    r0, r1, r2, r3 = start, start + BC, start + 2 * BC, start + 3 * BC
    gates = ()
    rates = ()
    for j in tl.static_range(4):
        rates += (_load_scalar(beta, start + j * BC, T, H, BC),)
        gates += (_load_scalar(g, start + j * BC, T, H, BC),)

    zero = tl.zeros((BC, BC), tl.float32)
    a00, a11, a22, a33 = zero, zero, zero, zero
    a10, a20, a21, a30, a31, a32 = zero, zero, zero, zero, zero, zero
    for tile in tl.static_range(D // BK):
        col = tile * BK
        k0 = _load_key(k, r0, col, T, Hg, D, BC, BK)
        a00 += tl.dot(k0, tl.trans(k0))
        if r1 < T:
            k1 = _load_key(k, r1, col, T, Hg, D, BC, BK)
            a11 += tl.dot(k1, tl.trans(k1))
            a10 += tl.dot(k1, tl.trans(k0))
            if r2 < T:
                k2 = _load_key(k, r2, col, T, Hg, D, BC, BK)
                a22 += tl.dot(k2, tl.trans(k2))
                a20 += tl.dot(k2, tl.trans(k0))
                a21 += tl.dot(k2, tl.trans(k1))
                if r3 < T:
                    k3 = _load_key(k, r3, col, T, Hg, D, BC, BK)
                    a33 += tl.dot(k3, tl.trans(k3))
                    a30 += tl.dot(k3, tl.trans(k0))
                    a31 += tl.dot(k3, tl.trans(k1))
                    a32 += tl.dot(k3, tl.trans(k2))

    # L[i,j] = beta[i] * exp(g[i]-g[j]) * dot(K[i],K[j]) for j < i.
    gram = (a00, a10, a11, a20, a21, a22, a30, a31, a32, a33)
    lower = ()
    idx = tl.arange(0, BC)
    for r in tl.static_range(4):
        for c in tl.static_range(r + 1):
            tile_value = gram[r * (r + 1) // 2 + c]
            value = tile_value * safe_exp(gates[r][:, None] - gates[c][None, :])
            if r == c:
                valid = start + r * BC + idx < T
                mask = (idx[:, None] > idx[None, :]) & valid[:, None] & valid[None, :]
                value = tl.where(mask, value, 0.0)
            lower += (value * rates[r][:, None],)

    # Solve four diagonal blocks together. For rows 0..7 the
    # strictly lower triangle only needs columns 0..7.
    l00, l10, l11, l20, l21, l22, l30, l31, l32, l33 = lower
    d0, d1, d2, d3 = -l00, -l11, -l22, -l33
    for i in range(2, min(8, T - start)):
        d0 = _solve_rows(d0, i, r0, T, "low")
        d1 = _solve_rows(d1, i, r1, T, "low")
        d2 = _solve_rows(d2, i, r2, T, "low")
        d3 = _solve_rows(d3, i, r3, T, "low")
    for i in range(8, min(BC, T - start)):
        d0 = _solve_rows(d0, i, r0, T, "high")
        d1 = _solve_rows(d1, i, r1, T, "high")
        d2 = _solve_rows(d2, i, r2, T, "high")
        d3 = _solve_rows(d3, i, r3, T, "high")

    # Merge (I + L)^-1, preserving FP32 multiplication order.
    eye = idx[:, None] == idx[None, :]
    d0, d1, d2, d3 = d0 + eye, d1 + eye, d2 + eye, d3 + eye
    m10 = -_merge_dot(_merge_dot(d1, l10), d0)
    m21 = -_merge_dot(_merge_dot(d2, l21), d1)
    m32 = -_merge_dot(_merge_dot(d3, l32), d2)
    m20 = -_merge_dot(d2, _merge_dot(l20, d0) + _merge_dot(l21, m10))
    m31 = -_merge_dot(d3, _merge_dot(l31, d1) + _merge_dot(l32, m21))
    m30 = -_merge_dot(
        d3, _merge_dot(l30, d0) + _merge_dot(l31, m10) + _merge_dot(l32, m20)
    )

    merged = (d0, m10, d1, m20, m21, d2, m30, m31, m32, d3)
    inverse = ()
    for j in tl.static_range(10):
        inverse += (merged[j].to(tl.bfloat16),)
    _project(inverse, v, u, gates, rates, start, T, H, H, D, BC, BF, False, HALF)
    _project(inverse, k, w, gates, rates, start, T, Hg, H, D, BC, BF, True, HALF)


def gdn_chunk_kkt_solve_wu(k, v, g_cumsum, beta, *, cu_seqlens, chunk_indices):
    """Return BF16 W and U for packed 64-token GDN chunks on 890P.

    K and V are [1, tokens, heads, 128]. Each V head has one FP32
    beta and log-gate prefix per token. Prefixes restart every 64
    tokens within each request.
    chunk_indices must list each valid (request, local chunk) exactly once.
    Padding rows are allowed if their start is at or beyond the request length.
    """
    if cu_seqlens is None or chunk_indices is None:
        raise ValueError(
            "GDN KKT/WU fusion requires packed request offsets and chunk indices"
        )
    if k.ndim != 4 or v.ndim != 4:
        raise ValueError("Expected rank-4 K and V")
    batch, tokens, k_heads, dim = k.shape
    v_heads = v.shape[2]
    if batch != 1 or dim != 128 or v.shape != (1, tokens, v_heads, dim):
        raise ValueError("Expected packed K and V with 128 features per head")
    if not (v_heads > 0 and k_heads > 0 and v_heads % k_heads == 0):
        raise ValueError("V heads must be a positive multiple of K heads")
    if k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise TypeError("K and V must be BF16")
    if g_cumsum.dtype != torch.float32 or beta.dtype != torch.float32:
        raise TypeError("Gate prefix and beta must be FP32")
    if g_cumsum.shape != (1, tokens, v_heads) or beta.shape != g_cumsum.shape:
        raise ValueError(
            "Gate prefix and beta must contain one scalar per token and V head"
        )
    if cu_seqlens.ndim != 1 or chunk_indices.ndim != 2 or chunk_indices.size(1) != 2:
        raise ValueError("Expected flat offsets and [chunk_count, 2] chunk indices")
    for meta in (cu_seqlens, chunk_indices):
        if meta.dtype not in (torch.int32, torch.int64):
            raise TypeError("Offsets and chunk indices must be int32 or int64")
    for t in (k, v, g_cumsum, beta, cu_seqlens, chunk_indices):
        if t.device != k.device or not t.is_contiguous():
            raise ValueError(
                "GDN KKT/WU fusion inputs must be contiguous on the same device"
            )

    chunks = chunk_indices.size(0)
    w = k.new_empty((1, tokens, v_heads, dim))
    u = torch.empty_like(v)
    if not chunks:
        return w, u

    # Fixed-capacity tables may contain padding; capacity cannot bound live chunks.
    max_chunk_bound = min(tokens, 64)
    # For mixed chunks the extra branch pays off only with enough work
    # to amortize a slower final wave. No device metadata readback.
    short_dominated = tokens <= 16 * chunks and chunks * v_heads >= 512
    args = (k, v, g_cumsum, beta, w, u, cu_seqlens, chunk_indices)
    # The y dimension is limited to 65535 blocks. Keep the same order in 1D.
    flat_grid = chunks > 65535
    grid = (v_heads * chunks, 1) if flat_grid else (v_heads, chunks)
    options = dict(
        H=v_heads,
        Hg=k_heads,
        D=dim,
        FLAT_GRID=flat_grid,
        HALF=max_chunk_bound <= 32,
        SHORT_TAILS=max_chunk_bound <= 16 or short_dominated,
        num_warps=1,
        num_stages=3,
    )
    with torch.cuda.device(k.device):
        gdn_chunk_kkt_solve_wu_kernel[grid](*args, **options)
    return w, u

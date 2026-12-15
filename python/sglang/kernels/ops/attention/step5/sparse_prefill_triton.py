# SPDX-License-Identifier: Apache-2.0
"""Triton Step5 grouped-union sparse prefill for devices without CuTe DSL.

Step5 keeps a single KV head shared by every query head, so the gather of K/V
over a group's union is identical for all query heads. Each CTA therefore
covers a block of query heads (``HB``) and one query group, loading every
union token once and reusing it across the heads' QK and PV products. The
192-wide head dim is split into 128 + 64 columns of dots so neither the loads
nor the MMA touch padding, softmax runs in base-2 space (exp2), and the
online-softmax rescale is fused into the PV dot accumulator.

A union entry ``window_idx`` expands to eight KV tokens::

    phys_region    = union_physical[group, window_idx]   # physical region id
    logical_region = union_logical[group, window_idx]    # logical region id
    phys_tok       = phys_region * 8 + lane              # -> K/V slot
    logical_tok    = logical_region * 8 + lane           # -> causal position

A key is usable only when all three hold, exactly as the SM90 exact-union mask:

1. physical slot valid: ``0 <= phys_region < slots // 8``
2. membership selects this query: ``(membership[group, window_idx] >> q_slot) & 1``
3. causal: ``logical_region >= 0`` and ``logical_tok <= query_positions[row]``

GQA has a single KV head, so every logical head shares the same K/V. Output is
BF16; LSE is the natural logarithm of the softmax denominator. Empty rows write
zero output and ``-inf`` LSE; rows outside the group's range are left untouched.
"""

import torch
import triton
import triton.language as tl

_Q_GROUP = 16
_BLOCK_N = 64
_MAX_HEADS_PER_CTA = 8
_D1 = 128
_D2 = 64


@triton.jit
def _union_prefill_kernel(
    Q,
    K,
    V,
    UNION_PHYSICAL,
    UNION_LOGICAL,
    UNION_COUNTS,
    MEMBERSHIP,
    POSITIONS,
    GROUP_START,
    GROUP_END,
    OUT,
    LSE,
    num_rows,
    num_slots,
    softmax_scale,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D1: tl.constexpr,
    BLOCK_D2: tl.constexpr,
    HB: tl.constexpr,
    NB: tl.constexpr,
    MAX_REGIONS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # One-dimensional grid: head blocks of a group stay adjacent so their
    # identical K/V streams share cache, and groups never hit grid.y's limit.
    pid = tl.program_id(0)
    group = pid // NB
    head_block = pid % NB
    q_base = tl.load(GROUP_START + group)
    q_end = tl.load(GROUP_END + group)
    q_len = tl.minimum(q_end - q_base, BLOCK_M)
    num_regions = tl.minimum(tl.load(UNION_COUNTS + group), MAX_REGIONS)
    num_tokens = num_regions * 8

    # Row m is query (m % BLOCK_M) of head (head_block * HB + m // BLOCK_M).
    m = tl.arange(0, HB * BLOCK_M)
    h_local = m // BLOCK_M
    q_local = m % BLOCK_M
    head = head_block * HB + h_local
    q_row = q_base + q_local
    row_valid = (q_local < q_len) & (q_row < num_rows) & (head < HEADS)
    q_pos = tl.load(POSITIONS + q_row, mask=row_valid, other=0)

    dims1 = tl.arange(0, BLOCK_D1)
    dims2 = tl.arange(0, BLOCK_D2)
    q_off = (q_row * HEADS + head) * D
    q1 = tl.load(
        Q + q_off[:, None] + dims1[None, :], mask=row_valid[:, None], other=0.0
    )
    q2 = tl.load(
        Q + q_off[:, None] + BLOCK_D1 + dims2[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    acc1 = tl.zeros((HB * BLOCK_M, BLOCK_D1), dtype=tl.float32)
    acc2 = tl.zeros((HB * BLOCK_M, BLOCK_D2), dtype=tl.float32)
    row_max = tl.full((HB * BLOCK_M,), -float("inf"), dtype=tl.float32)
    row_sum = tl.zeros((HB * BLOCK_M,), dtype=tl.float32)
    num_slots_b = num_slots // 8
    scale2 = softmax_scale * 1.4426950408889634

    for start in range(0, num_tokens, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        in_range = offs < num_tokens
        region = offs >> 3
        lane = offs & 7
        union_off = group * MAX_REGIONS + region
        physical = tl.load(UNION_PHYSICAL + union_off, mask=in_range, other=-1)
        logical = tl.load(UNION_LOGICAL + union_off, mask=in_range, other=-1)
        mask_bits = tl.load(MEMBERSHIP + union_off, mask=in_range, other=0)
        key_valid = (
            in_range & (physical >= 0) & (physical < num_slots_b) & (logical >= 0)
        )
        slot = tl.where(key_valid, physical * 8 + lane, 0)
        kv_row = slot[:, None] * D

        k1 = tl.load(K + kv_row + dims1[None, :], mask=key_valid[:, None], other=0.0)
        k2 = tl.load(
            K + kv_row + BLOCK_D1 + dims2[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )
        scores = (
            tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
            + tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
        ) * scale2

        token_pos = logical * 8 + lane
        selected = ((mask_bits[None, :] >> q_local[:, None]) & 1) != 0
        causal = token_pos[None, :] <= q_pos[:, None]
        keep = key_valid[None, :] & selected & causal & row_valid[:, None]
        scores = tl.where(keep, scores, -float("inf"))

        block_max = tl.max(scores, 1)
        new_max = tl.maximum(row_max, block_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(row_max - safe_max)
        probs = tl.exp2(scores - safe_max[:, None])
        row_sum = row_sum * alpha + tl.sum(probs, 1)

        v1 = tl.load(V + kv_row + dims1[None, :], mask=key_valid[:, None], other=0.0)
        v2 = tl.load(
            V + kv_row + BLOCK_D1 + dims2[None, :],
            mask=key_valid[:, None],
            other=0.0,
        )
        probs_bf16 = probs.to(tl.bfloat16)
        acc1 = tl.dot(probs_bf16, v1, acc=acc1 * alpha[:, None], out_dtype=tl.float32)
        acc2 = tl.dot(probs_bf16, v2, acc=acc2 * alpha[:, None], out_dtype=tl.float32)
        row_max = new_max

    positive = row_sum > 0
    denom = tl.where(positive, row_sum, 1.0)
    inv_sum = 1.0 / denom
    # row_max/probs live in base-2 space; convert the LSE back to natural log.
    lse = tl.where(
        positive, (row_max + tl.log2(denom)) * 0.6931471805599453, -float("inf")
    )
    tl.store(
        OUT + q_off[:, None] + dims1[None, :],
        (acc1 * inv_sum[:, None]).to(OUT.dtype.element_ty),
        mask=row_valid[:, None],
    )
    tl.store(
        OUT + q_off[:, None] + BLOCK_D1 + dims2[None, :],
        (acc2 * inv_sum[:, None]).to(OUT.dtype.element_ty),
        mask=row_valid[:, None],
    )
    tl.store(LSE + q_row * HEADS + head, lse, mask=row_valid)


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    union_physical: torch.Tensor,
    union_logical: torch.Tensor,
    union_counts: torch.Tensor,
    membership: torch.Tensor,
    group_query_start: torch.Tensor,
    group_query_end: torch.Tensor,
    query_positions: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    softmax_scale: float,
) -> None:
    """Run grouped-union prefill; K/V are native [slots,1,192] BF16.

    Argument order mirrors the CuTe ``compile_prefill`` call so
    ``step5_sparse_prefill`` can pick a backend without reshaping its call site.
    """
    groups = group_query_start.shape[0]
    rows, heads, head_dim = q.shape
    if not groups or not rows:
        return
    if head_dim != _D1 + _D2:
        raise NotImplementedError("Step5 Triton sparse prefill requires head_dim=192")
    head_block = min(heads, _MAX_HEADS_PER_CTA)
    num_blocks = triton.cdiv(heads, head_block)
    _union_prefill_kernel[(num_blocks * groups,)](
        q,
        k,
        v,
        union_physical,
        union_logical,
        union_counts,
        membership,
        query_positions,
        group_query_start,
        group_query_end,
        out,
        lse,
        rows,
        k.shape[0],
        softmax_scale,
        HEADS=heads,
        D=head_dim,
        BLOCK_D1=_D1,
        BLOCK_D2=_D2,
        HB=head_block,
        NB=num_blocks,
        MAX_REGIONS=union_physical.shape[1],
        BLOCK_M=_Q_GROUP,
        BLOCK_N=_BLOCK_N,
        num_warps=8,
        num_stages=2,
    )

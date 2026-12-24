# SPDX-License-Identifier: Apache-2.0
"""Triton Step5 sparse decode for devices without CuTe DSL.

Tiled over query heads (BLOCK_M) and top-k tokens (BLOCK_N) so both the
QK^T and PV products run on tensor cores via tl.dot. The 192-wide head dim
is split into 128 + 64 columns of dots so neither the loads nor the MMA
touch the 256-wide padding the per-(row, head) version needed for tl.arange.
Softmax runs in base-2 space (exp2) and the PV accumulation is fused into
the dot epilogue.

Each row's ``packed_regions[row, win]`` is an int64 whose high word is the
physical region id and low word the logical start token::

    phys_region = packed >> 32          # -> K/V slot region
    start_tok   = packed & 0xFFFFFFFF    # -> logical position of lane 0

A key is usable only when the packed int64 is non-negative, the physical slot
is valid (``0 <= phys_region < slots // 8``), it lies within the row's
``counts[row]`` selected windows, and is causal (``logical_tok <
causal_lengths[row]``).

GQA has a single KV head, so all logical heads share K/V. Rows at or beyond
``valid_rows[0]`` (or with zero counts) write zero output and ``-inf`` LSE.
Only BF16 K/V is supported; the FP8 paged path is not implemented.
"""

import torch
import triton
import triton.language as tl

_BLOCK_M = 16
_BLOCK_N = 128
_D1 = 128
_D2 = 64


@triton.jit
def _sparse_decode_kernel(
    Q,
    K,
    V,
    PACKED32,
    COUNTS,
    CAUSAL_LENGTHS,
    VALID_ROWS,
    OUT,
    LSE,
    num_slots,
    softmax_scale,
    HEADS: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D1: tl.constexpr,
    BLOCK_D2: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)
    head_block = tl.program_id(1)
    heads = head_block * BLOCK_M + tl.arange(0, BLOCK_M)
    head_valid = heads < HEADS

    valid_limit = tl.load(VALID_ROWS)
    live = row < valid_limit
    count = tl.minimum(tl.load(COUNTS + row), WIDTH)
    count = tl.where(live, count, 0)
    num_tokens = count * 8
    causal = tl.load(CAUSAL_LENGTHS + row)

    dims1 = tl.arange(0, BLOCK_D1)
    dims2 = tl.arange(0, BLOCK_D2)
    q_row = row * (HEADS * D) + heads[:, None] * D
    q1 = tl.load(
        Q + q_row + dims1[None, :],
        mask=head_valid[:, None],
        other=0.0,
    )
    q2 = tl.load(
        Q + q_row + BLOCK_D1 + dims2[None, :],
        mask=head_valid[:, None],
        other=0.0,
    )

    acc1 = tl.zeros((BLOCK_M, BLOCK_D1), dtype=tl.float32)
    acc2 = tl.zeros((BLOCK_M, BLOCK_D2), dtype=tl.float32)
    row_max = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
    row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_slots_b = num_slots // 8
    scale2 = softmax_scale * 1.4426950408889634

    for start in range(0, num_tokens, BLOCK_N):
        offs = start + tl.arange(0, BLOCK_N)
        in_range = offs < num_tokens
        region = offs >> 3
        lane = offs & 7
        packed_off = row * (2 * WIDTH) + 2 * region
        start_tok = tl.load(PACKED32 + packed_off, mask=in_range, other=-1)
        physical = tl.load(PACKED32 + packed_off + 1, mask=in_range, other=-1)
        key_valid = (
            in_range
            & (start_tok >= 0)
            & (physical >= 0)
            & (physical < num_slots_b)
            & ((start_tok + lane) < causal)
        )
        slot = tl.where(key_valid, physical * 8 + lane, 0)
        kv_row = slot[:, None] * D
        kv_mask = key_valid[:, None]

        k1 = tl.load(K + kv_row + dims1[None, :], mask=kv_mask, other=0.0)
        k2 = tl.load(
            K + kv_row + BLOCK_D1 + dims2[None, :], mask=kv_mask, other=0.0
        )
        scores = (
            tl.dot(q1, tl.trans(k1), out_dtype=tl.float32)
            + tl.dot(q2, tl.trans(k2), out_dtype=tl.float32)
        ) * scale2
        scores = tl.where(key_valid[None, :], scores, -float("inf"))

        block_max = tl.max(scores, 1)
        new_max = tl.maximum(row_max, block_max)
        safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
        alpha = tl.exp2(row_max - safe_max)
        probs = tl.exp2(scores - safe_max[:, None])
        row_sum = row_sum * alpha + tl.sum(probs, 1)

        v1 = tl.load(V + kv_row + dims1[None, :], mask=kv_mask, other=0.0)
        v2 = tl.load(
            V + kv_row + BLOCK_D1 + dims2[None, :], mask=kv_mask, other=0.0
        )
        probs_bf16 = probs.to(tl.bfloat16)
        acc1 = tl.dot(
            probs_bf16, v1, acc=acc1 * alpha[:, None], out_dtype=tl.float32
        )
        acc2 = tl.dot(
            probs_bf16, v2, acc=acc2 * alpha[:, None], out_dtype=tl.float32
        )
        row_max = new_max

    positive = row_sum > 0
    denom = tl.where(positive, row_sum, 1.0)
    inv_sum = 1.0 / denom
    # row_max/probs live in base-2 space; convert the LSE back to natural log.
    lse = tl.where(
        positive, (row_max + tl.log2(denom)) * 0.6931471805599453, -float("inf")
    )
    out_row = row * (HEADS * D) + heads[:, None] * D
    out_mask = head_valid[:, None]
    tl.store(
        OUT + out_row + dims1[None, :],
        (acc1 * inv_sum[:, None]).to(OUT.dtype.element_ty),
        mask=out_mask,
    )
    tl.store(
        OUT + out_row + BLOCK_D1 + dims2[None, :],
        (acc2 * inv_sum[:, None]).to(OUT.dtype.element_ty),
        mask=out_mask,
    )
    tl.store(LSE + row * HEADS + heads, lse, mask=head_valid)


def launch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    packed_regions: torch.Tensor,
    counts: torch.Tensor,
    causal_lengths: torch.Tensor,
    valid_rows: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    softmax_scale: float,
) -> None:
    """Run a single-pass decode: K/V are native [slots,1,192] BF16.

    No split-KV partitioning or merge, so ``out`` is the final BF16 attention
    of shape ``[rows, heads, 192]`` and ``lse`` the FP32 natural log-sum-exp
    ``[rows, heads]``.
    """
    if k.dtype != torch.bfloat16:
        raise ValueError("Step5 Triton sparse decode supports only BF16 K/V")
    rows, heads, head_dim = q.shape
    if not rows:
        return
    if head_dim != _D1 + _D2:
        raise NotImplementedError("Step5 Triton sparse decode requires head_dim=192")
    _sparse_decode_kernel[(rows, triton.cdiv(heads, _BLOCK_M))](
        q,
        k,
        v,
        packed_regions.view(torch.int32),
        counts,
        causal_lengths,
        valid_rows,
        out,
        lse,
        k.shape[0],
        softmax_scale,
        HEADS=heads,
        D=head_dim,
        BLOCK_D1=_D1,
        BLOCK_D2=_D2,
        WIDTH=packed_regions.shape[1],
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
        num_stages=2,
    )

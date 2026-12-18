# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Adapted from vLLM models/step5/nvidia/ops/triton/router_bias.py.

Preserves sigmoid probabilities from the selected logits, ordered normalization,
and scale. This leaf uses one fixed launch configuration, not vLLM's optional
driver-launch cache or autotuner. Public metadata validation owns buffer safety.

One CTA per token row and one warp per CTA. Each selection round takes a plain
float max, then finds the smallest expert id among equal scores with an int32
min reduction. That keeps the left tie-break without an index-returning
reduction or a 64-bit key. The eight selected logits are loaded together after
selection, so global-load and sigmoid latency do not extend the dependent
selection chain. A single warp keeps every round inside warp shuffles rather
than a shared-memory round trip.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _step5_router_topk_kernel(
    logits,
    bias,
    weights_out,
    ids_out,
    logits_stride,
    weights_stride,
    ids_stride,
    num_token_non_padded,
    HAS_PADDING: tl.constexpr,
    SPLIT_K: tl.constexpr = 1,
    split_stride: tl.constexpr = 0,
):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, 512)
    valid = expert < 352
    gating = tl.load(logits + row * logits_stride + expert, mask=valid, other=0)
    for split in tl.static_range(1, SPLIT_K):
        gating += tl.load(
            logits + split * split_stride + row * logits_stride + expert,
            mask=valid,
            other=0,
        )
    probability = tl.sigmoid(gating.to(tl.float32))
    correction = tl.load(bias + expert, mask=valid, other=0).to(tl.float32)
    correction = tl.where(valid, correction, -float("inf"))
    scores = tl.where(valid, probability + correction, -float("inf"))
    has_bad = tl.max((gating != gating).to(tl.int32), axis=0) > 0

    # Folding -0.0 into +0.0 lets score equality implement the left tie-break:
    # the second reduction selects the smallest expert id among equal scores.
    scores = scores + 0.0

    indices = tl.zeros((8,), dtype=tl.int32)
    slot = tl.arange(0, 8)
    for k in tl.static_range(8):
        best = tl.max(scores, axis=0)
        index = tl.min(tl.where(scores == best, expert, 512), axis=0).to(tl.int32)
        indices = tl.where(slot == k, index, indices)
        scores = tl.where(expert == index, -float("inf"), scores)

    # NaN rows are overwritten below, but still execute the load. A padding
    # winner must never read outside the logical logits row.
    if SPLIT_K == 1:
        selected_logits = tl.load(
            logits + row * logits_stride + indices,
            mask=(indices >= 0) & (indices < 352),
            other=0,
        ).to(tl.float32)
    else:
        selected_logits = tl.gather(gating, tl.minimum(indices, 511), 0)
    # Bias affects selection only. Subtracting it from the rounded score can
    # erase small probabilities and change normalized routing weights.
    weights = tl.sigmoid(selected_logits)
    total = 0.0
    for k in tl.static_range(8):
        total += tl.sum(tl.where(slot == k, weights, 0.0), axis=0)

    weights = weights / (total + 1e-20)
    weights = weights * 3.0
    weights = tl.where(has_bad, 0.0, weights)
    indices = tl.where(has_bad, 0, indices)
    tl.store(weights_out + row * weights_stride + slot, weights)
    if HAS_PADDING:
        indices = tl.where(row < tl.load(num_token_non_padded), indices, -1)
    tl.store(ids_out + row * ids_stride + slot, indices)


@triton.jit
def _step5_router_partials(
    Hidden,
    Weight,
    Partial,
    rows: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # Step5 uses 4096 input channels and 352 experts.
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(2)
    base = 64 // SPLIT_K
    remainder = 64 % SPLIT_K
    start = split * base + tl.minimum(split, remainder)
    steps = base + (split < remainder).to(tl.int32)
    k = start * 64 + tl.arange(0, 64)
    x = Hidden + m[:, None] * 4096 + k[None, :]
    w = Weight + n[:, None] * 4096 + k[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for _ in range(steps):
        a = tl.load(x, m[:, None] < rows, other=0)
        b = tl.load(w, n[:, None] < 352, other=0)
        acc = tl.dot(a, tl.trans(b), acc)
        x += 64
        w += 64
    tl.store(
        Partial + (split * rows + m[:, None]) * 352 + n[None, :],
        acc,
        (m[:, None] < rows) & (n[None, :] < 352),
    )


def step5_fused_router(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    num_token_non_padded: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Step5's BF16 router and merge split-K directly into sigmoid Top8."""
    if (
        hidden.ndim != 2
        or hidden.shape[1] != 4096
        or weight.shape != (352, 4096)
        or bias.shape != (352,)
        or hidden.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or bias.dtype != torch.float32
        or not hidden.is_cuda
        or any(
            t.device != hidden.device or not t.is_contiguous()
            for t in (hidden, weight, bias)
        )
    ):
        raise ValueError(
            "Step5 fused router requires contiguous BF16 inputs and FP32 bias"
        )
    if num_token_non_padded is not None and (
        num_token_non_padded.dtype != torch.int32
        or num_token_non_padded.numel() != 1
        or num_token_non_padded.device != hidden.device
    ):
        raise ValueError("padding count must be a same-device int32 scalar")
    rows = hidden.shape[0]
    if rows > 128:
        raise ValueError("Step5 fused router supports at most 128 token rows")
    # M890 split-K tiles from vLLM SAIL's Step5 sweep.
    if rows <= 64:
        block_m = 16 if rows <= 16 else 32 if rows <= 48 else 64
        block_n, splits, warps = 32, 7, 4
    else:
        block_m, block_n, splits, warps = 128, 64, 6, 8
    partials = torch.empty(
        (splits, rows, 352), device=hidden.device, dtype=torch.float32
    )
    weights = torch.empty((rows, 8), device=hidden.device, dtype=torch.float32)
    ids = torch.empty((rows, 8), device=hidden.device, dtype=torch.int32)
    if rows == 0:
        return weights, ids
    _step5_router_partials[
        (triton.cdiv(rows, block_m), triton.cdiv(352, block_n), splits)
    ](
        hidden,
        weight,
        partials,
        rows,
        block_m,
        block_n,
        splits,
        num_warps=warps,
        num_stages=4,
    )
    _step5_router_topk_kernel[(rows,)](
        partials,
        bias,
        weights,
        ids,
        352,
        8,
        8,
        num_token_non_padded,
        HAS_PADDING=num_token_non_padded is not None,
        SPLIT_K=splits,
        split_stride=rows * 352,
        num_warps=1,
        num_stages=1,
    )
    return weights, ids


def _step5_router_topk(
    *,
    logits: torch.Tensor,
    bias: torch.Tensor,
    weights: torch.Tensor,
    ids: torch.Tensor,
    num_token_non_padded: torch.Tensor | None = None,
) -> None:
    _step5_router_topk_kernel[(logits.shape[0],)](
        logits,
        bias,
        weights,
        ids,
        logits.stride(0),
        weights.stride(0),
        ids.stride(0),
        num_token_non_padded,
        HAS_PADDING=num_token_non_padded is not None,
        num_warps=1,
        num_stages=1,
    )

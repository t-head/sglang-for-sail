"""Fused Triton padding-mask kernels for MegaMoE pre-dispatch and post-combine on PPU.

Replaces the per-layer Python/ATen sequence (topk cast, arange, comparison,
mask inversions, and masked_fill allocations) with one pre-dispatch launch and
one in-place post-combine launch across all MoE layers.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "hidden_size",
        "top_k",
        "in_row_stride",
        "in_col_stride",
        "ids_row_stride",
        "ids_col_stride",
        "w_row_stride",
        "w_col_stride",
    ]
)
def _ppu_mega_moe_pre_dispatch_mask_kernel(
    routed_in_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    valid_count_ptr,
    routed_out_ptr,
    ids_out_ptr,
    weights_out_ptr,
    num_tokens,
    hidden_size,
    top_k,
    in_row_stride,
    in_col_stride,
    ids_row_stride,
    ids_col_stride,
    w_row_stride,
    w_col_stride,
    BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if row >= num_tokens:
        return

    valid_count = tl.load(valid_count_ptr)
    is_valid = row < valid_count

    col_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = col_offs < hidden_size
    # Guard loads with is_valid so NaNs/Infs in padded rows are replaced by 0
    # without ever entering arithmetic or reading stale padded rows.
    x = tl.load(
        routed_in_ptr + row * in_row_stride + col_offs * in_col_stride,
        mask=col_mask & is_valid,
        other=0.0,
    )
    tl.store(
        routed_out_ptr + row * hidden_size + col_offs,
        x.to(routed_out_ptr.dtype.element_ty),
        mask=col_mask,
    )

    if pid_h == 0:
        k_offs = tl.arange(0, BLOCK_K)
        k_mask = k_offs < top_k
        ids = tl.load(
            topk_ids_ptr + row * ids_row_stride + k_offs * ids_col_stride,
            mask=k_mask & is_valid,
            other=-1,
        )
        tl.store(
            ids_out_ptr + row * top_k + k_offs,
            ids.to(ids_out_ptr.dtype.element_ty),
            mask=k_mask,
        )
        w = tl.load(
            topk_weights_ptr + row * w_row_stride + k_offs * w_col_stride,
            mask=k_mask & is_valid,
            other=0.0,
        )
        tl.store(
            weights_out_ptr + row * top_k + k_offs,
            w.to(tl.float32),
            mask=k_mask,
        )


@triton.jit(
    do_not_specialize=[
        "num_tokens",
        "hidden_size",
        "y_row_stride",
        "y_col_stride",
        "scale",
    ]
)
def _ppu_mega_moe_post_combine_mask_kernel(
    y_ptr,
    valid_count_ptr,
    num_tokens,
    hidden_size,
    y_row_stride,
    y_col_stride,
    scale,
    HAS_SCALE: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0)
    pid_h = tl.program_id(1)
    if row >= num_tokens:
        return

    valid_count = tl.load(valid_count_ptr)
    is_valid = row < valid_count

    if not HAS_SCALE and is_valid:
        return

    col_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = col_offs < hidden_size
    row_ptr = y_ptr + row * y_row_stride + col_offs * y_col_stride

    if not is_valid:
        zeros = tl.zeros((BLOCK_H,), dtype=y_ptr.dtype.element_ty)
        tl.store(row_ptr, zeros, mask=col_mask)
        return

    val = tl.load(row_ptr, mask=col_mask, other=0.0).to(tl.float32) * scale
    tl.store(row_ptr, val.to(y_ptr.dtype.element_ty), mask=col_mask)


def fuse_mega_moe_pre_dispatch_mask(
    routed_input: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_token_count: torch.Tensor,
    *,
    topk_ids_dtype: torch.dtype = torch.int64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cast routing tensors and mask rows >= valid_token_count in one Triton launch.

    Returns contiguous ``(routed_out, topk_ids_out, topk_weights_out)`` where
    rows ``>= valid_token_count`` are zeroed (NaN-safe) for ``routed_out`` and
    ``topk_weights_out``, and set to ``-1`` for ``topk_ids_out``.
    """
    if routed_input.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("routed_input, topk_ids, and topk_weights must be 2D")
    num_tokens, hidden_size = routed_input.shape
    top_k = topk_ids.shape[1]
    if topk_ids.shape[0] != num_tokens or topk_weights.shape != (num_tokens, top_k):
        raise ValueError("Mismatched shapes between routed_input and topk routing tensors")
    if valid_token_count.numel() != 1:
        raise ValueError("valid_token_count must be a single-element tensor")

    routed_out = torch.empty(
        (num_tokens, hidden_size), dtype=routed_input.dtype, device=routed_input.device
    )
    ids_out = torch.empty(
        (num_tokens, top_k), dtype=topk_ids_dtype, device=routed_input.device
    )
    weights_out = torch.empty(
        (num_tokens, top_k), dtype=torch.float32, device=routed_input.device
    )
    if num_tokens == 0:
        return routed_out, ids_out, weights_out

    block_h = 512
    block_k = max(16, triton.next_power_of_2(top_k))
    grid = (num_tokens, max(1, triton.cdiv(hidden_size, block_h)))
    _ppu_mega_moe_pre_dispatch_mask_kernel[grid](
        routed_input,
        topk_ids,
        topk_weights,
        valid_token_count,
        routed_out,
        ids_out,
        weights_out,
        num_tokens,
        hidden_size,
        top_k,
        routed_input.stride(0),
        routed_input.stride(1),
        topk_ids.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(0),
        topk_weights.stride(1),
        BLOCK_H=block_h,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return routed_out, ids_out, weights_out


def fuse_mega_moe_post_combine_mask_(
    y: torch.Tensor,
    valid_token_count: torch.Tensor,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    """In-place zero rows >= valid_token_count and optionally apply routed scaling."""
    if y.ndim != 2:
        raise ValueError("y must be a 2D tensor")
    if valid_token_count.numel() != 1:
        raise ValueError("valid_token_count must be a single-element tensor")
    num_tokens, hidden_size = y.shape
    if num_tokens == 0 or hidden_size == 0:
        return y

    block_h = 512
    has_scale = routed_scaling_factor != 1.0
    grid = (num_tokens, triton.cdiv(hidden_size, block_h))
    _ppu_mega_moe_post_combine_mask_kernel[grid](
        y,
        valid_token_count,
        num_tokens,
        hidden_size,
        y.stride(0),
        y.stride(1),
        float(routed_scaling_factor),
        HAS_SCALE=has_scale,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return y

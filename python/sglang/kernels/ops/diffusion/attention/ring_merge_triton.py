"""Combine two non-causal FlashAttention partitions in BSHD order."""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_ring_pair_kernel(
    A, B, W, Out, rows, S, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offset = row[:, None].to(tl.int64) * D + tl.arange(0, D)[None, :]
    mask = row < rows
    # LSE is BHS, while both attention outputs are BSHD.
    w = tl.load(W + (row // (S * H) * H + row % H) * S + row // H % S, mask, 0.0)
    a = tl.load(A + offset, mask[:, None], 0.0).to(tl.float32)
    b = tl.load(B + offset, mask[:, None], 0.0).to(tl.float32)
    tl.store(Out + offset, a - w[:, None] * (a - b), mask[:, None])


def merge_ring_pair(a, lse_a, b, lse_b):
    """Match torch's FP32 SDPA merger without materializing FP32 outputs."""
    batch, seq, heads, dim = a.shape
    if (
        b.shape != a.shape
        or lse_a.shape != lse_b.shape
        or lse_a.shape != (batch, heads, seq)
    ):
        raise ValueError("Expected matching BSHD outputs and BHS log-sum-exp tensors")
    # Preserve PyTorch's sigmoid rounding. The final combined LSE is unused.
    w = torch.sigmoid(lse_b.float() - lse_a.float()).contiguous()
    out = torch.empty_like(a, memory_format=torch.contiguous_format)
    rows = batch * seq * heads
    _merge_ring_pair_kernel[(triton.cdiv(rows, 16),)](
        a.contiguous(),
        b.contiguous(),
        w,
        out,
        rows,
        seq,
        heads,
        dim,
        16,
        enable_fp_fusion=False,
    )
    return out

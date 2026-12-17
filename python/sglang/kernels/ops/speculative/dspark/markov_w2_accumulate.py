"""Rank-local BF16 Markov projection with a dtype-rounded logits epilogue."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils.common import is_sail_runtime


@triton.jit
def _markov_w2_accumulate(
    X,
    W,
    Base,
    Out,
    M,
    V,
    XS: tl.constexpr,
    WS: tl.constexpr,
    BS: tl.constexpr,
    K: tl.constexpr,
    ROUND_BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(triton.cdiv(K, BK)):
        r = start * BK + k
        x = tl.load(
            X + m[:, None] * XS + r[None, :], (m[:, None] < M) & (r[None, :] < K), 0
        )
        w = tl.load(
            W + n[None, :] * WS + r[:, None], (n[None, :] < V) & (r[:, None] < K), 0
        )
        acc = tl.dot(x, w, acc)
    # F.linear with BF16 operands returns BF16 before project_bias upcasts.
    # Do not replace this with an unrounded FP32 GEMM C operand.
    if ROUND_BIAS:
        acc = acc.to(tl.bfloat16).to(tl.float32)
    base = tl.load(
        Base + m[:, None] * BS + n[None, :], (m[:, None] < M) & (n[None, :] < V), 0
    ).to(tl.float32)
    tl.store(
        Out + m[:, None] * V + n[None, :],
        base + acc,
        (m[:, None] < M) & (n[None, :] < V),
    )


def markov_w2_accumulate(base, embedding, weight):
    assert base.ndim == embedding.ndim == weight.ndim == 2
    rows, vocab = base.shape
    assert embedding.shape[0] == rows and weight.shape == (vocab, embedding.shape[1])
    assert base.dtype in (torch.float32, torch.bfloat16)
    assert embedding.dtype == weight.dtype == torch.bfloat16
    assert base.device == embedding.device == weight.device and base.is_cuda
    assert base.stride(1) == embedding.stride(1) == weight.stride(1) == 1
    # A separate output preserves base logits across Graph replay and consumers.
    out = torch.empty(base.shape, device=base.device, dtype=torch.float32)
    # Reuse each W2 weight tile across the full Draft bucket.
    if rows == 64:
        bm, bk, launch = 64, 64, {"num_stages": 2}
    elif (
        rows in (8, 16, 32, 128, 256)
        and (vocab, embedding.shape[1]) == (129280, 256)
        and is_sail_runtime()
        and torch.cuda.get_device_capability(base.device) == (8, 9)
    ):
        if rows >= 128:
            bm, bk, launch = 64, 64, {"num_stages": 2}
        else:
            bm, bk, launch = max(rows, 16), 64, {"num_stages": 3}
    else:
        bm, bk, launch = 16, 32, {}
    _markov_w2_accumulate[(triton.cdiv(rows, bm), triton.cdiv(vocab, 128))](
        embedding,
        weight,
        base,
        out,
        rows,
        vocab,
        embedding.stride(0),
        weight.stride(0),
        base.stride(0),
        embedding.shape[1],
        True,
        bm,
        128,
        bk,
        num_warps=4,
        **launch,
    )
    return out

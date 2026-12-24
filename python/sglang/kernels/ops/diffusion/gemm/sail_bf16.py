"""SAIL DeepGEMM projections with a single rounding after the bias."""

from functools import lru_cache

import torch
import triton
import triton.language as tl


@triton.jit
def _bias_cast_kernel(X, Bias, Out, size, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < size, 0.0)
    bias = tl.load(Bias + i % N).to(tl.float32)
    tl.store(Out + i, x + bias, i < size)


@lru_cache(maxsize=1)
def _bias_gemm():
    try:
        from deep_gemm.bias import bf16_gemm_nt_bias
    except ModuleNotFoundError as exc:
        if exc.name != "deep_gemm.bias":
            raise
        return None
    return bf16_gemm_nt_bias


def sail_bf16_linear(x, weight, bias):
    import deep_gemm

    n, k = weight.shape
    a = x.view(-1, k)
    out = x.new_empty((a.shape[0], n))
    if bias is None:
        deep_gemm.bf16_gemm_nt(a, weight, out)
    elif (
        n % 256 == 0
        and k % 64 == 0
        and a.data_ptr() % 16 == weight.data_ptr() % 16 == bias.data_ptr() % 4 == 0
        and (fused := _bias_gemm()) is not None
    ):
        fused(a, weight, out, bias)
    else:
        # Older wheels need a separate bias add to avoid double rounding.
        acc = out.new_empty(out.shape, dtype=torch.float32)
        deep_gemm.bf16_gemm_nt(a, weight, acc)
        _bias_cast_kernel[(triton.cdiv(out.numel(), 1024),)](
            acc, bias, out, out.numel(), n, 1024
        )
    return out.view(*x.shape[:-1], n)

"""Block-FP8 GEMM: the Triton W8A8 kernel's default tiles (what the server runs for these
shapes without a tuned file) against the two SM10x kernels that compute the same bits
(`fp8_block_gemm_sm100` for small batches, `fp8_block_gemm_sm100_large` for the rest).

Shapes are the GLM LoopLM block-FP8 linears (N, K): fused qkv_a, q_b, indexer wq_b, o_proj,
the dense MLP and the shared expert. Batch sizes run from decode rows on one attention-DP
rank (draft steps, verify steps of 6 tokens per request) to a full 8192-token prefill chunk.

    python test/registered/kernels/benchmark/gemm/bench_fp8_block_gemm_sm100.py
"""

import functools

import torch
import triton

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.gemm.fp8_block_gemm_sm100 import (
    fp8_block_gemm_sm100,
    fp8_block_gemm_sm100_large,
)
from sglang.kernels.ops.gemm.fp8_kernel import _w8a8_block_fp8_matmul
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

# The default branch of fp8_kernel.w8a8_block_fp8_matmul_triton.
_TRITON_DEFAULT = dict(
    BLOCK_SIZE_M=64,
    BLOCK_SIZE_N=128,
    BLOCK_SIZE_K=128,
    GROUP_SIZE_M=32,
    num_warps=4,
    num_stages=3,
)


def _triton(x, x_scale, w, w_scale, out):
    m, k = x.shape
    n = w.shape[0]
    grid = (triton.cdiv(m, 64) * triton.cdiv(n, 128),)
    _w8a8_block_fp8_matmul[grid](
        x,
        w,
        out,
        x_scale,
        w_scale,
        m,
        n,
        k,
        128,
        128,
        x.stride(0),
        x.stride(1),
        w.stride(1),
        w.stride(0),
        out.stride(0),
        out.stride(1),
        x_scale.stride(0),
        x_scale.stride(1),
        w_scale.stride(1),
        w_scale.stride(0),
        **_TRITON_DEFAULT,
        needs_masking=False,
    )
    return out


FN_MAP = {
    "triton": _triton,
    "sm100": fp8_block_gemm_sm100,
    "sm100_r64": functools.partial(fp8_block_gemm_sm100, weight_rows=64),
    "sm100_large": fp8_block_gemm_sm100_large,
}


@marker.parametrize("m", [1, 6, 16, 48, 64, 128, 512, 2048, 8192], [6, 2048])
@marker.parametrize(
    "n,k",
    [
        (2624, 6144),
        (16384, 2048),
        (4096, 2048),
        (6144, 16384),
        (24576, 6144),
        (6144, 12288),
        (512, 6144),
        (6144, 256),
    ],
    [(6144, 16384), (2624, 6144)],
)
@marker.benchmark(
    "provider",
    ["triton", "sm100", "sm100_r64", "sm100_large"],
    gate=["sm100", "sm100_r64", "sm100_large"],
)
def benchmark(m, n, k, provider):
    x = (torch.randn(m, k, device="cuda") * 4).to(torch.float8_e4m3fn)
    w = (torch.randn(n, k, device="cuda") * 4).to(torch.float8_e4m3fn)
    x_scale = torch.rand(m, k // 128, device="cuda") * 0.01
    w_scale = torch.rand(triton.cdiv(n, 128), k // 128, device="cuda") * 0.01
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    return marker.do_bench(
        FN_MAP[provider],
        input_args=(x, x_scale, w, w_scale, out),
        memory_args=(x, x_scale, w, w_scale),
        memory_output=(out,),
        # out is write-only; every read tensor rotates so the weights do not stay in L2.
        graph_clone_args=(0, 1, 2, 3, 4),
    )


if __name__ == "__main__":
    if not (current_arch().is_sm(10, 0) or current_arch().is_sm(10, 3)):
        print("The SM10x block-FP8 GEMM needs an SM100 or SM103 GPU. Skipping.")
    else:
        benchmark.run()

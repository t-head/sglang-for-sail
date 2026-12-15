"""Benchmark: fused quant -> packed UE8M0 SFA vs quant + DeepGEMM pack."""

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
    sglang_per_token_group_quant_fp8_packed_ue8m0,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=25, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)

GROUP = 32
# (num_tokens, hidden) covering the v41 decode dense-GEMM instances plus a
# prefill-sized case.
SHAPES = [(1, 5120), (60, 576), (60, 1280), (60, 2048), (60, 5120), (4096, 5120)]


def _quant_then_pack(x):
    import deep_gemm

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    mn, k = x.shape
    x_q, x_sf = sglang_per_token_group_quant_fp8(x, GROUP, scale_ue8m0=True)
    return x_q, deep_gemm.transform_sf_into_required_layout(x_sf, mn, k, (1, GROUP))


def _fused(x):
    return sglang_per_token_group_quant_fp8_packed_ue8m0(x)


FN = {"quant+pack": _quant_then_pack, "fused": _fused}


@marker.parametrize("num_tokens,hidden", SHAPES, ci_vals=[(60, 5120)])
@marker.benchmark("impl", list(FN))
def benchmark(num_tokens: int, hidden: int, impl: str):
    from sglang.srt.utils import get_device_sm, is_sail

    if not is_sail() or get_device_sm() != 90:
        marker.skip("PPU SM90 packed UE8M0 SFA only")
    x = create_random(num_tokens, hidden)
    return marker.do_bench(FN[impl], input_args=(x,))


if __name__ == "__main__":
    benchmark.run()

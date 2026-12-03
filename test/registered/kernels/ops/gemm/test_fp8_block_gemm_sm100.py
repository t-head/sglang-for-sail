"""The SM10x block-FP8 GEMMs compute the Triton W8A8 block-FP8 kernel's bits, not just its values.

The dispatcher sends block-FP8 linears that would run Triton's default tiles to these kernels
(``fp8_kernel.w8a8_block_fp8_matmul_triton``). That is only sound while every output bit
agrees, so the reference here is the production Triton path itself with the dispatch turned
off, and the comparison is on bf16 bit patterns. Inputs with a wide dynamic range are where
a different rounding inside a K tile, or a different scale / accumulate order, would show.
"""

import functools
import sys

import pytest
import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_requires_sm10x = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="tcgen05 kernels for SM100 / SM103",
)

# (N, K) of the GLM LoopLM block-FP8 linears; 2624 is not a multiple of 128.
SHAPES = [
    (2624, 6144),
    (16384, 2048),
    (4096, 2048),
    (6144, 16384),
    (24576, 6144),
    (6144, 12288),
    (512, 6144),
    (6144, 256),
]
# Partial and full last tiles of both kernels (16 and 128 tokens); 300 x 16384 puts several
# output tiles on each persistent CTA of the large kernel, and 1000 x 256 does so with fewer K
# tiles than pipeline stages (the weight boxes it sends before the PDL wait).
NUM_TOKENS = [1, 6, 16, 17, 64, 129, 300, 1000]
# The small-batch kernel at both weight-tile heights (MMA M 128 and 64), and the large one.
KERNELS = {
    "small_r128": lambda m: functools.partial(m.fp8_block_gemm_sm100, weight_rows=128),
    "small_r64": lambda m: functools.partial(m.fp8_block_gemm_sm100, weight_rows=64),
    "large": lambda m: m.fp8_block_gemm_sm100_large,
}


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        return
    from sglang.kernels.ops.gemm import fp8_block_gemm_sm100 as m

    parallel_compile(
        [functools.partial(m._jit_module, rows, m._STAGES[rows]) for rows in m._STAGES]
        + [functools.partial(m._jit_large_module, m._LARGE_STAGES)]
    )


def _inputs(m, n, k, *, seed, kind):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((m, k), device="cuda", generator=g)
    w = torch.randn((n, k), device="cuda", generator=g) * 0.02
    if kind == "wide":
        x = x * torch.exp(3 * torch.randn((m, k), device="cuda", generator=g))
        w = w * torch.exp(2 * torch.randn((n, k), device="cuda", generator=g))
    pad = (-n) % 128
    blocks = torch.nn.functional.pad(w, (0, 0, 0, pad)).view(
        (n + pad) // 128, 128, k // 128, 128
    )
    w_scale = (
        (blocks.abs().amax(dim=(1, 3)) / 448.0).clamp_min(1e-12).float().contiguous()
    )
    full = w_scale.repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
    wq = (w / full).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
    xq, x_scale = sglang_per_token_group_quant_fp8(
        x.to(torch.bfloat16).contiguous(), 128
    )
    if kind == "zero_rows":
        xq.view(torch.uint8)[::2] = 0
        wq.view(torch.uint8)[::3] = 0
    elif kind == "saturated":
        xq.view(torch.uint8).fill_(0x7E)  # +448
        wq.view(torch.uint8)[:, ::2] = 0xFE  # -448
    return xq, x_scale, wq, w_scale


def _triton(monkeypatch, xq, x_scale, wq, w_scale):
    """The served Triton path, with the dispatch to the SM10x kernels turned off."""
    from sglang.kernels.ops.gemm import fp8_kernel

    monkeypatch.setattr(fp8_kernel, "_sm100_block_gemm_kernel", lambda **_: None)
    configs = fp8_kernel.get_w8a8_block_fp8_configs(wq.shape[0], wq.shape[1], 128, 128)
    if configs:
        pytest.skip("a tuned file picks other tiles for this shape on this device")
    return fp8_kernel.w8a8_block_fp8_matmul_triton(
        xq, wq, x_scale, w_scale, [128, 128], output_dtype=torch.bfloat16
    )


@_requires_sm10x
@pytest.mark.parametrize("kind", ["gauss", "wide", "zero_rows", "saturated"])
@pytest.mark.parametrize("m", NUM_TOKENS)
@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("kernel", list(KERNELS))
def test_matches_triton_bit_for_bit(monkeypatch, kernel, n, k, m, kind):
    from sglang.kernels.ops.gemm import fp8_block_gemm_sm100 as sm100

    xq, x_scale, wq, w_scale = _inputs(m, n, k, seed=m * 7 + k, kind=kind)
    ref = _triton(monkeypatch, xq, x_scale, wq, w_scale)
    out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device="cuda")
    KERNELS[kernel](sm100)(xq, x_scale, wq, w_scale, out)
    diff = int((out.view(torch.int16) != ref.view(torch.int16)).sum())
    assert diff == 0, f"{diff} of {out.numel()} output elements differ in their bits"


@_requires_sm10x
@pytest.mark.parametrize("kernel", list(KERNELS))
def test_rejects_k_off_the_scale_grid(kernel):
    """K must be whole 128-wide scale groups: a partial one has no Triton counterpart."""
    from sglang.kernels.ops.gemm import fp8_block_gemm_sm100 as sm100

    # 176: 16-byte aligned rows (the TMA precondition holds), but not whole 128-wide groups.
    x = torch.zeros((4, 176), dtype=torch.float8_e4m3fn, device="cuda")
    w = torch.zeros((256, 176), dtype=torch.float8_e4m3fn, device="cuda")
    out = torch.empty((4, 256), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(Exception, match="multiple of 128"):
        KERNELS[kernel](sm100)(
            x,
            torch.ones((4, 2), device="cuda"),
            w,
            torch.ones((2, 2), device="cuda"),
            out,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

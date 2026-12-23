"""Tests for ``silu_and_mul_post_per_token_quant_fp8`` (TP, 2D per-token FP8 E4M3)."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time={"sm89": 17, "sm80": 26}, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(not is_sail(), reason="PPU-only kernel")


def _swiglu_ref(gateup: torch.Tensor, swiglu_limit: float | None) -> torch.Tensor:
    last = gateup.shape[-1]
    assert last % 2 == 0
    half = last // 2
    gate, up = gateup[..., :half], gateup[..., half:]
    if swiglu_limit is not None:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate.float()) * up.float()


def _oai_swiglu_ref(
    gateup: torch.Tensor, alpha: float, clamp_limit: float
) -> torch.Tensor:
    last = gateup.shape[-1]
    assert last % 2 == 0
    half = last // 2
    gate, up = gateup[..., :half].float(), gateup[..., half:].float()
    gate = gate.clamp(max=clamp_limit)
    up = up.clamp(min=-clamp_limit, max=clamp_limit)
    return gate * torch.sigmoid(gate * alpha) * (up + 1)


@pytest.mark.parametrize(
    "M,N",
    [
        (1, 8),
        (8, 64),
        (33, 512),
        (384, 768),
        (385, 1032),
        (384, 1024),
        (384, 2048),
        (385, 2056),
        (512, 4096),
        (385, 4104),
    ],
)
@pytest.mark.parametrize("swiglu_limit", [None, 7.0])
def test_correctness(M: int, N: int, swiglu_limit: float | None) -> None:
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )

    torch.manual_seed(M * 100 + N)
    gateup = torch.randn((M, 2 * N), dtype=torch.bfloat16, device="cuda")
    spike = N - 8 if N >= 512 else 0
    gateup[0, spike] = 6.0
    gateup[0, N + spike] = 6.0

    out_fp8, out_scale = silu_and_mul_post_per_token_quant_fp8(
        gateup, swiglu_limit=swiglu_limit
    )

    assert out_fp8.shape == (M, N)
    assert out_fp8.dtype == torch.float8_e4m3fn
    assert out_scale.shape == (M, 1)
    assert out_scale.dtype == torch.float32

    ref = _swiglu_ref(gateup, swiglu_limit)
    deq = out_fp8.float() * out_scale.float()

    row_absmax = ref.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    err = (deq - ref).abs() / row_absmax
    assert err.max().item() < 8e-2, f"max relerr = {err.max().item():.4f} exceeds 8%"


def test_empty() -> None:
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )

    gateup = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
    out_fp8, out_scale = silu_and_mul_post_per_token_quant_fp8(gateup)
    assert out_fp8.shape == (0, 32)
    assert out_scale.shape == (0, 1)

    # Direct launcher call with M > 0 and N == 0 must stay on the generic
    # empty-row path and not touch memory beyond the zero-length tensors.
    from sglang.kernels.ops.activation.silu_mul_quant import _jit_fp8_module

    input_ = torch.empty_strided((2, 0), (0, 1), dtype=torch.bfloat16, device="cuda")
    output = torch.empty_strided(
        (2, 0), (0, 1), dtype=torch.float8_e4m3fn, device="cuda"
    )
    output_scale = torch.empty((2, 1), dtype=torch.float32, device="cuda")
    _jit_fp8_module(False, False).run(
        input_, output, output_scale, 0.0, 0.0, 0.0, 1e-10
    )
    torch.testing.assert_close(
        output_scale,
        torch.full_like(output_scale, 1e-10 / 448.0),
        rtol=1e-6,
        atol=0,
    )


def test_determinism() -> None:
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )

    for M in (64, 384):
        torch.manual_seed(42 + M)
        gateup = torch.randn((M, 1024), dtype=torch.bfloat16, device="cuda")
        a_q, a_s = silu_and_mul_post_per_token_quant_fp8(gateup, swiglu_limit=8.0)
        b_q, b_s = silu_and_mul_post_per_token_quant_fp8(gateup, swiglu_limit=8.0)
        assert torch.equal(a_q.view(torch.uint8), b_q.view(torch.uint8))
        torch.testing.assert_close(a_s, b_s, atol=0, rtol=0)


@pytest.mark.parametrize(
    "M,N",
    [
        (1, 8),
        (8, 64),
        (33, 512),
        (384, 768),
        (385, 1032),
        (384, 1024),
        (384, 2048),
        (385, 2056),
        (512, 4096),
        (385, 4104),
    ],
)
@pytest.mark.parametrize("alpha,clamp", [(1.702, 7.0), (1.0, 8.0), (0.5, 15.0)])
def test_oai_swiglu_correctness(M: int, N: int, alpha: float, clamp: float) -> None:
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )

    torch.manual_seed(M * 1000 + N + int(alpha * 10))
    # Scale so a fraction of the values actually hits the clamp limits.
    gateup = torch.randn((M, 2 * N), dtype=torch.bfloat16, device="cuda") * 4.0
    spike = N - 8 if N >= 512 else 0
    gateup[0, spike] = 6.0
    gateup[0, N + spike] = 6.0

    out_fp8, out_scale = silu_and_mul_post_per_token_quant_fp8(
        gateup, gemm1_alpha=alpha, gemm1_clamp_limit=clamp
    )

    assert out_fp8.shape == (M, N)
    assert out_fp8.dtype == torch.float8_e4m3fn
    assert out_scale.shape == (M, 1)
    assert out_scale.dtype == torch.float32

    ref = _oai_swiglu_ref(gateup, alpha, clamp)
    deq = out_fp8.float() * out_scale.float()

    row_absmax = ref.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
    err = (deq - ref).abs() / row_absmax
    assert err.max().item() < 8e-2, f"max relerr = {err.max().item():.4f} exceeds 8%"


def test_oai_swiglu_prefill_graph_replay() -> None:
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        swiglu_no_interleaved_with_alpha_and_limit as swiglu,
    )

    # MiniMax M3 captures successively smaller prefill shapes.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for tokens in (512, 480, 1):
            x = torch.randn(tokens, 6144, device="cuda", dtype=torch.bfloat16)
            swiglu(x, 1.702, 7.0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = swiglu(x, 1.702, 7.0)
            x.uniform_(-10, 10)
            graph.replay()
            ref = _oai_swiglu_ref(x, 1.702, 7.0).to(x.dtype)
            torch.testing.assert_close(y, ref)
    torch.cuda.current_stream().wait_stream(stream)


def test_invalid_args() -> None:
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )

    gateup = torch.randn((8, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(AssertionError, match="mutually exclusive"):
        silu_and_mul_post_per_token_quant_fp8(gateup, swiglu_limit=7.0, gemm1_alpha=1.0)
    with pytest.raises(AssertionError, match="requires gemm1_clamp_limit"):
        silu_and_mul_post_per_token_quant_fp8(gateup, gemm1_alpha=1.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

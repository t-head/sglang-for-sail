"""SAIL per-token activation scales for DSV4.1 channelwise FP8."""

import sys

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")
pytestmark = pytest.mark.skipif(not is_sail(), reason="PPU-only kernel")


def _check(x, q, scale):
    raw = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-4) / 448
    expected = torch.exp2(torch.ceil(torch.log2(raw)))
    torch.testing.assert_close(scale, expected, rtol=0, atol=0)
    assert torch.equal(q.float(), (x.float() / expected).to(q.dtype).float())


@pytest.mark.parametrize(
    "rows,width", [(0, 1280), (4, 1280), (256, 5120), (1024, 8192)]
)
def test_dense_pow2(rows, width):
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    if rows:
        x[0].zero_()
        x[1, 0], x[2, 0] = 448, 450
    ref, raw = sglang_per_token_quant_fp8(x)
    _check(x, *sglang_per_token_quant_fp8(x, round_sf=True))
    q, scale = sglang_per_token_quant_fp8(x)
    assert torch.equal(q.float(), ref.float()) and torch.equal(scale, raw)


def test_fused_pow2():
    from sglang.kernels.ops.activation.silu_mul_quant import (
        silu_and_mul_post_per_token_quant_fp8,
    )
    from sglang.kernels.ops.layernorm.rmsnorm_per_token_quant import (
        fused_rmsnorm_per_token_quant_fp8,
    )

    x = torch.randn(32, 1280, dtype=torch.bfloat16, device="cuda")
    x[0].zero_()
    with envs.SGLANG_OPT_DSV41_DENSE_POW2.override(True):
        _check(*fused_rmsnorm_per_token_quant_fp8(x, torch.ones_like(x[0]), 1e-6))

    gateup = torch.zeros(32, 4608, dtype=torch.bfloat16, device="cuda")
    gate, up = gateup.chunk(2, dim=-1)
    gate.fill_(32)
    up[1:].normal_()
    _check(32 * up, *silu_and_mul_post_per_token_quant_fp8(gateup, round_sf=True))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-sv"]))

# SPDX-License-Identifier: Apache-2.0
"""Unit, bit-exactness, adversarial, and CUDA-Graph tests for `situ_and_mul_quant_fp8_ppu`."""

from __future__ import annotations

import math

import pytest
import torch

from sglang.kernels.ops.activation import situ_and_mul
from sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu import (
    _situ_and_mul_quant_fp8_ppu_op,
    situ_and_mul_quant_fp8_ppu,
    situ_and_mul_quant_fp8_ppu_covered,
)
from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and get_device_sm() >= 89),
    reason="SM89+ CUDA/PPU device with FP8 support required",
)


@pytest.fixture(autouse=True)
def _enable_sail_per_token_quant_fp8_reg(monkeypatch):
    monkeypatch.setenv("SGLANG_SAIL_PER_TOKEN_QUANT_FP8_REG", "1")


@pytest.mark.parametrize(
    "M,I",
    [
        # Tier 1: warp_reg_kernel (kMaxIters=1..6, partial I % 256 != 0, M % 4 != 0)
        (1, 256),
        (5, 512),
        (17, 776),
        (64, 1024),
        (13, 1280),
        (64, 1536),
        # Tier 2 & 2b: cta_reg_kernel (kExactFull=false/true) + cta_vec16 + 128t/256t wave-cliff
        (64, 1600),
        (64, 2048),
        (64, 3072),
        (64, 4096),
        (64, 5120),
        (80, 6144),
        (440, 6144),  # 128t wave-aligned regime
        (640, 6144),  # 256t regime
        (64, 7168),
        (64, 8192),
        # Tier 3: wide_kernel SMEM (I <= 24560) and 2-pass recompute (I > 24560)
        (32, 12288),
        (16, 28672),
    ],
)
@pytest.mark.parametrize("linear_beta", [25.0, None])
def test_situ_and_mul_quant_fp8_all_tiers_exact(M, I, linear_beta):
    if linear_beta is None and I not in (256, 776, 1280, 4096, 6144, 12288, 28672):
        pytest.skip("covered by primary matrix")
    torch.manual_seed(101 + M + I)
    x = torch.randn(M, 2 * I, dtype=torch.bfloat16, device="cuda") * 2.0
    if M >= 5:
        x[0].zero_()
        x[1].fill_(30.0)
        x[2].fill_(-30.0)
        x[3, :I].fill_(-81.0)  # Tiny valid activation (scale ~ 5.9e-38f)
        x[3, I:].fill_(1.0)
        x[4].fill_(-0.0)
    assert situ_and_mul_quant_fp8_ppu_covered(x, 4.0, linear_beta)
    got_q, got_s = situ_and_mul_quant_fp8_ppu(x, beta=4.0, linear_beta=linear_beta)
    ref_act = situ_and_mul(x, None, 4.0, linear_beta)
    ref_q, ref_s = sglang_per_token_quant_fp8(ref_act.contiguous())
    torch.cuda.synchronize()

    assert torch.equal(got_s, ref_s), f"scale mismatch M={M} I={I} lb={linear_beta}"
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
        f"quant mismatch M={M} I={I} lb={linear_beta}"
    )


def test_situ_and_mul_quant_fp8_4096_8b_aligned_out_fallback():
    torch.manual_seed(55)
    M, I = 16, 4096
    x = torch.randn(M, 2 * I, dtype=torch.bfloat16, device="cuda") * 2.0
    oq_pad = torch.empty(M * I + 8, dtype=torch.uint8, device="cuda")
    oq_8b = oq_pad[8:].view(M, I).view(torch.float8_e4m3fn)
    os_ = torch.empty(M, 1, dtype=torch.float32, device="cuda")
    _situ_and_mul_quant_fp8_ppu_op(x, oq_8b, os_, 4.0, 25.0, True)
    torch.cuda.synchronize()
    ref_q, ref_s = situ_and_mul_quant_fp8_ppu(x, beta=4.0, linear_beta=25.0)
    assert torch.equal(os_, ref_s)
    assert torch.equal(oq_8b.view(torch.uint8), ref_q.view(torch.uint8))


def test_situ_and_mul_quant_fp8_adversarial_guards():
    I = 6144
    x = torch.randn(16, 2 * I, dtype=torch.bfloat16, device="cuda")
    oq = torch.empty(16, I, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(16, 1, dtype=torch.float32, device="cuda")

    # 1. Invalid beta / linear_beta (0, NaN, Inf, float32 overflow/underflow/reciprocal overflow)
    for bad in (0.0, math.nan, math.inf, -math.inf, 1e40, 1e-40, 1e-39):
        assert not situ_and_mul_quant_fp8_ppu_covered(x, bad, 25.0)
        with pytest.raises(RuntimeError):
            _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, bad, 25.0, True)
        assert not situ_and_mul_quant_fp8_ppu_covered(x, 4.0, bad)
        with pytest.raises(RuntimeError):
            _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, bad, True)

    # 2. 3D tensors rejected by covered()
    x_3d = torch.randn(2, 4, 2 * I, dtype=torch.bfloat16, device="cuda")
    assert not situ_and_mul_quant_fp8_ppu_covered(x_3d, 4.0, 25.0)

    # 3. Aliasing between input, out_q, and out_s rejected
    alias_q = torch.empty(0, dtype=torch.float8_e4m3fn, device="cuda")
    alias_q.set_(x.untyped_storage(), 0, (16, I), (I, 1))
    alias_s = torch.empty(0, dtype=torch.float32, device="cuda")
    alias_s.set_(x.untyped_storage(), 0, (16, 1), (1, 1))
    alias_s_q = torch.empty(0, dtype=torch.float32, device="cuda")
    alias_s_q.set_(oq.untyped_storage(), 0, (16, 1), (1, 1))
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, alias_q, os_, 4.0, 25.0, True)
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, alias_s, 4.0, 25.0, True)
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, alias_s_q, 4.0, 25.0, True)

    # 4. Unaligned input / out_q / out_s rejected
    pad = torch.randn(1, 2 * I + 4, dtype=torch.bfloat16, device="cuda")
    x_unaligned = pad[:, 4:]
    assert not situ_and_mul_quant_fp8_ppu_covered(x_unaligned, 4.0, 25.0)
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x_unaligned, oq[:1], os_[:1], 4.0, 25.0, True)
    oq_4b = (
        torch.empty(16 * I + 4, dtype=torch.uint8, device="cuda")[4:]
        .view(16, I)
        .view(torch.float8_e4m3fn)
    )
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, oq_4b, os_, 4.0, 25.0, True)

    # 5. Non-contiguous output rejected & M=0 validates metadata (rejects bad beta)
    oq_noncontig = torch.empty(16, I + 16, dtype=torch.float8_e4m3fn, device="cuda")[
        :, :I
    ]
    with pytest.raises(RuntimeError):
        _situ_and_mul_quant_fp8_ppu_op(x, oq_noncontig, os_, 4.0, 25.0, True)
    x0 = torch.empty(0, 2 * I, dtype=torch.bfloat16, device="cuda")
    oq0, os0 = situ_and_mul_quant_fp8_ppu(x0, 4.0, 25.0)
    assert oq0.shape == (0, I) and os0.shape == (0, 1)

    # 6. NaN / Inf inputs do not crash and match reference NaN/Inf propagation
    x_spec = torch.zeros(3, 2 * I, dtype=torch.bfloat16, device="cuda")
    x_spec[0].fill_(float("nan"))
    x_spec[1].fill_(float("inf"))
    x_spec[2].fill_(float("-inf"))
    q_sp, s_sp = situ_and_mul_quant_fp8_ppu(x_spec, 4.0, 25.0)
    torch.cuda.synchronize()
    assert s_sp[0].item() == 0.0 and torch.isnan(q_sp[0].float()).all()
    assert torch.isfinite(s_sp[1]).item() and torch.isfinite(s_sp[2]).item()


@pytest.mark.parametrize(
    "M,I", [(80, 768), (80, 4096), (440, 6144), (640, 6144), (32, 12288), (16, 28672)]
)
def test_situ_and_mul_quant_fp8_cuda_graph_nan_poisoned_replay(M, I):
    x = torch.randn(M, 2 * I, dtype=torch.bfloat16, device="cuda") * 2.0
    oq = torch.empty(M, I, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(M, 1, dtype=torch.float32, device="cuda")

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, 25.0, True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _situ_and_mul_quant_fp8_ppu_op(x, oq, os_, 4.0, 25.0, True)
    torch.cuda.synchronize()

    for _ in range(10):
        x.copy_(torch.randn_like(x) * 2.0)
        oq.view(torch.uint8).fill_(0x7F)
        os_.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_q, ref_s = situ_and_mul_quant_fp8_ppu(x, beta=4.0, linear_beta=25.0)
        assert torch.equal(os_, ref_s)
        assert torch.equal(oq.view(torch.uint8), ref_q.view(torch.uint8))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))

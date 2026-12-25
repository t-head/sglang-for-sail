# SPDX-License-Identifier: Apache-2.0
"""Unit, adversarial, and CUDA-Graph tests for `attn_res_ppu` across all 6 dispatch regimes."""

from __future__ import annotations

import math

import pytest
import torch

from sglang.kernels.ops.attention.attn_res_ppu import (
    attn_res_ppu,
    attn_res_ppu_covered,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")

H = 7168
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and get_device_sm() >= 89),
    reason="SM89+ CUDA/PPU device required",
)


def _fp64_reference(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    nvb: int,
    eps: float,
    has_delta: bool,
):
    p_eff_bf16 = (
        (prefix.double() + delta.double()).to(torch.bfloat16) if has_delta else prefix
    )
    p_eff = p_eff_bf16.double()
    if nvb == 0:
        mix = p_eff
    else:
        rows = torch.cat([bank[:, :nvb, :].double(), p_eff.unsqueeze(1)], dim=1)
        scores = (rows * cw.double()).sum(dim=-1) * torch.rsqrt(
            (rows * rows).mean(dim=-1) + eps
        )
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        mix = (rows * weights).sum(dim=1)
    out = (
        mix
        * torch.rsqrt((mix * mix).mean(dim=-1, keepdim=True) + eps)
        * out_weight.double()
    ).to(torch.bfloat16)
    return out, p_eff_bf16


@pytest.mark.parametrize("T", [1, 80, 160, 256, 440, 512, 640, 1024])
@pytest.mark.parametrize("nvb", [0, 1, 4, 8])
@pytest.mark.parametrize("has_delta", [False, True])
@pytest.mark.parametrize("write_bank", [False, True])
@pytest.mark.parametrize("ow_dtype", [torch.bfloat16, torch.float32])
def test_attn_res_ppu_all_regimes_fp64_parity(T, nvb, has_delta, write_bank, ow_dtype):
    # Keep matrix fast while exercising every regime x every flag combination
    if T in (80, 160, 256, 512, 1024) and (
        nvb not in (0, 1, 8) or (ow_dtype == torch.float32 and T not in (440, 640))
    ):
        pytest.skip("covered by primary regimes")
    torch.manual_seed(17 + T + nvb)
    prefix = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    delta = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    prefix_out = torch.full_like(prefix, float("nan"))
    bank0 = (
        torch.randn(
            T,
            nvb + (1 if write_bank else 0) + 1,
            H,
            dtype=torch.bfloat16,
            device="cuda",
        )
        * 0.5
    )
    bank = bank0.clone()
    cw = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    ow = torch.randn(H, dtype=ow_dtype, device="cuda") * 0.5
    out = torch.full_like(prefix, float("nan"))

    assert attn_res_ppu_covered(prefix, bank, cw, ow, delta if has_delta else None)
    attn_res_ppu(
        prefix,
        delta if has_delta else prefix,
        prefix_out if has_delta else prefix,
        bank,
        cw,
        ow,
        out,
        nvb,
        1e-6,
        has_delta,
        write_bank,
    )
    torch.cuda.synchronize()
    ref_out, ref_prefix = _fp64_reference(
        prefix, delta, bank0, cw, ow, nvb, 1e-6, has_delta
    )

    assert not torch.isnan(out).any()
    torch.testing.assert_close(out.float(), ref_out.float(), rtol=2e-2, atol=2e-2)
    if has_delta:
        assert torch.equal(prefix_out, ref_prefix)
    if write_bank:
        assert torch.equal(bank[:, nvb, :], ref_prefix)


def test_attn_res_ppu_zero_tokens_and_empty_bank():
    torch.manual_seed(123)
    cw = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    ow = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    empty_p = torch.empty(0, H, dtype=torch.bfloat16, device="cuda")
    empty_b = torch.empty(0, 1, H, dtype=torch.bfloat16, device="cuda")
    attn_res_ppu(
        empty_p, empty_p, empty_p, empty_b, cw, ow, empty_p, 0, 1e-6, False, False
    )

    # T > 0, nvb == 0, write_bank == False with zero-slot bank
    p = torch.randn(440, H, dtype=torch.bfloat16, device="cuda") * 0.5
    b0 = torch.empty(440, 0, H, dtype=torch.bfloat16, device="cuda")
    o = torch.empty_like(p)
    assert attn_res_ppu_covered(p, b0, cw, ow, None)
    attn_res_ppu(p, p, p, b0, cw, ow, o, 0, 1e-6, False, False)
    torch.cuda.synchronize()
    ref_out, _ = _fp64_reference(p, p, b0, cw, ow, 0, 1e-6, False)
    torch.testing.assert_close(o.float(), ref_out.float(), rtol=2e-2, atol=2e-2)


def test_attn_res_ppu_adversarial_guards():
    T = 440
    p = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    d = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    po = torch.empty_like(p)
    b = torch.randn(T, 2, H, dtype=torch.bfloat16, device="cuda") * 0.5
    cw = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    ow = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    o = torch.empty_like(p)

    # 1. Signed int32 overflow: nvb = INT32_MAX with write_bank=True must raise RuntimeError
    with pytest.raises(RuntimeError):
        attn_res_ppu(p, d, po, b, cw, ow, o, 2147483647, 1e-6, False, True)

    # 2. Invalid eps (negative / NaN / Inf)
    for bad_eps in (-1e-6, math.nan, math.inf):
        with pytest.raises(RuntimeError):
            attn_res_ppu(p, d, po, b, cw, ow, o, 1, bad_eps, False, False)

    # 3. Unaligned 8B pointer rejected by BOTH attn_res_ppu_covered and kernel
    unaligned_buf = torch.randn(1, H + 8, dtype=torch.bfloat16, device="cuda")
    unaligned_p = unaligned_buf[:, 4 : 4 + H]
    b1 = torch.randn(1, 2, H, dtype=torch.bfloat16, device="cuda")
    o1 = torch.empty(1, H, dtype=torch.bfloat16, device="cuda")
    assert not attn_res_ppu_covered(unaligned_p, b1, cw, ow, None)
    with pytest.raises(RuntimeError):
        attn_res_ppu(
            unaligned_p, unaligned_p, unaligned_p, b1, cw, ow, o1, 1, 1e-6, False, False
        )

    # 4. Aliasing / __restrict__ violation: prefix == prefix_out (has_delta=True) & out == prefix
    with pytest.raises(RuntimeError):
        attn_res_ppu(p, d, p, b, cw, ow, o, 1, 1e-6, True, False)
    with pytest.raises(RuntimeError):
        attn_res_ppu(p, d, po, b, cw, ow, p, 1, 1e-6, False, False)

    # 5. Overlapping / broadcast strides on writable outputs
    bcast_out = torch.empty(1, H, dtype=torch.bfloat16, device="cuda").expand(T, H)
    with pytest.raises(RuntimeError):
        attn_res_ppu(p, d, po, b, cw, ow, bcast_out, 1, 1e-6, False, False)
    bcast_bank = torch.randn(T, 1, H, dtype=torch.bfloat16, device="cuda").expand(
        T, 2, H
    )
    assert not attn_res_ppu_covered(p, bcast_bank, cw, ow, None)
    with pytest.raises(RuntimeError):
        attn_res_ppu(p, d, po, bcast_bank, cw, ow, o, 1, 1e-6, False, True)


@pytest.mark.parametrize("T", [440, 640])
def test_attn_res_ppu_cuda_graph_nan_poisoned_replay(T):
    nvb = 4
    prefix = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    delta = torch.randn(T, H, dtype=torch.bfloat16, device="cuda") * 0.5
    pout = torch.empty_like(prefix)
    bank = torch.randn(T, nvb + 1, H, dtype=torch.bfloat16, device="cuda") * 0.5
    cw = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    ow = torch.randn(H, dtype=torch.bfloat16, device="cuda") * 0.5
    out = torch.empty_like(prefix)

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        attn_res_ppu(prefix, delta, pout, bank, cw, ow, out, nvb, 1e-6, True, True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        attn_res_ppu(prefix, delta, pout, bank, cw, ow, out, nvb, 1e-6, True, True)
    torch.cuda.synchronize()

    for _ in range(10):
        prefix.copy_(torch.randn_like(prefix) * 0.5)
        delta.copy_(torch.randn_like(delta) * 0.5)
        out.fill_(float("nan"))
        pout.fill_(float("nan"))
        bank[:, nvb, :].fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_out, ref_prefix = _fp64_reference(
            prefix, delta, bank, cw, ow, nvb, 1e-6, True
        )
        assert not torch.isnan(out).any()
        assert torch.equal(pout, ref_prefix)
        assert torch.equal(bank[:, nvb, :], ref_prefix)
        torch.testing.assert_close(out.float(), ref_out.float(), rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))

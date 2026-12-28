# SPDX-License-Identifier: Apache-2.0
"""Unit, bit-exactness, adversarial, and CUDA-Graph tests for `per_token_quant_fp8`."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.quantization.per_token_quant_fp8 import (
    per_token_quant_fp8,
    per_token_quant_fp8_interleave,
    per_token_quant_fp8_interleave_dual,
)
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


def _fp64_quant_ref(x: torch.Tensor, scale_eps: float = 0.0):
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax.double() / 448.0).float()
    if scale_eps > 0.0:
        scale_inv = torch.where(
            scale > scale_eps, (1.0 / scale.double()).float(), torch.zeros_like(scale)
        )
    else:
        scale_inv = torch.where(
            scale == 0.0, torch.zeros_like(scale), (1.0 / scale.double()).float()
        )
    if x.dtype == torch.float16:
        # Match SM89+ per_token_quant_store packed mul.rn.f16x2 fast path when scale_inv <= 65504
        use_f16 = scale_inv <= 65504.0
        scaled_f16 = (x * scale_inv.half()).float()
        scaled_f32 = xf * scale_inv
        scaled = torch.where(use_f16, scaled_f16, scaled_f32)
    else:
        scaled = xf * scale_inv
    q = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(
    "M,K",
    [
        (1, 128),
        (80, 128),
        (16, 512),
        (80, 1024),
        (160, 1536),
        (2048, 1536),
        (320, 4096),
        (440, 6144),
        (440, 7168),
        (640, 7168),
        (1024, 7168),
        (640, 12288),  # Exercises BF16 persistent_kernel on PPU (M >= 624, K > 8192)
        (32, 7164),  # K % 4 == 0, not % 8
        (32, 7160),  # K % 8 == 0, not % 16
    ],
)
def test_per_token_quant_fp8_exact_parity(dtype, M, K):
    if dtype != torch.bfloat16 and (M, K) not in (
        (16, 512),
        (440, 7168),
        (640, 7168),
        (32, 7164),
    ):
        pytest.skip("covered by BF16 full matrix")
    torch.manual_seed(11 + M + K)
    x = torch.randn(M, K, dtype=dtype, device="cuda") * 3.0
    if M >= 4:
        x[0].zero_()
        x[1].fill_(1e-3 if dtype == torch.float16 else 1e-35)
        x[2].fill_(500.0)
        x[3].fill_(-500.0)
    oq = torch.empty(M, K, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(M, 1, dtype=torch.float32, device="cuda")
    per_token_quant_fp8(x, oq, os_)
    torch.cuda.synchronize()
    ref_q, ref_s = _fp64_quant_ref(x)

    assert torch.equal(os_, ref_s), f"scale mismatch dtype={dtype} M={M} K={K}"
    assert torch.equal(oq.view(torch.uint8), ref_q.view(torch.uint8)), (
        f"quant mismatch dtype={dtype} M={M} K={K}"
    )


def test_per_token_quant_fp8_padded_output():
    torch.manual_seed(29)
    M, M_out, K = 440, 512, 7168
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 2.0
    oq = torch.full((M_out, K), 0, dtype=torch.uint8, device="cuda").view(
        torch.float8_e4m3fn
    )
    os_ = torch.full((M_out, 1), -1.0, dtype=torch.float32, device="cuda")
    per_token_quant_fp8(x, oq, os_)
    torch.cuda.synchronize()
    ref_q, ref_s = _fp64_quant_ref(x)
    assert torch.equal(os_[:M], ref_s)
    assert torch.equal(oq[:M].view(torch.uint8), ref_q.view(torch.uint8))
    assert (os_[M:] == -1.0).all()


@pytest.mark.parametrize("to_rank_major", [False, True])
@pytest.mark.parametrize(
    "M_in,cp_size,K",
    [
        (137, 16, 7168),
        (440, 8, 7168),
        (1024, 16, 4096),
        (640, 16, 12288),  # Exercises BF16 interleave_persistent_kernel on PPU
        (64, 4, 1536),
        (32, 4, 7160),
        (0, 4, 7168),  # Zero input rows with non-zero padded output rows
    ],
)
def test_per_token_quant_fp8_interleave_and_dual(to_rank_major, M_in, cp_size, K):
    torch.manual_seed(77 + M_in + K)
    rank_rows = max(1, (M_in + cp_size - 1) // cp_size)
    M_out = cp_size * rank_rows
    x = torch.randn(M_in, K, dtype=torch.bfloat16, device="cuda") * 2.5
    oq = torch.empty(M_out, K, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(M_out, 1, dtype=torch.float32, device="cuda")
    per_token_quant_fp8_interleave(x, oq, os_, cp_size, rank_rows, to_rank_major)

    oq_d = torch.empty_like(oq)
    os_d = torch.empty_like(os_)
    raw_d = torch.empty(M_out, K, dtype=torch.bfloat16, device="cuda")
    per_token_quant_fp8_interleave_dual(
        x, oq_d, os_d, raw_d, cp_size, rank_rows, to_rank_major
    )
    torch.cuda.synchronize()

    assert torch.equal(oq.view(torch.uint8), oq_d.view(torch.uint8))
    assert torch.equal(os_, os_d)

    t = torch.arange(M_out, device="cuda")
    src = (
        (t % rank_rows) * cp_size + (t // rank_rows)
        if to_rank_major
        else (t % cp_size) * rank_rows + (t // cp_size)
    )
    ref_raw = torch.zeros(M_out, K, dtype=torch.bfloat16, device="cuda")
    valid = src < M_in
    if M_in > 0:
        ref_raw[valid] = x[src[valid]]
    assert torch.equal(raw_d, ref_raw)
    ref_q, ref_s = _fp64_quant_ref(ref_raw, scale_eps=1.17549435e-38)
    assert torch.equal(os_, ref_s)
    assert torch.equal(oq.view(torch.uint8), ref_q.view(torch.uint8))


def test_per_token_quant_fp8_adversarial_alignment_and_aliasing():
    # 1. Special values: all-zero, -0.0, +Inf, NaN, tiny subnormal row (1e-38)
    x = torch.zeros(5, 7168, dtype=torch.bfloat16, device="cuda")
    x[1] = -0.0
    x[2].fill_(float("inf"))
    x[3].fill_(float("nan"))
    x[4, 0] = 1e-38
    oq = torch.empty(5, 7168, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(5, 1, dtype=torch.float32, device="cuda")
    per_token_quant_fp8(x, oq, os_)
    torch.cuda.synchronize()
    assert os_[0].item() == 0.0 and (oq[0].view(torch.uint8) == 0).all()
    assert os_[1].item() == 0.0 and (oq[1].float() == 0.0).all()
    assert torch.isinf(os_[2]).item() and torch.isnan(oq[2].float()).all()
    assert os_[3].item() == 0.0 and torch.isnan(oq[3].float()).all()
    assert os_[4].item() > 0.0 and os_[4].item() < 1e-39

    # 2. Aliasing must be rejected across per_token_quant_fp8 and interleave(_dual)
    buf = torch.empty(16, 7168, dtype=torch.bfloat16, device="cuda")
    alias_q = torch.empty(0, dtype=torch.float8_e4m3fn, device="cuda")
    alias_q.set_(buf.untyped_storage(), 0, (16, 7168), (7168, 1))
    alias_s = torch.empty(0, dtype=torch.float32, device="cuda")
    alias_s.set_(buf.untyped_storage(), 0, (16, 1), (1, 1))
    q_ok = torch.empty(16, 7168, dtype=torch.float8_e4m3fn, device="cuda")
    s_ok = torch.empty(16, 1, dtype=torch.float32, device="cuda")
    raw_ok = torch.empty(16, 7168, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        per_token_quant_fp8(buf, alias_q, s_ok)
    with pytest.raises(RuntimeError):
        per_token_quant_fp8(buf, q_ok, alias_s)
    with pytest.raises(RuntimeError):
        per_token_quant_fp8_interleave(buf, alias_q, s_ok, 4, 4, True)
    with pytest.raises(RuntimeError):
        per_token_quant_fp8_interleave_dual(buf, q_ok, s_ok, buf, 4, 4, True)

    # 3. CP geometry overflow (output_rows > cp_size * rank_rows) & 0-D scale rejected
    with pytest.raises(RuntimeError):
        per_token_quant_fp8_interleave(buf, q_ok, s_ok, 4, 3, True)
    with pytest.raises(RuntimeError):
        per_token_quant_fp8(buf, q_ok, torch.tensor(0.0, device="cuda"))

    # 4. Alignment fallback & strict rejection:
    #    - 8B-aligned BF16 input at M=640 (large batch!) safely routes to kVecSize=4
    buf_8b = torch.randn(640 * 7168 + 4, dtype=torch.bfloat16, device="cuda")
    x_8b = buf_8b[4:].view(640, 7168)
    oq_640 = torch.empty(640, 7168, dtype=torch.float8_e4m3fn, device="cuda")
    os_640 = torch.empty(640, 1, dtype=torch.float32, device="cuda")
    per_token_quant_fp8(x_8b, oq_640, os_640)
    torch.cuda.synchronize()
    ref_q_8b, ref_s_8b = _fp64_quant_ref(x_8b)
    assert torch.equal(os_640, ref_s_8b) and torch.equal(
        oq_640.view(torch.uint8), ref_q_8b.view(torch.uint8)
    )

    #    - 1B-aligned output_q safely routes to kVecSize=8 (element-wise store)
    x_16b = torch.randn(640, 7168, dtype=torch.bfloat16, device="cuda")
    oq_pad = torch.empty(640 * 7168 + 1, dtype=torch.uint8, device="cuda")
    oq_1b = oq_pad[1:].view(640, 7168).view(torch.float8_e4m3fn)
    per_token_quant_fp8(x_16b, oq_1b, os_640)
    torch.cuda.synchronize()
    ref_q_1b, ref_s_1b = _fp64_quant_ref(x_16b)
    assert torch.equal(os_640, ref_s_1b) and torch.equal(
        oq_1b.view(torch.uint8), ref_q_1b.view(torch.uint8)
    )

    #    - 2B-aligned BF16 input rejected cleanly instead of misaligned vector load UB
    x_2b = buf_8b[1 : 1 + 16 * 7168].view(16, 7168)
    with pytest.raises(RuntimeError):
        per_token_quant_fp8(x_2b, q_ok, s_ok)


@pytest.mark.parametrize("M,K", [(80, 7168), (440, 7168), (640, 7168), (640, 12288)])
def test_per_token_quant_fp8_cuda_graph_nan_poisoned_replay(M, K):
    x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda") * 2.0
    oq = torch.empty(M, K, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(M, 1, dtype=torch.float32, device="cuda")

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        per_token_quant_fp8(x, oq, os_)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        per_token_quant_fp8(x, oq, os_)
    torch.cuda.synchronize()

    for _ in range(10):
        x.copy_(torch.randn_like(x) * 2.0)
        oq.view(torch.uint8).fill_(0x7F)  # FP8 E4M3 NaN
        os_.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        ref_q, ref_s = _fp64_quant_ref(x)
        assert torch.equal(os_, ref_s)
        assert torch.equal(oq.view(torch.uint8), ref_q.view(torch.uint8))


def test_per_token_quant_fp8_interleave_cuda_graph_replay():
    M_in, cp_size, rank_rows, K = 440, 8, 55, 7168
    x = torch.randn(M_in, K, dtype=torch.bfloat16, device="cuda") * 2.0
    oq = torch.empty(M_in, K, dtype=torch.float8_e4m3fn, device="cuda")
    os_ = torch.empty(M_in, 1, dtype=torch.float32, device="cuda")
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        per_token_quant_fp8_interleave(x, oq, os_, cp_size, rank_rows, True)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        per_token_quant_fp8_interleave(x, oq, os_, cp_size, rank_rows, True)
    torch.cuda.synchronize()

    for _ in range(10):
        x.copy_(torch.randn_like(x) * 2.0)
        oq.view(torch.uint8).fill_(0x7F)
        os_.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        oq_ref = torch.empty_like(oq)
        os_ref = torch.empty_like(os_)
        per_token_quant_fp8_interleave(x, oq_ref, os_ref, cp_size, rank_rows, True)
        torch.cuda.synchronize()
        assert torch.equal(os_, os_ref)
        assert torch.equal(oq.view(torch.uint8), oq_ref.view(torch.uint8))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))

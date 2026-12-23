# SPDX-License-Identifier: Apache-2.0
"""Unit, edge-case, adversarial, and CUDA-Graph tests for `cp_fp8_allgather_ppu`."""

from __future__ import annotations

import pytest
import torch

from sglang.kernels.ops.memory.cp_fp8_allgather_ppu import (
    _jit_cp_fp8_allgather_ppu_module,
    _quant_pack_op,
    quant_fp8_pack_local,
    unpack_interleave_fp8,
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
    "H", [7168, 12288]
)  # Exercises both kRegResident=true (<=8192) and false (>8192)
def test_cp_fp8_quant_pack_special_and_tiny_scales_exact(H):
    torch.manual_seed(31 + H)
    M_local, M_phys = 8, 12
    x = torch.randn(M_local, H, dtype=torch.bfloat16, device="cuda") * 2.5
    x[0].zero_()  # +0.0
    x[1].fill_(-0.0)  # -0.0
    x[2].fill_(1e-35)  # tiny valid scale (~2.23e-38f <= 1e-37f)
    x[3, 0] = 1e-38  # subnormal scale
    x[3, 1:].zero_()
    x[4].fill_(float("inf"))  # +Inf
    x[5].fill_(float("-inf"))  # -Inf
    x[6].fill_(float("nan"))  # all-NaN

    packed = quant_fp8_pack_local(x, M_local, M_phys)
    q_got, s_got = unpack_interleave_fp8(
        packed, hidden_dim=H, cp_size=1, rank_rows=M_phys, total_tokens=M_local
    )
    q_ref, s_ref = sglang_per_token_quant_fp8(x)
    torch.cuda.synchronize()

    assert torch.equal(s_got, s_ref), f"scale mismatch for H={H}"
    # Row 3 has subnormal scale (~2.23e-41f < FLT_MIN): quant_fp8_pack_local
    # guards scale >= FLT_MIN so inv_scale=0 (zero NaN), whereas stock fallback
    # per_token_quant_fp8 at H > 8192 produces 0 * (+inf) = NaN.
    assert (q_got[3].view(torch.uint8) == 0).all(), (
        f"subnormal row 3 produced non-zero/NaN for H={H}"
    )
    non_subnormal = [0, 1, 2, 4, 5, 6, 7]
    assert torch.equal(
        q_got[non_subnormal].view(torch.uint8), q_ref[non_subnormal].view(torch.uint8)
    ), f"q mismatch for H={H}"

    # Verify padding rows [M_local..M_phys) are zeroed in packed payload
    pad_bytes = packed[M_local:].view(torch.uint8)
    assert (pad_bytes == 0).all()


@pytest.mark.parametrize("cp_size", [3, 16])
@pytest.mark.parametrize("idx_dtype", [None, torch.int32, torch.int64])
def test_cp_fp8_unpack_nonpow2_and_gather_index(cp_size, idx_dtype):
    torch.manual_seed(91 + cp_size)
    H = 7168
    total_tokens = 137
    base, extra = divmod(total_tokens, cp_size)
    lens = [base + int(r < extra) for r in range(cp_size)]
    rank_rows = max(lens)
    x_logical = torch.randn(total_tokens, H, dtype=torch.bfloat16, device="cuda") * 2.0

    packed_shards = []
    for r in range(cp_size):
        raw_r = x_logical[r:total_tokens:cp_size].contiguous()
        packed_shards.append(quant_fp8_pack_local(raw_r, lens[r], rank_rows))
    gathered = torch.cat(packed_shards, dim=0)

    gather_idx = None
    logical_sel = None
    if idx_dtype is not None:
        logical_sel = torch.tensor([0, 17, 63, 136], dtype=torch.long, device="cuda")
        gather_idx = (
            (logical_sel % cp_size) * rank_rows + (logical_sel // cp_size)
        ).to(idx_dtype)

    out_rows = int(gather_idx.shape[0]) if gather_idx is not None else total_tokens
    q_got, s_got = unpack_interleave_fp8(
        gathered,
        hidden_dim=H,
        cp_size=cp_size,
        rank_rows=rank_rows,
        total_tokens=out_rows,
        gather_index=gather_idx,
    )
    ref_in = x_logical[logical_sel] if logical_sel is not None else x_logical
    q_ref, s_ref = sglang_per_token_quant_fp8(ref_in.contiguous())
    torch.cuda.synchronize()

    assert torch.equal(s_got, s_ref)
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))

    if idx_dtype is not None:
        oob_idx = torch.tensor(
            [-1, int(gather_idx[0].item()), cp_size * rank_rows],
            dtype=idx_dtype,
            device="cuda",
        )
        q_oob, s_oob = unpack_interleave_fp8(
            gathered,
            hidden_dim=H,
            cp_size=cp_size,
            rank_rows=rank_rows,
            total_tokens=3,
            gather_index=oob_idx,
        )
        torch.cuda.synchronize()
        assert (q_oob[0].view(torch.uint8) == 0).all() and float(s_oob[0].item()) == 0.0
        assert (q_oob[2].view(torch.uint8) == 0).all() and float(s_oob[2].item()) == 0.0
        assert torch.equal(s_oob[1:2], s_ref[0:1])
        assert torch.equal(q_oob[1:2].view(torch.uint8), q_ref[0:1].view(torch.uint8))


def test_cp_fp8_quant_pack_adversarial_guards():
    H = 7168
    x = torch.randn(16, H, dtype=torch.bfloat16, device="cuda")
    packed_ok = torch.empty(16, (H + 16) // 2, dtype=torch.bfloat16, device="cuda")

    # 1. Aliasing between input and packed_out must be rejected
    alias_out = torch.empty(0, dtype=torch.bfloat16, device="cuda")
    alias_out.set_(x.untyped_storage(), 0, (16, (H + 16) // 2), ((H + 16) // 2, 1))
    with pytest.raises(RuntimeError):
        _quant_pack_op(x, alias_out, 16, 16)

    # 2. Negative physical_rank_len and bad physical_rank_len=0 metadata rejected by C++ quant_pack
    mod = _jit_cp_fp8_allgather_ppu_module()
    with pytest.raises(RuntimeError):
        mod.quant_pack(x, packed_ok, 0, -1)
    bad_empty = torch.empty(0, H + 4, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError):
        mod.quant_pack(
            bad_empty,
            torch.empty(0, (H + 16) // 2, dtype=torch.bfloat16, device="cuda"),
            0,
            0,
        )

    # 3. Valid empty physical_rank_len=0 succeeds
    empty_in = torch.empty(0, H, dtype=torch.bfloat16, device="cuda")
    empty_out = quant_fp8_pack_local(empty_in, 0, 0)
    assert empty_out.shape == (0, (H + 16) // 2)


def test_cp_fp8_quant_pack_cuda_graph_nan_poisoned_replay():
    M, H = 440, 7168
    x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") * 2.0
    packed = torch.empty(M, (H + 16) // 2, dtype=torch.bfloat16, device="cuda")

    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        _quant_pack_op(x, packed, M, M)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _quant_pack_op(x, packed, M, M)
    torch.cuda.synchronize()

    for _ in range(10):
        x.copy_(torch.randn_like(x) * 2.0)
        packed.view(torch.uint8).fill_(0x7F)
        g.replay()
        torch.cuda.synchronize()
        ref = quant_fp8_pack_local(x, M, M)
        assert torch.equal(packed.view(torch.uint8), ref.view(torch.uint8))


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))

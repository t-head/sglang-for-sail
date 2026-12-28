# SPDX-License-Identifier: Apache-2.0
"""Unit tests, numerical verification, and microbenchmarks for Prefill CP KDA and activation kernels.

Covers:
  1. Zero-unpack rank-major CP KDA + raw beta:
     - all_gather_fp8_rank_major (cp/interleave.py)
     - causal_conv1d_split_qkv_ppu with cp_rank_major_size > 1 + track_conv_indices mapping
     - interleave_fa_beta_ppu (cp_fp8_allgather_ppu.cuh)
     - kda_gate_norm_interleave_fp8_ppu with g_rank_major=True (flat & hierarchical)
     - FlashKDAKernel._flashkda_extend with beta_is_raw=True
  2. Fused situ_and_mul_quant_fp8_ppu CUDA JIT kernel
  3. Last-token-only cp_gather_last_tokens / cp_gather_after_forward
"""

from __future__ import annotations

import argparse
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from typing import List, Optional
from unittest.mock import patch

import torch

from sglang.srt.utils import get_device_sm
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")

HAS_CUDA = torch.cuda.is_available()


def _require_cuda() -> None:
    if not (HAS_CUDA and get_device_sm() >= 89):
        import pytest

        pytest.skip("SM89+ CUDA/PPU device required for GPU kernel tests")


@contextmanager
def _temp_env(**kwargs):
    old = {k: os.environ.get(k) for k in kwargs}
    try:
        for k, v in kwargs.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _to_rank_major(
    x_logical: torch.Tensor, cp_size: int, rank_rows: int
) -> torch.Tensor:
    """Reference logical [T, ...] -> flat rank-major [cp_size * rank_rows, ...]."""
    total_tokens = x_logical.shape[0]
    out = x_logical.new_zeros((cp_size * rank_rows, *x_logical.shape[1:]))
    for r in range(cp_size):
        src = x_logical[r:total_tokens:cp_size]
        out[r * rank_rows : r * rank_rows + src.shape[0]] = src
    return out


class _MockCPGroup:
    """In-process multi-rank mock for GroupCoordinator collectives."""

    def __init__(self, rank: int, world_size: int, all_shards: List[torch.Tensor]):
        self.rank_in_group = rank
        self.world_size = world_size
        self._all_shards = all_shards
        self.pynccl_comm = None

    def is_symmetric_memory_enabled(self) -> bool:
        return False

    def all_gather_into_tensor(
        self, output: torch.Tensor, input_: torch.Tensor
    ) -> None:
        # Simulate gathering from all ranks when each rank's input is computed externally.
        # In single-process tests, caller passes pre-built per-rank tensors in _all_shards.
        stacked = torch.cat(self._all_shards, dim=0)
        assert output.shape == stacked.shape and output.dtype == stacked.dtype, (
            f"shape/dtype mismatch: {output.shape}/{output.dtype} vs {stacked.shape}/{stacked.dtype}"
        )
        output.copy_(stacked)


class _MockAllReduceGroup:
    """Simulates cp_group.all_reduce(SUM) across all ranks in-process."""

    def __init__(
        self, rank: int, world_size: int, shared_inbox: List[Optional[torch.Tensor]]
    ):
        self.rank_in_group = rank
        self.world_size = world_size
        self._inbox = shared_inbox
        self.pynccl_comm = None

    def is_symmetric_memory_enabled(self) -> bool:
        return False

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        self._inbox[self.rank_in_group] = tensor.clone()
        return tensor


class _FakeForwardMode:
    def __init__(
        self,
        *,
        extend: bool = True,
        cp_extend: bool = True,
        target_verify: bool = False,
        draft_extend_v2: bool = False,
        dllm_extend: bool = False,
    ):
        self._extend = extend
        self._cp_extend = cp_extend
        self._target_verify = target_verify
        self._draft_extend_v2 = draft_extend_v2
        self._dllm_extend = dllm_extend

    def is_extend(self) -> bool:
        return self._extend

    def is_context_parallel_extend(self) -> bool:
        return self._cp_extend

    def is_target_verify(self) -> bool:
        return self._target_verify

    def is_draft_extend_v2(self) -> bool:
        return self._draft_extend_v2

    def is_dllm_extend(self) -> bool:
        return self._dllm_extend


class _FakeCaptureMode:
    def __init__(self, mode: str = "NULL"):
        self._mode = mode

    def is_full(self) -> bool:
        return self._mode == "FULL"

    def is_last(self) -> bool:
        return self._mode == "LAST"

    def need_capture(self) -> bool:
        return self._mode != "NULL"


# ---------------------------------------------------------------------------
# Test 1A: all_gather_fp8_rank_major
# ---------------------------------------------------------------------------
def test_all_gather_fp8_rank_major():
    _require_cuda()
    from sglang.kernels.ops.memory.cp_fp8_allgather_ppu import (
        quant_fp8_pack_local,
        unpack_interleave_fp8,
    )
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
    from sglang.srt.layers.cp.interleave import (
        all_gather_fp8_rank_major,
        cp_rank_major_kda_enabled,
    )
    from sglang.srt.utils.device import is_sail

    with _temp_env(SGLANG_SAIL_CP_RANK_MAJOR_KDA="1"):
        assert cp_rank_major_kda_enabled() is is_sail()
    with _temp_env(SGLANG_SAIL_CP_RANK_MAJOR_KDA="0"):
        assert not cp_rank_major_kda_enabled()

    torch.manual_seed(42)
    with _temp_env(SGLANG_SAIL_PER_TOKEN_QUANT_FP8_REG="1"):
        for total_tokens, cp_size, hidden_dim in [
            (32768, 16, 7168),
            (137, 16, 7168),
            (64, 1, 7168),
        ]:
            base_len, extra = divmod(total_tokens, cp_size)
            logical_lens = [base_len + int(r < extra) for r in range(cp_size)]
            rank_rows = (
                ((max(logical_lens) + cp_size - 1) // cp_size) * cp_size
                if cp_size > 1
                else total_tokens
            )
            x_logical = torch.randn(
                (total_tokens, hidden_dim), device="cuda", dtype=torch.bfloat16
            )

            # Build local shards and expected reference via quant_fp8_pack_local + unpack_interleave_fp8
            shards_bf16 = []
            packed_shards = []
            local_q_wires = []
            local_scales = []
            for r in range(cp_size):
                raw_r = x_logical[r:total_tokens:cp_size].contiguous()
                padded_r = x_logical.new_zeros((rank_rows, hidden_dim))
                padded_r[: logical_lens[r]] = raw_r
                shards_bf16.append(padded_r)
                packed_shards.append(
                    quant_fp8_pack_local(padded_r, logical_lens[r], rank_rows)
                )
                q_r, s_r = sglang_per_token_quant_fp8(padded_r)
                local_q_wires.append(q_r.view(torch.bfloat16))
                local_scales.append(s_r)

            gathered_packed = torch.cat(packed_shards, dim=0)
            ref_q_logical, ref_s_logical = unpack_interleave_fp8(
                gathered_packed,
                hidden_dim=hidden_dim,
                cp_size=cp_size,
                rank_rows=rank_rows,
                total_tokens=total_tokens,
            )

            # Run all_gather_fp8_rank_major with a 2-call mock group (first AG: q_wire, second AG: scale)
            class _TwoAGGroup:
                def __init__(self):
                    self.world_size = cp_size
                    self.rank_in_group = 0
                    self._call = 0

                def all_gather_into_tensor(
                    self, out: torch.Tensor, inp: torch.Tensor
                ) -> None:
                    if self._call == 0:
                        assert (
                            inp.shape == local_q_wires[0].shape
                            and inp.dtype == local_q_wires[0].dtype
                        )
                        assert torch.equal(
                            inp.view(torch.uint8), local_q_wires[0].view(torch.uint8)
                        ), "rank-0 quantized wire payload diverged from reference"
                        out.copy_(torch.cat([inp] + local_q_wires[1:], dim=0))
                    else:
                        assert (
                            inp.shape == local_scales[0].shape
                            and inp.dtype == local_scales[0].dtype
                        )
                        assert torch.equal(
                            inp.view(torch.uint8), local_scales[0].view(torch.uint8)
                        ), "rank-0 scale payload diverged from reference"
                        out.copy_(torch.cat([inp] + local_scales[1:], dim=0))
                    self._call += 1

            with patch(
                "sglang.srt.layers.cp.interleave.is_allocation_symmetric",
                return_value=False,
            ):
                rm_q, rm_s = all_gather_fp8_rank_major(
                    shards_bf16[0],
                    _TwoAGGroup(),
                    local_logical_len=logical_lens[0],
                    physical_rank_len=rank_rows,
                )

            assert rm_q.is_contiguous() and rm_s.is_contiguous()
            assert rm_q.shape == (cp_size * rank_rows, hidden_dim)
            assert rm_s.shape == (cp_size * rank_rows, 1)

            # Map every logical token into rank-major and verify 100% bit-exact match
            idx = torch.arange(total_tokens, device="cuda", dtype=torch.long)
            phys_idx = (idx % cp_size) * rank_rows + (idx // cp_size)
            assert torch.equal(
                rm_q[phys_idx].view(torch.uint8), ref_q_logical.view(torch.uint8)
            )
            assert torch.equal(rm_s[phys_idx], ref_s_logical)

    # Empty edge case
    empty_x = torch.empty((0, 7168), device="cuda", dtype=torch.bfloat16)
    eq, es = all_gather_fp8_rank_major(
        empty_x, _MockCPGroup(0, 16, []), local_logical_len=0, physical_rank_len=0
    )
    assert eq.shape == (0, 7168) and es.shape == (0, 1)
    print("[PASS] test_all_gather_fp8_rank_major")


# ---------------------------------------------------------------------------
# Test 1B: causal_conv1d_split_qkv_ppu with cp_rank_major_size > 1
# ---------------------------------------------------------------------------
def test_causal_conv1d_split_qkv_rank_major():
    _require_cuda()
    from sglang.kernels.ops.mamba.causal_conv1d_split_qkv_ppu import (
        causal_conv1d_split_qkv_ppu,
        causal_conv1d_split_qkv_ppu_covered,
        map_logical_to_rank_major_indices,
    )

    torch.manual_seed(123)
    cases = [
        # (seq_lens, cp_size, q_dim, k_dim, v_dim, fused_extra, w_dtype, has_bias, b_dtype, has_init, silu)
        (
            [32768],
            16,
            1536,
            1536,
            1536,
            1664,
            torch.float32,
            True,
            torch.float32,
            True,
            "silu",
        ),
        ([32768], 16, 768, 768, 768, 960, torch.bfloat16, False, None, False, "silu"),
        (
            [1, 2, 3, 4, 17, 65, 257, 1024],
            16,
            768,
            768,
            768,
            896,
            torch.float32,
            True,
            torch.bfloat16,
            True,
            "silu",
        ),
        ([137], 16, 768, 768, 768, 896, torch.float32, True, torch.float32, True, None),
        (
            [1, 2, 94],
            3,
            768,
            768,
            768,
            896,
            torch.float32,
            True,
            torch.float32,
            True,
            "silu",
        ),
    ]

    for (
        seq_lens,
        cp_size,
        q_dim,
        k_dim,
        v_dim,
        fused_extra,
        w_dtype,
        has_bias,
        b_dtype,
        has_init,
        act,
    ) in cases:
        total_tokens = sum(seq_lens)
        D = q_dim + k_dim + v_dim
        num_seqs = len(seq_lens)
        rank_rows = (total_tokens + cp_size - 1) // cp_size
        # Also pad rank_rows when non-divisible to mimic CP alignment padding
        if total_tokens % cp_size != 0:
            rank_rows = ((rank_rows + cp_size - 1) // cp_size) * cp_size

        fused_logical = torch.randn(
            (total_tokens, D + fused_extra), device="cuda", dtype=torch.bfloat16
        )
        fused_rm = _to_rank_major(fused_logical, cp_size, rank_rows)
        x_logical = fused_logical[:, :D]
        x_rm = fused_rm[:, :D]

        weight = torch.randn((D, 4), device="cuda", dtype=w_dtype)
        bias = torch.randn((D,), device="cuda", dtype=b_dtype) if has_bias else None

        num_slots = num_seqs + 4
        cs_init = torch.randn((num_slots, 3, D), device="cuda", dtype=torch.bfloat16)
        cs_ref = cs_init.clone()
        cs_rm = cs_init.clone()

        cache_indices = torch.arange(1, num_seqs + 1, device="cuda", dtype=torch.int32)
        qsl = torch.tensor(
            [0] + [sum(seq_lens[: i + 1]) for i in range(num_seqs)],
            device="cuda",
            dtype=torch.int32,
        )
        init_mask = (
            torch.tensor(
                [(i % 2) == 0 for i in range(num_seqs)], device="cuda", dtype=torch.bool
            )
            if has_init
            else None
        )

        assert causal_conv1d_split_qkv_ppu_covered(
            x_rm,
            weight,
            bias,
            cs_rm,
            q_dim,
            k_dim,
            v_dim,
            cache_indices,
            qsl,
            activation=act,
            cp_rank_major_size=cp_size,
        )

        q_ref, k_ref, v_ref = causal_conv1d_split_qkv_ppu(
            x_logical,
            weight,
            bias,
            cs_ref,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            has_initial_state=init_mask,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=seq_lens,
            activation=act,
            cp_rank_major_size=0,
        )
        q_rm, k_rm, v_rm = causal_conv1d_split_qkv_ppu(
            x_rm,
            weight,
            bias,
            cs_rm,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            has_initial_state=init_mask,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=seq_lens,
            activation=act,
            cp_rank_major_size=cp_size,
            output_tokens=total_tokens,
        )

        assert torch.equal(q_rm.view(torch.uint16), q_ref.view(torch.uint16)), (
            f"q mismatch for {seq_lens}"
        )
        assert torch.equal(k_rm.view(torch.uint16), k_ref.view(torch.uint16)), (
            f"k mismatch for {seq_lens}"
        )
        assert torch.equal(v_rm.view(torch.uint16), v_ref.view(torch.uint16)), (
            f"v mismatch for {seq_lens}"
        )
        assert torch.equal(cs_rm.view(torch.uint16), cs_ref.view(torch.uint16)), (
            f"conv_states mismatch for {seq_lens}"
        )

        # Verify packed_qkv=True returns strided views of a single [T, D] buffer
        # and produces bit-identical Q/K/V and conv_states.
        cs_packed = cs_init.clone()
        q_pk, k_pk, v_pk = causal_conv1d_split_qkv_ppu(
            x_rm,
            weight,
            bias,
            cs_packed,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            has_initial_state=init_mask,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=seq_lens,
            activation=act,
            cp_rank_major_size=cp_size,
            output_tokens=total_tokens,
            packed_qkv=True,
        )
        assert (
            q_pk.stride() == (D, 1)
            and k_pk.stride() == (D, 1)
            and v_pk.stride() == (D, 1)
        )
        assert torch.equal(
            q_pk.contiguous().view(torch.uint16), q_ref.view(torch.uint16)
        ), f"packed q mismatch for {seq_lens}"
        assert torch.equal(
            k_pk.contiguous().view(torch.uint16), k_ref.view(torch.uint16)
        ), f"packed k mismatch for {seq_lens}"
        assert torch.equal(
            v_pk.contiguous().view(torch.uint16), v_ref.view(torch.uint16)
        ), f"packed v mismatch for {seq_lens}"
        assert torch.equal(cs_packed.view(torch.uint16), cs_ref.view(torch.uint16)), (
            f"packed conv_states mismatch for {seq_lens}"
        )

        # Also cross-check against PyTorch FP32 reference for small cases
        if total_tokens <= 2048 and num_seqs == 1 and act == "silu":
            x_f = x_logical.float()
            w_f = weight.float()
            ref_y = torch.zeros_like(x_f)
            init_cs = (
                cs_init[cache_indices[0]].float()
                if (has_init and init_mask[0])
                else torch.zeros((3, D), device="cuda", dtype=torch.float32)
            )
            padded_in = torch.cat([init_cs, x_f], dim=0)
            for tap in range(4):
                ref_y = ref_y + padded_in[tap : tap + total_tokens] * w_f[:, tap]
            if has_bias:
                ref_y = ref_y + bias.float()
            ref_y = torch.nn.functional.silu(ref_y).to(torch.bfloat16)
            got_y = torch.cat([q_rm, k_rm, v_rm], dim=-1)
            max_err = (got_y.float() - ref_y.float()).abs().max().item()
            assert max_err <= 2e-2, f"conv1d FP32 ref mismatch: max_err={max_err}"

        # Verify track_conv_indices remapping bit-exactness
        if total_tokens >= 3:
            track_idx = torch.tensor(
                [[0, 1, 2], [total_tokens - 3, total_tokens - 2, total_tokens - 1]],
                device="cuda",
                dtype=torch.long,
            )
            mapped_idx = map_logical_to_rank_major_indices(
                track_idx, cp_size, rank_rows
            )
            assert torch.equal(
                x_rm[mapped_idx].view(torch.uint16),
                x_logical[track_idx].view(torch.uint16),
            )

    print("[PASS] test_causal_conv1d_split_qkv_rank_major")


# ---------------------------------------------------------------------------
# Test 1B2: interleave_fa_beta_ppu
# ---------------------------------------------------------------------------
def test_interleave_fa_beta_ppu():
    _require_cuda()
    from sglang.kernels.ops.memory.cp_fp8_allgather_ppu import (
        interleave_fa_beta_ppu,
        interleave_fa_beta_ppu_covered,
    )

    torch.manual_seed(456)
    for total_tokens, cp_size, fa_dim, beta_dim, prefix_cols in [
        (32768, 16, 128, 6, 4608),
        (32768, 16, 128, 12, 6144),
        (137, 16, 128, 6, 3072),
        (97, 3, 128, 8, 3072),
        (64, 4, 20, 3, 1024),  # non-multiple-of-8 scalar fallback
    ]:
        rank_rows = (total_tokens + cp_size - 1) // cp_size
        if total_tokens % cp_size != 0:
            rank_rows = ((rank_rows + cp_size - 1) // cp_size) * cp_size
        width = ((prefix_cols + fa_dim + beta_dim + 63) // 64) * 64
        fused_logical = torch.randn(
            (total_tokens, width), device="cuda", dtype=torch.bfloat16
        )
        fused_rm = _to_rank_major(fused_logical, cp_size, rank_rows)

        fa_rm = fused_rm[:, prefix_cols : prefix_cols + fa_dim]
        beta_rm = fused_rm[:, prefix_cols + fa_dim : prefix_cols + fa_dim + beta_dim]
        fa_ref = fused_logical[:, prefix_cols : prefix_cols + fa_dim].contiguous()
        beta_ref = fused_logical[
            :, prefix_cols + fa_dim : prefix_cols + fa_dim + beta_dim
        ].contiguous()

        assert interleave_fa_beta_ppu_covered(
            fa_rm, beta_rm, cp_size, rank_rows, total_tokens
        )
        fa_out, beta_out = interleave_fa_beta_ppu(
            fa_rm, beta_rm, cp_size, rank_rows, total_tokens
        )

        assert fa_out.is_contiguous() and beta_out.is_contiguous()
        assert torch.equal(fa_out.view(torch.uint16), fa_ref.view(torch.uint16))
        assert torch.equal(beta_out.view(torch.uint16), beta_ref.view(torch.uint16))

    print("[PASS] test_interleave_fa_beta_ppu")


# ---------------------------------------------------------------------------
# Test 1C: kda_gate_norm_interleave_fp8_ppu with g_rank_major=True
# ---------------------------------------------------------------------------
def test_kda_gate_norm_interleave_fp8_g_rank_major():
    _require_cuda()
    from sglang.kernels.ops.attention.fla.kda_gate_norm_interleave_fp8_ppu import (
        kda_gate_norm_interleave_fp8_covered,
        kda_gate_norm_interleave_fp8_ppu,
    )

    torch.manual_seed(789)
    cases = [
        # (total_tokens, cp_size, num_heads, hier_chunk_rows, intra, inter, w_dtype)
        (32768, 16, 6, 0, 0, 0, torch.bfloat16),
        (32768, 16, 12, 0, 0, 0, torch.float32),
        (32768, 16, 6, 4096, 8, 2, torch.bfloat16),
        (32768, 16, 3, 0, 0, 0, torch.bfloat16),
        (137, 16, 6, 0, 0, 0, torch.bfloat16),
        (137, 16, 6, 64, 8, 2, torch.bfloat16),
        (97, 3, 4, 0, 0, 0, torch.float32),
    ]
    for total_tokens, cp_size, num_heads, hier_chunk, intra, inter, w_dtype in cases:
        rank_rows = (total_tokens + cp_size - 1) // cp_size
        if total_tokens % cp_size != 0:
            rank_rows = ((rank_rows + cp_size - 1) // cp_size) * cp_size
        gathered_rows = cp_size * rank_rows

        x_logical = torch.randn(
            (total_tokens, num_heads, 128), device="cuda", dtype=torch.bfloat16
        )
        # Simulate g sliced from a wider fused GEMM output (strided rows)
        g_dim = num_heads * 128
        fused_width = g_dim * 4 + 256
        fused_logical = torch.randn(
            (total_tokens, fused_width), device="cuda", dtype=torch.bfloat16
        )
        fused_rm = _to_rank_major(fused_logical, cp_size, rank_rows)

        g_logical = fused_logical[:, 3 * g_dim : 4 * g_dim].unflatten(
            -1, (num_heads, 128)
        )
        g_rm = fused_rm[:, 3 * g_dim : 4 * g_dim].unflatten(-1, (num_heads, 128))
        weight = torch.randn((128,), device="cuda", dtype=w_dtype)

        assert kda_gate_norm_interleave_fp8_covered(
            x_logical, g_logical, weight, cp_size, gathered_rows, g_rank_major=False
        )
        assert kda_gate_norm_interleave_fp8_covered(
            x_logical, g_rm, weight, cp_size, gathered_rows, g_rank_major=True
        )

        ref_q, ref_s = kda_gate_norm_interleave_fp8_ppu(
            x_logical,
            g_logical,
            weight,
            1e-6,
            cp_size,
            gathered_rows,
            hier_chunk_rows=hier_chunk,
            intra_size=intra,
            inter_size=inter,
            g_rank_major=False,
        )
        got_q, got_s = kda_gate_norm_interleave_fp8_ppu(
            x_logical,
            g_rm,
            weight,
            1e-6,
            cp_size,
            gathered_rows,
            hier_chunk_rows=hier_chunk,
            intra_size=intra,
            inter_size=inter,
            g_rank_major=True,
        )

        assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8)), (
            f"out_q mismatch for T={total_tokens}, H={num_heads}, hier={hier_chunk}"
        )
        assert torch.equal(got_s, ref_s), (
            f"out_s mismatch for T={total_tokens}, H={num_heads}, hier={hier_chunk}"
        )

    print("[PASS] test_kda_gate_norm_interleave_fp8_g_rank_major")


def test_kda_gate_norm_interleave_fp8_tiny_scale():
    """Valid normal FP32 scales in [FLT_MIN, 1e-37] must quantize to ~448, not zero."""
    _require_cuda()
    from sglang.kernels.ops.attention.fla.kda_gate_norm_interleave_fp8_ppu import (
        kda_gate_norm_interleave_fp8_ppu,
    )

    # x=1, weight=1, gate=-80 => sigmoid(-80) ~= 1.80e-35 => scale ~= 4.03e-38,
    # strictly in [FLT_MIN (1.175e-38), 1e-37]. Test both even (H=6) and odd (H=3).
    for num_heads in (6, 3):
        cp_size = 2
        total_tokens = 4
        gathered_rows = 4
        x = torch.ones(
            (total_tokens, num_heads, 128), device="cuda", dtype=torch.bfloat16
        )
        g = torch.full(
            (total_tokens, num_heads, 128), -80.0, device="cuda", dtype=torch.bfloat16
        )
        w = torch.ones((128,), device="cuda", dtype=torch.bfloat16)

        out_q, out_s = kda_gate_norm_interleave_fp8_ppu(
            x, g, w, 1e-6, cp_size, gathered_rows, g_rank_major=False
        )
        assert torch.all(out_s > 0), (
            f"Expected positive tiny scales for H={num_heads}, got {out_s}"
        )
        q_f32 = out_q.to(torch.float32)
        assert torch.all(q_f32 > 400.0), (
            f"Expected ~448 FP8 output for tiny normal scale (H={num_heads}), got min={q_f32.min().item()}"
        )
    print("[PASS] test_kda_gate_norm_interleave_fp8_tiny_scale")


# ---------------------------------------------------------------------------
# Test 1D: FlashKDAKernel._flashkda_extend with beta_is_raw=True
# ---------------------------------------------------------------------------
def test_flashkda_raw_beta():
    _require_cuda()
    has_backend = False
    if is_sail():
        try:
            from pla.prefill.flashkdapro import flashkda_fwd  # noqa: F401

            has_backend = True
        except ImportError:
            pass
    if not has_backend:
        try:
            import flash_kda  # noqa: F401

            has_backend = True
        except ImportError:
            pass
    if not has_backend:
        import pytest

        pytest.skip("flash_kda / pla.prefill.flashkdapro not installed")

    from sglang.srt.layers.attention.linear.kernels.kda_flashkda import FlashKDAKernel

    assert FlashKDAKernel.supports_raw_beta is True
    kernel = FlashKDAKernel()

    torch.manual_seed(101)
    T, H, D = 2048, 6, 128
    q = torch.randn((1, T, H, D), device="cuda", dtype=torch.bfloat16) * 0.2
    k = torch.randn((1, T, H, D), device="cuda", dtype=torch.bfloat16) * 0.2
    v = torch.randn((1, T, H, D), device="cuda", dtype=torch.bfloat16) * 0.2
    g = torch.randn((1, T, H, D), device="cuda", dtype=torch.bfloat16) * 0.2
    beta_raw = torch.randn((1, T, H), device="cuda", dtype=torch.bfloat16).clamp(
        -4.0, 4.0
    )
    beta_sig = beta_raw.float().sigmoid()

    A_log = torch.randn((1, 1, H, 1), device="cuda", dtype=torch.float32) * 0.5
    dt_bias = torch.randn((H * D,), device="cuda", dtype=torch.float32) * 0.1
    qsl = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    cache_indices = torch.tensor([0], device="cuda", dtype=torch.int32)

    ssm_raw = torch.zeros((2, H, D, D), device="cuda", dtype=torch.float32)
    ssm_sig = torch.zeros((2, H, D, D), device="cuda", dtype=torch.float32)

    out_raw = kernel._flashkda_extend(
        q,
        k,
        v,
        g,
        beta_raw,
        ssm_states=ssm_raw,
        cache_indices=cache_indices,
        query_start_loc=qsl,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        beta_is_raw=True,
    )
    out_sig = kernel._flashkda_extend(
        q,
        k,
        v,
        g,
        beta_sig,
        ssm_states=ssm_sig,
        cache_indices=cache_indices,
        query_start_loc=qsl,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=-5.0,
        beta_is_raw=False,
    )

    max_out_diff = (out_raw.float() - out_sig.float()).abs().max().item()
    max_ssm_diff = (ssm_raw - ssm_sig).abs().max().item()
    assert max_out_diff < 1e-2, (
        f"raw vs sigmoid->logit output diff too large: {max_out_diff}"
    )
    assert max_ssm_diff < 1e-2, (
        f"raw vs sigmoid->logit ssm diff too large: {max_ssm_diff}"
    )
    print(
        f"[PASS] test_flashkda_raw_beta (max_out_diff={max_out_diff:.6f}, max_ssm_diff={max_ssm_diff:.6f})"
    )


# ---------------------------------------------------------------------------
# Test 2: Fused situ_and_mul_quant_fp8_ppu
# ---------------------------------------------------------------------------
def test_situ_and_mul_quant_fp8_ppu():
    _require_cuda()
    from sglang.kernels.ops.activation import situ_and_mul
    from sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu import (
        situ_and_mul_quant_fp8_ppu,
        situ_and_mul_quant_fp8_ppu_covered,
        situ_and_mul_quant_fp8_ppu_enabled,
    )
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    with _temp_env(SGLANG_SAIL_FUSED_SITU_QUANT_FP8="1"):
        assert situ_and_mul_quant_fp8_ppu_enabled()
    with _temp_env(SGLANG_SAIL_FUSED_SITU_QUANT_FP8="0"):
        assert not situ_and_mul_quant_fp8_ppu_enabled()

    torch.manual_seed(2026)
    test_shapes = [
        (0, 6144, 4.0, 25.0),
        (1, 6144, 4.0, 25.0),
        (55, 6144, 4.0, 25.0),
        (440, 6144, 4.0, 25.0),
        (2048, 6144, 4.0, 25.0),
        (32768, 6144, 4.0, 25.0),
        # Narrow (Tier 1), mid (Tier 2), and wide (Tier 3 SMEM)
        (128, 768, 4.0, 25.0),
        (128, 1024, 4.0, 25.0),
        (128, 1536, 4.0, 25.0),
        (128, 2048, 4.0, 25.0),
        (128, 4096, 4.0, 25.0),
        (64, 12288, 4.0, 25.0),
        (32, 18432, 4.0, 25.0),
        # Without linear_beta
        (256, 6144, 4.0, None),
        (64, 1024, 4.0, None),
    ]

    for M, I, beta, linear_beta in test_shapes:
        x = torch.randn((M, 2 * I), device="cuda", dtype=torch.bfloat16) * 2.0
        if M >= 3:
            # Include all-zero row and extreme-value row
            x[0].zero_()
            x[1].fill_(30.0)
            x[2].fill_(-30.0)

        assert situ_and_mul_quant_fp8_ppu_covered(x, beta, linear_beta)
        got_q, got_s = situ_and_mul_quant_fp8_ppu(x, beta=beta, linear_beta=linear_beta)
        assert (
            got_q.shape == (M, I)
            and got_q.dtype == torch.float8_e4m3fn
            and got_q.is_contiguous()
        )
        assert (
            got_s.shape == (M, 1)
            and got_s.dtype == torch.float32
            and got_s.is_contiguous()
        )
        if M == 0:
            continue

        ref_act = situ_and_mul(x, None, beta, linear_beta)
        with _temp_env(SGLANG_SAIL_PER_TOKEN_QUANT_FP8_REG="1"):
            ref_q, ref_s = sglang_per_token_quant_fp8(ref_act.contiguous())

        assert not torch.isnan(got_s).any() and not torch.isinf(got_s).any()
        assert not torch.isnan(got_q.float()).any()
        if M >= 3:
            assert got_s[0].item() == 0.0
            assert (got_q[0].view(torch.uint8) == 0).all()

        scale_diff = (got_s - ref_s).abs().max().item()
        deq_got = got_q.float() * got_s
        deq_ref = ref_q.float() * ref_s
        deq_diff = (deq_got - deq_ref).abs().max().item()
        bit_exact_s = torch.equal(got_s, ref_s)
        bit_exact_q = torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
        assert scale_diff == 0.0 or scale_diff < 1e-5, (
            f"M={M}, I={I}: scale_diff={scale_diff}"
        )
        assert deq_diff == 0.0 or deq_diff < 1e-2, f"M={M}, I={I}: deq_diff={deq_diff}"
        if M == 2048 and I == 6144:
            print(
                f"  situ_and_mul_quant_fp8 M={M}, I={I}: "
                f"bit_exact_s={bit_exact_s}, bit_exact_q={bit_exact_q}, "
                f"scale_diff={scale_diff:.3e}, deq_diff={deq_diff:.3e}"
            )

    # Strided 2D view test
    wide = torch.randn((128, 2 * 6144 + 64), device="cuda", dtype=torch.bfloat16)
    x_strided = wide[:, : 2 * 6144]
    assert situ_and_mul_quant_fp8_ppu_covered(x_strided, 4.0, 25.0)
    q_s, s_s = situ_and_mul_quant_fp8_ppu(x_strided, 4.0, 25.0)
    q_c, s_c = situ_and_mul_quant_fp8_ppu(x_strided.contiguous(), 4.0, 25.0)
    assert torch.equal(q_s.view(torch.uint8), q_c.view(torch.uint8))
    assert torch.equal(s_s, s_c)

    print("[PASS] test_situ_and_mul_quant_fp8_ppu")


# ---------------------------------------------------------------------------
# Test 3 (Rank 6): Last-token-only cp_gather_last_tokens & cp_gather_after_forward
# ---------------------------------------------------------------------------
def test_cp_gather_last_tokens():
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.layers.cp.utils import (
        can_cp_gather_last_tokens,
        cp_gather_after_forward,
        cp_gather_last_tokens,
        cp_gather_last_tokens_enabled,
    )

    device = "cuda" if HAS_CUDA else "cpu"

    with _temp_env(SGLANG_SAIL_CP_GATHER_LAST_TOKENS="1"):
        assert cp_gather_last_tokens_enabled() is is_sail()
    with _temp_env(SGLANG_SAIL_CP_GATHER_LAST_TOKENS="0"):
        assert not cp_gather_last_tokens_enabled()

    def _make_batch(
        extend_lens: List[int],
        cp_size: int,
        *,
        pad_extra_tokens: int = 0,
        return_logprob: bool = False,
        capture_mode: str = "NULL",
        gather_index: Optional[torch.Tensor] = None,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        forward_mode=None,
    ):
        total_seq_lens = sum(extend_lens) + pad_extra_tokens
        base_len, extra = divmod(total_seq_lens, cp_size)
        logical_tokens = [base_len + int(r < extra) for r in range(cp_size)]
        phys_rank_len = ((max(logical_tokens) + cp_size - 1) // cp_size) * cp_size
        meta = InterleaveContextParallelMetadata(
            per_rank_actual_token=[phys_rank_len] * cp_size,
            max_rank_len=[phys_rank_len] * cp_size,
            per_rank_logical_token=logical_tokens,
            total_seq_lens=total_seq_lens,
            bs=len(extend_lens),
            gather_index=gather_index,
        )
        return SimpleNamespace(
            forward_mode=forward_mode or _FakeForwardMode(),
            attn_cp_metadata=meta,
            extend_seq_lens_cpu=list(extend_lens),
            return_logprob=return_logprob,
            capture_hidden_mode=_FakeCaptureMode(capture_mode),
            token_indices_to_pool=token_indices_to_pool,
            multi_item_delimiter_indices=multi_item_delimiter_indices,
        )

    # 1. Guard checks
    fb_ok = _make_batch([32768], 16)
    assert can_cp_gather_last_tokens(fb_ok, capture_aux_hidden_states=False)
    assert can_cp_gather_last_tokens(_make_batch([32768], 16, capture_mode="LAST"))
    assert not can_cp_gather_last_tokens(fb_ok, capture_aux_hidden_states=True)
    assert not can_cp_gather_last_tokens(_make_batch([32768], 16, return_logprob=True))
    assert not can_cp_gather_last_tokens(_make_batch([32768], 16, capture_mode="FULL"))
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, gather_index=torch.zeros(4, dtype=torch.long))
    )
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, token_indices_to_pool=torch.zeros(1))
    )
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, multi_item_delimiter_indices=torch.zeros(1))
    )
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, forward_mode=_FakeForwardMode(target_verify=True))
    )
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, forward_mode=_FakeForwardMode(draft_extend_v2=True))
    )
    assert not can_cp_gather_last_tokens(
        _make_batch([32768], 16, forward_mode=_FakeForwardMode(dllm_extend=True))
    )

    # 2. Multi-rank numerical equivalence across bs=1, bs>1, odd/even, padded, multi-owner
    torch.manual_seed(999)
    H = 256
    test_batches = [
        ([32768], 16, 0),  # bs=1, divisible
        ([35], 4, 0),  # bs=1, odd non-divisible
        ([17], 16, 0),  # bs=1, prime > cp_size
        (
            [1, 2, 3, 17, 100],
            4,
            0,
        ),  # bs=5, multi-request, same rank owns 3 rows, rank 3 owns 0
        ([16] * 16, 16, 0),  # bs=16, every rank owns 1 row
        ([5, 11, 20], 16, 12),  # bs=3 with tail pad_extra_tokens
    ]
    for extend_lens, cp_size, pad_extra in test_batches:
        fb = _make_batch(extend_lens, cp_size, pad_extra_tokens=pad_extra)
        total_tokens = fb.attn_cp_metadata.total_seq_lens
        phys_rank_len = fb.attn_cp_metadata.per_rank_actual_token[0]

        x_full = torch.randn((total_tokens, H), device=device, dtype=torch.bfloat16)
        # Expected last tokens
        last_indices = []
        acc = 0
        for l in extend_lens:
            acc += l
            last_indices.append(acc - 1)
        expected_last = x_full[last_indices]

        # Shard x_full into per-rank padded shards matching InterleaveCPStrategy
        shards = []
        for r in range(cp_size):
            local_raw = x_full[r:total_tokens:cp_size]
            padded = x_full.new_zeros((phys_rank_len, H))
            padded[: local_raw.shape[0]] = local_raw
            shards.append(padded)

        # Run cp_gather_last_tokens on every rank and simulate AllReduce(SUM)
        inbox: List[Optional[torch.Tensor]] = [None] * cp_size
        with patch(
            "sglang.srt.layers.cp.utils.is_allocation_symmetric", return_value=False
        ):
            for r in range(cp_size):
                grp = _MockAllReduceGroup(r, cp_size, inbox)
                cp_gather_last_tokens(
                    shards[r], fb, cp_group=grp, cp_rank=r, cp_size=cp_size
                )
        reduced = torch.stack(inbox, dim=0).sum(dim=0)
        assert reduced.shape == (len(extend_lens), H)
        assert torch.equal(
            reduced.view(torch.uint16), expected_last.view(torch.uint16)
        ), f"Mismatch for extend_lens={extend_lens}, cp_size={cp_size}"

        # Also test cp_gather_after_forward(last_tokens_only=True, compact=False/True) + tuple (x, None)
        class _ImmediateReduceGroup:
            def __init__(self, rank):
                self.rank_in_group = rank
                self.world_size = cp_size

            def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
                return reduced.clone()

        fake_parallel = SimpleNamespace(attn_cp_group=_ImmediateReduceGroup(0))
        with (
            _temp_env(SGLANG_SAIL_CP_GATHER_LAST_TOKENS="1"),
            patch("sglang.srt.layers.cp.utils.is_sail", return_value=True),
            patch("sglang.srt.layers.cp.utils.is_cp_active", return_value=True),
            patch(
                "sglang.srt.layers.cp.utils.get_parallel", return_value=fake_parallel
            ),
            patch(
                "sglang.srt.layers.cp.utils.is_allocation_symmetric", return_value=False
            ),
        ):
            compact_out = cp_gather_after_forward(
                (shards[0], None), fb, last_tokens_only=True, compact=True
            )
            assert torch.equal(
                compact_out.view(torch.uint16), expected_last.view(torch.uint16)
            )

            dropin_out = cp_gather_after_forward(
                shards[0], fb, last_tokens_only=True, compact=False
            )
            assert dropin_out.shape == (total_tokens, H)
            last_idx_t = torch.tensor(last_indices, dtype=torch.long, device=device)
            assert torch.equal(
                dropin_out[last_idx_t].view(torch.uint16),
                expected_last.view(torch.uint16),
            )

    print("[PASS] test_cp_gather_last_tokens")


# ---------------------------------------------------------------------------
# Microbenchmarks (GPU)
# ---------------------------------------------------------------------------
def _bench_us(fn, warmup: int = 10, iters: int = 50) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) / iters * 1000.0


def run_benchmarks():
    if not HAS_CUDA:
        print("CUDA unavailable; skipping benchmarks.")
        return
    from sglang.kernels.ops.activation import situ_and_mul
    from sglang.kernels.ops.activation.situ_and_mul_quant_fp8_ppu import (
        situ_and_mul_quant_fp8_ppu,
    )
    from sglang.kernels.ops.attention.fla.kda_gate_norm_interleave_fp8_ppu import (
        kda_gate_norm_interleave_fp8_ppu,
    )
    from sglang.kernels.ops.mamba.causal_conv1d_split_qkv_ppu import (
        causal_conv1d_split_qkv_ppu,
    )
    from sglang.kernels.ops.memory.cp_fp8_allgather_ppu import (
        interleave_fa_beta_ppu,
        quant_fp8_pack_local,
        unpack_interleave_fp8,
    )
    from sglang.kernels.ops.memory.interleave_rows import interleave_rows
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    print("\n================ BENCHMARK: RANK 1 (32K CP16 KDA) ================")
    T, cp_size, rank_rows = 32768, 16, 2048
    K, H, head_dim = 7168, 6, 128
    q_dim = k_dim = v_dim = H * head_dim  # 768 (D=2304)
    D_qkv = q_dim + k_dim + v_dim
    fa_dim, beta_dim = 128, H
    fused_width = ((D_qkv + q_dim + fa_dim + beta_dim + 63) // 64) * 64

    local_x = torch.randn((rank_rows, K), device="cuda", dtype=torch.bfloat16)
    packed_local = quant_fp8_pack_local(local_x, rank_rows, rank_rows)
    gathered_packed = packed_local.repeat(cp_size, 1).contiguous()

    fused = torch.randn((T, fused_width), device="cuda", dtype=torch.bfloat16)
    mixed_qkv = fused[:, :D_qkv]
    g_proj = fused[:, D_qkv : D_qkv + q_dim].unflatten(-1, (H, head_dim))
    fa_view = fused[:, D_qkv + q_dim : D_qkv + q_dim + fa_dim]
    beta_view = fused[:, D_qkv + q_dim + fa_dim : D_qkv + q_dim + fa_dim + beta_dim]

    conv_w = torch.randn((D_qkv, 4), device="cuda", dtype=torch.float32)
    conv_states = torch.zeros((4, 3, D_qkv), device="cuda", dtype=torch.bfloat16)
    cache_indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, T], device="cuda", dtype=torch.int32)
    has_init = torch.tensor([False], device="cuda", dtype=torch.bool)
    attn_out = torch.randn((T, H, head_dim), device="cuda", dtype=torch.bfloat16)
    norm_w = torch.randn((head_dim,), device="cuda", dtype=torch.bfloat16)
    beta_contig = beta_view.contiguous()

    # Baseline components
    t_pack = _bench_us(lambda: quant_fp8_pack_local(local_x, rank_rows, rank_rows))
    t_unpack = _bench_us(
        lambda: unpack_interleave_fp8(gathered_packed, K, cp_size, rank_rows, T)
    )
    t_conv_old = _bench_us(
        lambda: causal_conv1d_split_qkv_ppu(
            mixed_qkv,
            conv_w,
            None,
            conv_states,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            has_initial_state=has_init,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=[T],
            cp_rank_major_size=0,
        )
    )
    t_gn_old = _bench_us(
        lambda: kda_gate_norm_interleave_fp8_ppu(
            attn_out, g_proj, norm_w, 1e-6, cp_size, T, g_rank_major=False
        )
    )
    t_beta_roundtrip = _bench_us(
        lambda: torch.logit(beta_contig.float().sigmoid().clamp_(1e-7, 1.0 - 1e-7)).to(
            torch.bfloat16
        )
    )

    # New zero-unpack rank-major components
    t_quant_local = _bench_us(lambda: sglang_per_token_quant_fp8(local_x))
    t_conv_rm = _bench_us(
        lambda: causal_conv1d_split_qkv_ppu(
            mixed_qkv,
            conv_w,
            None,
            conv_states,
            q_dim=q_dim,
            k_dim=k_dim,
            v_dim=v_dim,
            has_initial_state=has_init,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=[T],
            cp_rank_major_size=cp_size,
        )
    )
    t_interleave_fab = _bench_us(
        lambda: interleave_fa_beta_ppu(fa_view, beta_view, cp_size, rank_rows, T)
    )
    t_gn_rm = _bench_us(
        lambda: kda_gate_norm_interleave_fp8_ppu(
            attn_out, g_proj, norm_w, 1e-6, cp_size, T, g_rank_major=True
        )
    )

    # Also test D=4608 (H=12) conv1d
    D_12 = 4608
    fused12 = torch.randn((T, D_12 + 1664), device="cuda", dtype=torch.bfloat16)
    w12 = torch.randn((D_12, 4), device="cuda", dtype=torch.float32)
    cs12 = torch.zeros((4, 3, D_12), device="cuda", dtype=torch.bfloat16)
    t_conv12_old = _bench_us(
        lambda: causal_conv1d_split_qkv_ppu(
            fused12[:, :D_12],
            w12,
            None,
            cs12,
            q_dim=1536,
            k_dim=1536,
            v_dim=1536,
            has_initial_state=has_init,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=[T],
            cp_rank_major_size=0,
        )
    )
    t_conv12_rm = _bench_us(
        lambda: causal_conv1d_split_qkv_ppu(
            fused12[:, :D_12],
            w12,
            None,
            cs12,
            q_dim=1536,
            k_dim=1536,
            v_dim=1536,
            has_initial_state=has_init,
            cache_indices=cache_indices,
            query_start_loc=qsl,
            seq_lens_cpu=[T],
            cp_rank_major_size=cp_size,
        )
    )

    old_layer_us = t_pack + t_unpack + t_conv_old + t_gn_old + t_beta_roundtrip
    new_layer_us = t_quant_local + t_conv_rm + t_interleave_fab + t_gn_rm
    print(
        f"  quant_fp8_pack_local [2048x7168]       : {t_pack:7.1f} us  -> sglang_per_token_quant_fp8: {t_quant_local:7.1f} us"
    )
    print(
        f"  unpack_interleave_fp8 [32768x7168]     : {t_unpack:7.1f} us  -> ELIMINATED (0.0 us)"
    )
    print(
        f"  interleave_fa_beta [32768x(128+6)]     :     0.0 us  -> {t_interleave_fab:7.1f} us"
    )
    print(
        f"  conv1d_split_qkv H=6 (D=2304)          : {t_conv_old:7.1f} us  -> rank_major: {t_conv_rm:7.1f} us"
    )
    print(
        f"  conv1d_split_qkv H=12 (D=4608)         : {t_conv12_old:7.1f} us  -> rank_major: {t_conv12_rm:7.1f} us"
    )
    print(
        f"  kda_gate_norm_interleave_fp8 H=6       : {t_gn_old:7.1f} us  -> g_rank_major: {t_gn_rm:7.1f} us"
    )
    print(
        f"  beta sigmoid->clamp->logit->bf16       : {t_beta_roundtrip:7.1f} us  -> raw_beta: 0.0 us"
    )
    print(
        f"  Per-KDA-layer subtotal (H=6)           : {old_layer_us:7.1f} us  -> {new_layer_us:7.1f} us (save {old_layer_us - new_layer_us:.1f} us/layer)"
    )
    print(
        f"  Projected 69 KDA + 1 L0 MLP delta      : {(old_layer_us - new_layer_us) * 69 / 1000.0 + (t_pack + t_unpack - t_quant_local) / 1000.0:.2f} ms saved"
    )

    print(
        "\n================ BENCHMARK: RANK 2 (situ_and_mul_quant_fp8_ppu) ================"
    )
    for M, I in [
        (1, 6144),
        (55, 6144),
        (440, 6144),
        (2048, 6144),
        (32768, 6144),
        (32768, 1152),
        (32768, 1536),
    ]:
        x = torch.randn((M, 2 * I), device="cuda", dtype=torch.bfloat16)

        def _unfused():
            y = situ_and_mul(x, None, 4.0, 25.0)
            return sglang_per_token_quant_fp8(y)

        t_unfused = _bench_us(_unfused)
        t_fused = _bench_us(lambda: situ_and_mul_quant_fp8_ppu(x, 4.0, 25.0))
        speedup = t_unfused / max(t_fused, 1e-6)
        extra = ""
        if M == 2048 and I == 6144:
            extra = f" | 92x: {t_unfused * 92 / 1000:.2f} ms -> {t_fused * 92 / 1000:.2f} ms (save {(t_unfused - t_fused) * 92 / 1000:.2f} ms)"
        print(
            f"  [M={M:5d}, 2I={2 * I:5d} -> I={I:4d}] unfused={t_unfused:7.1f} us | fused={t_fused:7.1f} us | {speedup:.2f}x{extra}"
        )

    print(
        "\n================ BENCHMARK: RANK 6 (cp_gather_last_tokens local compute) ================"
    )
    gathered_full = torch.randn((T, K), device="cuda", dtype=torch.bfloat16)
    shard_local = torch.randn((rank_rows, K), device="cuda", dtype=torch.bfloat16)
    t_interleave_full = _bench_us(lambda: interleave_rows(gathered_full, cp_size, T))

    def _last_tok_dropin():
        buf = shard_local.new_zeros((1, K))
        buf[0].copy_(shard_local[rank_rows - 1])
        full = buf.new_empty((T, K))
        full[T - 1].copy_(buf[0])
        return full

    t_last_local = _bench_us(_last_tok_dropin)
    print(
        f"  Full interleave_rows [32768x7168] (excl. 470MB AG): {t_interleave_full:7.1f} us"
    )
    print(
        f"  Last-token extract + drop-in empty scatter (bs=1) : {t_last_local:7.1f} us (excl. 14KB AR)"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bench", action="store_true", help="Run GPU microbenchmarks after unit tests."
    )
    args, _ = ap.parse_known_args()

    test_all_gather_fp8_rank_major()
    test_causal_conv1d_split_qkv_rank_major()
    test_interleave_fa_beta_ppu()
    test_kda_gate_norm_interleave_fp8_g_rank_major()
    test_kda_gate_norm_interleave_fp8_tiny_scale()
    test_flashkda_raw_beta()
    test_situ_and_mul_quant_fp8_ppu()
    test_cp_gather_last_tokens()
    print("\nALL UNIT TESTS PASSED!")

    if args.bench or os.environ.get("BENCH", "0") == "1":
        run_benchmarks()
    return 0


if __name__ == "__main__":
    if "--bench" in sys.argv[1:] or os.environ.get("BENCH", "0") == "1":
        sys.exit(main())
    import pytest

    sys.exit(pytest.main([__file__]))

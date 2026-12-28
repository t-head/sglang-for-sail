# SPDX-License-Identifier: Apache-2.0
"""PPU SM89 Fused KDA Sigmoid-Gated RMSNorm + CP Interleave + FP8 E4M3 Quantization.

Replaces Triton `layer_norm_gated_fwd_kernel` + `per_token_quant_fp8_interleave`
on Kimi-K3.1 CP Prefill with a single persistent CUDA JIT kernel, eliminating the
intermediate [T, H*128] BF16 HBM round-trip and supporting optional direct
hierarchical 2-stage CP16 row ordering (`hier_chunk_rows > 0`).

Controlled by `SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8` (default disabled `"0"`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SUPPORTED_HEADS = (3, 4, 6, 8, 12, 16)


def kda_gate_norm_interleave_fp8_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_FUSE_KDA_GATE_NORM_INTERLEAVE_FP8.get()


def kda_gate_norm_interleave_fp8_covered(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    cp_size: int,
    gathered_rows: int,
    *,
    g_rank_major: bool = False,
) -> bool:
    expected_gate_rows = gathered_rows if g_rank_major else x.shape[0]
    if not (
        x.is_cuda
        and gate.is_cuda
        and weight.is_cuda
        and x.device == gate.device == weight.device
        and x.ndim == 3
        and gate.ndim == 3
        and gate.shape[0] == expected_gate_rows
        and gate.shape[1] == x.shape[1]
        and gate.shape[2] == x.shape[2]
        and x.shape[2] == 128
        and x.shape[1] in _SUPPORTED_HEADS
        and x.dtype == torch.bfloat16
        and gate.dtype == torch.bfloat16
        and weight.ndim == 1
        and weight.shape[0] == 128
        and weight.dtype in (torch.bfloat16, torch.float32)
        and weight.is_contiguous()
        and x.stride(2) == 1
        and gate.stride(2) == 1
        and cp_size > 0
        and gathered_rows > 0
        and (gathered_rows % cp_size) == 0
        and x.shape[0] <= gathered_rows
    ):
        return False
    even_heads = (x.shape[1] % 2) == 0
    stride_align = 8 if even_heads else 4
    ptr_align = 16 if even_heads else 8
    return (
        (x.stride(0) % stride_align) == 0
        and (x.stride(1) % stride_align) == 0
        and (gate.stride(0) % stride_align) == 0
        and (gate.stride(1) % stride_align) == 0
        and (x.data_ptr() % ptr_align) == 0
        and (gate.data_ptr() % ptr_align) == 0
        and (weight.data_ptr() % 16) == 0
    )


@cache_once
def _jit_kda_gate_norm_interleave_fp8_module() -> Module:
    cflags = ["-O3", "--use_fast_math"] if is_sail() else ["-O3"]
    return load_jit(
        "kda_gate_norm_interleave_fp8_ppu",
        cuda_files=["kimi_k3/kda_gate_norm_interleave_fp8_ppu.cuh"],
        cuda_wrappers=[
            (
                "kda_gate_norm_interleave_fp8",
                "sglang::kda_gate_norm_interleave_fp8_ppu::kda_gate_norm_interleave_fp8",
            ),
        ],
        extra_cuda_cflags=cflags,
    )


@register_custom_op(
    op_name="kda_gate_norm_interleave_fp8_ppu",
    mutates_args=["out_q", "out_s"],
)
def _kda_gate_norm_interleave_fp8_op(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    out_q: torch.Tensor,
    out_s: torch.Tensor,
    eps: float,
    cp_size: int,
    rank_rows: int,
    hier_chunk_rows: int,
    intra_size: int,
    inter_size: int,
    g_rank_major: bool = False,
) -> None:
    if out_q.shape[0] <= 0:
        return
    _jit_kda_gate_norm_interleave_fp8_module().kda_gate_norm_interleave_fp8(
        x,
        gate,
        weight,
        out_q,
        out_s,
        float(eps),
        int(cp_size),
        int(rank_rows),
        int(hier_chunk_rows),
        int(intra_size),
        int(inter_size),
        bool(g_rank_major),
    )


def kda_gate_norm_interleave_fp8_ppu(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    cp_size: int,
    gathered_rows: int,
    *,
    hier_chunk_rows: int = 0,
    intra_size: int = 0,
    inter_size: int = 0,
    g_rank_major: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute sigmoid-gated RMSNorm + CP rank-major reorder + per-token FP8 E4M3."""
    hidden_dim = int(x.shape[1]) * int(x.shape[2])
    out_q = torch.empty(
        (gathered_rows, hidden_dim),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    out_s = torch.empty(
        (gathered_rows, 1),
        dtype=torch.float32,
        device=x.device,
    )
    if gathered_rows > 0:
        rank_rows = gathered_rows // cp_size
        _kda_gate_norm_interleave_fp8_op(
            x,
            gate,
            weight,
            out_q,
            out_s,
            float(eps),
            int(cp_size),
            int(rank_rows),
            int(hier_chunk_rows),
            int(intra_size),
            int(inter_size),
            bool(g_rank_major),
        )
    return out_q, out_s

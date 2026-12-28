# SPDX-License-Identifier: Apache-2.0
"""PPU SM89 Quantize-Before-AllGather FP8 pack & unpack-interleave wrappers.

Packs each CP rank's local BF16 shard into a 16-byte-aligned BF16-viewed byte
buffer (`[physical_rank_len, (H + 16) // 2]`) containing `[FP8 E4M3 | FP32 scale | pad]`,
halving CP AllGather wire volume and cutting quantization work by `cp_size`x
while preserving bit-exact FP8 output and scales.

Controlled by `SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER` (default disabled `"0"`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_SCALE_PAD_BYTES = 16


def cp_quant_before_allgather_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_CP_QUANT_BEFORE_ALLGATHER.get()


def decode_sp_quant_before_allgather_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_DECODE_QUANT_BEFORE_AG.get()


def decode_sp_quant_before_allgather_min_rows() -> int:
    from sglang.srt.environ import envs

    return max(1, int(envs.SGLANG_SAIL_DECODE_QUANT_BEFORE_AG_MIN_ROWS.get()))


def cp_quant_before_allgather_covered(x: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] > 0
        and (x.shape[1] % 16) == 0
        and x.stride(1) == 1
        and (x.stride(0) % 8) == 0
        and (x.data_ptr() % 16) == 0
    )


@cache_once
def _jit_cp_fp8_allgather_ppu_module() -> Module:
    cflags = ["-O3", "--no-simt"] if is_sail() else ["-O3"]
    return load_jit(
        "cp_fp8_allgather_ppu",
        cuda_files=["kimi_k3/cp_fp8_allgather_ppu.cuh"],
        cuda_wrappers=[
            ("quant_pack", "sglang::cp_fp8_allgather_ppu::quant_pack"),
            ("unpack_interleave", "sglang::cp_fp8_allgather_ppu::unpack_interleave"),
            ("interleave_fa_beta", "sglang::cp_fp8_allgather_ppu::interleave_fa_beta"),
        ],
        extra_cuda_cflags=cflags,
    )


@register_custom_op(
    op_name="cp_quant_fp8_pack_ppu",
    mutates_args=["packed_out"],
)
def _quant_pack_op(
    x: torch.Tensor,
    packed_out: torch.Tensor,
    local_logical_len: int,
    physical_rank_len: int,
) -> None:
    if physical_rank_len <= 0:
        return
    _jit_cp_fp8_allgather_ppu_module().quant_pack(
        x,
        packed_out,
        int(local_logical_len),
        int(physical_rank_len),
    )


@register_custom_op(
    op_name="cp_unpack_interleave_fp8_ppu",
    mutates_args=["output_q", "output_s"],
)
def _unpack_interleave_op(
    gathered_packed: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    gather_index: torch.Tensor,
    cp_size: int,
    rank_rows: int,
    has_gather_index: bool,
) -> None:
    if output_q.shape[0] <= 0:
        return
    _jit_cp_fp8_allgather_ppu_module().unpack_interleave(
        gathered_packed,
        output_q,
        output_s,
        gather_index,
        int(cp_size),
        int(rank_rows),
        bool(has_gather_index),
    )


def quant_fp8_pack_local(
    x: torch.Tensor,
    local_logical_len: int,
    physical_rank_len: int,
) -> torch.Tensor:
    """Quantize local BF16 rows `[0:local_logical_len]` into packed BF16-viewed FP8+scale."""
    hidden_dim = int(x.shape[1])
    packed_bf16_cols = (hidden_dim + _SCALE_PAD_BYTES) // 2
    packed = torch.empty(
        (physical_rank_len, packed_bf16_cols),
        dtype=torch.bfloat16,
        device=x.device,
    )
    _quant_pack_op(x, packed, local_logical_len, physical_rank_len)
    return packed


def unpack_interleave_fp8(
    gathered_packed: torch.Tensor,
    hidden_dim: int,
    cp_size: int,
    rank_rows: int,
    total_tokens: int,
    gather_index: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack and interleave AllGathered packed FP8+scale rows into `(output_q, output_s)`."""
    output_q = torch.empty(
        (total_tokens, hidden_dim),
        dtype=torch.float8_e4m3fn,
        device=gathered_packed.device,
    )
    output_s = torch.empty(
        (total_tokens, 1),
        dtype=torch.float32,
        device=gathered_packed.device,
    )
    has_idx = gather_index is not None
    if has_idx:
        idx_t = gather_index.contiguous()
    else:
        idx_t = torch.empty((0,), dtype=torch.int64, device=gathered_packed.device)
    _unpack_interleave_op(
        gathered_packed,
        output_q,
        output_s,
        idx_t,
        cp_size,
        rank_rows,
        has_idx,
    )
    return output_q, output_s


def interleave_fa_beta_ppu_covered(
    f_a: torch.Tensor,
    beta: torch.Tensor,
    cp_size: int,
    rank_rows: int,
    total_tokens: int,
) -> bool:
    return (
        f_a.is_cuda
        and beta.is_cuda
        and f_a.device == beta.device
        and f_a.ndim == 2
        and beta.ndim == 2
        and f_a.dtype == torch.bfloat16
        and beta.dtype == torch.bfloat16
        and f_a.shape[0] == beta.shape[0]
        and f_a.stride(1) == 1
        and beta.stride(1) == 1
        and cp_size > 0
        and rank_rows > 0
        and total_tokens >= 0
        and f_a.shape[0] == cp_size * rank_rows
    )


@register_custom_op(
    op_name="cp_interleave_fa_beta_ppu",
    mutates_args=["fa_out", "beta_out"],
)
def _interleave_fa_beta_op(
    fa_in: torch.Tensor,
    beta_in: torch.Tensor,
    fa_out: torch.Tensor,
    beta_out: torch.Tensor,
    cp_size: int,
    rank_rows: int,
) -> None:
    if fa_out.shape[0] <= 0:
        return
    _jit_cp_fp8_allgather_ppu_module().interleave_fa_beta(
        fa_in,
        beta_in,
        fa_out,
        beta_out,
        int(cp_size),
        int(rank_rows),
    )


def interleave_fa_beta_ppu(
    f_a: torch.Tensor,
    beta: torch.Tensor,
    cp_size: int,
    rank_rows: int,
    total_tokens: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reorder narrow rank-major `(f_a, beta)` slices into contiguous logical sequence order."""
    fa_out = torch.empty(
        (total_tokens, int(f_a.shape[1])),
        dtype=f_a.dtype,
        device=f_a.device,
    )
    beta_out = torch.empty(
        (total_tokens, int(beta.shape[1])),
        dtype=beta.dtype,
        device=beta.device,
    )
    if total_tokens > 0:
        _interleave_fa_beta_op(
            f_a,
            beta,
            fa_out,
            beta_out,
            int(cp_size),
            int(rank_rows),
        )
    return fa_out, beta_out

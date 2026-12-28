# SPDX-License-Identifier: Apache-2.0
"""PPU SM89 CUDA JIT Attention Residual aggregation (Kimi-K3, H=7168).

Replaces the Triton `_attn_res_sm8x_kernel` with a Tensor-Core-scored
(`mma.sync.m16n8k16`), single-barrier, zero-spill CUDA JIT kernel tuned across
both Decode (`T=10..160`) and Prefill (`T=256..2048+`) regimes on SM89 GPUs.

Controlled by `SGLANG_SAIL_ATTN_RES_CUDA_JIT` (default disabled `"0"`; set `"1"`
to enable on SM89 PPU).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ATTN_RES_PPU_H = 7168


def attn_res_ppu_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_ATTN_RES_CUDA_JIT.get()


def attn_res_ppu_covered(
    prefix_sum: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    delta: Optional[torch.Tensor] = None,
) -> bool:
    if (
        prefix_sum.ndim != 2
        or prefix_sum.shape[1] != _ATTN_RES_PPU_H
        or prefix_sum.dtype != torch.bfloat16
        or not prefix_sum.is_cuda
        or prefix_sum.stride(1) != 1
        or prefix_sum.stride(0) < 0
        or (prefix_sum.stride(0) % 8) != 0
    ):
        return False
    dev = prefix_sum.device
    if prefix_sum.shape[0] > 0 and (
        prefix_sum.data_ptr() == 0 or (prefix_sum.data_ptr() % 16) != 0
    ):
        return False
    if (
        bank.ndim != 3
        or bank.shape[0] != prefix_sum.shape[0]
        or bank.shape[2] != _ATTN_RES_PPU_H
        or bank.dtype != torch.bfloat16
        or not bank.is_cuda
        or bank.device != dev
        or bank.stride(2) != 1
        or bank.stride(0) < 0
        or bank.stride(1) < 0
        or (bank.stride(0) % 8) != 0
        or (bank.stride(1) % 8) != 0
    ):
        return False
    if bank.numel() > 0:
        if bank.data_ptr() == 0 or (bank.data_ptr() % 16) != 0:
            return False
        if bank.shape[1] > 1 and bank.stride(1) < _ATTN_RES_PPU_H:
            return False
        if bank.shape[0] > 1 and bank.stride(0) < bank.shape[1] * bank.stride(1):
            return False
    if (
        cw.ndim != 1
        or cw.shape[0] != _ATTN_RES_PPU_H
        or cw.dtype != torch.bfloat16
        or not cw.is_cuda
        or cw.device != dev
        or not cw.is_contiguous()
        or cw.data_ptr() == 0
        or (cw.data_ptr() % 16) != 0
    ):
        return False
    if (
        out_weight.ndim != 1
        or out_weight.shape[0] != _ATTN_RES_PPU_H
        or out_weight.dtype not in (torch.bfloat16, torch.float32)
        or not out_weight.is_cuda
        or out_weight.device != dev
        or not out_weight.is_contiguous()
        or out_weight.data_ptr() == 0
        or (out_weight.data_ptr() % 16) != 0
    ):
        return False
    if delta is not None and (
        delta.shape != prefix_sum.shape
        or delta.dtype != torch.bfloat16
        or not delta.is_cuda
        or delta.device != dev
        or delta.stride(1) != 1
        or delta.stride(0) < 0
        or (delta.stride(0) % 8) != 0
        or (
            delta.shape[0] > 0
            and (delta.data_ptr() == 0 or (delta.data_ptr() % 16) != 0)
        )
    ):
        return False
    return True


@cache_once
def _jit_attn_res_ppu_module() -> Module:
    return load_jit(
        "attn_res_ppu",
        cuda_files=["kimi_k3/attn_res_ppu.cuh"],
        cuda_wrappers=[("run", "sglang::attn_res_ppu::run")],
        extra_cuda_cflags=["-O3"],
    )


@register_custom_op(
    op_name="attn_res_ppu",
    mutates_args=["prefix_out", "bank", "out"],
)
def attn_res_ppu(
    prefix: torch.Tensor,
    delta: torch.Tensor,
    prefix_out: torch.Tensor,
    bank: torch.Tensor,
    cw: torch.Tensor,
    out_weight: torch.Tensor,
    out: torch.Tensor,
    nvb: int,
    eps: float,
    has_delta: bool,
    write_bank: bool,
) -> None:
    if prefix.shape[0] == 0:
        return
    module = _jit_attn_res_ppu_module()
    module.run(
        prefix,
        delta,
        prefix_out,
        bank,
        cw,
        out_weight,
        out,
        int(nvb),
        float(eps),
        bool(has_delta),
        bool(write_bank),
    )

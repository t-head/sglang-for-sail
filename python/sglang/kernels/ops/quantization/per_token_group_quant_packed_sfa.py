"""Fused per-token-group FP8 quantization that emits DeepGEMM's packed UE8M0 scales.

Replaces ``sglang_per_token_group_quant_fp8(x, 32, scale_ue8m0=True)`` followed
by DeepGEMM's ``ppu_reshape_permute_and_pack_ue8m0`` with a single kernel: the
quantizer writes the scale exponents straight into the PPU packed-SFA int32
layout that the block-32 GEMM consumes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    load_jit,
    make_cpp_args,
)
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_ALIGNED_ROWS = 128
_GROUPS_PER_WORD = 4
_GROUP_SIZE = 32


@cache_once
def _jit_module(dtype: torch.dtype, grouped: bool = False) -> Module:
    if dtype not in (torch.bfloat16, torch.float16):
        raise RuntimeError(f"Unsupported dtype {dtype}. Supported: bfloat16, float16")
    args = make_cpp_args(dtype, grouped)
    return load_jit(
        "per_token_group_quant_packed_sfa",
        *args,
        cuda_files=["gemm/per_token_group_quant_packed_sfa.cuh"],
        cuda_wrappers=[
            (
                "per_token_group_quant_packed_sfa",
                f"per_token_group_quant_fp8_packed_ue8m0<{args}>",
            )
        ],
        # Match per_token_group_quant_8bit_v2 so the FP8 scale math and the
        # quantized bytes stay bit-identical to the unfused path.
        extra_cuda_cflags=["--use_fast_math"],
    )


@register_custom_op(
    op_name="per_token_group_quant_fp8_packed_ue8m0",
    mutates_args=["output_q", "output_s"],
)
def _per_token_group_quant_packed_sfa_custom_op(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    grouped = input.ndim == 3
    if grouped:
        input = input.view(input.shape[1], 8192)
    _jit_module(input.dtype, grouped).per_token_group_quant_packed_sfa(
        input, output_q, output_s
    )


def sglang_per_token_group_quant_fp8_packed_ue8m0(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused group-32 FP8 quant writing DeepGEMM's PPU packed UE8M0 scales.

    Args:
        x: ``(mn, k)`` contiguous 16-bit activations, ``k`` a multiple of 32,
            or grouped WO_A output ``(8, mn, 1024)`` for up to 192 tokens.

    Returns:
        ``(x_q, x_s)``: ``x_q`` is ``(mn, k)`` FP8-E4M3; ``x_s`` is int32
        ``(align(mn, 128), ceil(ceil(k / 32) / 4))`` packed UE8M0 exponents with
        rows in ``[mn, align(mn, 128))`` zero-filled (the layout DeepGEMM's
        ``transform_sf_into_required_layout(..., is_sfa=True)`` produces).
    """
    if x.ndim == 3:
        groups, mn, width = x.shape
        assert (groups, width) == (8, 1024) and 0 < mn <= 192
        assert x.is_contiguous() and x.dtype == torch.bfloat16
        k = groups * width
    else:
        mn, k = x.shape
    aligned_mn = (mn + _ALIGNED_ROWS - 1) // _ALIGNED_ROWS * _ALIGNED_ROWS
    packed_sf_k = (k // _GROUP_SIZE + _GROUPS_PER_WORD - 1) // _GROUPS_PER_WORD

    x_q = torch.empty((mn, k), device=x.device, dtype=torch.float8_e4m3fn)
    x_s = torch.empty((aligned_mn, packed_sf_k), device=x.device, dtype=torch.int32)
    if mn > 0:
        _per_token_group_quant_packed_sfa_custom_op(x, x_q, x_s)
    return x_q, x_s

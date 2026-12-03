"""SAIL SM89 grouped BMM with per-row activations and per-channel FP8 weights."""

from functools import cache
from typing import Optional

import deep_gemm
import torch
from sglang.kernels.ops.quantization.fp8_layout import per_row_quant_fp8_strided


@cache
def _masked_rows(heads, rows, device):
    return torch.full((heads,), rows, dtype=torch.int32, device=device)


def ppu_fp8_bmm(
    lhs: torch.Tensor,
    rhs: tuple[torch.Tensor, torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Multiply BF16 [H,M,K] by (FP8 [H,N,K], FP32 [H,N,1]) into BF16 [H,M,N]."""
    if lhs.dtype != torch.bfloat16:
        raise TypeError("lhs must be BF16")
    if lhs.ndim != 3:
        raise ValueError("lhs must have shape [H,M,K]")
    if lhs.device.type != "cuda":
        raise ValueError("lhs must be on a SAIL CUDA device")
    if not isinstance(rhs, tuple) or len(rhs) != 2:
        raise TypeError("rhs must be an (FP8 weight, FP32 channel scale) tuple")
    weight, scale = rhs
    if weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32:
        raise TypeError("rhs must contain E4M3FN weights and FP32 scales")
    if weight.device != lhs.device or scale.device != lhs.device:
        raise ValueError("lhs, rhs weights and rhs scales must share a device")
    heads, rows, k = lhs.shape
    if heads <= 0 or k <= 0:
        raise ValueError("H and K must be positive")
    if weight.ndim != 3 or weight.shape[0] != heads or weight.shape[2] != k:
        raise ValueError("rhs weight must have shape [H,N,K] matching lhs")
    n = weight.shape[1]
    if n <= 0 or scale.shape != (heads, n, 1):
        raise ValueError("rhs must have N > 0 and one scale per output channel")
    shape = (heads, rows, n)
    if out is not None:
        if out.dtype != torch.bfloat16:
            raise TypeError("out must be BF16")
        if out.device != lhs.device or out.shape != shape:
            raise ValueError("out must share lhs's device and have shape [H,M,N]")
    else:
        out = lhs.new_empty(shape)
    if rows == 0:
        return out

    lhs_q, lhs_s = per_row_quant_fp8_strided(lhs)
    target = (
        out.view(heads * rows, n)
        if out.is_contiguous()
        else lhs.new_empty((heads * rows, n))
    )
    deep_gemm.fp8_m_grouped_gemm_nt_masked(
        (lhs_q, lhs_s),
        (weight.contiguous(), scale.contiguous()),
        target.view(heads, rows, n),
        _masked_rows(heads, rows, lhs.device),
        rows,
    )
    if not out.is_contiguous():
        out.copy_(target.view(shape))
    return out

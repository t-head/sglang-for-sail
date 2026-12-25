# SPDX-License-Identifier: Apache-2.0
"""PPU Native CUDA JIT Fused Gated RMSNorm (D=128) wrapper.

Accelerates inference-time `rms_norm_gated` / `FusedRMSNormGated` calls across
KDA layers without allocating/writing unused `rstd` buffers or autograd state,
supporting both contiguous and token-strided `[N, H, 128]` gate slices.

Controlled by `SGLANG_SAIL_RMS_NORM_GATED` (default disabled `"0"`; set `"1"` to enable).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.utils.custom_op import register_custom_op
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def rms_norm_gated_ppu_enabled() -> bool:
    if not is_sail():
        return False
    return envs.SGLANG_SAIL_RMS_NORM_GATED.get()


def _ranges_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return not (end_a <= start_b or end_b <= start_a)


def _check_rms_norm_gated_ppu(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    activation: str,
    residual: Optional[torch.Tensor],
    prenorm: bool,
    residual_in_fp32: bool,
) -> Optional[Tuple[bool, bool]]:
    """Return `(g_strided, inplace_safe)` if covered by PPU fast path, else None."""
    needs_grad = torch.is_grad_enabled() and (
        x.requires_grad
        or g.requires_grad
        or (weight is not None and weight.requires_grad)
    )
    if (
        needs_grad
        or bias is not None
        or residual is not None
        or prenorm
        or residual_in_fp32
        or activation not in ("sigmoid", "swish", "silu")
        or not x.is_cuda
        or not g.is_cuda
        or x.device != g.device
        or x.dtype != torch.bfloat16
        or g.dtype != torch.bfloat16
        or x.ndim < 2
        or x.shape[-1] != 128
        or not x.is_contiguous()
        or (x.data_ptr() % 16) != 0
        or (g.data_ptr() % 16) != 0
    ):
        return None

    if weight is not None and not (
        weight.is_cuda
        and weight.device == x.device
        and weight.ndim == 1
        and weight.shape[0] == 128
        and weight.dtype in (torch.float32, torch.bfloat16)
        and weight.is_contiguous()
        and (weight.data_ptr() % 16) == 0
    ):
        return None

    g_strided = (
        g.ndim >= 3
        and not g.is_contiguous()
        and g.stride(-1) == 1
        and g.stride(-2) == 128
        and g.shape[-1] == 128
        and g.shape[-2] > 0
        and (g.ndim == 3 or all(s == 1 for s in g.shape[:-3]))
        and g.numel() == x.numel()
    )
    if g_strided:
        if g.shape[-2] > 65535:
            return None
        if g.shape[-3] > 1 and (g.stride(-3) < 0 or (g.stride(-3) % 8) != 0):
            return None
    else:
        if not (
            g.is_contiguous()
            and g.ndim >= 2
            and g.shape[-1] == 128
            and g.numel() == x.numel()
        ):
            return None

    x_numel = x.numel()
    if x_numel == 0:
        return (g_strided, True)

    x_start = x.data_ptr()
    x_end = x_start + x_numel * 2

    if g_strided:
        num_tokens = g.shape[-3]
        num_heads = g.shape[-2]
        g_start = g.data_ptr()
        g_span_elems = (
            (num_tokens - 1) * g.stride(-3) + num_heads * 128 if num_tokens > 0 else 0
        )
        g_end = g_start + g_span_elems * 2
    else:
        g_start = g.data_ptr()
        g_end = g_start + g.numel() * 2

    inplace_safe = not _ranges_overlap(x_start, x_end, g_start, g_end)
    if inplace_safe and x.is_inference() and not torch.is_inference_mode_enabled():
        inplace_safe = False
    if inplace_safe and weight is not None:
        w_start = weight.data_ptr()
        w_end = w_start + 128 * weight.element_size()
        if _ranges_overlap(x_start, x_end, w_start, w_end):
            inplace_safe = False

    return (g_strided, inplace_safe)


@cache_once
def _jit_rms_norm_gated_ppu_module() -> Module:
    cflags = ["-O3", "--no-simt"] if is_sail() else ["-O3"]
    return load_jit(
        "rms_norm_gated_ppu",
        cuda_files=["kimi_k3/rms_norm_gated_ppu.cuh"],
        cuda_wrappers=[
            (
                "rms_norm_gated_d128",
                "sglang::rms_norm_gated_ppu::rms_norm_gated_d128",
            ),
        ],
        extra_cuda_cflags=cflags,
    )


@register_custom_op(
    op_name="rms_norm_gated_inplace_ppu",
    mutates_args=["x"],
)
def _rms_norm_gated_inplace_op(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    eps: float,
    is_swish: bool,
    g_strided: bool,
) -> None:
    if x.shape[0] <= 0:
        return
    w_arg = weight if weight is not None else x
    _jit_rms_norm_gated_ppu_module().rms_norm_gated_d128(
        x,
        g,
        w_arg,
        x,
        float(eps),
        weight is not None,
        bool(is_swish),
        bool(g_strided),
    )


@register_custom_op(
    op_name="rms_norm_gated_out_ppu",
    mutates_args=["y"],
)
def _rms_norm_gated_out_op(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    y: torch.Tensor,
    eps: float,
    is_swish: bool,
    g_strided: bool,
) -> None:
    if x.shape[0] <= 0:
        return
    w_arg = weight if weight is not None else x
    _jit_rms_norm_gated_ppu_module().rms_norm_gated_d128(
        x,
        g,
        w_arg,
        y,
        float(eps),
        weight is not None,
        bool(is_swish),
        bool(g_strided),
    )


def try_rms_norm_gated_ppu(
    x: torch.Tensor,
    g: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor] = None,
    activation: str = "swish",
    residual: Optional[torch.Tensor] = None,
    prenorm: bool = False,
    residual_in_fp32: bool = False,
    eps: float = 1e-6,
    inplace: bool = False,
) -> Optional[torch.Tensor]:
    """Run native PPU gated RMSNorm if eligible; return None to fall back."""
    if not rms_norm_gated_ppu_enabled():
        return None
    check = _check_rms_norm_gated_ppu(
        x=x,
        g=g,
        weight=weight,
        bias=bias,
        activation=activation,
        residual=residual,
        prenorm=prenorm,
        residual_in_fp32=residual_in_fp32,
    )
    if check is None:
        return None
    g_strided, inplace_safe = check
    if x.numel() == 0:
        return x

    x_shape_og = x.shape
    x_2d = x.view(-1, 128)
    if g_strided:
        g_arg = g
        while g_arg.ndim > 3:
            g_arg = g_arg.squeeze(0)
    else:
        g_arg = g.view(-1, 128)
    is_swish = activation in ("swish", "silu")

    if inplace and inplace_safe:
        _rms_norm_gated_inplace_op(x_2d, g_arg, weight, float(eps), is_swish, g_strided)
        return x
    y_2d = torch.empty_like(x_2d)
    _rms_norm_gated_out_op(x_2d, g_arg, weight, y_2d, float(eps), is_swish, g_strided)
    return y_2d.view(x_shape_og)

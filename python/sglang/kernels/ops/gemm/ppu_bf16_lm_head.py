"""Optional PPU dense BF16 LM Head for the measured DSV4.1 small-row shapes.

The fallback sentinel is None. M1 keeps Torch's GEMV; quantized heads, bias,
strided inputs and other shapes are outside this wrapper's measured coverage.
"""

import torch

from sglang.srt.utils.device import is_sail

_IS_SAIL = is_sail()


def try_ppu_bf16_lm_head(hidden, weight, dtype, *, bias=None, out=None):
    if not (
        _IS_SAIL
        and hidden.is_cuda
        and weight.is_cuda
        and hidden.dtype == weight.dtype == torch.bfloat16
        and hidden.ndim == weight.ndim == 2
        and 8 <= hidden.shape[0] <= 32
        and hidden.shape[1] == 5120
        and tuple(weight.shape) == (129280, 5120)
        and hidden.is_contiguous()
        and weight.is_contiguous()
        and hidden.device == weight.device
        and bias is None
        and dtype in (torch.bfloat16, torch.float32)
    ):
        return None
    if out is not None and (
        tuple(out.shape) != (hidden.shape[0], weight.shape[0])
        or out.dtype != dtype
        or out.device != hidden.device
        or not out.is_contiguous()
    ):
        return None
    if out is None:
        out = torch.empty(
            (hidden.shape[0], weight.shape[0]), device=hidden.device, dtype=dtype
        )
    import deep_gemm

    deep_gemm.bf16_gemm_nt(hidden, weight, out)
    return out

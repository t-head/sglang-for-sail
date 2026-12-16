"""BF16-input DeepGEMM for measured M890 projection shapes."""

import torch

from sglang.srt.utils.device import is_sail

_IS_SAIL = is_sail()


def _run_bf16_projection(x, weight, dtype, out):
    shape = (x.shape[0], weight.shape[0])
    if out is not None and (
        out.shape != shape or out.dtype != dtype or out.device != x.device or not out.is_contiguous()
    ):
        return None
    import deep_gemm

    gemm = getattr(deep_gemm, "bf16_gemm_nt", None)
    if gemm is None:
        return None
    if out is None:
        out = x.new_empty(shape, dtype=dtype)
    gemm(x, weight, out)
    return out


def try_bf16_projection(x, weight, dtype, *, out=None):
    # Call sites own the shape allowlist and bias/quantization semantics.
    from sglang.srt.layers.quantization import unquant

    if (
        torch.compiler.is_compiling()
        or unquant._PPU_BF16_DENSE_DEVICE_SM != 89
        or not x.is_cuda
        or not unquant._is_k_major_bf16_dense(x, weight, None)
        or (torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad))
        or not unquant.get_bf16_gemm_backend().is_auto()
        or not unquant.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        or unquant.is_batch_invariant_mode_enabled()
    ):
        return None
    return _run_bf16_projection(x, weight, dtype, out)


def try_ppu_bf16_lm_head(hidden, weight, dtype, *, bias=None, out=None):
    """Small-BF16-head opt-in: preserve the 8–32-row range and output dtype."""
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
    return _run_bf16_projection(hidden, weight, dtype, out)


def try_large_lm_head(x, weight, dtype, *, out=None):
    if (
        torch.compiler.is_compiling()
        or x.ndim != 2
        or x.shape[1] != 5120
        or not (
            (dtype == torch.float32 and 1 <= x.shape[0] <= 2048)
            or (dtype == torch.bfloat16 and (1 <= x.shape[0] <= 512 or x.shape[0] >= 768))
        )
        or weight.shape != (129280, 5120)
    ):
        return None
    return try_bf16_projection(x, weight, dtype, out=out)

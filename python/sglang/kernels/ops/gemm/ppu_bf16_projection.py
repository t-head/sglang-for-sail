"""BF16-input DeepGEMM for measured M890P projection shapes."""

import torch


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
    shape = (x.shape[0], weight.shape[0])
    if out is not None and (
        out.shape != shape
        or out.dtype != dtype
        or out.device != x.device
        or not out.is_contiguous()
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


def try_large_lm_head(x, weight, dtype, *, out=None):
    if (
        torch.compiler.is_compiling()
        or x.ndim != 2
        or x.shape[1] != 5120
        or not (
            (dtype == torch.float32 and x.shape[0] in (64, 128, 256, 512, 1024))
            or (dtype == torch.bfloat16 and x.shape[0] in (48, 96, 192, 384, 768))
        )
        or weight.shape != (129280, 5120)
    ):
        return None
    return try_bf16_projection(x, weight, dtype, out=out)

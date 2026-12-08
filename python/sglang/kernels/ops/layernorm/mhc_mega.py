"""SGLang DSv4.1 shifted MegaMHC boundary.

Credit: DeepSeek's DeepGEMM project provides the fused MegaMHC kernel.
https://github.com/deepseek-ai/DeepGEMM

SAIL SM80+ needs a compatible vendor DeepGEMM build; the upstream SM10x kernel
alone does not support SAIL. Unsupported inputs/APIs leave the existing path intact.
"""

from __future__ import annotations

import functools
import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_sm, is_cuda, is_sail

logger = logging.getLogger(__name__)
_is_sail = is_sail()


@functools.cache
def _mega_mhc_kernel():
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        kernel = None
    else:
        kernel = getattr(deep_gemm, "mega_mhc", None)
    if not callable(kernel):
        logger.warning(
            "MegaMHC prefill requested but DeepGEMM has no mega_mhc API; "
            "using the existing mHC path."
        )
        return None
    return kernel


def can_use_mega_mhc_prefill(forward_batch) -> bool:
    return (
        envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get()
        and forward_batch.forward_mode.is_extend_without_speculative()
        and _mega_mhc_supported()
    )


def can_use_mega_mhc_decode(forward_batch) -> bool:
    mode = forward_batch.forward_mode
    return (
        envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.get()
        and (mode.is_decode() or mode.is_target_verify())
        and _mega_mhc_supported()
    )


@functools.cache
def _has_mega_mhc_shared_expert_any() -> bool:
    if _mega_mhc_kernel() is None:
        return False
    import deep_gemm

    extension = getattr(deep_gemm, "_C", None)
    return bool(getattr(extension, "mega_mhc_supports_shared_expert", False))


@functools.cache
def _has_mega_mhc_shared_expert_256() -> bool:
    if _mega_mhc_kernel() is None:
        return False
    if _has_mega_mhc_shared_expert_any():
        return True
    import deep_gemm

    extension = getattr(deep_gemm, "_C", None)
    return bool(getattr(extension, "mega_mhc_supports_shared_expert_256", False))


def can_defer_mega_mhc_shared_add(forward_batch, x, sinkhorn_iters: int) -> bool:
    if not (
        envs.SGLANG_EXPERIMENT_PPU_MHC_SHARED_ADD.get()
        and _is_sail
        and get_device_sm() == 89
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] == 5120
        and x.dtype == torch.bfloat16
        and sinkhorn_iters == 20
        and forward_batch is not None
    ):
        return False
    if _has_mega_mhc_shared_expert_any():
        return can_use_mega_mhc_decode(forward_batch) or can_use_mega_mhc_prefill(
            forward_batch
        )
    return (
        x.shape == (256, 5120)
        and forward_batch.forward_mode.is_target_verify()
        and can_use_mega_mhc_decode(forward_batch)
        and _has_mega_mhc_shared_expert_256()
    )


@functools.cache
def supports_routed_mxfp4_fusion() -> bool:
    if not (
        _is_sail
        and get_device_sm() >= 89
        and envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.get()
    ):
        return False
    kernel = _mega_mhc_kernel()
    signature = getattr(kernel, "__doc__", None) or ""
    if "y_fp4:" not in signature or "y_fp4_sf:" not in signature:
        return False
    import deep_gemm

    ext = getattr(deep_gemm, "_C", None)
    return bool(getattr(ext, "mega_moe_supports_prequant_fp4", False))


def _mega_mhc_supported() -> bool:
    if not ENABLE_JIT_DEEPGEMM:
        return False
    sm = get_device_sm()
    if _is_sail:
        if sm < 80:
            return False
    elif is_cuda():
        if not (100 <= sm < 110):
            return False
    else:
        return False
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if is_batch_invariant_mode_enabled():
        return False
    return _mega_mhc_kernel() is not None


@functools.cache
def _supports_token_fp8_binding() -> bool:
    # pybind11 exposes keyword names in the callable's signature. Older wheels
    # lack y_token_sf; do not discover support by attempting a kernel launch.
    kernel = _mega_mhc_kernel()
    signature = getattr(kernel, "__doc__", None) or ""
    return "y_token_sf:" in signature


def can_use_mega_mhc_token_fp8(forward_batch, rows: int) -> bool:
    return (
        rows > 0
        and forward_batch is not None
        and get_platform().is_sail
        and envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.get()
        and get_device_sm() >= 89
        and (
            can_use_mega_mhc_prefill(forward_batch)
            or can_use_mega_mhc_decode(forward_batch)
        )
        and _supports_token_fp8_binding()
    )


@functools.cache
def _supports_shared_fp8_compat_binding() -> bool:
    signature = getattr(_mega_mhc_kernel(), "__doc__", None) or ""
    return "shared_fp8_sglang_compat:" in signature


def can_use_mega_mhc_shared_fp8(forward_batch, rows: int, sinkhorn_iters: int) -> bool:
    # The DeepGEMM compatibility epilogue is specific to shifted TileM=64.
    # Do not reuse the legacy FP8 epilogue for the triple-output contract.
    return (
        envs.SGLANG_OPT_DSV41_MEGA_MHC_SHARED_FP8.get()
        and sinkhorn_iters == 20
        and (97 <= rows <= 128 or 161 <= rows <= 256)
        and forward_batch is not None
        and get_device_sm() == 89
        and can_use_mega_mhc_decode(forward_batch)
        and can_use_mega_mhc_token_fp8(forward_batch, rows)
        and _supports_shared_fp8_compat_binding()
    )


def mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    y_fp8=None,
    y_gemm_sf=None,
    moe_input=None,
    y_token_sf=None,
    *,
    shared_expert=None,
    y_fp4=None,
    y_fp4_sf=None,
    shared_fp8_sglang_compat=False,
):
    """Update residual, collapse with carried pre, and compute the next stats.

    The collapse uses ``pre`` from the preceding sublayer, not the new pre
    produced from the updated residual. Preserve this DSv4.1 shifted ordering.
    Before CUDA graph capture, warm each execution stream to initialize
    DeepGEMM's per-stream barriers. ``y_fp8`` / ``y_gemm_sf`` also receive the
    normed rows as a DeepGEMM MXFP8 pair. Failures after dispatch propagate:
    never retry against possibly written buffers.
    """
    kernel = _mega_mhc_kernel()
    if kernel is None:
        raise RuntimeError("DeepGEMM mega_mhc API is unavailable")
    rows, hidden = x.shape
    hc = residual.shape[1]
    updated = torch.empty_like(residual)
    normalized = torch.empty_like(x)
    next_pre = torch.empty((rows, hc, 1), device=x.device, dtype=torch.float32)
    next_post = torch.empty_like(next_pre)
    next_comb = torch.empty_like(comb)
    y_routed_sf = y_shared_sf = None
    shared_sf_block_m = 0
    token_fp8_kwargs = {}
    if y_token_sf is not None:
        assert y_fp8 is not None and y_gemm_sf is None and moe_input is None
        token_fp8_kwargs = {"y_token_sf": y_token_sf}
    if shared_fp8_sglang_compat:
        token_fp8_kwargs["shared_fp8_sglang_compat"] = True
    if moe_input is not None:
        assert y_fp8 is None
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = moe_input
    # DeepGEMM's shifted BF16 API; FP8/SF outputs remain optional so attention
    # and MoE keep their own quantization contracts, including MXFP8 swizzling.
    kernel(
        x=x,
        residual=residual,
        shifted_prev_mix=pre.unsqueeze(-1),
        post_mix=post.unsqueeze(-1),
        comb_res_mix=comb,
        fn=fn,
        mix_scales=scale,
        mix_bases=base,
        hc_mult=hc,
        hc_norm_eps=rms_eps,
        hc_pre_eps=hc_eps,
        hc_post_scale=2.0,
        sinkhorn_eps=hc_eps,
        num_sinkhorn_iters=sinkhorn_iters,
        rmsnorm_weight=weight,
        rmsnorm_eps=norm_eps,
        rmsnorm_scale=1.0,
        new_residual=updated,
        new_prev_mix=next_pre,
        new_post_mix=next_post,
        new_comb_res_mix=next_comb,
        y_bf16=normalized,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
        **({"shared_expert": shared_expert} if shared_expert is not None else {}),
        **token_fp8_kwargs,
        **({"y_fp4": y_fp4, "y_fp4_sf": y_fp4_sf} if y_fp4 is not None else {}),
    )
    return updated, normalized, (next_pre.squeeze(-1), next_post.squeeze(-1), next_comb)


def try_mhc_mega_boundary(
    x,
    residual,
    pre,
    post,
    comb,
    fn,
    scale,
    base,
    weight,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    y_fp8=None,
    y_gemm_sf=None,
    moe_input=None,
    y_token_sf=None,
    *,
    shared_expert=None,
    y_fp4=None,
    y_fp4_sf=None,
    shared_fp8_sglang_compat=False,
):
    """Decline unsupported tensor contracts before allocating or launching."""
    if x.ndim != 2 or residual.ndim != 3:
        return None
    rows, hidden = x.shape
    if not 0 < rows <= 1 << 20 or hidden <= 0 or hidden % 1024 or sinkhorn_iters < 1:
        return None
    # Both inspected SAIL DeepGEMM APIs specialize V4.1 Flash H=5120.
    if _is_sail and hidden != 5120:
        return None
    tensors = (
        (x, (rows, hidden), torch.bfloat16),
        (residual, (rows, 4, hidden), torch.bfloat16),
        (pre, (rows, 4), torch.float32),
        (post, (rows, 4), torch.float32),
        (comb, (rows, 4, 4), torch.float32),
        (fn, (24, 4 * hidden), torch.float32),
        (scale, (3,), torch.float32),
        (base, (24,), torch.float32),
        (weight, (hidden,), torch.bfloat16),
    )
    if not x.is_cuda or any(
        tensor.shape != shape
        or tensor.dtype != dtype
        or tensor.device != x.device
        or not tensor.is_contiguous()
        for tensor, shape, dtype in tensors
    ):
        return None
    if not _mega_mhc_supported():
        return None
    if shared_expert is not None:
        supports_shape = (
            _has_mega_mhc_shared_expert_any()
            and hidden == 5120
            and sinkhorn_iters == 20
        ) or (
            _has_mega_mhc_shared_expert_256()
            and (rows, hidden, sinkhorn_iters) == (256, 5120, 20)
        )
        if (
            not supports_shape
            or shared_expert.shape != x.shape
            or shared_expert.device != x.device
            or shared_expert.dtype != x.dtype
            or not shared_expert.is_contiguous()
            or shared_expert.data_ptr() % 16 != 0
        ):
            return None
    if (y_fp4 is None) != (y_fp4_sf is None):
        return None
    if shared_fp8_sglang_compat and (
        y_fp4 is None or y_token_sf is None or not _supports_shared_fp8_compat_binding()
    ):
        return None
    if y_fp4 is not None and (
        not supports_routed_mxfp4_fusion()
        or (y_fp8 is not None and not shared_fp8_sglang_compat)
        or moe_input is not None
        or (rows, hidden, sinkhorn_iters) != (rows, 5120, 20)
        or y_fp4.shape != (rows, hidden // 2)
        or y_fp4.dtype != torch.uint8
        or y_fp4.device != x.device
        or not y_fp4.is_contiguous()
        or y_fp4.data_ptr() % 16 != 0
        or y_fp4_sf.shape != (rows, hidden // 32)
        or y_fp4_sf.dtype != torch.uint8
        or y_fp4_sf.device != x.device
        or not y_fp4_sf.is_contiguous()
        or y_fp4_sf.data_ptr() % 16 != 0
    ):
        return None
    if y_token_sf is not None:
        if (
            y_fp8 is None
            or y_gemm_sf is not None
            or moe_input is not None
            or not _supports_token_fp8_binding()
            or y_fp8.shape != (rows, hidden)
            or y_fp8.dtype != torch.float8_e4m3fn
            or y_fp8.device != x.device
            or not y_fp8.is_contiguous()
            or y_token_sf.shape not in ((rows, 1), (rows,))
            or y_token_sf.dtype != torch.float32
            or y_token_sf.device != x.device
            or not y_token_sf.is_contiguous()
        ):
            return None
    return mhc_mega_boundary(
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        moe_input=moe_input,
        shared_expert=shared_expert,
        y_token_sf=y_token_sf,
        y_fp4=y_fp4,
        y_fp4_sf=y_fp4_sf,
        shared_fp8_sglang_compat=shared_fp8_sglang_compat,
    )

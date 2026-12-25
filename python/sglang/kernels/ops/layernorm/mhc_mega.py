"""SGLang DSv4.1 shifted MegaMHC boundary.

Credit: DeepSeek's DeepGEMM project provides the fused MegaMHC kernel.
https://github.com/deepseek-ai/DeepGEMM

SAIL SM80+ needs a compatible vendor DeepGEMM build; the upstream SM10x kernel
alone does not support SAIL. Unsupported inputs/APIs leave the existing path intact.
"""

from __future__ import annotations

import functools
import inspect
import logging
import re

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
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


def _kernel_signature_names(kernel) -> tuple:
    """Keyword names the bound kernel accepts, or ``None`` when unavailable.

    pybind11 exposes the full signature in ``__doc__`` but ``inspect.signature``
    raises on some builds, so a failed inspection is not "no support"."""
    try:
        return tuple(inspect.signature(kernel).parameters)
    except (TypeError, ValueError):
        return None


def _doc_has_keyword(doc: str, name: str) -> bool:
    return re.search(r"\b" + re.escape(name) + r"\b\s*[:=,]", doc) is not None


@functools.cache
def mega_mhc_capabilities() -> tuple[bool, bool]:
    """(per-token FP8 output, MXFP4 output) for this DeepGEMM wheel on SAIL SM89+.

    Old wheels lack the newer ``y_token_sf`` / ``y_fp4`` / ``y_fp4_sf`` kwargs; the
    probe never attempts a launch, so a missing capability falls back cleanly."""
    if not (_is_sail and get_device_sm() >= 89):
        return False, False
    kernel = _mega_mhc_kernel()
    if kernel is None:
        return False, False
    names = _kernel_signature_names(kernel)
    if names is not None:
        return "y_token_sf" in names, ("y_fp4" in names and "y_fp4_sf" in names)
    doc = kernel.__doc__ or ""
    return _doc_has_keyword(doc, "y_token_sf"), (
        _doc_has_keyword(doc, "y_fp4") and _doc_has_keyword(doc, "y_fp4_sf")
    )


def can_use_mega_mhc_token_fp8(forward_batch, rows: int) -> bool:
    return (
        rows > 0
        and forward_batch is not None
        and _is_sail
        and envs.SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8.get()
        and get_device_sm() >= 89
        and mega_mhc_capabilities()[0]
        and (
            can_use_mega_mhc_prefill(forward_batch)
            or can_use_mega_mhc_decode(forward_batch)
        )
    )


def get_mhc_mega_token_representatives(
    max_num_tokens: int,
    *,
    include_prefill: bool,
    include_decode: bool,
    decode_max_tokens: int = 256,
) -> tuple[int, ...]:
    """Cover the MegaMHC JIT alignment classes observed in the SAIL sweep."""
    if max_num_tokens <= 0 or not (include_prefill or include_decode):
        return ()
    if include_prefill:
        cap = min(max_num_tokens, 16384)
    else:
        cap = min(max_num_tokens, max(1, decode_max_tokens))
    rows = {
        m
        for base in range(0, cap + 1, 32)
        for m in (base, base + 1, base + 4)
        if 1 <= m <= cap
    }
    return tuple(sorted(rows | {cap}))


def prewarm_mhc_mega(
    *,
    residual_template: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    weight: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    max_num_tokens: int | None = None,
    include_mxfp8: bool = False,
    flashinfer_mxfp8: bool = False,
    include_token_fp8: bool = False,
    include_mxfp4: bool = False,
    warmed_modes: set[str] | None = None,
) -> int:
    """Populate the MegaMHC JIT cache and initialize the calling stream."""
    include_prefill = bool(envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get())
    include_decode = bool(envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.get())
    if not (include_prefill or include_decode):
        return 0
    if not envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.get() or not _mega_mhc_supported():
        return 0
    if residual_template.ndim != 3:
        return 0
    _, hc_mult, hidden = residual_template.shape
    if (
        hc_mult != 4
        or hidden <= 0
        or hidden % 1024
        or sinkhorn_iters < 1
        or not residual_template.is_cuda
        or (_is_sail and hidden != 5120)
    ):
        return 0

    has_token_fp8, has_mxfp4 = (
        mega_mhc_capabilities()
        if (include_token_fp8 or include_mxfp4)
        else (False, False)
    )
    token_fp8_env = getattr(envs, "SGLANG_OPT_DSV41_MEGA_MHC_TOKEN_FP8", None)
    warm_token_fp8 = bool(
        include_token_fp8
        and has_token_fp8
        and (token_fp8_env is None or token_fp8_env.get())
    )
    warm_mxfp4 = bool(include_mxfp4 and has_mxfp4)

    skip = warmed_modes if warmed_modes is not None else frozenset()
    want_bf16 = "bf16" not in skip
    mxfp8_mode = f"mxfp8:{bool(flashinfer_mxfp8)}"
    want_mxfp8 = bool(include_mxfp8) and mxfp8_mode not in skip
    want_token_fp8 = warm_token_fp8 and "token_fp8" not in skip
    want_mxfp4 = warm_mxfp4 and "mxfp4" not in skip
    want_combined = warm_token_fp8 and warm_mxfp4 and "token_fp8+mxfp4" not in skip
    if not (want_bf16 or want_mxfp8 or want_token_fp8 or want_mxfp4 or want_combined):
        return 0

    if max_num_tokens is None:
        from sglang.srt.runtime_context import get_schedule

        schedule = get_schedule()
        max_num_tokens = schedule.chunked_prefill_size
        if max_num_tokens is None or max_num_tokens <= 0:
            max_num_tokens = schedule.max_prefill_tokens
    buckets = get_mhc_mega_token_representatives(
        max_num_tokens, include_prefill=include_prefill, include_decode=include_decode
    )
    if not buckets:
        return 0

    if want_mxfp8:
        from sglang.srt.models.deepseek_v4_mhc import empty_deepgemm_mxfp8_pair

    device = residual_template.device
    max_rows = buckets[-1]
    count = 0
    launched_modes: set[str] = set()
    need_fp8_bufs = want_token_fp8 or want_combined
    need_fp4_bufs = want_mxfp4 or want_combined
    with torch.inference_mode():
        x_buf = torch.zeros((max_rows, hidden), device=device, dtype=torch.bfloat16)
        res_buf = torch.zeros(
            (max_rows, hc_mult, hidden), device=device, dtype=torch.bfloat16
        )
        pre_buf = torch.zeros((max_rows, hc_mult), device=device, dtype=torch.float32)
        post_buf = torch.zeros((max_rows, hc_mult), device=device, dtype=torch.float32)
        comb_buf = torch.zeros(
            (max_rows, hc_mult, hc_mult), device=device, dtype=torch.float32
        )
        token_fp8_buf = (
            torch.empty((max_rows, hidden), device=device, dtype=torch.float8_e4m3fn)
            if need_fp8_bufs
            else None
        )
        token_sf_buf = (
            torch.empty((max_rows, 1), device=device, dtype=torch.float32)
            if need_fp8_bufs
            else None
        )
        fp4_buf = (
            torch.empty((max_rows, hidden // 2), device=device, dtype=torch.uint8)
            if need_fp4_bufs
            else None
        )
        fp4_sf_buf = (
            torch.empty((max_rows, hidden // 64), device=device, dtype=torch.uint16)
            if need_fp4_bufs
            else None
        )
        for rows in buckets:
            args = (
                x_buf[:rows],
                res_buf[:rows],
                pre_buf[:rows],
                post_buf[:rows],
                comb_buf[:rows],
                fn,
                scale,
                base,
                weight,
                rms_eps,
                hc_eps,
                norm_eps,
                sinkhorn_iters,
            )
            if want_bf16 and try_mhc_mega_boundary(*args) is not None:
                count += 1
                launched_modes.add("bf16")
            if want_mxfp8:
                y_fp8, y_sf = empty_deepgemm_mxfp8_pair(
                    rows, hidden, device, flashinfer=flashinfer_mxfp8
                )
                if (
                    try_mhc_mega_boundary(*args, y_fp8=y_fp8, y_gemm_sf=y_sf)
                    is not None
                ):
                    count += 1
                    launched_modes.add(mxfp8_mode)
            if want_token_fp8 and (
                try_mhc_mega_boundary(
                    *args,
                    y_fp8=token_fp8_buf[:rows],
                    y_token_sf=token_sf_buf[:rows],
                )
                is not None
            ):
                count += 1
                launched_modes.add("token_fp8")
            if want_mxfp4 and (
                try_mhc_mega_boundary(
                    *args,
                    y_fp4=fp4_buf[:rows],
                    y_fp4_sf=fp4_sf_buf[:rows],
                )
                is not None
            ):
                count += 1
                launched_modes.add("mxfp4")
            if want_combined and (
                try_mhc_mega_boundary(
                    *args,
                    y_fp8=token_fp8_buf[:rows],
                    y_token_sf=token_sf_buf[:rows],
                    y_fp4=fp4_buf[:rows],
                    y_fp4_sf=fp4_sf_buf[:rows],
                )
                is not None
            ):
                count += 1
                launched_modes.add("token_fp8+mxfp4")

    if warmed_modes is not None:
        warmed_modes.update(launched_modes)

    logger.info(
        "MegaMHC prewarm: %d dispatches across %d token buckets "
        "(MXFP8=%s, token_FP8=%s, MXFP4=%s)",
        count,
        len(buckets),
        include_mxfp8,
        warm_token_fp8,
        warm_mxfp4,
    )
    return count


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
    y_fp4=None,
    y_fp4_sf=None,
):
    """Update residual, collapse with carried pre, and compute the next stats.

    The collapse uses ``pre`` from the preceding sublayer, not the new pre
    produced from the updated residual. Preserve this DSv4.1 shifted ordering.
    Before CUDA graph capture, warm each execution stream to initialize
    DeepGEMM's per-stream barriers. ``y_fp8`` / ``y_gemm_sf`` also receive the
    normed rows as a DeepGEMM MXFP8 pair; ``y_fp8`` / ``y_token_sf`` as a
    per-token E4M3+FP32 pair; ``y_fp4`` / ``y_fp4_sf`` as packed MXFP4 that the
    W4A4 ``SymmBuffer`` consumes in place. Failures after dispatch propagate:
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
    # Optional outputs are forwarded only when set, so an older wheel that lacks
    # them never sees an unexpected keyword.
    extra_kwargs = {}
    if y_token_sf is not None:
        assert y_fp8 is not None and y_gemm_sf is None and moe_input is None
        extra_kwargs["y_token_sf"] = y_token_sf
    if y_fp4 is not None or y_fp4_sf is not None:
        assert y_fp4 is not None and y_fp4_sf is not None
        assert moe_input is None
        extra_kwargs["y_fp4"] = y_fp4
        extra_kwargs["y_fp4_sf"] = y_fp4_sf
    if moe_input is not None:
        assert y_fp8 is None and y_fp4 is None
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
        **extra_kwargs,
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
    y_fp4=None,
    y_fp4_sf=None,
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
    # 810E (AC_PPU0010) supports BF16 output only; the capability probe gates it.
    if _is_sail and get_device_sm() < 89 and (y_fp8 is not None or y_fp4 is not None):
        return None
    if y_fp8 is None:
        if y_gemm_sf is not None or y_token_sf is not None:
            return None
    elif (y_gemm_sf is not None) + (y_token_sf is not None) != 1:
        # DeepGEMM accepts exactly one FP8 scale-factor output with y_fp8.
        return None
    supports_token_fp8, supports_mxfp4 = mega_mhc_capabilities()
    if y_token_sf is not None:
        if (
            y_fp8 is None
            or y_gemm_sf is not None
            or moe_input is not None
            or not supports_token_fp8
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
    if y_fp4 is not None or y_fp4_sf is not None:
        fp4_sf_ok = y_fp4_sf is not None and (
            (y_fp4_sf.dtype == torch.uint8 and y_fp4_sf.shape == (rows, hidden // 32))
            or (
                y_fp4_sf.dtype == torch.uint16
                and y_fp4_sf.shape == (rows, hidden // 64)
            )
        )
        if (
            not supports_mxfp4
            or y_fp4 is None
            or not fp4_sf_ok
            or moe_input is not None
            or y_fp4.shape != (rows, hidden // 2)
            or y_fp4.dtype != torch.uint8
            or y_fp4.device != x.device
            or not y_fp4.is_contiguous()
            or y_fp4_sf.device != x.device
            or not y_fp4_sf.is_contiguous()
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
        y_token_sf=y_token_sf,
        y_fp4=y_fp4,
        y_fp4_sf=y_fp4_sf,
    )

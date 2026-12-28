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
    ep16_static=False,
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
        y_fp8, y_routed_sf, y_shared_sf, shared_sf_block_m = moe_input[:4]
        if y_fp8.dtype == torch.int8:
            extra_kwargs["y_fp4"] = y_fp8
            y_fp8 = moe_input[4] if len(moe_input) == 5 else None
    # DeepGEMM's shifted BF16 API; FP8/SF outputs remain optional so attention
    # and MoE keep their own quantization contracts, including MXFP8 swizzling.
    if ep16_static:
        from functools import partial

        kernel = partial(_ep16_dispatch, kernel)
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
    ep16_static=False,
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
    if (
        _is_sail
        and moe_input is not None
        and moe_input[0].dtype == torch.int8
        and (hidden != 5120 or sinkhorn_iters != 20)
    ):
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
        ep16_static=ep16_static,
    )


# The baseline still owns all arithmetic, including the two BF16 roundings.
# Enable only for an immutable, no-grad, eval-mode inference worker.
import os as _fn_os
import weakref as _fn_weakref

_FN_ENABLED = _fn_os.getenv("DG_EP16_MHC_STATIC_FN") == "1"
_FN_FROZEN = _fn_os.getenv("DG_EP16_MHC_FIXED_INFERENCE") == "1"
_FN_LIMIT = 77
_FN_POOL = {}


def _ep16_before_load():
    if not _FN_POOL:
        return
    if any(rec["captured"] for rec in _FN_POOL.values()):
        raise RuntimeError(
            "Cannot reload a captured fixed-weight MHC worker. Load in a fresh worker."
        )
    _FN_POOL.clear()


def _ep16_bind_owner(owner, *params):
    if not (_FN_ENABLED and _FN_FROZEN):
        return
    if _fn_os.getenv("DG_EP16_MHC_BIND_FROZEN") == "1":
        # Private fixed inference service. Only these two registered FN weights.
        names = ("hc_attn_fn", "hc_ffn_fn")
        if len(params) != 2 or params[0] is params[1]:
            raise RuntimeError("Invalid fixed MHC parameter binding")
        for name, fn in zip(names, params):
            if (
                not isinstance(fn, torch.nn.Parameter)
                or owner._parameters.get(name) is not fn
                or not fn.is_leaf
                or fn.grad is not None
                or fn.shape != (24, 20480)
                or fn.dtype != torch.float32
                or _FN_POOL.get(id(fn), {}).get("captured")
            ):
                raise RuntimeError("Unsafe fixed MHC parameter binding " + name)
        for fn in params:
            stamp = _ep16_fn_stamp(fn)
            fn.requires_grad_(False)
            if fn.requires_grad or _ep16_fn_stamp(fn) != stamp:
                raise RuntimeError("MHC freeze changed weight storage or version")
    for fn in params:
        if fn is None:
            continue
        old = _FN_POOL.get(id(fn))
        if old is not None:
            if old["captured"]:
                raise RuntimeError(
                    "Fixed-weight MHC cache refresh requires a fresh worker"
                )
            del _FN_POOL[id(fn)]
        fn._ep16_fn_owner = _fn_weakref.ref(owner)


def _ep16_fn_stamp(fn):
    # Inference tensors omit version counters. The worker must be explicitly
    # frozen and the load hooks must remain installed for the graph lifetime.
    version = None if fn.is_inference() else fn._version
    return (fn.data_ptr(), fn.device, fn.dtype, tuple(fn.shape), fn.stride(), version)


def _ep16_cached_ok(args):
    if not (
        _FN_ENABLED
        and _FN_FROZEN
        and _is_sail
        and not torch.is_grad_enabled()
        and _fn_os.getenv("DG_MHC_NUM_SPLITS") in (None, "27")
    ):
        return False
    x, fn = args["x"], args["fn"]
    owner = getattr(fn, "_ep16_fn_owner", lambda: None)()
    if (
        owner is None
        or owner.training
        or (fn.requires_grad and not torch.is_inference_mode_enabled())
        or x.shape != (256, 5120)
        or fn.shape != (24, 20480)
        or fn.dtype != torch.float32
        or not fn.is_contiguous()
        or x.device != fn.device
        or args["num_sinkhorn_iters"] != 20
        or args["shifted_prev_mix"] is None
        or args["rmsnorm_scale"] != 1.0
        or args["y_bf16"] is None
        or args["y_fp8"] is None
        or args.get("y_fp4") is not None
        or args["y_fp8"].dtype != torch.float8_e4m3fn
    ):
        return False
    if args["y_gemm_sf"] is not None:
        if args["y_gemm_sf"].shape != (2, 40, 32, 4):
            return False
    elif args["y_routed_sf"] is None or args["y_shared_sf"] is None:
        return False
    import deep_gemm

    return (
        getattr(getattr(deep_gemm, "_C", None), "supports_ep16_mhc_static_fn", False)
        and deep_gemm.get_num_sms() == 142
    )


def _ep16_compare_static(kernel, args, buf):
    ref = dict(args)
    outputs = (
        "new_residual",
        "new_prev_mix",
        "new_post_mix",
        "new_comb_res_mix",
        "y_bf16",
        "y_fp8",
        "y_gemm_sf",
        "y_routed_sf",
        "y_shared_sf",
    )
    fields = [key for key in outputs if args[key] is not None]
    for key in fields:
        if key == "y_shared_sf":
            # The shared buffer can stride over padded rows not in its shape.
            sf = args[key]
            block = args["shared_sf_block_m"]
            padded = (block + 127) // 128 * 128
            span = ((256 + block - 1) // block) * padded
            assert sf.stride(0) == 1 and sf.stride(1) >= span
            whole = torch.empty_strided(
                (span, 40), (1, span), dtype=sf.dtype, device=sf.device
            )
            ref[key] = whole[:256]
        else:
            ref[key] = torch.empty_like(args[key])
    kernel(**ref, ep16_fn_buffer=buf, ep16_reuse_fn=True)
    for key in fields:
        left, right = args[key], ref[key]
        if key == "y_shared_sf":
            idx = torch.arange(256, device=left.device)
            local = idx % block
            rows = (
                idx // block * padded
                + local // 128 * 128
                + (local % 32) * 4
                + local % 128 // 32
            )
            left = left.as_strided((span, 40), left.stride())[rows]
            right = whole[rows]
        if (
            left.dtype != right.dtype
            or left.shape != right.shape
            or not torch.equal(
                left.contiguous().view(torch.uint8),
                right.contiguous().view(torch.uint8),
            )
        ):
            raise RuntimeError(f"MHC prepared weight mismatch in {key}")


def _ep16_dispatch(kernel, **args):
    if not _ep16_cached_ok(args):
        return kernel(**args)
    fn = args["fn"]
    stamp = _ep16_fn_stamp(fn)
    rec = _FN_POOL.get(id(fn))
    cap = torch.cuda.is_current_stream_capturing()
    kind = "packed" if args["y_gemm_sf"] is not None else "route"
    if rec is not None and (
        rec["fn"] is not fn or rec["stamp"] != stamp or rec["kind"] != kind
    ):
        if rec["captured"]:
            raise RuntimeError(
                "Captured MHC weights changed. Rebuild the worker before replay."
            )
        del _FN_POOL[id(fn)]
        rec = None
    if rec is None and (cap or len(_FN_POOL) >= _FN_LIMIT):
        # Capture with no successful warmup must use the original kernel.
        return kernel(**args)
    if rec is None:
        buf = fn.new_empty((2, 24, 20480), dtype=torch.bfloat16)
        if buf.data_ptr() % 128:
            return kernel(**args)
        # First call writes the real outputs and the original TMA buffer.
        # Warm and compare static code using separate output storage only.
        kernel(**args, ep16_fn_buffer=buf, ep16_reuse_fn=False)
        _ep16_compare_static(kernel, args, buf)
        if _ep16_fn_stamp(fn) != stamp:
            raise RuntimeError("MHC weights changed during initialization")
        _FN_POOL[id(fn)] = dict(fn=fn, stamp=stamp, buf=buf, captured=False, kind=kind)
    if cap:
        rec["captured"] = True
    return kernel(**args, ep16_fn_buffer=rec["buf"], ep16_reuse_fn=True)

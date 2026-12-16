"""SAIL / PPU hyper-connection (mHC & MegaMHC) helpers for DeepSeek-V4.1."""

from __future__ import annotations

import functools
import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_sm, is_sail

logger = logging.getLogger(__name__)

_HC_WEIGHT_SHAPE = (24, 4 * 5120)
# PPU DeepGEMM's fixed dispatch cost dominates below 1k rows, the same
# crossover the legacy hc_pre gate uses.
_PPU_DEEPGEMM_MIN_ROWS = 1024


def supports_sail_decode_stats() -> bool:
    """Whether SAIL SM89 decode/verify side-stream fused stats & BF16x3 apply."""
    platform = get_platform()
    return platform.is_sail and platform.device_sm == 89


def sail_prenorm_supported() -> bool:
    """Whether PPU DeepGEMM TF32 hc_prenorm_gemm is supported (arch major 8)."""
    platform = get_platform()
    return platform.is_sail and platform.device_sm // 10 == 8


def _build_tf32_parts(layer) -> None:
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

    if not ENABLE_JIT_DEEPGEMM:
        return
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return
    if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
        return
    from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight

    layer._hc_attn_tf32_parts = split_tf32_hc_weight(layer.hc_attn_fn.data)
    layer._hc_ffn_tf32_parts = split_tf32_hc_weight(layer.hc_ffn_fn.data)


def refresh_sail_mhc_norm_weight_cache(layer) -> None:
    """Populate TF32 and SM89 BF16 split mHC weight caches for SAIL V4.1 layers."""
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if (
        not sail_prenorm_supported()
        or not layer.hc_pre_from_prev_sublayer
        or layer.hc_attn_fn.shape != _HC_WEIGHT_SHAPE
        or not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        or getattr(layer.config, "model_type", None) != "deepseek_v41"
        or is_batch_invariant_mode_enabled()
    ):
        return
    _build_tf32_parts(layer)
    if supports_sail_decode_stats():
        from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

        layer._hc_attn_bf16_parts = split_bf16_hc_weight(layer.hc_attn_fn.data)
        layer._hc_ffn_bf16_parts = split_bf16_hc_weight(layer.hc_ffn_fn.data)
    if layer._hc_attn_tf32_parts is not None or layer._hc_attn_bf16_parts is not None:
        layer._init_hyper_connections()


@functools.cache
def _get_sail_mhc_kernels():
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn,
        hc_mix_stats_sinkhorn_bf16x3,
        hc_mix_stats_sinkhorn_deepgemm,
    )

    return (
        hc_mix_stats_sinkhorn,
        hc_mix_stats_sinkhorn_bf16x3,
        hc_mix_stats_sinkhorn_deepgemm,
    )


@functools.cache
def _get_sail_mhc_runtime_checks():
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    return (
        is_batch_invariant_mode_enabled,
        is_in_prefill_graph_scope,
        ENABLE_JIT_DEEPGEMM,
    )


def _sail_decode_mix_stats(hc, x: torch.Tensor):
    hc_mix_stats_sinkhorn, hc_mix_stats_sinkhorn_bf16x3, _ = _get_sail_mhc_kernels()

    cfg = hc.cfg
    flat = x.flatten(1)
    if hc.bf16_parts is not None and 32 <= flat.shape[0] <= 256:
        return hc_mix_stats_sinkhorn_bf16x3(
            flat,
            hc.bf16_parts,
            hc.scale,
            hc.base,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
            decode_grid=True,
        )
    return hc_mix_stats_sinkhorn(
        flat,
        hc.fn,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.rms_eps,
        cfg.eps,
    )


def try_sail_mix_stats(hc, x: torch.Tensor, *, forward_mode=None):
    """Run SAIL-optimized mHC stats prediction when eligible, else return None."""
    is_batch_invariant_mode_enabled, is_in_prefill_graph_scope, _ = (
        _get_sail_mhc_runtime_checks()
    )

    if (
        not sail_prenorm_supported()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or is_batch_invariant_mode_enabled()
    ):
        return None

    if (
        forward_mode is not None
        and (forward_mode.is_decode() or forward_mode.is_target_verify())
        and supports_sail_decode_stats()
        and hc.cfg.pre_from_prev
        and x.shape[1:] == (4, 5120)
        and hc.fn.shape == _HC_WEIGHT_SHAPE
        and not is_in_prefill_graph_scope()
    ):
        return _sail_decode_mix_stats(hc, x)

    if (
        hc.tf32_parts is not None
        and x.shape[0] >= _PPU_DEEPGEMM_MIN_ROWS
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
    ):
        _, _, hc_mix_stats_sinkhorn_deepgemm = _get_sail_mhc_kernels()

        cfg = hc.cfg
        return hc_mix_stats_sinkhorn_deepgemm(
            x.flatten(1),
            hc.tf32_parts,
            hc.scale,
            hc.base,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
        )
    return None


@functools.cache
def sail_mega_mhc_kernel():
    """Return DeepGEMM's ``mega_mhc`` callable if exported, warning once if absent."""
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        kernel = None
    else:
        kernel = getattr(deep_gemm, "mega_mhc", None)
    if not callable(kernel):
        logger.warning(
            "MegaMHC requested on SAIL but DeepGEMM has no mega_mhc API; "
            "using the existing mHC path."
        )
        return None
    return kernel


def is_sail_mega_mhc_supported(hidden: int | None = None) -> bool:
    """Whether SAIL SM80+ can execute DeepGEMM's fused shifted MegaMHC boundary."""
    if not is_sail():
        return False
    if hidden is not None and hidden != 5120:
        return False
    is_batch_invariant_mode_enabled, _, enable_jit_deepgemm = (
        _get_sail_mhc_runtime_checks()
    )

    if not enable_jit_deepgemm:
        return False
    if get_device_sm() < 80:
        return False
    if is_batch_invariant_mode_enabled():
        return False
    return sail_mega_mhc_kernel() is not None


def can_use_sail_mega_mhc_prefill(forward_batch) -> bool:
    return (
        envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get()
        and forward_batch.forward_mode.is_extend_without_speculative()
        and is_sail_mega_mhc_supported()
    )


def can_use_sail_mega_mhc_decode(forward_batch) -> bool:
    mode = forward_batch.forward_mode
    return (
        envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.get()
        and (mode.is_decode() or mode.is_target_verify())
        and is_sail_mega_mhc_supported()
    )

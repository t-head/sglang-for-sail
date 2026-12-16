# SPDX-License-Identifier: Apache-2.0
"""SAIL platform defaults, capability probes, and argument validation for DeepSeek-V4.1."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_device_sm, is_sail

logger = logging.getLogger(__name__)


def dsv41_requires_int8_indexer() -> bool:
    """SAIL devices below SM89 (e.g. 810E / SM80) use the INT8 low-ratio indexer."""
    return is_sail() and get_device_sm() < 89


def use_dsv41_int8_indexer() -> bool:
    """Shared V4.1 indexer format selection for allocation and execution.

    SAIL below SM89 cannot use the V4.1 FP4 indexer, including when the legacy
    opt-in is explicitly set to zero. All low-ratio consumers share this
    decision so Q/K computation, cache layout and memory sizing agree.
    """
    if not is_sail():
        return False
    sm = get_device_sm()
    if sm >= 89 and envs.SGLANG_SAIL_DSV4_USE_INT8.get():
        raise ValueError(
            "The installed PPU DeepGEMM INT8 indexer supports 810E only; "
            "890 requires the default packed MXFP4 indexer"
        )
    return sm < 89


def is_sail_flashmla_mega_supported() -> bool:
    """SAIL FlashMLA MegaAttention with per-token FP32 output scales requires SM89."""
    return is_sail() and get_platform().device_sm == 89


@functools.lru_cache(maxsize=1)
def is_sail_q8kv8_sparse_prefill_supported() -> bool:
    """SAIL Q8KV8 sparse prefill requires compute capability 8.9 or newer."""
    if not get_platform().is_sail:
        return False
    major, minor = torch.cuda.get_device_capability()
    return (major, minor) >= (8, 9)


def require_sail_q8kv8_flashmla_interface() -> None:
    """Fail at startup when the SAIL Q8KV8 path needs an API flash_mla lacks."""
    try:
        import flash_mla
    except ImportError:
        available = False
    else:
        available = hasattr(flash_mla, "flash_mla_sparse_quantized_fwd")
    assert available, (
        "DeepSeek-V4 flashmla_sparse_q8 prefill on SAIL requires a flash_mla "
        "build that exports flash_mla_sparse_quantized_fwd."
    )


def is_sail_sparse_prefill_cp_supported(cfg: Any) -> bool:
    """Whether SAIL interleave CP prefill supports FlashMLA sparse prefill."""
    if not is_sail():
        return False
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
        use_dsv4_q8kv8_sparse_prefill,
    )

    return (
        cfg.enable_prefill_cp
        and cfg.cp_strategy == "interleave"
        and cfg.dp_size == 1
        and cfg.tp_size > 1
        and cfg.moe_a2a_backend in ("none", "deepep", "megamoe", "mori")
        and not use_dsv4_q8kv8_sparse_prefill(cfg.dsv4_prefill_backend)
    )


def validate_sail_deepseek_v4_cp_tp_size(tp_size: int) -> None:
    """Allow cross-machine CP (tp_size > 8) on SAIL with an explicit warning."""
    if tp_size > 8:
        logger.warning(
            f"Context parallel with tp_size={tp_size} (> 8) bypasses "
            "the legacy CP size limit on SAIL. Verify the actual topology "
            "and cross-machine precision before deployment."
        )


def validate_sail_deepseek_v41_features(cfg: Any) -> None:
    """Validate SAIL-specific DeepSeek-V4.1 indexer settings."""
    if dsv41_requires_int8_indexer():
        if cfg.enable_deepseek_v4_fp4_indexer:
            raise ValueError(
                "DeepSeek-V4.1 on SAIL below SM89 requires the INT8 indexer; "
                "remove --enable-deepseek-v4-fp4-indexer."
            )
        logger.info("DeepSeek-V4.1 on SAIL below SM89: using INT8 low-ratio indexer")


@functools.lru_cache(maxsize=1)
def supports_sail_tf32_hc_prenorm() -> bool:
    """Whether SAIL DeepGEMM exposes tf32_hc_prenorm_gemm on this SM8x board."""
    platform = get_platform()
    if not platform.is_sail or platform.device_sm // 10 != 8:
        return False
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None))


def configure_sail_dsv4_defaults() -> None:
    """Apply SAIL defaults for shared mHC runtime switches."""
    # Keep DeepGEMM TF32 HC prenorm enabled when the vendor library exposes it.
    if (
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        and not supports_sail_tf32_hc_prenorm()
    ):
        if envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.is_set():
            logger.warning(
                "SGLANG_OPT_DEEPGEMM_HC_PRENORM is not supported by this SAIL "
                "DeepGEMM build; disabling it."
            )
        envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.set(False)
    if envs.SGLANG_OPT_USE_FLASHINFER_MHC.get():
        if envs.SGLANG_OPT_USE_FLASHINFER_MHC.is_set():
            logger.warning(
                "SGLANG_OPT_USE_FLASHINFER_MHC is not supported on SAIL; disabling it."
            )
        envs.SGLANG_OPT_USE_FLASHINFER_MHC.set(False)


def configure_sail_dsv4_model_defaults() -> None:
    """Apply DeepSeek-V4 / V4.1 model-scoped SAIL defaults without affecting other models."""
    # Disable DeepSeek-V4 topk_v2 on SAIL by default; callers can still opt in.
    # Use set_default so is_set() remains False when the user did not pass the env var.
    envs.SGLANG_OPT_USE_TOPK_V2.set_default(False)

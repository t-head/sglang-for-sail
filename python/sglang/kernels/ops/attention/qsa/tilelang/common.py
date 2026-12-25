"""Shared constants and PPU1.5 TileLang target detection for QSA kernels."""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch

_SMEM_ALIGN = 128
MAX_SMEM_BYTES = 256 * 1024  # PPU1.5 (ZW-M890P) shared memory per CTA
# Side-mask packing in prepare_kernel.py reserves 4 non-sign bits of each
# int32 entry for a local query ID (supporting block_q <= 16), leaving 27 bits
# for physical KV slot indices.
_SIDE_MASK_QUERY_BITS = 4
MAX_SLOTS = 1 << (31 - _SIDE_MASK_QUERY_BITS)
MAX_Q_PER_KV = 32
# Bounds prepare union_list + bucket tables within MAX_SMEM_BYTES for all
# heuristic launch configs (block_q <= 10, num_union_buckets <= 4096).
MAX_TOPK = 4096
_PPU_EMITTER_MODULE = "tilelang.ppu.intrinsics.macro.mma_macro_generator"
_REQUIRED_LAYOUT_ATTRS = (
    "Fragment",
    "make_swizzled_layout",
    "make_half_bank_swizzled_layout",
    "make_quarter_bank_swizzled_layout",
)
_REQUIRED_PASS_CONFIG_KEYS = (
    "TL_DISABLE_THREAD_STORAGE_SYNC",
    "TL_ENABLE_FAST_MATH",
    "TL_DISABLE_DATA_RACE_CHECK",
    "TL_DISABLE_LDMAT_SWZL",
    "TL_DISABLE_SAFE_MEMORY_ACCESS",
)


class TileLangQSACompileError(RuntimeError):
    """Raised when TileLang QSA fails input validation or compilation before GPU launch."""


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


@lru_cache(maxsize=1)
def _get_ppu_backend():
    """Detect the PPU TileLang backend lazily on first use."""
    from tilelang import tvm

    try:
        native = importlib.import_module(_PPU_EMITTER_MODULE)
    except ModuleNotFoundError as error:
        if error.name not in (
            "tilelang.ppu",
            "tilelang.ppu.intrinsics",
            "tilelang.ppu.intrinsics.macro",
            _PPU_EMITTER_MODULE,
        ):
            raise
        native = None

    if (
        native is not None
        and tvm.get_global_func("device_api.ppu", allow_missing=True) is not None
        and torch.cuda.is_available()
    ):
        device = tvm.device(19, torch.cuda.current_device())
        if device.exist:
            hgcc = importlib.import_module("tilelang.contrib.hgcc")
            version = {"8.0": "1.0", "8.9": "1.5"}.get(
                device.compute_version, device.compute_version
            )
            target = {"kind": "ppu", "arch": hgcc.get_target_arch(version)}
            return target, native.PPUTensorCoreIntrinEmitter

    return {"kind": "cuda", "arch": "sm_89"}, None


def _check_tilelang_qsa_api_compat() -> None:
    """Verify the installed TileLang exposes all layout/pass symbols required by QSA kernels."""
    tilelang = importlib.import_module("tilelang")
    importlib.import_module("tilelang.language")
    layout = importlib.import_module("tilelang.layout")
    missing_layouts = [
        attr for attr in _REQUIRED_LAYOUT_ATTRS if not hasattr(layout, attr)
    ]
    if missing_layouts:
        raise ImportError(
            "Installed tilelang.layout is missing required QSA symbols: "
            + ", ".join(missing_layouts)
        )
    pass_config_key = getattr(tilelang, "PassConfigKey", None)
    if pass_config_key is None:
        raise AttributeError("Installed tilelang is missing PassConfigKey")
    missing_keys = [
        key for key in _REQUIRED_PASS_CONFIG_KEYS if not hasattr(pass_config_key, key)
    ]
    if missing_keys:
        raise AttributeError(
            "Installed tilelang.PassConfigKey is missing required QSA keys: "
            + ", ".join(missing_keys)
        )


def is_available() -> bool:
    """Whether this process can compile and run PPU1.5 TileLang QSA kernels."""
    try:
        target, emitter = _get_ppu_backend()
        if (
            emitter is None
            or target.get("kind") != "ppu"
            or target.get("arch") != "ppu_15"
        ):
            return False
        _check_tilelang_qsa_api_compat()
    except Exception:
        return False
    return True

"""Shared constants and PPU1.5 TileLang target detection for QSA kernels."""

from __future__ import annotations

import importlib
from functools import lru_cache

import torch

_SMEM_ALIGN = 128
MAX_SMEM_BYTES = 256 * 1024  # PPU1.5 (ZW-M890P) shared memory per CTA
MAX_SLOTS = 1 << (31 - 4)
MAX_Q_PER_KV = 32
# Bounds prepare union_list + bucket tables within MAX_SMEM_BYTES for all
# heuristic launch configs (block_q <= 10, num_union_buckets <= 4096).
MAX_TOPK = 4096
_PPU_EMITTER_MODULE = "tilelang.ppu.intrinsics.macro.mma_macro_generator"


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


def is_available() -> bool:
    """Whether this process can compile and run PPU1.5 TileLang QSA kernels."""
    try:
        target, emitter = _get_ppu_backend()
    except Exception:
        return False
    return (
        emitter is not None
        and target.get("kind") == "ppu"
        and target.get("arch") == "ppu_15"
    )

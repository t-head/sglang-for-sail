"""SinianOps (``sinian_ops``) — Standalone Operator Library for PPU SM89+.

Framework-agnostic GPU/PPU operator package (zero ``sglang.srt`` imports),
structured after FlashInfer:
  - ``sinian_ops.jit``: Shared JIT CUDA compilation & PPU header discovery.
  - ``sinian_ops.csrc``: Bundled CUDA kernel sources grouped by operator family.
  - ``sinian_ops.gemm``: Dense GEMM operators (12-bit PRMT-LUT8 BF16).
  - ``sinian_ops.moe``: MoE operators (12-bit PRMT-LUT8 BF16 gated-SiLU).
"""

from . import gemm, jit, moe
from .gemm import (
    DEFAULT_MAX_ABS_DROP_ERR,
    DEFAULT_MAX_REL_L2_ERR,
    PackedBF16_12Bit,
    gemm_bf16_w12bit,
    max_dense_batch,
    pack_dense,
    supports_dense_shape,
    unpack_dense,
    verify_12bit_accuracy,
)
from .jit import is_ppu_headers_available
from .moe import (
    MAX_12BIT_MOE_TOKENS,
    PackedMoeBF16_12Bit,
    moe_bf16_w12bit,
    pack_moe,
    supports_moe_shape,
    unpack_moe,
)
from .version import __version__

__all__ = [
    "__version__",
    "gemm",
    "jit",
    "moe",
    "DEFAULT_MAX_ABS_DROP_ERR",
    "DEFAULT_MAX_REL_L2_ERR",
    "MAX_12BIT_MOE_TOKENS",
    "PackedBF16_12Bit",
    "PackedMoeBF16_12Bit",
    "gemm_bf16_w12bit",
    "is_ppu_headers_available",
    "max_dense_batch",
    "moe_bf16_w12bit",
    "pack_dense",
    "pack_moe",
    "supports_dense_shape",
    "supports_moe_shape",
    "unpack_dense",
    "unpack_moe",
    "verify_12bit_accuracy",
]

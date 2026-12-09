"""SinianOps GEMM operators (``sinian_ops.gemm``)."""

from .bf16_12bit import (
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

__all__ = [
    "DEFAULT_MAX_ABS_DROP_ERR",
    "DEFAULT_MAX_REL_L2_ERR",
    "PackedBF16_12Bit",
    "gemm_bf16_w12bit",
    "max_dense_batch",
    "pack_dense",
    "supports_dense_shape",
    "unpack_dense",
    "verify_12bit_accuracy",
]

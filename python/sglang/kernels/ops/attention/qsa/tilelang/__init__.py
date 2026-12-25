"""PPU1.5 TileLang multi-query sparse QSA operator package."""

__all__ = [
    "SparseQSAAttentionConfigs",
    "check_tilelang_qsa_support",
    "get_optimal_configs",
    "get_prepare_configs",
    "is_available",
    "prepare_indices",
    "resolve_tilelang_qsa_configs",
    "sparse_qsa_attention",
    "sparse_qsa_tilelang",
    "split_buffer_shapes",
    "split_buffers",
]


def __getattr__(name: str):
    if name == "is_available":
        from sglang.kernels.ops.attention.qsa.tilelang.common import is_available

        return is_available
    if name in {
        "SparseQSAAttentionConfigs",
        "get_optimal_configs",
        "get_prepare_configs",
    }:
        from sglang.kernels.ops.attention.qsa.tilelang import heuristics

        return getattr(heuristics, name)
    if name == "prepare_indices":
        from sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel import (
            prepare_indices,
        )

        return prepare_indices
    if name == "sparse_qsa_attention":
        from sglang.kernels.ops.attention.qsa.tilelang import attention_kernel

        return attention_kernel.sparse_qsa_attention
    if name in {
        "check_tilelang_qsa_support",
        "resolve_tilelang_qsa_configs",
        "sparse_qsa_tilelang",
        "split_buffer_shapes",
        "split_buffers",
    }:
        from sglang.kernels.ops.attention.qsa.tilelang import op

        return getattr(op, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

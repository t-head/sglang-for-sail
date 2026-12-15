"""PPU1.5 TileLang multi-query sparse QSA operator package."""

__all__ = [
    "SparseQSAAttentionConfigs",
    "SplitWorkspace",
    "check_tilelang_qsa_support",
    "clear_split_workspaces",
    "get_optimal_configs",
    "get_prepare_configs",
    "get_split_workspace",
    "is_available",
    "prepare_indices",
    "sparse_qsa_attention",
    "sparse_qsa_tilelang",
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
        from sglang.kernels.ops.attention.qsa.tilelang.prepare_indices import (
            prepare_indices,
        )

        return prepare_indices
    if name == "sparse_qsa_attention":
        from sglang.kernels.ops.attention.qsa.tilelang import attention_kernel

        return attention_kernel.sparse_qsa_attention
    if name in {
        "SplitWorkspace",
        "check_tilelang_qsa_support",
        "clear_split_workspaces",
        "get_split_workspace",
        "sparse_qsa_tilelang",
        "split_buffers",
    }:
        from sglang.kernels.ops.attention.qsa.tilelang import op

        return getattr(op, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

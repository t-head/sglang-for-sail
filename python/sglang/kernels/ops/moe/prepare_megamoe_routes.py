"""Fused padding mask, ID widening, and weight scaling for MegaMoE routes.

``dsv4.mask_topk_ids_to_int64`` remains the smaller PPU top-k postprocess op:
it only masks and widens contiguous int32 IDs with ``topk <= 32`` after TopK
already scaled the weights. MegaMoE route preparation has a wider contract:
it accepts int32 or int64 IDs, scales FP32 weights by ``routed_scaling_factor``,
supports arbitrary top-k widths and optional preallocated outputs, and is
replayed inside CUDA graphs. Keep both ops so TopK keeps its narrow fast path
while MegaMoE owns its route contract; ``bench_megamoe_routes_ppu.py`` compares
them on the dispatched shapes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_prepare_megamoe_routes_module(
    id_dtype: torch.dtype, bound_dtype: torch.dtype
) -> Module:
    if id_dtype not in (torch.int32, torch.int64):
        raise ValueError("MegaMoE routing IDs must be int32 or int64")
    if bound_dtype not in (torch.int32, torch.int64):
        raise ValueError("MegaMoE non-padded row count must be int32 or int64")
    args = make_cpp_args(id_dtype, bound_dtype)
    return load_jit(
        "prepare_megamoe_routes",
        *args,
        cuda_files=["moe/prepare_megamoe_routes.cuh"],
        cuda_wrappers=[("run", f"prepare_megamoe_routes<{args}>")],
    )


def prepare_megamoe_routes(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_token_non_padded: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    out_ids: torch.Tensor | None = None,
    out_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask padded IDs, widen them, and scale weights without modifying inputs."""
    if out_ids is None:
        out_ids = topk_ids.new_empty(topk_ids.shape, dtype=torch.int64)
    if out_weights is None:
        out_weights = topk_weights.new_empty(topk_weights.shape, dtype=torch.float32)
    module = _jit_prepare_megamoe_routes_module(
        topk_ids.dtype,
        num_token_non_padded.dtype if num_token_non_padded is not None else torch.int32,
    )
    module.run(
        topk_ids,
        topk_weights,
        num_token_non_padded,
        routed_scaling_factor,
        out_ids,
        out_weights,
    )
    return out_ids, out_weights

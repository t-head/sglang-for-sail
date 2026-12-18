# SPDX-License-Identifier: Apache-2.0
"""M890P sparse prefill with sixteen-row groups bounded by request."""

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.step5.decode_ppu import STEP5_PPU_NATIVE_CUDA_FLAGS

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_step5_prefill_native_module(heads: int) -> "Module":
    """Compile the native build for one query-head layout.

    ``heads`` is a compile-time constant there (the group CTA shape and the MMA
    tiling depend on it), so the eight- and sixteen-head layouts are separate
    builds and the marker keeps their cache entries apart.
    """
    return load_jit(
        "step5_sparse_prefill_native",
        str(heads),
        cuda_files=["step5_dsa/sparse_prefill_890p.cuh"],
        cuda_wrappers=[("run", "sglang::step5_prefill::run")],
        extra_cuda_cflags=[
            *STEP5_PPU_NATIVE_CUDA_FLAGS,
            f"-DSTEP5_PREFILL_HEADS={heads}",
        ],
    )


@functools.cache
def _prefill_native_available(heads: int) -> bool:
    """Whether the native build compiles on this machine for this head layout.

    The tuning flags are backend-private, so a compiler that does not know them
    rejects the whole translation unit; report that as "not available" and let
    the caller keep the Triton path instead of failing the forward.
    """
    try:
        _jit_step5_prefill_native_module(heads)
    except Exception:
        return False
    return True


def try_prefill(
    q, k, v, packed, counts, lengths, out, scale, scratch, key, request_lengths
):
    rows, heads, _ = q.shape
    if (
        heads not in (8, 16)
        or request_lengths is None
        or torch.cuda.is_current_stream_capturing()
        or not _prefill_native_available(heads)
    ):
        return False
    if key not in scratch:
        starts, ends = [], []
        offset = 0
        for length in request_lengths:
            for start in range(offset, offset + length, 16):
                starts.append(start)
                ends.append(min(start + 16, offset + length))
            offset += length
        if offset != rows or not starts:
            return False
        bounds = torch.tensor([starts, ends], dtype=torch.int32, device=q.device)
        scratch[key] = (
            bounds,
            torch.empty_like(packed, dtype=torch.int32),
            torch.empty_like(packed, dtype=torch.int32),
            q.new_empty((len(starts), 16), dtype=torch.int32),
            q.new_empty((rows, heads), dtype=torch.float32),
        )
    bounds, physical, limits, tiles, lse = scratch[key]
    _jit_step5_prefill_native_module(heads).run(
        q,
        k,
        v,
        packed,
        counts,
        lengths - 1,
        bounds[0],
        bounds[1],
        physical,
        limits,
        tiles,
        out,
        lse,
        float(scale),
    )
    return True

# SPDX-License-Identifier: Apache-2.0
"""M890P split-KV sparse attention over Step5 packed regions."""

import functools
from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.step5 import is_ppu_device

if TYPE_CHECKING:
    from tvm_ffi.module import Module

STEP5_PPU_NATIVE_CUDA_FLAGS = [
    "-lineinfo",
    "-mllvm",
    "-ppu-max-vreg-count=256",
    "-mllvm",
    "-ppu-sink-matrix-addr=true",
    "-mllvm",
    "-ppu-max-alloca-byte-size=320",
    "-mllvm",
    "-ppu-sink-async-addr=true",
    "-mllvm",
    "-ppu-sink-load-addr=true",
    "-mllvm",
    "-ppu-sink-store-addr=true",
    "-mllvm",
    "-ppu-alloca-half-ldst-simplify=true",
    "-mllvm",
    "-ppu-force-warpage=true",
    "-mllvm",
    "-ppu-force-vregrr=true",
]


@cache_once
def _jit_step5_decode_native_module() -> "Module":
    return load_jit(
        "step5_sparse_decode_native",
        cuda_files=["step5_dsa/sparse_decode_890p.cuh"],
        cuda_wrappers=[
            ("run", "sglang::step5_decode::run"),
            ("split_capacity", "sglang::step5_decode::split_capacity"),
        ],
        extra_cuda_cflags=STEP5_PPU_NATIVE_CUDA_FLAGS,
    )


@functools.cache
def _decode_native_available() -> bool:
    """Whether the native decode builds on this machine.

    The tuning flags are backend-private, so a compiler that does not know them
    rejects the whole translation unit; report that as "not available" and let
    the caller keep the Triton decode instead of failing the forward.
    """
    try:
        _jit_step5_decode_native_module()
    except Exception:
        return False
    return True


def allocate_step5_decode_native_partial(rows: int, heads: int, dim: int, device):
    """Allocate the split scratch the native decode merges on device, or Nones.

    The kernel only reads the block when it actually splits, and refuses a row
    count at or above its direct threshold with an empty tensor of the same
    rank, so the leading extent follows the split capacity rather than ``rows``.
    """
    if (
        heads not in (8, 16)
        or dim != 192
        or not is_ppu_device(device, min_capability=(8, 9))
    ):
        return None, None
    if not _decode_native_available():
        return None, None
    capacity = _jit_step5_decode_native_module().split_capacity(rows)
    scratch_rows = rows if capacity > 1 else 0
    return (
        torch.empty(
            (scratch_rows, heads, capacity, dim), device=device, dtype=torch.float32
        ),
        torch.empty(
            (scratch_rows, heads, capacity), device=device, dtype=torch.float32
        ),
    )


def try_decode(q, k, v, packed, counts, lengths, out, scale, scratch, key):
    rows, heads, dim = q.shape
    if key not in scratch:
        partial, stats = allocate_step5_decode_native_partial(
            rows, heads, dim, q.device
        )
        scratch[key] = (
            partial,
            stats,
            torch.full((1,), rows, dtype=torch.int32, device=q.device),
            q.new_empty((rows, heads), dtype=torch.float32),
        )
    partial, stats, valid, lse = scratch[key]
    if partial is None:
        return False
    _jit_step5_decode_native_module().run(
        q, k, v, packed, counts, lengths, valid, partial, stats, out, lse, float(scale)
    )
    return True

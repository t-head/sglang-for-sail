# SPDX-License-Identifier: Apache-2.0
"""Stateless JIT loaders for Sail/PPU lock-free symmetric IPC collectives."""

from typing import Dict, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

MIN_WORLD_SIZE = 2
MAX_WORLD_SIZE = 16
MAX_SHARD_BYTES = 256 * 1024  # 256 KiB per-rank shard cap for AllGather / ReduceScatter
MAX_ALLREDUCE_BYTES = 128 * 1024  # 128 KiB crossover measured on ZW-M890P vs PCCL
DEFAULT_TILES = 32
# Must match kFlagRegionBytes / kEpochRegionBytes / kEpochSlotStrideBytes /
# kPayloadRegionOffsetBytes in csrc/distributed/sail_ipc_collectives.cuh.
FLAG_REGION_BYTES = 65536
EPOCH_REGION_BYTES = 65536
FLAG_SLOT_STRIDE_BYTES = 128
FLAG_AND_EPOCH_PREFIX_BYTES = FLAG_REGION_BYTES + EPOCH_REGION_BYTES
PRELOAD_THREADS: Tuple[int, ...] = (128, 256)

REDUCE_DTYPE_TO_TAG: Dict[torch.dtype, int] = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def is_supported_world_size(world_size: int) -> bool:
    return MIN_WORLD_SIZE <= world_size <= MAX_WORLD_SIZE


def select_threads(shard_bytes: int) -> int:
    """Select block thread count for a fixed-tile workspace from shard byte size."""
    return 256 if shard_bytes >= 32768 else 128


@cache_once
def load_sail_ipc_allgather(
    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
):
    if not is_supported_world_size(world_size):
        raise ValueError(
            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
        )
    if (
        tiles not in (16, 32, 64)
        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
    ):
        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
    if threads not in (128, 256, 512):
        raise ValueError(f"Unsupported threads={threads}")
    return load_jit(
        "sail_ipc_allgather",
        str(world_size),
        str(tiles),
        str(threads),
        cuda_files=["distributed/sail_ipc_collectives.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sail_ipc::SailIpcAllGather<{world_size}, {tiles}, {threads}>::run",
            )
        ],
    )


@cache_once
def load_sail_ipc_reduce_scatter(
    world_size: int,
    dtype_tag: int = 0,
    tiles: int = DEFAULT_TILES,
    threads: int = 128,
):
    if not is_supported_world_size(world_size):
        raise ValueError(
            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
        )
    if dtype_tag not in (0, 1, 2):
        raise ValueError(f"Unsupported dtype_tag={dtype_tag}")
    if (
        tiles not in (16, 32, 64)
        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
    ):
        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
    if threads not in (128, 256, 512):
        raise ValueError(f"Unsupported threads={threads}")
    return load_jit(
        "sail_ipc_reduce_scatter",
        str(world_size),
        str(dtype_tag),
        str(tiles),
        str(threads),
        cuda_files=["distributed/sail_ipc_collectives.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sail_ipc::SailIpcReduceScatter<{world_size}, {dtype_tag}, {tiles}, {threads}, {FLAG_SLOT_STRIDE_BYTES}>::run",
            )
        ],
    )


@cache_once
def load_sail_ipc_allreduce(
    world_size: int,
    dtype_tag: int = 0,
    tiles: int = DEFAULT_TILES,
    threads: int = 128,
):
    if not is_supported_world_size(world_size):
        raise ValueError(
            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
        )
    if dtype_tag not in (0, 1, 2):
        raise ValueError(f"Unsupported dtype_tag={dtype_tag}")
    if (
        tiles not in (16, 32, 64)
        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
    ):
        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
    if threads not in (128, 256, 512):
        raise ValueError(f"Unsupported threads={threads}")
    return load_jit(
        "sail_ipc_allreduce",
        str(world_size),
        str(dtype_tag),
        str(tiles),
        str(threads),
        cuda_files=["distributed/sail_ipc_collectives.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sail_ipc::SailIpcAllReduce<{world_size}, {dtype_tag}, {tiles}, {threads}, {FLAG_SLOT_STRIDE_BYTES}>::run",
            )
        ],
    )

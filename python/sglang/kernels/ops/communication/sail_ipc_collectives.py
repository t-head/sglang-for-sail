# SPDX-License-Identifier: Apache-2.0
"""JIT loaders and symmetric IPC workspace for Sail/PPU low-latency collectives."""

import ctypes
import socket
import warnings
from functools import lru_cache
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import load_jit

MIN_WORLD_SIZE = 2
MAX_WORLD_SIZE = 16
MAX_SHARD_BYTES = 256 * 1024  # 256 KiB per-rank shard cap for AllGather / ReduceScatter
MAX_ALLREDUCE_BYTES = 128 * 1024  # 128 KiB crossover measured on ZW-M890P vs PCCL
DEFAULT_TILES = 32
FLAG_AND_EPOCH_PREFIX_BYTES = 131072  # 64 KiB flags + 64 KiB epoch counters
PRELOAD_THREADS: Tuple[int, ...] = (128, 256)

REDUCE_DTYPE_TO_TAG: Dict[torch.dtype, int] = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def is_supported_world_size(world_size: int) -> bool:
    return MIN_WORLD_SIZE <= world_size <= MAX_WORLD_SIZE


@lru_cache(maxsize=None)
def load_sail_ipc_allgather(
    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
):
    if not is_supported_world_size(world_size):
        raise ValueError(
            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
        )
    if tiles not in (16, 32, 64) or tiles * world_size * 128 > 65536:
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


@lru_cache(maxsize=None)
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
    if tiles not in (16, 32, 64) or tiles * world_size * 128 > 65536:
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
                f"sglang::sail_ipc::SailIpcReduceScatter<{world_size}, {dtype_tag}, {tiles}, {threads}, 128>::run",
            )
        ],
    )


@lru_cache(maxsize=None)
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
    if tiles not in (16, 32, 64) or tiles * world_size * 128 > 65536:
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
                f"sglang::sail_ipc::SailIpcAllReduce<{world_size}, {dtype_tag}, {tiles}, {threads}, 128>::run",
            )
        ],
    )


def select_threads(shard_bytes: int) -> int:
    """Select block thread count for a fixed-tile workspace from shard byte size."""
    return 256 if shard_bytes >= 32768 else 128


class SailIpcWorkspace:
    """Symmetric double-buffered IPC workspace for one (kind, group, device, stream).

    Uses a fixed tile count and fixed per-slot stride so all tiles advance in
    lockstep across epochs and Slot 0 / Slot 1 remain strictly disjoint across
    mixed message sizes and dtypes. All allocation and peer IPC handle checks
    complete symmetrically across ranks so a failure on one rank never deadlocks
    peers.
    """

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        max_shard_bytes: int = MAX_SHARD_BYTES,
        tiles: int = DEFAULT_TILES,
        device: Optional[torch.device] = None,
        preload_fn: Optional[Callable[[], None]] = None,
    ):
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        # Initialize teardown state first so __del__ never sees missing attributes
        # if validation below raises.
        self.closed = True
        self.pointer = None
        self.raw_ptrs: List[int] = []

        self.group = cpu_group
        self.world_size = dist.get_world_size(cpu_group)
        self.rank = dist.get_rank(cpu_group)
        if not is_supported_world_size(self.world_size):
            raise ValueError(
                f"SailIpcWorkspace requires world_size in {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE}, "
                f"got {self.world_size}"
            )
        if tiles not in (16, 32, 64) or tiles * self.world_size * 128 > 65536:
            raise ValueError(f"Unsupported tiles={tiles} for world_size={self.world_size}")
        if max_shard_bytes <= 0 or max_shard_bytes % 16 != 0:
            raise ValueError(f"max_shard_bytes must be a positive multiple of 16, got {max_shard_bytes}")

        self.max_shard_bytes = max_shard_bytes
        self.tiles = tiles
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self.lib = CudaRTLibrary()

        # Fixed per-slot stride: world_size * max_shard_bytes (dtype- and shape-agnostic)
        self.slot_stride_bytes = self.world_size * max_shard_bytes
        self.workspace_bytes = FLAG_AND_EPOCH_PREFIX_BYTES + 2 * self.slot_stride_bytes

        with torch.cuda.device(self.device):
            local_err: Optional[str] = None
            handle = None
            try:
                if preload_fn is not None:
                    preload_fn()
                self.pointer = self.lib.cudaMalloc(self.workspace_bytes)
                self.lib.cudaMemset(self.pointer, 0, self.workspace_bytes)
                handle = self.lib.cudaIpcGetMemHandle(self.pointer)
            except Exception as exc:
                local_err = str(exc)

            peer_info = [None] * self.world_size
            dist.all_gather_object(
                peer_info,
                (local_err, socket.gethostname(), handle),
                group=cpu_group,
            )

            # Reject allocation failures or multi-node groups symmetrically on every rank.
            alloc_errors = [err for err, _, _ in peer_info if err is not None]
            hosts = {host for _, host, _ in peer_info}
            if alloc_errors or len(hosts) != 1:
                if self.pointer is not None:
                    self.lib.cudaFree(self.pointer)
                    self.pointer = None
                if alloc_errors:
                    raise RuntimeError(
                        f"SailIpcWorkspace allocation failed on peer: {alloc_errors[0]}"
                    )
                raise RuntimeError(
                    "SailIpcWorkspace requires all ranks to reside on the same node"
                )

            # Open peer IPC handles with symmetric error consensus so one rank
            # failing never leaves peers stuck at a barrier.
            opened_peer_ptrs: List[int] = []
            open_err: Optional[str] = None
            raw_ptrs: List[int] = []
            try:
                for i, (_, _, h) in enumerate(peer_info):
                    if i == self.rank:
                        raw_ptrs.append(self.pointer.value)
                    else:
                        ptr_val = self.lib.cudaIpcOpenMemHandle(h).value
                        opened_peer_ptrs.append(ptr_val)
                        raw_ptrs.append(ptr_val)
            except Exception as exc:
                open_err = str(exc)

            open_errors = [None] * self.world_size
            dist.all_gather_object(open_errors, open_err, group=cpu_group)
            first_open_err = next((e for e in open_errors if e is not None), None)
            if first_open_err is not None:
                self._close_peer_ptrs(opened_peer_ptrs)
                dist.barrier(group=cpu_group)
                self.lib.cudaFree(self.pointer)
                self.pointer = None
                raise RuntimeError(
                    f"SailIpcWorkspace failed to open peer IPC handle: {first_open_err}"
                )

            self.raw_ptrs = raw_ptrs
            self.peers = torch.tensor(
                self.raw_ptrs, dtype=torch.int64, device=self.device
            )
        dist.barrier(group=cpu_group)
        self.closed = False

    def _close_peer_ptrs(self, ptrs: List[int]) -> None:
        close_fn = self.lib.lib.cudaIpcCloseMemHandle
        close_fn.restype = ctypes.c_int
        close_fn.argtypes = [ctypes.c_void_p]
        for ptr in ptrs:
            self.lib.CUDART_CHECK(close_fn(ctypes.c_void_p(ptr)))

    def all_gather(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        threads = select_threads(input_.nbytes)
        mod = load_sail_ipc_allgather(self.world_size, self.tiles, threads)
        mod.run(input_, output, self.peers, self.rank, self.slot_stride_bytes)

    def reduce_scatter(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        dtype_tag = REDUCE_DTYPE_TO_TAG[output.dtype]
        threads = select_threads(output.nbytes)
        mod = load_sail_ipc_reduce_scatter(
            self.world_size, dtype_tag, self.tiles, threads
        )
        mod.run(input_, output, self.peers, self.rank, self.slot_stride_bytes)

    def all_reduce(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        dtype_tag = REDUCE_DTYPE_TO_TAG[input_.dtype]
        threads = select_threads(input_.nbytes)
        mod = load_sail_ipc_allreduce(self.world_size, dtype_tag, self.tiles, threads)
        mod.run(input_, output, self.peers, self.rank, self.slot_stride_bytes)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            peer_ptrs = [p for i, p in enumerate(self.raw_ptrs) if i != self.rank]
            try:
                self._close_peer_ptrs(peer_ptrs)
            finally:
                dist.barrier(group=self.group)
                if self.pointer is not None:
                    self.lib.cudaFree(self.pointer)
                    self.pointer = None

    def __del__(self):
        # Never call collective barriers inside GC; explicit close() handles teardown.
        if not self.closed:
            warnings.warn(
                "SailIpcWorkspace was garbage collected without being explicitly closed. "
                "This can leak CUDA memory and IPC handles.",
                ResourceWarning,
                stacklevel=2,
            )

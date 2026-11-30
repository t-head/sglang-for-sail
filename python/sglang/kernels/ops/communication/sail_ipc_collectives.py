# SPDX-License-Identifier: Apache-2.0
"""JIT loaders and symmetric IPC workspace for Sail/PPU low-latency collectives."""

import ctypes
import socket
from functools import lru_cache
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import load_jit

SUPPORTED_WORLD_SIZES = (4, 8)
MAX_LOCAL_ROWS = 16
MAX_ALLREDUCE_ROWS = 32
MAX_ALLREDUCE_BYTES = 128 * 1024  # 128 KiB crossover measured on ZW-M890P vs PCCL
DEFAULT_TILES = 32
FLAG_AND_EPOCH_PREFIX_BYTES = 131072  # 64 KiB flags + 64 KiB epoch counters
PRELOAD_THREADS: Tuple[int, ...] = (128, 256)


@lru_cache(maxsize=None)
def load_sail_ipc_allgather(
    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
):
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"Unsupported world_size={world_size} (expected 4 or 8)")
    if tiles not in (16, 32, 64):
        raise ValueError(f"Unsupported tiles={tiles}")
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
    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
):
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"Unsupported world_size={world_size} (expected 4 or 8)")
    if tiles not in (16, 32, 64):
        raise ValueError(f"Unsupported tiles={tiles}")
    if threads not in (128, 256, 512):
        raise ValueError(f"Unsupported threads={threads}")
    return load_jit(
        "sail_ipc_reduce_scatter",
        str(world_size),
        str(tiles),
        str(threads),
        cuda_files=["distributed/sail_ipc_collectives.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sail_ipc::SailIpcReduceScatter<{world_size}, {tiles}, {threads}, 128>::run",
            )
        ],
    )


@lru_cache(maxsize=None)
def load_sail_ipc_allreduce(
    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
):
    if world_size not in SUPPORTED_WORLD_SIZES:
        raise ValueError(f"Unsupported world_size={world_size} (expected 4 or 8)")
    if tiles not in (16, 32, 64):
        raise ValueError(f"Unsupported tiles={tiles}")
    if threads not in (128, 256, 512):
        raise ValueError(f"Unsupported threads={threads}")
    return load_jit(
        "sail_ipc_allreduce",
        str(world_size),
        str(tiles),
        str(threads),
        cuda_files=["distributed/sail_ipc_collectives.cuh"],
        cuda_wrappers=[
            (
                "run",
                f"sglang::sail_ipc::SailIpcAllReduce<{world_size}, {tiles}, {threads}, 128>::run",
            )
        ],
    )


def select_threads(rows: int) -> int:
    """Select block thread count for a fixed-tile workspace."""
    return 256 if rows >= 4 else 128


class SailIpcWorkspace:
    """Symmetric double-buffered IPC workspace for one (kind, group, device, stream).

    Uses a fixed tile count and fixed per-slot stride so all tiles advance in
    lockstep across epochs and Slot 0 / Slot 1 remain strictly disjoint across
    mixed batch shapes. All allocation and peer IPC handle checks complete
    symmetrically across ranks so a failure on one rank never deadlocks peers.
    """

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        max_hidden_size: int = 8192,
        max_local_rows: int = MAX_LOCAL_ROWS,
        tiles: int = DEFAULT_TILES,
        device: Optional[torch.device] = None,
    ):
        from sglang.srt.distributed.device_communicators.cuda_wrapper import (
            CudaRTLibrary,
        )

        self.group = cpu_group
        self.world_size = dist.get_world_size(cpu_group)
        self.rank = dist.get_rank(cpu_group)
        if self.world_size not in SUPPORTED_WORLD_SIZES:
            raise ValueError(
                f"SailIpcWorkspace requires world_size in {SUPPORTED_WORLD_SIZES}, got {self.world_size}"
            )
        if tiles not in (16, 32, 64):
            raise ValueError(f"Unsupported tiles={tiles}")
        self.max_hidden_size = max_hidden_size
        self.max_local_rows = max_local_rows
        self.tiles = tiles
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device is None
            else torch.device(device)
        )
        self.lib = CudaRTLibrary()

        # Fixed per-slot stride: world_size * max_local_rows * max_hidden_size * sizeof(bf16)
        self.slot_stride_bytes = self.world_size * max_local_rows * max_hidden_size * 2
        self.workspace_bytes = FLAG_AND_EPOCH_PREFIX_BYTES + 2 * self.slot_stride_bytes
        self.pointer = None
        self.raw_ptrs: List[int] = []
        self.closed = True

        with torch.cuda.device(self.device):
            local_err: Optional[str] = None
            handle = None
            try:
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
        local_rows = input_.shape[0]
        threads = select_threads(local_rows)
        mod = load_sail_ipc_allgather(self.world_size, self.tiles, threads)
        mod.run(input_, output, self.peers, self.rank, self.slot_stride_bytes)

    def reduce_scatter(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        local_rows = input_.shape[0] // self.world_size
        threads = select_threads(local_rows)
        mod = load_sail_ipc_reduce_scatter(self.world_size, self.tiles, threads)
        mod.run(input_, output, self.peers, self.rank, self.slot_stride_bytes)

    def all_reduce(self, output: torch.Tensor, input_: torch.Tensor) -> None:
        rows = input_.shape[0]
        threads = select_threads(rows)
        mod = load_sail_ipc_allreduce(self.world_size, self.tiles, threads)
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
        pass

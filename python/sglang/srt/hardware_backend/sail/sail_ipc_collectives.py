# SPDX-License-Identifier: Apache-2.0
"""Sail/PPU Lock-Free Symmetric IPC Collective Workspace & Manager."""

import ctypes
import logging
import socket
import warnings
from typing import Callable, Dict, List, Optional, Set, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sail_ipc_collectives import (
    DEFAULT_TILES,
    FLAG_AND_EPOCH_PREFIX_BYTES,
    MAX_ALLREDUCE_BYTES,
    MAX_SHARD_BYTES,
    MAX_WORLD_SIZE,
    MIN_WORLD_SIZE,
    PRELOAD_THREADS,
    REDUCE_DTYPE_TO_TAG,
    is_supported_world_size,
    load_sail_ipc_allgather,
    load_sail_ipc_allreduce,
    load_sail_ipc_reduce_scatter,
    select_threads,
)
from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_resources
from sglang.srt.utils import is_sail

logger = logging.getLogger(__name__)
_is_sail = is_sail()


def _is_eligible_buffer(t: torch.Tensor) -> bool:
    # Only check SPMD-invariant shape/layout properties here (never data_ptr()
    # alignment) so ranks never diverge on backend selection; unaligned views
    # are staged locally into 16-byte aligned CUDA allocations on demand.
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.is_contiguous()
        and t.nbytes > 0
        and t.nbytes % 16 == 0
    )


class SailIpcWorkspace:
    """Symmetric double-buffered IPC workspace for one (kind, group, device, stream).

    Uses a fixed tile count and fixed per-slot stride so all tiles advance in
    lockstep across epochs and Slot 0 / Slot 1 remain strictly disjoint across
    mixed message sizes and dtypes. All preload, allocation, peer handle open,
    and peer-pointer tensor creation steps complete with symmetric consensus
    across ranks so a failure on one rank never deadlocks peers or leaks handles.
    """

    def __init__(
        self,
        cpu_group: dist.ProcessGroup,
        max_shard_bytes: int = MAX_SHARD_BYTES,
        tiles: int = DEFAULT_TILES,
        device: Optional[torch.device] = None,
        preload_fn: Optional[Callable[[], None]] = None,
    ):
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
            raise ValueError(
                f"Unsupported tiles={tiles} for world_size={self.world_size}"
            )
        if max_shard_bytes <= 0 or max_shard_bytes % 16 != 0:
            raise ValueError(
                f"max_shard_bytes must be a positive multiple of 16, got {max_shard_bytes}"
            )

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

        opened_peer_ptrs: List[int] = []
        try:
            with torch.cuda.device(self.device):
                local_err: Optional[str] = None
                handle = None
                try:
                    if preload_fn is not None:
                        preload_fn()
                    self.pointer = self.lib.cudaMalloc(self.workspace_bytes)
                    self.lib.cudaMemset(self.pointer, 0, self.workspace_bytes)
                    # Ensure asynchronous default-stream zeroing of flags/epochs
                    # completes before publishing IPC handles to peers.
                    torch.cuda.default_stream(self.device).synchronize()
                    handle = self.lib.cudaIpcGetMemHandle(self.pointer)
                except Exception as exc:
                    local_err = str(exc)

                peer_info = [None] * self.world_size
                dist.all_gather_object(
                    peer_info,
                    (local_err, socket.gethostname(), handle),
                    group=cpu_group,
                )

                # Reject preload/allocation failures or multi-node groups symmetrically on every rank.
                alloc_errors = [err for err, _, _ in peer_info if err is not None]
                hosts = {host for _, host, _ in peer_info}
                if alloc_errors or len(hosts) != 1:
                    if alloc_errors:
                        raise RuntimeError(
                            f"SailIpcWorkspace initialization failed on peer: {alloc_errors[0]}"
                        )
                    raise RuntimeError(
                        "SailIpcWorkspace requires all ranks to reside on the same node"
                    )

                # Open peer IPC handles and build the device peer-pointer table inside
                # the same guarded block so any failure rolls back symmetrically across ranks.
                open_err: Optional[str] = None
                raw_ptrs: List[int] = []
                peers_tensor: Optional[torch.Tensor] = None
                try:
                    for i, (_, _, h) in enumerate(peer_info):
                        if i == self.rank:
                            raw_ptrs.append(self.pointer.value)
                        else:
                            ptr_val = self.lib.cudaIpcOpenMemHandle(h).value
                            opened_peer_ptrs.append(ptr_val)
                            raw_ptrs.append(ptr_val)
                    peers_tensor = torch.tensor(
                        raw_ptrs, dtype=torch.int64, device=self.device
                    )
                except Exception as exc:
                    open_err = str(exc)

                open_errors = [None] * self.world_size
                dist.all_gather_object(open_errors, open_err, group=cpu_group)
                first_open_err = next((e for e in open_errors if e is not None), None)
                if first_open_err is not None:
                    try:
                        self._close_peer_ptrs(opened_peer_ptrs)
                    finally:
                        opened_peer_ptrs.clear()
                        dist.barrier(group=cpu_group)
                        if self.pointer is not None:
                            self.lib.cudaFree(self.pointer)
                            self.pointer = None
                    raise RuntimeError(
                        f"SailIpcWorkspace failed to initialize IPC peers: {first_open_err}"
                    )

                self.raw_ptrs = raw_ptrs
                self.peers = peers_tensor
            dist.barrier(group=cpu_group)
            self.closed = False
        except Exception:
            # Safety net for unexpected transport/collective exceptions (e.g. Gloo timeout)
            # where the symmetric rollback above did not run.
            if opened_peer_ptrs or self.pointer is not None:
                with torch.cuda.device(self.device):
                    if opened_peer_ptrs:
                        try:
                            self._close_peer_ptrs(opened_peer_ptrs)
                        except Exception:
                            pass
                        opened_peer_ptrs.clear()
                    if self.pointer is not None:
                        try:
                            self.lib.cudaFree(self.pointer)
                        except Exception:
                            pass
                        self.pointer = None
            raise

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
        if not self.closed and warnings is not None:
            warnings.warn(
                "SailIpcWorkspace was garbage collected without being explicitly closed. "
                "This can leak CUDA memory and IPC handles.",
                ResourceWarning,
                stacklevel=2,
            )


class SailIpcCollectiveManager:
    """Manages per-(kind, group, device, stream) Sail IPC workspaces.

    General across intra-node world sizes (2..16), tensor dimensions (1D/2D/ND),
    and dtypes (AllGather: any dtype; ReduceScatter / AllReduce: BF16/FP16/FP32).
    Safe with CUDA graph capture: never allocates, exchanges IPC handles, or
    triggers JIT compilation while a stream is capturing.

    SPMD invariant (matching CustomAllreduce / pcie_ipc_comm / aiter): ranks in
    a collective group invoke collectives symmetrically with matching shapes,
    16-byte aligned allocations, and warmup/capture stream schedules so local
    eligibility checks avoid costly hot-path CPU barriers.
    """

    def __init__(
        self,
        max_shard_bytes: int = MAX_SHARD_BYTES,
        max_allreduce_bytes: int = MAX_ALLREDUCE_BYTES,
        tiles: int = DEFAULT_TILES,
    ):
        self.max_shard_bytes = max_shard_bytes
        self.max_allreduce_bytes = max_allreduce_bytes
        self.tiles = tiles
        self._workspaces: Dict[Tuple[str, int, int, int], SailIpcWorkspace] = {}
        self._disabled_groups: Set[int] = set()

    def _load_kernel(
        self, kind: str, world_size: int, dtype_tag: int, threads: int
    ) -> None:
        if kind == "all_gather":
            load_sail_ipc_allgather(world_size, self.tiles, threads)
        elif kind == "reduce_scatter":
            load_sail_ipc_reduce_scatter(world_size, dtype_tag, self.tiles, threads)
        elif kind == "all_reduce":
            load_sail_ipc_allreduce(world_size, dtype_tag, self.tiles, threads)
        else:
            raise ValueError(f"Unknown collective kind={kind}")

    def _preload_workspace_kernels(self, kind: str, world_size: int) -> None:
        # Preload every supported dtype and thread tier during symmetric
        # workspace initialization so all ranks are guaranteed ready without
        # hot-path CPU consensus barriers.
        dtype_tags = (-1,) if kind == "all_gather" else REDUCE_DTYPE_TO_TAG.values()
        for dtype_tag in dtype_tags:
            for threads in PRELOAD_THREADS:
                self._load_kernel(kind, world_size, dtype_tag, threads)

    def _get_workspace(
        self, kind: str, group, device: torch.device
    ) -> Optional[SailIpcWorkspace]:
        group_id = id(group)
        if group_id in self._disabled_groups:
            return None
        cpu_group = group.cpu_group
        if cpu_group is None:
            return None
        world_size = group.world_size
        if not is_supported_world_size(world_size):
            return None
        device_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
        key = (kind, group_id, device_idx, stream_id)
        ws = self._workspaces.get(key)
        if ws is not None and not ws.closed:
            return ws
        # Never open IPC handles or compile kernels during CUDA graph capture.
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            max_bytes = (
                self.max_allreduce_bytes
                if kind == "all_reduce"
                else self.max_shard_bytes
            )
            ws = SailIpcWorkspace(
                cpu_group=cpu_group,
                max_shard_bytes=max_bytes,
                tiles=self.tiles,
                device=device,
                preload_fn=lambda: self._preload_workspace_kernels(kind, world_size),
            )
            self._workspaces[key] = ws
            return ws
        except Exception as exc:
            logger.warning(
                "Sail IPC collective (%s) unavailable for group world=%d, falling back to PCCL: %s",
                kind,
                world_size,
                exc,
            )
            self._disabled_groups.add(group_id)
            return None

    def try_all_gather(self, group, output: torch.Tensor, input_: torch.Tensor) -> bool:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return False
        world_size = group.world_size
        if not is_supported_world_size(world_size):
            return False
        if not (
            _is_eligible_buffer(input_)
            and _is_eligible_buffer(output)
            and input_.device == output.device
            and input_.nbytes <= self.max_shard_bytes
            and output.nbytes == world_size * input_.nbytes
        ):
            return False
        ws = self._get_workspace("all_gather", group, input_.device)
        if ws is None:
            return False
        in_buf = input_ if input_.data_ptr() % 16 == 0 else input_.clone()
        out_aligned = output.data_ptr() % 16 == 0
        out_buf = output if out_aligned else torch.empty_like(output)
        ws.all_gather(out_buf, in_buf)
        if not out_aligned:
            output.copy_(out_buf)
        return True

    def try_reduce_scatter(
        self, group, output: torch.Tensor, input_: torch.Tensor
    ) -> bool:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return False
        world_size = group.world_size
        if not is_supported_world_size(world_size):
            return False
        if not (
            _is_eligible_buffer(input_)
            and _is_eligible_buffer(output)
            and input_.dtype == output.dtype
            and input_.device == output.device
            and output.nbytes <= self.max_shard_bytes
            and input_.nbytes == world_size * output.nbytes
        ):
            return False
        if input_.dtype not in REDUCE_DTYPE_TO_TAG:
            return False
        ws = self._get_workspace("reduce_scatter", group, input_.device)
        if ws is None:
            return False
        in_buf = input_ if input_.data_ptr() % 16 == 0 else input_.clone()
        out_aligned = output.data_ptr() % 16 == 0
        out_buf = output if out_aligned else torch.empty_like(output)
        ws.reduce_scatter(out_buf, in_buf)
        if not out_aligned:
            output.copy_(out_buf)
        return True

    def try_all_reduce(
        self, group, input_: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return None
        world_size = group.world_size
        if not is_supported_world_size(world_size):
            return None
        if not (
            _is_eligible_buffer(input_) and input_.nbytes <= self.max_allreduce_bytes
        ):
            return None
        if input_.dtype not in REDUCE_DTYPE_TO_TAG:
            return None
        if out is not None and not (
            _is_eligible_buffer(out)
            and out.shape == input_.shape
            and out.dtype == input_.dtype
            and out.device == input_.device
        ):
            return None
        ws = self._get_workspace("all_reduce", group, input_.device)
        if ws is None:
            return None
        in_buf = input_ if input_.data_ptr() % 16 == 0 else input_.clone()
        if out is None:
            result = torch.empty_like(input_)
            ws.all_reduce(result, in_buf)
            return result
        if out.data_ptr() % 16 == 0:
            ws.all_reduce(out, in_buf)
            return out
        tmp_out = torch.empty_like(out)
        ws.all_reduce(tmp_out, in_buf)
        out.copy_(tmp_out)
        return out

    def has_open_workspaces(self) -> bool:
        return any(not ws.closed for ws in self._workspaces.values())

    def close_group(self, group) -> None:
        group_id = id(group)
        # Drain all workspaces in SPMD creation order before propagating errors
        # so peers never deadlock waiting at a subsequent workspace's barrier.
        keys = [k for k in self._workspaces if k[1] == group_id]
        errors: List[Exception] = []
        for key in keys:
            ws = self._workspaces.pop(key)
            try:
                ws.close()
            except Exception as exc:
                errors.append(exc)
        self._disabled_groups.discard(group_id)
        if errors:
            raise errors[0]

    def close_all(self) -> None:
        keys = list(self._workspaces.keys())
        errors: List[Exception] = []
        for key in keys:
            ws = self._workspaces.pop(key)
            try:
                ws.close()
            except Exception as exc:
                errors.append(exc)
        self._disabled_groups.clear()
        if errors:
            raise errors[0]


def get_sail_ipc_collective_manager() -> SailIpcCollectiveManager:
    resources = get_resources()
    manager = resources.sail_ipc_collective_manager
    if manager is None:
        manager = SailIpcCollectiveManager()
        resources.sail_ipc_collective_manager = manager
    return manager

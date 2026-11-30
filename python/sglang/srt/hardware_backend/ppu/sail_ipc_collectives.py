# SPDX-License-Identifier: Apache-2.0
"""Sail/PPU Lock-Free Symmetric IPC Collective Manager (AllReduce / AllGather / ReduceScatter)."""

import logging
from typing import Dict, Optional, Set, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.sail_ipc_collectives import (
    DEFAULT_TILES,
    MAX_ALLREDUCE_BYTES,
    MAX_SHARD_BYTES,
    PRELOAD_THREADS,
    REDUCE_DTYPE_TO_TAG,
    SailIpcWorkspace,
    is_supported_world_size,
    load_sail_ipc_allgather,
    load_sail_ipc_allreduce,
    load_sail_ipc_reduce_scatter,
    select_threads,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_sail

logger = logging.getLogger(__name__)
_is_sail = is_sail()


def _is_eligible_buffer(t: torch.Tensor) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.is_cuda
        and t.is_contiguous()
        and t.nbytes > 0
        and t.nbytes % 16 == 0
        and t.data_ptr() % 16 == 0
    )


class SailIpcCollectiveManager:
    """Manages per-(kind, group, device, stream) Sail IPC workspaces.

    General across intra-node world sizes (2..16), tensor dimensions (1D/2D/ND),
    and dtypes (AllGather: any dtype; ReduceScatter / AllReduce: BF16/FP16/FP32).
    Safe with CUDA graph capture: never allocates, exchanges IPC handles, or
    triggers JIT compilation while a stream is capturing.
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
        self._preloaded_kernels: Set[Tuple[str, int, int, int, int]] = set()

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

    def _preload_kernels(self, kind: str, world_size: int, dtype_tag: int) -> None:
        for threads in PRELOAD_THREADS:
            key = (kind, world_size, dtype_tag, self.tiles, threads)
            if key not in self._preloaded_kernels:
                self._load_kernel(kind, world_size, dtype_tag, threads)
                self._preloaded_kernels.add(key)

    def _get_workspace(
        self, kind: str, group, device: torch.device, dtype_tag: int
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
                preload_fn=lambda: self._preload_kernels(kind, world_size, dtype_tag),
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

    def _ensure_kernel_ready(
        self,
        ws: SailIpcWorkspace,
        group_id: int,
        kind: str,
        world_size: int,
        dtype_tag: int,
        threads: int,
    ) -> bool:
        kernel_key = (kind, world_size, dtype_tag, self.tiles, threads)
        if kernel_key in self._preloaded_kernels:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        local_err: Optional[str] = None
        try:
            self._preload_kernels(kind, world_size, dtype_tag)
        except Exception as exc:
            local_err = str(exc)
        errors = [None] * world_size
        dist.all_gather_object(errors, local_err, group=ws.group)
        first_err = next((e for e in errors if e is not None), None)
        if first_err is not None:
            logger.warning(
                "Sail IPC kernel preload failed for (%s, world=%d, dtype_tag=%d), falling back to PCCL: %s",
                kind,
                world_size,
                dtype_tag,
                first_err,
            )
            self._disabled_groups.add(group_id)
            return False
        return True

    def try_all_gather(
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
            and input_.device == output.device
            and input_.nbytes <= self.max_shard_bytes
            and output.nbytes == world_size * input_.nbytes
        ):
            return False
        ws = self._get_workspace("all_gather", group, input_.device, dtype_tag=-1)
        if ws is None:
            return False
        if not self._ensure_kernel_ready(
            ws, id(group), "all_gather", world_size, -1, select_threads(input_.nbytes)
        ):
            return False
        ws.all_gather(output, input_)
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
        dtype_tag = REDUCE_DTYPE_TO_TAG.get(input_.dtype)
        if dtype_tag is None:
            return False
        ws = self._get_workspace("reduce_scatter", group, input_.device, dtype_tag)
        if ws is None:
            return False
        if not self._ensure_kernel_ready(
            ws,
            id(group),
            "reduce_scatter",
            world_size,
            dtype_tag,
            select_threads(output.nbytes),
        ):
            return False
        ws.reduce_scatter(output, input_)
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
            _is_eligible_buffer(input_)
            and input_.nbytes <= self.max_allreduce_bytes
        ):
            return None
        dtype_tag = REDUCE_DTYPE_TO_TAG.get(input_.dtype)
        if dtype_tag is None:
            return None
        if out is not None and not (
            _is_eligible_buffer(out)
            and out.shape == input_.shape
            and out.dtype == input_.dtype
            and out.device == input_.device
        ):
            return None
        ws = self._get_workspace("all_reduce", group, input_.device, dtype_tag)
        if ws is None:
            return None
        if not self._ensure_kernel_ready(
            ws,
            id(group),
            "all_reduce",
            world_size,
            dtype_tag,
            select_threads(input_.nbytes),
        ):
            return None
        result = torch.empty_like(input_) if out is None else out
        ws.all_reduce(result, input_)
        return result

    def close_group(self, group) -> None:
        group_id = id(group)
        keys = [k for k in self._workspaces if k[1] == group_id]
        for key in keys:
            ws = self._workspaces.pop(key)
            ws.close()
        self._disabled_groups.discard(group_id)

    def close_all(self) -> None:
        for ws in list(self._workspaces.values()):
            ws.close()
        self._workspaces.clear()


_GLOBAL_MANAGER = SailIpcCollectiveManager()


def get_sail_ipc_collective_manager() -> SailIpcCollectiveManager:
    return _GLOBAL_MANAGER

# SPDX-License-Identifier: Apache-2.0
"""Sail/PPU Lock-Free Symmetric IPC Collective Manager (AllReduce / AllGather / ReduceScatter)."""

import logging
from typing import Dict, Optional, Set, Tuple

import torch

from sglang.kernels.ops.communication.sail_ipc_collectives import (
    DEFAULT_TILES,
    MAX_ALLREDUCE_BYTES,
    MAX_ALLREDUCE_ROWS,
    MAX_LOCAL_ROWS,
    PRELOAD_THREADS,
    SUPPORTED_WORLD_SIZES,
    SailIpcWorkspace,
    load_sail_ipc_allgather,
    load_sail_ipc_allreduce,
    load_sail_ipc_reduce_scatter,
    select_threads,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_sail

logger = logging.getLogger(__name__)
_is_sail = is_sail()

_LOADERS = {
    "all_gather": load_sail_ipc_allgather,
    "reduce_scatter": load_sail_ipc_reduce_scatter,
    "all_reduce": load_sail_ipc_allreduce,
}


def _is_eligible_2d_tensor(
    t: torch.Tensor,
    max_hidden_size: int = 8192,
) -> bool:
    return (
        isinstance(t, torch.Tensor)
        and t.ndim == 2
        and t.dtype == torch.bfloat16
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        and 0 < t.shape[1] <= max_hidden_size
        and t.shape[1] % 8 == 0
    )


class SailIpcCollectiveManager:
    """Manages per-(kind, group, device, stream) Sail IPC workspaces.

    Safe with CUDA graph capture: never allocates, exchanges IPC handles, or
    triggers JIT compilation while a stream is capturing. Pre-warmed workspaces
    and preloaded launch configs replay directly inside graphs; uninitialized
    streams fall back transparently to PCCL.
    """

    def __init__(
        self,
        max_hidden_size: int = 8192,
        max_allreduce_bytes: int = MAX_ALLREDUCE_BYTES,
        tiles: int = DEFAULT_TILES,
    ):
        self.max_hidden_size = max_hidden_size
        self.max_allreduce_bytes = max_allreduce_bytes
        self.tiles = tiles
        self._workspaces: Dict[Tuple[str, int, int, int], SailIpcWorkspace] = {}
        self._disabled_groups: Set[int] = set()
        self._preloaded_kernels: Set[Tuple[str, int, int, int]] = set()

    def _preload_kernels(self, kind: str, world_size: int) -> None:
        loader = _LOADERS[kind]
        for threads in PRELOAD_THREADS:
            key = (kind, world_size, self.tiles, threads)
            if key not in self._preloaded_kernels:
                loader(world_size, self.tiles, threads)
                self._preloaded_kernels.add(key)

    def _get_workspace(
        self, kind: str, group, device: torch.device
    ) -> Optional[SailIpcWorkspace]:
        group_id = id(group)
        if group_id in self._disabled_groups:
            return None
        cpu_group = getattr(group, "cpu_group", None)
        if cpu_group is None:
            return None
        world_size = getattr(group, "world_size", 0)
        if world_size not in SUPPORTED_WORLD_SIZES:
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
            self._preload_kernels(kind, world_size)
            max_local_rows = (
                MAX_ALLREDUCE_ROWS if kind == "all_reduce" else MAX_LOCAL_ROWS
            )
            ws = SailIpcWorkspace(
                cpu_group=cpu_group,
                max_hidden_size=self.max_hidden_size,
                max_local_rows=max_local_rows,
                tiles=self.tiles,
                device=device,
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

    def _ensure_kernel_ready(self, kind: str, world_size: int, threads: int) -> bool:
        kernel_key = (kind, world_size, self.tiles, threads)
        if kernel_key in self._preloaded_kernels:
            return True
        if torch.cuda.is_current_stream_capturing():
            return False
        _LOADERS[kind](world_size, self.tiles, threads)
        self._preloaded_kernels.add(kernel_key)
        return True

    def try_all_gather(
        self, group, output: torch.Tensor, input_: torch.Tensor
    ) -> bool:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return False
        world_size = getattr(group, "world_size", 0)
        if world_size not in SUPPORTED_WORLD_SIZES:
            return False
        if not (
            _is_eligible_2d_tensor(input_, self.max_hidden_size)
            and _is_eligible_2d_tensor(output, self.max_hidden_size)
            and input_.device == output.device
            and 1 <= input_.shape[0] <= MAX_LOCAL_ROWS
            and output.shape == (world_size * input_.shape[0], input_.shape[1])
        ):
            return False
        ws = self._get_workspace("all_gather", group, input_.device)
        if ws is None:
            return False
        if not self._ensure_kernel_ready(
            "all_gather", world_size, select_threads(input_.shape[0])
        ):
            return False
        ws.all_gather(output, input_)
        return True

    def try_reduce_scatter(
        self, group, output: torch.Tensor, input_: torch.Tensor
    ) -> bool:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return False
        world_size = getattr(group, "world_size", 0)
        if world_size not in SUPPORTED_WORLD_SIZES:
            return False
        if not (
            _is_eligible_2d_tensor(input_, self.max_hidden_size)
            and _is_eligible_2d_tensor(output, self.max_hidden_size)
            and input_.device == output.device
            and input_.shape[0] % world_size == 0
            and 1 <= input_.shape[0] // world_size <= MAX_LOCAL_ROWS
            and output.shape == (input_.shape[0] // world_size, input_.shape[1])
        ):
            return False
        ws = self._get_workspace("reduce_scatter", group, input_.device)
        if ws is None:
            return False
        local_rows = input_.shape[0] // world_size
        if not self._ensure_kernel_ready(
            "reduce_scatter", world_size, select_threads(local_rows)
        ):
            return False
        ws.reduce_scatter(output, input_)
        return True

    def try_all_reduce(
        self, group, input_: torch.Tensor, out: Optional[torch.Tensor] = None
    ) -> Optional[torch.Tensor]:
        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
            return None
        world_size = getattr(group, "world_size", 0)
        if world_size not in SUPPORTED_WORLD_SIZES:
            return None
        if not (
            isinstance(input_, torch.Tensor)
            and input_.ndim >= 2
            and input_.dtype == torch.bfloat16
            and input_.is_cuda
            and input_.is_contiguous()
            and input_.data_ptr() % 16 == 0
        ):
            return None
        width = input_.shape[-1]
        if width <= 0 or width > self.max_hidden_size or width % 8 != 0:
            return None
        rows = input_.numel() // width
        total_bytes = input_.numel() * 2
        if not (
            1 <= rows <= MAX_ALLREDUCE_ROWS
            and total_bytes <= self.max_allreduce_bytes
        ):
            return None
        if out is not None and not (
            isinstance(out, torch.Tensor)
            and out.shape == input_.shape
            and out.dtype == input_.dtype
            and out.device == input_.device
            and out.is_contiguous()
            and out.data_ptr() % 16 == 0
        ):
            return None
        ws = self._get_workspace("all_reduce", group, input_.device)
        if ws is None:
            return None
        if not self._ensure_kernel_ready(
            "all_reduce", world_size, select_threads(rows)
        ):
            return None
        result = torch.empty_like(input_) if out is None else out
        ws.all_reduce(result.view(rows, width), input_.view(rows, width))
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

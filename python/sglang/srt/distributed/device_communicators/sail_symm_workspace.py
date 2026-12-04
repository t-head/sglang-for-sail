"""Hierarchical symmetric-memory workspace for SAIL SM89 P2P communication.

Provides model-agnostic intra-node and cross-node MNNVL topology discovery,
symmetric-memory buffer allocation, isolated barrier planes, and rank-0-first
locked JIT extension compilation for fused P2P communication kernels.
"""

from __future__ import annotations

import fcntl
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from socket import gethostname
from typing import Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_exec, get_parallel, get_resources
from sglang.srt.utils import get_device_sm, is_sail

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HierarchicalTopology:
    local_group: dist.ProcessGroup
    local_rank: int
    inter_group: Optional[dist.ProcessGroup]
    node_rank: int
    n_local: int
    n_nodes: int


@dataclass(frozen=True)
class SymmBuffer:
    tensor: torch.Tensor
    peer_ptrs: tuple[list[int], ...]


@dataclass(frozen=True)
class BarrierPlane:
    flags: Optional[torch.Tensor]
    flag_ptrs: list[int]
    block_gens: torch.Tensor
    local_done: torch.Tensor
    rank: int
    n_ranks: int
    num_slots: int
    bgen_stride: int

    def args(self, slot: int) -> tuple:
        return (
            self.flag_ptrs,
            self.rank,
            slot,
            self.block_gens,
            self.local_done,
        )


def is_sail_p2p_supported() -> bool:
    if not (is_sail() and get_device_sm() == 89) or torch.compiler.is_compiling():
        return False
    try:
        if get_exec().deterministic.enable_deterministic_inference:
            return False
        p = get_parallel()
    except ValueError:
        return False
    return (
        p.attn_tp_size >= 2
        and p.attn_dp_size == 1
        and p.attn_cp_size == 1
        and p.attn_dcp_size == 1
        and check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
    )


def unsupported_parallel_reason() -> Optional[str]:
    if not (is_sail() and get_device_sm() == 89):
        return "not SAIL SM89"
    if torch.compiler.is_compiling():
        return "torch.compile active"
    try:
        if get_exec().deterministic.enable_deterministic_inference:
            return "deterministic inference enabled"
        p = get_parallel()
    except ValueError:
        return "parallel runtime context unavailable"
    if p.attn_tp_size < 2:
        return f"attn_tp_size={p.attn_tp_size} < 2"
    if p.attn_dp_size != 1 or p.attn_cp_size != 1 or p.attn_dcp_size != 1:
        return (
            f"unsupported attn parallelism "
            f"(dp={p.attn_dp_size}, cp={p.attn_cp_size}, dcp={p.attn_dcp_size})"
        )
    if not check_cuda_graph_backend(Phase.DECODE, Backend.FULL):
        return "decode CUDA graph backend is not full"
    return None


def _discover_hierarchical_topology() -> Tuple[
    Optional[HierarchicalTopology], Optional[str]
]:
    from sglang.srt.distributed.parallel_state import get_world_group

    world = get_world_group()
    tp = get_parallel().attn_tp_group
    my_tp_ranks = tuple(tp.ranks)

    gathered = [None] * world.world_size
    dist.all_gather_object(
        gathered, (gethostname(), my_tp_ranks), group=world.cpu_group
    )

    host_by_rank = {r: info[0] for r, info in zip(world.ranks, gathered)}
    tp_groups = sorted({info[1] for info in gathered})

    parsed: dict[tuple[int, ...], list[list[int]]] = {}
    expected_shape: Optional[tuple[int, int]] = None
    for grp_ranks in tp_groups:
        nodes: dict[str, list[int]] = {}
        for r in grp_ranks:
            nodes.setdefault(host_by_rank[r], []).append(r)
        node_lists = list(nodes.values())
        sizes = {len(nl) for nl in node_lists}
        if len(sizes) != 1:
            return None, f"non-uniform node GPU counts in TP group: {node_lists}"
        n_local = next(iter(sizes))
        n_nodes = len(node_lists)
        if n_local not in (2, 4, 8):
            return None, f"unsupported intra-node TP width n_local={n_local}"
        if n_nodes not in (1, 2, 4, 8):
            return None, f"unsupported inter-node count n_nodes={n_nodes}"
        if expected_shape is None:
            expected_shape = (n_nodes, n_local)
        elif expected_shape != (n_nodes, n_local):
            return None, "heterogeneous TP group topologies across ranks"
        flat = [r for nl in node_lists for r in nl]
        if tuple(flat) != grp_ranks:
            return None, f"non-contiguous node rank order in TP group: {grp_ranks}"
        parsed[grp_ranks] = node_lists

    assert expected_shape is not None
    n_nodes, n_local = expected_shape
    if n_nodes == 1:
        return (
            HierarchicalTopology(
                local_group=tp.device_group,
                local_rank=tp.rank_in_group,
                inter_group=None,
                node_rank=0,
                n_local=n_local,
                n_nodes=1,
            ),
            None,
        )

    global_rank = dist.get_rank()
    local_group = None
    inter_group = None
    my_node_rank = 0
    my_local_rank = 0

    for grp_ranks in tp_groups:
        node_lists = parsed[grp_ranks]
        for n_idx, nl in enumerate(node_lists):
            pg = dist.new_group(nl, backend="nccl")
            if global_rank in nl:
                local_group = pg
                my_node_rank = n_idx
                my_local_rank = nl.index(global_rank)
        for l_idx in range(n_local):
            inter_ranks = [node_lists[n][l_idx] for n in range(n_nodes)]
            pg = dist.new_group(inter_ranks, backend="nccl")
            if global_rank in inter_ranks:
                inter_group = pg

    assert local_group is not None and inter_group is not None
    return (
        HierarchicalTopology(
            local_group=local_group,
            local_rank=my_local_rank,
            inter_group=inter_group,
            node_rank=my_node_rank,
            n_local=n_local,
            n_nodes=n_nodes,
        ),
        None,
    )


class SailSymmWorkspace:
    """Reusable hierarchical symmetric-memory workspace (n_nodes x n_local)."""

    def __init__(self, topo: HierarchicalTopology, device: torch.device) -> None:
        self.topo = topo
        self.local_group = topo.local_group
        self.local_rank = topo.local_rank
        self.inter_group = topo.inter_group
        self.node_rank = topo.node_rank
        self.n_local = topo.n_local
        self.n_nodes = topo.n_nodes
        self.tp_size = topo.n_local * topo.n_nodes
        self.tp_cpu_group = get_parallel().attn_tp_group.cpu_group
        self.device = device
        self._handles: list = []

        sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        self.max_cta = max(2 * sm_count, 1)
        self.max_cta_rs = min(max(self.max_cta, 128), 256)
        local_mnnvl = self.n_nodes == 1 or envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.get()
        self.has_inter_mnnvl = self.all_agree(local_mnnvl)

    def all_agree(self, ok: bool) -> bool:
        flags = [None] * self.tp_size
        dist.all_gather_object(flags, bool(ok), group=self.tp_cpu_group)
        return all(flags)

    def barrier_intra(self) -> None:
        dist.barrier(group=self.local_group)

    def alloc_intra_buffer(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        double_buffered: bool = True,
    ) -> SymmBuffer:
        import torch.distributed._symmetric_memory as symm

        full_shape = (2, *shape) if double_buffered else shape
        buf = symm.empty(full_shape, dtype=dtype, device=self.device)
        hdl = symm.rendezvous(buf, group=self.local_group)
        self._handles.append(hdl)
        if double_buffered:
            ptrs = tuple(
                [
                    hdl.get_buffer(r, buf.shape, dtype)[slot].data_ptr()
                    for r in range(self.n_local)
                ]
                for slot in (0, 1)
            )
        else:
            ptrs = (
                [
                    hdl.get_buffer(r, buf.shape, dtype).data_ptr()
                    for r in range(self.n_local)
                ],
            )
        return SymmBuffer(tensor=buf, peer_ptrs=ptrs)

    def alloc_inter_buffer(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype,
        *,
        double_buffered: bool = True,
    ) -> Optional[SymmBuffer]:
        full_shape = (2, *shape) if double_buffered else shape
        if self.n_nodes == 1:
            buf = torch.empty(full_shape, dtype=dtype, device=self.device)
            ptrs = (
                tuple([buf[slot].data_ptr()] for slot in (0, 1))
                if double_buffered
                else ([buf.data_ptr()],)
            )
            return SymmBuffer(tensor=buf, peer_ptrs=ptrs)

        if self.inter_group is None or not self.has_inter_mnnvl:
            return None

        import torch.distributed._symmetric_memory as symm

        try:
            buf = symm.empty(full_shape, dtype=dtype, device=self.device)
            hdl = symm.rendezvous(buf, group=self.inter_group)
            self._handles.append(hdl)
            if double_buffered:
                ptrs = tuple(
                    [
                        hdl.get_buffer(r, buf.shape, dtype)[slot].data_ptr()
                        for r in range(self.n_nodes)
                    ]
                    for slot in (0, 1)
                )
            else:
                ptrs = (
                    [
                        hdl.get_buffer(r, buf.shape, dtype).data_ptr()
                        for r in range(self.n_nodes)
                    ],
                )
            result: Optional[SymmBuffer] = SymmBuffer(tensor=buf, peer_ptrs=ptrs)
        except Exception as err:
            logger.warning("Inter-node MNNVL symm buffer alloc skipped: %s", err)
            result = None
        if not self.all_agree(result is not None):
            return None
        return result

    def _alloc_barrier(
        self,
        group: dist.ProcessGroup,
        rank: int,
        n_ranks: int,
        num_slots: int,
        bgen_stride: int,
    ) -> BarrierPlane:
        import torch.distributed._symmetric_memory as symm

        f = symm.empty((num_slots * n_ranks,), dtype=torch.int64, device=self.device)
        f.zero_()
        hdl = symm.rendezvous(f, group=group)
        self._handles.append(hdl)
        ptrs = [
            hdl.get_buffer(r, f.shape, torch.int64).data_ptr() for r in range(n_ranks)
        ]
        return BarrierPlane(
            flags=f,
            flag_ptrs=ptrs,
            block_gens=torch.zeros(
                num_slots * bgen_stride, dtype=torch.int64, device=self.device
            ),
            local_done=torch.zeros(num_slots, dtype=torch.int64, device=self.device),
            rank=rank,
            n_ranks=n_ranks,
            num_slots=num_slots,
            bgen_stride=bgen_stride,
        )

    def alloc_intra_barrier(
        self, num_slots: int, bgen_stride: int = 256
    ) -> BarrierPlane:
        return self._alloc_barrier(
            self.local_group, self.local_rank, self.n_local, num_slots, bgen_stride
        )

    def alloc_inter_barrier(
        self, num_slots: int, bgen_stride: int = 256
    ) -> Optional[BarrierPlane]:
        if self.n_nodes == 1:
            return BarrierPlane(
                flags=None,
                flag_ptrs=[0],
                block_gens=torch.zeros((1,), dtype=torch.int64, device=self.device),
                local_done=torch.zeros((1,), dtype=torch.int64, device=self.device),
                rank=0,
                n_ranks=1,
                num_slots=num_slots,
                bgen_stride=bgen_stride,
            )
        if self.inter_group is None or not self.has_inter_mnnvl:
            return None
        try:
            plane: Optional[BarrierPlane] = self._alloc_barrier(
                self.inter_group, self.node_rank, self.n_nodes, num_slots, bgen_stride
            )
        except Exception as err:
            logger.warning("Inter-node MNNVL barrier alloc skipped: %s", err)
            plane = None
        if not self.all_agree(plane is not None):
            return None
        return plane

    def load_jit_ext(
        self,
        ext_name: str,
        cuh_path: Path,
        defines: Sequence[str],
        ext_fns: Sequence[str],
    ):
        from torch.utils.cpp_extension import load_inline

        build_dir = f"/dev/shm/{ext_name}_build"
        cuh_src = cuh_path.read_text(encoding="utf-8")
        define_block = "\n".join(defines)
        defs = "\n".join(
            f'  m.def("{fn}", &sglang::sail_p2p::{fn}, "{fn}");' for fn in ext_fns
        )
        pybind = f"PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{\n{defs}\n}}\n"
        cuda_src = f"{define_block}\n{cuh_src}\n{pybind}"
        include_paths = [str(cuh_path.parent), "/usr/local/cuda/include"]

        def _compile():
            os.makedirs(build_dir, exist_ok=True)
            with open(f"/dev/shm/{ext_name}.lock", "w") as lock_file:
                fcntl.flock(lock_file, fcntl.LOCK_EX)
                torch_lock = Path(build_dir) / "lock"
                if torch_lock.exists():
                    torch_lock.unlink(missing_ok=True)
                return load_inline(
                    name=ext_name,
                    cpp_sources="",
                    cuda_sources=cuda_src,
                    functions=None,
                    extra_include_paths=include_paths,
                    with_cuda=True,
                    build_directory=build_dir,
                )

        def _gather_err(err_msg: Optional[str]) -> None:
            errors = [None] * self.tp_size
            dist.all_gather_object(errors, err_msg, group=self.tp_cpu_group)
            first_err = next((e for e in errors if e is not None), None)
            if first_err is not None:
                raise RuntimeError(first_err)

        ext = None
        compile_err: Optional[str] = None
        if self.local_rank == 0:
            try:
                ext = _compile()
            except Exception as err:
                compile_err = (
                    f"rank {dist.get_rank()} failed to build {ext_name}: {err}"
                )
        _gather_err(compile_err)

        if self.local_rank != 0:
            try:
                ext = _compile()
            except Exception as err:
                compile_err = f"rank {dist.get_rank()} failed to load {ext_name}: {err}"
        _gather_err(compile_err)
        return ext


_WS_KEY = "_sail_symm_workspace"
_WS_DISABLED_KEY = "_sail_symm_workspace_disabled"


def _disable_with_reason(reason: str) -> None:
    get_resources().buffers[_WS_DISABLED_KEY] = True
    try:
        if dist.is_initialized() and dist.get_rank() == 0:
            logger.info("SailSymmWorkspace disabled: %s", reason)
    except Exception:
        pass


def get_sail_symm_workspace(
    device: Optional[torch.device] = None,
) -> Optional[SailSymmWorkspace]:
    """Validate parallel topology at startup and return the shared workspace."""
    buffers = get_resources().buffers
    ws = buffers.get(_WS_KEY)
    if ws is not None:
        return ws
    if buffers.get(_WS_DISABLED_KEY, False):
        return None
    reason = unsupported_parallel_reason()
    if reason is not None:
        if is_sail() and get_device_sm() == 89:
            _disable_with_reason(reason)
        else:
            buffers[_WS_DISABLED_KEY] = True
        return None
    topo, topo_err = _discover_hierarchical_topology()
    if topo is None:
        _disable_with_reason(topo_err or "unsupported topology")
        return None
    if device is None:
        device = torch.device("cuda", torch.cuda.current_device())
    ws = SailSymmWorkspace(topo, device)
    buffers[_WS_KEY] = ws
    return ws

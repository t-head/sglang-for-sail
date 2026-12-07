"""Pure HyperConnection + hierarchical reduce-scatter P2P kernel bindings."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Tuple

import torch
import torch.distributed as dist

if TYPE_CHECKING:
    from sglang.srt.distributed.device_communicators.sail_symm_workspace import (
        SailSymmWorkspace,
    )

logger = logging.getLogger(__name__)

_CUH_PATH = (
    Path(__file__).resolve().parents[2]
    / "jit"
    / "csrc"
    / "distributed"
    / "sail_p2p_hc.cuh"
)

VALID_M_LOCAL = (1, 2, 4, 8, 16, 32)
_BUCKET_BY_M_LOCAL = {m: i for i, m in enumerate(VALID_M_LOCAL)}
_NUM_BUCKETS = len(VALID_M_LOCAL)
_MAX_M_LOCAL = max(VALID_M_LOCAL)

_EXT_FNS = (
    "reduce_scatter_intra_fp32 "
    "hc_combine_apply_norm_alltoall rs_hc_combine_apply_norm_alltoall "
    "hc_alltoall hc_reduce_silu hc_mix_epilogue_gather"
).split()


@lru_cache(maxsize=1)
def _get_dg_fns():
    try:
        import deep_gemm as _dg

        return getattr(_dg, "bf16_gemm_nt", None), getattr(
            _dg, "gemm_bf16_bf16_fp32_nt", None
        )
    except Exception:
        return None, None


class SailP2PHcOps:
    """HyperConnection + hierarchical reduce-scatter P2P ops on SailSymmWorkspace."""

    def __init__(
        self,
        ws: SailSymmWorkspace,
        hidden_size: int,
        hc_count: int,
        hc_lowrank: int,
        *,
        enable_deep_gemm: bool = True,
    ) -> None:
        self.ws = ws
        self.n_local = ws.n_local
        self.n_nodes = ws.n_nodes
        self.tp_size = ws.tp_size
        self.hidden_size = hidden_size
        self.hc_count = hc_count
        self.hc_dim = hc_count * hidden_size
        self.hc_lowrank = hc_lowrank
        self.h_shard = hidden_size // ws.n_local
        self.valid_m_local = VALID_M_LOCAL
        self.valid_m = tuple(m * self.tp_size for m in VALID_M_LOCAL)
        self.max_m = _MAX_M_LOCAL * self.tp_size

        tag = f"l{ws.n_local}_n{ws.n_nodes}_h{hidden_size}_c{hc_count}_r{hc_lowrank}"
        self.ext = ws.load_jit_ext(
            f"sglang_sail_p2p_hc_{tag}",
            _CUH_PATH,
            [
                f"#define SAIL_P2P_N_LOCAL {ws.n_local}",
                f"#define SAIL_P2P_N_NODES {ws.n_nodes}",
                f"#define SAIL_P2P_H {hidden_size}",
                f"#define SAIL_P2P_HC {hc_count}",
                f"#define SAIL_P2P_R {hc_lowrank}",
            ],
            _EXT_FNS,
        )

        self.intra_barrier = ws.alloc_intra_barrier(32 * _NUM_BUCKETS)
        max_mn = ws.n_local * _MAX_M_LOCAL
        self.symm_hc_x = ws.alloc_intra_buffer(
            (_MAX_M_LOCAL, self.hc_dim), torch.bfloat16
        )
        self.symm_hc_p_fp32 = ws.alloc_intra_buffer((max_mn, hc_lowrank), torch.float32)
        self.symm_hc_out = ws.alloc_intra_buffer((max_mn, self.h_shard), torch.bfloat16)
        self.symm_rs_in = ws.alloc_intra_buffer(
            (self.max_m, hidden_size), torch.bfloat16
        )

        device = ws.device
        e = lambda s, dt: torch.empty(s, dtype=dt, device=device)
        z = lambda s, dt: torch.zeros(s, dtype=dt, device=device)
        self.buf_hc_x_slice = e((max_mn, hc_count * self.h_shard), torch.bfloat16)
        self.buf_hc_gates_fp32 = e((max_mn, hc_count * self.h_shard), torch.float32)
        self.buf_hc_h_bf16 = e((max_mn, hc_lowrank), torch.bfloat16)

        self._hc_idx_cols = torch.cat(
            [
                torch.arange(
                    b * hidden_size + ws.local_rank * self.h_shard,
                    b * hidden_size + (ws.local_rank + 1) * self.h_shard,
                    device=device,
                )
                for b in range(hc_count)
            ]
        )
        self._wcache: dict = {}

        if enable_deep_gemm:
            self._dg_bf16_gemm_nt, self._dg_bf16_fp32_gemm_nt = _get_dg_fns()
        else:
            self._dg_bf16_gemm_nt = None
            self._dg_bf16_fp32_gemm_nt = None
        if self._dg_bf16_fp32_gemm_nt is not None:
            try:
                self._dg_bf16_fp32_gemm_nt(
                    z((16, 64), torch.bfloat16),
                    z((64, 64), torch.bfloat16),
                    e((16, 64), torch.float32),
                )
            except Exception:
                self._dg_bf16_fp32_gemm_nt = None
        self._mm_dtype_out_ok = False
        if self._dg_bf16_fp32_gemm_nt is None:
            try:
                torch.mm(
                    z((1, 16), torch.bfloat16),
                    z((16, 16), torch.bfloat16).T,
                    out_dtype=torch.float32,
                    out=e((1, 16), torch.float32),
                )
                self._mm_dtype_out_ok = True
            except Exception:
                self._mm_dtype_out_ok = False

        self._hc_slot = self._rs_slot = 0
        self._hc_alltoall_done_slot = -1
        self._hc_alltoall_done_m = 0

        self.inter_barrier = ws.alloc_inter_barrier(4 * _NUM_BUCKETS)
        self.symm_inter_rs = (
            ws.alloc_inter_buffer(
                (ws.n_nodes * _MAX_M_LOCAL, hidden_size), torch.float32
            )
            if self.inter_barrier is not None
            else None
        )
        self.has_rs_fusion = ws.all_agree(
            self.inter_barrier is not None and self.symm_inter_rs is not None
        )

        ws.barrier_intra()
        if dist.get_rank() == 0:
            logger.info(
                "Initialized SailP2PHcOps (TP=%d [%dx%d], H=%d, HC=%d, R=%d, "
                "BF16-DG=%s, FP32-DG=%s, RS-Fusion=%s)",
                self.tp_size,
                self.n_nodes,
                self.n_local,
                hidden_size,
                hc_count,
                hc_lowrank,
                self._dg_bf16_gemm_nt is not None,
                self._dg_bf16_fp32_gemm_nt is not None,
                self.has_rs_fusion,
            )

    def _b(self, slot: int, m_local: int) -> tuple:
        return self.intra_barrier.args(_BUCKET_BY_M_LOCAL[m_local] * 32 + slot)

    def _w(self, tag: str, w: torch.Tensor, fn) -> torch.Tensor:
        k = (tag, w.data_ptr(), tuple(w.shape), w.dtype)
        c = self._wcache.get(k)
        if c is None:
            c = self._wcache[k] = fn()
        return c

    def weights_cached(self, w_down: torch.Tensor, w_up: torch.Tensor) -> bool:
        return (
            "hc_dn",
            w_down.data_ptr(),
            tuple(w_down.shape),
            w_down.dtype,
        ) in self._wcache and (
            "hc_up",
            w_up.data_ptr(),
            tuple(w_up.shape),
            w_up.dtype,
        ) in self._wcache

    def _bf16_mm(self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
        if (
            self._dg_bf16_gemm_nt is not None
            and x.is_contiguous()
            and w.is_contiguous()
            and w.shape[0] % 2 == 0
            and w.shape[1] % 16 == 0
        ):
            self._dg_bf16_gemm_nt(x, w, out)
        else:
            torch.mm(x, w.T, out=out)

    def _bf16_fp32_mm(
        self, x: torch.Tensor, w: torch.Tensor, out_fp32: torch.Tensor
    ) -> None:
        if (
            self._dg_bf16_fp32_gemm_nt is not None
            and x.is_contiguous()
            and w.is_contiguous()
            and w.shape[0] % 2 == 0
            and w.shape[1] % 16 == 0
        ):
            self._dg_bf16_fp32_gemm_nt(x, w, out_fp32)
        elif self._mm_dtype_out_ok:
            torch.mm(x, w.T, out_dtype=torch.float32, out=out_fp32)
        else:
            out_fp32.copy_(torch.mm(x, w.T, out_dtype=torch.float32))

    def hc_norm_output_buffer(self, m_local: int) -> torch.Tensor:
        return self.symm_hc_x.tensor[self._hc_slot][:m_local]

    def linear_into_rs_buffer(
        self, x: torch.Tensor, weight: torch.Tensor
    ) -> torch.Tensor:
        buf = self.symm_rs_in.tensor[self._rs_slot][: int(x.shape[0])]
        self._bf16_mm(x.contiguous(), weight, buf)
        return buf

    def hc_combine_apply_norm(
        self,
        block_out: torch.Tensor,
        residual: torch.Tensor,
        normed_in: torch.Tensor,
        inject_weight: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        m_local, slot = int(residual.shape[0]), self._hc_slot
        combined = torch.empty_like(residual)
        out_slice = self.buf_hc_x_slice[: self.n_local * m_local]
        self.ext.hc_combine_apply_norm_alltoall(
            *self._b(slot * 3, m_local),
            self.symm_hc_x.peer_ptrs[slot],
            block_out,
            residual,
            normed_in,
            inject_weight,
            weight,
            combined,
            out_slice,
            float(eps),
            self.ws.max_cta,
        )
        self._hc_alltoall_done_slot = slot
        self._hc_alltoall_done_m = m_local
        return combined, self.symm_hc_x.tensor[slot][:m_local]

    def reduce_scatter_hc_combine_apply_norm(
        self,
        block_out_full: torch.Tensor,
        residual: torch.Tensor,
        normed_in: torch.Tensor,
        inject_weight: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.has_rs_fusion
        m_total = int(block_out_full.shape[0])
        m_local = m_total // self.tp_size
        rs_slot = self._rs_slot
        self._rs_slot ^= 1
        buf = self.symm_rs_in.tensor[rs_slot][:m_total]
        if block_out_full.data_ptr() != buf.data_ptr():
            buf.copy_(block_out_full)
        red_fp32 = self.symm_inter_rs.tensor[rs_slot][: self.n_nodes * m_local]
        self.ext.reduce_scatter_intra_fp32(
            *self._b(12 + rs_slot, m_local),
            self.symm_rs_in.peer_ptrs[rs_slot],
            red_fp32,
            self.ws.max_cta_rs,
        )
        inter_slot = _BUCKET_BY_M_LOCAL[m_local] * 4 + rs_slot
        hc_slot = self._hc_slot
        combined = torch.empty_like(residual)
        out_slice = self.buf_hc_x_slice[: self.n_local * m_local]
        self.ext.rs_hc_combine_apply_norm_alltoall(
            *self.inter_barrier.args(inter_slot),
            self.symm_inter_rs.peer_ptrs[rs_slot],
            self.ws.node_rank * m_local,
            *self._b(hc_slot * 3, m_local),
            self.symm_hc_x.peer_ptrs[hc_slot],
            residual,
            normed_in,
            inject_weight,
            weight,
            combined,
            out_slice,
            float(eps),
            self.ws.max_cta,
        )
        self._hc_alltoall_done_slot = hc_slot
        self._hc_alltoall_done_m = m_local
        return combined, self.symm_hc_x.tensor[hc_slot][:m_local]

    def hc_mix(
        self, x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
    ) -> torch.Tensor:
        m_local = int(x.shape[0])
        mn = self.n_local * m_local
        slot = self._hc_slot
        self._hc_slot ^= 1
        already_a2a = (
            self._hc_alltoall_done_slot == slot
            and self._hc_alltoall_done_m == m_local
            and x.data_ptr() == self.symm_hc_x.tensor[slot].data_ptr()
        )
        self._hc_alltoall_done_slot = -1
        self._hc_alltoall_done_m = 0
        x_slice = self.buf_hc_x_slice[:mn]
        if not already_a2a:
            nocopy = 1 if x.data_ptr() == self.symm_hc_x.tensor[slot].data_ptr() else 0
            self.ext.hc_alltoall(
                *self._b(slot * 3, m_local),
                self.symm_hc_x.peer_ptrs[slot],
                x,
                x_slice,
                nocopy,
                self.ws.max_cta,
            )
        w_dn = self._w(
            "hc_dn",
            w_down,
            lambda: w_down.index_select(1, self._hc_idx_cols).contiguous(),
        )
        w_u = self._w(
            "hc_up", w_up, lambda: w_up.index_select(0, self._hc_idx_cols).contiguous()
        )
        self._bf16_fp32_mm(x_slice, w_dn, self.symm_hc_p_fp32.tensor[slot][:mn])
        h_bf16, gates_fp32 = self.buf_hc_h_bf16[:mn], self.buf_hc_gates_fp32[:mn]
        self.ext.hc_reduce_silu(
            *self._b(slot * 3 + 1, m_local),
            self.symm_hc_p_fp32.peer_ptrs[slot],
            h_bf16,
            self.ws.max_cta_rs,
        )
        self._bf16_fp32_mm(h_bf16, w_u, gates_fp32)
        out = x.new_empty((m_local, self.hidden_size))
        self.ext.hc_mix_epilogue_gather(
            *self._b(slot * 3 + 2, m_local),
            self.symm_hc_out.peer_ptrs[slot],
            gates_fp32,
            x_slice,
            out,
            self.ws.max_cta,
        )
        return out

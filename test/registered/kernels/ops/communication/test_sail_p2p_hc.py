"""2-GPU PPU numerical & CUDA-graph replay unit tests for SailP2PHcOps.

Run via torchrun on a PPU node:
    torchrun --nproc_per_node=2 test/registered/kernels/ops/communication/test_sail_p2p_hc.py
"""

from __future__ import annotations

import atexit
import math
import os
import sys
import unittest

import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.ops.communication.sail_p2p_hc import SailP2PHcOps
from sglang.srt.distributed.device_communicators.sail_symm_workspace import (
    get_sail_symm_workspace,
    unsupported_parallel_reason,
)
from sglang.srt.model_executor.cuda_graph_config import default_cuda_graph_config
from sglang.srt.runtime_context import SpawnRanks, get_context, get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(
    est_time=60,
    suite="extra-test-1-gpu-ppu",
    disabled="Requires 2 PPU GPUs; run via torchrun --nproc_per_node=2",
)

HIDDEN = 8192
HC = 4
R = 1024
EPS = 1e-6
TEST_BUCKETS = (1, 4)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        torch.nn.functional.cosine_similarity(
            a.float().reshape(-1), b.float().reshape(-1), dim=0
        ).item()
    )


def _ref_hc_mix(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    xf = x.float()
    p = xf @ w_down.float().T
    h = torch.nn.functional.silu(p / HC)
    g = torch.sigmoid(h @ w_up.float().T)
    mixed = (g.view(x.shape[0], HC, HIDDEN) * xf.view(x.shape[0], HC, HIDDEN)).sum(
        dim=1
    ) / HC
    return mixed.to(torch.bfloat16)


def _ref_combine_norm(
    block_out: torch.Tensor,
    residual: torch.Tensor,
    normed_in: torch.Tensor,
    inject_w: torch.Tensor,
    rms_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    gate = 2.0 * torch.sigmoid((normed_in.float() @ inject_w.float().T) / HC)
    combined = (
        residual.float().view(-1, HC, HIDDEN)
        + gate.unsqueeze(-1) * block_out.float().unsqueeze(1)
    ).to(torch.bfloat16)
    cf = combined.float()
    rms = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + EPS)
    normed = (cf * rms * (1.0 + rms_w.float().view(1, HC, HIDDEN))).to(torch.bfloat16)
    return combined.view(-1, HC * HIDDEN), normed.view(-1, HC * HIDDEN)


def _init_dist() -> tuple[int, int, int]:
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        atexit.register(dist.destroy_process_group)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    if ps._WORLD is None:
        server_args = ServerArgs(
            model_path="dummy",
            tp_size=world_size,
            disable_custom_all_reduce=True,
        )
        publish(
            server_args,
            role="test",
            ranks=SpawnRanks(world_rank=rank, gpu_id=local_rank),
        )
        ps._WORLD = ps.init_world_group(
            ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
        )
        ps._TP = ps.init_model_parallel_group(
            group_ranks=[list(range(world_size))],
            local_rank=local_rank,
            backend="nccl",
            use_custom_allreduce=False,
        )
        get_context().override("test", cuda_graph_config=default_cuda_graph_config())
        get_parallel().override_permanently(
            world_group=ps._WORLD,
            tp_group=ps._TP,
            attn_tp_group=ps._TP,
            attn_tp_rank=rank,
            attn_tp_size=world_size,
            attn_dp_size=1,
            attn_cp_size=1,
            attn_dcp_size=1,
        )
    return rank, world_size, local_rank


class TestSailP2PHc(CustomTestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (torch.cuda.is_available() and is_sail() and get_device_sm() == 89):
            raise unittest.SkipTest("Requires SAIL SM89 PPU hardware")
        if int(os.environ.get("WORLD_SIZE", "1")) < 2:
            raise unittest.SkipTest("Requires >=2 PPU GPUs launched via torchrun")
        cls.rank, cls.world_size, cls.local_rank = _init_dist()
        cls.device = torch.device("cuda", cls.local_rank)
        cls.ws = get_sail_symm_workspace(cls.device)
        assert cls.ws is not None, (
            f"SailSymmWorkspace init failed: {unsupported_parallel_reason()}"
        )
        cls.ops = SailP2PHcOps(cls.ws, HIDDEN, HC, R, enable_deep_gemm=True)
        cls.ops_torch = SailP2PHcOps(cls.ws, HIDDEN, HC, R, enable_deep_gemm=False)

    def test_hc_mix_and_fallback_buckets(self) -> None:
        torch.manual_seed(42)
        w_down = (
            torch.randn((R, HC * HIDDEN), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        w_up = (
            torch.randn((HC * HIDDEN, R), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        for ops in (self.ops, self.ops_torch):
            for m_local in TEST_BUCKETS:
                x = torch.randn(
                    (m_local, HC * HIDDEN), dtype=torch.bfloat16, device=self.device
                )
                out = ops.hc_mix(x, w_down, w_up)
                ref = _ref_hc_mix(x, w_down, w_up)
                self.assertGreaterEqual(_cos_sim(out, ref), 0.9999)
                self.assertLessEqual(
                    (out.float() - ref.float()).abs().max().item(), 0.05
                )

    def test_hc_combine_apply_norm_and_rs_buckets(self) -> None:
        torch.manual_seed(123)
        inject_w = (
            torch.randn((HC, HC * HIDDEN), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        rms_w = (
            torch.randn((HC * HIDDEN,), dtype=torch.bfloat16, device=self.device) * 0.1
        )
        for m_local in TEST_BUCKETS:
            residual = torch.randn(
                (m_local, HC * HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            normed_in = torch.randn(
                (m_local, HC * HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            block_out = torch.randn(
                (m_local, HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            comb, normed = self.ops.hc_combine_apply_norm(
                block_out, residual, normed_in, inject_w, rms_w, EPS
            )
            ref_comb, ref_norm = _ref_combine_norm(
                block_out, residual, normed_in, inject_w, rms_w
            )
            self.assertGreaterEqual(_cos_sim(comb, ref_comb), 0.99999)
            self.assertGreaterEqual(_cos_sim(normed, ref_norm), 0.9999)

            if self.ws.n_nodes == 1 or self.ws.has_inter_mnnvl:
                self.assertTrue(self.ops.has_rs_fusion)
            if self.ops.has_rs_fusion:
                m_total = m_local * self.world_size
                x_attn = (
                    torch.randn(
                        (m_total, HIDDEN // self.world_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    * 0.1
                )
                w_oproj = torch.randn(
                    (HIDDEN, HIDDEN // self.world_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                ) / math.sqrt(HIDDEN)
                rs_in = self.ops.linear_into_rs_buffer(x_attn, w_oproj)
                rs_comb, rs_norm = self.ops.reduce_scatter_hc_combine_apply_norm(
                    rs_in, residual, normed_in, inject_w, rms_w, EPS
                )
                full_out = x_attn.float() @ w_oproj.float().T
                dist.all_reduce(full_out)
                local_out = full_out[
                    self.rank * m_local : (self.rank + 1) * m_local
                ].to(torch.bfloat16)
                ref_rs_comb, ref_rs_norm = _ref_combine_norm(
                    local_out, residual, normed_in, inject_w, rms_w
                )
                self.assertGreaterEqual(_cos_sim(rs_comb, ref_rs_comb), 0.9999)
                self.assertGreaterEqual(_cos_sim(rs_norm, ref_rs_norm), 0.9999)

    def test_cuda_graph_alternating_bucket_replay(self) -> None:
        torch.manual_seed(999)
        w_down = (
            torch.randn((R, HC * HIDDEN), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        w_up = (
            torch.randn((HC * HIDDEN, R), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        inject_w = (
            torch.randn((HC, HC * HIDDEN), dtype=torch.bfloat16, device=self.device)
            * 0.02
        )
        rms_w = (
            torch.randn((HC * HIDDEN,), dtype=torch.bfloat16, device=self.device) * 0.1
        )
        w_oproj = torch.randn(
            (HIDDEN, HIDDEN // self.world_size),
            dtype=torch.bfloat16,
            device=self.device,
        ) / math.sqrt(HIDDEN)

        graphs = {}
        inputs = {}
        outputs = {}
        for m_local in TEST_BUCKETS:
            x_in = torch.randn(
                (m_local, HC * HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            residual = torch.randn(
                (m_local, HC * HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            block_out = torch.randn(
                (m_local, HIDDEN), dtype=torch.bfloat16, device=self.device
            )
            x_attn = (
                torch.randn(
                    (m_local * self.world_size, HIDDEN // self.world_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                * 0.1
            )
            inputs[m_local] = (x_in, residual, block_out, x_attn)

            def _step():
                h = x_in
                r = residual
                m = None
                for _ in range(2):
                    m = self.ops.hc_mix(h, w_down, w_up)
                    r, h = self.ops.hc_combine_apply_norm(
                        block_out, r, h, inject_w, rms_w, EPS
                    )
                    m = self.ops.hc_mix(h, w_down, w_up)
                    if self.ops.has_rs_fusion:
                        rs_in = self.ops.linear_into_rs_buffer(x_attn, w_oproj)
                        r, h = self.ops.reduce_scatter_hc_combine_apply_norm(
                            rs_in, r, h, inject_w, rms_w, EPS
                        )
                return m, r, h.clone()

            _step()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_tensors = _step()
            graphs[m_local] = g
            outputs[m_local] = out_tensors

        baselines = {}
        for m_local in TEST_BUCKETS:
            graphs[m_local].replay()
            torch.cuda.synchronize()
            baselines[m_local] = tuple(t.clone() for t in outputs[m_local])

        for _ in range(10):
            for m_local in TEST_BUCKETS:
                graphs[m_local].replay()
        torch.cuda.synchronize()

        for m_local in TEST_BUCKETS:
            for idx, (cur, base) in enumerate(
                zip(outputs[m_local], baselines[m_local])
            ):
                self.assertTrue(
                    torch.equal(cur, base),
                    f"m_local={m_local} out_idx={idx} max_diff={(cur.float() - base.float()).abs().max().item()}",
                )


if __name__ == "__main__":
    # Cleanly strip rank-specific verbosity so all torchrun workers exit 0.
    rank = int(os.environ.get("RANK", "0"))
    runner = unittest.TextTestRunner(
        stream=sys.stdout if rank == 0 else open(os.devnull, "w"),
        verbosity=2 if rank == 0 else 0,
    )
    unittest.main(testRunner=runner)

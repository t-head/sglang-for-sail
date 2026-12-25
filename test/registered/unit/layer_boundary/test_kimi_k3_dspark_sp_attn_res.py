"""Multi-rank CUDA Graph collective parity for sharded Kimi-K3 DSPARK captures."""

import socket
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attn_residual import AttnResidual, aggregate_stream
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
)
from sglang.srt.models import kimi_k3
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=30, stage="base-c", runner_config="4-gpu-b200")
register_ppu_ci(est_time=60, suite="extra-test-4-gpu-ppu")

_WORLD_SIZE = 2


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ScoreProj(torch.nn.Module):
    def __init__(self, weight: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)

    def forward(self, x: torch.Tensor):
        return torch.nn.functional.linear(x, self.weight), None


class _ScoreNorm(torch.nn.Module):
    def __init__(self, weight: torch.Tensor, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv * self.weight.float()).to(x.dtype)


def _worker_dspark_sp_attn_res_graph(rank: int, port: int) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    try:
        init_distributed_environment(
            world_size=_WORLD_SIZE,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        publish_build_topology(tp_size=_WORLD_SIZE, world_rank=rank)
        _run_dspark_sp_attn_res_graph(rank, device)
        dist.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


def _run_dspark_sp_attn_res_graph(rank: int, device: torch.device) -> None:
    initialize_model_parallel()

    total_rows, hidden, num_blocks, nvb = 32, 128, 4, 2
    shard_rows = total_rows // _WORLD_SIZE
    r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)

    gen = torch.Generator(device="cpu").manual_seed(17)
    proj_w = (torch.randn(1, hidden, generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    norm_w = (torch.randn(hidden, generator=gen) * 0.1 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    score_proj = _ScoreProj(proj_w)
    score_norm = _ScoreNorm(norm_w)

    full_hidden_init = torch.randn(
        total_rows, hidden, generator=gen, dtype=torch.bfloat16
    ).to(device)
    full_bank_init = torch.randn(
        total_rows, num_blocks, hidden, generator=gen, dtype=torch.bfloat16
    ).to(device)

    bank = AttnBank()
    ar = AttnResidual(full_hidden_init, num_blocks)
    ar.block_residual.fill_(float("nan"))
    ar.block_residual[r_slice].copy_(full_bank_init[r_slice])
    ar.num_valid_blocks = nvb
    ar.written_on_slice = True
    bank.current = ar

    local_hidden = full_hidden_init[r_slice].clone()
    final_read = AttnBankOutputRead(bank, score_proj, score_norm, score_norm)
    fake_model = SimpleNamespace(
        end_layer=4,
        layers=[
            None,
            None,
            SimpleNamespace(
                self_attention_res_proj=score_proj,
                self_attention_res_norm=score_norm,
                prev_valid_blocks=nvb,
            ),
        ],
        attn_bank=bank,
        carries_bank_slices=True,
        _final_read=final_read,
    )
    forward_batch = SimpleNamespace()

    with (
        envs.SGLANG_K3_SP_ATTN_RES.override(True),
        patch.object(kimi_k3.residual_batch, "snapshot", side_effect=lambda h, fb: h),
        patch.object(kimi_k3, "_is_gfx95", False),
    ):
        # Warmup and capture on the same non-default stream so the collective
        # communicator initializes its stream resources outside graph capture.
        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            eager_out = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 1, local_hidden, forward_batch
            )
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        expected_init = aggregate_stream(
            full_hidden_init, full_bank_init, nvb, score_proj, score_norm
        )
        assert eager_out.shape == (total_rows, hidden)
        torch.testing.assert_close(eager_out, expected_init, rtol=0, atol=0)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured_out = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 1, local_hidden, forward_batch
            )
        torch.cuda.synchronize()

        for step in range(3):
            step_gen = torch.Generator(device="cpu").manual_seed(100 + step)
            full_h = torch.randn(
                total_rows, hidden, generator=step_gen, dtype=torch.bfloat16
            ).to(device)
            full_b = torch.randn(
                total_rows,
                num_blocks,
                hidden,
                generator=step_gen,
                dtype=torch.bfloat16,
            ).to(device)
            local_hidden.copy_(full_h[r_slice])
            ar.block_residual.fill_(float("nan"))
            ar.block_residual[r_slice].copy_(full_b[r_slice])

            graph.replay()
            torch.cuda.synchronize()

            expected = aggregate_stream(full_h, full_b, nvb, score_proj, score_norm)
            assert captured_out.shape == (total_rows, hidden)
            torch.testing.assert_close(captured_out, expected, rtol=0, atol=0)

        graph.reset()


@unittest.skipIf(
    not torch.cuda.is_available() or torch.cuda.device_count() < _WORLD_SIZE,
    f"requires at least {_WORLD_SIZE} CUDA/PPU devices",
)
class TestKimiK3DSParkSpAttnResMultiRank(CustomTestCase):
    def test_sharded_dspark_capture_collective_cuda_graph_replay(self):
        port = _free_port()
        mp.spawn(
            _worker_dspark_sp_attn_res_graph,
            args=(port,),
            nprocs=_WORLD_SIZE,
            join=True,
        )


if __name__ == "__main__":
    unittest.main()

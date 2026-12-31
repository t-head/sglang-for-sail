"""Multi-rank CUDA Graph collective parity for sharded Kimi-K3 DSPARK captures."""

import os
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
from sglang.srt.layers import attn_residual
from sglang.srt.layers.attn_residual import (
    AttnResidual,
    aggregate_stream,
    aggregate_stream_torch,
)
from sglang.srt.layers.aux_hidden_states import AuxHiddenStatePacker
from sglang.srt.layers.layer_boundary.residual.attn_bank import (
    AttnBank,
    AttnBankOutputRead,
)
from sglang.srt.models import dflash, kimi_k3
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=30, stage="base-c", runner_config="4-gpu-b200")
register_ppu_ci(est_time=60, suite="extra-test-4-gpu-ppu")

_WORLD_SIZE = 2
_PROD_HIDDEN_SIZE = 7168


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


def _run_dspark_sp_attn_res_graph_for_hidden(
    rank: int,
    device: torch.device,
    capture_stream: torch.cuda.Stream,
    hidden: int,
) -> None:
    total_rows, num_blocks, nvb = 32, 4, 2
    shard_rows = total_rows // _WORLD_SIZE
    r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)

    gen = torch.Generator(device="cpu").manual_seed(17 + hidden)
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

    mix_fused_calls = 0
    orig_mix_fused = attn_residual._mix_fused

    def _counted_mix_fused(*args, **kwargs):
        nonlocal mix_fused_calls
        mix_fused_calls += 1
        return orig_mix_fused(*args, **kwargs)

    with (
        envs.SGLANG_K3_SP_ATTN_RES.override(True),
        patch.object(kimi_k3.residual_batch, "snapshot", side_effect=lambda h, fb: h),
        patch.object(kimi_k3, "_is_gfx95", False),
        patch.object(attn_residual, "_mix_fused", side_effect=_counted_mix_fused),
    ):
        # Warmup and capture on the same non-default stream so the collective
        # communicator initializes its stream resources outside graph capture.
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(capture_stream):
            eager_out = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 1, local_hidden, forward_batch
            )
        torch.cuda.current_stream().wait_stream(capture_stream)
        torch.cuda.synchronize()

        if hidden == _PROD_HIDDEN_SIZE and torch.version.hip is None:
            assert mix_fused_calls > 0, (
                "hidden=7168 must exercise production Triton _mix_fused path"
            )

        expected_init = aggregate_stream(
            full_hidden_init, full_bank_init, nvb, score_proj, score_norm
        )
        assert eager_out.shape == (total_rows, hidden)
        torch.testing.assert_close(eager_out, expected_init, rtol=0, atol=0)
        if hidden == _PROD_HIDDEN_SIZE:
            expected_init_ref = aggregate_stream_torch(
                full_hidden_init, full_bank_init, nvb, score_proj, score_norm
            )
            torch.testing.assert_close(
                eager_out, expected_init_ref, rtol=2e-2, atol=4e-2
            )

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            captured_out = kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 1, local_hidden, forward_batch
            )
        torch.cuda.synchronize()

        for step in range(3):
            step_gen = torch.Generator(device="cpu").manual_seed(100 + hidden + step)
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
            if hidden == _PROD_HIDDEN_SIZE:
                expected_ref = aggregate_stream_torch(
                    full_h, full_b, nvb, score_proj, score_norm
                )
                torch.testing.assert_close(
                    captured_out, expected_ref, rtol=2e-2, atol=4e-2
                )

        graph.reset()


def _run_dspark_sp_attn_res_graph(rank: int, device: torch.device) -> None:
    initialize_model_parallel()
    capture_stream = torch.cuda.Stream()
    # Cover both the eager fallback (hidden=128 < _BLOCK_H) and the production
    # Triton _mix_fused aggregation path (hidden=7168 == 7 * _BLOCK_H).
    for hidden in (128, _PROD_HIDDEN_SIZE):
        _run_dspark_sp_attn_res_graph_for_hidden(rank, device, capture_stream, hidden)


def _worker_deferred_gather_pre_proj_graph(rank: int, port: int) -> None:
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(_WORLD_SIZE)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    try:
        init_distributed_environment(
            world_size=_WORLD_SIZE,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        publish_build_topology(tp_size=_WORLD_SIZE, world_rank=rank)
        _run_deferred_gather_pre_proj_graph(rank, device)
        dist.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


def _run_deferred_gather_pre_proj_graph_for_hidden(
    rank: int,
    device: torch.device,
    capture_stream: torch.cuda.Stream,
    hidden: int,
    draft_narrow_width: int,
) -> None:
    total_rows, num_blocks, nvb = 32, 4, 2
    num_captures = 2
    shard_rows = total_rows // _WORLD_SIZE
    r_slice = slice(rank * shard_rows, (rank + 1) * shard_rows)

    gen = torch.Generator(device="cpu").manual_seed(41 + hidden)
    proj_w = (torch.randn(1, hidden, generator=gen) * 0.05).to(
        device=device, dtype=torch.bfloat16
    )
    norm_w = (torch.randn(hidden, generator=gen) * 0.1 + 1.0).to(
        device=device, dtype=torch.bfloat16
    )
    score_proj = _ScoreProj(proj_w)
    score_norm = _ScoreNorm(norm_w)

    def _make_draft(draft_hidden: int):
        draft = dflash.DFlashDraftModel.__new__(dflash.DFlashDraftModel)
        torch.nn.Module.__init__(draft)
        draft.config = SimpleNamespace(hidden_size=draft_hidden)
        draft.num_context_features = num_captures
        draft.fc_tp_columns = None
        draft.quantizable = False
        draft.shards_context_fc = False
        fc = torch.nn.Linear(num_captures * hidden, draft_hidden, bias=False)
        with torch.no_grad():
            fc.weight.copy_(
                torch.randn(draft_hidden, num_captures * hidden, generator=gen) * 0.05
            )
        draft.fc = fc.to(device=device, dtype=torch.bfloat16)
        draft.hidden_norm = _ScoreNorm(
            (torch.randn(draft_hidden, generator=gen) * 0.1 + 1.0).to(
                device=device, dtype=torch.bfloat16
            )
        )
        return draft

    draft_same = _make_draft(hidden)
    draft_narrow = _make_draft(draft_narrow_width)

    full_h0_init = torch.randn(
        total_rows, hidden, generator=gen, dtype=torch.bfloat16
    ).to(device)
    full_h1_init = torch.randn(
        total_rows, hidden, generator=gen, dtype=torch.bfloat16
    ).to(device)
    full_b_init = torch.randn(
        total_rows, num_blocks, hidden, generator=gen, dtype=torch.bfloat16
    ).to(device)

    bank = AttnBank()
    ar = AttnResidual(full_h0_init, num_blocks)
    ar.block_residual.fill_(float("nan"))
    ar.block_residual[r_slice].copy_(full_b_init[r_slice])
    ar.num_valid_blocks = nvb
    ar.written_on_slice = True
    bank.current = ar

    # Mix unsharded dense layer 0 + sharded SP-MoE layer 1.
    full_h0 = full_h0_init.clone()
    local_h1 = full_h1_init[r_slice].clone()
    final_read = AttnBankOutputRead(bank, score_proj, score_norm, score_norm)
    fake_model = SimpleNamespace(
        config=SimpleNamespace(hidden_size=hidden),
        end_layer=4,
        layers=[
            None,
            SimpleNamespace(
                self_attention_res_proj=score_proj,
                self_attention_res_norm=score_norm,
                prev_valid_blocks=nvb,
            ),
            SimpleNamespace(
                self_attention_res_proj=score_proj,
                self_attention_res_norm=score_norm,
                prev_valid_blocks=nvb,
            ),
        ],
        attn_bank=bank,
        carries_bank_slices=True,
        _final_read=final_read,
        _target_hidden_projector=draft_same.project_target_hidden,
        _projected_aux_width=hidden,
    )

    def _run_deferred_step(static_buf):
        packer = AuxHiddenStatePacker(num_captures)
        fb = SimpleNamespace(aux_hidden_states_buffer=static_buf)
        packer.append(
            kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 0, full_h0, fb, local_rows=r_slice, defer_gather=True
            )
        )
        packer.append(
            kimi_k3.KimiK3LinearModel._dspark_capture_stream(
                fake_model, 1, local_h1, fb, local_rows=r_slice, defer_gather=True
            )
        )
        return kimi_k3.KimiK3LinearModel._finalize_projected_aux_hidden_states(
            fake_model, packer.finalize(), forward_batch=fb, gather=True
        )

    def _reference(fh0, fh1, fb_bank, proj_fn):
        c0 = aggregate_stream(fh0, fb_bank, nvb, score_proj, score_norm)
        c1 = aggregate_stream(fh1, fb_bank, nvb, score_proj, score_norm)
        return proj_fn(torch.cat([c0, c1], dim=-1))

    mix_fused_calls = 0
    orig_mix_fused = attn_residual._mix_fused

    def _counted_mix_fused(*args, **kwargs):
        nonlocal mix_fused_calls
        mix_fused_calls += 1
        return orig_mix_fused(*args, **kwargs)

    with (
        envs.SGLANG_K3_SP_ATTN_RES.override(True),
        patch.object(kimi_k3.residual_batch, "snapshot", side_effect=lambda h, fb: h),
        patch.object(kimi_k3, "_is_gfx95", False),
        patch.object(attn_residual, "_mix_fused", side_effect=_counted_mix_fused),
    ):
        # Verify both target-width (draft_H == H via _final_read._gather) and
        # distinct-width (draft_H != H via layer_boundary_ops.attn_tp_gather).
        for case_idx, (draft_mod, width) in enumerate(
            [(draft_same, hidden), (draft_narrow, draft_narrow_width)]
        ):
            fake_model._target_hidden_projector = draft_mod.project_target_hidden
            fake_model._projected_aux_width = width
            static_buf = torch.empty(
                (total_rows, width), dtype=torch.bfloat16, device=device
            )
            full_h0.copy_(full_h0_init)
            local_h1.copy_(full_h1_init[r_slice])
            ar.block_residual.fill_(float("nan"))
            ar.block_residual[r_slice].copy_(full_b_init[r_slice])

            before_calls = mix_fused_calls
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                out_eager = _run_deferred_step(static_buf)
            torch.cuda.current_stream().wait_stream(capture_stream)
            torch.cuda.synchronize()
            assert out_eager is static_buf
            if hidden == _PROD_HIDDEN_SIZE and torch.version.hip is None:
                assert mix_fused_calls - before_calls == num_captures, (
                    "hidden=7168 must exercise production Triton _mix_fused "
                    "for every captured layer"
                )
            torch.testing.assert_close(
                static_buf,
                _reference(
                    full_h0_init,
                    full_h1_init,
                    full_b_init,
                    draft_mod.project_target_hidden,
                ),
                rtol=1e-2,
                atol=1e-2,
            )

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=capture_stream):
                out_g = _run_deferred_step(static_buf)
            torch.cuda.synchronize()
            assert out_g is static_buf

            for step in range(2):
                sg = torch.Generator(device="cpu").manual_seed(
                    200 + hidden + case_idx * 100 + step
                )
                fh0 = torch.randn(
                    total_rows, hidden, generator=sg, dtype=torch.bfloat16
                ).to(device)
                fh1 = torch.randn(
                    total_rows, hidden, generator=sg, dtype=torch.bfloat16
                ).to(device)
                fb_b = torch.randn(
                    total_rows, num_blocks, hidden, generator=sg, dtype=torch.bfloat16
                ).to(device)
                full_h0.copy_(fh0)
                local_h1.copy_(fh1[r_slice])
                ar.block_residual.fill_(float("nan"))
                ar.block_residual[r_slice].copy_(fb_b[r_slice])
                g.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(
                    static_buf,
                    _reference(fh0, fh1, fb_b, draft_mod.project_target_hidden),
                    rtol=1e-2,
                    atol=1e-2,
                )
            g.reset()


def _run_deferred_gather_pre_proj_graph(rank: int, device: torch.device) -> None:
    initialize_model_parallel()
    capture_stream = torch.cuda.Stream()
    # Cover both the eager fallback (hidden=128) and the production Triton
    # _mix_fused aggregation path (hidden=7168).
    for hidden, draft_narrow_width in ((128, 96), (_PROD_HIDDEN_SIZE, 256)):
        _run_deferred_gather_pre_proj_graph_for_hidden(
            rank, device, capture_stream, hidden, draft_narrow_width
        )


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

    def test_deferred_gather_pre_projection_cuda_graph_replay(self):
        port = _free_port()
        mp.spawn(
            _worker_deferred_gather_pre_proj_graph,
            args=(port,),
            nprocs=_WORLD_SIZE,
            join=True,
        )


if __name__ == "__main__":
    unittest.main()

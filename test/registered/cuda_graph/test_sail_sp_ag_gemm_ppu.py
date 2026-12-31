"""Multi-rank PPU CUDA Graph and numerical parity tests for Sail SP AllGather+GEMM."""

import os
import socket
import unittest

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.deep_gemm_wrapper import (
    fp8_channelwise_all_gather_gemm_nt,
    gemm_nt_f8f8bf16,
    has_deep_gemm_bf16_ag_gemm,
    has_deep_gemm_bf16_gemm_rs,
    has_deep_gemm_fp8_ag_gemm,
    try_bf16_all_gather_gemm_nt,
    try_bf16_gemm_nt_reduce_scatter,
)
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_ppu_ci(est_time=60, suite="extra-test-4-gpu-ppu")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank: int, world_size: int, port: int):
    os.environ["SGLANG_JIT_DEEPGEMM_PRECOMPILE"] = "0"
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
    )
    publish_build_topology(tp_size=world_size, world_rank=rank)
    initialize_model_parallel()
    tp_group = get_parallel().tp_group

    try:
        K = 7168
        N_local = 6400 // (8 // world_size)
        # Ensure N_local is 128-aligned and even.
        N_local = max(256, (N_local // 128) * 128)

        torch.manual_seed(100 + rank)
        w_bf16 = (
            torch.randn((N_local, K), device="cuda", dtype=torch.bfloat16) * 0.02
        ).contiguous()
        w_fp8, w_scale = sglang_per_token_quant_fp8(w_bf16)

        def ref_fp8(x_shard):
            m_global = x_shard.shape[0] * world_size
            x_full = x_shard.new_empty((m_global, K))
            tp_group.all_gather_into_tensor(x_full, x_shard.contiguous())
            ref_out = x_shard.new_empty((m_global, N_local))
            gemm_nt_f8f8bf16(
                sglang_per_token_quant_fp8(x_full), (w_fp8, w_scale), ref_out
            )
            return ref_out

        # 1. Path A (Decode M=160) capture-mode warmup + CUDA Graph capture + multi-step replay.
        M_dec = 160
        assert M_dec % world_size == 0
        m_local = M_dec // world_size
        x_buf = (
            torch.randn((m_local, K), device="cuda", dtype=torch.bfloat16) * 0.5
        ).contiguous()
        out_buf = torch.empty((M_dec, N_local), device="cuda", dtype=torch.bfloat16)

        with model_capture_mode():
            # Warmup outside graph capture (allocates fixed-shape workspace under capture mode).
            for _ in range(2):
                fp8_channelwise_all_gather_gemm_nt(
                    x_buf, (w_fp8, w_scale), out_buf, group=tp_group
                )
            torch.cuda.synchronize()
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fp8_channelwise_all_gather_gemm_nt(
                    x_buf, (w_fp8, w_scale), out_buf, group=tp_group
                )

        for step in range(3):
            torch.manual_seed(1000 + step * 17 + rank)
            x_buf.copy_(
                torch.randn((m_local, K), device="cuda", dtype=torch.bfloat16) * 0.5
            )
            g.replay()
            torch.cuda.synchronize()
            ref = ref_fp8(x_buf)
            assert not torch.isnan(out_buf).any() and not torch.isinf(out_buf).any()
            cos = torch.nn.functional.cosine_similarity(
                out_buf.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            assert cos >= 0.9999, f"Decode CUDA Graph step={step} cos={cos}"
            if not has_deep_gemm_fp8_ag_gemm():
                assert torch.equal(out_buf, ref)
        del g

        # 2. Path B (M >= 512) inside CUDA Graph capture (exercises uint8 view under pynccl)
        #    as well as eager Prefill (M=1024, M=4096) — must be bit-exact.
        M_pathb_cg = 512
        x_b_cg = (
            torch.randn(
                (M_pathb_cg // world_size, K), device="cuda", dtype=torch.bfloat16
            )
            * 0.5
        ).contiguous()
        out_b_cg = torch.empty(
            (M_pathb_cg, N_local), device="cuda", dtype=torch.bfloat16
        )
        for _ in range(2):
            fp8_channelwise_all_gather_gemm_nt(
                x_b_cg,
                (w_fp8, w_scale),
                out_b_cg,
                group=tp_group,
                allow_deep_gemm_inline=False,
            )
        torch.cuda.synchronize()
        dist.barrier()

        g_pathb = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_pathb):
            fp8_channelwise_all_gather_gemm_nt(
                x_b_cg,
                (w_fp8, w_scale),
                out_b_cg,
                group=tp_group,
                allow_deep_gemm_inline=False,
            )
        for step in range(3):
            torch.manual_seed(1500 + step * 23 + rank)
            x_b_cg.copy_(
                torch.randn(
                    (M_pathb_cg // world_size, K), device="cuda", dtype=torch.bfloat16
                )
                * 0.5
            )
            g_pathb.replay()
            torch.cuda.synchronize()
            ref_b_cg = ref_fp8(x_b_cg)
            assert torch.equal(out_b_cg, ref_b_cg), (
                f"Path B CUDA Graph step={step} max_diff="
                f"{(out_b_cg.float() - ref_b_cg.float()).abs().max().item()}"
            )
        del g_pathb

        for M_pre in (1024, 4096):
            torch.manual_seed(2000 + M_pre + rank)
            x_pre = (
                torch.randn(
                    (M_pre // world_size, K), device="cuda", dtype=torch.bfloat16
                )
                * 0.5
            ).contiguous()
            out_pre = torch.empty((M_pre, N_local), device="cuda", dtype=torch.bfloat16)
            fp8_channelwise_all_gather_gemm_nt(
                x_pre, (w_fp8, w_scale), out_pre, group=tp_group
            )
            ref_pre = ref_fp8(x_pre)
            torch.cuda.synchronize()
            assert torch.equal(out_pre, ref_pre), (
                f"Prefill Path B M={M_pre} max_diff={(out_pre.float() - ref_pre.float()).abs().max().item()}"
            )

        # 3. BF16 AG+GEMM: multi-layer (6 sequential layers sharing 1 workspace)
        #    inside ONE CUDA Graph + interleaved eager calls + unaligned Prefill M=2048.
        if has_deep_gemm_bf16_ag_gemm():
            num_layers = 6
            w_layers = [
                (
                    torch.randn((N_local, K), device="cuda", dtype=torch.bfloat16)
                    * 0.02
                ).contiguous()
                for _ in range(num_layers)
            ]
            M_ag_cg = 160
            x_ag_layers = [
                (
                    torch.randn(
                        (M_ag_cg // world_size, K), device="cuda", dtype=torch.bfloat16
                    )
                    * 0.5
                ).contiguous()
                for _ in range(num_layers)
            ]
            for _ in range(2):
                for x_l, w_l in zip(x_ag_layers, w_layers):
                    assert (
                        try_bf16_all_gather_gemm_nt(
                            x_l, w_l, group=tp_group, include_decode=True
                        )
                        is not None
                    )
            torch.cuda.synchronize()
            dist.barrier()

            g_ag = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_ag):
                outs_ag = [
                    try_bf16_all_gather_gemm_nt(
                        x_l, w_l, group=tp_group, include_decode=True
                    )
                    for x_l, w_l in zip(x_ag_layers, w_layers)
                ]
            assert all(o is not None for o in outs_ag)

            for step in range(3):
                for i, x_l in enumerate(x_ag_layers):
                    torch.manual_seed(3100 + step * 37 + i * 7 + rank)
                    x_l.copy_(
                        torch.randn(
                            (M_ag_cg // world_size, K),
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                        * 0.5
                    )
                g_ag.replay()
                torch.cuda.synchronize()
                for i, (x_l, w_l, o_l) in enumerate(
                    zip(x_ag_layers, w_layers, outs_ag)
                ):
                    x_full = x_l.new_empty((M_ag_cg, K))
                    tp_group.all_gather_into_tensor(x_full, x_l)
                    ref_l = torch.matmul(x_full, w_l.t())
                    cos = torch.nn.functional.cosine_similarity(
                        o_l.float().flatten(), ref_l.float().flatten(), dim=0
                    ).item()
                    assert cos >= 0.9999, (
                        f"BF16 AG+GEMM multi-layer CG step={step} layer={i} cos={cos}"
                    )
                # Interleave an eager prefill call on the same shared workspace.
                M_bf16 = 2048
                num_tokens = 2043
                torch.manual_seed(3000 + step + rank)
                x_b = (
                    torch.randn(
                        (M_bf16 // world_size, K), device="cuda", dtype=torch.bfloat16
                    )
                    * 0.5
                ).contiguous()
                out_b = try_bf16_all_gather_gemm_nt(
                    x_b, w_bf16, group=tp_group, num_tokens=num_tokens
                )
                assert out_b is not None and out_b.shape == (num_tokens, N_local)
                x_full = x_b.new_empty((M_bf16, K))
                tp_group.all_gather_into_tensor(x_full, x_b)
                ref_b = torch.matmul(x_full, w_bf16.t())[:num_tokens]
                torch.cuda.synchronize()
                cos = torch.nn.functional.cosine_similarity(
                    out_b.float().flatten(), ref_b.float().flatten(), dim=0
                ).item()
                assert cos >= 0.9999, f"BF16 AG+GEMM eager step={step} cos={cos}"
            del g_ag

        # 4. BF16 GEMM + ReduceScatter: multi-layer (6 sequential layers sharing 1 workspace)
        #    inside ONE CUDA Graph + interleaved eager Prefill M=4096 parity.
        if has_deep_gemm_bf16_gemm_rs():
            N_rs = 7168
            K_local_rs = 1536
            num_rs_layers = 6
            w_rs_layers = [
                (
                    torch.randn((N_rs, K_local_rs), device="cuda", dtype=torch.bfloat16)
                    * 0.02
                ).contiguous()
                for _ in range(num_rs_layers)
            ]

            def ref_rs(x_in, w_in):
                partial = torch.matmul(x_in, w_in.t()).contiguous()
                out_ref = partial.new_empty((x_in.shape[0] // world_size, N_rs))
                tp_group.reduce_scatter_tensor(out_ref, partial)
                return out_ref

            M_rs_cg = 64 * world_size
            x_rs_layers = [
                (
                    torch.randn(
                        (M_rs_cg, K_local_rs), device="cuda", dtype=torch.bfloat16
                    )
                    * 0.5
                ).contiguous()
                for _ in range(num_rs_layers)
            ]
            # Warmup outside CUDA Graph capture so the RS workspace is initialized.
            for _ in range(2):
                for x_l, w_l in zip(x_rs_layers, w_rs_layers):
                    assert (
                        try_bf16_gemm_nt_reduce_scatter(x_l, w_l, group=tp_group)
                        is not None
                    )
            torch.cuda.synchronize()
            dist.barrier()

            g_rs = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_rs):
                outs_rs = [
                    try_bf16_gemm_nt_reduce_scatter(x_l, w_l, group=tp_group)
                    for x_l, w_l in zip(x_rs_layers, w_rs_layers)
                ]
            assert all(o is not None for o in outs_rs)

            for step in range(3):
                for i, x_l in enumerate(x_rs_layers):
                    torch.manual_seed(5000 + step * 19 + i * 11 + rank)
                    x_l.copy_(
                        torch.randn(
                            (M_rs_cg, K_local_rs), device="cuda", dtype=torch.bfloat16
                        )
                        * 0.5
                    )
                g_rs.replay()
                torch.cuda.synchronize()
                for i, (x_l, w_l, o_l) in enumerate(
                    zip(x_rs_layers, w_rs_layers, outs_rs)
                ):
                    ref = ref_rs(x_l, w_l)
                    assert not torch.isnan(o_l).any() and not torch.isinf(o_l).any()
                    cos = torch.nn.functional.cosine_similarity(
                        o_l.float().flatten(), ref.float().flatten(), dim=0
                    ).item()
                    assert cos >= 0.9999, (
                        f"GEMM+RS multi-layer CG step={step} layer={i} cos={cos}"
                    )
                # Interleave eager Prefill M=4096 on the same shared RS workspace.
                torch.manual_seed(6000 + step + rank)
                x_rs_pf = (
                    torch.randn((4096, K_local_rs), device="cuda", dtype=torch.bfloat16)
                    * 0.5
                ).contiguous()
                out_rs_pf = try_bf16_gemm_nt_reduce_scatter(
                    x_rs_pf, w_rs_layers[0], group=tp_group
                )
                assert out_rs_pf is not None and out_rs_pf.shape == (
                    4096 // world_size,
                    N_rs,
                )
                ref_pf = ref_rs(x_rs_pf, w_rs_layers[0])
                torch.cuda.synchronize()
                cos_pf = torch.nn.functional.cosine_similarity(
                    out_rs_pf.float().flatten(), ref_pf.float().flatten(), dim=0
                ).item()
                assert cos_pf >= 0.9999, (
                    f"GEMM+RS Prefill M=4096 step={step} cos={cos_pf}"
                )
            del g_rs

        dist.barrier()
    finally:
        # destroy_model_parallel -> GroupCoordinator.destroy closes cached
        # DeepGEMM AG+GEMM / GEMM+RS workspaces before tearing down process groups.
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


@unittest.skipUnless(
    is_sail() and torch.cuda.is_available() and torch.cuda.device_count() >= 2,
    "Requires at least 2 Sail/PPU devices",
)
class TestSailSpAgGemmPPU(CustomTestCase):
    def test_tp2_cuda_graph_and_prefill_parity(self):
        port = _find_free_port()
        mp.spawn(_worker, args=(2, port), nprocs=2, join=True)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.cuda.device_count() >= 4,
        "Requires at least 4 Sail/PPU devices",
    )
    def test_tp4_cuda_graph_and_prefill_parity(self):
        port = _find_free_port()
        mp.spawn(_worker, args=(4, port), nprocs=4, join=True)


if __name__ == "__main__":
    unittest.main()

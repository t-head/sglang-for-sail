# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(
    est_time=180,
    suite="extra-test-4-gpu-ppu",
    disabled="Requires >= 4 PPU devices; multi-GPU PPU CI runner not yet enabled in pr-test-ppu-extra.yml",
)


def _worker_verify(rank: int, world_size: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

    from sglang.kernels.ops.communication.sail_ipc_collectives import (
        DEFAULT_TILES,
        MAX_ALLREDUCE_BYTES,
        PRELOAD_THREADS,
        REDUCE_DTYPE_TO_TAG,
        load_sail_ipc_allgather,
        load_sail_ipc_allreduce,
        load_sail_ipc_reduce_scatter,
    )
    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import (
        SailIpcCollectiveManager,
        SailIpcWorkspace,
    )

    for threads in PRELOAD_THREADS:
        load_sail_ipc_allgather(world_size, DEFAULT_TILES, threads)
        for dtype_tag in REDUCE_DTYPE_TO_TAG.values():
            load_sail_ipc_reduce_scatter(world_size, dtype_tag, DEFAULT_TILES, threads)
            load_sail_ipc_allreduce(world_size, dtype_tag, DEFAULT_TILES, threads)

    ws_ag = SailIpcWorkspace(cpu_group=cpu_group)
    ws_rs = SailIpcWorkspace(cpu_group=cpu_group)
    ws_ar = SailIpcWorkspace(cpu_group=cpu_group, max_shard_bytes=MAX_ALLREDUCE_BYTES)
    manager = SailIpcCollectiveManager()
    group_stub = SimpleNamespace(cpu_group=cpu_group, world_size=world_size)

    try:
        # 1. Verify dtype- & shape-agnostic AllGather (1D/2D/3D, H>8192, tiny 16B, BF16/FP16/FP32/INT8)
        ag_cases = [
            ((8,), torch.bfloat16),  # tiny 16-byte tensor (shard_u4 = 1 < Tiles)
            ((1024,), torch.float32),  # 1D FP32
            ((2, 16384), torch.bfloat16),  # wide hidden_size > 8192
            ((4, 6144), torch.float16),  # 2D FP16
            ((2, 4, 2048), torch.bfloat16),  # 3D BF16
            ((16, 4096), torch.int8),  # 2D INT8
        ]
        for shape, dtype in ag_cases:
            torch.manual_seed(1000 + rank * 37 + len(shape))
            if dtype == torch.int8:
                x = torch.randint(-120, 120, shape, dtype=dtype, device="cuda")
            else:
                x = torch.randn(shape, dtype=dtype, device="cuda")
            out_shape = (world_size * shape[0],) + shape[1:]
            ref = torch.empty(out_shape, dtype=dtype, device="cuda")
            out = torch.empty_like(ref)
            dist.all_gather_into_tensor(ref, x)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            ws_ag.all_gather(out, x)
            torch.cuda.synchronize()
            assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8)), (
                f"AllGather mismatch world={world_size} rank={rank} shape={shape} dtype={dtype}"
            )

        # 2. Verify ReduceScatter across BF16 / FP16 / FP32 and 1D / 2D / 3D shapes
        rs_cases = [
            ((8,), torch.bfloat16),
            ((1, 4096), torch.bfloat16),
            ((4, 6144), torch.float16),
            ((2, 4096), torch.float32),
            ((2, 16384), torch.bfloat16),
            ((2, 2, 2048), torch.bfloat16),
        ]
        for local_shape, dtype in rs_cases:
            torch.manual_seed(2000 + rank * 41 + len(local_shape))
            in_shape = (world_size * local_shape[0],) + local_shape[1:]
            x = torch.randn(in_shape, dtype=dtype, device="cuda") * 0.25
            ref = torch.empty(local_shape, dtype=dtype, device="cuda")
            out_rs = torch.empty_like(ref)
            dist.reduce_scatter_tensor(ref, x)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            ws_rs.reduce_scatter(out_rs, x)
            torch.cuda.synchronize()
            cos = torch.nn.functional.cosine_similarity(
                ref.float().flatten(), out_rs.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, (
                f"ReduceScatter mismatch world={world_size} rank={rank} shape={local_shape} dtype={dtype} cos={cos}"
            )

            if x.nbytes <= MAX_ALLREDUCE_BYTES:
                out_ar = torch.empty_like(x)
                ws_ar.all_reduce(out_ar, x)
                torch.cuda.synchronize()
                ar_slice = out_ar[rank * local_shape[0] : (rank + 1) * local_shape[0]]
                assert torch.equal(
                    out_rs.view(torch.uint8), ar_slice.view(torch.uint8)
                ), (
                    f"ReduceScatter vs AllReduce slice not bit-exact world={world_size} dtype={dtype}"
                )

        # 3. Verify AllReduce across BF16 / FP16 / FP32 (out-of-place, in-place, cross-rank bit-exact)
        ar_cases = [
            ((8,), torch.bfloat16),
            ((1, 4096), torch.bfloat16),
            ((8, 6144), torch.bfloat16),
            ((16, 4096), torch.bfloat16),  # exact 128 KiB boundary
            ((4, 6144), torch.float16),
            ((4, 4096), torch.float32),
            ((2, 16384), torch.bfloat16),  # H=16384
            ((2, 2, 4096), torch.float16),  # 3D FP16
        ]
        for shape, dtype in ar_cases:
            torch.manual_seed(3000 + rank * 53 + shape[0])
            x = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
            ref = x.clone()
            dist.all_reduce(ref)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            out_oop = torch.empty_like(x)
            ws_ar.all_reduce(out_oop, x)
            torch.cuda.synchronize()

            out_ip = x.clone()
            ws_ar.all_reduce(out_ip, out_ip)
            torch.cuda.synchronize()

            assert torch.equal(out_oop.view(torch.uint8), out_ip.view(torch.uint8)), (
                f"AllReduce in-place vs out-of-place mismatch world={world_size} shape={shape} dtype={dtype}"
            )

            cos = torch.nn.functional.cosine_similarity(
                ref.float().flatten(), out_oop.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, (
                f"AllReduce mismatch world={world_size} shape={shape} dtype={dtype} cos={cos}"
            )

            r0 = out_oop.clone()
            dist.broadcast(r0, src=0)
            assert torch.equal(r0.view(torch.uint8), out_oop.view(torch.uint8)), (
                f"AllReduce cross-rank non-deterministic world={world_size} shape={shape} dtype={dtype}"
            )

        # 4. Mixed-shape & mixed-dtype back-to-back stress test without intermediate barriers
        stress_specs = [
            ((1, 4096), torch.bfloat16),
            ((16, 4096), torch.bfloat16),
            ((4, 4096), torch.float32),
            ((8,), torch.bfloat16),
            ((8, 6144), torch.float16),
            ((2, 16384), torch.bfloat16),
        ]
        stress_inputs, stress_refs = [], []
        for idx, (shape, dtype) in enumerate(stress_specs):
            torch.manual_seed(4000 + rank * 29 + idx)
            x = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
            r = x.clone()
            dist.all_reduce(r)
            stress_inputs.append(x)
            stress_refs.append(r)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        stress_outs = [torch.empty_like(x) for x in stress_inputs]
        for x, o in zip(stress_inputs, stress_outs):
            ws_ar.all_reduce(o, x)
        torch.cuda.synchronize()
        for (shape, dtype), r, o in zip(stress_specs, stress_refs, stress_outs):
            cos = torch.nn.functional.cosine_similarity(
                r.float().flatten(), o.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, (
                f"Mixed-shape/dtype stress failed world={world_size} ({shape},{dtype}) cos={cos}"
            )

        # 5. CUDA Graph capture & multi-replay safety for all 3 collectives
        for hidden_size, local_rows in ((6144, 2), (4096, 4)):
            torch.manual_seed(5000 + rank * 19 + local_rows)
            ag_in = torch.randn(
                (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            ag_out = torch.empty(
                (world_size * local_rows, hidden_size),
                dtype=torch.bfloat16,
                device="cuda",
            )
            ag_ref = torch.empty_like(ag_out)
            dist.all_gather_into_tensor(ag_ref, ag_in)

            rs_in = (
                torch.randn(
                    (world_size * local_rows, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.25
            )
            rs_out = torch.empty(
                (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
            )
            rs_ref = torch.empty_like(rs_out)
            dist.reduce_scatter_tensor(rs_ref, rs_in)

            ar_in = (
                torch.randn(
                    (local_rows * 2, hidden_size), dtype=torch.bfloat16, device="cuda"
                )
                * 0.25
            )
            ar_out = torch.empty_like(ar_in)
            ar_ref = ar_in.clone()
            dist.all_reduce(ar_ref)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            cap_stream = torch.cuda.Stream()
            with torch.cuda.stream(cap_stream):
                ws_ag.all_gather(ag_out, ag_in)
                ws_rs.reduce_scatter(rs_out, rs_in)
                ws_ar.all_reduce(ar_out, ar_in)
            cap_stream.synchronize()
            dist.barrier(group=cpu_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                ws_ag.all_gather(ag_out, ag_in)
                ws_rs.reduce_scatter(rs_out, rs_in)
                ws_ar.all_reduce(ar_out, ar_in)

            for _ in range(5):
                ag_out.zero_()
                rs_out.zero_()
                ar_out.zero_()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                g.replay()
                torch.cuda.synchronize()
                assert torch.equal(ag_ref.view(torch.uint8), ag_out.view(torch.uint8))
                cos_rs = torch.nn.functional.cosine_similarity(
                    rs_ref.float().flatten(), rs_out.float().flatten(), dim=0
                ).item()
                cos_ar = torch.nn.functional.cosine_similarity(
                    ar_ref.float().flatten(), ar_out.float().flatten(), dim=0
                ).item()
                assert cos_rs > 0.9999 and cos_ar > 0.9999

        # 6. SailIpcCollectiveManager dispatch (all 3 ops, dtypes, byte cutoff, alignment, capture safety)
        torch.manual_seed(6000 + rank * 13)
        m_ar_in = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
        m_ar_ref = m_ar_in.clone()
        dist.all_reduce(m_ar_ref)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        m_ar_oop = manager.try_all_reduce(group_stub, m_ar_in)
        assert m_ar_oop is not None
        m_ar_ip = m_ar_in.clone()
        assert manager.try_all_reduce(group_stub, m_ar_ip, out=m_ar_ip) is m_ar_ip
        torch.cuda.synchronize()
        assert torch.equal(m_ar_oop.view(torch.uint8), m_ar_ip.view(torch.uint8))

        # FP16 and FP32 via manager reuse the same byte-addressed workspace
        for dt in (torch.float16, torch.float32):
            t_dt = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
            r_dt = t_dt.clone()
            dist.all_reduce(r_dt)
            o_dt = manager.try_all_reduce(group_stub, t_dt)
            assert o_dt is not None
            torch.cuda.synchronize()
            assert (
                torch.nn.functional.cosine_similarity(
                    r_dt.float().flatten(), o_dt.float().flatten(), dim=0
                ).item()
                > 0.9999
            )

        # Above 128 KiB cutoff must fall back cleanly to PCCL (return None)
        m_ar_large = torch.randn((16, 6144), dtype=torch.bfloat16, device="cuda")
        assert manager.try_all_reduce(group_stub, m_ar_large) is None

        # Asymmetric non-16-byte-aligned view on rank 0 vs aligned on other ranks
        # must stay on Sail IPC via local staging without cross-rank divergence.
        torch.manual_seed(6100 + rank)
        aligned_vals = (
            torch.randn((1, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
        )
        aligned_ref = aligned_vals.clone()
        dist.all_reduce(aligned_ref)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        if rank == 0:
            unaligned_buf = torch.empty(4096 + 4, dtype=torch.bfloat16, device="cuda")
            unaligned_view = unaligned_buf[1 : 1 + 4096].view(1, 4096)
            unaligned_view.copy_(aligned_vals)
            assert unaligned_view.data_ptr() % 16 != 0
            staged_in = unaligned_view
        else:
            staged_in = aligned_vals
        staged_out = manager.try_all_reduce(group_stub, staged_in)
        assert staged_out is not None
        torch.cuda.synchronize()
        assert (
            torch.nn.functional.cosine_similarity(
                aligned_ref.float().flatten(), staged_out.float().flatten(), dim=0
            ).item()
            > 0.9999
        )

        # FP16 intermediate overflow regression: [40000, 40000, -40000, ...] must
        # accumulate in FP32 and yield finite 40000 rather than inf.
        if world_size >= 3:
            val = 40000.0 if rank in (0, 1) else (-40000.0 if rank == 2 else 0.0)
            ovf_in = torch.full((1, 128), val, dtype=torch.float16, device="cuda")
            ovf_out = manager.try_all_reduce(group_stub, ovf_in)
            assert ovf_out is not None
            torch.cuda.synchronize()
            assert torch.isfinite(ovf_out).all(), "FP16 partial sum overflowed to inf"
            assert torch.allclose(
                ovf_out.float(), torch.full((1, 128), 40000.0, device="cuda")
            )

        # Launcher invariant checks must reject CPU/strided/invalid peers/invalid rank
        ar_mod = load_sail_ipc_allreduce(
            world_size, 0, DEFAULT_TILES, PRELOAD_THREADS[0]
        )
        good_t = torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda")
        bad_strided = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda").t()
        bad_cpu = torch.zeros((1, 128), dtype=torch.bfloat16, device="cpu")
        bad_peers = torch.zeros((world_size - 1,), dtype=torch.int64, device="cuda")
        for args in (
            (bad_strided, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes),
            (bad_cpu, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes),
            (good_t, good_t, bad_peers, rank, ws_ar.slot_stride_bytes),
            (good_t, good_t, ws_ar.peers, world_size, ws_ar.slot_stride_bytes),
        ):
            try:
                ar_mod.run(*args)
                raise AssertionError("Expected launcher invariant check to fail")
            except RuntimeError:
                pass

        # Unwarmed stream under capture must fall back cleanly
        unwarmed_stream = torch.cuda.Stream()
        dummy = torch.zeros(1, device="cuda")
        g_unwarmed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_unwarmed, stream=unwarmed_stream):
            fallback_res = manager.try_all_reduce(group_stub, m_ar_in)
            dummy.add_(1)
        assert fallback_res is None
    finally:
        manager.close_group(group_stub)
        ws_ag.close()
        ws_rs.close()
        ws_ar.close()
        dist.destroy_process_group()


def _worker_group_coordinator_e2e(rank: int, world_size: int, port: int):
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        init_distributed_environment,
        init_model_parallel_group,
    )
    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import (
        get_sail_ipc_collective_manager,
    )
    from sglang.srt.runtime_context import reset_context

    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        local_rank=rank,
    )
    tp = init_model_parallel_group(
        group_ranks=[list(range(world_size))],
        local_rank=rank,
        backend="nccl",
        use_custom_allreduce=False,
        group_name="tp_test",
    )
    mgr = get_sail_ipc_collective_manager()

    try:
        # 1. AllReduce <= 128 KiB -> hits Sail IPC (BF16 + FP16 + FP32)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            torch.manual_seed(100 + rank)
            x = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
            ref = x.clone()
            dist.all_reduce(ref, group=tp.device_group)
            out = tp.all_reduce(x.clone())
            torch.cuda.synchronize()
            cos = torch.nn.functional.cosine_similarity(
                ref.float().flatten(), out.float().flatten(), dim=0
            ).item()
            assert cos > 0.9999, f"tp.all_reduce dtype={dt} cos={cos}"
            r0 = out.clone()
            dist.broadcast(r0, src=0, group=tp.device_group)
            assert torch.equal(r0.view(torch.uint8), out.view(torch.uint8))
        assert any(k[0] == "all_reduce" for k in mgr._workspaces), (
            "Expected Sail IPC all_reduce workspace"
        )

        # 2. AllReduce > 128 KiB -> falls back to PCCL cleanly
        x_big = torch.randn((32, 6144), dtype=torch.bfloat16, device="cuda") * 0.25
        ref_big = x_big.clone()
        dist.all_reduce(ref_big, group=tp.device_group)
        out_big = tp.all_reduce(x_big.clone())
        torch.cuda.synchronize()
        cos_big = torch.nn.functional.cosine_similarity(
            ref_big.float().flatten(), out_big.float().flatten(), dim=0
        ).item()
        assert cos_big > 0.9999, f"tp.all_reduce fallback cos={cos_big}"

        # 3. AllGather -> hits Sail IPC
        ag_in = torch.randn((2, 4096), dtype=torch.bfloat16, device="cuda")
        ag_out = torch.empty(
            (2 * world_size, 4096), dtype=torch.bfloat16, device="cuda"
        )
        ag_ref = torch.empty_like(ag_out)
        dist.all_gather_into_tensor(ag_ref, ag_in, group=tp.device_group)
        tp.all_gather_into_tensor(ag_out, ag_in)
        torch.cuda.synchronize()
        assert torch.equal(ag_ref.view(torch.uint8), ag_out.view(torch.uint8))
        assert any(k[0] == "all_gather" for k in mgr._workspaces), (
            "Expected Sail IPC all_gather workspace"
        )

        # 4. ReduceScatter -> hits Sail IPC
        rs_in = (
            torch.randn((2 * world_size, 4096), dtype=torch.bfloat16, device="cuda")
            * 0.25
        )
        rs_out = torch.empty((2, 4096), dtype=torch.bfloat16, device="cuda")
        rs_ref = torch.empty_like(rs_out)
        dist.reduce_scatter_tensor(rs_ref, rs_in, group=tp.device_group)
        tp.reduce_scatter_tensor(rs_out, rs_in)
        torch.cuda.synchronize()
        cos_rs = torch.nn.functional.cosine_similarity(
            rs_ref.float().flatten(), rs_out.float().flatten(), dim=0
        ).item()
        assert cos_rs > 0.9999, f"tp.reduce_scatter_tensor cos={cos_rs}"
        assert any(k[0] == "reduce_scatter" for k in mgr._workspaces), (
            "Expected Sail IPC reduce_scatter workspace"
        )

        # 5. Explicit outplace_all_reduce_method="pynccl" also hits Sail IPC
        x_exp = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
        ref_exp = x_exp.clone()
        dist.all_reduce(ref_exp, group=tp.device_group)
        out_exp = tp._all_reduce_out_place(x_exp.clone(), "pynccl")
        torch.cuda.synchronize()
        assert (
            torch.nn.functional.cosine_similarity(
                ref_exp.float().flatten(), out_exp.float().flatten(), dim=0
            ).item()
            > 0.9999
        )

        # 6. reset_context() must reject reset while Sail IPC workspaces remain open
        try:
            reset_context()
            raise AssertionError(
                "Expected reset_context() to reject open Sail IPC workspaces"
            )
        except RuntimeError:
            pass
    finally:
        tp.destroy()
        assert len(mgr._workspaces) == 0, f"Workspaces leaked: {mgr._workspaces}"
        reset_context()
        assert get_sail_ipc_collective_manager() is not mgr
        destroy_distributed_environment()


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and torch.cuda.device_count() >= 2,
    "Requires >= 2 Sail/PPU devices",
)
class TestSailIpcCollectives(CustomTestCase):
    def test_tp2_ipc_collectives(self):
        mp.spawn(
            _worker_verify,
            args=(2, 29541),
            nprocs=2,
            join=True,
        )

    @unittest.skipUnless(
        torch.cuda.device_count() >= 3,
        "Requires >= 3 Sail/PPU devices",
    )
    def test_tp3_non_pow2_ipc_collectives(self):
        mp.spawn(
            _worker_verify,
            args=(3, 29542),
            nprocs=3,
            join=True,
        )

    @unittest.skipUnless(
        torch.cuda.device_count() >= 4,
        "Requires >= 4 Sail/PPU devices",
    )
    def test_tp4_ipc_collectives_and_cuda_graph(self):
        mp.spawn(
            _worker_verify,
            args=(4, 29543),
            nprocs=4,
            join=True,
        )

    @unittest.skipUnless(
        torch.cuda.device_count() >= 4,
        "Requires >= 4 Sail/PPU devices",
    )
    def test_tp4_group_coordinator_dispatch(self):
        mp.spawn(
            _worker_group_coordinator_e2e,
            args=(4, 29547),
            nprocs=4,
            join=True,
        )


if __name__ == "__main__":
    unittest.main()

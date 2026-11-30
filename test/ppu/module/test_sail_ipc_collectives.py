# SPDX-License-Identifier: Apache-2.0
import os
import time
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.utils import is_sail


def _worker_verify_and_bench(rank: int, world_size: int, port: int, do_bench: bool):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

    from sglang.kernels.ops.communication.sail_ipc_collectives import (
        DEFAULT_TILES,
        MAX_ALLREDUCE_ROWS,
        PRELOAD_THREADS,
        SailIpcWorkspace,
        load_sail_ipc_allgather,
        load_sail_ipc_allreduce,
        load_sail_ipc_reduce_scatter,
    )
    from sglang.srt.hardware_backend.ppu.sail_ipc_collectives import (
        SailIpcCollectiveManager,
    )

    for threads in PRELOAD_THREADS:
        load_sail_ipc_allgather(world_size, DEFAULT_TILES, threads)
        load_sail_ipc_reduce_scatter(world_size, DEFAULT_TILES, threads)
        load_sail_ipc_allreduce(world_size, DEFAULT_TILES, threads)

    ws_ag = SailIpcWorkspace(cpu_group=cpu_group, max_hidden_size=6144)
    ws_rs = SailIpcWorkspace(cpu_group=cpu_group, max_hidden_size=6144)
    ws_ar = SailIpcWorkspace(
        cpu_group=cpu_group,
        max_hidden_size=6144,
        max_local_rows=MAX_ALLREDUCE_ROWS,
    )
    manager = SailIpcCollectiveManager(max_hidden_size=6144)
    group_stub = SimpleNamespace(cpu_group=cpu_group, world_size=world_size)

    try:
        # 1. Verify byte-exact AllGather across H=4096 and H=6144
        for hidden_size in (4096, 6144):
            for local_rows in (1, 2, 4, 8, 16):
                torch.manual_seed(1000 + rank * 37 + local_rows)
                x = torch.randn(
                    (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                )
                ref = torch.empty(
                    (world_size * local_rows, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                out = torch.empty_like(ref)
                dist.all_gather_into_tensor(ref, x)
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                ws_ag.all_gather(out, x)
                torch.cuda.synchronize()
                assert torch.equal(
                    ref.view(torch.uint8), out.view(torch.uint8)
                ), f"AllGather mismatch rank={rank} H={hidden_size} rows={local_rows}"

        # 2. Verify ReduceScatter accuracy vs PCCL + bit-exact match against AllReduce slice
        for hidden_size in (4096, 6144):
            for local_rows in (1, 2, 4, 8, 16):
                torch.manual_seed(2000 + rank * 41 + local_rows)
                x = (
                    torch.randn(
                        (world_size * local_rows, hidden_size),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    * 0.25
                )
                ref = torch.empty(
                    (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                )
                out_rs = torch.empty_like(ref)
                out_ar = torch.empty_like(x)
                dist.reduce_scatter_tensor(ref, x)
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)

                ws_rs.reduce_scatter(out_rs, x)
                torch.cuda.synchronize()

                cos = torch.nn.functional.cosine_similarity(
                    ref.float().flatten(), out_rs.float().flatten(), dim=0
                ).item()
                max_diff = (ref.float() - out_rs.float()).abs().max().item()
                assert (
                    cos > 0.9999 and max_diff < 0.05
                ), f"ReduceScatter mismatch rank={rank} H={hidden_size} rows={local_rows} cos={cos} max={max_diff}"

                if world_size * local_rows <= MAX_ALLREDUCE_ROWS:
                    ws_ar.all_reduce(out_ar, x)
                    torch.cuda.synchronize()
                    ar_slice = out_ar[rank * local_rows : (rank + 1) * local_rows]
                    assert torch.equal(
                        out_rs.view(torch.uint8), ar_slice.view(torch.uint8)
                    ), f"ReduceScatter vs AllReduce slice not bit-exact rank={rank} H={hidden_size} rows={local_rows}"

        # 3. Verify AllReduce (out-of-place, in-place, cross-rank bit-exactness)
        for hidden_size in (4096, 6144):
            for rows in (1, 2, 4, 8, 16, 32):
                torch.manual_seed(3000 + rank * 53 + rows)
                x = (
                    torch.randn(
                        (rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                    )
                    * 0.25
                )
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

                assert torch.equal(
                    out_oop.view(torch.uint8), out_ip.view(torch.uint8)
                ), f"AllReduce in-place vs out-of-place mismatch rank={rank} H={hidden_size} rows={rows}"

                cos = torch.nn.functional.cosine_similarity(
                    ref.float().flatten(), out_oop.float().flatten(), dim=0
                ).item()
                max_diff = (ref.float() - out_oop.float()).abs().max().item()
                assert (
                    cos > 0.9999 and max_diff < 0.05
                ), f"AllReduce mismatch rank={rank} H={hidden_size} rows={rows} cos={cos} max={max_diff}"

                # Cross-rank bit-exact check: broadcast rank 0's output and compare
                r0 = out_oop.clone()
                dist.broadcast(r0, src=0)
                assert torch.equal(
                    r0.view(torch.uint8), out_oop.view(torch.uint8)
                ), f"AllReduce cross-rank non-deterministic rank={rank} H={hidden_size} rows={rows}"

        # 4. Mixed-shape back-to-back stress test without intermediate barriers
        #    (verifies fixed-stride double-buffering never overlaps across shapes)
        shapes = [(1, 4096), (32, 6144), (2, 6144), (16, 4096), (1, 6144), (24, 4096)]
        stress_refs = []
        stress_inputs = []
        for idx, (rows, hidden_size) in enumerate(shapes):
            torch.manual_seed(4000 + rank * 29 + idx)
            x = (
                torch.randn((rows, hidden_size), dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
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
        for (rows, hidden_size), r, o in zip(shapes, stress_refs, stress_outs):
            cos = torch.nn.functional.cosine_similarity(
                r.float().flatten(), o.float().flatten(), dim=0
            ).item()
            assert (
                cos > 0.9999
            ), f"Mixed-shape AllReduce failed rank={rank} ({rows},{hidden_size}) cos={cos}"

        # 5. Verify CUDA Graph capture & multi-replay safety for all 3 collectives
        for hidden_size, local_rows in ((6144, 2), (4096, 8)):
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
                    (world_size * local_rows, hidden_size),
                    dtype=torch.bfloat16,
                    device="cuda",
                )
                * 0.25
            )
            ar_out = torch.empty_like(ar_in)
            ar_ref = ar_in.clone()
            dist.all_reduce(ar_ref)
            torch.cuda.synchronize()
            dist.barrier(group=cpu_group)

            # Warmup on dedicated non-default stream before graph capture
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
                assert torch.equal(
                    ag_ref.view(torch.uint8), ag_out.view(torch.uint8)
                ), f"Graph AllGather mismatch rank={rank} H={hidden_size} rows={local_rows}"
                cos_rs = torch.nn.functional.cosine_similarity(
                    rs_ref.float().flatten(), rs_out.float().flatten(), dim=0
                ).item()
                cos_ar = torch.nn.functional.cosine_similarity(
                    ar_ref.float().flatten(), ar_out.float().flatten(), dim=0
                ).item()
                assert (
                    cos_rs > 0.9999 and cos_ar > 0.9999
                ), f"Graph mismatch rank={rank} H={hidden_size} rows={local_rows} cos_rs={cos_rs} cos_ar={cos_ar}"

        # 6. Verify SailIpcCollectiveManager dispatch (all 3 ops + byte cutoff + alignment + capture safety)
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
        cos_m = torch.nn.functional.cosine_similarity(
            m_ar_ref.float().flatten(), m_ar_oop.float().flatten(), dim=0
        ).item()
        assert cos_m > 0.9999, f"Manager AllReduce mismatch cos={cos_m}"

        # Above 128 KiB cutoff must fall back cleanly to PCCL (return None)
        m_ar_large = torch.randn((16, 6144), dtype=torch.bfloat16, device="cuda")
        assert manager.try_all_reduce(group_stub, m_ar_large) is None

        # Non-16-byte-aligned tensor must fall back cleanly (never crash uint4 load)
        unaligned_buf = torch.randn(4096 + 4, dtype=torch.bfloat16, device="cuda")
        unaligned_view = unaligned_buf[1 : 1 + 4096].view(1, 4096)
        assert unaligned_view.data_ptr() % 16 != 0
        assert manager.try_all_reduce(group_stub, unaligned_view) is None

        # Verify manager AllGather & ReduceScatter
        m_ag_in = torch.randn((2, 4096), dtype=torch.bfloat16, device="cuda")
        m_ag_out = torch.empty(
            (2 * world_size, 4096), dtype=torch.bfloat16, device="cuda"
        )
        m_ag_ref = torch.empty_like(m_ag_out)
        dist.all_gather_into_tensor(m_ag_ref, m_ag_in)
        assert manager.try_all_gather(group_stub, m_ag_out, m_ag_in)
        torch.cuda.synchronize()
        assert torch.equal(m_ag_ref.view(torch.uint8), m_ag_out.view(torch.uint8))

        m_rs_in = (
            torch.randn((2 * world_size, 4096), dtype=torch.bfloat16, device="cuda")
            * 0.25
        )
        m_rs_out = torch.empty((2, 4096), dtype=torch.bfloat16, device="cuda")
        m_rs_ref = torch.empty_like(m_rs_out)
        dist.reduce_scatter_tensor(m_rs_ref, m_rs_in)
        assert manager.try_reduce_scatter(group_stub, m_rs_out, m_rs_in)
        torch.cuda.synchronize()
        cos_rs_m = torch.nn.functional.cosine_similarity(
            m_rs_ref.float().flatten(), m_rs_out.float().flatten(), dim=0
        ).item()
        assert cos_rs_m > 0.9999, f"Manager ReduceScatter mismatch cos={cos_rs_m}"

        # Unwarmed stream under capture must fall back cleanly (return None, no crash/hang)
        unwarmed_stream = torch.cuda.Stream()
        dummy = torch.zeros(1, device="cuda")
        g_unwarmed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_unwarmed, stream=unwarmed_stream):
            fallback_res = manager.try_all_reduce(group_stub, m_ar_in)
            dummy.add_(1)
        assert fallback_res is None

        # 7. Optional paired A/B benchmark (PCCL vs Sail IPC)
        if do_bench:
            if rank == 0:
                print(
                    f"\n=== Sail IPC TP{world_size} A/B Benchmark (PCCL vs Sail Lock-Free IPC) ===",
                    flush=True,
                )
                print(
                    f"{'Op & Shape':<32} {'PCCL(us)':>10} {'IPC(us)':>10} {'Speedup':>9} {'90x_save(ms)':>13}",
                    flush=True,
                )
            iters = 200
            for hidden_size in (4096, 6144):
                for local_rows in (1, 2, 4, 8):
                    x_ag = torch.randn(
                        (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                    )
                    o_ag = torch.empty(
                        (world_size * local_rows, hidden_size),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    for _ in range(10):
                        dist.all_gather_into_tensor(o_ag, x_ag)
                        ws_ag.all_gather(o_ag, x_ag)
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dist.all_gather_into_tensor(o_ag, x_ag)
                    torch.cuda.synchronize()
                    t_pccl = (time.perf_counter() - t0) * 1e6 / iters

                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        ws_ag.all_gather(o_ag, x_ag)
                    torch.cuda.synchronize()
                    t_ipc = (time.perf_counter() - t0) * 1e6 / iters
                    if rank == 0:
                        save = (t_pccl - t_ipc) * 90 / 1000.0
                        print(
                            f"AllGather     H={hidden_size} B={world_size*local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl/t_ipc:8.2f}x {save:12.3f}ms",
                            flush=True,
                        )

                    x_rs = torch.randn(
                        (world_size * local_rows, hidden_size),
                        dtype=torch.bfloat16,
                        device="cuda",
                    )
                    o_rs = torch.empty(
                        (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                    )
                    for _ in range(10):
                        dist.reduce_scatter_tensor(o_rs, x_rs)
                        ws_rs.reduce_scatter(o_rs, x_rs)
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dist.reduce_scatter_tensor(o_rs, x_rs)
                    torch.cuda.synchronize()
                    t_pccl = (time.perf_counter() - t0) * 1e6 / iters

                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        ws_rs.reduce_scatter(o_rs, x_rs)
                    torch.cuda.synchronize()
                    t_ipc = (time.perf_counter() - t0) * 1e6 / iters
                    if rank == 0:
                        save = (t_pccl - t_ipc) * 90 / 1000.0
                        print(
                            f"ReduceScatter H={hidden_size} B={world_size*local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl/t_ipc:8.2f}x {save:12.3f}ms",
                            flush=True,
                        )

                for rows in (1, 2, 4, 8, 16, 32):
                    x_ar = torch.randn(
                        (rows, hidden_size), dtype=torch.bfloat16, device="cuda"
                    )
                    o_ar = torch.empty_like(x_ar)
                    for _ in range(10):
                        dist.all_reduce(x_ar)
                        ws_ar.all_reduce(o_ar, x_ar)
                    torch.cuda.synchronize()
                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        dist.all_reduce(x_ar)
                    torch.cuda.synchronize()
                    t_pccl = (time.perf_counter() - t0) * 1e6 / iters

                    dist.barrier(group=cpu_group)
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        ws_ar.all_reduce(o_ar, x_ar)
                    torch.cuda.synchronize()
                    t_ipc = (time.perf_counter() - t0) * 1e6 / iters
                    if rank == 0:
                        save = (t_pccl - t_ipc) * 90 / 1000.0
                        print(
                            f"AllReduce     H={hidden_size} B={rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl/t_ipc:8.2f}x {save:12.3f}ms",
                            flush=True,
                        )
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
    from sglang.srt.hardware_backend.ppu.sail_ipc_collectives import (
        get_sail_ipc_collective_manager,
    )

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
        # 1. AllReduce <= 128 KiB -> hits Sail IPC
        torch.manual_seed(100 + rank)
        x = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
        ref = x.clone()
        dist.all_reduce(ref, group=tp.device_group)
        out = tp.all_reduce(x.clone())
        torch.cuda.synchronize()
        cos = torch.nn.functional.cosine_similarity(
            ref.float().flatten(), out.float().flatten(), dim=0
        ).item()
        assert cos > 0.9999, f"tp.all_reduce cos={cos}"
        assert any(
            k[0] == "all_reduce" for k in mgr._workspaces
        ), "Expected Sail IPC all_reduce workspace"

        # Cross-rank bit-exact check via GroupCoordinator.all_reduce
        r0 = out.clone()
        dist.broadcast(r0, src=0, group=tp.device_group)
        assert torch.equal(r0.view(torch.uint8), out.view(torch.uint8))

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
        assert any(
            k[0] == "all_gather" for k in mgr._workspaces
        ), "Expected Sail IPC all_gather workspace"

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
        assert any(
            k[0] == "reduce_scatter" for k in mgr._workspaces
        ), "Expected Sail IPC reduce_scatter workspace"
    finally:
        tp.destroy()
        assert len(mgr._workspaces) == 0, f"Workspaces leaked: {mgr._workspaces}"
        destroy_distributed_environment()


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and torch.cuda.device_count() >= 4,
    "Requires >= 4 Sail/PPU devices",
)
class TestSailIpcCollectives(unittest.TestCase):
    def test_tp4_ipc_collectives_and_cuda_graph(self):
        do_bench = os.environ.get("RUN_PR3_BENCH", "0") == "1"
        mp.spawn(
            _worker_verify_and_bench,
            args=(4, 29543, do_bench),
            nprocs=4,
            join=True,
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

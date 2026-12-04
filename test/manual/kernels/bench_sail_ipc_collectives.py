# SPDX-License-Identifier: Apache-2.0
"""Manual paired A/B latency microbenchmark: PCCL vs Sail Lock-Free IPC collectives."""

import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker_bench(rank: int, world_size: int, port: int, iters: int):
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
        load_sail_ipc_allgather,
        load_sail_ipc_allreduce,
        load_sail_ipc_reduce_scatter,
    )
    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import SailIpcWorkspace

    for threads in PRELOAD_THREADS:
        load_sail_ipc_allgather(world_size, DEFAULT_TILES, threads)
        load_sail_ipc_reduce_scatter(world_size, 0, DEFAULT_TILES, threads)
        load_sail_ipc_allreduce(world_size, 0, DEFAULT_TILES, threads)

    ws_ag = SailIpcWorkspace(cpu_group=cpu_group)
    ws_rs = SailIpcWorkspace(cpu_group=cpu_group)
    ws_ar = SailIpcWorkspace(cpu_group=cpu_group, max_shard_bytes=MAX_ALLREDUCE_BYTES)

    try:
        if rank == 0:
            print(
                f"\n=== Sail IPC TP{world_size} A/B Benchmark (PCCL vs Sail Lock-Free IPC) ===",
                flush=True,
            )
            print(
                f"{'Op & Shape':<32} {'PCCL(us)':>10} {'IPC(us)':>10} {'Speedup':>9} {'90x_save(ms)':>13}",
                flush=True,
            )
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
                        f"AllGather     H={hidden_size} B={world_size * local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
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
                        f"ReduceScatter H={hidden_size} B={world_size * local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
                        flush=True,
                    )

            for rows in (1, 2, 4, 8, 16):
                if rows * hidden_size * 2 > MAX_ALLREDUCE_BYTES:
                    continue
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
                        f"AllReduce     H={hidden_size} B={rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
                        flush=True,
                    )
    finally:
        ws_ag.close()
        ws_rs.close()
        ws_ar.close()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--port", type=int, default=29549)
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    mp.spawn(
        _worker_bench,
        args=(args.world_size, args.port, args.iters),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    main()

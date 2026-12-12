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
)


def _rank_order_sum_ref(
    local_input: torch.Tensor, world_size: int, group=None
) -> torch.Tensor:
    """Compute exact rank-order (0..world_size-1) FP32-accumulated SUM reference."""
    gathered = [torch.empty_like(local_input) for _ in range(world_size)]
    dist.all_gather(gathered, local_input, group=group)
    acc = gathered[0].float()
    for peer_input in gathered[1:]:
        acc = acc + peer_input.float()
    return acc.to(local_input.dtype)


def _rank_order_reduce_scatter_ref(
    local_input: torch.Tensor, rank: int, world_size: int, group=None
) -> torch.Tensor:
    """Compute exact rank-order (0..world_size-1) FP32-accumulated ReduceScatter shard."""
    shard_rows = local_input.shape[0] // world_size
    local_sum = _rank_order_sum_ref(local_input, world_size, group=group)
    return local_sum[rank * shard_rows : (rank + 1) * shard_rows].contiguous()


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
            expected_rs = _rank_order_reduce_scatter_ref(x, rank, world_size)
            torch.testing.assert_close(out_rs, expected_rs, rtol=0, atol=0)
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

            expected_ar = _rank_order_sum_ref(x, world_size)
            torch.testing.assert_close(out_oop, expected_ar, rtol=0, atol=0)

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
            stress_inputs.append(x)
            stress_refs.append(_rank_order_sum_ref(x, world_size))
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        stress_outs = [torch.empty_like(x) for x in stress_inputs]
        for x, o in zip(stress_inputs, stress_outs):
            ws_ar.all_reduce(o, x)
        torch.cuda.synchronize()
        for (shape, dtype), r, o in zip(stress_specs, stress_refs, stress_outs):
            torch.testing.assert_close(o, r, rtol=0, atol=0)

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

            # Replay on a separate forward stream (matching SGLang's
            # full_cuda_graph_backend.replay()) interleaved with eager
            # collectives on the same forward stream.
            fwd_stream = torch.cuda.Stream()
            eager_ar_in = torch.empty_like(ar_in)
            eager_ar_out = torch.empty_like(ar_out)
            for step in range(5):
                torch.manual_seed(5100 + rank * 23 + step * 11 + local_rows)
                ag_in.copy_(
                    torch.randn(ag_in.shape, dtype=ag_in.dtype, device=ag_in.device)
                )
                rs_in.copy_(
                    torch.randn(rs_in.shape, dtype=rs_in.dtype, device=rs_in.device)
                    * 0.25
                )
                ar_in.copy_(
                    torch.randn(ar_in.shape, dtype=ar_in.dtype, device=ar_in.device)
                    * 0.25
                )
                eager_ar_in.copy_(
                    torch.randn(ar_in.shape, dtype=ar_in.dtype, device=ar_in.device)
                    * 0.25
                )
                dist.all_gather_into_tensor(ag_ref, ag_in)
                rs_ref = _rank_order_reduce_scatter_ref(rs_in, rank, world_size)
                ar_ref = _rank_order_sum_ref(ar_in, world_size)
                eager_ar_ref = _rank_order_sum_ref(eager_ar_in, world_size)
                ag_out.zero_()
                rs_out.zero_()
                ar_out.zero_()
                eager_ar_out.zero_()
                torch.cuda.synchronize()
                dist.barrier(group=cpu_group)
                with torch.cuda.stream(fwd_stream):
                    ws_ar.all_reduce(eager_ar_out, eager_ar_in)
                    g.replay()
                fwd_stream.synchronize()
                torch.testing.assert_close(eager_ar_out, eager_ar_ref, rtol=0, atol=0)
                assert torch.equal(ag_ref.view(torch.uint8), ag_out.view(torch.uint8))
                torch.testing.assert_close(rs_out, rs_ref, rtol=0, atol=0)
                torch.testing.assert_close(ar_out, ar_ref, rtol=0, atol=0)

        # 6. SailIpcCollectiveManager dispatch (all 3 ops, dtypes, byte cutoff,
        #    alignment, capture safety)
        from sglang.srt.environ import envs

        torch.manual_seed(6000 + rank * 13)
        m_ar_in = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
        m_ar_ref = _rank_order_sum_ref(m_ar_in, world_size)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        # Feature-flag override(False) must bypass cleanly
        with envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.override(False):
            assert manager.try_all_reduce(group_stub, m_ar_in) is None

        # Default-on path (SGLANG_OPT_SAIL_IPC_COLLECTIVES defaults to True)
        assert envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()
        m_ar_oop = manager.try_all_reduce(group_stub, m_ar_in)
        assert m_ar_oop is not None
        m_ar_ip = m_ar_in.clone()
        assert manager.try_all_reduce(group_stub, m_ar_ip, out=m_ar_ip) is m_ar_ip
        torch.cuda.synchronize()
        torch.testing.assert_close(m_ar_oop, m_ar_ref, rtol=0, atol=0)
        assert torch.equal(m_ar_oop.view(torch.uint8), m_ar_ip.view(torch.uint8))

        # FP16 and FP32 via manager reuse the same byte-addressed workspace
        for dt in (torch.float16, torch.float32):
            t_dt = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
            r_dt = _rank_order_sum_ref(t_dt, world_size)
            o_dt = manager.try_all_reduce(group_stub, t_dt)
            assert o_dt is not None
            torch.cuda.synchronize()
            torch.testing.assert_close(o_dt, r_dt, rtol=0, atol=0)

        # Above 128 KiB cutoff must fall back cleanly to PCCL (return None)
        m_ar_large = torch.randn((16, 6144), dtype=torch.bfloat16, device="cuda")
        assert manager.try_all_reduce(group_stub, m_ar_large) is None

        # Asymmetric non-16-byte-aligned view on rank 0 vs aligned on other ranks
        # must stay on Sail IPC via local staging without cross-rank divergence.
        torch.manual_seed(6100 + rank)
        aligned_vals = (
            torch.randn((1, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
        )
        aligned_ref = _rank_order_sum_ref(aligned_vals, world_size)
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
        torch.testing.assert_close(staged_out, aligned_ref, rtol=0, atol=0)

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
            (bad_strided, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes, 30000),
            (bad_cpu, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes, 30000),
            (good_t, good_t, bad_peers, rank, ws_ar.slot_stride_bytes, 30000),
            (
                good_t,
                good_t,
                ws_ar.peers,
                world_size,
                ws_ar.slot_stride_bytes,
                30000,
            ),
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
    except BaseException:
        # Propagate rank-local assertion/runtime failures immediately without
        # entering collective teardown that can hang healthy peers.
        raise
    else:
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
    from sglang.srt.environ import envs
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
        # 0. Feature-flag and deterministic-mode bypass must fall back cleanly
        #    before any Sail IPC workspaces are initialized.
        assert envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get(), (
            "SGLANG_OPT_SAIL_IPC_COLLECTIVES should default to True"
        )
        with envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.override(False):
            torch.manual_seed(50 + rank)
            x_off = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
            ref_off = x_off.clone()
            dist.all_reduce(ref_off, group=tp.device_group)
            out_off_ip = tp.all_reduce(x_off.clone())
            out_off_oop = tp._all_reduce_out_place(x_off.clone(), "pynccl")
            ag_in_off = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
            ag_out_off = torch.empty(
                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
            )
            ag_ref_off = torch.empty_like(ag_out_off)
            dist.all_gather_into_tensor(ag_ref_off, ag_in_off, group=tp.device_group)
            tp.all_gather_into_tensor(ag_out_off, ag_in_off)
            rs_in_off = (
                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
            rs_out_off = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
            rs_ref_off = torch.empty_like(rs_out_off)
            dist.reduce_scatter_tensor(rs_ref_off, rs_in_off, group=tp.device_group)
            tp.reduce_scatter_tensor(rs_out_off, rs_in_off)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_off_ip, ref_off, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_off_oop, ref_off, rtol=2e-2, atol=2e-2)
            assert torch.equal(
                ag_ref_off.view(torch.uint8), ag_out_off.view(torch.uint8)
            )
            torch.testing.assert_close(rs_out_off, rs_ref_off, rtol=2e-2, atol=2e-2)
            assert len(mgr._workspaces) == 0, (
                f"Expected no Sail IPC workspaces when disabled, got {mgr._workspaces}"
            )

        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
            torch.manual_seed(60 + rank)
            x_det = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
            ref_det = x_det.clone()
            dist.all_reduce(ref_det, group=tp.device_group)
            out_det_ip = tp.all_reduce(x_det.clone())
            out_det_oop = tp._all_reduce_out_place(x_det.clone(), "pynccl")
            rs_in_det = (
                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
            rs_out_det = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
            rs_ref_det = torch.empty_like(rs_out_det)
            dist.reduce_scatter_tensor(rs_ref_det, rs_in_det, group=tp.device_group)
            tp.reduce_scatter_tensor(rs_out_det, rs_in_det)
            torch.cuda.synchronize()
            torch.testing.assert_close(out_det_ip, ref_det, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(out_det_oop, ref_det, rtol=2e-2, atol=2e-2)
            torch.testing.assert_close(rs_out_det, rs_ref_det, rtol=2e-2, atol=2e-2)
            assert len(mgr._workspaces) == 0, (
                f"Expected deterministic mode to bypass Sail IPC reduce ops, got {mgr._workspaces}"
            )

        # 1. AllReduce <= 128 KiB -> hits Sail IPC (BF16 + FP16 + FP32)
        for dt in (torch.bfloat16, torch.float16, torch.float32):
            torch.manual_seed(100 + rank)
            x = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
            ref = _rank_order_sum_ref(x, world_size, group=tp.device_group)
            out = tp.all_reduce(x.clone())
            torch.cuda.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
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
        torch.testing.assert_close(out_big, ref_big, rtol=2e-2, atol=2e-2)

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
        rs_ref = _rank_order_reduce_scatter_ref(
            rs_in, rank, world_size, group=tp.device_group
        )
        tp.reduce_scatter_tensor(rs_out, rs_in)
        torch.cuda.synchronize()
        torch.testing.assert_close(rs_out, rs_ref, rtol=0, atol=0)
        assert any(k[0] == "reduce_scatter" for k in mgr._workspaces), (
            "Expected Sail IPC reduce_scatter workspace"
        )

        # 5. Explicit outplace_all_reduce_method="pynccl" also hits Sail IPC
        x_exp = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
        ref_exp = _rank_order_sum_ref(x_exp, world_size, group=tp.device_group)
        out_exp = tp._all_reduce_out_place(x_exp.clone(), "pynccl")
        torch.cuda.synchronize()
        torch.testing.assert_close(out_exp, ref_exp, rtol=0, atol=0)

        # 6. Warmed-stream CUDA Graph capture on cap_stream (W_cap) and
        #    cross-stream replay on fwd_stream interleaved with eager
        #    collectives (W_fwd), matching SGLang's full/breakable CUDA
        #    graph replay path. Includes asymmetric unaligned views on rank 0.
        cap_stream = torch.cuda.Stream()
        fwd_stream = torch.cuda.Stream()
        if rank == 0:
            g_ar_raw = torch.empty(4 * 2048 + 4, dtype=torch.bfloat16, device="cuda")
            g_ar_buf = g_ar_raw[1 : 1 + 4 * 2048].view(4, 2048)
            assert g_ar_buf.data_ptr() % 16 != 0
            g_ag_out_raw = torch.empty(
                2 * world_size * 2048 + 4, dtype=torch.bfloat16, device="cuda"
            )
            g_ag_out = g_ag_out_raw[1 : 1 + 2 * world_size * 2048].view(
                2 * world_size, 2048
            )
            assert g_ag_out.data_ptr() % 16 != 0
        else:
            g_ar_buf = torch.empty((4, 2048), dtype=torch.bfloat16, device="cuda")
            g_ag_out = torch.empty(
                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
            )
        g_ar_buf.zero_()
        g_ag_in = torch.zeros((2, 2048), dtype=torch.bfloat16, device="cuda")
        g_rs_in = torch.zeros(
            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
        )
        g_rs_out = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")

        with torch.cuda.stream(cap_stream):
            tp.all_reduce(g_ar_buf)
            tp.all_gather_into_tensor(g_ag_out, g_ag_in)
            tp.reduce_scatter_tensor(g_rs_out, g_rs_in)
        cap_stream.synchronize()
        dist.barrier(group=tp.cpu_group)

        cap_stream_id = int(cap_stream.cuda_stream)
        fwd_stream_id = int(fwd_stream.cuda_stream)
        assert cap_stream_id != fwd_stream_id
        for kind in ("all_reduce", "all_gather", "reduce_scatter"):
            assert any(
                k[0] == kind and k[3] == cap_stream_id for k in mgr._workspaces
            ), f"Expected warmed Sail IPC {kind} workspace on capture stream"

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            g_ar_out = tp.all_reduce(g_ar_buf)
            tp.all_gather_into_tensor(g_ag_out, g_ag_in)
            tp.reduce_scatter_tensor(g_rs_out, g_rs_in)

        # Warm eager workspaces (W_fwd) on fwd_stream before interleaved steps
        e_ar_buf = torch.zeros((4, 2048), dtype=torch.bfloat16, device="cuda")
        e_ag_in = torch.zeros((2, 2048), dtype=torch.bfloat16, device="cuda")
        e_ag_out = torch.empty(
            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
        )
        e_rs_in = torch.zeros(
            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
        )
        e_rs_out = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
        with torch.cuda.stream(fwd_stream):
            tp.all_reduce(e_ar_buf)
            tp.all_gather_into_tensor(e_ag_out, e_ag_in)
            tp.reduce_scatter_tensor(e_rs_out, e_rs_in)
        fwd_stream.synchronize()
        dist.barrier(group=tp.cpu_group)
        for kind in ("all_reduce", "all_gather", "reduce_scatter"):
            assert any(
                k[0] == kind and k[3] == fwd_stream_id for k in mgr._workspaces
            ), f"Expected separate Sail IPC {kind} workspace on forward stream"

        # Interleave eager (W_fwd) -> graph.replay() (W_cap) -> eager (W_fwd)
        # on fwd_stream without intermediate host syncs or CPU barriers.
        for step in range(4):
            torch.manual_seed(700 + rank * 31 + step * 7)
            step_ar = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
            step_ar_ref = _rank_order_sum_ref(
                step_ar, world_size, group=tp.device_group
            )

            step_ag = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
            step_ag_ref = torch.empty(
                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
            )
            dist.all_gather_into_tensor(step_ag_ref, step_ag, group=tp.device_group)

            step_rs = (
                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
            step_rs_ref = _rank_order_reduce_scatter_ref(
                step_rs, rank, world_size, group=tp.device_group
            )

            eager_ar_1 = (
                torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
            )
            eager_ar_1_ref = _rank_order_sum_ref(
                eager_ar_1, world_size, group=tp.device_group
            )
            eager_ag = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
            eager_ag_ref = torch.empty(
                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
            )
            dist.all_gather_into_tensor(eager_ag_ref, eager_ag, group=tp.device_group)
            eager_rs = (
                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
                * 0.25
            )
            eager_rs_ref = _rank_order_reduce_scatter_ref(
                eager_rs, rank, world_size, group=tp.device_group
            )

            g_ar_buf.copy_(step_ar)
            g_ag_in.copy_(step_ag)
            g_ag_out.zero_()
            g_rs_in.copy_(step_rs)
            g_rs_out.zero_()
            e_ar_buf.copy_(eager_ar_1)
            e_ag_in.copy_(eager_ag)
            e_ag_out.zero_()
            e_rs_in.copy_(eager_rs)
            e_rs_out.zero_()
            torch.cuda.synchronize()
            dist.barrier(group=tp.cpu_group)

            with torch.cuda.stream(fwd_stream):
                e_ar_out = tp.all_reduce(e_ar_buf)
                graph.replay()
                tp.all_gather_into_tensor(e_ag_out, e_ag_in)
                tp.reduce_scatter_tensor(e_rs_out, e_rs_in)
                # Reset in-place graph input asynchronously on fwd_stream
                # and replay again (mirrors breakable CUDA graph replay:
                # W_fwd -> W_cap -> W_fwd -> W_cap on fwd_stream).
                g_ar_buf.copy_(step_ar)
                graph.replay()
            fwd_stream.synchronize()

            torch.testing.assert_close(e_ar_out, eager_ar_1_ref, rtol=0, atol=0)
            torch.testing.assert_close(g_ar_out, step_ar_ref, rtol=0, atol=0)
            assert torch.equal(
                step_ag_ref.view(torch.uint8), g_ag_out.view(torch.uint8)
            ), f"Cross-stream graph replay step={step} all_gather mismatch"
            torch.testing.assert_close(g_rs_out, step_rs_ref, rtol=0, atol=0)
            assert torch.equal(
                eager_ag_ref.view(torch.uint8), e_ag_out.view(torch.uint8)
            ), f"Interleaved eager step={step} all_gather mismatch"
            torch.testing.assert_close(e_rs_out, eager_rs_ref, rtol=0, atol=0)

        # 7. reset_context() must reject reset while Sail IPC workspaces remain open
        try:
            reset_context()
            raise AssertionError(
                "Expected reset_context() to reject open Sail IPC workspaces"
            )
        except RuntimeError:
            pass
    except BaseException:
        # Propagate rank-local assertion/runtime failures immediately without
        # entering collective teardown that can hang healthy peers.
        raise
    else:
        tp.destroy()
        assert len(mgr._workspaces) == 0, f"Workspaces leaked: {mgr._workspaces}"
        reset_context()
        assert get_sail_ipc_collective_manager() is not mgr
        destroy_distributed_environment()


def _worker_sync_timeout_trap(rank: int, world_size: int, port: int):
    import time

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

    from sglang.kernels.ops.communication.sail_ipc_collectives import (
        DEFAULT_TILES,
        MAX_ALLREDUCE_BYTES,
        PRELOAD_THREADS,
        load_sail_ipc_allreduce,
    )
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import SailIpcWorkspace

    load_sail_ipc_allreduce(world_size, 0, DEFAULT_TILES, PRELOAD_THREADS[0])
    ws = SailIpcWorkspace(
        cpu_group=cpu_group,
        max_shard_bytes=MAX_ALLREDUCE_BYTES,
    )

    x = torch.ones((1, 128), dtype=torch.bfloat16, device="cuda")
    out = torch.empty_like(x)
    with envs.SGLANG_SAIL_IPC_SYNC_TIMEOUT_MS.override(100):
        # Warm one symmetric step so kernel/workspace are known healthy.
        ws.all_reduce(out, x)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)

        # Simulate rank divergence: only rank 0 launches while peers stay idle.
        if rank == 0:
            t0 = time.monotonic()
            trapped = False
            try:
                ws.all_reduce(out, x)
                torch.cuda.synchronize()
            except RuntimeError:
                trapped = True
            elapsed = time.monotonic() - t0
            assert trapped, (
                "Expected sync_tile_peers timeout to trap on rank divergence"
            )
            assert elapsed < 10.0, f"Timeout trap took too long: {elapsed:.2f}s"

    # Wait on CPU barrier before tearing down so peer IPC memory remains mapped
    # while rank 0 spins to timeout.
    dist.barrier(group=cpu_group)
    # Mark closed without collective CUDA teardown since rank 0's CUDA context
    # is intentionally poisoned by __trap().
    ws.closed = True
    dist.destroy_process_group()
    if rank == 0:
        os._exit(0)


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

    def test_tp2_sync_timeout_traps_on_rank_divergence(self):
        mp.spawn(
            _worker_sync_timeout_trap,
            args=(2, 29548),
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

"""Multi-GPU integration test for LayerSplitDSATokenToKVPool owner-broadcast.

Spawns ``world`` processes forming a single attention-CP group, builds a tiny
``LayerSplitDSATokenToKVPool`` on each rank, writes a rank-distinct value into
every owned layer, then verifies that reading ANY layer (owned or not) returns
the *owning* rank's bytes -- i.e. the owner-broadcast in
``_get_broadcastable_kv_buffer`` / ``prefetch_kv_buffer`` surfaces correct
contents. Also exercises the DSA indexer broadcast and the async prefetch path.

Registered as a base-c 4-gpu-b200 unit test; uses up to 4 GPUs and skips when
fewer than 2 are visible. Run directly on 2+ GPUs:
    CUDA_VISIBLE_DEVICES=0,1 python -m pytest \
        test/registered/unit/mem_cache/test_dsa_layer_split_broadcast.py
"""

import os
import unittest

import torch
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=28, stage="base-c", runner_config="4-gpu-b200")

LAYER_NUM = 4
PAGE_SIZE = 64
KV_LORA_RANK = 512
QK_ROPE = 64
INDEX_HEAD_DIM = 128
SIZE = (
    PAGE_SIZE * 15
)  # 16 pages total (including page 0) so sparse plans (< 60%) are exercised
PORT = 29711


def _run(rank: int, world: int, port: int):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    torch.cuda.set_device(rank)

    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.runtime_context import get_parallel

    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    publish_build_topology(tp_size=world, attn_cp_size=world, world_rank=rank)
    initialize_model_parallel()

    from sglang.srt.mem_cache.dsa_cache_layer_split import (
        LayerSplitDSATokenToKVPool,
    )

    # This worker builds the groups but never publishes, so the scope declares
    # the size it runs at.
    with get_parallel().override(attn_cp_size=world):
        cp_rank = get_parallel().attn_cp_rank
        cp_size = get_parallel().attn_cp_size
        assert cp_size == world

        pool = LayerSplitDSATokenToKVPool(
            SIZE,
            page_size=PAGE_SIZE,
            kv_lora_rank=KV_LORA_RANK,
            dtype=torch.bfloat16,
            qk_rope_head_dim=QK_ROPE,
            layer_num=LAYER_NUM,
            device=f"cuda:{rank}",
            index_head_dim=INDEX_HEAD_DIM,
            enable_memory_saver=False,
            kv_cache_dim=KV_LORA_RANK + QK_ROPE,
            layer_shard_rank=cp_rank,
            layer_shard_size=cp_size,
        )

        # Owner writes a layer-distinct constant into each owned kv_buffer layer.
        for layer_id in range(LAYER_NUM):
            if pool._is_layer_owned(layer_id):
                pool.kv_buffer[layer_id].fill_(float(layer_id + 1))

        torch.cuda.synchronize()
        torch.distributed.barrier()

        # Every rank reads every layer; broadcast must surface the owner's value.
        ok = True
        for layer_id in range(LAYER_NUM):
            buf = pool._get_broadcastable_kv_buffer(layer_id)
            expected = float(layer_id + 1)
            got = buf.float().mean().item()
            if abs(got - expected) > 1e-3:
                print(f"[rank {rank}] layer {layer_id}: expected {expected}, got {got}")
                ok = False
        assert ok, f"rank {rank} read stale/incorrect broadcast contents"

        # Indexer buffer owner-broadcast: owner writes a layer-distinct value, then
        # every rank must read it back for every layer.
        for layer_id in range(LAYER_NUM):
            store_buf = pool.get_index_k_with_scale_buffer(layer_id)
            assert (
                store_buf.data_ptr()
                == pool.index_k_with_scale_buffer[layer_id].data_ptr()
            )
            if pool._is_layer_owned(layer_id):
                store_buf.fill_(layer_id + 10)
        torch.cuda.synchronize()
        torch.distributed.barrier()
        for layer_id in range(LAYER_NUM):
            # invalidate any cached remote copy so the read forces a fresh broadcast
            pool.invalidate_index_buffer_for_layer(layer_id)
            buf = pool._get_broadcastable_index_buffer(layer_id)
            expected = layer_id + 10
            got = buf.float().mean().item()
            if abs(got - expected) > 1e-3:
                print(
                    f"[rank {rank}] index layer {layer_id}: exp {expected}, got {got}"
                )
                ok = False
        assert ok, f"rank {rank} read stale/incorrect index broadcast contents"

        # Async prefetch path: prefetch layer, then read must return owner value.
        for layer_id in range(LAYER_NUM):
            pool.remote_kv_layer_id = None  # force a fresh broadcast
            pool.prefetch_kv_buffer(layer_id)
            buf = pool._get_broadcastable_kv_buffer(layer_id)
            got = buf.float().mean().item()
            if abs(got - float(layer_id + 1)) > 1e-3:
                print(f"[rank {rank}] prefetch layer {layer_id}: got {got}")
                ok = False
        assert ok, f"rank {rank} prefetch path returned incorrect contents"

        # Sparse BatchPageBroadcastPlan path: cover async prefetch, workspace
        # reuse across layers, reset between distinct page sets, and byte-exact
        # selected vs untouched pages in both KV and Indexer buffers.
        num_pages = pool.remote_kv_buffer.shape[0] // PAGE_SIZE
        assert num_pages == 16
        device = f"cuda:{rank}"
        expected_kv_pages = []
        expected_idx_pages = []
        for layer_id in range(LAYER_NUM):
            kv_pattern = (
                (
                    torch.arange(num_pages, dtype=torch.float32, device=device)
                    + float((layer_id + 1) * 100)
                )
                .to(torch.bfloat16)
                .view(num_pages, 1, 1, 1)
                .expand(num_pages, PAGE_SIZE, 1, KV_LORA_RANK + QK_ROPE)
                .contiguous()
            )
            idx_width = pool.index_key_cache.remote_buffer.shape[1]
            idx_pattern = (
                (
                    torch.arange(num_pages, dtype=torch.int32, device=device)
                    + (layer_id + 1) * 20
                )
                .to(torch.uint8)
                .view(num_pages, 1)
                .expand(num_pages, idx_width)
                .contiguous()
            )
            expected_kv_pages.append(kv_pattern)
            expected_idx_pages.append(idx_pattern)
            if pool._is_layer_owned(layer_id):
                pool.kv_buffer[layer_id].copy_(
                    kv_pattern.view(num_pages * PAGE_SIZE, 1, KV_LORA_RANK + QK_ROPE)
                )
                pool.get_index_k_with_scale_buffer(layer_id).copy_(idx_pattern)

        torch.cuda.synchronize()
        torch.distributed.barrier()

        def verify_sparse_batch(rank_pages, expected_union, kv_sentinel, idx_sentinel):
            pool.reset_batch_page_broadcast_plan()
            my_page = rank_pages[cp_rank % len(rank_pages)]
            token_table = torch.arange(
                my_page * PAGE_SIZE,
                (my_page + 1) * PAGE_SIZE,
                dtype=torch.int32,
                device=device,
            ).unsqueeze(0)
            seq_lens = torch.tensor([PAGE_SIZE], dtype=torch.int32, device=device)
            pool.prepare_batch_page_broadcast_plan(token_table, seq_lens)
            plan = pool.batch_page_broadcast_plan
            assert plan is not None, "Expected sparse BatchPageBroadcastPlan"
            expected_t = torch.tensor(expected_union, dtype=torch.int64, device=device)
            assert torch.equal(plan.page_ids, expected_t), (
                f"rank {rank}: got {plan.page_ids.tolist()}, expected {expected_union}"
            )
            untouched_t = torch.tensor(
                [p for p in range(num_pages) if p not in expected_union],
                dtype=torch.int64,
                device=device,
            )

            kv_workspace_ptrs = []
            idx_workspace_ptrs = []
            kv_key = (
                pool.remote_kv_buffer.dtype,
                (PAGE_SIZE, 1, KV_LORA_RANK + QK_ROPE),
            )
            idx_key = (
                pool.index_key_cache.remote_buffer.dtype,
                tuple(pool.index_key_cache.remote_buffer.shape[1:]),
            )
            for layer_id in range(LAYER_NUM):
                # Join before writing sentinel bytes to the shared remote buffer.
                pool._finalize_pending_kv_broadcast(set_remote_layer_id=False)
                pool.remote_kv_layer_id = None
                pool.remote_kv_buffer.fill_(kv_sentinel)
                pool.prefetch_kv_buffer(layer_id)
                kv_buf = pool._get_broadcastable_kv_buffer(layer_id)
                kv_pages = kv_buf.view(num_pages, PAGE_SIZE, 1, KV_LORA_RANK + QK_ROPE)
                assert torch.equal(
                    kv_pages[expected_t], expected_kv_pages[layer_id][expected_t]
                ), f"rank {rank} sparse KV selected mismatch on layer {layer_id}"
                assert torch.all(kv_pages[untouched_t] == kv_sentinel), (
                    f"rank {rank} sparse KV untouched pages clobbered on layer {layer_id}"
                )
                kv_workspace_ptrs.append(plan.workspaces[kv_key].data_ptr())

                pool.invalidate_index_buffer_for_layer(layer_id)
                pool.index_key_cache.remote_buffer.fill_(idx_sentinel)
                idx_buf = pool._get_broadcastable_index_buffer(layer_id)
                assert torch.equal(
                    idx_buf[expected_t], expected_idx_pages[layer_id][expected_t]
                ), f"rank {rank} sparse Indexer selected mismatch on layer {layer_id}"
                assert torch.all(idx_buf[untouched_t] == idx_sentinel), (
                    f"rank {rank} sparse Indexer untouched pages clobbered on layer {layer_id}"
                )
                idx_workspace_ptrs.append(plan.workspaces[idx_key].data_ptr())

            assert len(set(kv_workspace_ptrs)) == 1, (
                f"rank {rank}: KV workspace not reused: {kv_workspace_ptrs}"
            )
            assert len(set(idx_workspace_ptrs)) == 1, (
                f"rank {rank}: Indexer workspace not reused: {idx_workspace_ptrs}"
            )

        # Batch A: union = [0, 2, 5]; Batch B: reset and switch to [0, 3, 7].
        verify_sparse_batch([2, 5], [0, 2, 5], -7.0, 251)
        verify_sparse_batch([3, 7], [0, 3, 7], -9.0, 253)
        pool.reset_batch_page_broadcast_plan()
        assert pool.batch_page_broadcast_plan is None

        print(f"[rank {rank}] OK: all {LAYER_NUM} layers read correct owner contents")
        torch.distributed.barrier()


class TestLayerSplitDSABroadcast(CustomTestCase):
    def test_owner_broadcast(self):
        world = min(4, torch.cuda.device_count())
        if world < 2:
            self.skipTest("LayerSplitDSATokenToKVPool broadcast test needs >= 2 GPUs")
        mp.spawn(_run, args=(world, PORT), nprocs=world, join=True)


if __name__ == "__main__":
    unittest.main()

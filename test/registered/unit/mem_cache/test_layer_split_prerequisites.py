"""CPU regressions for LayerSplit active-page broadcast prerequisites on v1.0.0."""

from __future__ import annotations

import os
import socket
import unittest
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend as dsa_backend_mod
from sglang.srt.mem_cache import dsa_cache_layer_split as split_mod
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.srt.mem_cache.layer_split_batch_pages import (
    BatchPageBroadcastPlan,
    build_batch_page_ids,
)
from sglang.srt.model_executor.forward_context import has_forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_two_rank_worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world,
    )
    try:
        group = dist.new_group(ranks=list(range(world)), backend="gloo")
        cp_group = SimpleNamespace(
            device_group=group,
            cpu_group=group,
            get_available_pynccl_comm=lambda: None,
        )

        page_size = 64
        num_pages = 10
        kv_dim = 8
        index_width = 16

        pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        pool.page_size = page_size
        pool.layer_num = 2
        pool.start_layer = 0
        pool.layer_shard_rank = rank
        pool.layer_shard_size = world
        pool.layer_broadcast_comm = None
        pool.batch_page_broadcast_enabled = True
        pool.batch_page_broadcast_plan = None
        pool.remote_kv_layer_id = None
        pool.pending_remote_kv_layer_id = None
        pool.pending_remote_kv_broadcast = False

        # Distinct owner contents per page so stale/mismatched pages are obvious.
        kv_owner_0 = (
            torch.arange(num_pages, dtype=torch.bfloat16)
            .view(num_pages, 1, 1, 1)
            .expand(num_pages, page_size, 1, kv_dim)
            .reshape(num_pages * page_size, 1, kv_dim)
            .contiguous()
            + 10.0
        )
        kv_owner_1 = kv_owner_0 + 100.0
        idx_owner_0 = (
            torch.arange(num_pages, dtype=torch.uint8)
            .view(num_pages, 1)
            .expand(num_pages, index_width)
            .contiguous()
            + 20
        )
        idx_owner_1 = idx_owner_0 + 50

        pool.kv_buffer = [
            kv_owner_0.clone()
            if rank == 0
            else torch.empty((0, 1, kv_dim), dtype=torch.bfloat16),
            kv_owner_1.clone()
            if rank == 1
            else torch.empty((0, 1, kv_dim), dtype=torch.bfloat16),
        ]
        pool.remote_kv_buffer = torch.full(
            (num_pages * page_size, 1, kv_dim), -7.0, dtype=torch.bfloat16
        )
        pool.index_key_cache = SimpleNamespace(
            remote_buffer=torch.full((num_pages, index_width), 255, dtype=torch.uint8),
            remote_layer_id=None,
            buffer=[
                idx_owner_0.clone()
                if rank == 0
                else torch.empty((0, index_width), dtype=torch.uint8),
                idx_owner_1.clone()
                if rank == 1
                else torch.empty((0, index_width), dtype=torch.uint8),
            ],
        )

        # Rank 0 requests page 2; rank 1 requests page 5 (plus partial page 6).
        # The cross-rank union must be [0, 2, 5, 6] (< 60% of 10 pages).
        if rank == 0:
            token_table = torch.arange(
                2 * page_size, 3 * page_size, dtype=torch.int32
            ).unsqueeze(0)
            seq_lens = torch.tensor([page_size], dtype=torch.int32)
        else:
            token_table = torch.arange(
                5 * page_size, 7 * page_size, dtype=torch.int32
            ).unsqueeze(0)
            seq_lens = torch.tensor([page_size + 3], dtype=torch.int32)

        with patch.object(
            split_mod,
            "get_parallel",
            return_value=SimpleNamespace(attn_cp_group=cp_group),
        ):
            pool.prepare_batch_page_broadcast_plan(token_table, seq_lens)
            assert pool.batch_page_broadcast_plan is not None
            expected_pages = torch.tensor([0, 2, 5, 6], dtype=torch.int64)
            torch.testing.assert_close(
                pool.batch_page_broadcast_plan.page_ids, expected_pages
            )
            unselected = torch.tensor([1, 3, 4, 7, 8, 9], dtype=torch.int64)

            # Broadcast latent KV for both owners (layer 0 -> rank 0, layer 1 -> rank 1).
            for layer_id, expected_kv in ((0, kv_owner_0), (1, kv_owner_1)):
                pool.remote_kv_buffer.fill_(-7.0)
                src = (
                    pool.kv_buffer[layer_id] if pool._is_layer_owned(layer_id) else None
                )
                pool._broadcast_tensor_from_owner(
                    pool.remote_kv_buffer, layer_id, src_tensor=src
                )
                got_pages = pool.remote_kv_buffer.view(num_pages, page_size, 1, kv_dim)
                exp_pages = expected_kv.view(num_pages, page_size, 1, kv_dim)
                torch.testing.assert_close(
                    got_pages[expected_pages], exp_pages[expected_pages]
                )
                assert torch.all(got_pages[unselected] == -7.0)

            # Broadcast page-major Indexer K/scale for both owners.
            for layer_id, expected_idx in ((0, idx_owner_0), (1, idx_owner_1)):
                pool.index_key_cache.remote_buffer.fill_(255)
                src = (
                    pool.index_key_cache.buffer[layer_id]
                    if pool._is_layer_owned(layer_id)
                    else None
                )
                pool._broadcast_tensor_from_owner(
                    pool.index_key_cache.remote_buffer, layer_id, src_tensor=src
                )
                assert torch.equal(
                    pool.index_key_cache.remote_buffer[expected_pages],
                    expected_idx[expected_pages],
                )
                assert torch.all(pool.index_key_cache.remote_buffer[unselected] == 255)

            # Full-pool fallback (plan=None) refreshes all pages including unselected ones.
            pool.batch_page_broadcast_plan = None
            pool.remote_kv_buffer.fill_(-7.0)
            src1 = pool.kv_buffer[1] if pool._is_layer_owned(1) else None
            pool._broadcast_tensor_from_owner(pool.remote_kv_buffer, 1, src_tensor=src1)
            torch.testing.assert_close(pool.remote_kv_buffer, kv_owner_1)
    finally:
        dist.destroy_process_group()


class TestLayerSplitPrerequisites(CustomTestCase):
    def _make_prefetch_pool(self, *, asynchronous: bool = False):
        calls = []
        pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
        pool.start_layer = 100
        pool.remote_kv_layer_id = None
        pool.pending_remote_kv_layer_id = None
        pool.pending_remote_kv_broadcast = False
        pool.layer_transfer_counter = SimpleNamespace(
            wait_until=lambda layer, calls=calls: calls.append(("loaded", layer))
        )
        pool._is_layer_owned = lambda layer: False
        pool.kv_buffer = [object()] * 3
        pool.remote_kv_buffer = object()
        pool.layer_broadcast_comm = object() if asynchronous else None
        pool._broadcast_tensor_from_owner = lambda *a, **kw: calls.append("broadcast")
        pool._finalize_pending_kv_broadcast = lambda **kw: calls.append("finalize")
        pool.kv_broadcast_stream = SimpleNamespace(
            wait_stream=lambda stream: calls.append("producer")
        )

        @contextmanager
        def stream_scope(stream):
            calls.append("enter-broadcast-stream")
            yield

        pool.device_module = SimpleNamespace(current_stream=object, stream=stream_scope)
        return pool, calls

    def test_env_flags_defaults_and_overrides(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_ENABLE_DSA_LAYER_SPLIT_BATCH_PAGES", None)
            self.assertIs(envs.SGLANG_ENABLE_DSA_LAYER_SPLIT_BATCH_PAGES.get(), True)

            os.environ["SGLANG_ENABLE_DSA_LAYER_SPLIT_BATCH_PAGES"] = "0"
            self.assertIs(envs.SGLANG_ENABLE_DSA_LAYER_SPLIT_BATCH_PAGES.get(), False)

    def test_page_union_covers_prefix_partial_and_null_pages(self):
        table = torch.stack((torch.arange(128, 256), torch.arange(320, 448)))
        pages = build_batch_page_ids(table, torch.tensor([65, 64]), 64, 8)
        torch.testing.assert_close(pages, torch.tensor([0, 2, 3, 5]))

    def test_page_transport_reuses_workspace_and_preserves_other_rows(self):
        pages = torch.tensor([3, 0])
        for dtype in (torch.uint8, torch.bfloat16):
            source = torch.arange(40).reshape(5, 8).to(dtype)
            destination = torch.full_like(source, 17)
            plan = BatchPageBroadcastPlan(pages)
            pointers = []
            for _ in range(2):
                plan.broadcast(
                    destination,
                    source,
                    lambda packed, pointers=pointers: pointers.append(
                        packed.data_ptr()
                    ),
                )
            torch.testing.assert_close(destination[pages], source[pages])
            self.assertTrue(torch.all(destination[[1, 2, 4]] == 17))
            self.assertEqual(pointers[0], pointers[1])

    def test_plan_admission_keeps_dense_and_disabled_fallbacks(self):
        cp_group = SimpleNamespace(device_group=None)
        with patch.object(
            split_mod,
            "get_parallel",
            return_value=SimpleNamespace(attn_cp_group=cp_group),
        ):
            for enabled, dense in (
                (False, False),
                (True, False),
                (True, True),
            ):
                with self.subTest(enabled=enabled, dense=dense):
                    pool = LayerSplitDSATokenToKVPool.__new__(
                        LayerSplitDSATokenToKVPool
                    )
                    pool.page_size = 64
                    pool.layer_shard_rank = 0
                    pool.batch_page_broadcast_enabled = enabled
                    pool.batch_page_broadcast_plan = object()
                    pool.remote_kv_buffer = torch.empty((640, 1, 2))
                    table = (
                        torch.arange(64, 448).reshape(1, -1)
                        if dense
                        else torch.arange(64, 128).reshape(1, -1)
                    )
                    pool.prepare_batch_page_broadcast_plan(
                        table, torch.tensor([table.shape[1]])
                    )
                    self.assertEqual(
                        pool.batch_page_broadcast_plan is not None,
                        enabled and not dense,
                    )

            # Sparse page count (< 60%) still falls back to full-pool transport
            # when combined KV + Indexer workspaces exceed the byte budget.
            pool = LayerSplitDSATokenToKVPool.__new__(LayerSplitDSATokenToKVPool)
            pool.page_size = 64
            pool.layer_shard_rank = 0
            pool.batch_page_broadcast_enabled = True
            pool.batch_page_broadcast_plan = object()
            pool.remote_kv_buffer = torch.empty((640, 1, 8), dtype=torch.bfloat16)
            pool.index_key_cache = SimpleNamespace(
                remote_buffer=torch.empty((10, 16), dtype=torch.uint8)
            )
            # 1 page = 64*8*2 (1024 B KV) + 16 B Indexer = 1040 B; 2 pages = 2080 B.
            table = torch.arange(64, 128).reshape(1, -1)
            pool.batch_page_workspace_budget_bytes = 2079
            pool.prepare_batch_page_broadcast_plan(table, torch.tensor([64]))
            self.assertIsNone(pool.batch_page_broadcast_plan)

            pool.batch_page_workspace_budget_bytes = 2080
            pool.prepare_batch_page_broadcast_plan(table, torch.tensor([64]))
            self.assertIsNotNone(pool.batch_page_broadcast_plan)

    def test_reset_joins_broadcast_before_dropping_batch_plan(self):
        pool, calls = self._make_prefetch_pool()
        pool.batch_page_broadcast_enabled = True
        old = pool.batch_page_broadcast_plan = object()
        pool.remote_kv_layer_id = 7
        pool.pending_remote_kv_layer_id = 8
        pool.index_key_cache = SimpleNamespace(remote_layer_id=7)
        pool._finalize_pending_kv_broadcast = lambda **kw: calls.append(
            pool.batch_page_broadcast_plan
        )
        pool.reset_batch_page_broadcast_plan()
        self.assertEqual(calls, [old])
        self.assertIsNone(pool.batch_page_broadcast_plan)
        self.assertIsNone(pool.remote_kv_layer_id)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertIsNone(pool.index_key_cache.remote_layer_id)

    def test_metadata_gates_tbo_prefill_graph_and_decode_graph_resets(self):
        class DispatchReached(Exception):
            pass

        def stop(*args, **kwargs):
            raise DispatchReached

        def make_backend(span, calls):
            pool = SimpleNamespace(
                reset_batch_page_broadcast_plan=lambda: calls.append("reset"),
                prepare_batch_page_broadcast_plan=lambda *args: calls.append("plan"),
            )
            table = torch.arange(64, 128).reshape(1, -1)
            backend = SimpleNamespace(
                token_to_kv_pool=pool,
                req_to_token=table,
                req_to_token_pool=SimpleNamespace(req_to_token=table),
                _gather_token_table=lambda t, idx, width: t[idx, :width],
                runner_ids=None,
                _kv_shard_pool=None,
                real_page_span=span,
                dsa_index_kpool=1,
                set_dsa_prefill_impl=stop,
                decode_cuda_graph_metadata={},
                _build_forward_metadata_cuda_graph=stop,
            )
            backend.init_forward_metadata = MethodType(
                dsa_backend_mod.DeepseekSparseAttnBackend.init_forward_metadata,
                backend,
            )
            return backend

        def make_batch(**extra):
            base = dict(
                batch_size=1,
                seq_lens=torch.tensor([64]),
                seq_lens_cpu=torch.tensor([64]),
                req_pool_indices=torch.tensor([0]),
                forward_mode=ForwardMode.EXTEND,
                tbo_children=None,
                tbo_parent_token_range=None,
                attn_cp_metadata=None,
                moe_num_token_non_padded=None,
            )
            base.update(extra)
            return SimpleNamespace(**base)

        with (
            patch.object(
                dsa_backend_mod, "can_dsa_prefill_cp_interleave", return_value=True
            ),
            patch.object(
                dsa_backend_mod,
                "compute_cu_seqlens",
                side_effect=lambda lengths: torch.cat(
                    (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0))
                ),
            ),
        ):
            cases = [
                ("eager_span64", 64, make_batch(), ["reset", "plan"]),
                ("span128", 128, make_batch(), ["reset"]),
                ("tbo_parent", 64, make_batch(tbo_children=[object()]), ["reset"]),
                (
                    "tbo_child",
                    64,
                    make_batch(tbo_parent_token_range=(0, 32)),
                    ["reset"],
                ),
                (
                    "bcg_graph_num_tokens",
                    64,
                    make_batch(attn_cp_metadata=SimpleNamespace(graph_num_tokens=64)),
                    ["reset"],
                ),
            ]
            for label, span, batch, expected in cases:
                with self.subTest(case=label):
                    calls = []
                    backend = make_backend(span, calls)
                    with self.assertRaises(DispatchReached):
                        backend.init_forward_metadata(batch)
                    self.assertEqual(calls, expected)

            # PrefillCudaGraphRunner sets ForwardContext.in_prefill_cuda_graph
            # so batch-page plans stay disabled during graph capture/replay.
            calls = []
            backend = make_backend(64, calls)
            runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
            with self.assertRaises(DispatchReached):
                runner._init_prefill_graph_eager_metadata(backend, make_batch())
            self.assertEqual(calls, ["reset"])
            self.assertFalse(has_forward_context())

            # Decode CUDA graph entries always reset the batch-page plan.
            for fn, args in (
                (
                    dsa_backend_mod.DeepseekSparseAttnBackend._apply_cuda_graph_metadata,
                    (1, None, None, None, ForwardMode.DECODE, None),
                ),
                (
                    dsa_backend_mod.DeepseekSparseAttnBackend.init_forward_metadata_replay_cuda_graph_from_precomputed,
                    (1, None, ForwardMode.DECODE),
                ),
            ):
                calls = []
                backend = make_backend(64, calls)
                with self.assertRaises(DispatchReached):
                    fn(backend, *args)
                self.assertEqual(calls, ["reset"])

    def test_two_rank_gloo_page_plan_broadcast_and_fallback(self):
        port = _find_free_port()
        mp.spawn(_gloo_two_rank_worker, args=(2, port), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()

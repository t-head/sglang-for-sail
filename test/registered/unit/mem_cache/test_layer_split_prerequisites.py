"""CPU regressions for the release backport of 2eee1e9ec.

Execute unchanged production AST definitions with runtime/import/native-copy
boundaries substituted. No accelerator or SGLang runtime is initialized.
SGLANG_TEST_SOURCE_REF selects a Git revision for the baseline control.
"""

import ast
import logging
import os
import runpy
import subprocess
import sys
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[4]
SOURCE_REF = os.environ.get("SGLANG_TEST_SOURCE_REF")
register_cpu_ci = runpy.run_path(str(ROOT / "python/sglang/test/ci/ci_register.py"))[
    "register_cpu_ci"
]
register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def source_tree(path):
    source = (
        subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{SOURCE_REF}:{path}"], text=True
        )
        if SOURCE_REF
        else (ROOT / path).read_text()
    )
    return ast.parse(source, filename=path)


def load(nodes, namespace):
    future = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *nodes], type_ignores=[])
    )
    exec(compile(module, "<production AST>", "exec"), namespace)  # noqa: S102


def load_class(path, owner, names, namespace):
    cls = next(
        n
        for n in source_tree(path).body
        if isinstance(n, ast.ClassDef) and n.name == owner
    )
    node = ast.ClassDef(
        name=owner,
        bases=[],
        keywords=[],
        decorator_list=[],
        body=[
            n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names
        ],
    )
    if not node.body:
        node.body = [ast.Pass()]
    load([node], namespace)
    return namespace[owner]


def fake_module(name, **values):
    module = types.ModuleType(name)
    module.__dict__.update(values)
    return module


SPLIT_PATH = "python/sglang/srt/mem_cache/dsa_cache_layer_split.py"
BACKEND_PATH = "python/sglang/srt/layers/attention/dsa_backend.py"


class TestLayerSplitPrerequisites(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = {"torch": torch, "logger": logging.getLogger(__name__)}
        cls.Split = load_class(
            SPLIT_PATH,
            "LayerSplitDSATokenToKVPool",
            [
                "prefetch_kv_buffer",
                "invalidate_kv_buffer_for_layer",
                "invalidate_index_buffer_for_layer",
                "reset_batch_page_broadcast",
                "_broadcast_tensor_from_owner",
                "begin_batch_page_broadcast",
            ],
            cls.ns,
        )
        cls.Index = load_class(
            SPLIT_PATH,
            "LayerSplitIndexKeyCache",
            ["get_buffer", "get_k_and_scale"],
            cls.ns,
        )
        cls.DSAHost = load_class(
            "python/sglang/srt/mem_cache/pool_host/dsa.py",
            "DSAIndexerPoolHost",
            ["load_to_device_per_layer", "backup_from_device_all_layer"],
            cls.ns,
        )
        cls.MLAHost = load_class(
            "python/sglang/srt/mem_cache/pool_host/mla.py",
            "MLATokenToKVPoolHost",
            ["load_to_device_per_layer"],
            cls.ns,
        )

    def prefetch_pool(self, *, asynchronous=False):
        calls = []
        pool = self.Split()
        pool.remote_kv_layer_id = None
        pool.pending_remote_kv_layer_id = None
        pool.pending_remote_kv_broadcast = False
        pool.layer_transfer_counter = SimpleNamespace(
            wait_until=lambda layer, calls=calls: calls.append(("loaded", layer))
        )
        pool._local_layer_idx = lambda layer: layer - 100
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

    def test_prefetch_waits_for_pool_counter_before_sync_and_async_reads(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pool, calls = self.prefetch_pool(asynchronous=asynchronous)
                pool.prefetch_kv_buffer(102)
                self.assertLess(calls.index(("loaded", 2)), calls.index("broadcast"))
                self.assertEqual(pool.pending_remote_kv_broadcast, asynchronous)

    def test_explicit_prefetch_coordinates_override_fallback(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pool, calls = self.prefetch_pool(asynchronous=asynchronous)
                explicit = SimpleNamespace(
                    wait_until=lambda layer, calls=calls: calls.append(
                        ("explicit", layer)
                    )
                )
                pool.prefetch_kv_buffer(102, explicit, 7)
                self.assertIn(("explicit", 7), calls)
                self.assertNotIn(("loaded", 2), calls)

    def test_partly_unspecified_prefetch_coordinates(self):
        pool, calls = self.prefetch_pool()
        pool.prefetch_kv_buffer(102, layer_transfer_idx=1)
        self.assertIn(("loaded", 1), calls)
        pool, calls = self.prefetch_pool()
        explicit = SimpleNamespace(
            wait_until=lambda layer, calls=calls: calls.append(("explicit", layer))
        )
        pool.prefetch_kv_buffer(102, layer_transfer_counter=explicit)
        self.assertIn(("explicit", 2), calls)

    def test_prefetch_no_counter_and_cached_layer(self):
        pool, calls = self.prefetch_pool()
        pool.layer_transfer_counter = None
        pool.prefetch_kv_buffer(102)
        self.assertEqual(calls, ["broadcast"])
        pool.prefetch_kv_buffer(102)
        self.assertEqual(calls, ["broadcast"])

    def test_fp4_direct_reads_retain_prefetch_and_transfer_order(self):
        calls = []
        cache = self.Index()
        cache.pool = SimpleNamespace(
            use_fp4_indexer=True,
            start_layer=100,
            layer_transfer_counter=SimpleNamespace(
                wait_until=lambda layer, calls=calls: calls.append(("loaded", layer))
            ),
            prefetch_kv_buffer=lambda layer, calls=calls: calls.append(
                ("prefetch", layer)
            ),
        )
        cache.get_broadcastable_buffer = lambda layer: (
            calls.append("index-broadcast") or "bytes"
        )
        self.assertEqual(cache.get_buffer(102), "bytes")
        self.assertEqual(calls, [("loaded", 2), "index-broadcast", ("prefetch", 102)])

    def test_get_k_and_scale_prefetches_once_for_each_index_format(self):
        self.ns["dsa_index_k_cache"] = SimpleNamespace(
            GetKAndS=SimpleNamespace(execute=lambda *args, **kw: "decoded")
        )
        for fp4 in (False, True):
            with self.subTest(fp4=fp4):
                calls = []
                cache = self.Index()
                cache.pool = SimpleNamespace(
                    use_fp4_indexer=fp4,
                    start_layer=0,
                    layer_transfer_counter=None,
                    prefetch_kv_buffer=lambda layer, calls=calls: calls.append(layer),
                )
                cache.get_broadcastable_buffer = lambda layer: "bytes"
                self.assertEqual(cache.get_k_and_scale(2, None, None, 0, 0), "decoded")
                self.assertEqual(calls, [2])

    def test_kv_invalidation_joins_pending_work_and_keeps_other_layers(self):
        for pending in (None, 7):
            pool, calls = self.prefetch_pool()
            pool.pending_remote_kv_layer_id = pending
            pool.remote_kv_layer_id = 7
            pool.invalidate_kv_buffer_for_layer(8)
            self.assertEqual(calls, [])
            self.assertEqual(pool.remote_kv_layer_id, 7)
            pool.invalidate_kv_buffer_for_layer(7)
            self.assertIsNone(pool.remote_kv_layer_id)
            self.assertEqual(calls, ["finalize"] if pending else [])

    def test_host_load_invalidates_non_owner_before_early_return(self):
        for indexer in (False, True):
            for sharded in (False, True):
                with self.subTest(indexer=indexer, sharded=sharded):
                    seen = []
                    device = SimpleNamespace(
                        start_layer=8,
                        invalidate_kv_buffer_for_layer=lambda layer, seen=seen: (
                            seen.append(("kv", layer))
                        ),
                        invalidate_index_buffer_for_layer=lambda layer, seen=seen: (
                            seen.append(("index", layer))
                        ),
                    )
                    host = SimpleNamespace(
                        _is_dummy=False,
                        _layer_shard_enabled=sharded,
                        _is_device_layer_sharded=lambda device, sharded=sharded: (
                            sharded
                        ),
                        _target_layer_indices=set(),
                        _is_device_layer_owned=lambda device, layer: False,
                    )
                    owner = self.DSAHost if indexer else self.MLAHost
                    owner.load_to_device_per_layer(
                        host, device, None, None, 3, "kernel"
                    )
                    self.assertEqual(
                        seen, [("index" if indexer else "kv", 11)] if sharded else []
                    )

    def test_host_load_preserves_owner_copy_and_draft_exclusion(self):
        self.ns["maybe_dcp_kernel_indices"] = lambda indices, *args: indices
        for indexer in (False, True):
            for draft in (False, True):
                with self.subTest(indexer=indexer, draft=draft):
                    seen = []
                    src, dst = (
                        torch.arange(16).reshape(2, 8),
                        torch.zeros((2, 8), dtype=torch.int64),
                    )

                    def copy(*, src, dst, src_indices, dst_indices, seen=seen, **kw):
                        seen.append("copy")
                        dst[dst_indices] = src[src_indices]

                    self.ns["transfer_kv_per_layer_mla"] = copy
                    device = SimpleNamespace(
                        start_layer=8,
                        invalidate_kv_buffer_for_layer=lambda layer, seen=seen: (
                            seen.append(layer)
                        ),
                        invalidate_index_buffer_for_layer=lambda layer, seen=seen: (
                            seen.append(layer)
                        ),
                    )
                    host = SimpleNamespace(
                        _is_dummy=False,
                        _layer_shard_enabled=True,
                        _is_device_layer_sharded=lambda device: True,
                        _is_device_layer_owned=lambda device, layer: True,
                        _target_layer_indices={3},
                        _host_layer_by_controller={3: 0},
                        _buffer_index_by_layer={3: 0},
                        device_kv_buffers=[dst],
                        kv_buffer=[src],
                        _host_layer_index=lambda layer: 0,
                        _draft_host_layer=lambda layer: 0,
                        packed_device_index_buffers=[dst],
                        index_k_with_scale_buffer=src.unsqueeze(0),
                        _get_indexer_page_indices=lambda h, d: (h, d),
                        _require_packed_device_rows=lambda kernel: None,
                        layout="layer_first",
                        can_use_jit=False,
                        token_stride_size=64,
                        indexer_page_stride_size=64,
                        dcp_size=1,
                        dcp_rank=0,
                    )
                    owner = self.DSAHost if indexer else self.MLAHost
                    indices = torch.tensor([0, 1])
                    owner.load_to_device_per_layer(
                        host, device, indices, indices, 3, "kernel", is_draft=draft
                    )
                    torch.testing.assert_close(dst, src)
                    self.assertEqual(seen, ([11] if not draft else []) + ["copy"])

    def test_draft_backup_keeps_release_logical_ids(self):
        mapping_ns = {}
        load(
            [
                n
                for n in source_tree(
                    "python/sglang/srt/mem_cache/hybrid_cache/host_pool_config.py"
                ).body
                if isinstance(n, ast.FunctionDef)
                and n.name == "with_packed_draft_layer_mapping"
            ],
            mapping_ns,
        )
        mapping = mapping_ns["with_packed_draft_layer_mapping"](
            {0: 20, 1: 22},
            transfer_layer_start=78,
            target_device_layer_num=78,
            draft_layer_num=2,
        )
        self.assertEqual(mapping, {0: 20, 1: 22, 78: 78, 79: 79})
        calls = []
        host = SimpleNamespace(
            _is_device_layer_sharded=lambda pool: True,
            _owned_device_layer_ids=lambda pool: [20, 22],
            _draft_device_layer_ids=[78, 79],
            _backup_from_device_per_layer=lambda pool, h, d, layer, io, **kw: (
                calls.append((layer, kw.get("is_draft", False)))
            ),
        )
        self.DSAHost.backup_from_device_all_layer(
            host, SimpleNamespace(layer_num=78), None, None, "kernel"
        )
        self.assertEqual(calls, [(20, False), (22, False), (78, True), (79, True)])

    def test_release_factory_already_propagates_fp4_policy_to_split_pool(self):
        ns = {
            "get_memory": lambda: SimpleNamespace(enable_hisparse=False),
            "current_platform": object(),
            "reject_out_of_tree_path": lambda *a, **kw: None,
            "_should_elide_dsa_index_k": lambda **kw: False,
            "get_exec": lambda: SimpleNamespace(
                features=SimpleNamespace(enable_memory_saver=False)
            ),
            "calculate_mla_kv_cache_dim": lambda **kw: 576,
            "get_dsa_index_head_dim": lambda config: 128,
            "get_dsa_index_kpool_compress": lambda config: 1,
            "max_speculative_num_draft_tokens": lambda: None,
            "is_kimi_k31": lambda config: False,
            "is_sail": lambda: True,
        }
        pool_type = load_class(
            "python/sglang/srt/mem_cache/memory_pool.py",
            "DSATokenToKVPool",
            ["use_fp4_indexer_for_current_platform"],
            ns,
        )
        factory = load_class(
            "python/sglang/srt/mem_cache/kv_cache_configurator.py",
            "KVCacheConfigurator",
            ["_build_dsa_kv_pool"],
            ns,
        )
        ns["DSATokenToKVPool"] = pool_type
        config = SimpleNamespace(
            kv_shard_rank=None,
            is_draft_worker=False,
            loc_space_scale=1,
            kv_cache_dtype=torch.bfloat16,
            pool_page_size=64,
            device="cpu",
            model_config=SimpleNamespace(
                hf_config=object(), kv_lora_rank=512, qk_rope_head_dim=64
            ),
            layer_info=SimpleNamespace(
                num_effective_layers=78, start_layer=0, end_layer=78
            ),
        )
        for split in (False, True):
            for enabled in (False, True):
                for kpool in (1, 2):
                    with self.subTest(split=split, enabled=enabled, kpool=kpool):
                        ns["get_dsa_index_kpool"] = lambda config, kpool=kpool: kpool
                        modules = {
                            "sglang.srt.layers.cp.utils": fake_module(
                                "sglang.srt.layers.cp.utils",
                                get_glm_dsa_cp_layer_shard_info=lambda config, split=split: (
                                    (0, 8) if split else (None, 1)
                                ),
                            ),
                            "sglang.srt.mem_cache.dsa_cache_layer_split": fake_module(
                                "sglang.srt.mem_cache.dsa_cache_layer_split",
                                LayerSplitDSATokenToKVPool=lambda *a, **kw: kw,
                            ),
                            "sglang.kernels.ops.attention.dsa.triton_kernel": fake_module(
                                "sglang.kernels.ops.attention.dsa.triton_kernel",
                                is_fp4_indexer_cache_enabled=lambda enabled=enabled: (
                                    enabled
                                ),
                            ),
                        }
                        with patch.dict(sys.modules, modules):
                            kwargs = factory._build_dsa_kv_pool(
                                config,
                                max_total_num_tokens=256,
                                max_running_requests=4,
                                dsa_pool_class=lambda *a, **kw: kw,
                            )
                        self.assertEqual(
                            kwargs["use_fp4_indexer"], enabled and kpool == 1
                        )
                        self.assertEqual(
                            kwargs.get("layer_shard_size"), 8 if split else None
                        )

    def plans(self):
        ns = {"torch": torch, "dist": torch.distributed}
        load(
            [
                n
                for n in source_tree(
                    "python/sglang/srt/mem_cache/layer_split_batch_pages.py"
                ).body
                if isinstance(n, (ast.FunctionDef, ast.ClassDef))
            ],
            ns,
        )
        return SimpleNamespace(**ns)

    def test_page_union_covers_prefix_partial_and_null_pages(self):
        plans = self.plans()
        table = torch.stack((torch.arange(128, 256), torch.arange(320, 448)))
        pages = plans.build_batch_page_ids(
            table, torch.tensor([65, 64]), 64, 8, verify=True
        )
        torch.testing.assert_close(pages, torch.tensor([0, 2, 3, 5]))
        with self.assertRaisesRegex(RuntimeError, "does not cover"):
            plans.build_batch_page_ids(
                torch.tensor([[64, 128]]), torch.tensor([2]), 64, 4, verify=True
            )

    def test_page_transport_reuses_workspace_and_preserves_other_rows(self):
        plans = self.plans()
        pages = torch.tensor([3, 0])
        for dtype in (torch.uint8, torch.bfloat16):
            source = torch.arange(40).reshape(5, 8).to(dtype)
            destination = torch.full_like(source, 17)
            plan = plans.BatchPageBroadcastPlan(pages)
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
        plans = self.plans()
        name = "sglang.srt.mem_cache.layer_split_batch_pages"
        self.ns["get_parallel"] = lambda: SimpleNamespace(
            attn_cp_group=SimpleNamespace(device_group=None)
        )
        for enabled, dense in ((False, False), (True, False), (True, True)):
            pool = self.Split()
            pool.page_size = 64
            pool.layer_shard_rank = 0
            pool.batch_page_broadcast_enabled = enabled
            pool.batch_page_broadcast_plan = None
            pool.batch_page_vector_scatter = False
            pool.batch_page_verify = True
            pool.remote_kv_buffer = torch.empty((640, 1, 2))
            table = (
                torch.arange(64, 448).reshape(1, -1)
                if dense
                else torch.arange(64, 128).reshape(1, -1)
            )
            with patch.dict(
                sys.modules,
                {
                    name: fake_module(
                        name,
                        BatchPageBroadcastPlan=plans.BatchPageBroadcastPlan,
                        build_batch_page_ids=plans.build_batch_page_ids,
                    )
                },
            ):
                pool.begin_batch_page_broadcast(table, torch.tensor([table.shape[1]]))
            self.assertEqual(
                pool.batch_page_broadcast_plan is not None, enabled and not dense
            )

    def test_reset_joins_broadcast_before_dropping_batch_plan(self):
        pool, calls = self.prefetch_pool()
        pool.batch_page_broadcast_enabled = True
        old = pool.batch_page_broadcast_plan = object()
        pool.remote_kv_layer_id = 7
        pool.pending_remote_kv_layer_id = 8
        pool.index_key_cache = SimpleNamespace(remote_layer_id=7)
        pool._finalize_pending_kv_broadcast = lambda **kw: calls.append(
            pool.batch_page_broadcast_plan
        )
        pool.reset_batch_page_broadcast()
        self.assertEqual(calls, [old])
        self.assertIsNone(pool.batch_page_broadcast_plan)
        self.assertIsNone(pool.remote_kv_layer_id)
        self.assertIsNone(pool.pending_remote_kv_layer_id)
        self.assertIsNone(pool.index_key_cache.remote_layer_id)

    def test_metadata_gates_and_all_graph_entries_reset_plan(self):
        ns = {
            "torch": torch,
            "compute_cu_seqlens": lambda lengths: torch.cat(
                (torch.zeros(1, dtype=torch.int32), lengths.cumsum(0))
            ),
            "can_dsa_prefill_cp_interleave": lambda batch: True,
        }
        load(
            [
                n
                for n in source_tree(BACKEND_PATH).body
                if isinstance(n, ast.FunctionDef) and n.name == "_eager_max_seqlen_k"
            ],
            ns,
        )
        backend_type = load_class(
            BACKEND_PATH,
            "DeepseekSparseAttnBackend",
            [
                "init_forward_metadata",
                "_apply_cuda_graph_metadata",
                "init_forward_metadata_replay_cuda_graph_from_precomputed",
            ],
            ns,
        )
        mode = runpy.run_path(
            str(ROOT / "python/sglang/srt/model_executor/forward_mode.py")
        )["ForwardMode"]

        class DispatchReached(Exception):
            pass

        def stop(*args, **kwargs):
            raise DispatchReached

        for span in (64, 128):
            calls = []
            table = torch.arange(64, 128).reshape(1, -1)
            backend = SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(
                    reset_batch_page_broadcast=lambda calls=calls: calls.append(
                        "reset"
                    ),
                    begin_batch_page_broadcast=lambda *args, calls=calls: calls.append(
                        "plan"
                    ),
                ),
                req_to_token=table,
                req_to_token_pool=SimpleNamespace(req_to_token=table),
                _gather_token_table=lambda table, indices, width: table[
                    indices, :width
                ],
                runner_ids=None,
                _kv_shard_pool=None,
                real_page_span=span,
                dsa_index_kpool=1,
                set_dsa_prefill_impl=stop,
                decode_cuda_graph_metadata={},
                _build_forward_metadata_cuda_graph=stop,
            )
            batch = SimpleNamespace(
                batch_size=1,
                seq_lens=torch.tensor([64]),
                seq_lens_cpu=torch.tensor([64]),
                req_pool_indices=torch.tensor([0]),
                forward_mode=mode.EXTEND,
            )
            with self.assertRaises(DispatchReached):
                backend_type.init_forward_metadata(backend, batch)
            self.assertEqual(calls, ["reset", "plan"] if span == 64 else ["reset"])
            calls.clear()
            with self.assertRaises(DispatchReached):
                backend_type._apply_cuda_graph_metadata(
                    backend, 1, None, None, None, mode.DECODE, None
                )
            self.assertEqual(calls, ["reset"])
            calls.clear()
            with self.assertRaises(DispatchReached):
                backend_type.init_forward_metadata_replay_cuda_graph_from_precomputed(
                    backend, 1, None, mode.DECODE
                )
            self.assertEqual(calls, ["reset"])

    def test_ragged_offsets_apply_before_padding(self):
        backend = next(
            n
            for n in source_tree(BACKEND_PATH).body
            if isinstance(n, ast.ClassDef) and n.name == "DeepseekSparseAttnBackend"
        )
        forward = next(
            n
            for n in backend.body
            if isinstance(n, ast.FunctionDef) and n.name == "forward_extend"
        )
        branch = next(
            n
            for n in ast.walk(forward)
            if isinstance(n, ast.If)
            and ast.unparse(n.test)
            == "topk_transform_method == TopkTransformMethod.RAGGED"
        )
        fn = ast.parse("def offset(self, topk_indices, metadata, q_nope): pass").body[0]
        fn.body = [
            *branch.body,
            ast.Return(value=ast.Name(id="topk_indices", ctx=ast.Load())),
        ]
        namespace = {"torch": torch}
        load([fn], namespace)

        def pad(rows, count):
            return torch.cat(
                (
                    rows,
                    torch.full(
                        (count - rows.shape[0], rows.shape[1]), -1, dtype=rows.dtype
                    ),
                )
            )

        for rows in (2, 3):
            for offsets in (torch.tensor([10, 20]), torch.tensor([[10], [20]])):
                topk = torch.tensor([[0, -1], [1, 2], [900, 901]])[:rows]
                result = namespace["offset"](
                    SimpleNamespace(_pad_topk_indices=pad),
                    topk,
                    SimpleNamespace(topk_indices_offset=offsets),
                    torch.zeros((4, 1)),
                )
                torch.testing.assert_close(
                    result, torch.tensor([[10, -1], [21, 22], [-1, -1], [-1, -1]])
                )

    def test_megamoe_waits_before_any_fused_compute(self):
        class ComputeReached(Exception):
            pass

        class Hidden:
            @property
            def shape(self):
                raise ComputeReached

        namespace = {
            "torch": SimpleNamespace(
                cuda=SimpleNamespace(current_stream=lambda: stream)
            ),
            "_use_amd_flydsl_mega_moe": lambda: False,
        }
        load(
            [
                n
                for n in source_tree("python/sglang/srt/layers/moe/mega_moe.py").body
                if isinstance(n, ast.FunctionDef) and n.name == "forward_mega_moe"
            ],
            namespace,
        )
        for pending in (False, True):
            stream = Mock()
            broadcast_stream = object()
            pool = SimpleNamespace(
                pending_remote_kv_broadcast=pending,
                kv_broadcast_stream=broadcast_stream,
            )
            module_name = "sglang.srt.model_executor.forward_context"
            with (
                patch.dict(
                    sys.modules,
                    {
                        module_name: fake_module(
                            module_name, get_token_to_kv_pool=lambda pool=pool: pool
                        )
                    },
                ),
                self.assertRaises(ComputeReached),
            ):
                namespace["forward_mega_moe"](None, Hidden())
            self.assertEqual(stream.wait_stream.call_count, int(pending))
            if pending:
                stream.wait_stream.assert_called_once_with(broadcast_stream)


if __name__ == "__main__":
    unittest.main()

import ctypes
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.hicache_hook import resolve_storage_layout_compatibility
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.device_pool_info import IndexKeyBufferInfo, IndexKeyLayout
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
    merge_l3_layouts,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.layout.mla import MLAKVView
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _import_hicache_nixl():
    try:
        from sglang.srt.mem_cache.storage.nixl.hicache_nixl import (
            HiCacheNixl,
            _HybridPoolContext,
        )

        return HiCacheNixl, _HybridPoolContext
    except ImportError:
        fake_nixl = ModuleType("nixl")
        fake_api = ModuleType("nixl._api")
        fake_api.nixl_agent = object
        fake_api.nixl_agent_config = object
        fake_api.nixlBind = object
        fake_nixl._api = fake_api
        with patch.dict(sys.modules, {"nixl": fake_nixl, "nixl._api": fake_api}):
            sys.modules.pop("sglang.srt.mem_cache.storage.nixl.hicache_nixl", None)
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import (
                HiCacheNixl,
                _HybridPoolContext,
            )

            return HiCacheNixl, _HybridPoolContext


class _FakeLayerSplitMLAPool(MLAKVView):
    layer_shard_enabled = True
    layer_shard_size = 8
    layer_shard_rank = 3
    storage_rank_replicated = True
    dtype = torch.bfloat16


class _FakeReplicatedMLAPool(MLAKVView):
    layer_shard_enabled = False
    storage_rank_replicated = True
    dtype = torch.bfloat16


class TestMooncakeLayerSplit(CustomTestCase):
    @staticmethod
    def _make_config(**overrides) -> HiCacheStorageConfig:
        fields = {
            "tp_rank": 0,
            "tp_size": 8,
            "pp_rank": 0,
            "pp_size": 1,
            "attn_cp_rank": 0,
            "attn_cp_size": 8,
            "is_mla_model": True,
            "enable_storage_metrics": False,
            "is_page_first_layout": False,
            "model_name": "glm/model",
        }
        fields.update(overrides)
        return HiCacheStorageConfig(**fields)

    @staticmethod
    def _make_mooncake_store(
        storage_config: HiCacheStorageConfig,
        *,
        extra_config: dict | None = None,
    ) -> MooncakeStore:
        store = object.__new__(MooncakeStore)
        store.storage_config = storage_config
        store.dcp_size = storage_config.dcp_size
        store.is_mla_backend = storage_config.is_mla_model
        store.pp_rank = storage_config.pp_rank
        store.pp_size = storage_config.pp_size
        store.registered_pools = {}
        store._supports_session_ids = False
        store._can_use_group_semantics = lambda: False

        store.config_prefix = MooncakeStore._build_config_prefix(
            storage_config, extra_config, store.dcp_size
        )
        return store

    @staticmethod
    def _make_dsa_pool(
        layout: str,
        *,
        layers: int = 3,
        page_bytes: int = 12,
        page_size: int = 4,
        page_num: int = 5,
        storage_pages_per_key: int = 1,
    ) -> DSAIndexerPoolHost:
        pool = object.__new__(DSAIndexerPoolHost)
        pool.layout = layout
        pool.page_size = page_size
        pool.dcp_size = 1
        pool.dcp_rank = 0
        pool.layer_num = layers
        pool.page_num = page_num
        pool.size = page_num * page_size
        pool.indexer_page_num = page_num
        pool.indexer_page_stride_size = page_bytes
        pool.storage_pages_per_key = storage_pages_per_key
        pool.indexer_dtype = torch.uint8
        if layout == "layer_first":
            pool.index_k_with_scale_buffer = torch.zeros(
                (layers, page_num, page_bytes), dtype=torch.uint8
            )
        else:
            pool.index_k_with_scale_buffer = torch.zeros(
                (page_num, layers, 1, page_bytes), dtype=torch.uint8
            )
        return pool

    def test_layout_layersplit_mooncake(self):
        cases = [
            # Active LayerSplit (CP > 1) keeps or normalizes to layer_first for both kernel and direct.
            ("mooncake", True, True, 8, "kernel", 1, "layer_first", "layer_first"),
            ("mooncake", True, True, 8, "direct", 1, "layer_first", "layer_first"),
            ("mooncake", True, True, 8, "kernel", 1, "page_first", "layer_first"),
            ("mooncake", True, True, 8, "direct", 1, "page_first_direct", "layer_first"),
            # Inactive LayerSplit (CP == 1 or enable_prefill_cp=False) must still normalize.
            ("mooncake", True, True, 1, "kernel", 1, "layer_first", "page_first"),
            ("mooncake", True, True, 1, "direct", 1, "layer_first", "page_first_direct"),
            ("mooncake", True, False, 8, "kernel", 1, "layer_first", "page_first"),
            # Existing combinations unchanged.
            ("mooncake", False, False, 1, "kernel", 1, "layer_first", "page_first"),
            ("npu_memcache", True, True, 8, "kernel", 1, "layer_first", "page_first"),
            ("file", True, True, 8, "kernel", 1, "layer_first", "layer_first"),
            ("mooncake", False, False, 1, "kernel", 4, "layer_first", "layer_first"),
            ("mooncake", False, False, 1, "kernel", 4, "page_first", "page_first"),
        ]
        for (
            backend,
            split,
            prefill_cp,
            cp_size,
            io,
            dcp,
            initial_layout,
            expected,
        ) in cases:
            with self.subTest(
                backend=backend,
                split=split,
                prefill_cp=prefill_cp,
                cp_size=cp_size,
                io=io,
                dcp=dcp,
                initial_layout=initial_layout,
            ):
                args = SimpleNamespace(
                    hicache_storage_backend=backend,
                    dcp_size=dcp,
                    hicache_mem_layout=initial_layout,
                    hicache_io_backend=io,
                    enable_dsa_cache_layer_split=split,
                    enable_prefill_cp=prefill_cp,
                    attn_cp_size=cp_size,
                )
                with patch(
                    "sglang.srt.arg_groups.hicache_hook.resolving_view",
                    lambda a: a,
                ), patch(
                    "sglang.srt.arg_groups.hicache_hook.declare_resolution",
                    lambda a, _reason, **vals: a.__dict__.update(vals),
                ):
                    resolve_storage_layout_compatibility(args)
                self.assertEqual(args.hicache_mem_layout, expected)

    def test_config_propagates_layer_owner_and_attn_tp_rank(self):
        controller = object.__new__(HiCacheController)
        controller.mem_pool_device = _FakeLayerSplitMLAPool()
        controller.mem_pool_host = SimpleNamespace(layout="layer_first")
        controller.storage_host_pool = controller.mem_pool_host
        controller.get_attn_cp_rank_and_size = lambda: (3, 8)
        controller.enable_storage_metrics = False
        controller.page_size = 64
        controller._build_unified_plan = lambda name, cp_size: None

        with get_parallel().override(
            tp_rank=3,
            tp_size=8,
            pp_rank=0,
            pp_size=1,
            attn_tp_rank=1,
            attn_tp_size=2,
            attn_dp_rank=0,
            attn_dp_size=1,
            attn_dcp_size=1,
            attn_dcp_rank=0,
        ), patch(
            "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
            return_value=False,
        ), patch(
            "sglang.srt.managers.cache_controller.storage_model_name",
            side_effect=lambda name, pool, dtype=None: name,
        ):
            cfg = controller._generate_storage_config("glm")
            self.assertEqual(
                (cfg.layer_shard_size, cfg.layer_shard_rank, cfg.attn_tp_rank),
                (8, 3, 1),
            )

            controller.mem_pool_device = _FakeReplicatedMLAPool()
            cfg = controller._generate_storage_config("glm")
            self.assertEqual(
                (cfg.layer_shard_size, cfg.layer_shard_rank, cfg.attn_tp_rank),
                (1, 0, None),
            )

    def test_shard_keys_isolate_and_share_via_real_init_prefix(self):
        def build_tagged(cfg: HiCacheStorageConfig):
            store = self._make_mooncake_store(
                cfg, extra_config={"extra_backend_tag": "layersplit-test"}
            )
            return store._tag_keys(["page-A", "page-B"])

        keys = [
            build_tagged(self._make_config(layer_shard_size=4, layer_shard_rank=rank))
            for rank in range(4)
        ]
        self.assertEqual(len({tuple(key) for key in keys}), 4)
        self.assertEqual(
            keys[2],
            build_tagged(self._make_config(layer_shard_size=4, layer_shard_rank=2)),
        )
        self.assertNotEqual(
            keys[0],
            build_tagged(self._make_config(layer_shard_size=8, layer_shard_rank=0)),
        )
        self.assertNotEqual(keys[0], build_tagged(self._make_config()))

    def test_invalid_shard_config_rejected(self):
        for size, rank in [(0, 0), (-1, 0), (4, -1), (4, 4)]:
            with self.subTest(size=size, rank=rank), self.assertRaises(ValueError):
                self._make_config(layer_shard_size=size, layer_shard_rank=rank)

    def test_mooncake_layer_shard_writers_tp8_cp8_and_tp8_cp4(self):
        # TP8/CP8: attn_tp_size=1 so every rank has attn_tp_rank=0 and writes its shard.
        for rank in range(8):
            controller = object.__new__(HiCacheController)
            controller.storage_backend_type = "mooncake"
            controller.storage_config = self._make_config(
                tp_rank=rank,
                attn_cp_rank=rank,
                attn_cp_size=8,
                layer_shard_size=8,
                layer_shard_rank=rank,
                attn_tp_rank=0,
            )
            self.assertFalse(controller.backup_skip)

        # TP8/CP4: 2 attention-TP replicas per CP shard -> only attn_tp_rank == 0 writes.
        writers = []
        for rank in range(8):
            cp_rank = rank // 2
            attn_tp_rank = rank % 2
            controller = object.__new__(HiCacheController)
            controller.storage_backend_type = "mooncake"
            controller.storage_config = self._make_config(
                tp_rank=rank,
                attn_cp_rank=cp_rank,
                attn_cp_size=4,
                layer_shard_size=4,
                layer_shard_rank=cp_rank,
                attn_tp_rank=attn_tp_rank,
            )
            if not controller.backup_skip:
                writers.append((rank, cp_rank, attn_tp_rank))
        self.assertEqual(writers, [(0, 0, 0), (2, 1, 0), (4, 2, 0), (6, 3, 0)])

        # Fallback without attn_tp_rank still chooses one writer per shard.
        fallback_writers = []
        for rank in range(8):
            cp_rank = rank // 2
            controller = object.__new__(HiCacheController)
            controller.storage_backend_type = "mooncake"
            controller.storage_config = self._make_config(
                tp_rank=rank,
                attn_cp_rank=cp_rank,
                attn_cp_size=4,
                layer_shard_size=4,
                layer_shard_rank=cp_rank,
                attn_tp_rank=None,
            )
            if not controller.backup_skip:
                fallback_writers.append(rank)
        self.assertEqual(fallback_writers, [0, 2, 4, 6])

    def test_writer_other_backends_replicated_mla_and_dcp(self):
        for backend in ("mooncake", "file", "nixl", "dynamic"):
            for rank in range(8):
                cfg = self._make_config(tp_rank=rank)
                controller = object.__new__(HiCacheController)
                controller.storage_backend_type = backend
                controller.storage_config = cfg
                self.assertEqual(controller.backup_skip, rank != 0)
                if backend != "mooncake":
                    controller.storage_config = self._make_config(
                        tp_rank=rank, layer_shard_size=8, layer_shard_rank=rank
                    )
                    self.assertEqual(controller.backup_skip, rank != 0)
                controller.storage_config = self._make_config(
                    tp_rank=rank, is_mla_model=False
                )
                self.assertFalse(controller.backup_skip)

        for rank in range(8):
            cfg = self._make_config(
                tp_rank=rank,
                dcp_size=4,
                dcp_rank=rank % 4,
                logical_page_size=256,
            )
            controller = object.__new__(HiCacheController)
            controller.storage_backend_type = "mooncake"
            controller.storage_config = cfg
            self.assertEqual(controller.backup_skip, rank >= 4)

    def test_describe_l3_object_layout_and_merge_layersplit(self):
        layouts = []
        for rank in range(8):
            store = self._make_mooncake_store(
                self._make_config(
                    tp_rank=rank,
                    attn_cp_rank=rank,
                    attn_cp_size=8,
                    layer_shard_size=8,
                    layer_shard_rank=rank,
                )
            )
            layout = store.describe_l3_object_layout(
                sidecar_pool_specs=(),
                window_trailing_pages={},
                page_size=64,
            )
            self.assertFalse(layout["enabled"])
            self.assertIsNone(layout["hicache_object_layout"]["key_prefix"])
            self.assertIn("layer-sharded", layout["reason"])
            layouts.append(layout)

        merged = merge_l3_layouts(layouts)
        self.assertEqual(merged, layouts[0])
        self.assertNotIn("Inconsistent", merged["reason"])

    def test_mla_layer_first_excludes_uneven_shard_padding_rows(self):
        # Simulate 78 layers / 8 ranks on rank 7: target_layer_num=10, 9 owned target
        # layers in rows 0..8, row 9 unused padding, plus 1 packed draft at row 10.
        host = object.__new__(MLATokenToKVPoolHost)
        host.layout = "layer_first"
        host.dtype = torch.bfloat16
        host.kv_cache_dim = 16
        host.page_size = 4
        host.dcp_size = 1
        host.dcp_rank = 0
        host.size = 16
        host.layer_num = 11
        host._layer_shard_enabled = True
        host._host_layer_by_controller = {
            **{69 + i: i for i in range(9)},
            78: 10,
        }
        host.kv_buffer = torch.zeros((11, 16, 16), dtype=torch.bfloat16)

        indices = torch.arange(0, 8, dtype=torch.int64)
        ptrs, sizes = host.get_page_buffer_meta(indices)
        base = host.kv_buffer.data_ptr()
        elem = host.dtype.itemsize
        layer_stride = host.size * host.kv_cache_dim * elem
        page_stride = host.page_size * host.kv_cache_dim * elem
        expected_layers = (*range(9), 10)
        expected_ptrs = [
            base + page * page_stride + layer * layer_stride
            for page in (0, 1)
            for layer in expected_layers
        ]
        self.assertEqual(ptrs, expected_ptrs)
        self.assertEqual(sizes, [page_stride] * len(expected_ptrs))
        # Row 9 (padding) must never appear.
        padding_ptrs = {base + page * page_stride + 9 * layer_stride for page in (0, 1)}
        self.assertTrue(padding_ptrs.isdisjoint(ptrs))

        # Unsharded host pool keeps all range(layer_num) rows.
        host._layer_shard_enabled = False
        ptrs_all, _ = host.get_page_buffer_meta(indices)
        self.assertEqual(len(ptrs_all), 2 * host.layer_num)

    def test_dsa_layer_first_pointer_roundtrip_and_grouped_pages(self):
        indices = torch.tensor([12, 13, 14, 15, 4, 5, 6, 7], dtype=torch.int64)
        for layers in (1, 3, 7):
            for page_bytes in (12, 20, 32):
                with self.subTest(layers=layers, page_bytes=page_bytes):
                    pool = self._make_dsa_pool(
                        "layer_first", layers=layers, page_bytes=page_bytes
                    )
                    total = pool.index_k_with_scale_buffer.numel()
                    expected = torch.tensor(
                        [(i * 17 + 3) % 256 for i in range(total)],
                        dtype=torch.uint8,
                    ).reshape_as(pool.index_k_with_scale_buffer)
                    pool.index_k_with_scale_buffer.copy_(expected)

                    pointers, sizes = pool.get_page_buffer_meta(indices)
                    groups, lengths = MooncakeStore._pack_multi_buffer_meta(
                        ["A", "B"], pointers, sizes
                    )
                    if isinstance(groups[0], int):
                        groups = [[pointer] for pointer in groups]
                        lengths = [[size] for size in lengths]
                    objects = [
                        b"".join(
                            ctypes.string_at(pointer, size)
                            for pointer, size in zip(group, lens)
                        )
                        for group, lens in zip(groups, lengths)
                    ]
                    for obj, page in zip(objects, (3, 1)):
                        want = b"".join(
                            bytes(expected[layer, page].tolist())
                            for layer in range(layers)
                        )
                        self.assertEqual(obj, want)

                    pool.index_k_with_scale_buffer.zero_()
                    for obj, group, lens in zip(objects, groups, lengths):
                        offset = 0
                        for pointer, length in zip(group, lens):
                            ctypes.memmove(
                                pointer, obj[offset : offset + length], length
                            )
                            offset += length
                    for layer in range(layers):
                        for page in range(5):
                            if page in (3, 1):
                                torch.testing.assert_close(
                                    pool.index_k_with_scale_buffer[layer, page],
                                    expected[layer, page],
                                )
                            else:
                                self.assertEqual(
                                    pool.index_k_with_scale_buffer[layer, page]
                                    .sum()
                                    .item(),
                                    0,
                                )

        # page_first / page_first_direct unchanged
        for layout in ("page_first", "page_first_direct"):
            pool = self._make_dsa_pool(layout, layers=3, page_bytes=12)
            pointers, sizes = pool.get_page_buffer_meta(
                torch.tensor([8, 9, 10, 11], dtype=torch.int64)
            )
            base = pool.index_k_with_scale_buffer.data_ptr()
            self.assertEqual(pointers, [base + 2 * 3 * 12])
            self.assertEqual(sizes, [36])

        # Grouped storage pages (storage_pages_per_key=2)
        grouped = self._make_dsa_pool(
            "layer_first", layers=3, page_bytes=12, storage_pages_per_key=2
        )
        base = grouped.index_k_with_scale_buffer.data_ptr()
        pointers, sizes = grouped.get_page_buffer_meta(
            torch.tensor([*range(8, 16), *range(8)], dtype=torch.int64)
        )
        self.assertEqual(
            pointers,
            [base + (layer * 5 + page) * 12 for page in (2, 0) for layer in range(3)],
        )
        self.assertEqual(sizes, [24] * 6)

    def test_zero_layer_indexer_sidecar_noop_in_mooncake_and_nixl(self):
        empty_pool = self._make_dsa_pool("layer_first", layers=0, page_bytes=12)
        indices = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64)
        self.assertEqual(empty_pool.get_page_buffer_meta(indices), ([], []))

        store = self._make_mooncake_store(
            self._make_config(layer_shard_size=8, layer_shard_rank=7)
        )
        store.mem_pool_host = SimpleNamespace(kv_buffer=object())
        store.registered_pools = {PoolName.INDEXER: empty_pool}
        store.batch_exists = lambda keys, extra_info=None: len(keys)
        store._batch_exist = lambda keys: self.fail(
            f"zero-layer sidecar should not query Mooncake: {keys}"
        )
        store._request_context_from_extra_info = lambda extra_info: {}

        class _NoopCtx:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        store.request_context = lambda **kwargs: _NoopCtx()

        transfer = PoolTransfer(
            name=PoolName.INDEXER,
            host_indices=indices,
            keys=["k0", "k1"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        )
        exists_res = store.batch_exists_v2(["k0", "k1"], [transfer])
        self.assertEqual(exists_res.kv_hit_pages, 2)
        self.assertEqual(exists_res.restorable_prefix_pages, [1, 2])
        self.assertEqual(
            store._batch_io_v2([transfer], is_set=True),
            {str(PoolName.INDEXER): [True, True]},
        )
        self.assertEqual(
            store._batch_io_v2([transfer], is_set=False),
            {str(PoolName.INDEXER): [True, True]},
        )

        # HiCacheNixl key multiplier and zero-layer registration + no-op handling
        # (including O_DIRECT where needs_page_alignment=True).
        HiCacheNixl, _ = _import_hicache_nixl()
        for needs_page_alignment in (True, False):
            with self.subTest(needs_page_alignment=needs_page_alignment):
                nixl = object.__new__(HiCacheNixl)
                nixl.registered_pools = {}
                nixl._hybrid_pool_ctx = {}
                nixl.needs_page_alignment = needs_page_alignment
                nixl._pre_register_host = lambda *args, **kwargs: self.fail(
                    "zero-layer sidecar should not register memory with NIXL"
                )
                nixl._alloc_registered = lambda *args, **kwargs: self.fail(
                    "zero-layer sidecar should not allocate NIXL bounce buffers"
                )
                nixl.register_mem_host_pool_v2(empty_pool, PoolName.INDEXER)
                nixl.batch_exists = lambda keys, extra_info=None: len(keys)
                nixl._query_keys_exist = lambda keys: self.fail(
                    f"zero-layer sidecar should not query NIXL: {keys}"
                )
                self.assertEqual(
                    nixl.batch_exists_v2(["k0", "k1"], [transfer]).kv_hit_pages, 2
                )
                self.assertEqual(
                    nixl.batch_get_v2([transfer]), {str(PoolName.INDEXER): [True, True]}
                )
                self.assertEqual(
                    nixl.batch_set_v2([transfer]), {str(PoolName.INDEXER): [True, True]}
                )
        lf_pool = self._make_dsa_pool("layer_first", layers=4, page_bytes=12)
        pf_pool = self._make_dsa_pool("page_first", layers=4, page_bytes=12)
        nixl = object.__new__(HiCacheNixl)
        self.assertEqual(nixl._get_hybrid_key_multiplier(PoolName.INDEXER, lf_pool), 4)
        self.assertEqual(nixl._get_hybrid_key_multiplier(PoolName.INDEXER, pf_pool), 1)

    def test_zero_layer_dsa_indexer_pool_init_with_default_allocator(self):
        buffer_info = IndexKeyBufferInfo(
            page_size=4,
            buffers=(),
            compress_ratio=1,
            key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
        )
        indices = torch.arange(8, dtype=torch.int64)
        for layout in ("layer_first", "page_first"):
            with self.subTest(layout=layout):
                with patch(
                    "sglang.srt.mem_cache.pool_host.dsa.host_memory_preflight",
                    return_value=(0, 1 << 30),
                ):
                    pool = DSAIndexerPoolHost(
                        buffer_info=buffer_info,
                        layer_mapping={},
                        target_device_layer_num=4,
                        num_host_pages=4,
                        transfer_page_size=4,
                        layout=layout,
                        buffer_device="cpu",
                        dtype=torch.bfloat16,
                        layer_sharded=True,
                        pin_memory=False,
                        allocator_type="default",
                    )
                try:
                    self.assertEqual(pool.layer_num, 0)
                    self.assertEqual(pool.index_k_with_scale_buffer.numel(), 0)
                    self.assertEqual(pool.get_page_buffer_meta(indices), ([], []))
                finally:
                    pool.destroy()

    def test_empty_primary_mla_layer_shard_noop_in_mooncake(self):
        # When attn_cp_size exceeds model layer count with no draft layers,
        # a rank can own 0 active KV layers even though kv_buffer has padding rows.
        host = object.__new__(MLATokenToKVPoolHost)
        host.layout = "layer_first"
        host.dtype = torch.bfloat16
        host.kv_cache_dim = 16
        host.page_size = 4
        host.dcp_size = 1
        host.dcp_rank = 0
        host.size = 16
        host.layer_num = 1
        host._layer_shard_enabled = True
        host._host_layer_by_controller = {}
        host.kv_buffer = torch.zeros((1, 16, 16), dtype=torch.bfloat16)

        indices = torch.arange(8, dtype=torch.int64)
        self.assertEqual(host._active_host_layer_ids(), ())
        self.assertEqual(host.get_page_buffer_meta(indices), ([], []))

        store = self._make_mooncake_store(
            self._make_config(layer_shard_size=8, layer_shard_rank=7)
        )
        store.mem_pool_host = host
        store._batch_exist = lambda keys: self.fail(
            f"empty primary shard should not query Mooncake: {keys}"
        )
        store._get_batch_zero_copy_impl = lambda *args, **kwargs: self.fail(
            "empty primary shard should not issue Mooncake get"
        )
        store._put_batch_zero_copy_impl = lambda *args, **kwargs: self.fail(
            "empty primary shard should not issue Mooncake put"
        )

        self.assertEqual(store.batch_exists(["k0", "k1"]), 2)
        self.assertEqual(store.batch_get_v1(["k0", "k1"], indices), [True, True])
        self.assertEqual(store.batch_set_v1(["k0", "k1"], indices), [True, True])
        with self.assertRaises(ValueError):
            MooncakeStore._pack_multi_buffer_meta(["k0", "k1"], [], [])

    def test_hybrid_backup_caps_completed_tokens_on_sidecar_failure(self):
        def run_case(transfers, sidecar_results, kv_completed_pages=4):
            ctrl = object.__new__(HybridCacheController)
            ctrl.page_size = 64
            ctrl.storage_stop_event = SimpleNamespace(is_set=lambda: False)
            ctrl.storage_backend_type = "mooncake"
            ctrl.storage_config = self._make_config(
                tp_rank=0, layer_shard_size=8, layer_shard_rank=0, attn_tp_rank=0
            )
            ctrl.storage_backend = SimpleNamespace(
                batch_set_v2=lambda tfs, extra_info=None: sidecar_results
            )
            ctrl._resolve_sidecar_kv_derived_pool_transfers = lambda op: None
            ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None

            def fake_kv_backup(op):
                op.completed_tokens = kv_completed_pages * ctrl.page_size

            ctrl._page_backup_kv_with_trace = fake_kv_backup

            op = SimpleNamespace(
                id=1,
                prefix_keys=[],
                hash_value=["h0", "h1", "h2", "h3"],
                pool_transfers=transfers,
                pool_storage_result=PoolTransferResult(0, {}),
                completed_tokens=0,
            )
            with patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._init_op_trace"
            ), patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._finish_op_trace"
            ), patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._storage_trace_extra",
                return_value=None,
            ):
                ctrl._page_backup_with_stable_layout(op)
            return op.completed_tokens

        idx_tf = PoolTransfer(
            name=PoolName.INDEXER,
            keys=["h0", "h1", "h2", "h3"],
            hit_policy=PoolHitPolicy.ALL_PAGES,
        )
        # Partial leading success caps completed_tokens to 2 pages.
        self.assertEqual(
            run_case([idx_tf], {str(PoolName.INDEXER): [True, True, False, True]}),
            2 * 64,
        )
        # Full sidecar failure caps completed_tokens to 0.
        self.assertEqual(
            run_case([idx_tf], {str(PoolName.INDEXER): [False, False, False, False]}),
            0,
        )
        # Full success preserves KV completed_tokens.
        self.assertEqual(
            run_case([idx_tf], {str(PoolName.INDEXER): [True, True, True, True]}),
            4 * 64,
        )
        # TRAILING_PAGES failure caps to 0.
        mamba_tf = PoolTransfer(
            name=PoolName.MAMBA,
            keys=["h3"],
            hit_policy=PoolHitPolicy.TRAILING_PAGES,
        )
        self.assertEqual(
            run_case([mamba_tf], {str(PoolName.MAMBA): [False]}),
            0,
        )
        # BLOCK_GROUPS never gates KV completion.
        c128_tf = PoolTransfer(
            name=PoolName.DEEPSEEK_V4_C128,
            keys=["b0"],
            hit_policy=PoolHitPolicy.BLOCK_GROUPS,
        )
        self.assertEqual(
            run_case([c128_tf], {str(PoolName.DEEPSEEK_V4_C128): [False]}),
            4 * 64,
        )

        # Partial KV progress before an exception must still be capped by sidecar result.
        ctrl = object.__new__(HybridCacheController)
        ctrl.page_size = 64
        ctrl.storage_stop_event = SimpleNamespace(is_set=lambda: False)
        ctrl.storage_backend_type = "mooncake"
        ctrl.storage_config = self._make_config(
            tp_rank=0, layer_shard_size=8, layer_shard_rank=0, attn_tp_rank=0
        )
        ctrl.storage_backend = SimpleNamespace(
            batch_set_v2=lambda tfs, extra_info=None: {
                str(PoolName.INDEXER): [True, False, False, False]
            }
        )
        ctrl._resolve_sidecar_kv_derived_pool_transfers = lambda op: None
        ctrl._resolve_sidecar_nonkv_derived_pool_transfers = lambda op: None

        def failing_kv_backup(op):
            op.completed_tokens = 3 * ctrl.page_size
            raise RuntimeError("simulated second batch failure")

        ctrl._page_backup_kv_with_trace = failing_kv_backup
        op = SimpleNamespace(
            id=2,
            prefix_keys=[],
            hash_value=["h0", "h1", "h2", "h3"],
            pool_transfers=[idx_tf],
            pool_storage_result=PoolTransferResult(0, {}),
            completed_tokens=0,
        )
        with patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._init_op_trace"
        ), patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._finish_op_trace"
        ) as finish_trace, patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller._storage_trace_extra",
            return_value=None,
        ):
            with self.assertRaisesRegex(RuntimeError, "simulated second batch failure"):
                ctrl._page_backup_with_stable_layout(op)
        self.assertEqual(op.completed_tokens, 1 * 64)
        finish_trace.assert_called_once_with(op)


if __name__ == "__main__":
    unittest.main()

"""CPU regressions for LayerSplit storage identity, writers and Indexer I/O.

Execute production AST definitions with dependency/context stubs, without
importing SGLang or initializing devices/Mooncake. Pointer checks use real
ctypes Host allocations. Run from any checkout location with:

    python3 test/registered/unit/mem_cache/test_mooncake_layersplit.py -v

For a before/after control, set SGLANG_TEST_SOURCE_REF to a Git revision;
the tests then load production sources from that revision in the same repo.
"""

import ast
import ctypes
import dataclasses
import logging
import os
import runpy
import subprocess
import sys
import types
import typing
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[4]
SOURCE_REF = os.environ.get("SGLANG_TEST_SOURCE_REF")
# Load the real CI marker without importing SGLang's runtime dependencies.
register_cpu_ci = runpy.run_path(str(ROOT / "python/sglang/test/ci/ci_register.py"))[
    "register_cpu_ci"
]
register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def source_tree(relative):
    path = "python/sglang/" + relative
    if SOURCE_REF:
        source = subprocess.check_output(
            ["git", "-C", str(ROOT), "show", f"{SOURCE_REF}:{path}"], text=True
        )
    else:
        source = (ROOT / path).read_text()
    return ast.parse(source, filename=path)


def find_class(relative, name):
    return next(
        node
        for node in source_tree(relative).body
        if isinstance(node, ast.ClassDef) and node.name == name
    )


def load(nodes, namespace):
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    # Only execute selected definitions from the repository under test.
    exec(compile(module, "<production AST>", "exec"), namespace)  # noqa: S102


def load_methods(name, methods, namespace):
    load(
        [
            ast.ClassDef(
                name=name, bases=[], keywords=[], body=methods, decorator_list=[]
            )
        ],
        namespace,
    )
    return namespace[name]


class Indices(list):
    def tolist(self):
        return list(self)


class TestMooncakeLayerSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ns = dict(vars(typing), dataclass=dataclasses.dataclass)
        load(
            [find_class("srt/mem_cache/hicache_storage.py", "HiCacheStorageConfig")], ns
        )
        cls.Config = ns["HiCacheStorageConfig"]
        cls.device_type = type(
            "MLAKVView",
            (),
            {"layer_shard_enabled": False, "storage_rank_replicated": True},
        )
        ns.update(
            HiCacheStorageConfig=cls.Config,
            MLATokenToKVPool=cls.device_type,
            MLAKVView=cls.device_type,
            KVLayoutView=type("KVLayoutView", (), {}),
            get_parallel=lambda: types.SimpleNamespace(
                tp_rank=3,
                tp_size=8,
                pp_rank=0,
                pp_size=1,
                attn_dcp_size=1,
                attn_dcp_rank=0,
            ),
            is_dp_attention_enabled=lambda: False,
            storage_model_name=lambda name, pool, dtype=None: name,
            resolving_view=lambda args: args,
            declare_resolution=lambda args, reason, **values: args.__dict__.update(
                values
            ),
            logger=logging.getLogger(__name__),
        )
        controller = find_class("srt/managers/cache_controller.py", "HiCacheController")
        cls.Controller = load_methods(
            "Controller",
            [
                node
                for node in controller.body
                if isinstance(node, ast.FunctionDef)
                and node.name in ("backup_skip", "_generate_storage_config")
            ],
            ns,
        )
        layout = next(
            node
            for node in source_tree("srt/arg_groups/hicache_hook.py").body
            if isinstance(node, ast.FunctionDef)
            and node.name == "resolve_storage_layout_compatibility"
        )
        load([layout], ns)
        cls.resolve_layout = staticmethod(ns["resolve_storage_layout_compatibility"])
        indexer = find_class("srt/mem_cache/pool_host/dsa.py", "DSAIndexerPoolHost")
        cls.Indexer = load_methods(
            "Indexer",
            [
                node
                for node in indexer.body
                if isinstance(node, ast.FunctionDef)
                and node.name == "get_page_buffer_meta"
            ],
            ns,
        )
        store = find_class(
            "srt/mem_cache/storage/mooncake_store/mooncake_store.py", "MooncakeStore"
        )
        init = next(
            node
            for node in store.body
            if isinstance(node, ast.FunctionDef) and node.name == "__init__"
        )
        prefix_body = None
        for parent in ast.walk(init):
            body = getattr(parent, "body", None)
            if not isinstance(body, list):
                continue
            for i, statement in enumerate(body):
                if (
                    isinstance(statement, ast.Assign)
                    and isinstance(statement.value, ast.Constant)
                    and statement.value.value is None
                    and any(
                        ast.unparse(target) == "self.config_prefix"
                        for target in statement.targets
                    )
                ):
                    end = next(
                        j
                        for j in range(i + 1, len(body))
                        if isinstance(body[j], ast.If)
                        and ast.unparse(body[j].test) == "self.config.check_server"
                    )
                    prefix_body = body[i:end]
        assert prefix_body is not None
        prefix = ast.parse(
            "def build_prefix(self, storage_config, extra_config): pass"
        ).body[0]
        prefix.body = prefix_body
        cls.Store = load_methods(
            "Store",
            [
                prefix,
                *[
                    node
                    for node in store.body
                    if isinstance(node, ast.FunctionDef)
                    and node.name in ("_tag_keys", "_pack_multi_buffer_meta")
                ],
            ],
            ns,
        )

    def config(self, **overrides):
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
        # Supply metadata to old revisions too, isolating their key/writer behavior.
        known = {field.name for field in dataclasses.fields(self.Config)}
        extra = {name: fields.pop(name) for name in tuple(fields) if name not in known}
        cfg = self.Config(**fields)
        for name, value in extra.items():
            setattr(cfg, name, value)
        return cfg

    def tagged(self, cfg):
        store = self.Store()
        store.dcp_size = cfg.dcp_size
        store.build_prefix(cfg, {"extra_backend_tag": "layersplit-test"})
        return store._tag_keys(["page-A", "page-B"])

    def pool(self, layout, layers=3, page_bytes=12):
        pool = self.Indexer()
        pool.layout, pool.page_size, pool.layer_num = layout, 4, layers
        pool.indexer_page_num, pool.indexer_page_stride_size = 5, page_bytes
        pool.storage_page_span = pool.page_size
        pool.storage_pages_per_key = 1
        pool._storage_page_number = lambda index: int(index) // pool.page_size
        pool.indexer_dtype = types.SimpleNamespace(itemsize=1)
        pool.allocation = (ctypes.c_ubyte * (layers * 5 * page_bytes))()
        pool.index_k_with_scale_buffer = types.SimpleNamespace(
            data_ptr=lambda: ctypes.addressof(pool.allocation)
        )
        return pool

    def test_layout_layersplit_mooncake_kernel(self):
        args = types.SimpleNamespace(
            hicache_storage_backend="mooncake",
            dcp_size=1,
            hicache_mem_layout="layer_first",
            hicache_io_backend="kernel",
            enable_dsa_cache_layer_split=True,
        )
        self.resolve_layout(args)
        self.assertEqual(args.hicache_mem_layout, "layer_first")

    def test_layout_existing_combinations(self):
        for backend, split, io, dcp, expected in [
            ("mooncake", False, "kernel", 1, "page_first"),
            ("mooncake", True, "direct", 1, "page_first_direct"),
            ("npu_memcache", True, "kernel", 1, "page_first"),
            ("file", True, "kernel", 1, "layer_first"),
            ("mooncake", False, "kernel", 4, "layer_first"),
        ]:
            with self.subTest(backend=backend, split=split, io=io, dcp=dcp):
                args = types.SimpleNamespace(
                    hicache_storage_backend=backend,
                    dcp_size=dcp,
                    hicache_mem_layout="layer_first",
                    hicache_io_backend=io,
                    enable_dsa_cache_layer_split=split,
                )
                self.resolve_layout(args)
                self.assertEqual(args.hicache_mem_layout, expected)

    def test_config_propagates_layer_owner(self):
        controller = self.Controller()
        controller.mem_pool_device = self.device_type()
        controller.mem_pool_device.layer_shard_enabled = True
        controller.mem_pool_device.layer_shard_size = 8
        controller.mem_pool_device.layer_shard_rank = 3
        controller.mem_pool_host = types.SimpleNamespace(layout="layer_first")
        controller.storage_host_pool = controller.mem_pool_host
        controller.get_attn_cp_rank_and_size = lambda: (3, 8)
        controller.enable_storage_metrics = False
        controller.page_size = 64
        controller._build_unified_plan = lambda name, cp_size: None
        module_name = "sglang.srt.mem_cache.deepseek_v4_memory_pool"
        v4_module = types.ModuleType(module_name)
        v4_module.DeepSeekV4TokenToKVPool = type("DeepSeekV4TokenToKVPool", (), {})
        with patch.dict(sys.modules, {module_name: v4_module}):
            cfg = controller._generate_storage_config("glm")
            self.assertEqual((cfg.layer_shard_size, cfg.layer_shard_rank), (8, 3))
            # Inherit the ordinary pool's False; shard size/rank are absent.
            del controller.mem_pool_device.layer_shard_enabled
            del controller.mem_pool_device.layer_shard_size
            del controller.mem_pool_device.layer_shard_rank
            cfg = controller._generate_storage_config("glm")
            self.assertEqual((cfg.layer_shard_size, cfg.layer_shard_rank), (1, 0))

    def test_shard_keys_isolate_and_share(self):
        keys = [
            self.tagged(self.config(layer_shard_size=4, layer_shard_rank=rank))
            for rank in range(4)
        ]
        self.assertEqual(len({tuple(key) for key in keys}), 4)
        self.assertEqual(
            keys[2], self.tagged(self.config(layer_shard_size=4, layer_shard_rank=2))
        )
        self.assertNotEqual(
            keys[0], self.tagged(self.config(layer_shard_size=8, layer_shard_rank=0))
        )
        self.assertNotEqual(keys[0], self.tagged(self.config()))

    def test_invalid_shard_rank_rejected(self):
        for rank in (-1, 4):
            with self.subTest(rank=rank), self.assertRaises(ValueError):
                self.tagged(self.config(layer_shard_size=4, layer_shard_rank=rank))

    def test_mooncake_each_owner_writes(self):
        for rank in range(8):
            controller = self.Controller()
            controller.storage_backend_type = "mooncake"
            controller.storage_config = self.config(
                tp_rank=rank, layer_shard_size=8, layer_shard_rank=rank
            )
            self.assertFalse(controller.backup_skip)

    def test_writer_other_backends_and_replicated_mla(self):
        for backend in ("mooncake", "file", "nixl", "dynamic"):
            for rank in range(8):
                cfg = self.config(tp_rank=rank)
                controller = self.Controller()
                controller.storage_backend_type, controller.storage_config = (
                    backend,
                    cfg,
                )
                self.assertEqual(controller.backup_skip, rank != 0)
                if backend != "mooncake":
                    cfg.layer_shard_size = 8
                    self.assertEqual(controller.backup_skip, rank != 0)
                cfg.is_mla_model = False
                self.assertFalse(controller.backup_skip)

    def test_dcp_existing_writers_and_key_identity(self):
        for rank in range(8):
            cfg = self.config(
                tp_rank=rank, dcp_size=4, dcp_rank=rank % 4, logical_page_size=256
            )
            controller = self.Controller()
            controller.storage_backend_type, controller.storage_config = "mooncake", cfg
            self.assertEqual(controller.backup_skip, rank >= 4)
        key = self.tagged(self.config(dcp_size=4, logical_page_size=256))[0]
        self.assertIn("tp8_dcp4_page256_pp1_cp8", key)

    def test_layer_first_pointer_roundtrip(self):
        indices = Indices([12, 13, 14, 15, 4, 5, 6, 7])
        for layers in (1, 3, 7):
            for page_bytes in (12, 20, 32):
                with self.subTest(layers=layers, page_bytes=page_bytes):
                    pool = self.pool("layer_first", layers, page_bytes)
                    expected = bytes(
                        (i * 17 + 3) % 256 for i in range(len(pool.allocation))
                    )
                    ctypes.memmove(pool.allocation, expected, len(expected))
                    pointers, sizes = pool.get_page_buffer_meta(indices)
                    groups, lengths = self.Store._pack_multi_buffer_meta(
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
                        self.assertEqual(
                            obj,
                            b"".join(
                                expected[
                                    (layer * 5 + page) * page_bytes : (
                                        layer * 5 + page + 1
                                    )
                                    * page_bytes
                                ]
                                for layer in range(layers)
                            ),
                        )
                    ctypes.memset(pool.allocation, 0, len(pool.allocation))
                    for obj, group, lens in zip(objects, groups, lengths):
                        offset = 0
                        for pointer, length in zip(group, lens):
                            ctypes.memmove(
                                pointer, obj[offset : offset + length], length
                            )
                            offset += length
                    for layer in range(layers):
                        for page in range(5):
                            start = (layer * 5 + page) * page_bytes
                            actual = bytes(pool.allocation[start : start + page_bytes])
                            self.assertEqual(
                                actual,
                                expected[start : start + page_bytes]
                                if page in (3, 1)
                                else bytes(page_bytes),
                            )

    def test_page_first_metadata_unchanged(self):
        for layout in ("page_first", "page_first_direct"):
            pool = self.pool(layout)
            pointers, sizes = pool.get_page_buffer_meta(Indices([8, 9, 10, 11]))
            self.assertEqual(pointers, [ctypes.addressof(pool.allocation) + 2 * 3 * 12])
            self.assertEqual(sizes, [36])

    def test_layer_first_grouped_storage_pages(self):
        pool = self.pool("layer_first")
        pool.storage_pages_per_key = 2
        pool.storage_page_span = 8
        indices = Indices([*range(8, 16), *range(8)])
        pointers, sizes = pool.get_page_buffer_meta(indices)
        base = ctypes.addressof(pool.allocation)
        self.assertEqual(
            pointers,
            [base + (layer * 5 + page) * 12 for page in (2, 0) for layer in range(3)],
        )
        self.assertEqual(sizes, [24] * 6)


if __name__ == "__main__":
    unittest.main()

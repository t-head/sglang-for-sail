# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Unit tests for the native SAIL HGGC VMM memory saver backend."""

from __future__ import annotations

import ctypes
import importlib.machinery
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import patch

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.hardware_backend.sail import memory_saver as sail_ms
from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
    _TorchMemorySaverAdapterNoop,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class _FakeHggcNative:
    """In-memory model of sgl_kernel._hggc_memory_saver for deterministic tests."""

    __file__ = "/fake/sgl_kernel/_hggc_memory_saver.abi3.so"

    def __init__(self, *, poison_unbacked_resume: bool = False) -> None:
        self.on_allocate = None
        self.on_free = None
        self.poison_unbacked_resume = poison_unbacked_resume
        self.next_ptr = 0x100000
        self.segments: dict[int, dict[str, Any]] = {}
        self.fail_unmap_once: set[int] = set()
        self.fail_release_after_unmap_once: set[int] = set()
        self.fail_resume_copy_once: set[int] = set()
        self.suspend_calls: list[tuple[int, int]] = []
        self.resume_calls: list[tuple[int, int]] = []

    def init_module(self, allocate_cb, free_cb) -> None:
        self.on_allocate = allocate_cb
        self.on_free = free_cb

    def allocate(
        self, payload: bytes, device: int = 0, ptr: Optional[int] = None
    ) -> int:
        external = ptr is not None
        if ptr is None:
            ptr = self.next_ptr
            self.next_ptr += 0x10000
        self.segments[ptr] = {
            "device": device,
            "size": len(payload),
            "data": bytearray(payload),
            "external": external,
            "mapped": True,
            "has_handle": True,
        }
        assert self.on_allocate is not None
        self.on_allocate(device, len(payload), ptr)
        return ptr

    def free(self, ptr: int) -> None:
        self.segments.pop(ptr, None)
        if self.on_free is not None:
            self.on_free(ptr)

    def suspend(self, ptr: int, backup_ptr: int) -> None:
        self.suspend_calls.append((ptr, backup_ptr))
        seg = self.segments[ptr]
        if ptr in self.fail_unmap_once:
            self.fail_unmap_once.remove(ptr)
            raise RuntimeError("injected pre-unmap failure")
        if seg["mapped"] and backup_ptr:
            ctypes.memmove(backup_ptr, bytes(seg["data"]), seg["size"])
        seg["mapped"] = False
        if ptr in self.fail_release_after_unmap_once:
            self.fail_release_after_unmap_once.remove(ptr)
            raise RuntimeError("injected hgMemRelease failure")
        seg["has_handle"] = False
        seg["data"] = bytearray(seg["size"])

    def resume(self, ptr: int, backup_ptr: int) -> None:
        self.resume_calls.append((ptr, backup_ptr))
        seg = self.segments[ptr]
        was_mapped = seg["mapped"]
        seg["has_handle"] = True
        seg["mapped"] = True
        if ptr in self.fail_resume_copy_once:
            self.fail_resume_copy_once.remove(ptr)
            seg["mapped"] = False
            seg["has_handle"] = False
            raise RuntimeError("injected H2D copy failure")
        if backup_ptr:
            seg["data"] = bytearray(ctypes.string_at(backup_ptr, seg["size"]))
        elif not was_mapped:
            fill = b"\x5a" if self.poison_unbacked_resume else b"\x00"
            seg["data"] = bytearray(fill * seg["size"])
        if seg["external"]:
            ctypes.memmove(ptr, bytes(seg["data"]), seg["size"])

    def is_mapped(self, ptr: int) -> bool:
        return bool(self.segments[ptr]["mapped"])


class _FakePluggableAllocator:
    def __init__(self, so_path: str, alloc_fn: str, free_fn: str) -> None:
        self.so_path = so_path
        self.alloc_fn = alloc_fn
        self.free_fn = free_fn
        self._allocator = object()


class _FakeMemPool:
    def __init__(
        self, allocator, snapshot_segments: Optional[list[dict[str, Any]]] = None
    ) -> None:
        self.allocator = allocator
        self._snapshot = snapshot_segments if snapshot_segments is not None else []

    def snapshot(self):
        return list(self._snapshot)


class TestHggcMemorySaver(CustomTestCase):
    def setUp(self) -> None:
        sail_ms.HggcMemorySaver._instance = None
        sail_ms._warned_sail_cuda_graph = False
        self._cpu_backup_patch = patch.object(
            sail_ms,
            "_allocate_cpu_backup",
            side_effect=lambda size: torch.empty(
                size, dtype=torch.uint8, device="cpu", pin_memory=False
            ),
        )
        self._cpu_backup_patch.start()

    def tearDown(self) -> None:
        self._cpu_backup_patch.stop()
        sail_ms.HggcMemorySaver._instance = None
        sail_ms._warned_sail_cuda_graph = False

    def _patch_torch_mem_pool(self, snapshot_factory=None):
        entered_pools: list[Any] = []
        active_depth = {"cur": 0, "max": 0}

        def _make_pool(allocator):
            segs = snapshot_factory() if snapshot_factory is not None else []
            return _FakeMemPool(allocator, segs)

        @contextmanager
        def _use_mem_pool(pool):
            entered_pools.append(pool)
            active_depth["cur"] += 1
            active_depth["max"] = max(active_depth["max"], active_depth["cur"])
            try:
                yield
            finally:
                active_depth["cur"] -= 1

        patchers = (
            patch.object(
                torch.cuda.memory,
                "CUDAPluggableAllocator",
                _FakePluggableAllocator,
                create=True,
            ),
            patch.object(torch.cuda.memory, "MemPool", _make_pool, create=True),
            patch.object(torch.cuda.memory, "use_mem_pool", _use_mem_pool, create=True),
        )
        return entered_pools, active_depth, patchers

    def test_tag_isolation_trim_cpu_backup_and_discard_roundtrip(self) -> None:
        native = _FakeHggcNative()
        saver = sail_ms.HggcMemorySaver(native)
        pool_snapshots: list[dict[str, Any]] = []
        entered_pools, active_depth, patchers = self._patch_torch_mem_pool(
            snapshot_factory=lambda: pool_snapshots
        )
        with patchers[0], patchers[1], patchers[2]:
            with saver.region("weights", enable_cpu_backup=True):
                w_ptr = native.allocate(b"WEIGHTS!")
                dead_ptr = native.allocate(b"STAGING!")
                # Simulate a freed staging slab remaining in MemPool's free list on exit.
                pool_snapshots[:] = [
                    {"address": w_ptr, "allocated_size": 8},
                    {"address": dead_ptr, "allocated_size": 0},
                ]
            pool_snapshots.clear()
            with saver.region("kv_cache", enable_cpu_backup=False):
                kv_ptr = native.allocate(b"KV_DATA!")
                with saver.region("kv_cache", enable_cpu_backup=False):
                    kv_ptr_2 = native.allocate(b"KV_2222!")

        # Unused staging slab must be trimmed on region exit, never backed up on pause.
        self.assertNotIn(dead_ptr, saver._records)
        self.assertFalse(native.is_mapped(dead_ptr))
        self.assertEqual(active_depth["max"], 1)
        self.assertEqual(len(entered_pools), 2)
        self.assertIsNot(entered_pools[0], entered_pools[1])

        # Pause kv_cache only: weights remain mapped.
        saver.pause("kv_cache")
        self.assertTrue(native.is_mapped(w_ptr))
        self.assertFalse(native.is_mapped(kv_ptr))
        self.assertFalse(native.is_mapped(kv_ptr_2))
        self.assertIsNone(saver._records[kv_ptr].cpu_backup_tensor)

        # Pause weights with CPU backup, then resume and verify byte-for-byte restore.
        saver.pause("weights")
        self.assertFalse(native.is_mapped(w_ptr))
        self.assertIsNotNone(saver._records[w_ptr].cpu_backup_tensor)

        host_empty_calls: list[int] = []
        with (
            patch.object(torch.cuda, "is_initialized", return_value=True),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(
                torch._C,
                "_host_emptyCache",
                side_effect=lambda: host_empty_calls.append(1),
                create=True,
            ),
        ):
            saver.resume("weights")
            self.assertEqual(len(host_empty_calls), 1)
            self.assertTrue(native.is_mapped(w_ptr))
            self.assertEqual(bytes(native.segments[w_ptr]["data"]), b"WEIGHTS!")
            self.assertIsNone(saver._records[w_ptr].cpu_backup_tensor)
            self.assertFalse(saver._records[w_ptr].needs_restore)
            self.assertFalse(native.is_mapped(kv_ptr))

            saver.resume("kv_cache")
            self.assertEqual(len(host_empty_calls), 1)
            self.assertTrue(native.is_mapped(kv_ptr))
            self.assertTrue(native.is_mapped(kv_ptr_2))
            self.assertEqual(bytes(native.segments[kv_ptr]["data"]), b"\x00" * 8)

    def test_partial_pause_and_resume_failures_are_retryable(self) -> None:
        native = _FakeHggcNative()
        saver = sail_ms.HggcMemorySaver(native)
        _, _, patchers = self._patch_torch_mem_pool()
        with patchers[0], patchers[1], patchers[2]:
            with saver.region("weights", enable_cpu_backup=True):
                p1 = native.allocate(b"ALPHA123")
                p2 = native.allocate(b"BETA4567")

        # Trim failure after unmap keeps the record for handle-release retry.
        trim_native = _FakeHggcNative()
        trim_saver = sail_ms.HggcMemorySaver(trim_native)
        snaps: list[dict[str, Any]] = []
        _, _, trim_patchers = self._patch_torch_mem_pool(snapshot_factory=lambda: snaps)
        with trim_patchers[0], trim_patchers[1], trim_patchers[2]:
            with self.assertRaisesRegex(RuntimeError, "hgMemRelease"):
                with trim_saver.region("weights", enable_cpu_backup=True):
                    dead = trim_native.allocate(b"STAGING!")
                    trim_native.fail_release_after_unmap_once.add(dead)
                    snaps[:] = [{"address": dead, "allocated_size": 0}]
        self.assertIn(dead, trim_saver._records)
        trim_saver.pause("weights")
        self.assertFalse(trim_native.segments[dead]["has_handle"])
        self.assertNotIn(dead, trim_saver._records)
        trim_saver.resume("weights")
        self.assertFalse(trim_native.is_mapped(dead))

        # Pre-unmap failure leaves segment mapped and needs_restore=False.
        native.fail_unmap_once.add(p1)
        with self.assertRaisesRegex(RuntimeError, "pre-unmap"):
            saver.pause("weights")
        self.assertTrue(native.is_mapped(p1))
        self.assertFalse(saver._records[p1].needs_restore)

        # Failure after unmap (during hgMemRelease) records needs_restore and keeps
        # CPU backup so retry releases the handle without clobbering saved bytes.
        native.fail_release_after_unmap_once.add(p1)
        with self.assertRaisesRegex(RuntimeError, "hgMemRelease"):
            saver.pause("weights")
        self.assertTrue(saver._records[p1].needs_restore)
        self.assertIsNotNone(saver._records[p1].cpu_backup_tensor)
        self.assertFalse(saver._records[p2].needs_restore)

        saver.pause("weights")
        self.assertFalse(native.segments[p1]["has_handle"])
        self.assertFalse(native.is_mapped(p1))
        self.assertFalse(native.is_mapped(p2))

        # Failure during H2D copy in resume keeps needs_restore & backup intact.
        native.fail_resume_copy_once.add(p2)
        with self.assertRaisesRegex(RuntimeError, "H2D copy"):
            saver.resume("weights")
        self.assertFalse(saver._records[p1].needs_restore)
        self.assertTrue(saver._records[p2].needs_restore)
        self.assertIsNotNone(saver._records[p2].cpu_backup_tensor)

        saver.resume("weights")
        self.assertEqual(bytes(native.segments[p1]["data"]), b"ALPHA123")
        self.assertEqual(bytes(native.segments[p2]["data"]), b"BETA4567")
        self.assertFalse(saver._records[p2].needs_restore)

    def test_disable_cross_tag_and_free_callback_never_nest_mem_pools(self) -> None:
        native = _FakeHggcNative()
        saver = sail_ms.HggcMemorySaver(native)
        entered_pools, active_depth, patchers = self._patch_torch_mem_pool()
        with patchers[0], patchers[1], patchers[2]:
            with saver.region("weights"):
                tracked = native.allocate(b"TRACKED!")
                with saver.disable():
                    untracked = native.allocate(b"UNTRACK!")
                    with saver.region("kv_cache"):
                        also_untracked = native.allocate(b"NO_TRACK")
                with saver.region("kv_cache"):
                    nested_kv = native.allocate(b"NESTEDKV")
                after_nested = native.allocate(b"AFTER!!!")

        # Outer use_mem_pool must exit before disable() or cross-tag region() enters
        # (avoids pytorch#161193), and disable() must never enter a MemPool(None).
        self.assertEqual(active_depth["max"], 1)
        self.assertEqual(active_depth["cur"], 0)
        self.assertTrue(all(pool.allocator is not None for pool in entered_pools))
        self.assertIn(tracked, saver._records)
        self.assertIn(nested_kv, saver._records)
        self.assertEqual(saver._records[nested_kv].tag, "kv_cache")
        self.assertIn(after_nested, saver._records)
        self.assertEqual(saver._records[after_nested].tag, "weights")
        self.assertNotIn(untracked, saver._records)
        self.assertNotIn(also_untracked, saver._records)

        # Free callback firing during pause iteration must not break iteration.
        orig_suspend = native.suspend

        def _suspend_with_concurrent_free(ptr: int, backup_ptr: int) -> None:
            if ptr == tracked and after_nested in native.segments:
                native.free(after_nested)
            orig_suspend(ptr, backup_ptr)

        native.suspend = _suspend_with_concurrent_free
        saver.pause("weights")
        self.assertFalse(native.is_mapped(tracked))
        self.assertNotIn(after_nested, saver._records)

    def test_expandable_segments_is_temporarily_disabled_in_region(self) -> None:
        native = _FakeHggcNative()
        saver = sail_ms.HggcMemorySaver(native)
        _, _, patchers = self._patch_torch_mem_pool()
        calls: list[str] = []
        with (
            patchers[0],
            patchers[1],
            patchers[2],
            patch.object(
                torch._C,
                "_accelerator_setAllocatorSettings",
                side_effect=calls.append,
                create=True,
            ),
        ):
            # Live _C._accelerator_getAllocatorSettings takes precedence over empty env.
            with (
                patch.dict(
                    os.environ,
                    {"PYTORCH_ALLOC_CONF": "", "PYTORCH_CUDA_ALLOC_CONF": ""},
                ),
                patch.object(
                    torch._C,
                    "_accelerator_getAllocatorSettings",
                    return_value="max_split_size_mb:512, expandable_segments: True",
                    create=True,
                ),
            ):
                # Nested cross-tag regions restore expandable_segments only on outermost exit.
                with saver.region("weights"):
                    with saver.region("kv_cache"):
                        self.assertEqual(calls, ["expandable_segments:False"])
                    self.assertEqual(calls, ["expandable_segments:False"])
                self.assertEqual(
                    calls, ["expandable_segments:False", "expandable_segments:True"]
                )

            # Explicit live False overrides env; omitted keys fall back to env.
            for live_conf, expected in (
                ("expandable_segments: False", []),
                (
                    "max_split_size_mb:512",
                    ["expandable_segments:False", "expandable_segments:True"],
                ),
            ):
                calls.clear()
                with (
                    patch.dict(
                        os.environ,
                        {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
                    ),
                    patch.object(
                        torch._C,
                        "_accelerator_getAllocatorSettings",
                        return_value=live_conf,
                        create=True,
                    ),
                ):
                    with saver.region("weights"):
                        pass
                    self.assertEqual(calls, expected)

            # Older PyTorch builds without live getters still fall back to env vars.
            calls.clear()
            with (
                patch.dict(
                    os.environ,
                    {
                        "PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512, expandable_segments: True"
                    },
                ),
                patch.object(
                    torch._C, "_accelerator_getAllocatorSettings", None, create=True
                ),
                patch.object(
                    torch.cuda.memory, "_get_allocator_settings", None, create=True
                ),
            ):
                with saver.region("weights"):
                    self.assertEqual(calls, ["expandable_segments:False"])
                self.assertEqual(
                    calls, ["expandable_segments:False", "expandable_segments:True"]
                )

    def test_release_pools_drops_mempools_before_allocators(self) -> None:
        native = _FakeHggcNative()
        saver = sail_ms.HggcMemorySaver(native)
        events: list[str] = []

        class _TrackedAlloc:
            def __init__(self, *_args) -> None:
                self._allocator = object()

            def __del__(self) -> None:
                events.append("allocator")

        class _TrackedPool:
            def __init__(self, _alloc) -> None:
                pass

            def __del__(self) -> None:
                events.append("pool")

        @contextmanager
        def _use_mem_pool(_pool):
            yield

        with (
            patch.object(
                torch.cuda.memory, "CUDAPluggableAllocator", _TrackedAlloc, create=True
            ),
            patch.object(torch.cuda.memory, "MemPool", _TrackedPool, create=True),
            patch.object(torch.cuda.memory, "use_mem_pool", _use_mem_pool, create=True),
        ):
            with saver.region("weights"):
                pass

        saver.release_pools()
        self.assertEqual(events, ["pool", "allocator"])

    def test_adapter_routes_sail_without_initializing_cuda_or_importing_sgl_kernel(
        self,
    ) -> None:
        # Real is_native_module_available() locates .abi3.so via find_spec without
        # importing sgl_kernel into sys.modules.
        with tempfile.TemporaryDirectory() as pkg_dir:
            suffix = next(
                (s for s in importlib.machinery.EXTENSION_SUFFIXES if ".abi3" in s),
                importlib.machinery.EXTENSION_SUFFIXES[0],
            )
            (Path(pkg_dir) / f"_hggc_memory_saver{suffix}").write_text("")
            fake_spec = SimpleNamespace(submodule_search_locations=[pkg_dir])
            with (
                patch.object(sail_ms, "_has_mem_pool_api", return_value=True),
                patch.object(
                    sail_ms.importlib.util, "find_spec", return_value=fake_spec
                ),
                patch.dict(sail_ms.sys.modules, {}, clear=False),
            ):
                sail_ms.sys.modules.pop(sail_ms._NATIVE_MODULE_NAME, None)
                self.assertTrue(sail_ms.is_native_module_available())
                self.assertNotIn(sail_ms._NATIVE_MODULE_NAME, sail_ms.sys.modules)

        # Parent HTTP process checks torch.version.sail without initializing CUDA.
        with (
            patch.object(torch.version, "sail", "1.0.0", create=True),
            patch.object(
                torch.cuda,
                "get_device_name",
                side_effect=AssertionError("must not initialize CUDA"),
            ),
            patch.object(sail_ms, "is_native_module_available", return_value=True),
            patch.object(
                sail_ms,
                "load_native_module",
                side_effect=AssertionError(
                    "must not eagerly import sgl_kernel in create/configure_subprocess"
                ),
            ),
        ):
            adapter = TorchMemorySaverAdapter.create(enable=True)
            self.assertIsInstance(adapter, sail_ms._SailHggcMemorySaverAdapter)
            self.assertTrue(adapter.enabled)
            with adapter.configure_subprocess():
                pass

        # Runtime images without torch.version.sail still detect SAIL via /dev/alixpu.
        with tempfile.TemporaryDirectory() as dev_dir:
            alixpu_node = Path(dev_dir) / "alixpu"
            alixpu_node.write_text("")
            with (
                patch.object(torch.version, "sail", None, create=True),
                patch.object(torch.version, "ppu", None, create=True),
                patch.object(sail_ms, "_SAIL_DEVICE_NODES", (alixpu_node,)),
                patch.object(torch.cuda, "is_initialized", return_value=False),
            ):
                self.assertTrue(sail_ms.is_sail_memory_saver_runtime())
            with (
                patch.object(torch.version, "sail", None, create=True),
                patch.object(torch.version, "ppu", None, create=True),
                patch.object(sail_ms, "_SAIL_DEVICE_NODES", (alixpu_node,)),
                patch.object(torch.cuda, "is_initialized", return_value=True),
                patch("sglang.srt.utils.device.is_sail", return_value=False),
            ):
                self.assertFalse(sail_ms.is_sail_memory_saver_runtime())

        # Disabled returns the standard noop adapter even on SAIL.
        with patch.object(torch.version, "sail", "1.0.0", create=True):
            noop = TorchMemorySaverAdapter.create(enable=False)
            self.assertIsInstance(noop, _TorchMemorySaverAdapterNoop)

        # Missing compiled native extension raises a clear ImportError.
        with (
            patch.object(torch.version, "sail", "1.0.0", create=True),
            patch.object(sail_ms, "is_native_module_available", return_value=False),
        ):
            with self.assertRaisesRegex(ImportError, "_hggc_memory_saver"):
                TorchMemorySaverAdapter.create(enable=True)

    def test_cuda_graph_warns_once_and_delegates_to_torch_cuda_graph(self) -> None:
        native = _FakeHggcNative()
        adapter = sail_ms._SailHggcMemorySaverAdapter(sail_ms.HggcMemorySaver(native))
        captured: list[tuple] = []

        @contextmanager
        def _fake_graph(cuda_graph, pool=None, stream=None, **kwargs):
            captured.append((cuda_graph, pool, stream, kwargs))
            yield

        with (
            patch.object(torch.cuda, "graph", _fake_graph),
            self.assertLogs(sail_ms.logger, level="WARNING") as logs,
        ):
            for _ in range(2):
                with adapter.cuda_graph(
                    cuda_graph="g",
                    pool="p",
                    stream="s",
                    tag="cuda_graph",
                    enable_cpu_backup=True,
                ):
                    pass
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(captured, [("g", "p", "s", {}), ("g", "p", "s", {})])

    def test_resume_kv_cache_zeros_req_to_token_padding_row(self) -> None:
        native = _FakeHggcNative(poison_unbacked_resume=True)
        saver = sail_ms.HggcMemorySaver(native)
        adapter = sail_ms._SailHggcMemorySaverAdapter(saver)
        _, _, patchers = self._patch_torch_mem_pool()
        with (
            patchers[0],
            patchers[1],
            patchers[2],
            patch.object(TorchMemorySaverAdapter, "create", return_value=adapter),
        ):
            req_pool = ReqToTokenPool(
                size=4, max_context_len=8, device="cpu", enable_memory_saver=True
            )
            with adapter.region(GPU_MEMORY_TYPE_KV_CACHE, enable_cpu_backup=False):
                native.allocate(
                    bytes(req_pool.req_to_token.nbytes),
                    ptr=req_pool.req_to_token.data_ptr(),
                )

        req_pool.req_to_token[1, 0] = 32
        self.assertTrue(
            torch.equal(req_pool.req_to_token[0], torch.zeros(8, dtype=torch.int32))
        )

        adapter.pause(GPU_MEMORY_TYPE_KV_CACHE)
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(cpu_group=None)),
        ):
            updater = SchedulerWeightUpdaterManager(
                tp_worker=SimpleNamespace(
                    model_runner=SimpleNamespace(
                        token_to_kv_pool=None,
                        req_to_token_pool=req_pool,
                    )
                ),
                draft_worker=None,
                memory_saver_adapter=adapter,
                flush_cache=lambda **_kw: True,
                is_fully_idle=lambda: True,
                offload_tags={GPU_MEMORY_TYPE_KV_CACHE},
            )
        updater.resume_memory_occupation(
            ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_KV_CACHE])
        )

        # Recycled unbacked pages carry poison bytes (0x5a5a5a5a), while row 0
        # must be explicitly re-zeroed for padded graph replay.
        self.assertTrue(
            torch.equal(req_pool.req_to_token[0], torch.zeros(8, dtype=torch.int32))
        )
        self.assertEqual(int(req_pool.req_to_token[1, 0].item()), 0x5A5A5A5A)
        req_pool.req_to_token[1, 0] = 48
        padded_lookup = req_pool.req_to_token[torch.tensor([1, 0]), 0]
        self.assertEqual(padded_lookup.tolist(), [48, 0])


if __name__ == "__main__":
    unittest.main()

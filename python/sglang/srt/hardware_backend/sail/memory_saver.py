# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
# Adapted from vllm-project/vllm-sail@9d03ada (Apache-2.0).
"""Native HGGC VMM memory saver backend for SAIL PPU.

Backed by the ``sgl_kernel._hggc_memory_saver`` C extension (compiled by
``setup_sail.py`` against ``libhggcrt1`` / ``libhggc``) and PyTorch's
``CUDAPluggableAllocator`` + ``MemPool`` + ``use_mem_pool``.

Because SAIL PPU uses a CUDA-free SDK without ``libcuda.so.1``, the upstream
``LD_PRELOAD``-based ``torch_memory_saver`` package cannot intercept HGGC
allocations. Routing tagged regions (e.g. ``weights``, ``kv_cache``) through an
in-process pluggable allocator reserves stable virtual address ranges with
``hgMemAddressReserve`` so ``pause()`` can unmap and release physical device
memory while keeping every tensor pointer and captured CUDA graph valid across
``resume()``.
"""

from __future__ import annotations

import atexit
import gc
import importlib
import importlib.machinery
import importlib.util
import logging
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch

from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_warned_sail_cuda_graph = False
_NATIVE_MODULE_NAME = "sgl_kernel._hggc_memory_saver"
_SAIL_DEVICE_NODES = (Path("/dev/alixpu"), Path("/dev/alixpu_ctl"))


@dataclass
class _AllocationRecord:
    tag: str
    size: int
    device: int
    enable_cpu_backup: bool
    needs_restore: bool = False
    retired: bool = False
    cpu_backup_tensor: Optional[torch.Tensor] = None


@dataclass
class _RegionFrame:
    tag: Optional[str]  # None marks an active disable() frame.
    enable_cpu_backup: bool
    pool: Any


def _has_mem_pool_api() -> bool:
    memory = getattr(getattr(torch, "cuda", None), "memory", None)
    return memory is not None and all(
        hasattr(memory, name)
        for name in ("CUDAPluggableAllocator", "MemPool", "use_mem_pool")
    )


def is_native_module_available() -> bool:
    """Check whether ``sgl_kernel._hggc_memory_saver`` is installed without importing ``sgl_kernel``.

    Importing ``sgl_kernel`` eagerly initializes GPU/PPU ops; parent HTTP
    processes that only call ``TorchMemorySaverAdapter.create()`` and
    ``configure_subprocess()`` must avoid initializing a device context.
    """
    if not _has_mem_pool_api():
        return False
    if _NATIVE_MODULE_NAME in sys.modules:
        return True
    try:
        pkg_spec = importlib.util.find_spec("sgl_kernel")
    except (ImportError, ValueError):
        return False
    if pkg_spec is None or not pkg_spec.submodule_search_locations:
        return False
    for search_dir in pkg_spec.submodule_search_locations:
        base = Path(search_dir)
        for suffix in importlib.machinery.EXTENSION_SUFFIXES:
            if (base / f"_hggc_memory_saver{suffix}").is_file():
                return True
    return False


def load_native_module() -> Any:
    return importlib.import_module(_NATIVE_MODULE_NAME)


def _allocate_cpu_backup(size: int) -> torch.Tensor:
    return torch.empty(
        size, dtype=torch.uint8, device="cpu", pin_memory=torch.cuda.is_initialized()
    )


_expandable_segments_lock = threading.Lock()
_expandable_segments_suspend_depth = 0
_expandable_segments_restore_needed = False


def _parse_expandable_segments(raw: Any) -> Optional[bool]:
    for field in str(raw or "").split(","):
        key, sep, value = field.partition(":")
        if sep and key.strip().lower() == "expandable_segments":
            normalized = value.strip().lower()
            if normalized == "true":
                return True
            if normalized == "false":
                return False
    return None


def _get_allocator_settings_setter() -> Optional[Any]:
    torch_c = getattr(torch, "_C", None)
    memory = getattr(getattr(torch, "cuda", None), "memory", None)
    for obj, attr in (
        (torch_c, "_accelerator_setAllocatorSettings"),
        (memory, "_set_allocator_settings"),
    ):
        setter = getattr(obj, attr, None)
        if callable(setter):
            return setter
    return None


def _expandable_segments_enabled() -> bool:
    torch_c = getattr(torch, "_C", None)
    memory = getattr(getattr(torch, "cuda", None), "memory", None)
    for obj, attr in (
        (torch_c, "_accelerator_getAllocatorSettings"),
        (memory, "_get_allocator_settings"),
    ):
        getter = getattr(obj, attr, None)
        if not callable(getter):
            continue
        try:
            raw = getter()
        except Exception:
            continue
        parsed = _parse_expandable_segments(raw)
        if parsed is not None:
            return parsed
    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        parsed = _parse_expandable_segments(os.environ.get(var, ""))
        if parsed is not None:
            return parsed
    return False


@contextmanager
def _suspend_expandable_segments():
    """Temporarily disable expandable_segments while allocating into a pluggable MemPool."""
    global _expandable_segments_suspend_depth, _expandable_segments_restore_needed

    with _expandable_segments_lock:
        if _expandable_segments_suspend_depth == 0:
            if _expandable_segments_enabled():
                setter = _get_allocator_settings_setter()
                if setter is None:
                    raise RuntimeError(
                        "SAIL HGGC memory saver is incompatible with "
                        "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; "
                        "unset it before launching."
                    )
                setter("expandable_segments:False")
                _expandable_segments_restore_needed = True
            else:
                _expandable_segments_restore_needed = False
        _expandable_segments_suspend_depth += 1
    try:
        yield
    finally:
        with _expandable_segments_lock:
            _expandable_segments_suspend_depth -= 1
            if (
                _expandable_segments_suspend_depth == 0
                and _expandable_segments_restore_needed
            ):
                _expandable_segments_restore_needed = False
                setter = _get_allocator_settings_setter()
                if setter is not None:
                    setter("expandable_segments:True")


class HggcMemorySaver:
    """Process-wide HGGC VMM segment registry backing SAIL TorchMemorySaver."""

    _instance: Optional[HggcMemorySaver] = None

    def __init__(self, native: Optional[Any] = None) -> None:
        self._native: Optional[Any] = native
        self._native_initialized = False
        self._allocator: Optional[Any] = None
        self._pools: list[Any] = []
        self._records: dict[int, _AllocationRecord] = {}
        self._tls = threading.local()

    @classmethod
    def get_instance(cls) -> HggcMemorySaver:
        if cls._instance is None:
            cls._instance = cls()
            atexit.register(cls._shutdown_singleton)
        return cls._instance

    @classmethod
    def _shutdown_singleton(cls) -> None:
        instance = cls._instance
        if instance is not None:
            instance.release_pools()

    def _frames(self) -> list[_RegionFrame]:
        frames = getattr(self._tls, "frames", None)
        if frames is None:
            frames = []
            self._tls.frames = frames
        return frames

    def _switch_pool(self, pool: Optional[Any]) -> None:
        """Keep at most one active ``use_mem_pool`` context per thread (pytorch#161193)."""
        active_ctx = getattr(self._tls, "active_ctx", None)
        if active_ctx is not None:
            self._tls.active_ctx = None
            active_ctx.__exit__(None, None, None)
        if pool is not None:
            ctx = torch.cuda.memory.use_mem_pool(pool)
            ctx.__enter__()
            self._tls.active_ctx = ctx

    def _ensure_native(self) -> Any:
        if self._native is None:
            self._native = load_native_module()
        if not self._native_initialized:
            self._native.init_module(self._on_allocate, self._on_free)
            self._native_initialized = True
        return self._native

    def _on_allocate(self, device: int, size: int, ptr: int) -> None:
        frames = self._frames()
        if not frames or frames[-1].tag is None:
            return
        frame = frames[-1]
        self._records[ptr] = _AllocationRecord(
            tag=frame.tag,
            size=size,
            device=device,
            enable_cpu_backup=frame.enable_cpu_backup,
        )

    def _on_free(self, ptr: int) -> None:
        self._records.pop(ptr, None)

    def _new_pool(self) -> Any:
        native = self._ensure_native()
        if self._allocator is None:
            self._allocator = torch.cuda.memory.CUDAPluggableAllocator(
                native.__file__, "my_malloc", "my_free"
            )
        pool = torch.cuda.memory.MemPool(self._allocator._allocator)
        self._pools.append(pool)
        return pool

    def _trim(self, pool: Any) -> None:
        """Release unused VMM slabs cached inside a finished MemPool."""
        snapshot_fn = getattr(pool, "snapshot", None)
        if not callable(snapshot_fn):
            return
        if torch.cuda.is_initialized():
            torch.cuda.synchronize()
        native = self._ensure_native()
        for segment in snapshot_fn():
            ptr = segment.get("address")
            if segment.get("allocated_size") != 0 or ptr not in self._records:
                continue
            record = self._records[ptr]
            if record.needs_restore:
                continue
            record.enable_cpu_backup = False
            record.retired = True
            native.suspend(ptr, 0)
            self._records.pop(ptr, None)

    @staticmethod
    def _empty_cache() -> None:
        gc.collect()
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    @contextmanager
    def region(self, tag: str, enable_cpu_backup: bool = False):
        frames = self._frames()
        if any(frame.tag is None for frame in frames):
            yield
            return

        # Re-entering the identical (tag, enable_cpu_backup) keeps the active pool;
        # a new top-level or cross-tag region gets a fresh MemPool and trims on exit
        # so unused weight-loading staging slabs are immediately returned to device memory.
        prev_frame = frames[-1] if frames else None
        reuse_active = (
            prev_frame is not None
            and prev_frame.tag == tag
            and prev_frame.enable_cpu_backup == enable_cpu_backup
        )
        if reuse_active:
            frames.append(_RegionFrame(tag, enable_cpu_backup, prev_frame.pool))
            try:
                yield
            finally:
                frames.pop()
            return

        with _suspend_expandable_segments():
            pool = self._new_pool()
            prev_pool = prev_frame.pool if prev_frame is not None else None
            self._switch_pool(pool)
            frames.append(_RegionFrame(tag, enable_cpu_backup, pool))
            try:
                yield
            finally:
                frames.pop()
                self._switch_pool(prev_pool)
                self._trim(pool)

    @contextmanager
    def disable(self):
        frames = self._frames()
        prev_pool = frames[-1].pool if frames else None
        self._switch_pool(None)
        frames.append(_RegionFrame(None, False, None))
        try:
            yield
        finally:
            frames.pop()
            self._switch_pool(prev_pool)

    def pause(self, tag: Optional[str] = None) -> None:
        self._empty_cache()
        if not self._records:
            return
        native = self._ensure_native()
        for ptr in tuple(self._records):
            record = self._records.get(ptr)
            if record is None:
                continue
            if tag is not None and record.tag != tag:
                continue
            if record.retired:
                native.suspend(ptr, 0)
                self._records.pop(ptr, None)
                continue
            if record.needs_restore:
                # Retry release of any handle left after a prior partial unmap
                # without overwriting an existing CPU backup tensor.
                native.suspend(ptr, 0)
                continue
            backup = (
                _allocate_cpu_backup(record.size) if record.enable_cpu_backup else None
            )
            backup_ptr = backup.data_ptr() if backup is not None else 0
            try:
                native.suspend(ptr, backup_ptr)
            finally:
                if ptr in self._records and not native.is_mapped(ptr):
                    record.cpu_backup_tensor = backup
                    record.needs_restore = True
        self._empty_cache()

    def resume(self, tag: Optional[str] = None) -> None:
        self._empty_cache()
        if not self._records:
            return
        native = self._ensure_native()
        released_backup = False
        try:
            for ptr in tuple(self._records):
                record = self._records.get(ptr)
                if record is None or record.retired or not record.needs_restore:
                    continue
                if tag is not None and record.tag != tag:
                    continue
                backup = record.cpu_backup_tensor
                backup_ptr = backup.data_ptr() if backup is not None else 0
                native.resume(ptr, backup_ptr)
                if backup is not None:
                    released_backup = True
                record.cpu_backup_tensor = None
                record.needs_restore = False
                backup = None
        finally:
            backup = None
            if released_backup and torch.cuda.is_initialized():
                host_empty_cache = getattr(torch._C, "_host_emptyCache", None)
                if callable(host_empty_cache):
                    host_empty_cache()

    def release_pools(self) -> None:
        """Drop MemPools before CUDAPluggableAllocator wrapper (pytorch#145168)."""
        if not self._pools and self._allocator is None:
            return
        self._pools.clear()
        gc.collect()
        self._allocator = None


class _SailHggcMemorySaverAdapter(TorchMemorySaverAdapter):
    """SAIL PPU TorchMemorySaverAdapter backed by ``HggcMemorySaver``."""

    def __init__(self, backend: HggcMemorySaver) -> None:
        self._backend = backend

    @contextmanager
    def configure_subprocess(self):
        # In-process CUDAPluggableAllocator needs no LD_PRELOAD wrapper.
        yield

    def region(self, tag: str, enable_cpu_backup: bool = False):
        return self._backend.region(tag=tag, enable_cpu_backup=enable_cpu_backup)

    def cuda_graph(
        self,
        cuda_graph=None,
        pool=None,
        stream=None,
        *,
        tag: Optional[str] = None,
        enable_cpu_backup: bool = False,
        **kwargs,
    ):
        del tag, enable_cpu_backup
        global _warned_sail_cuda_graph
        if not _warned_sail_cuda_graph:
            _warned_sail_cuda_graph = True
            logger.warning(
                "SAIL HGGC memory saver uses an in-process pluggable "
                "allocator; CUDA graph pool allocations will not be "
                "released by release_memory_occupation(tags=['cuda_graph'])."
            )
        return torch.cuda.graph(cuda_graph, pool=pool, stream=stream, **kwargs)

    def disable(self):
        return self._backend.disable()

    def pause(self, tag: Optional[str] = None):
        return self._backend.pause(tag=tag)

    def resume(self, tag: Optional[str] = None):
        return self._backend.resume(tag=tag)

    @property
    def enabled(self):
        return True


def is_sail_memory_saver_runtime() -> bool:
    """Detect SAIL PPU without initializing a device context in parent processes."""
    if getattr(torch.version, "sail", None) or getattr(torch.version, "ppu", None):
        return True
    if torch.cuda.is_initialized():
        from sglang.srt.utils.device import is_sail

        return is_sail()
    return any(node.exists() for node in _SAIL_DEVICE_NODES)


def create_sail_memory_saver_adapter() -> TorchMemorySaverAdapter:
    """Construct the SAIL HGGC TorchMemorySaverAdapter implementation."""
    if not is_native_module_available():
        logger.warning(
            "enable_memory_saver is enabled on SAIL PPU, but "
            "sgl_kernel._hggc_memory_saver is unavailable. Build and install "
            "the SAIL sglang-kernel wheel via python/sglang/kernels/aot/setup_sail.py."
        )
        raise ImportError(
            "sgl_kernel._hggc_memory_saver is required for enable_memory_saver "
            "on SAIL PPU"
        )
    return _SailHggcMemorySaverAdapter(HggcMemorySaver.get_instance())

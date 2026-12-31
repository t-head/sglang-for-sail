"""SinianOps — Shared JIT CUDA Extension Loader & PPU Header Discovery.

Framework-agnostic JIT infrastructure (depends only on PyTorch + PPU SM89+
compile-time headers; zero imports from ``sglang.srt``).
"""

from __future__ import annotations

import fcntl
import glob
import hashlib
import logging
import os
import sys
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_CSRC_ROOT = os.path.join(_PKG_ROOT, "csrc")

_EXT_CACHE: dict[str, object] = {}
_EXT_FAILED: set[str] = set()
_EXT_LOCK = threading.Lock()


def csrc_path(*parts: str) -> str:
    """Resolve a path under ``sinian_ops/csrc/``."""
    return os.path.join(_CSRC_ROOT, *parts)


def find_ppu_header_includes() -> list[str]:
    """Locate PPU tc02 MMA / AIU-DMA hardware headers (shipped with deep_gemm)."""
    import deep_gemm

    dg_inc = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    if not os.path.isdir(dg_inc):
        raise FileNotFoundError(f"deep_gemm include directory not found: {dg_inc}")
    incs = [dg_inc]
    for sub in sorted(glob.glob(os.path.join(dg_inc, "actlize*"))):
        if os.path.isdir(sub):
            incs.append(sub)
    local_inc = os.path.join(_CSRC_ROOT, "include")
    if os.path.isdir(local_inc):
        incs.append(local_inc)
    return incs


def is_ppu_headers_available() -> bool:
    """Return True if PPU SM89+ hardware headers (deep_gemm) are importable."""
    try:
        find_ppu_header_includes()
        return True
    except Exception:
        return False


def _cache_root() -> str:
    return os.path.expanduser(
        os.environ.get("SINIAN_OPS_CACHE_DIR", "~/.cache/sinian_ops_jit")
    )


def _env_fingerprint(cu_path: str, include_paths: list[str]) -> str:
    import torch

    h = hashlib.sha256()
    with open(cu_path, "rb") as f:
        h.update(f.read())
    local_inc = os.path.join(_CSRC_ROOT, "include")
    if os.path.isdir(local_inc):
        for hdr_path in sorted(glob.glob(os.path.join(local_inc, "*.cuh"))):
            h.update(f"|hdr={os.path.basename(hdr_path)}:".encode())
            with open(hdr_path, "rb") as hf:
                h.update(hf.read())
    h.update(f"|py={sys.version_info[0]}.{sys.version_info[1]}{sys.abiflags}".encode())
    h.update(
        f"|torch={torch.__version__}|cuda={torch.version.cuda}|sail={getattr(torch.version, 'sail', '')}".encode()
    )
    arch_env = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
    if not arch_env and torch.cuda.is_available():
        try:
            major, minor = torch.cuda.get_device_capability()
            arch_env = f"{major}.{minor}"
        except Exception:
            arch_env = ""
    h.update(f"|arch={arch_env}".encode())
    try:
        import deep_gemm

        dg_ver = getattr(deep_gemm, "__version__", "")
        dg_file = getattr(deep_gemm, "__file__", "")
        h.update(f"|dg={dg_ver}|{dg_file}".encode())
    except Exception:
        pass
    h.update(f"|inc={':'.join(include_paths)}".encode())
    return h.hexdigest()[:12]


def load_cuda_extension(tag: str, cu_path: str):
    """Build (or load cached) JIT CUDA extension with cross-process file lock."""
    if tag in _EXT_CACHE:
        return _EXT_CACHE[tag]
    if tag in _EXT_FAILED:
        return None
    with _EXT_LOCK:
        if tag in _EXT_CACHE:
            return _EXT_CACHE[tag]
        if tag in _EXT_FAILED:
            return None
        try:
            from torch.utils.cpp_extension import load

            include_paths = find_ppu_header_includes()
            digest = _env_fingerprint(cu_path, include_paths)
            mod_name = f"sinian_ops_{tag}_{digest}"
            root = _cache_root()
            os.makedirs(root, exist_ok=True)
            build_dir = os.path.join(root, mod_name)
            lock_path = build_dir + ".lock"
            with open(lock_path, "a+") as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                try:
                    os.makedirs(build_dir, exist_ok=True)
                    # Remove stale PyTorch FileBaton lock left behind by killed builds
                    # while we hold the exclusive flock (prevents permanent multi-rank deadlock).
                    torch_lock = Path(build_dir) / "lock"
                    if torch_lock.exists():
                        torch_lock.unlink(missing_ok=True)
                    mod = load(
                        name=mod_name,
                        sources=[cu_path],
                        extra_include_paths=include_paths,
                        extra_cuda_cflags=["-O3"],
                        build_directory=build_dir,
                        verbose=False,
                    )
                finally:
                    fcntl.flock(lock_f, fcntl.LOCK_UN)
            _EXT_CACHE[tag] = mod
            return mod
        except Exception as exc:
            logger.warning(
                "sinian_ops: failed to build '%s' extension (falling back to BF16): %s",
                tag,
                exc,
            )
            _EXT_FAILED.add(tag)
            return None

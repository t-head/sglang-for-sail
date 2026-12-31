# SPDX-License-Identifier: Apache-2.0
"""Native directory keys and private workspace relocation for PPU JIT caches."""

from __future__ import annotations

import json
import os
import re
import stat
import struct
import time
from pathlib import Path

# Filenames and relative key components are supplied by both workers and
# prebuilt manifests. Never allow a manifest to select a parent or absolute path.
PART = re.compile(r"[a-zA-Z0-9_.+-]{1,255}")


def safe_part(value):
    return value not in (".", "..") and PART.fullmatch(value)


class DirectoryCache:
    identity = None

    @staticmethod
    def versions(sdk, library):
        return sdk, library

    @staticmethod
    def folder(key):
        return key

    @classmethod
    def validate(cls, key, files):
        if (
            not files
            or not all(safe_part(part) for part in key.split("/"))
            or not all(safe_part(name) for name in files)
            or not cls.valid_group(key, files)
        ):
            raise ValueError(f"invalid {cls.label} cache entry")

    @classmethod
    def scan(cls, cache, *, strict):
        def walk(path):
            files = set()
            with os.scandir(path) as entries:
                for entry in entries:
                    if not strict and (
                        entry.name.startswith(("tmp.", "tmp_", ".tmp"))
                        or entry.name.endswith((".lock", ".tmp", ".log"))
                    ):
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        yield from walk(Path(entry.path))
                    else:
                        files.add(entry.name)
            if not files:
                return
            key = path.relative_to(cache).as_posix()
            if not strict and not cls.valid_group(key, files):
                # A JIT can leave partial or temporary directories in a live
                # workspace. Do not let one unfinished key suppress valid deltas.
                return
            cls.validate(key, files)
            yield key, files

        if not stat.S_ISDIR(cache.lstat().st_mode):
            raise ValueError("invalid native cache root")
        yield from walk(cache)

    @staticmethod
    def relocate(folder, target, files):
        """Called on the verified private copy before exposing it to the worker."""


class Triton(DirectoryCache):
    name = "triton"
    label = "Triton"
    package = "triton"

    @staticmethod
    def valid_group(key, files):
        return re.fullmatch(r"[A-Z2-7]{52}|[a-f0-9]{64}", key) and (
            any(name.endswith((".so", ".autotune.json")) for name in files)
            or (
                any(name.endswith((".hgbin", ".cubin")) for name in files)
                and any(
                    name.startswith("__grp__") and name.endswith(".json")
                    for name in files
                )
            )
        )

    @staticmethod
    def link(path, files):
        # A PPU .cubin alias may refer only to its own .hgbin sibling.
        target = path.with_suffix(".hgbin").name
        if (
            path.suffix != ".cubin"
            or target not in files
            or os.readlink(path) != target
        ):
            raise ValueError("invalid Triton binary alias")
        return target

    @staticmethod
    def relocate(folder, target, files):
        for name in files:
            if not name.endswith(".json") or name.endswith(".autotune.json"):
                continue
            path = folder / name
            data = json.loads(path.read_bytes())
            if not isinstance(data, dict):
                raise ValueError("invalid Triton metadata")
            if name.startswith("__grp__"):
                children = data.get("child_paths")
                if (
                    not isinstance(children, dict)
                    or not children
                    or not children.keys() <= set(files)
                ):
                    raise ValueError("invalid Triton group")
                if target is None:
                    continue
                data["child_paths"] = {child: str(target / child) for child in children}
            elif target is not None and "cache_dir" in data:
                data["cache_dir"] = str(target)
            else:
                continue
            path.write_text(json.dumps(data))


class FlashInfer(DirectoryCache):
    name = "flashinfer"
    label = "FlashInfer"
    package = "flashinfer-python"

    @staticmethod
    def valid_group(key, files):
        parts = key.split("/")
        if parts[:2] != [".cache", "flashinfer"]:
            return False
        # The offline seed also contains empty log and lock files.
        if len(parts) == 4:
            return set(files) == {"flashinfer_jit.log"}
        if len(parts) != 6:
            return False
        if parts[4:] == ["cached_ops", "tmp"]:
            return all(name.endswith(".lock") for name in files)
        if parts[4] == "generated":
            return True
        # Legacy offline manifests may contain Ninja inputs without a linked
        # library. Keep those revisions readable without reserving the key.
        return parts[4] == "cached_ops" and (
            "build.ninja" in files or any(name.endswith(".so") for name in files)
        )

    @staticmethod
    def incomplete_module(key, files, folder=None):
        parts = key.split("/")
        if len(parts) != 6 or parts[4] != "cached_ops" or parts[5] == "tmp":
            return False
        libraries = [name for name in files if name.endswith(".so")]
        if not libraries:
            return True
        # Snapshot payloads are checked by the reader/writer. In a live
        # workspace skip just this module if the linker hasn't finished.
        if folder is not None:
            for name in libraries:
                try:
                    info = (folder / name).lstat()
                except FileNotFoundError:
                    return True
                if not stat.S_ISREG(info.st_mode) or not info.st_size:
                    return True
        return False

    @classmethod
    def scan(cls, cache, *, strict):
        for key, files in super().scan(cache, strict=strict):
            if not cls.incomplete_module(key, files, None if strict else cache / key):
                yield key, files

    @staticmethod
    def object_times(data, target, files):
        """Read Ninja v4 output mtimes. Never use a recorded path as a write target."""
        if not data.startswith(b"# ninjadeps\n\x04\x00\x00\x00"):
            return {}
        expected = {os.fsencode(target / f): f for f in files if f.endswith(".o")}
        names = {}
        times = {}
        pos = 16
        path_id = 0
        while pos < len(data):
            if pos + 4 > len(data):
                return {}
            (tag,) = struct.unpack_from("<I", data, pos)
            pos += 4
            size = tag & 0x7FFFFFFF
            if size < 8 or size % 4 or pos + size > len(data):
                return {}
            if tag & 0x80000000:
                if size < 12:
                    return {}
                idx, stamp = struct.unpack_from("<IQ", data, pos)
                if idx >= path_id:
                    return {}
                if idx in names:
                    if not 0 < stamp <= time.time_ns():
                        return {}
                    times[names[idx]] = stamp
            else:
                name = data[pos : pos + size - 4].rstrip(b"\0")
                # Ninja v4 numbers paths in order and appends the inverted ID.
                (check,) = struct.unpack_from("<I", data, pos + size - 4)
                if check != (path_id ^ 0xFFFFFFFF):
                    return {}
                if name in expected:
                    names[path_id] = expected[name]
                path_id += 1
            pos += size
        return times

    @classmethod
    def prepare_workspace(cls, staged, private, entries):
        # Ninja keys both the compiler command and binary dependency records
        # by absolute path. Retain them on a private mount at the original path.
        workspace = private / "cache"
        root = os.environ.get("PPU_CI_FLASHINFER_ALIAS_ROOT")
        if root:
            alias = Path(root) / "native/flashinfer"
            prefix = os.fsencode(str(alias) + "/.cache/flashinfer/")
            if any(
                "build.ninja" in files
                and ".ninja_deps" in files
                and prefix in (staged / key / ".ninja_deps").read_bytes()
                for key, files in entries.items()
            ):
                # FlashInfer resolves symlinks when regenerating build.ninja.
                # Only claim the second mount of this case's private NAS scratch.
                try:
                    local = private.parent / "offline"
                    if (
                        local.resolve() == local
                        and Path(root).resolve() == Path(root)
                        and Path(root).samefile(local)
                    ):
                        (local / "native").mkdir(mode=0o700)
                        (private / "USE_BUILD_PATH").touch(exist_ok=False)
                        workspace = alias
                except OSError:
                    pass  # Occupied or unavailable. Keep the default workspace.
        for key, files in entries.items():
            folder = staged / key
            target = workspace / key
            cls.relocate(folder, target, files)
            if ".ninja_deps" not in files or "build.ninja" not in files:
                continue
            # Offline copies can lose nanosecond timestamps. Repair only the
            # private object files, leaving all headers, sources and flags to Ninja.
            try:
                times = cls.object_times(
                    (folder / ".ninja_deps").read_bytes(), target, files
                )
                for name, stamp in times.items():
                    path = folder / name
                    if path.stat().st_mtime_ns != stamp:
                        os.utime(path, ns=(stamp, stamp), follow_symlinks=False)
            except (OSError, struct.error, OverflowError):
                # Unsupported metadata or filesystem. Let Ninja rebuild normally.
                continue

    @staticmethod
    def relocate(folder, target, files):
        if "build.ninja" not in files:
            return
        # Different entries in one revision may have different build roots.
        # Only change the workspace prefix, leaving SDK/include paths intact.
        # The workspace is the ancestor immediately above .cache/flashinfer.
        workspace = next(p.parent for p in target.parents if p.name == ".cache")
        for name in ("build.ninja", ".ninja_log"):
            if name in files:
                path = folder / name
                original = path.read_text()
                text = re.sub(
                    r"(?:/[A-Za-z0-9_.+-]+)+(?=/\.cache/flashinfer/)",
                    lambda _: str(workspace),
                    original,
                )
                if text != original:
                    path.write_text(text)


class TileLang(DirectoryCache):
    name = "tilelang"
    label = "TileLang"
    package = "tilelang"

    @staticmethod
    def valid_group(key, files):
        parts = key.split("/")
        return (
            len(parts) == 4
            and parts[2] == "kernels"
            and re.fullmatch("[0-9a-f]{64}", parts[3])
            and {"executable.so", "params.pkl"} <= set(files)
        )

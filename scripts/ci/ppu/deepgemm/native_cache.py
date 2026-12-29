# SPDX-License-Identifier: Apache-2.0
"""Native directory keys and private workspace relocation for PPU JIT caches."""

from __future__ import annotations

import json
import os
import re
import stat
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
        return parts[4] == "cached_ops" and (
            "build.ninja" in files or any(name.endswith(".so") for name in files)
        )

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

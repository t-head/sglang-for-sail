# SPDX-License-Identifier: Apache-2.0
"""Stage private DeepGEMM caches and publish immutable PPU kernels by key."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from recipe_deepgemm_dispatch import branch_guard, lock

# The PPU JIT requires both files. Never transport locks, scratch files or
# the shared snapshot metadata into a worker.
BINARIES = ("kernel.cubin", "kernel.hgbin")


def check_root(root: Path) -> None:
    if root.resolve() != root or not root.is_dir() or (root / "cache").is_symlink():
        raise ValueError("expected a canonical DeepGEMM cache directory")


def keys(root: Path) -> set[str]:
    check_root(root)
    cache = root / "cache"
    if not cache.exists():
        return set()
    return {p.name for p in cache.iterdir() if p.name.startswith("kernel.")}


def snapshot(root: Path) -> set[str]:
    check_root(root)
    current = root / "CURRENT"
    if current.is_symlink():
        raise ValueError("invalid DeepGEMM snapshot")
    if not current.exists():
        return keys(root)  # Legacy v2 snapshots and private copies.
    if not stat.S_ISREG(current.lstat().st_mode):
        raise ValueError("invalid DeepGEMM snapshot")
    return set(current.read_text().splitlines())


def artifacts(root: Path, key: str) -> list[Path]:
    if not re.fullmatch(r"kernel\.[\w.-]+", key):
        raise ValueError("invalid DeepGEMM key")
    directory = root / "cache" / key
    if not stat.S_ISDIR(directory.lstat().st_mode):
        raise ValueError("invalid DeepGEMM kernel directory")
    binaries = [name for name in BINARIES if (directory / name).exists()]
    if len(binaries) != 1:
        raise ValueError("expected one compiled DeepGEMM kernel")
    paths = [directory / "kernel.cu", directory / binaries[0]]
    for path in paths:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            raise ValueError("invalid DeepGEMM kernel artifact")
    return paths


def copy_kernel(source: Path, target: Path, key: str) -> None:
    paths = artifacts(source, key)
    dest = target / "cache" / key
    dest.mkdir(parents=True)
    for path in paths:
        shutil.copyfile(path, dest / path.name)


def seed(source: Path, target: Path) -> None:
    selected = snapshot(source)
    target.mkdir(parents=True, exist_ok=True)
    for key in selected:
        copy_kernel(source, target, key)
    print(f"DeepGEMM seed restored_keys={len(selected)}")


def restore(source: Path, target: Path) -> None:
    # Protect readers until they have their own copy of all selected files.
    with (
        branch_guard(source, publishing=False),
        lock(source / ".publish.lock", exclusive=False),
    ):
        seed(source, target)


def read_keys(path: Path) -> set[str]:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError("expected regular usage manifest")
    values = json.loads(path.read_text())
    if not isinstance(values, list) or not all(
        isinstance(key, str) and re.fullmatch(r"kernel\.[\w.-]+", key) for key in values
    ):
        raise ValueError("invalid DeepGEMM usage manifest")
    return set(values)


def export(source: Path, target: Path, baseline: Path | None, hits: Path) -> None:
    restored = keys(baseline) if baseline else set()
    added = keys(source) - restored
    print(f"DeepGEMM seed export_keys={len(added)}")
    # A successful run with zero hits is distinct from a missing usage trace.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "export"
        pending.mkdir()
        used = read_keys(hits)
        if not used <= restored:
            raise ValueError("unknown restored key")
        (pending / "USED").write_text(json.dumps(sorted(used | added)))
        for key in added:
            copy_kernel(source, pending, key)
        pending.rename(target)


def export_delta(source: Path, target: Path, baseline: Path) -> None:
    """Export local additions only. Shared snapshots never evict unused keys."""
    added = keys(source) - keys(baseline)
    print(f"DeepGEMM shared export_keys={len(added)}")
    if not added:
        return

    # Never label a different worker build with the runner's configured versions.
    compiler = subprocess.check_output(
        ["hgcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
    )
    sdk = re.search(r"(?m)^Release version (\S+)", compiler)
    expected = (baseline / "BUILD").read_text().splitlines()
    if not sdk or expected != [sdk[1], version("deep-gemm")]:
        raise ValueError("worker build differs from the shared snapshot namespace")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "export"
        for key in added:
            copy_kernel(source, pending, key)
        pending.rename(target)


def switch(pending: Path, target: Path, selected: set[str]) -> None:
    manifest = pending / "CURRENT"
    manifest.write_text("".join(f"{key}\n" for key in sorted(selected)))
    manifest.replace(target / "CURRENT")


def publish(source: Path, target: Path, *, baseline: Path | None = None) -> None:
    incoming = keys(source)
    selected = read_keys(source / "USED")
    if not incoming <= selected:
        raise ValueError("usage manifest omitted exported kernels")
    if target.resolve() != target:
        raise ValueError("expected canonical DeepGEMM storage")
    with branch_guard(target, publishing=True):
        target.mkdir(mode=0o700, parents=True, exist_ok=True)
        with lock(target / ".publish.lock", exclusive=True):
            previous = snapshot(target)
            added = selected - previous
            with tempfile.TemporaryDirectory(dir=target) as tmp:
                pending = Path(tmp)
                for key in added:
                    # Another publisher may have retired a hit since prepare.
                    # Recover it from this job's original staged copy.
                    origin = source if key in incoming else baseline
                    if origin is None:
                        raise ValueError("missing kernel for new snapshot")
                    check_root(origin)
                    copy_kernel(origin, pending, key)
                # Freeze legacy directory listings before installing additions.
                if not (target / "CURRENT").exists():
                    switch(pending, target, previous)
                cache = target / "cache"
                cache.mkdir(exist_ok=True)
                for key in added:
                    destination = cache / key
                    if destination.exists():
                        # Unreferenced residue from an interrupted publication.
                        shutil.rmtree(destination)
                    (pending / "cache" / key).rename(destination)
                if selected != previous:
                    switch(pending, target, selected)
            # A failed switch leaves the old manifest and all its files intact.
            # Also collect files left behind by an interrupted earlier cleanup.
            retired = keys(target) - selected
            for key in retired:
                shutil.rmtree(target / "cache" / key)
            print(
                f"DeepGEMM seed added_keys={len(added)} total_keys={len(selected)} "
                f"removed_keys={len(retired)}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--restore", action="store_true")
    action.add_argument("--publish", action="store_true")
    action.add_argument("--export", action="store_true")
    action.add_argument("--export-delta", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--hits", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.publish:
        publish(args.source, args.target, baseline=args.baseline)
    elif args.export_delta:
        if args.baseline is None:
            parser.error("--export-delta requires --baseline")
        export_delta(args.source, args.target, args.baseline)
    elif args.export:
        if args.hits is None:
            parser.error("--export requires --hits")
        export(args.source, args.target, args.baseline, args.hits)
    elif args.restore:
        restore(args.source, args.target)
    else:
        seed(args.source, args.target)

# SPDX-License-Identifier: Apache-2.0
"""Stage private DeepGEMM caches and publish immutable PPU kernels by key."""

from __future__ import annotations

import argparse
import fcntl
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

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
        # Existing v2 seeds have no manifest. Check again after listing in
        # case the first writer froze that legacy set while we were reading.
        legacy = keys(root)
        if not current.exists():
            return legacy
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


def export(source: Path, target: Path, baseline: Path | None) -> None:
    added = keys(source) - (keys(baseline) if baseline else set())
    print(f"DeepGEMM seed export_keys={len(added)}")
    if not added:
        return
    # A failed or interrupted export must never look ready to the runner.
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "export"
        for key in added:
            copy_kernel(source, pending, key)
        pending.rename(target)


def switch(pending: Path, target: Path, selected: set[str]) -> None:
    manifest = pending / "CURRENT"
    manifest.write_text("".join(f"{key}\n" for key in sorted(selected)))
    manifest.replace(target / "CURRENT")


def publish(source: Path, target: Path) -> None:
    incoming = keys(source)
    if not incoming:
        return
    if target.resolve() != target:
        raise ValueError("expected canonical DeepGEMM storage")
    target.mkdir(mode=0o700, parents=True, exist_ok=True)
    check_root(target)
    # Serialize only publication. Re-read the latest snapshot under the lock
    # so overlapping successful jobs cannot discard one another's additions.
    fd = os.open(
        target / ".publish.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(fd, "r+") as lock, tempfile.TemporaryDirectory(dir=target) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        previous = snapshot(target)
        added = incoming - previous
        if added:
            pending = Path(tmp)
            for key in added:
                copy_kernel(source, pending, key)
            if not (target / "CURRENT").exists():
                switch(pending, target, previous)
            cache = target / "cache"
            cache.mkdir(exist_ok=True)
            for key in added:
                destination = cache / key
                if destination.exists():
                    # An interrupted publisher may have installed a complete
                    # immutable directory before switching the manifest.
                    artifacts(target, key)
                else:
                    (pending / "cache" / key).rename(destination)
            switch(pending, target, previous | added)
        print(
            f"DeepGEMM seed added_keys={len(added)} total_keys={len(previous | added)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--publish", action="store_true")
    action.add_argument("--export", action="store_true")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if args.publish:
        publish(args.source, args.target)
    elif args.export:
        export(args.source, args.target, args.baseline)
    else:
        seed(args.source, args.target)

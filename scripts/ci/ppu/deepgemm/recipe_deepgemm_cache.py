# SPDX-License-Identifier: Apache-2.0
"""Stage private DeepGEMM caches and publish immutable PPU kernels by key."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deepgemm_snapshot as dg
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


def runtime_build() -> str:
    compiler = subprocess.check_output(
        ["hgcc", "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
    )
    sdk = re.search(r"(?m)^Release version (\S+)", compiler)
    if not sdk:
        raise ValueError("unrecognized SAIL SDK build")
    return f"{sdk[1]}\n{version('deep-gemm')}\n"


def seed_shared(stage: Path, target: Path, baseline: Path) -> None:
    """Resolve the actual worker build and restore directly into its private JIT."""
    root = Path(dg.regular(stage / "ROOT").read_text().rstrip("\n"))
    build = runtime_build()
    sdk, library = build.splitlines()
    store = dg.namespace(root, sdk, library, os.environ["PPU_CI_BOARD"])
    dg.directory(root)
    # The default cluster mount is not necessarily read-only. Require a
    # read-only mount or storage ACLs for the worker identity.
    if os.access(root, os.W_OK) or os.access(store, os.W_OK):
        raise PermissionError("writable worker snapshot store")
    if not os.access(root, os.R_OK | os.X_OK):
        raise PermissionError("unreadable worker snapshot store")
    try:
        (store / "current").lstat()
    except FileNotFoundError:
        count = 0
    else:
        count = dg.restore(store, target)
    # Record the exact private baseline. Retention may remove the shared
    # revision before the end of a long-running benchmark.
    baseline.mkdir(mode=0o700)
    (baseline / "BUILD").write_text(build)
    (baseline / "CURRENT").write_text("\n".join(sorted(keys(target))))
    print(f"DeepGEMM snapshot restored_keys={count}")


def publish_shared(source: Path, root: Path) -> None:
    # Only the trusted runner has the writer. Never take the root or board
    # from worker output. namespace() validates both version components.
    import publish_deepgemm_snapshot as writer

    if source.resolve() != source:
        raise ValueError("invalid export path")
    sdk, library = dg.regular(dg.directory(source) / "BUILD").read_text().splitlines()
    store = dg.namespace(root, sdk, library, os.environ["PPU_CI_BOARD"])
    print(writer.publish(store, source))


def export_delta(source: Path, target: Path, baseline: Path) -> None:
    """Export local additions only. Shared snapshots never evict unused keys."""
    added = keys(source) - snapshot(baseline)
    print(f"DeepGEMM shared export_keys={len(added)}")
    if not added:
        return
    build = runtime_build()
    if dg.regular(baseline / "BUILD").read_text() != build:
        raise ValueError("worker build changed during the run")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "export"
        pending.mkdir()
        (pending / "BUILD").write_text(build)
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
    action.add_argument("--seed-shared", action="store_true")
    action.add_argument("--publish-shared", action="store_true")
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
    elif args.seed_shared or args.publish_shared:
        try:
            if args.publish_shared:
                publish_shared(args.source, args.target)
            else:
                if args.baseline is None:
                    parser.error("--seed-shared requires --baseline")
                seed_shared(args.source, args.target, args.baseline)
        except PermissionError:
            raise SystemExit(
                "DeepGEMM snapshot unavailable. Check store access and worker read-only permissions."
            ) from None
        except (
            OSError,
            KeyError,
            PackageNotFoundError,
            subprocess.SubprocessError,
            ValueError,
            RuntimeError,
        ) as error:
            raise SystemExit(
                f"DeepGEMM snapshot unavailable ({type(error).__name__})"
            ) from None
    elif args.restore:
        restore(args.source, args.target)
    else:
        seed(args.source, args.target)

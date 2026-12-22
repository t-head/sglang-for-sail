# SPDX-License-Identifier: Apache-2.0
"""Read the portable v1 DeepGEMM snapshot format into a fresh private cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
from pathlib import Path

REVISION = re.compile(r"v[0-9]{12}")
KEY = re.compile(r"kernel\.[a-zA-Z0-9_.-]+\.[0-9a-f]{32}")
BINARIES = {"kernel.cubin", "kernel.hgbin"}


def namespace(root: Path, sdk: str, version: str, board: str) -> Path:
    for part in (sdk, version, board):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.+-]{0,127}", part):
            raise ValueError("invalid DeepGEMM compatibility field")
    path = root / "v1" / sdk / version / board
    if not root.is_absolute() or path.resolve() != path:
        raise ValueError("expected a canonical snapshot root")
    return path


def directory(path: Path) -> Path:
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("invalid snapshot directory")
    return path


def regular(path: Path) -> Path:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError("invalid snapshot file")
    return path


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with regular(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def current(store: Path) -> str:
    target = os.readlink(store / "current")
    if not target.startswith("snapshots/") or not REVISION.fullmatch(target[10:]):
        raise ValueError("invalid DeepGEMM snapshot pointer")
    return target[10:]


def manifest(store: Path, revision: str) -> tuple[Path, dict]:
    if not REVISION.fullmatch(revision):
        raise ValueError("invalid DeepGEMM revision")
    path = directory(directory(store / "snapshots") / revision)
    entries = json.loads(regular(path / "manifest.json").read_bytes())
    if not isinstance(entries, dict) or not entries:
        raise ValueError("empty DeepGEMM snapshot")
    for key, files in entries.items():
        if (
            not KEY.fullmatch(key)
            or not isinstance(files, dict)
            or len(files) != 2
            or "kernel.cu" not in files
            or not BINARIES.intersection(files)
        ):
            raise ValueError("invalid DeepGEMM entry")
    return directory(path / "cache"), entries


def restore(store: Path, private: Path) -> int:
    """Never write to the mount. Retry if retention overtakes a slow copy."""
    private.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory(private)
    if os.path.lexists(private / "cache"):
        raise ValueError("private cache already exists")
    for attempt in range(2):
        try:
            revision = current(store)
            source, entries = manifest(store, revision)
            with tempfile.TemporaryDirectory(dir=private) as tmp:
                staged = Path(tmp) / "cache"
                for key, files in entries.items():
                    origin = directory(source / key)
                    dest = staged / key
                    dest.mkdir(parents=True)
                    for name, expected in files.items():
                        shutil.copyfile(regular(origin / name), dest / name)
                        if digest(dest / name) != expected:
                            raise ValueError("DeepGEMM checksum mismatch")
                staged.rename(private / "cache")
            return len(entries)
        except OSError:
            if attempt:
                raise
    raise AssertionError("unreachable")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--sdk", required=True)
    cli.add_argument("--version", required=True, help="Exact DeepGEMM build")
    cli.add_argument("--board", required=True)
    return cli


if __name__ == "__main__":
    cli = parser()
    cli.add_argument("private", type=Path)
    args = cli.parse_args()
    try:
        count = restore(
            namespace(args.root, args.sdk, args.version, args.board), args.private
        )
    except (OSError, ValueError, RuntimeError):
        raise SystemExit("Shared DeepGEMM snapshot unavailable") from None
    print(f"DeepGEMM snapshot restored_keys={count}")

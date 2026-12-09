# SPDX-License-Identifier: Apache-2.0
"""Copy a runtime image's DeepGEMM seed to a fresh case-local cache."""

import hashlib
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def seed(source: Path, target: Path) -> None:
    start = time.monotonic()
    files = 0
    if not source.is_dir() or source.resolve() != source:
        raise ValueError("DeepGEMM seed root must be a canonical directory")
    for entry in source.rglob("*"):
        relative = entry.relative_to(source)
        if relative.parts[0] == "locks":
            continue
        mode = entry.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError(f"unexpected DeepGEMM seed entry: {relative}")
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry, destination)
        files += 1
    if not files:
        raise ValueError("DeepGEMM seed has no cache files")
    print(f"DeepGEMM seed files={files} copy_s={time.monotonic() - start:.3f}")


def publish(source: Path, target: Path) -> None:
    if not source.is_dir() or target.exists():
        return
    if target.parent.resolve() != target.parent:
        raise ValueError("DeepGEMM seed storage must use a canonical path")
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".pending-", dir=target.parent) as pending:
        snapshot = Path(pending) / "cache"
        seed(source, snapshot)
        try:
            snapshot.rename(target)
        except OSError:
            if not target.is_dir():
                raise


def tree_key(revision: str) -> str:
    entries = subprocess.check_output(["git", "ls-tree", "-r", "-z", revision])
    digest = hashlib.sha256()
    for entry in entries.split(b"\0"):
        if not entry:
            continue
        _, path = entry.split(b"\t", 1)
        if path.startswith(b"docs/") and path.endswith(b".md"):
            continue
        digest.update(entry + b"\0")
    return digest.hexdigest()


if __name__ == "__main__":
    if sys.argv[1] == "--publish":
        publish(Path(sys.argv[2]), Path(sys.argv[3]))
    elif sys.argv[1] == "--tree":
        print(tree_key(sys.argv[2]))
    else:
        seed(Path(sys.argv[1]), Path(sys.argv[2]))

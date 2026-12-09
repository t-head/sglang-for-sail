# SPDX-License-Identifier: Apache-2.0
"""Copy a runtime image's DeepGEMM seed to a fresh case-local cache."""

import shutil
import stat
import sys
import time
from pathlib import Path


def seed(source: Path, target: Path) -> None:
    start = time.monotonic()
    files = 0
    if source.is_symlink():
        raise ValueError("DeepGEMM seed root must be a directory")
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


if __name__ == "__main__":
    seed(*(Path(path) for path in sys.argv[1:]))

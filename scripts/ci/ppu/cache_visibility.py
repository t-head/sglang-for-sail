# SPDX-License-Identifier: Apache-2.0
"""Read-only layout check. Do not publish paths, filenames or host information."""

import itertools
import json
import os
import re
import stat
import sys
from pathlib import Path

NAMES = ("deepgemm", "rtc", "triton", "flashinfer", "tilelang")
BOARD = "ZW-M890P"
ROOT_FILE = Path(".cache-component/inspection-root")
FIELDS = {
    "root",
    "readonly",
    "network_fs",
    "operator",
    "v1",
    "sdk",
    "library",
    "board",
    "current",
    "relative_link",
    "revision",
    "manifest",
    "cache",
    "links",
    "initial",
    "readable",
    "nested",
    "extra_level",
    "error",
}


def directory(path):
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except FileNotFoundError:
        return False


def children(path):
    if directory(path):
        for child in itertools.islice(path.iterdir(), 128):
            if not child.name.startswith(".") and directory(child):
                yield child


def inspect(root, op, build, snap):
    parts = ("v1", *build.splitlines(), BOARD)
    row = {"root": int(directory(root)), "readonly": int(not os.access(root, os.W_OK))}
    with open("/proc/self/mountinfo") as stream:
        for line in stream:
            left, _, right = line.partition(" - ")
            if left.split()[4] == str(root.parent):
                row["network_fs"] = int(
                    right.split()[0] in {"nfs", "nfs4", "ceph", "lustre"}
                )
    if not row["root"] or not row["readonly"]:
        return row
    # Limit alternate-layout checks to immediate children of this cache store.
    row["nested"] = sum(directory(d / op.name / "v1") for d in children(root))
    path = root
    levels = (
        ("operator", "v1", "sdk") + (("library",) if op.package else ()) + ("board",)
    )
    for label, part in zip(levels, (op.name, *parts), strict=True):
        expected = path / part
        row[label] = int(directory(expected))
        if not row[label]:
            row["extra_level"] = sum(directory(d / part) for d in children(path))
            return row
        path = expected
    row["readable"] = int(os.access(path, os.R_OK | os.X_OK))
    row["initial"] = int(directory(path / "snapshots" / "v000000000001"))
    row["current"] = int(os.path.lexists(path / "current"))
    if not row["current"]:
        return row
    row["relative_link"] = int((path / "current").is_symlink())
    if not row["relative_link"]:
        return row
    revision = snap.current(path)
    folder = path / "snapshots" / revision
    row["revision"] = int(directory(folder))
    row["manifest"] = int((folder / "manifest.json").is_file())
    row["cache"] = int(directory(folder / "cache"))
    if op.name == "triton":
        row["links"] = int((folder / "links.json").is_file())
    return row


def check():
    sys.path.insert(0, str(Path(".cache-component/scripts/ci/ppu/deepgemm").resolve()))
    import operator_cache as impl

    root = Path(ROOT_FILE.read_text().strip())
    if not root.is_absolute() or root.resolve() != root or root.parent == root:
        raise ValueError("Invalid operator root")
    for name in NAMES:
        try:
            op = impl.snapshot.OPERATORS[name]
            row = inspect(root, op, impl.runtime_build(op), impl.snapshot)
        except PermissionError:
            row = {"error": 1}
        except OSError:
            row = {"error": 2}
        except Exception:
            row = {"error": 3}
        print("CACHE_LAYOUT", name, json.dumps(row, sort_keys=True), flush=True)


def report(logs, job):
    if not re.fullmatch("[a-z0-9-]+", job):
        raise ValueError("Invalid job")
    text = (logs / job / "monitor.log").read_text(errors="replace")
    seen = set()
    for name, record in re.findall(
        r"CACHE_LAYOUT ([a-z]+) (\{[^\r\n]{1,640}?\})", text
    ):
        row = json.loads(record)
        if (
            name in NAMES
            and name not in seen
            and row.keys() <= FIELDS
            and all(type(v) is int and 0 <= v <= 128 for v in row.values())
        ):
            print("CACHE_LAYOUT", name, json.dumps(row, sort_keys=True))
            seen.add(name)
    if seen != set(NAMES):
        raise ValueError("Missing layout diagnostics")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "stage":
        root = Path(os.environ["PPU_CI_OPERATOR_CACHE_ROOT"])
        if not root.is_absolute() or root.parent == root or ".." in root.parts:
            raise ValueError("Invalid cache root")
        ROOT_FILE.write_text(str(root))

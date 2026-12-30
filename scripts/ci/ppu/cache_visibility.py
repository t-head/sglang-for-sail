# SPDX-License-Identifier: Apache-2.0
"""Read-only layout check. Do not publish paths, filenames or host information."""

import itertools
import json
import os
import re
import stat
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAMES = ("deepgemm", "rtc", "triton", "flashinfer", "tilelang")
BOARD = "ZW-M890P"
ROOT_FILE = Path(".cache-component/inspection-root")
FIELDS = {
    "manifest_entries",
    "payload_ok",
    "payload_missing",
    "invalid",
    "misplaced",
    "link_ok",
    "link_missing",
    "link_regular",
    "link_invalid",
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


def check_copy(store, op, snap, row):
    """Inspect only the original revision, even if the pointer is missing."""
    folder = snap.directory(snap.directory(store / "snapshots") / "v000000000001")
    cache = snap.directory(folder / "cache")
    doc = snap.regular(folder / "manifest.json")
    row["manifest_sha"] = snap.digest(doc)
    entries = json.loads(doc.read_bytes())
    row["manifest_entries"] = len(entries)
    row["seed_sha"] = snap.digest(folder / "seed.json")
    links = {}
    if op.name == "triton":
        aliases = snap.regular(folder / "links.json")
        row["links_sha"] = snap.digest(aliases)
        links = json.loads(aliases.read_bytes())

    def verify(item):
        key, files = item
        counts = Counter()
        try:
            op.validate(key, files)
            origin = snap.entry_dir(cache, op, key)
        except (ValueError, OSError):
            counts["misplaced"] += len(files)
            return counts
        for name, checksum in files.items():
            path = origin / name
            link = links.get(f"{key}/{name}")
            try:
                info = path.lstat()
                if link is not None:
                    if stat.S_ISREG(info.st_mode):
                        counts["link_regular"] += 1
                    elif (
                        stat.S_ISLNK(info.st_mode)
                        and op.link(path, files) == link
                        and files.get(link) == checksum
                    ):
                        counts["link_ok"] += 1
                    else:
                        counts["link_invalid"] += 1
                    continue
                if not stat.S_ISREG(info.st_mode):
                    counts["invalid"] += 1
                elif (
                    snap.digest(path, allow_empty=snap.allow_empty(op, name))
                    == checksum
                ):
                    counts["payload_ok"] += 1
                else:
                    counts["invalid"] += 1
            except FileNotFoundError:
                counts["link_missing" if link is not None else "payload_missing"] += 1
            except (OSError, ValueError):
                counts["link_invalid" if link is not None else "invalid"] += 1
        return counts

    results = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        for counts in pool.map(verify, entries.items()):
            results.update(counts)
    row.update(results)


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
    if row["initial"]:
        check_copy(path, op, snap, row)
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
        r"CACHE_LAYOUT ([a-z]+) (\{[^\r\n]{1,1152}?\})", text
    ):
        row = json.loads(record)
        if (
            name in NAMES
            and name not in seen
            and all(
                (k in FIELDS and type(v) is int and 0 <= v <= 500000)
                or (
                    k in {"manifest_sha", "links_sha", "seed_sha"}
                    and isinstance(v, str)
                    and re.fullmatch("[0-9a-f]{64}", v)
                )
                for k, v in row.items()
            )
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

# SPDX-License-Identifier: Apache-2.0
"""Temporary, aggregate-only telemetry for the approved GLM Fast Sanity run."""

import ctypes
import hashlib
import json
import os
import re
import runpy
import stat
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCOPE = "rtc-check-1085-ae5a7190"
COUNTS = {
    "precreated",
    "private_roots",
    "fallback_roots",
    "mkdir_errors",
    "mkdir_exists",
    "inaccessible",
    "not_writable",
    "paired_keys",
    "saved_new_match",
    "revision",
    "root_before",
    "v1_before",
    "parent_readable",
    "root_writable",
    "restore_ok",
    "restored",
    "trace_ok",
    "opened",
    "read",
    "rewritten",
    "new",
    "sdk_misses",
    "sdk_saves",
    "private_path_seen",
    "other_path",
    "root_after",
    "v1_writable",
    "exported",
    "published_total",
    "verified_export",
}
HASHES = {
    "before_sha",
    "read_sha",
    "after_sha",
    "published_sha",
    "delta_sha",
    "sdk_sha",
}


def isolate():
    root = os.environ.get("PPU_CI_OPERATOR_CACHE_ROOT")
    if not root:
        legacy = Path(os.environ["PPU_CI_DEEPGEMM_SNAPSHOT_ROOT"])
        if legacy.name != "deepgemm":
            raise ValueError("Unexpected parent")
        root = str(legacy.parent)
    if not re.fullmatch(r"/[A-Za-z0-9_-][A-Za-z0-9._/-]*", root) or ".." in root:
        raise ValueError("Unexpected operator root")
    target = Path(root) / SCOPE
    print(f"::add-mask::{target}")
    with open(os.environ["GITHUB_ENV"], "a") as stream:
        print(f"PPU_CI_OPERATOR_CACHE_ROOT={target}", file=stream)
        print(f"PPU_CI_DEEPGEMM_SNAPSHOT_ROOT={target}/deepgemm", file=stream)


def signature(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def emit(row):
    # Only release aggregate counts and file-set digests, never logs, keys or host paths.
    clean = {}
    for key, value in row.items():
        if key in COUNTS and type(value) is int and 0 <= value <= 1000000:
            clean[key] = value
        elif (
            key in HASHES
            and isinstance(value, str)
            and re.fullmatch("[0-9a-f]{64}", value)
        ):
            clean[key] = value
        else:
            raise ValueError("unexpected observation")
    print("RTC_AUDIT " + json.dumps(clean, sort_keys=True), flush=True)


def existing(path):
    try:
        return int(stat.S_ISDIR(path.lstat().st_mode))
    except FileNotFoundError:
        return 0


def watch(files, folder):
    api = ctypes.CDLL(None, use_errno=True)
    fd = api.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    if fd < 0:
        raise OSError("inotify unavailable")
    watches = {}
    for key in files:
        wd = api.inotify_add_watch(
            fd, os.fsencode(folder / key), 1 | 2 | 8 | 32 | 1024 | 2048
        )
        if wd < 0 or wd in watches:
            os.close(fd)
            raise OSError("incomplete watches")
        watches[wd] = key
    return fd, watches


def observed(fd, watches):
    opened, read, written = set(), set(), set()
    try:
        while True:
            try:
                block = os.read(fd, 65536)
            except BlockingIOError:
                return opened, read, written
            if not block:
                raise OSError("incomplete event stream")
            offset = 0
            while offset < len(block):
                wd, mask, _, size = struct.unpack_from("iIII", block, offset)
                offset += 16 + size
                if wd not in watches or mask & (0x4000 | 0x8000):
                    raise OSError("lost inotify events")
                key = watches[wd]
                if mask & 32:
                    opened.add(key)
                if mask & 1:
                    read.add(key)
                if mask & (2 | 8 | 1024 | 2048):
                    written.add(key)
    finally:
        os.close(fd)


def sdk_logs(out, private, added):
    missing, saved, other = set(), set(), set()
    roots = fallback = errors = exists = denied = unwritable = 0
    seen = False
    for path in (out / "results").glob("sglang_serve_*.log"):
        with path.open(errors="replace") as stream:
            for line in stream:
                if "offline_cache.hpp" not in line:
                    continue
                if "Use root dir:" in line:
                    if str(private) in line:
                        roots += 1
                        seen = True
                    else:
                        fallback += 1
                if "mkdir: cannot create directory" in line:
                    errors += 1
                    exists += int("File exists" in line)
                denied += int("The set dir is not access" in line)
                unwritable += int("The dir is not writable" in line)
                match = re.search(
                    r"(No cache file exist|Saved_file): ([^ \r\n]+?\.bin)", line
                )
                if match:
                    record = match[2]
                    if record.startswith(str(private) + "/"):
                        seen = True
                    else:
                        other.add(record)
                    (saved if match[1] == "Saved_file" else missing).add(record)
    return dict(
        private_roots=roots,
        fallback_roots=fallback,
        mkdir_errors=errors,
        mkdir_exists=exists,
        inaccessible=denied,
        not_writable=unwritable,
        paired_keys=len(missing & saved),
        saved_new_match=int(saved == {str(private / key) for key in added}),
        sdk_misses=len(missing),
        sdk_saves=len(saved),
        private_path_seen=int(seen),
        other_path=len(other),
    )


def worker():
    sys.path.insert(0, str(HERE))
    import operator_snapshot as snap

    stage = HERE.parent / ".ppu-deepgemm-seed"
    root = Path((stage / "ROOT").read_text().strip()).parent / "rtc"
    out = Path(os.environ["PPU_CI_ARTIFACT_DIR"])
    audit = out / "rtc-live.json"
    work = Path(os.environ["DG_JIT_CACHE_DIR"]).parent
    private = work / "rtc/cache"
    build = work / "baseline/rtc/BUILD"
    row = dict(
        precreated=sum(
            existing(private / name) and os.access(private / name, os.W_OK | os.X_OK)
            for name in ("PPU0010", "PPU0015", "PPU0017", "PPU0020")
        ),
        root_before=existing(root),
        v1_before=existing(root / "v1"),
        parent_readable=int(os.access(root.parent, os.R_OK | os.X_OK)),
        root_writable=int(os.access(root, os.W_OK)),
        restore_ok=int(build.is_file()),
    )
    audit.write_text(json.dumps(row))

    def inventory():
        return {
            k: snap.digest(private / k) for k, _ in snap.RTC.scan(private, strict=False)
        }

    before = inventory()
    row.update(restored=len(before), before_sha=signature(before))
    if build.is_file():
        row["sdk_sha"] = signature(build.read_text())
    try:
        watcher = watch(before, private)
    except (OSError, AttributeError):
        watcher = None
    try:
        runpy.run_path(str(HERE / "recipe_worker.py"), run_name="__main__")
    finally:
        row["trace_ok"] = 0
        if watcher:
            try:
                opened, read, written = observed(*watcher)
                row.update(
                    trace_ok=1,
                    opened=len(opened),
                    read=len(read),
                    read_sha=signature({k: before[k] for k in read}),
                    rewritten=len(written),
                )
            except OSError:
                pass
        after = inventory()
        row.update(new=len(after.keys() - before.keys()), after_sha=signature(after))
        row.update(sdk_logs(out, private, after.keys() - before.keys()))
        audit.write_text(json.dumps(row))


def publisher():
    sys.path.insert(0, str(Path(".cache-component/scripts/ci/ppu/deepgemm").resolve()))
    import operator_cache as cache
    import operator_snapshot as snap
    import publish_operator_snapshot as writer
    import snapshot_pod as pod

    plan = json.loads(pod.PLAN.read_text())
    if plan["operators"] != "rtc" or plan["cases"] != [
        ["ZW-M890P", "glm-5.3-flash", 0, ""]
    ]:
        raise ValueError("expected one approved RTC case")
    base = pod.run_path(plan["root"], plan["run"], plan["tier"])
    root = pod.stores(plan)[snap.RTC]
    if root.parent.name != SCOPE:
        raise ValueError("unexpected test scope")
    emit(
        dict(
            root_after=existing(root), v1_writable=int(os.access(root / "v1", os.W_OK))
        )
    )
    pod.publish(plan)
    delta = base / "ZW-M890P/glm-5.3-flash/exports/rank-0/rtc"
    if (delta / "BUILD").exists():
        build = snap.regular(delta / "BUILD").read_text()
        incoming = writer.inspect_input(delta, snap.RTC)
    else:
        # Read back the only SDK in the isolated namespace on a no-op publish.
        (sdk,) = list(snap.directory(root / "v1").iterdir())
        build = snap.directory(sdk).name + "\n"
        incoming = {}
    store = cache.store_for(root, build, "ZW-M890P", snap.RTC)
    revision = snap.current(store)
    folder, entries = snap.manifest(store, revision, snap.RTC)
    writer.verify(folder, entries, snap.RTC)

    def flatten(records):
        return {k: files[Path(k).name] for k, files in records.items()}

    matched = sum(entries.get(k) == v for k, v in incoming.items())
    emit(
        dict(
            revision=int(revision[1:]),
            exported=len(incoming),
            verified_export=matched,
            published_total=len(entries),
            delta_sha=signature(flatten(incoming)),
            published_sha=signature(flatten(entries)),
            sdk_sha=signature(build),
        )
    )
    if matched != len(incoming):
        raise ValueError("RTC readback mismatch")


def report(logs, job):
    if not re.fullmatch(r"[a-z0-9-]+", job):
        raise ValueError("invalid job name")
    log = (logs / job / "monitor.log").read_text(errors="replace")
    records = set(re.findall(r"RTC_AUDIT (\{[^\r\n]{1,2048}?\})", log))
    for record in sorted(records):
        emit(json.loads(record))
    if not records:
        print("RTC publisher output unavailable. Check the next worker's restore.")


if __name__ == "__main__":
    if Path(__file__).name == "worker.py":
        worker()
    elif sys.argv[1] == "isolate":
        isolate()
    elif sys.argv[1] == "publish":
        publisher()
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "worker-report":
        f = Path(sys.argv[2]) / "rtc-live.json"
        if f.is_file() and not f.is_symlink() and f.stat().st_size <= 4096:
            emit(json.loads(f.read_text()))
        else:
            print("RTC worker telemetry unavailable.")

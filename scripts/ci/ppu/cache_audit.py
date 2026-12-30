# SPDX-License-Identifier: Apache-2.0
"""Temporary, aggregate-only telemetry for the approved GLM Fast Sanity run."""

import ctypes
import hashlib
import json
import os
import re
import select
import struct
import sys
import time
from pathlib import Path
from threading import Event, Thread

HERE = Path(__file__).resolve().parent
SCOPE = "glm-five-ab-1229-4b9ab2ab-ninja"
NAMES = ("deepgemm", "rtc", "triton", "flashinfer", "tilelang")
COUNTS = set(
    """
restored groups_before groups_after opened read rewritten hits new recompiled
unchanged trace_ok restore_ok export_ok removed untracked before_aliases
restore_ms export_ms worker_ms preflight_ms published_total published_bins revision exported
verified_export publish_ms publisher_ms sdk_misses sdk_saves private_roots
fallback_roots jit_groups jit_tp0 complete_groups warmup_s objects_before objects_after ninja_logs_before ninja_logs_after graph_max_cs
weights_max_cs bars new_groups log_count measure_error binaries_after
""".split()
)
HASHES = {
    "before_sha",
    "after_sha",
    "hit_sha",
    "build_sha",
    "published_sha",
    "export_sha",
    "ninja_before_sha",
    "ninja_after_sha",
    "object_before_sha",
    "object_after_sha",
    "mtime_before_sha",
    "mtime_after_sha",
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
        # Exercise PR-style restore. Neither the worker nor maintenance can publish.
        print("PPU_CI_DEEPGEMM_PROTECTED_SHA=", file=stream)
        print(f"PPU_CI_OPERATOR_CACHE_ROOT={target}", file=stream)
        print(f"PPU_CI_DEEPGEMM_SNAPSHOT_ROOT={target}/deepgemm", file=stream)


def signature(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def emit(name, row):
    if name not in (*NAMES, "service"):
        raise ValueError("unexpected operator")
    for key, value in row.items():
        if key in COUNTS and type(value) is int and 0 <= value <= 86400000:
            continue
        if (
            key in HASHES
            and isinstance(value, str)
            and re.fullmatch("[0-9a-f]{64}", value)
        ):
            continue
        raise ValueError("unexpected observation")
    print("CACHE_AB " + name + " " + json.dumps(row, sort_keys=True), flush=True)


def ms(start):
    return int(1000 * (time.monotonic() - start))


def target_dir():
    return Path(os.environ.get("PPU_CI_ARTIFACT_DIR", "/artifacts"))


def timed_cache():
    # Time the pinned component's original restore and delta collection functions.
    sys.path.insert(0, str(HERE))
    import real_operator_cache as impl

    action = sys.argv[1]
    field = "seed_shared" if action == "prepare" else "export_delta"
    original = getattr(impl, field)
    rows = {}

    def measured(*args):
        start = time.monotonic()
        row = rows[args[-1].name] = {}
        try:
            value = original(*args)
            if action == "export":
                row["export_ok"] = 1
            return value
        finally:
            row["restore_ms" if action == "prepare" else "export_ms"] = ms(start)

    setattr(impl, field, measured)
    try:
        impl.main()
    finally:
        (target_dir() / f"cache-ab-{action}.json").write_text(json.dumps(rows))


def binary(name, files):
    # Count native executable keys separately from helper directories and indexes.
    suffixes = {
        "deepgemm": (".hgbin", ".cubin"),
        "rtc": (".bin",),
        "triton": (".hgbin", ".cubin", ".so"),
        "flashinfer": (".so",),
        "tilelang": ("executable.so",),
    }
    for suffix in suffixes[name]:
        matches = sorted(f for f in files if f.endswith(suffix))
        if matches:
            return matches[0]


def inventory(snap, work, name):
    op = snap.OPERATORS[name]
    private = work / name / "cache"
    groups = {}
    files = {}
    if private.is_dir():
        groups = dict(op.scan(private, strict=False))
    for key, names in groups.items():
        filename = binary(name, names)
        if filename:
            files[key] = private / op.folder(key) / filename
    return groups, files


def inspect_ninja(snap, work, groups, stage):
    # Read only build metadata and object files. Never open a restored library
    # while the access probes are running.
    base = work / "flashinfer/cache"
    objects = {}
    metadata = {}
    stamps = {}
    for key, names in groups.items():
        for name in names:
            path = base / key / name
            rel = key + "/" + name
            if name.endswith(".o"):
                objects[rel] = snap.digest(path)
            elif name in ("build.ninja", ".ninja_deps", ".ninja_log"):
                metadata[rel] = snap.digest(path)
            else:
                continue
            stamps[rel] = path.stat().st_mtime_ns
    return {
        f"objects_{stage}": len(objects),
        f"ninja_logs_{stage}": sum(x.endswith("/.ninja_log") for x in metadata),
        f"object_{stage}_sha": signature(objects),
        f"ninja_{stage}_sha": signature(metadata),
        f"mtime_{stage}_sha": signature(stamps),
    }


def fingerprints(snap, files):
    return {key: snap.digest(path) for key, path in files.items()}


def stamps(files):
    return {
        k: (info.st_ino, info.st_mtime_ns, info.st_size)
        for k, p in files.items()
        if (info := p.stat())
    }


class Watch:
    """Observe only pre-existing binary inodes, between restore and export."""

    def __init__(self, files):
        self.opened = set()
        self.read = set()
        self.dirty = set()
        self.ok = False
        self.stop = Event()
        self.events = {}
        self.thread = None
        if not files:
            self.ok = True
            return
        api = ctypes.CDLL(None, use_errno=True)
        self.fd = api.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0:
            return
        for key, path in files.items():
            wd = api.inotify_add_watch(
                self.fd, os.fsencode(path), 1 | 2 | 8 | 32 | 1024 | 2048
            )
            if wd < 0 or wd in self.events:
                os.close(self.fd)
                return
            self.events[wd] = key
        self.ok = True
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()

    def drain(self):
        while True:
            try:
                data = os.read(self.fd, 65536)
            except BlockingIOError:
                return
            if not data:
                raise OSError("short event stream")
            offset = 0
            while offset < len(data):
                wd, mask, _, size = struct.unpack_from("iIII", data, offset)
                offset += 16 + size
                if wd not in self.events or mask & 0x4000:
                    self.ok = False
                    continue
                key = self.events[wd]
                if mask & 32:
                    self.opened.add(key)
                if mask & 1:
                    self.read.add(key)
                if mask & (2 | 8 | 1024 | 2048 | 0x8000):
                    self.dirty.add(key)

    def run(self):
        try:
            while not self.stop.is_set():
                if select.select([self.fd], [], [], 0.2)[0]:
                    self.drain()
            self.drain()
        except (OSError, ValueError, struct.error):
            self.ok = False

    def close(self):
        if self.thread:
            self.stop.set()
            self.thread.join()
            os.close(self.fd)


def warmup(text):
    # TP0 runs the warmup loop. A progress bar can render 100% more than
    # once. Use the last complete record per JIT invocation, in whole seconds.
    groups = re.split(r"Try DeepGEMM JIT Compiling for ", text)
    counts = {
        "jit_groups": len(groups) - 1,
        "jit_tp0": len(re.findall(r"TP0[^\]\n]*\] Try DeepGEMM JIT Compiling", text)),
        "complete_groups": 0,
        "warmup_s": 0,
        "bars": text.count("DeepGEMM warmup:"),
    }
    for group in groups[1:]:
        records = re.findall(
            r"DeepGEMM warmup:\s*100%\|[^\r\n|]*\|\s*(\d+)/\1\s+\[([0-9:]{4,10})<",
            group,
        )
        if records:
            seconds = 0
            for value in records[-1][1].split(":"):
                seconds = 60 * seconds + int(value)
            counts["complete_groups"] += 1
            counts["warmup_s"] += seconds
    for label, prefix in (
        ("graph", "Capture target decode CUDA graph end"),
        ("weights", "Load weight end"),
    ):
        times = re.findall(re.escape(prefix) + r"[^\r\n]*?elapsed=([0-9.]+) s", text)
        if times:
            counts[label + "_max_cs"] = round(100 * max(map(float, times)))
    return counts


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


def stage(runtime):
    # Start watching as soon as the pinned component finishes restoring. The
    # subsequent platform probe imports the framework and may compile kernels.
    script = runtime / "worker.sh"
    original = script.read_text()
    prepare = '            export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"\n            return 0'
    command = '    python3 -I -B "$_deepgemm_component/worker.py" "$@" || return $?'
    if original.count(prepare) != 1 or original.count(command) != 1:
        raise ValueError("Unexpected pinned worker")
    updated = original.replace(
        prepare,
        prepare.replace(
            "            return 0",
            """            python3 -IB "$_deepgemm_component/cache_audit.py" observe &
            audit_pid=$!
            for ((n=0; n<1200; n++)); do
                [[ ! -f "$operator_work/audit-ready" ]] || return 0
                kill -0 "$audit_pid" || return 1
                sleep 0.1
            done
            return 1""",
        ),
    )
    updated = updated.replace(
        command,
        """    local worker_rc=0
    touch "$operator_work/audit-start"
    python3 -I -B "$_deepgemm_component/worker.py" "$@" || worker_rc=$?
    touch "$operator_work/audit-finish"
    wait "$audit_pid" || return 1
    (( worker_rc == 0 )) || return "$worker_rc" """.rstrip(),
    )
    script.write_text(updated)
    (runtime / "operator_cache.py").rename(runtime / "real_operator_cache.py")
    for name in ("operator_cache.py", "cache_audit.py"):
        (runtime / name).write_bytes(Path(__file__).read_bytes())


def observe():
    sys.path.insert(0, str(HERE))
    import operator_snapshot as snap

    work = Path(os.environ["DG_JIT_CACHE_DIR"]).parent
    out = target_dir()
    result = {}
    states = {}
    for name in NAMES:
        build = work / "baseline" / name / "BUILD"
        row = result[name] = {"restore_ok": int(build.is_file())}
        try:
            if build.is_file():
                row["build_sha"] = signature(build.read_text())
            groups, files = inventory(snap, work, name)
            if name == "flashinfer":
                row.update(inspect_ninja(snap, work, groups, "before"))
            before = fingerprints(snap, files)
            row.update(
                groups_before=len(groups),
                restored=len(files),
                before_sha=signature(before),
            )
            states[name] = (groups, before, stamps(files), Watch(files))
        except Exception:
            row["measure_error"] = 1
    report = out / "cache-ab-worker.json"
    report.write_text(json.dumps(result))
    parent = os.getppid()
    ready = work / "audit-ready"
    start = work / "audit-start"
    finish = work / "audit-finish"
    ready.touch()
    try:
        while not finish.exists():
            if os.getppid() != parent or not ready.exists():
                return
            time.sleep(0.1)
    finally:
        service = result["service"] = {}
        if start.exists() and finish.exists():
            service["worker_ms"] = max(
                0, (finish.stat().st_mtime_ns - start.stat().st_mtime_ns) // 1_000_000
            )
            service["preflight_ms"] = max(
                0, (start.stat().st_mtime_ns - ready.stat().st_mtime_ns) // 1_000_000
            )
        for _, _, _, observer in states.values():
            observer.close()
        for name, (groups, before, stat_before, observer) in states.items():
            row = result[name]
            try:
                end_groups, files = inventory(snap, work, name)
                if name == "flashinfer":
                    row.update(inspect_ninja(snap, work, end_groups, "after"))
                after = fingerprints(snap, files)
                stat_after = stamps(files)
                added = after.keys() - before.keys()
                common = before.keys() & after.keys()
                rewritten = {
                    k
                    for k in common
                    if k in observer.dirty
                    or stat_before[k] != stat_after[k]
                    or before[k] != after[k]
                }
                hits = (observer.opened | observer.read) & (common - rewritten)
                row.update(
                    groups_after=len(end_groups),
                    new_groups=len(end_groups.keys() - groups.keys()),
                    binaries_after=len(after),
                    new=len(added),
                    rewritten=len(rewritten),
                    removed=len(before.keys() - after.keys()),
                    after_sha=signature(after),
                    recompiled=len(added | rewritten),
                    trace_ok=int(observer.ok),
                    opened=len(observer.opened),
                    read=len(observer.read),
                )
                if observer.ok:
                    row.update(
                        hits=len(hits), hit_sha=signature({k: before[k] for k in hits})
                    )
                if name == "rtc":
                    sdk = sdk_logs(out, work / name / "cache", added)
                    row.update({k: v for k, v in sdk.items() if k in COUNTS})
                folder = work / name / "cache"
                suffixes = (".bin",) if name == "rtc" else (".cubin", ".hgbin", ".so")
                known = set(files.values())
                row["untracked"] = sum(
                    p not in known
                    for p in folder.rglob("*")
                    if not p.is_symlink() and p.name.endswith(suffixes)
                )
            except Exception:
                row["measure_error"] = 1
        try:
            logs = list((out / "results").glob("sglang_serve_*.log"))
            service.update(log_count=len(logs))
            for path in logs:
                for key, value in warmup(path.read_text(errors="replace")).items():
                    service[key] = service.get(key, 0) + value
        except Exception:
            service["measure_error"] = 1
        report.write_text(json.dumps(result))


def publisher():
    sys.path.insert(0, str(Path(".cache-component/scripts/ci/ppu/deepgemm").resolve()))
    import operator_snapshot as snap
    import publish_operator_snapshot as writer
    import snapshot_pod as pod

    plan = json.loads(pod.PLAN.read_text())
    if (
        plan["operators"] != ",".join(NAMES)
        or plan["cases"] != [["ZW-M890P", "glm-5.3-flash", 0, ""]]
        or Path(plan["root"]).parent.name != SCOPE
    ):
        raise ValueError("unexpected experiment plan")
    base = pod.run_path(plan["root"], plan["run"], plan["tier"])
    original = writer.commit
    durations = {}

    def timed_commit(batch):
        start = time.monotonic()
        try:
            return original(batch)
        finally:
            durations[batch.op.name] = ms(start)

    writer.commit = timed_commit
    start = time.monotonic()
    try:
        pod.publish(plan)
    finally:
        emit("service", dict(publisher_ms=ms(start)))
        for op, root in pod.stores(plan).items():
            name = op.name
            try:
                delta = base / "ZW-M890P/glm-5.3-flash/exports/rank-0" / name
                incoming = (
                    writer.inspect_input(delta, op)
                    if (delta / "BUILD").is_file()
                    else {}
                )
                stores = list(
                    (root / "v1").glob(
                        "*/ZW-M890P/current"
                        if name == "rtc"
                        else "*/*/ZW-M890P/current"
                    )
                )
                entries = {}
                rev = 0
                if stores:
                    (pointer,) = stores
                    store = pointer.parent
                    head = snap.current(store)
                    folder, entries = snap.manifest(store, head, op)
                    writer.verify(folder, entries, op)
                    rev = int(head[1:])
                bins = {k: v[f] for k, v in entries.items() if (f := binary(name, v))}
                count = sum(entries.get(k) == v for k, v in incoming.items())
                emit(
                    name,
                    dict(
                        publish_ms=durations.get(name, 0),
                        revision=rev,
                        exported=len(incoming),
                        verified_export=count,
                        published_total=len(entries),
                        published_bins=len(bins),
                        published_sha=signature(bins),
                    ),
                )
                if count != len(incoming):
                    raise ValueError("readback mismatch")
            except Exception:
                emit(name, dict(measure_error=1))


def worker_report(raw):
    rows = {}
    for action in ("prepare", "worker", "export"):
        path = raw / f"cache-ab-{action}.json"
        if not path.is_symlink() and path.is_file() and path.stat().st_size < 32768:
            for key, row in json.loads(path.read_bytes()).items():
                rows.setdefault(key, {}).update(row)
    for key, row in rows.items():
        emit(key, row)


def report(logs, job):
    if not re.fullmatch("[a-z0-9-]+", job):
        raise ValueError("invalid job")
    text = (logs / job / "monitor.log").read_text(errors="replace")
    for name, record in sorted(
        set(re.findall(r"CACHE_AB ([a-z]+) (\{[^\r\n]{1,2048}?\})", text))
    ):
        emit(name, json.loads(record))


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(Path(sys.argv[2]))
    elif sys.argv[1] == "observe":
        observe()
    elif Path(__file__).name == "operator_cache.py":
        timed_cache()
    elif sys.argv[1] == "isolate":
        isolate()
    elif sys.argv[1] == "publish":
        publisher()
    elif sys.argv[1] == "worker-report":
        worker_report(Path(sys.argv[2]))
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]), sys.argv[3])

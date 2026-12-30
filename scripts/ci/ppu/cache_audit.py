# SPDX-License-Identifier: Apache-2.0
"""Temporary, aggregate-only telemetry for the approved Recipe test matrix."""

import ctypes
import hashlib
import json
import os
import re
import select
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from threading import Event, Thread

HERE = Path(__file__).resolve().parent
NAMES = ("deepgemm", "rtc", "triton", "flashinfer", "tilelang")
COUNTS = set(
    """
phase board_id scratch_rw borrowed manifest_ok restored groups_before groups_after opened read rewritten hits new recompiled
unchanged trace_ok restore_ok export_ok removed untracked before_aliases
ninja_valid ninja_stale build_alias ninja_unchanged ninja_changed ninja_check_errors
audit_before_ms audit_after_ms split_mounts restore_ms export_ms worker_ms preflight_ms published_total published_bins revision exported
verified_export publish_ms publisher_ms sdk_misses sdk_saves private_roots
fallback_roots jit_groups jit_tp0 complete_groups warmup_s objects_before objects_after ninja_logs_before ninja_logs_after graph_max_cs
weights_max_cs bars new_groups log_count measure_error binaries_after
""".split()
)
HASHES = {
    "before_sha",
    "manifest_sha",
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


def protected():
    if (
        os.environ.get("PPU_CI_DEEPGEMM_PROTECTED_SHA")
        != "1b25261bd638441284b647099398c12ebb8f68f3"
        or os.environ.get("PPU_CI_SOURCE_SHA")
        != "1b25261bd638441284b647099398c12ebb8f68f3"
        or os.environ.get("PPU_CI_EXTERNAL_WHEEL")
        or os.environ.get("TIER") != "fast_sanity"
    ):
        raise ValueError("Expected approved target and local wheel")
    root = os.environ.get("PPU_CI_OPERATOR_CACHE_ROOT")
    if not root:
        legacy = Path(os.environ["PPU_CI_DEEPGEMM_SNAPSHOT_ROOT"])
        if legacy.name != "deepgemm":
            raise ValueError("Unexpected parent")
        root = str(legacy.parent)
    if not re.fullmatch(r"/[A-Za-z0-9_-][A-Za-z0-9._/-]*", root) or ".." in root:
        raise ValueError("Unexpected operator root")
    target = Path(root)
    if str(target) != root or target == Path("/"):
        raise ValueError("Unexpected operator root")
    print(f"::add-mask::{target}")
    with open(os.environ["GITHUB_ENV"], "a") as stream:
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


def record_path(name):
    phase = os.environ.get("CACHE_AB_PHASE", "0")
    if phase not in ("0", "1", "2"):
        raise ValueError("unexpected phase")
    return target_dir() / f"cache-ab-{phase}-{name}.json"


def timed_cache():
    # Time the pinned component's original restore and delta collection functions.
    sys.path.insert(0, str(HERE))
    import real_operator_cache as impl

    action = sys.argv[1]
    field = "seed_shared" if action == "prepare" else "export_delta"
    original = getattr(impl, field)
    rows = {}

    if action == "prepare" and hasattr(impl, "snapshot"):
        load = impl.snapshot.manifest

        def checked_manifest(store, revision, op):
            value = load(store, revision, op)
            # Bind the actually selected snapshot to the offline manifest.
            rows[op.name]["manifest_sha"] = impl.snapshot.digest(
                value[0].parent / "manifest.json"
            )
            rows[op.name]["manifest_ok"] = 1
            return value

        impl.snapshot.manifest = checked_manifest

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
        record_path(action).write_text(json.dumps(rows))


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


def inventory(snap, paths, name):
    op = snap.OPERATORS[name]
    private = paths[name] / "cache"
    groups = {}
    files = {}
    if private.is_dir():
        groups = dict(op.scan(private, strict=False))
    for key, names in groups.items():
        filename = binary(name, names)
        if filename:
            files[key] = private / op.folder(key) / filename
    return groups, files


def ninja_readiness(base, groups):
    # Only dry-run the imported build graphs, before installing file watchers.
    root = Path(os.environ.get("FLASHINFER_WORKSPACE_BASE", base))
    result = dict(
        build_alias=int(root != base and root.samefile(base)),
        ninja_valid=0,
        ninja_stale=0,
        ninja_unchanged=0,
        ninja_changed=0,
        ninja_check_errors=0,
    )
    for key, files in groups.items():
        if not {"build.ninja", ".ninja_deps"} <= set(files):
            continue
        try:

            def query(*args):
                return subprocess.check_output(
                    ["ninja", *args],
                    cwd=root / key,
                    timeout=8,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                )

            deps = query("-t", "deps")
            result["ninja_valid"] += deps.count("(VALID)")
            result["ninja_stale"] += deps.count("(STALE)")
            out = query("-n")
            bucket = "ninja_unchanged" if "no work to do" in out else "ninja_changed"
            result[bucket] += 1
        except (OSError, subprocess.SubprocessError):
            result["ninja_check_errors"] += 1
    return result


def inspect_ninja(snap, paths, groups, stage):
    # Read only build metadata and object files. Never open a restored library
    # while the access probes are running.
    base = paths["flashinfer"] / "cache"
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
    prepare = '                export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"\n            fi\n            return 0'
    command = '    python3 -I -B "$_deepgemm_component/worker.py" "$@" || return $?'
    if original.count(prepare) != 1 or original.count(command) != 1:
        raise ValueError("Unexpected pinned worker")
    updated = original.replace(
        prepare,
        prepare.replace(
            "            return 0",
            """            python3 -IB "$_deepgemm_component/cache_audit.py" observe &
            audit_pid=$!
            for ((n=0; n<18000; n++)); do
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
    updated = updated.replace(
        '    deepgemm_worker_prepare "$case_id"',
        """    case "$case_id" in
        *_prefill) export CACHE_AB_PHASE=1 ;;
        *_decode) export CACHE_AB_PHASE=2 ;;
        *) exit 2 ;;
    esac
    deepgemm_worker_prepare "$case_id" """.rstrip(),
    )
    if "export CACHE_AB_PHASE=2" not in updated:
        raise ValueError("unexpected Light Perf entry")
    script.write_text(updated)
    (runtime / "operator_cache.py").rename(runtime / "real_operator_cache.py")
    for name in ("operator_cache.py", "cache_audit.py"):
        (runtime / name).write_bytes(Path(__file__).read_bytes())


def scratch_rw(path):
    # Test only this rank's private scratch. Do not write to snapshot storage.
    try:
        with tempfile.NamedTemporaryFile(dir=path) as f:
            f.write(b"private")
            f.flush()
            return int(Path(f.name).read_bytes() == b"private")
    except OSError:
        return 0


def observe():
    sys.path.insert(0, str(HERE))
    import operator_snapshot as snap
    import real_operator_cache as impl

    start_audit = time.monotonic()
    work = Path(os.environ["DG_JIT_CACHE_DIR"])
    if not (work / "POD").is_file():
        work = work.parent
    paths = {name: impl.workspace(work, name) for name in NAMES}
    out = target_dir()
    result = {}
    states = {}
    for name in NAMES:
        build = impl.baseline_dir(work, name) / "BUILD"
        row = result[name] = {
            "restore_ok": int(build.is_file()),
            "scratch_rw": scratch_rw(paths[name]),
        }
        try:
            if build.is_file():
                row["build_sha"] = signature(build.read_text())
            groups, files = inventory(snap, paths, name)
            if name == "flashinfer":
                row.update(ninja_readiness(paths[name] / "cache", groups))
                row.update(inspect_ninja(snap, paths, groups, "before"))
            before = fingerprints(snap, files)
            row.update(
                groups_before=len(groups),
                restored=len(files),
                before_sha=signature(before),
            )
            states[name] = (groups, before, stamps(files), Watch(files))
        except Exception:
            row["measure_error"] = 1
    report = record_path("worker")
    report.write_text(json.dumps(result))
    parent = os.getppid()
    ready = work / "audit-ready"
    start = work / "audit-start"
    finish = work / "audit-finish"
    before_ms = ms(start_audit)
    ready.touch()
    try:
        while not finish.exists():
            if os.getppid() != parent or not ready.exists():
                return
            time.sleep(0.1)
    finally:
        stop_audit = time.monotonic()
        with open("/proc/self/mountinfo") as stream:
            mounted = {line.split()[4] for line in stream}
        service = result["service"] = {
            "audit_before_ms": before_ms,
            "split_mounts": sum(
                path.parent == Path("/recipe-jit") / name
                and str(path.parent) in mounted
                for name, path in paths.items()
            ),
        }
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
                end_groups, files = inventory(snap, paths, name)
                if name == "flashinfer":
                    row.update(inspect_ninja(snap, paths, end_groups, "after"))
                after = fingerprints(snap, files)
                stat_after = stamps(files)
                added = after.keys() - before.keys()
                # The Light Perf bridge may link a private prefill binary into
                # decode. These survive with two links until the worker exits.
                borrowed = set()
                if name == "deepgemm" and os.environ.get("CACHE_AB_PHASE") == "2":
                    borrowed = {k for k in added if files[k].stat().st_nlink > 1}
                    added -= borrowed
                row["borrowed"] = len(borrowed)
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
                    sdk = sdk_logs(out, paths[name] / "cache", added)
                    row.update({k: v for k, v in sdk.items() if k in COUNTS})
                folder = paths[name] / "cache"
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
        service["audit_after_ms"] = ms(stop_audit)
        report.write_text(json.dumps(result))


def worker_report(raw):
    for phase in (0, 1, 2):
        rows = {}
        for action in ("prepare", "worker", "export"):
            path = raw / f"cache-ab-{phase}-{action}.json"
            if not path.is_symlink() and path.is_file() and path.stat().st_size < 32768:
                for key, row in json.loads(path.read_bytes()).items():
                    rows.setdefault(key, {}).update(row)
        for key, row in rows.items():
            row["phase"] = phase
            emit(key, row)


def _publication_fields():
    # Only these aggregate counters and set fingerprints can leave the Pod.
    numbers = set(
        "old_revision revision old_total old_bins exported verified_export "
        "added_groups added_bins published_total published_bins publish_ms "
        "submitted exported_bins".split()
    )
    hashes = set(
        "build_sha before_sha old_manifest_sha manifest_sha published_sha export_sha".split()
    )
    service = {"publisher_ms", "approved_cases", "commits"}
    COUNTS.update(numbers | service)
    HASHES.update(hashes)
    return numbers, hashes, service


def _check_publication(rows):
    numbers, hashes, service = _publication_fields()
    if set(rows) != {*NAMES, "service"}:
        raise ValueError("incomplete publisher audit")
    for name, row in rows.items():
        fields = service if name == "service" else numbers | hashes
        if not isinstance(row, dict) or set(row) != fields:
            raise ValueError("invalid publisher audit fields")
        for field, value in row.items():
            if field in hashes:
                if not isinstance(value, str) or not re.fullmatch(
                    "[0-9a-f]{64}", value
                ):
                    raise ValueError("invalid publisher fingerprint")
            elif type(value) is not int or not 0 <= value <= 86400000:
                raise ValueError("invalid publisher count")
    if not (
        1 <= rows["service"]["approved_cases"] <= 2
        and rows["service"]["commits"] == sum(bool(rows[n]["exported"]) for n in NAMES)
    ):
        raise ValueError("unexpected publication count")
    for name in NAMES:
        r = rows[name]
        if not (
            r["submitted"] >= r["exported"] >= r["added_groups"] >= r["added_bins"]
            and r["added_bins"] <= r["exported_bins"] <= r["exported"]
            and r["verified_export"] == r["added_groups"]
            and r["old_bins"] <= r["old_total"]
            and r["published_total"] == r["old_total"] + r["added_groups"]
            and r["published_bins"] == r["old_bins"] + r["added_bins"]
            and r["revision"] >= r["old_revision"]
            and (r["revision"] != r["old_revision"]) == bool(r["added_groups"])
            and bool(r["revision"]) == bool(r["published_total"])
            and bool(r["old_revision"]) == bool(r["old_total"])
        ):
            raise ValueError("inconsistent publication evidence")


def publisher():
    from contextlib import contextmanager

    sys.path.insert(0, str(Path(".cache-component/scripts/ci/ppu/deepgemm").resolve()))
    import operator_cache as cache
    import operator_snapshot as snap
    import publish_operator_snapshot as writer
    import snapshot_pod as pod

    plan = json.loads(snap.regular(pod.PLAN).read_bytes())
    board = "ZW-M890P"
    allowed = {"glm-5.3-flash", "qwen3.8-flash-next-tp4"}
    cases = plan["cases"]
    if (
        plan["eligible"] is not True
        or plan["tier"] != "fast_sanity"
        or plan["source"] != "1b25261bd638441284b647099398c12ebb8f68f3"
        or plan["operators"] != ",".join(NAMES)
        or not isinstance(cases, list)
        or not 1 <= len(cases) <= len(allowed)
        or any(
            b != board
            or model not in allowed
            or type(rank) is not int
            or rank != 0
            or suffix != ""
            for b, model, rank, suffix in cases
        )
        or len({case[1] for case in cases}) != len(cases)
    ):
        raise ValueError("unexpected approved cache experiment")
    started = time.monotonic()
    roots = pod.stores(plan)
    bases = pod.scratch_paths(plan)
    builds = {op: cache.runtime_build(op) for op in roots}
    stores = {
        op: cache.store_for(root, builds[op], board, op) for op, root in roots.items()
    }
    # This experiment uses the default pinned image for both compute and
    # maintenance. Reject a different runtime before starting any commits.
    expected = {}
    for op, root in roots.items():
        for _, model, _, _ in cases:
            delta = (
                pod.case_path(bases[op], board, model) / "exports" / "rank-0" / op.name
            )
            if os.path.lexists(delta / "BUILD"):
                if (
                    os.access(delta, os.W_OK)
                    or cache.export_store(delta, root, board, op) != stores[op]
                ):
                    raise ValueError("unexpected export namespace")
                expected[delta] = op

    def binaries(op, entries):
        return {k: v[f] for k, v in entries.items() if (f := binary(op.name, v))}

    def read(op):
        store = stores[op]
        if not os.path.lexists(store / "current"):
            return 0, {}, "0" * 64
        head = snap.current(store)
        folder, entries = snap.manifest(store, head, op)
        return int(head[1:]), entries, snap.digest(folder.parent / "manifest.json")

    rows = {}
    incoming = {op: {} for op in roots}
    submitted = {op: 0 for op in roots}
    inspect_input, original_writer = writer.inspect_input, writer.writer

    def checked_input(source, op):
        if expected.pop(source, None) is not op:
            raise ValueError("export outside approved cases")
        entries = inspect_input(source, op)
        submitted[op] += len(entries)
        for key, files in entries.items():
            incoming[op].setdefault(key, files)
        return entries

    def verify(op, before, duration):
        old_revision, old, old_sha = before
        revision, current, manifest_sha = read(op)
        delta = incoming[op]
        added = {k: v for k, v in delta.items() if k not in old}
        if current != old | added or (not added and revision != old_revision):
            raise ValueError("published snapshot does not preserve the approved union")
        if revision:
            folder = stores[op] / "snapshots" / f"v{revision:012d}" / "cache"
            writer.verify(snap.directory(folder), current, op)
        previous, published = binaries(op, old), binaries(op, current)
        new_bins = binaries(op, added)
        rows[op.name] = dict(
            old_revision=old_revision,
            revision=revision,
            old_total=len(old),
            old_bins=len(previous),
            submitted=submitted[op],
            exported=len(delta),
            exported_bins=len(binaries(op, delta)),
            verified_export=sum(current.get(k) == v for k, v in added.items()),
            added_groups=len(added),
            added_bins=len(new_bins),
            published_total=len(current),
            published_bins=len(published),
            before_sha=signature(previous),
            build_sha=signature(builds[op]),
            old_manifest_sha=old_sha,
            manifest_sha=manifest_sha,
            published_sha=signature(published),
            export_sha=signature(new_bins),
            publish_ms=duration,
        )

    @contextmanager
    def checked_writer(store):
        (op,) = [op for op, path in stores.items() if path == store]
        if op.name in rows or not incoming[op]:
            raise ValueError("unexpected batch")
        start = time.monotonic()
        # Observe both sides under the production writer's existing lock.
        with original_writer(store) as versions:
            before = read(op)
            yield versions
            verify(op, before, ms(start))

    try:
        writer.inspect_input = checked_input
        writer.writer = checked_writer
        pod.publish(plan)
    finally:
        writer.inspect_input = inspect_input
        writer.writer = original_writer
    if expected:
        raise ValueError("unconsumed approved exports")
    commits = len(rows)
    for op in roots:
        if op.name not in rows:
            if incoming[op]:
                raise ValueError("missing commit")
            # Read unchanged stores without creating a lock or a new revision.
            verify(op, read(op), 0)
    rows["service"] = dict(
        publisher_ms=ms(started), approved_cases=len(cases), commits=commits
    )
    _check_publication(rows)
    for name, row in rows.items():
        emit(name, row)


def report(logs, job):
    if not re.fullmatch(r"[a-z0-9-]{1,253}", job):
        raise ValueError("invalid publisher job")
    path = logs / job / "monitor.log"
    if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError("invalid publisher log")
    rows = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.search(r"CACHE_AB ([a-z]+) (\{[^{}\r\n]{0,2048}\})", line)
            if match:
                name, data = match.groups()
                row = json.loads(data)
                if rows.setdefault(name, row) != row:
                    raise ValueError("conflicting publisher audit records")
    _check_publication(rows)
    for name, row in rows.items():
        emit(name, row)


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(Path(sys.argv[2]))
    elif sys.argv[1] == "observe":
        observe()
    elif Path(__file__).name == "operator_cache.py":
        timed_cache()
    elif sys.argv[1] == "protected":
        protected()
    elif sys.argv[1] == "publish":
        publisher()
    elif sys.argv[1] == "report":
        report(Path(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "worker-report":
        worker_report(Path(sys.argv[2]))

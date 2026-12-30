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
baseline_ok baseline_revision baseline_bins baseline_lost baseline_changed
delta_restored delta_hits delta_read delta_rewritten delta_removed restored_match
readback_error readback_ms
phase board_id scratch_rw borrowed manifest_ok restored groups_before groups_after opened read rewritten hits new recompiled
unchanged trace_ok restore_ok export_ok removed untracked before_aliases
ninja_valid ninja_stale resolved_mount build_alias ninja_unchanged ninja_changed ninja_check_errors
audit_before_ms audit_after_ms split_mounts restore_ms export_ms worker_ms preflight_ms published_total published_bins revision exported
verified_export publish_ms publisher_ms sdk_misses sdk_saves private_roots
fallback_roots jit_groups jit_tp0 complete_groups warmup_s objects_before objects_after ninja_logs_before ninja_logs_after graph_max_cs
weights_max_cs bars new_groups log_count measure_error binaries_after
""".split()
)
HASHES = {
    "manifest_bins_sha",
    "baseline_manifest_sha",
    "baseline_bins_sha",
    "delta_manifest_sha",
    "delta_hit_sha",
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


def readonly():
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
        # Only read existing snapshots, including on reruns.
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


def record_path(name):
    phase = os.environ.get("CACHE_AB_PHASE", "0")
    if phase not in ("0", "1", "2"):
        raise ValueError("unexpected phase")
    return target_dir() / f"cache-ab-{phase}-{name}.json"


# Compare only snapshots from the exact SDK, package and board that restored.
# Keep key names inside the isolated scratch directory, never in public metrics.
READBACK_BASES = {
    "ZW-M890P": {
        "deepgemm": "v000000000001",
        "rtc": "v000000000001",
        "triton": "v000000000001",
        "flashinfer": "v000000000001",
        "tilelang": "v000000000001",
    }
}


def _manifest_binaries(name, entries):
    return {
        key: files[filename]
        for key, files in entries.items()
        if (filename := binary(name, files))
    }


def _remember_readback(load, file_sha, selected, target, op, row):
    row.update(baseline_ok=0, revision=0)
    if selected is None:
        # Successful cold prepare with no current revision.
        return
    store, revision, entries = selected
    row["revision"] = int(revision[1:])
    current = _manifest_binaries(op.name, entries)
    row["manifest_bins_sha"] = signature(current)
    data = {"sha": row["manifest_bins_sha"]}
    base = READBACK_BASES.get(store.name, {}).get(op.name)
    if base and base <= revision:
        row["baseline_revision"] = int(base[1:])
        try:
            if base == revision:
                previous = entries
                row["baseline_manifest_sha"] = row["manifest_sha"]
            else:
                cache, previous = load(store, base, op)
                row["baseline_manifest_sha"] = file_sha(cache.parent / "manifest.json")
            old = _manifest_binaries(op.name, previous)
            row["baseline_bins_sha"] = signature(old)
            row["baseline_bins"] = len(old)
            row["baseline_lost"] = len(old.keys() - current.keys())
            row["baseline_changed"] = sum(
                current[k] != old[k] for k in old.keys() & current.keys()
            )
            # A key overwritten in place is not a new kernel.
            delta = {k: current[k] for k in current.keys() - previous.keys()}
            row["delta_manifest_sha"] = signature(delta)
            data["delta"] = sorted(delta)
            row["baseline_ok"] = 1
        except (OSError, KeyError, TypeError, ValueError, RuntimeError):
            # Retention may already have collected the specified baseline.
            row["baseline_ok"] = 0
    with (target / ".cache-readback.json").open("x") as stream:
        json.dump(data, stream)


def _readback_keys(snap, path, row, before):
    try:
        data = json.loads(snap.regular(path / ".cache-readback.json").read_bytes())
        row["restored_match"] = int(data["sha"] == row["before_sha"])
        if row["restored_match"] and "delta" in data:
            keys = set(data["delta"])
            if not keys.issubset(before):
                raise ValueError("readback keys missing")
            row["delta_restored"] = len(keys)
            return keys
    except FileNotFoundError:
        pass
    except (OSError, KeyError, TypeError, ValueError, RuntimeError):
        row["readback_error"] = 1
    return None


def _readback_hits(keys, row, before, after, observer, hits, rewritten):
    if keys is None or not observer.ok:
        return
    used = keys & hits
    row.update(
        delta_hits=len(used),
        delta_read=len(used & observer.read),
        delta_hit_sha=signature({k: before[k] for k in used}),
        delta_rewritten=len(keys & rewritten),
        delta_removed=len(keys - after.keys()),
    )


def timed_cache():
    # Time the pinned component's original restore and delta collection functions.
    sys.path.insert(0, str(HERE))
    import real_operator_cache as impl

    action = sys.argv[1]
    field = "seed_shared" if action == "prepare" else "export_delta"
    original = getattr(impl, field)
    rows = {}

    selected = {}
    if action == "prepare" and hasattr(impl, "snapshot"):
        load = impl.snapshot.manifest

        def checked_manifest(store, revision, op):
            value = load(store, revision, op)
            # Bind the actually selected snapshot to the offline manifest.
            rows[op.name]["manifest_sha"] = impl.snapshot.digest(
                value[0].parent / "manifest.json"
            )
            rows[op.name]["manifest_ok"] = 1
            selected[op.name] = (store, revision, value[1])
            return value

        impl.snapshot.manifest = checked_manifest

    def measured(*args):
        start = time.monotonic()
        row = rows[args[-1].name] = {}
        try:
            value = original(*args)
        finally:
            row["restore_ms" if action == "prepare" else "export_ms"] = ms(start)
        if action == "export":
            row["export_ok"] = 1
        elif hasattr(impl, "snapshot"):
            probe = time.monotonic()
            try:
                _remember_readback(
                    load,
                    impl.snapshot.digest,
                    selected.pop(args[-1].name, None),
                    args[1],
                    args[-1],
                    row,
                )
            except (OSError, KeyError, TypeError, ValueError, RuntimeError):
                row["readback_error"] = 1
            row["readback_ms"] = ms(probe)
        return value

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


def active_cache(paths, name):
    # Resolve the data path without adding a symlink or changing the build.
    if name == "flashinfer":
        flash = paths[name]
        if (flash / "USE_BUILD_PATH").is_file():
            sibling = flash.parent / "offline/native/flashinfer"
            workspace = Path(os.environ["FLASHINFER_WORKSPACE_BASE"])
            if (
                workspace == Path("/tmp/axmerged/native/flashinfer")
                and workspace.resolve() == workspace
                and sibling.samefile(workspace)
            ):
                return sibling
    return paths[name] / "cache"


def inventory(snap, paths, name):
    op = snap.OPERATORS[name]
    private = active_cache(paths, name)
    groups = {}
    files = {}
    if private.is_dir():
        groups = dict(op.scan(private, strict=False))
    for key, names in groups.items():
        filename = binary(name, names)
        if filename:
            files[key] = private / op.folder(key) / filename
    return groups, files


NINJA_REASONS = ("unchanged", "missing", "command", "generated", "input", "unknown")
COUNTS.update("dirty_" + k for k in NINJA_REASONS)
COUNTS.update("rebuilt_" + k for k in NINJA_REASONS)
COUNTS.update(
    (
        "rebuilt_norm",
        "rebuilt_build_changed",
        "rebuilt_objects_changed",
        "rebuilt_link_only",
        "rebuilt_same_binary",
        "rebuilt_cmd_changed",
        "rebuilt_source_changed",
        "rebuilt_flags_changed",
    )
)


def build_facts(folder):
    # Do not publish compiler output, build commands or paths.
    try:
        spec = (folder / "build.ninja").read_text()
        flags = [s for s in spec.splitlines() if "flags =" in s or "command =" in s]
        objects = {f.name: f.stat().st_mtime_ns for f in folder.glob("*.o")}
        src = folder.parent.parent / "generated" / folder.name
        inputs = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in src.glob("*")
            if f.is_file() and not f.is_symlink()
        }
        return signature(spec), signature(flags), signature(objects), signature(inputs)
    except (OSError, UnicodeError):
        return None


def ninja_reason(out):
    if "no work to do" in out:
        return "unchanged"
    lines = [line for line in out.splitlines() if "ninja explain:" in line]
    if any(
        "command line changed" in line or "command line not found" in line
        for line in lines
    ):
        return "command"
    if any(
        "missing" in line or "doesn't exist" in line or "has no in-edge" in line
        for line in lines
    ):
        return "missing"
    for line in lines:
        if "older than" in line or "newer than" in line:
            return "generated" if "/generated/" in line else "input"
    return "unknown"


def explain_rewrites(base, facts, rewritten, before, after):
    result = {"rebuilt_" + k: 0 for k in NINJA_REASONS}
    for key in rewritten:
        reason, prior = facts.get(key, ("unknown", None))
        result["rebuilt_" + reason] += 1
        folder = base / key
        current = build_facts(folder)

        def count(name, condition):
            result[name] = result.get(name, 0) + int(condition)

        count("rebuilt_norm", folder.name == "norm")
        count("rebuilt_same_binary", before[key] == after[key])
        if current and prior:
            count("rebuilt_build_changed", prior[0] != current[0])
            count("rebuilt_flags_changed", prior[1] != current[1])
            count("rebuilt_objects_changed", prior[2] != current[2])
            count("rebuilt_link_only", prior[2] == current[2])
            count("rebuilt_source_changed", prior[3] != current[3])
    return result


def ninja_readiness(base, groups, facts):
    # Only dry-run the imported build graphs, before installing file watchers.
    root = Path(os.environ.get("FLASHINFER_WORKSPACE_BASE", base))
    result = dict(
        build_alias=int(root != base and root.samefile(base)),
        resolved_mount=int(
            root == Path("/tmp/axmerged/native/flashinfer")
            and root.resolve() == root
            and root.samefile(base)
        ),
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
            out = query("-d", "explain", "-n")
            reason = ninja_reason(out)
            result["dirty_" + reason] = result.get("dirty_" + reason, 0) + 1
            facts[key] = (reason, build_facts(base / key))
            bucket = "ninja_unchanged" if "no work to do" in out else "ninja_changed"
            result[bucket] += 1
        except (OSError, subprocess.SubprocessError):
            result["ninja_check_errors"] += 1
    return result


def inspect_ninja(snap, paths, groups, stage):
    # Read only build metadata and object files. Never open a restored library
    # while the access probes are running.
    base = active_cache(paths, "flashinfer")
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
    delta_keys = {}
    facts = {}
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
                row.update(ninja_readiness(active_cache(paths, name), groups, facts))
                row.update(inspect_ninja(snap, paths, groups, "before"))
            before = fingerprints(snap, files)
            row.update(
                groups_before=len(groups),
                restored=len(files),
                before_sha=signature(before),
            )
            delta_keys[name] = _readback_keys(snap, paths[name], row, before)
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
                if name == "flashinfer":
                    row.update(
                        explain_rewrites(
                            active_cache(paths, name), facts, rewritten, before, after
                        )
                    )
                _readback_hits(
                    delta_keys.get(name), row, before, after, observer, hits, rewritten
                )
                if name == "rtc":
                    sdk = sdk_logs(out, active_cache(paths, name), added)
                    row.update({k: v for k, v in sdk.items() if k in COUNTS})
                folder = active_cache(paths, name)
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


if __name__ == "__main__":
    if sys.argv[1] == "stage":
        stage(Path(sys.argv[2]))
    elif sys.argv[1] == "observe":
        observe()
    elif Path(__file__).name == "operator_cache.py":
        timed_cache()
    elif sys.argv[1] == "readonly":
        readonly()
    elif sys.argv[1] == "worker-report":
        worker_report(Path(sys.argv[2]))

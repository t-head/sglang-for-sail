# SPDX-License-Identifier: Apache-2.0
"""Temporary aggregate-only checks for two pinned Fast Sanity workers."""

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISION = "v000000000001"
BASELINE = {
    "deepgemm": "4ac96bd94f7771ba4fab25629e27568c60a6aeed967c66bb4d459af9b77488ec",
    "rtc": "880c465534e6b504b962294d270cdccfadbe6196d384c518eb0b8933678a56f8",
    "triton": "0b6b7f60fc33f45b4724d90d6b851d448f166beb793c40b21ebb824f787c4254",
    "flashinfer": "14834be699b9059fc08ba90017d9685b63dde36d3986648c578536a81ed33ddf",
    "tilelang": "0f0e4459ba7b95be7498bd2e4a856f64675a86ba066607de82d2b77b08e61674",
}
NAMES = tuple(BASELINE)
COUNTS = set(
    "phase revision restored groups_before manifest_ok restore_ok restore_ms "
    "export_ok export_ms exported new new_groups jit_groups jit_tp0 "
    "complete_groups warmup_s bars graph_max_cs weights_max_cs log_count".split()
)
HASHES = {"manifest_sha", "build_sha"}


def protected():
    if (
        os.environ.get("PPU_CI_DEEPGEMM_PROTECTED_SHA")
        != "d30464b9a6d8c006e0ed99a28debbc7de84e796b"
        or os.environ.get("PPU_CI_SOURCE_SHA")
        != "d30464b9a6d8c006e0ed99a28debbc7de84e796b"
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


def timed_cache():
    sys.path.insert(0, str(HERE))
    import real_operator_cache as impl

    action = sys.argv[1]
    if (
        action not in ("prepare", "export")
        or os.environ.get("PPU_CI_BOARD") != "ZW-M890P"
    ):
        raise ValueError("unexpected worker")
    restoring = action == "prepare"
    field = "seed_shared" if restoring else "export_delta"
    original = getattr(impl, field)
    load = impl.snapshot.manifest
    current = impl.snapshot.current
    rows = {}

    def pinned(store):
        current(store)  # Still require a valid live pointer. Never change it.
        return REVISION

    def checked_manifest(store, revision, op):
        if revision != REVISION:
            raise ValueError("unexpected worker revision")
        cache, entries = load(store, revision, op)
        raw = impl.snapshot.regular(cache.parent / "manifest.json").read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != BASELINE[op.name] or entries != json.loads(raw):
            raise ValueError("unexpected worker baseline")
        rows[op.name].update(
            manifest_sha=digest,
            manifest_ok=1,
            revision=1,
            groups_before=len(entries),
            restored=sum(bool(binary(op.name, files)) for files in entries.values()),
        )
        return cache, entries

    def measured(source, target, baseline, op):
        if op.name not in NAMES or op.name in rows:
            raise ValueError("unexpected worker invocation")
        row = rows[op.name] = {}
        start = time.monotonic()
        try:
            result = original(source, target, baseline, op)
        finally:
            row["restore_ms" if restoring else "export_ms"] = ms(start)
        build = impl.snapshot.regular(baseline / "BUILD").read_text()
        row["build_sha"] = signature(build)
        if restoring:
            keys = impl.snapshot.regular(baseline / "CURRENT").read_text().splitlines()
            if not row.get("manifest_ok") or len(keys) != row["groups_before"]:
                raise ValueError("incomplete worker restore")
            row["restore_ok"] = 1
        else:
            # Count only the exported subset. Do not re-scan or re-hash the
            # restored cache after the test.
            groups = {}
            if os.path.lexists(target):
                impl.snapshot.directory(target)
                if impl.snapshot.regular(target / "BUILD").read_text() != build:
                    raise ValueError("unexpected worker export build")
                groups = dict(
                    op.scan(impl.snapshot.directory(target / "cache"), strict=True)
                )
                if not groups:
                    raise ValueError("unexpected empty export")
            row.update(
                export_ok=1,
                exported=len(groups),
                new_groups=len(groups),
                new=sum(bool(binary(op.name, fs)) for fs in groups.values()),
            )
        return result

    if restoring:
        impl.snapshot.current = pinned
        impl.snapshot.manifest = checked_manifest
    setattr(impl, field, measured)
    try:
        impl.main()
    finally:
        setattr(impl, field, original)
        impl.snapshot.current, impl.snapshot.manifest = current, load
        with (target_dir() / f"cache-ab-0-{action}.json").open("x") as out:
            json.dump(rows, out)
    # The normal worker can fall back to private caches. A benchmark with
    # missing evidence would compare different inputs, so reject it here.
    required = "restore_ok" if restoring else "export_ok"
    if set(rows) != set(NAMES) or not all(r.get(required) == 1 for r in rows.values()):
        raise ValueError("incomplete worker observations")


def stage(runtime):
    script = runtime / "worker.sh"
    cache = runtime / "operator_cache.py"
    real = runtime / "real_operator_cache.py"
    if any(
        p.is_symlink() or not p.is_file() for p in (script, cache)
    ) or os.path.lexists(real):
        raise ValueError("unexpected worker component")
    shell = script.read_text()
    for action in ("restore", "export"):
        fallback = f"|| echo 'Operator {action} skipped.'"
        if shell.count(fallback) != 1:
            raise ValueError("unexpected worker fallback")
        shell = shell.replace(fallback, "|| return 1")
    script.write_text(shell)
    cache.rename(real)
    with cache.open("xb") as stream:
        stream.write(Path(__file__).read_bytes())


def worker_report(raw):
    rows = {name: {} for name in NAMES}
    for action in ("prepare", "export"):
        path = raw / f"cache-ab-0-{action}.json"
        if path.is_symlink() or not path.is_file() or path.stat().st_size >= 32768:
            raise ValueError("missing worker observations")
        data = json.loads(path.read_bytes())
        if set(data) != set(NAMES):
            raise ValueError("incomplete worker observations")
        for name, item in data.items():
            row = rows[name]
            if action == "prepare":
                if (
                    item.get("manifest_sha") != BASELINE[name]
                    or item.get("restore_ok") != 1
                ):
                    raise ValueError("unexpected worker restore")
            elif (
                item.get("build_sha") != row.get("build_sha")
                or item.get("export_ok") != 1
                or (set(row) & set(item)) - {"build_sha"}
            ):
                raise ValueError("unexpected worker export")
            row.update(item)
    for name, row in rows.items():
        emit(name, dict(row, phase=0))
    results = raw / "results"
    if not results.is_symlink() and results.is_dir():
        service = {"log_count": 0}
        for log in results.glob("sglang_serve_*.log"):
            if log.is_symlink() or not log.is_file() or log.stat().st_size > 33554432:
                continue
            service["log_count"] += 1
            for key, value in warmup(log.read_text(errors="replace")).items():
                service[key] = (
                    max(service.get(key, 0), value)
                    if key.endswith("_max_cs")
                    else service.get(key, 0) + value
                )
        emit("service", dict(service, phase=0))


if __name__ == "__main__":
    try:
        if Path(__file__).name == "operator_cache.py":
            timed_cache()
        elif sys.argv[1] == "protected":
            protected()
        elif sys.argv[1] == "stage":
            stage(Path(sys.argv[2]))
        elif sys.argv[1] == "worker-report":
            worker_report(Path(sys.argv[2]))
        else:
            raise ValueError("unexpected command")
    except Exception as error:
        raise SystemExit(
            f"Cache benchmark worker check failed ({type(error).__name__})"
        ) from None

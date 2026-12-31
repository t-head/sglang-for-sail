# SPDX-License-Identifier: Apache-2.0
"""Replay two approved exports against private copies, never the live store."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cache_bench_seed import BOARD, OLD_MANIFEST_SHA, REVISION, lab_roots, seed

SOURCE = "d30464b9a6d8c006e0ed99a28debbc7de84e796b"
MODELS = ["glm-5.3-flash", "qwen3.8-flash-next-tp4"]
STEPS = [
    "seed",
    "old_add",
    "old_same",
    "new_same",
    "reset",
    "new_add",
    "old_empty",
    "new_empty",
]
FIELDS = set(
    "start_us end_us wall_us submitted unique added verified skipped revision before after ok".split()
)


def check(condition):
    if not condition:
        raise ValueError("benchmark check failed")


def emit(phase, name, row):
    check(phase in STEPS + ["done"] and name in [*OLD_MANIFEST_SHA, "total"])
    check(
        row
        and row.keys() <= FIELDS
        and all(type(x) is int and 0 <= x < 10**11 for x in row.values())
    )
    print("PUB_AB", phase, name, json.dumps(row, sort_keys=True), flush=True)


def report(logs, job):
    check(re.fullmatch(r"[a-z0-9-]{1,253}", job))
    path = logs / job / "monitor.log"
    check(not path.parent.is_symlink() and not path.is_symlink() and path.is_file())
    seen = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            match = re.search(r"PUB_AB ([a-z_]+) ([a-z]+) (\{[^{}\r\n]{0,512}\})", line)
            if match:
                phase, name, raw = match.groups()
                row = json.loads(raw)
                check(seen.setdefault((phase, name), row) == row)
    for (phase, name), row in seen.items():
        emit(phase, name, row)
    check(seen.get(("done", "total")) == {"ok": 1})
    for phase in STEPS:
        check(seen[phase, "total"]["ok"] == 1)
        if "_" in phase:
            check(all((phase, op) in seen for op in OLD_MANIFEST_SHA))


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def run(phase, output=None):
    old = phase.startswith("old_")
    component = (
        Path(".cache-before" if old else ".cache-component") / "scripts/ci/ppu/deepgemm"
    )
    sys.path.insert(0, str(component.resolve(strict=True)))
    import operator_cache as cache
    import operator_snapshot as snap
    import publish_operator_snapshot as writer
    import snapshot_pod as pod

    plan = json.loads(pod.PLAN.read_bytes())
    check(
        plan["source"] == SOURCE
        and plan["eligible"] is True
        and plan["tier"] == "fast_sanity"
    )
    roots = lab_roots(plan, pod)
    check({op.name for op in roots} == set(OLD_MANIFEST_SHA))
    if phase == "mounts":
        pod.outputs(
            bench_mount=",".join(f"{root}/v1:{root}/v1:rw" for root in roots.values())
        )
        return
    check(
        phase in STEPS
        and sorted(plan["cases"]) == [[BOARD, model, 0, ""] for model in MODELS]
    )
    check(
        all(not os.access(root / "v1", os.W_OK) for root in pod.stores(plan).values())
    )

    def us():
        return (time.monotonic_ns() - start) // 1000

    start = time.monotonic_ns()
    if phase == "seed":
        seed(plan, pod, cache, snap, writer)
        emit(phase, "total", dict(wall_us=us(), ok=1))
        return
    stores = {
        op: cache.store_for(root, cache.runtime_build(op), BOARD, op)
        for op, root in roots.items()
    }
    check(
        all(
            root.resolve() == root
            and not os.access(root, os.W_OK)
            and os.access(root / "v1", os.W_OK)
            for root in roots.values()
        )
    )
    if phase == "reset":
        for op, store in stores.items():
            if snap.current(store) != REVISION:
                writer.rollback(store, REVISION, op)
            check(snap.current(store) == REVISION)
        emit(phase, "total", dict(wall_us=us(), ok=1))
        return

    scenario = phase.split("_")[1]
    pod.stores = lambda _: roots
    if scenario == "empty":
        empty = {op: root / "absent" for op, root in roots.items()}
        check(all(not os.path.lexists(p) for p in empty.values()))
        pod.scratch_paths = lambda _: empty

    def read(store):
        revision = snap.current(store)
        raw = snap.regular(
            store / "snapshots" / revision / "manifest.json"
        ).read_bytes()
        return revision, json.loads(raw), writer.revisions(store / "snapshots")

    previous = {op: read(store) for op, store in stores.items()}
    timings = {op: dict(start_us=0, end_us=0, verified=0, skipped=0) for op in roots}
    inputs = {op: {} for op in roots}
    inspect, commit, verify = writer.inspect_input, writer.commit, writer.verify

    def observed_input(source, op):
        data = inspect(source, op)
        inputs[op][source.parents[2].name] = data
        return data

    def observed_commit(batch, *args, **kwargs):
        row = timings[batch.op]
        check(batch.store == stores[batch.op] and not row["end_us"])
        row["start_us"] = us()
        result = commit(batch, *args, **kwargs)
        row["end_us"] = us()
        row["skipped"] = int(result is None)
        return result

    def observed_verify(path, entries, op):
        timings[op]["verified"] += len(entries)
        return verify(path, entries, op)

    writer.inspect_input, writer.commit, writer.verify = (
        observed_input,
        observed_commit,
        observed_verify,
    )
    start = time.monotonic_ns()
    pod.publish(plan)
    elapsed = us()
    evidence = {}
    added = unique = submitted = 0
    for op, store in stores.items():
        row = timings[op]
        prior, base, history = previous[op]
        revision, after, versions = read(store)
        merged = {}
        for model, entries in inputs[op].items():
            check(model in MODELS)
            for key, files in entries.items():
                merged.setdefault(key, files)
        count = sum(map(len, inputs[op].values()))
        gain = len(merged.keys() - base.keys())
        check(after == merged | base and not os.path.lexists(store / ".publishing"))
        check((prior == REVISION if scenario == "add" else gain == 0))
        check(
            versions == (history + [revision] if gain else history)
            and (revision != prior) == bool(gain)
        )
        skip = bool(merged) and not gain and not old
        check(row["skipped"] == int(skip) and bool(row["end_us"]) == bool(merged))
        check(row["verified"] == (len(after) if merged and not skip else 0))
        row.update(
            submitted=count,
            unique=len(merged),
            added=gain,
            revision=int(revision[1:]),
            before=len(base),
            after=len(after),
        )
        emit(phase, op.name, row)
        evidence[op.name] = [digest(inputs[op]), digest(base), digest(after)]
        added += gain
        unique += len(merged)
        submitted += count
    check((added > 0) == (scenario == "add") and (unique == 0) == (scenario == "empty"))
    if scenario != "empty":
        check({model for cases in inputs.values() for model in cases} == set(MODELS))
    output.write_text(json.dumps(evidence, sort_keys=True))
    emit(
        phase,
        "total",
        dict(wall_us=elapsed, submitted=submitted, unique=unique, added=added, ok=1),
    )


def publish():
    with tempfile.TemporaryDirectory() as tmp:
        evidence = {}
        for phase in STEPS:
            output = Path(tmp) / phase
            print("Benchmark stage", phase, flush=True)
            subprocess.run(
                [sys.executable, "-IB", __file__, phase, str(output)], check=True
            )
            if "_" in phase:
                evidence[phase] = json.loads(output.read_bytes())
        for scenario in ("add", "same", "empty"):
            check(evidence["old_" + scenario] == evidence["new_" + scenario])
        for name, (incoming, _, result) in evidence["old_add"].items():
            check(evidence["old_same"][name] == [incoming, result, result])
        emit("done", "total", dict(ok=1))


if __name__ == "__main__":
    try:
        action = sys.argv[1]
        if action == "publish":
            publish()
        elif action == "report":
            report(Path(sys.argv[2]), sys.argv[3])
        elif action == "mounts":
            run(action)
        else:
            run(action, Path(sys.argv[2]))
    except Exception as error:
        raise SystemExit(
            f"Publisher comparison failed ({type(error).__name__})"
        ) from None

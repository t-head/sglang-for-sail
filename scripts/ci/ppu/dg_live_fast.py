# SPDX-License-Identifier: Apache-2.0
"""Run the real release recipe in a fresh Pod and verify it in a second Pod."""

from __future__ import annotations

import base64
import ctypes
import hashlib
import json
import math
import os
import re
import select
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import dg_live_validation as live
from dg_live_validation import ENV, ROOT, require


def warmup_duration(spans):
    end = total = 0.0
    for start, stop in sorted(spans):
        if stop is None:
            return None
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return round(total, 3) if spans else None


def measure(proc, marker):
    """Wall time of the union of rank-local compile locks, including waiters."""
    while proc.poll() is None and not (marker.exists() and marker.stat().st_size):
        time.sleep(0.1)
    if not marker.exists():
        return None, 0
    locks = Path(marker.read_text().strip()) / "locks"
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
    require(fd >= 0, "inotify unavailable")
    spans = {}
    event = struct.Struct("iIII")
    try:
        wd = libc.inotify_add_watch(fd, os.fsencode(locks), 0x20 | 0x08)
        require(wd >= 0, "compile lock monitor unavailable")
        while True:
            if not select.select([fd], [], [], 0.2)[0]:
                if proc.poll() is not None:
                    break
                continue
            when = time.monotonic()
            data = os.read(fd, 65536)
            pos = 0
            while pos < len(data):
                _, mask, _, length = event.unpack_from(data, pos)
                pos += event.size
                name = data[pos : pos + length].rstrip(b"\0")
                pos += length
                require(not mask & 0x4000, "lost timing events")
                if not name.endswith(b".lock"):
                    continue
                if mask & 0x20:
                    spans.setdefault(name, [when, None])
                if mask & 0x08 and name in spans:
                    spans[name][1] = when
    finally:
        os.close(fd)
    return warmup_duration(list(spans.values())), len(spans)


def serve(revision, build):
    output = Path("/dg-case-output")
    require(
        not any(output.iterdir()) and not any(Path("/recipe-jit").iterdir()),
        "dirty private cache",
    )
    raw = output / "artifacts"
    raw.mkdir(mode=0o700)
    # Observe the release script only in this Pod. No edits to the wheel,
    # the policy, the launcher arguments, or the pinned snapshot component.
    container = ROOT / "scripts/ci/ppu/recipe_container.sh"
    code = container.read_text()
    hook = "    deepgemm_worker_prepare\n"
    require(code.count(hook) == 1, "unexpected release entry point")
    if ENV.get("DG_COLLECT_PARTIAL") == "true":
        # Observe the private cache before the normal cleanup trap erases it.
        check = '    deepgemm_worker_run "$@"'
        require(code.count(check) == 1, "unrecognized launcher")
        code = code.replace(
            check,
            """    result=0
    deepgemm_worker_run "$@" || result=$?
    if (( result != 0 )); then
        python3 -IB - "$_deepgemm_component" "$DG_JIT_CACHE_DIR" "$seed_stage" "$artifact_dir" <<'PARTIAL'
import json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from recipe_deepgemm_cache import keys, snapshot, artifacts
cache, seed, artifacts_root=map(Path,sys.argv[2:])
added=keys(cache)-snapshot(seed)
complete=0
for k in added:
    try:
        artifacts(cache,k)
        complete+=1
    except (OSError,ValueError):
        pass
(artifacts_root/"partial.json").write_text(json.dumps([complete,len(added)-complete]))
PARTIAL
        exit "$result"
    fi""",
        )
        recipe = ROOT / "scripts/ci/ppu/recipe_runner.py"
        text = recipe.read_text()
        ready = '                timings["cold_start_s"] = round(time.monotonic() - start, 3)'
        require(text.count(ready) == 1, "unexpected readiness check")
        text = text.replace(
            ready,
            ready
            + '\n                Path("/dg-case-output/ready-seconds").write_text(str(timings["cold_start_s"]))',
        )
        if ENV["MODEL_KEY"] == "deepseek-v4-pro-810e-w4a8":
            old = "full_ready_timeout = 1800 if expected_nnodes > 1 else 1000"
            require(text.count(old) == 1, "unrecognized readiness limit")
            text = text.replace(old, "full_ready_timeout = 3600")
        recipe.write_text(text)
    container.write_text(
        code.replace(
            hook,
            """    TMPDIR=/recipe-jit deepgemm_worker_prepare
    [[ "$seed_mode" == shared_update ]]
    export PPU_CI_DEEPGEMM_HITS="$artifact_dir/dg-hits.json"
    mkdir -p "$DG_JIT_CACHE_DIR/locks"
    echo "$DG_JIT_CACHE_DIR" > "$artifact_dir/dg-private-path"
""",
        )
    )
    env = dict(
        ENV,
        PPU_CI_WORKER_ARTIFACT_DIR=str(raw),
        PPU_CI_DEEPGEMM_SEED_MODE="shared_update",
        DG_JIT_PRINT_COMPILER_COMMAND="1",
        TORCH_EXTENSIONS_DIR="/recipe-jit/torch",
        CUDA_CACHE_PATH="/recipe-jit/cuda",
        XDG_CACHE_HOME="/recipe-jit/xdg",
        SGLANG_CACHE_DIR="/recipe-jit/sglang",
    )
    start = time.monotonic()
    with subprocess.Popen(
        ["bash", "scripts/ci/ppu/run_recipe_pod.sh"], cwd=ROOT, env=env
    ) as proc:
        duration, groups = measure(proc, raw / "dg-private-path")
        rc = proc.wait()
    elapsed = round(time.monotonic() - start, 3)
    if rc:
        stage = raw / "worker-phase.txt"
        phase = (
            stage.read_text().strip().replace("_", "")
            if stage.is_file()
            else "bootstrap"
        )
        print(
            "DG_CASE_ERROR recipe", phase if phase.isalpha() else "unknown", flush=True
        )
        for log in [raw / "runtime.log", *(raw / "results").glob("sglang_serve_*.log")]:
            if log.is_file():
                errors = re.findall(
                    r"(?m)^([A-Za-z]+(?:Error|Exception)):",
                    log.read_text(errors="replace"),
                )
                for kind in sorted(set(errors))[:6]:
                    print("DG_CASE_ERROR service", kind, flush=True)
        if ENV.get("DG_COLLECT_PARTIAL") == "true":
            partial = raw / "partial.json"
            hits = raw / "dg-hits.json"
            ready_file = output / "ready-seconds"
            complete, incomplete = (
                json.loads(partial.read_text()) if partial.exists() else (None, None)
            )
            detail = dict(
                kind="partial",
                model=ENV["MODEL_KEY"],
                phase=json.loads(live.PLAN.read_text())["phase"],
                step=phase if phase.isalpha() else "unknown",
                board=ENV["PPU_CI_BOARD"],
                hits=len(set(json.loads(hits.read_text()))) if hits.exists() else None,
                compiled=complete,
                incomplete=incomplete,
                groups=groups,
                warmup_s=duration,
                cold_start_s=float(ready_file.read_text())
                if ready_file.is_file()
                else None,
                worker_s=elapsed,
                previous=revision,
                build=build.splitlines(),
            )
            send("partial", detail)
        raise SystemExit("Fast Sanity failed")
    (output / "metrics.json").write_text(
        json.dumps(
            dict(
                revision=revision,
                build=build,
                worker_s=elapsed,
                warmup_s=duration,
                groups=groups,
            )
        )
    )


def fingerprint(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def inspect(source, phase, build, prior, before, publishing):
    import deepgemm_snapshot as dg
    import publish_deepgemm_snapshot as writer

    require(
        source.resolve() == source
        and (not publishing or os.statvfs(source).f_flag & os.ST_RDONLY),
        "mutable inputs",
    )
    raw = dg.directory(source / "artifacts")
    results = dg.directory(raw / "results")
    stats = json.loads(dg.regular(source / "metrics.json").read_text())
    require(stats["revision"] == prior and stats["build"] == build, "stale inputs")
    summary = json.loads(dg.regular(results / "summary.json").read_text())
    require(
        summary["outcome"] == "pass"
        and summary["sse_verified"] is True
        and summary["parser_checked"] is True
        and summary["layer_override"] is None,
        "expected the full Fast Sanity probe",
    )
    config = summary["config_digest"]
    require(re.fullmatch("[0-9a-f]{64}", config), "invalid config")
    service = dg.regular(results / "sglang_serve_fast_full.log").read_bytes()
    runtime = dg.regular(raw / "runtime.log").read_text(errors="replace")
    hits = set(json.loads(dg.regular(raw / "dg-hits.json").read_text()))
    require(hits <= set(before), "unknown hit")
    require(
        re.findall(r"snapshot restored_keys=(\d+)", runtime) == [str(len(before))],
        "restore unavailable",
    )
    record = dict(
        phase=phase,
        build=build.splitlines(),
        previous=prior,
        restored=len(before),
        hits=len(hits),
        config=config,
        sse_verified=True,
        cold_start_s=summary["cold_start_s"],
        worker_s=stats["worker_s"],
        warmup_s=stats["warmup_s"],
        groups=stats["groups"],
        compiler_commands=service.count(b"Running NVCC command:"),
        warmup_logged=b"DeepGEMM warmup" in service,
    )
    for key in ("cold_start_s", "worker_s", "warmup_s", "groups"):
        v = record[key]
        require(
            (v is None and key == "warmup_s")
            or (type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 7200),
            "invalid measurement",
        )
    exported = raw / "deepgemm-cache-export"
    delta = {}
    if os.path.lexists(exported):
        require(
            dg.regular(dg.directory(exported) / "BUILD").read_text() == build,
            "wrong build",
        )
        size = 0
        for i, path in enumerate(exported.rglob("*")):
            st = path.lstat()
            size += st.st_size
            require(
                i < 4096
                and size < 1024**3
                and (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)),
                "unsafe export",
            )
        delta = writer.inspect_input(exported)
    require(
        re.findall(r"shared export_keys=(\d+)", runtime) == [str(len(delta))]
        and set(delta).isdisjoint(before),
        "invalid delta",
    )
    requested = hits | set(delta)
    sig = fingerprint(requested)
    record.update(compiled=len(delta), requested=len(requested), request_signature=sig)
    return record, delta, exported


def approval(plan, model, width):
    return dict(
        run=plan["run"],
        source=plan["env"]["PPU_CI_SOURCE_SHA"],
        digest=plan["digest"],
        board=plan["env"]["PPU_CI_BOARD"],
        model=model,
        width=str(width),
    )


def configure(plan, mounts, scratch):
    role = ENV["DG_MATRIX_ROLE"]
    if role == "cleanup":
        return
    phase = ENV["DG_PHASE"]
    require(phase in ("cold", "hot"), "unexpected phase")
    plan.update(phase=phase, role=role)
    board = ENV["PPU_CI_BOARD"]
    require(board in ("ZW-M890P", "OAM-810E"), "unknown board")
    cases = scratch / phase / board
    if role == "worker":
        model = ENV["MODEL_KEY"]
        require(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model), "bad model")
        work = cases / model
        mounts["compute_" + phase] = (
            f"{work}/compute:/dg-case-output:rw,{work}/jit:/recipe-jit:rw"
        )
        return
    require(
        phase == "cold" and role == "publisher" and ENV["DG_LANE"] in ("0", "1"),
        "unexpected role",
    )
    approved = {}
    for entry in json.loads(ENV["DG_MODELS"])["include"]:
        if entry.get("board", "ZW-M890P") != board:
            continue
        model = entry["model"]
        require(re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model), "invalid matrix entry")
        path = ROOT / "approvals" / (model + ".json")
        if not path.exists():
            continue
        require(
            json.loads(path.read_text()) == approval(plan, model, entry["ppu_count"]),
            "approval mismatch",
        )
        approved[model] = str(entry["ppu_count"])
    require(approved, "no successes to publish")
    plan.update(completed_worker=approved, lane=int(ENV["DG_LANE"]))
    root = Path(plan["root"])
    mounts["publish_cold"] = (
        f"{cases}:/dg-case-input:ro,{scratch}/publishers/{board}:/dg-publisher:rw,{root}/v1:{root}/v1:rw"
    )


def send(kind, record):
    raw = json.dumps(record, separators=(",", ":")).encode()
    print("DG_MATRIX", kind, base64.b64encode(raw).decode(), flush=True)


def accept(publishing):
    plan = json.loads(live.PLAN.read_text())
    phase = plan["phase"]
    if publishing:
        require(ENV["DG_PUBLISH_RESULT"] == "succeeded", "publisher failed")
        job = ENV["DG_PUBLISH_JOB"]
        kind = "audit"
    else:
        job = ENV["DG_COMPUTE_JOB"]
        kind = "case"
    require(re.fullmatch(r"[a-z0-9-]{1,100}", job), "invalid job")
    log = Path(json.loads(live.state_file().read_text())["logs"]) / job / "monitor.log"
    messages = set(
        re.findall(
            r"DG_MATRIX " + kind + r" ([A-Za-z0-9+/=]{20,12288})",
            log.read_text(errors="replace"),
        )
    )
    require(len(messages) == 1, "missing report")
    record = json.loads(base64.b64decode(messages.pop(), validate=True))
    record.update(board=ENV["PPU_CI_BOARD"], phase=phase, kind=kind)
    if publishing:
        require(record["lane"] == plan["lane"], "unexpected publisher lane")
        live.emit(record)
        require(record["ok"], "failed snapshot verification")
        return
    record.update(
        model=ENV["MODEL_KEY"],
        width=int(ENV["RECIPE_PPU_COUNT"]),
        cluster_seconds=ENV["DG_CLUSTER_SECONDS"],
        queue_seconds=ENV["DG_QUEUE_SECONDS"],
    )
    live.emit(record)
    if phase == "cold":
        out = ROOT / "approvals"
        out.mkdir(mode=0o700)
        (out / (ENV["MODEL_KEY"] + ".json")).write_text(
            json.dumps(approval(plan, ENV["MODEL_KEY"], ENV["RECIPE_PPU_COUNT"]))
        )


def sync(lane, tag, data, timeout=2400):
    # Only the two trusted publisher Pods have this private writable mount.
    root = live.PUBLISHER
    tmp = root / f".{tag}-{lane}"
    tmp.write_text(json.dumps(data))
    tmp.replace(root / f"{tag}-{lane}")
    peer = root / f"{tag}-{1 - lane}"
    deadline = time.monotonic() + timeout
    while not peer.exists():
        require(time.monotonic() < deadline, "peer barrier timed out")
        time.sleep(0.1)
    return json.loads(peer.read_text())


def pairs(deltas):
    # Pair cases with the largest overlap first to exercise concurrent duplicates.
    remaining = sorted(deltas)
    while remaining:
        if len(remaining) == 1:
            yield [remaining.pop()]
            return
        a, b = max(
            ((a, b) for a in remaining for b in remaining if a < b),
            key=lambda pair: len(deltas[pair[0]].keys() & deltas[pair[1]].keys()),
        )
        remaining.remove(a)
        remaining.remove(b)
        yield [a, b]


def snapshot(store):
    import deepgemm_snapshot as dg

    if not os.path.lexists(store / "current"):
        return None, {}
    current = dg.current(store)
    return current, dg.manifest(store, current)[1]


def publish_matrix(state, store, build, prior, before):
    import deepgemm_snapshot as dg
    import publish_deepgemm_snapshot as writer

    lane = state["lane"]
    deltas, exports = {}, {}
    for model in sorted(state["completed_worker"]):
        folder = dg.directory(live.INPUTS / model)
        record, delta, source = inspect(
            dg.directory(folder / "compute"), "cold", build, prior, before, True
        )
        if delta:
            deltas[model] = delta
            exports[model] = source
    proposals = {}
    for delta in deltas.values():
        for key, files in delta.items():
            proposals.setdefault(key, []).append(files)
    source_conflicts = sum(
        len({d["kernel.cu"] for d in records}) > 1 for records in proposals.values()
    )
    plan = list(pairs(deltas))
    digest = hashlib.sha256(
        json.dumps([before, deltas, plan], sort_keys=True).encode()
    ).hexdigest()
    # Compare boot IDs privately to distinguish two Pods from two nodes.
    node = Path("/proc/sys/kernel/random/boot_id")
    boot = hashlib.sha256(node.read_bytes()).hexdigest() if node.is_file() else None
    peer = sync(lane, "verified", [digest, boot])
    require(peer[0] == digest, "inconsistent publisher inputs")
    overlaps = 0
    rows = []
    with tempfile.TemporaryDirectory(dir=live.PUBLISHER) as directory:
        for i, wave in enumerate(plan):
            model = wave[lane] if lane < len(wave) else None
            work = Path(directory) / str(i)
            if model:
                dest = work / "deepgemm-cache-export"
                shutil.copytree(exports[model], dest, symlinks=True)
                require(writer.inspect_input(dest) == deltas[model], "staging changed")
            ready = time.time()
            peer_ready = sync(lane, f"ready-{i}", ready)
            time.sleep(max(0, max(ready, peer_ready) + 3 - time.time()))
            item = None
            if model:
                env = dict(
                    ENV,
                    MODEL_KEY=model,
                    RECIPE_PPU_COUNT=state["completed_worker"][model],
                    deepgemm_seed_publish=state["target"],
                )
                start = time.time()
                outcome = live.run_hook(
                    'deepgemm_finalize 0 "$1" ""',
                    env,
                    live.COMPONENT,
                    work,
                    capture=True,
                )
                end = time.time()
                match = re.findall(r"(?m)^v[0-9]{12}$", outcome.stdout)
                item = dict(
                    model=model,
                    start=round(start, 3),
                    end=round(end, 3),
                    revision=match[0] if len(match) == 1 else None,
                )
                rows.append(item)
            other = sync(lane, f"done-{i}", item)
            if (
                item
                and other
                and max(item["start"], other["start"]) < min(item["end"], other["end"])
            ):
                overlaps += 1
    revision, after = snapshot(store)
    if revision is not None:
        writer.verify(*dg.manifest(store, revision))
    lost = len((set(before) | set(proposals)) - set(after))
    overwritten = sum(after.get(k) != v for k, v in before.items())
    unknown = sum(after.get(k) not in v for k, v in proposals.items())
    extra = len(set(after) - set(before) - set(proposals))
    failures = sum(r["revision"] is None for r in rows)
    versions = store / "snapshots"
    retained = writer.revisions(versions) if versions.exists() else []
    ok = not (
        lost
        or overwritten
        or unknown
        or extra
        or failures
        or source_conflicts
        or (store / ".publishing").exists()
        or (versions / ".building").exists()
        or len(retained) > 3
    )
    send(
        "audit",
        dict(
            lane=lane,
            ok=ok,
            successes=len(state["completed_worker"]),
            previous=prior,
            revision=revision,
            before=len(before),
            after=len(after),
            new_keys=len(proposals),
            duplicate_keys=sum(len(v) > 1 for v in proposals.values()),
            redundant=sum(len(v) - 1 for v in proposals.values()),
            source_conflicts=source_conflicts,
            new_cases=len(deltas),
            overlaps=overlaps,
            different_nodes=bool(boot and peer[1] and peer[1] != boot),
            lost=lost,
            overwritten=overwritten,
            unknown=unknown,
            extra=extra,
            failures=failures,
            retained=retained,
            writes=rows,
        ),
    )


def run(phase, publishing):
    state = live.prepare_pod(phase, publishing)
    sys.path.insert(0, str(live.COMPONENT))
    import deepgemm_snapshot as dg
    import recipe_deepgemm_cache as cache

    build = cache.runtime_build()
    store = dg.namespace(Path(state["root"]), *build.splitlines(), ENV["PPU_CI_BOARD"])
    prior, before = snapshot(store)
    if publishing:
        publish_matrix(state, store, build, prior, before)
    else:
        require(not os.access(store, os.W_OK), "writable shared snapshot")
        serve(prior, build)
        record, _, _ = inspect(
            Path("/dg-case-output"), phase, build, prior, before, False
        )
        send("case", record)


def diagnose_failed():
    """Recover only non-sensitive counters from this matrix's unsuccessful recipes."""
    plan = json.loads(live.PLAN.read_text())
    base = Path(plan["root"]) / ".ci-runs" / "51491715826-1"
    require(
        base.resolve() == base and os.statvfs(base).f_flag & os.ST_RDONLY,
        "expected read-only evidence",
    )
    # A controller can time out after the recipe wrote a complete result.
    sys.path.insert(0, str(live.COMPONENT))
    import deepgemm_snapshot as dg
    import recipe_deepgemm_cache as cache

    build = cache.runtime_build()
    for name in (
        "deepseek-v4-flash-tp8",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
        "deepseek-v4.1-flash",
    ):
        folder = base / "hot" / "ZW-M890P" / name / "compute"
        require(folder.resolve() == folder, "invalid case path")
        flags = dict(
            model=name,
            phase="hot",
            directory=folder.is_dir(),
            metrics=(folder / "metrics.json").is_file(),
            runtime=(folder / "artifacts/runtime.log").is_file(),
        )
        if flags["metrics"]:
            store = dg.namespace(Path(plan["root"]), *build.splitlines(), "ZW-M890P")
            rev, before = snapshot(store)
            try:
                measured, _, _ = inspect(folder, "hot", build, rev, before, True)
                flags.update(measured)
            except (OSError, ValueError, KeyError, SystemExit):
                flags["verification_error"] = True
        send("detail", flags)
    for phase in ("cold", "hot"):
        for raw in (base / phase).glob("*/*/compute/artifacts"):
            model = raw.parent.parent.name
            require(
                raw.resolve() == raw and re.fullmatch("[a-z0-9.-]+", model),
                "invalid path",
            )
            if (raw.parent / "metrics.json").is_file():
                continue

            def read(name):
                path = raw / name
                if (
                    path.resolve() != path
                    or not path.is_file()
                    or path.stat().st_size > 512 * 1024**2
                ):
                    return ""
                return path.read_text(errors="replace")

            stage = read("worker-phase.txt").strip()
            runtime = read("runtime.log")
            server = read("results/sglang_serve_fast_full.log")
            if not runtime:
                continue
            hits = read("dg-hits.json")
            commands = [s for s in server.splitlines() if "Running NVCC command:" in s]
            keys = {
                k
                for s in commands
                for k in re.findall(r"kernel\.[\w.-]+\.([0-9a-f]{32})", s)
            }
            groups = re.findall(r"DeepGEMM warmup[^\r\n]*100%[^\r\n]*", server)
            flags = [
                "incomplete non-streaming response",
                "incomplete SSE response",
                "out of memory",
                "CUDA error",
                "AssertionError",
                "Readiness timeout",
                "not supported",
                "unimplemented",
                "NCCL error",
                "PCCL error",
                "illegal memory access",
                "device-side assert",
                "is not divisible",
                "not enough memory",
                "not implemented",
                "out of resources",
                "No space left",
                "timeout",
                "not compiled",
                "Unsupported",
                "Failed to compile",
                "invalid device function",
                "DeepGEMM warmup",
                "DeepGEMM JIT Compiling",
                "is not available",
                "no kernel image",
            ]
            combined = (runtime + "\n" + server).lower()
            frames = re.findall(
                r'File "[^"\n]*/([a-zA-Z_0-9]{1,65}\.py)", line (\d{1,6}), in ([\w]{1,55})',
                server,
            )
            # Keep line numbers only for checked-in framework code.
            matches = sorted(
                {
                    (name, line)
                    for name, line, _ in frames
                    if name
                    in (
                        "model_runner.py",
                        "scheduler.py",
                        "compile_utils.py",
                        "deepseek_v4.py",
                        "deepseek_v2.py",
                        "attention_backend.py",
                        "server_args.py",
                        "quantization.py",
                        "deep_gemm.py",
                        "moe_runner.py",
                        "worker.py",
                        "cuda_graph_runner.py",
                    )
                }
            )
            record = dict(
                phase=phase,
                model=model,
                step=stage if re.fullmatch("[a-z_]+", stage) else "unknown",
                hits=len(set(json.loads(hits))) if hits else None,
                commands=len(commands),
                key_ids=len(keys),
                complete_warmups=len(groups),
                flags=[f for f in flags if f.lower() in combined],
                frames=matches[-12:],
            )
            send("detail", record)


def details():
    job = ENV["DG_COMPUTE_JOB"]
    require(re.fullmatch("[a-z0-9-]+", job), "job name")
    log = Path(json.loads(live.state_file().read_text())["logs"]) / job / "monitor.log"
    for message in sorted(
        set(
            re.findall(
                r"DG_MATRIX detail ([A-Za-z0-9+/=]{20,4096})",
                log.read_text(errors="replace"),
            )
        )
    ):
        live.emit(json.loads(base64.b64decode(message, validate=True)))

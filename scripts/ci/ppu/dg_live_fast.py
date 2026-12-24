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


def verify(state, phase, build, store, prior, before):
    import deepgemm_snapshot as dg
    import publish_deepgemm_snapshot as writer

    source = live.INPUTS
    require(
        source.resolve() == source and os.statvfs(source).f_flag & os.ST_RDONLY,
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
        cluster_seconds=state["completed_worker"]["DG_CLUSTER_SECONDS"],
        queue_seconds=state["completed_worker"]["DG_QUEUE_SECONDS"],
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
    if phase == "hot":
        require(
            state["config"] == config
            and state["revision"] == prior
            and state["build"] == build,
            "run mismatch",
        )
        record.update(
            same_request_set=sig == state["signature"],
            first_compiled_hits=len(
                {k.rsplit(".", 1)[1] for k in hits} & set(state["first_added"])
            ),
        )
    start = time.monotonic()
    if phase == "cold" and delta:
        with tempfile.TemporaryDirectory(dir=live.PUBLISHER) as tmp:
            staged = Path(tmp) / exported.name
            shutil.copytree(exported, staged, symlinks=True)
            require(writer.inspect_input(staged) == delta, "staged inputs changed")
            live.run_hook(
                'deepgemm_finalize 0 "$1" ""',
                dict(ENV, deepgemm_seed_publish=state["target"]),
                live.COMPONENT,
                Path(tmp),
            )
    revision = dg.current(store)
    current, after = dg.manifest(store, revision)
    writer.verify(current, after)
    expected = dict(before)
    if phase == "cold":
        expected.update(delta)
    require(
        after == expected and (revision != prior) == (phase == "cold" and bool(delta)),
        "unexpected snapshot",
    )
    record.update(
        revision=revision,
        added=len(after) - len(before),
        after=len(after),
        finalization_s=round(time.monotonic() - start, 3),
    )
    continuation = dict(
        revision=revision,
        config=config,
        build=build,
        signature=sig,
        first_added=sorted(k.rsplit(".", 1)[1] for k in delta),
    )
    payload = base64.b64encode(
        json.dumps(
            dict(report=record, continuation=continuation), separators=(",", ":")
        ).encode()
    ).decode()
    print("DG_RECEIPT", phase, payload, flush=True)


def run(phase, publishing):
    state = live.prepare_pod(phase, publishing)
    sys.path.insert(0, str(live.COMPONENT))
    import deepgemm_snapshot as dg
    import recipe_deepgemm_cache as cache

    build = cache.runtime_build()
    store = dg.namespace(Path(state["root"]), *build.splitlines(), ENV["PPU_CI_BOARD"])
    prior = dg.current(store) if os.path.lexists(store / "current") else None
    before = dg.manifest(store, prior)[1] if prior else {}
    if publishing:
        verify(state, phase, build, store, prior, before)
    else:
        require(not os.access(store, os.W_OK), "writable shared snapshot")
        serve(prior, build)

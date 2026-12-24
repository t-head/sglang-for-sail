# SPDX-License-Identifier: Apache-2.0
"""Temporary release-scoped live cache check. Never reset the store."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
ENV = os.environ
A, B, C = [128, 512], [257, 512], [321, 512]
D, E, F = [128, 1024], [128, 1536], [128, 2048]
SHAPES = dict(
    cold=[A, B],
    delta=[A, C],
    hot=[A, C],
    left=[A, D, E],
    right=[B, D, F],
    verify=[A, B, C, D, E, F],
)
ROUNDS = dict(
    cold=["cold"],
    delta=["delta"],
    hot=["hot"],
    parallel=["left", "right"],
    verify=["verify"],
)
CLEAN_BASE = Path("/dg-ci-runs")
PUBLISHER = Path("/dg-publisher")
INPUTS = Path("/dg-case-input")
APPROVED_ROOT = "cfbe6022e4898580f6d25b895c947706b9c55a4b9b6d2b498130d2daf792fd8f"
COMPONENT = ROOT / ".dg-component"
PLAN = ROOT / ".dg-pod-plan.json"
RUNTIME = ROOT / ".ppu-deepgemm-runtime"


def require(condition, reason):
    if not condition:
        raise SystemExit(reason)


def state_file():
    return Path(ENV["RUNNER_TEMP"]) / (
        "dg-live-" + ENV["GITHUB_RUN_ID"] + "-" + ENV["GITHUB_RUN_ATTEMPT"] + ".json"
    )


def run_hook(code, env, *args, capture=False):
    return subprocess.run(
        [
            "bash",
            "-euc",
            'exec 3>&1; source "$1/runner.sh"; shift; ' + code,
            "hook",
            *args,
        ],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        check=True,
    )


def prepare():
    import recipe_cluster_config as config
    import recipe_image

    def head(repo):
        return subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()

    infra = ROOT / ".ppu-infra"
    checkout = ROOT / ".live-component"
    require(
        head(ROOT) == ENV["PPU_CI_SOURCE_SHA"] == ENV["PPU_CI_DEEPGEMM_PROTECTED_SHA"],
        "unapproved source",
    )
    require(
        head(infra) == config.BACKEND_SHA and head(checkout) == ENV["DG_COMPONENT_SHA"],
        "checkout changed",
    )
    root = Path(ENV["PPU_CI_DEEPGEMM_SNAPSHOT_ROOT"])
    require(
        root.is_absolute()
        and root.resolve() == root
        and root.parts[-2:] == ("operator_cache", "deepgemm"),
        "wrong root",
    )
    require(
        hashlib.sha256(os.fsencode(root)).hexdigest() == APPROVED_ROOT
        and ENV["GITHUB_EVENT_NAME"] == "workflow_dispatch",
        "unexpected destination or event",
    )
    print("CPU sees store:", root.is_dir(), "using a dedicated publisher", flush=True)
    config_dir = config.staging_root(infra) / config.CONFIG_NAME
    settings = config.load_settings(config_dir, ENV["PPU_CI_K8S_CONFIG_SHA256"])
    cfg = {**ENV, **settings}
    resolved = recipe_image.resolve_target(cfg)
    digest = resolved["expected_digest"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest), "unpinned runtime")
    runner = Path(ENV["RUNNER_TEMP"])
    component = COMPONENT
    shutil.copytree(checkout / "scripts/ci/ppu/deepgemm", component)
    shutil.move(str(checkout), str(runner / "dg-checkout"))
    shutil.move(str(infra), str(runner / "dg-infra"))
    logs = tempfile.mkdtemp(prefix="dg-live-", dir=runner)
    run = ENV["GITHUB_RUN_ID"] + "-" + ENV["GITHUB_RUN_ATTEMPT"]
    require(re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", run), "invalid run ID")
    scratch = root / ".ci-runs" / run
    state_file().write_text(json.dumps(dict(logs=logs)))
    plan = dict(
        run=run,
        digest=digest,
        root=str(root),
        phase="cold",
        env={
            k: ENV[k]
            for k in (
                "GITHUB_EVENT_NAME",
                "PPU_CI_BOARD",
                "TIER",
                "MODEL_KEY",
                "RECIPE_NNODES",
                "PPU_CI_SOURCE_SHA",
                "PPU_CI_DEEPGEMM_PROTECTED_SHA",
            )
        },
    )
    fast = ENV["TIER"] == "fast_sanity"
    plan["phases"] = ["cold", "hot"] if fast else list(ROUNDS)
    if fast:
        plan["env"].update(
            PPU_CI_HF_CACHE_ROOT=cfg["PPU_CI_HF_CACHE_ROOT"],
            PPU_CI_RECIPE_IMAGE_KEY=resolved["image_key"],
            RECIPE_PPU_COUNT=ENV.get("RECIPE_PPU_COUNT", "8"),
            PPU_CI_SKIP_WHEEL_INSTALL="false",
        )
        if ENV.get("DG_COLLECT_PARTIAL") == "true":
            plan["env"]["DG_COLLECT_PARTIAL"] = "true"
        spec = config.PINNED_MODEL_REVISION_SPECS.get(ENV["MODEL_KEY"])
        if spec is not None:
            key, repo = spec
            require(re.fullmatch(r"[0-9a-f]{40}", cfg[key]), "invalid model pin")
            plan["env"].update(
                PPU_CI_HF_MODEL_REVISION=cfg[key], PPU_CI_HF_MODEL_REVISION_REPO=repo
            )
    mounts = {
        "image": resolved["pull_ref"],
        "logs": logs,
        "cleanup": f"{scratch.parent}:/dg-ci-runs:rw",
    }
    for phase in plan["phases"]:
        work = scratch / phase
        mounts["compute_" + phase] = f"{work}/compute:/dg-case-output:rw"
        if fast:
            mounts["compute_" + phase] += f",{work}/jit:/recipe-jit:rw"
        publisher = (
            f"{work}/compute:/dg-case-input:ro,{work}/publisher:/dg-publisher:rw"
        )
        if phase in ("cold", "delta", "parallel"):
            publisher += f",{root}/v1:{root}/v1:rw"
        mounts["publish_" + phase] = publisher
    if fast and ENV.get("DG_MATRIX_ROLE"):
        import dg_live_fast

        dg_live_fast.configure(plan, mounts, scratch)
    PLAN.write_text(json.dumps(plan))
    with open(ENV["GITHUB_OUTPUT"], "a") as outputs:
        for k, v in mounts.items():
            print("::add-mask::" + v, flush=True)
            print(k + "=" + v, file=outputs)
    print("Protected source, pinned component and runtime checked", digest, flush=True)
    print("Approved release", ENV["PPU_CI_SOURCE_SHA"], flush=True)


def prepare_pod(phase, publishing):
    plan = json.loads(PLAN.read_text())
    require(phase == plan["phase"] and phase in ROUNDS, "unexpected phase")
    require(bool(plan.get("completed_worker")) == publishing, "unexpected pod role")
    root = Path(plan["root"])
    require(root.is_dir() and root.resolve() == root, "store not mounted")
    needs_write = publishing and phase in ("cold", "delta", "parallel")
    persistent = root / "v1"
    require(
        os.statvfs(root).f_flag & os.ST_RDONLY
        and not os.access(root, os.W_OK)
        and os.access(root, os.R_OK | os.X_OK),
        "root must be read-only",
    )
    if persistent.exists():
        require(
            persistent.resolve() == persistent
            and persistent.is_dir()
            and bool(os.statvfs(persistent).f_flag & os.ST_RDONLY) != needs_write
            and os.access(persistent, os.W_OK) == needs_write,
            "incorrect cache mount mode",
        )
    require(os.statvfs(root.parent).f_flag & os.ST_RDONLY, "writable parent")
    if needs_write:
        with tempfile.TemporaryDirectory(
            prefix=".dg-check-", dir=persistent
        ) as scratch:
            test = Path(scratch)
            (test / "a").write_bytes(b"probe")
            os.link(test / "a", test / "b")
            (test / "pointer").symlink_to("b")
            (test / "pointer").replace(test / "current")
            require(
                (test / "current").read_bytes() == b"probe", "publication probe failed"
            )
    # These values come only from the approved workflow, never from a worker.
    ENV.update(plan["env"])
    ENV.update(
        GITHUB_WORKSPACE=str(ROOT),
        EXPECTED_IMAGE_DIGEST=plan["digest"],
        PPU_CI_DEEPGEMM_SNAPSHOT_ROOT=plan["root"],
        PPU_CI_LIGHT_PERF_CASE_IDS=" ".join(ROUNDS[phase]),
        RECIPE_PPU_COUNT=plan["env"].get("RECIPE_PPU_COUNT", "1"),
    )
    marker = ROOT / ".dg-approved"
    command = """
    export deepgemm_seed_publish="" PPU_CI_DEEPGEMM_SEED_MODE=""
    deepgemm_prepare "$TIER" "$1"
    if [[ "$TIER" == fast_sanity ]]; then
        [[ "$PPU_CI_DEEPGEMM_SEED_MODE" == shared_update ]]
    else
        [[ "$PPU_CI_DEEPGEMM_SEED_MODE" == per_case ]]
    fi
    [[ "$deepgemm_seed_publish" == shared:* ]]
    printf '%s' "$deepgemm_seed_publish" > "$2"
    """
    run_hook(command, ENV, COMPONENT, ROOT, marker)
    return dict(plan, target=marker.read_text(), component=str(COMPONENT))


def worker(phase):
    prepare_pod(phase, False)
    output = Path("/dg-case-output")
    require(
        output.is_dir() and not any(output.iterdir()), "expected empty case scratch"
    )
    root = Path((ROOT / ".ppu-deepgemm-seed/ROOT").read_text().strip())
    with os.scandir(root) as entries:
        next(entries, None)
    (output / "storage-read-only").touch()
    sys.path.insert(0, str(RUNTIME))
    import deepgemm_snapshot as dg
    import recipe_deepgemm_cache as cache

    build = cache.runtime_build()
    store = dg.namespace(root, *build.splitlines(), "ZW-M890P")
    require(not os.access(store, os.W_OK), "worker can write the selected namespace")
    baseline = dg.current(store) if os.path.lexists(store / "current") else None
    count = len(dg.manifest(store, baseline)[1]) if baseline else 0
    (output / "baseline.json").write_text(
        json.dumps(
            dict(
                build=build,
                count=count,
                revision=baseline,
                uid=os.geteuid(),
                gid=os.getegid(),
            )
        )
    )
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(dir=output) as temp:
        jobs = {}
        start = time.monotonic()
        for i, case in enumerate(ROUNDS[phase]):
            home = Path(temp) / case
            home.mkdir()
            jit = output / case / "jit"
            jit.mkdir(parents=True)
            (output / case / "export").mkdir()
            env = dict(
                ENV,
                HOME=str(home),
                TMPDIR=str(jit),
                CUDA_CACHE_PATH=str(home / "cuda"),
                TORCH_EXTENSIONS_DIR=str(home / "torch"),
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
                SGLANG_CACHE_DIR=str(home / "sg"),
                TRITON_CACHE_DIR=str(home / "triton"),
                XDG_CACHE_HOME=str(home / "cache"),
                PPU_CI_BOARD="ZW-M890P",
                PPU_CI_RECIPE_SOURCE_DIR=str(ROOT),
                PPU_CI_ARTIFACT_DIR=str(output / case / "export"),
                SGLANG_ENABLE_JIT_DEEPGEMM="1",
                SGLANG_JIT_DEEPGEMM_PRECOMPILE="0",
                DG_JIT_PRINT_COMPILER_COMMAND="1",
                DG_JIT_PRINT_LOAD_TIME="1",
            )
            for k in ("HGGC_WARM_UP", "SAIL_DEEPGEMM_LUT_PATH", "PYTHONPATH"):
                env.pop(k, None)
            with (output / (case + ".log")).open("w") as log:
                jobs[case] = subprocess.Popen(
                    [
                        "bash",
                        str(RUNTIME / "worker.sh"),
                        case,
                        "python3",
                        "-IB",
                        str(HERE / "dg_live_gemm.py"),
                        case,
                        str(i),
                        str(output),
                        json.dumps(SHAPES[case]),
                    ],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        results = {k: p.wait() for k, p in jobs.items()}
        for case, rc in results.items():
            if rc:
                log = (output / (case + ".log")).read_text(errors="replace")
                errors = re.findall(r"^([A-Za-z]{1,40}(?:Error|Exception)):", log, re.M)
                print(
                    "DG_CASE_ERROR",
                    case,
                    errors[-1] if errors else "unknown",
                    flush=True,
                )
            shutil.rmtree(output / case / "jit")
        require(all(v == 0 for v in results.values()), "case failure")
        (output / "wall").write_text(str(time.monotonic() - start))


def emit(record):
    line = json.dumps(record, sort_keys=True)
    print("DG_RESULT", line, flush=True)
    if "GITHUB_STEP_SUMMARY" in ENV:
        with open(ENV["GITHUB_STEP_SUMMARY"], "a") as md:
            print("\n```json\n" + line + "\n```", file=md)


def finalize_one(state, output, case):
    command = """
    until [[ -e "$1/release-writers" ]]; do sleep 0.01; done
    deepgemm_finalize 0 "$1" ""
    """
    env = dict(
        ENV,
        EXPECTED_IMAGE_DIGEST=state["digest"],
        PPU_CI_DEEPGEMM_SNAPSHOT_ROOT=state["root"],
        PPU_CI_LIGHT_PERF_CASE_IDS=case,
        deepgemm_seed_publish=state["target"],
        RECIPE_PPU_COUNT="1",
    )
    return subprocess.Popen(
        [
            "bash",
            "-euc",
            'exec 3>&1; source "$1/runner.sh"; shift; touch "$1/ready-$PPU_CI_LIGHT_PERF_CASE_IDS"; '
            + command,
            "publish",
            state["component"],
            str(output),
        ],
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )


def finish(state, phase):
    sys.path.insert(0, state["component"])
    import deepgemm_snapshot as dg
    import publish_deepgemm_snapshot as writer

    started = time.monotonic()
    output = Path(state["raw"]) / phase
    cases = ROUNDS[phase]
    require(
        ENV["DG_CLUSTER_OUTCOME"] == "success"
        and ENV["DG_CLUSTER_RESULT"] == "succeeded",
        "worker failed",
    )
    require((output / "storage-read-only").is_file(), "no worker access evidence")
    print("PPU cache mount read-only and listable", flush=True)
    require(state["target"], "no authorized target")
    base = json.loads((output / "baseline.json").read_text())
    store = dg.namespace(
        Path(state["root"]), *base["build"].splitlines(), ENV["PPU_CI_BOARD"]
    )
    prior = dg.current(store) if os.path.lexists(store / "current") else None
    require(prior == base["revision"], "concurrent baseline change")
    before = dg.manifest(store, prior)[1] if prior else {}
    require(base["count"] == len(before), "inconsistent mounts")
    if phase != "cold":
        require(
            base["build"] == state["build"] and prior == state["revision"],
            "build or head changed",
        )
    record = dict(
        phase=phase,
        worker_uid=base["uid"],
        worker_gid=base["gid"],
        build=base["build"].splitlines(),
        previous=prior,
        before=len(before),
        cases={},
        worker_seconds=float((output / "wall").read_text()),
        cluster_seconds=ENV["DG_CLUSTER_SECONDS"],
        queue_seconds=ENV["DG_QUEUE_SECONDS"],
    )
    expected = state.get("keys", {})
    delta = {}
    for case in cases:
        data = json.loads((output / (case + ".json")).read_text())
        require(
            data["build"] == base["build"] and data["restored"] == len(before),
            "different worker baseline",
        )
        rows = data["rows"]
        require([r["shape"] for r in rows] == SHAPES[case], "unexpected workload")
        observed = set()
        for row in rows:
            key = row["key"]
            shape = str(row["shape"])
            require(
                dg.KEY.fullmatch(key)
                and row["error"] == 0
                and row["hit"] == (key in before),
                "invalid case evidence",
            )
            require(
                expected.setdefault(shape, key) == key and key not in observed,
                "shape/key mismatch",
            )
            observed.add(key)
        missing = observed - before.keys()
        commands = (
            (output / (case + ".log")).read_bytes().count(b"Running NVCC command:")
        )
        require(commands == len(missing), "compiler count disagrees with observed keys")
        incoming = output / "deepgemm-cache-export" / case
        if missing:
            require(
                dg.regular(incoming / "BUILD").read_text() == base["build"],
                "wrong export build",
            )
            files = writer.inspect_input(incoming)
            require(set(files) == missing, "export differs from observed compilation")
            for key, entry in files.items():
                require(
                    delta.setdefault(key, entry)["kernel.cu"] == entry["kernel.cu"],
                    "inconsistent shared source",
                )
        else:
            require(not os.path.lexists(incoming), "unexpected delta")
        record["cases"][case] = dict(
            hits=len(observed) - len(missing),
            compiled=commands,
            exported=len(missing),
            gemm_seconds=sum(r["seconds"] for r in rows),
            keys=[r["key"].split(".")[-1] for r in rows],
        )
    require(
        len(set(expected.values())) == len(expected), "different shapes reused a key"
    )
    if len(delta) != dict(cold=2, delta=1, hot=0, parallel=3, verify=0)[phase]:
        emit(record)
        raise SystemExit(
            "Unexpected cache coverage. No entries removed or published for this phase."
        )
    (output / "public-candidate.json").write_text(
        json.dumps({"case_status": dict.fromkeys(cases, True)})
    )
    jobs = [finalize_one(state, output, case) for case in cases]
    deadline = time.monotonic() + 15
    try:
        while not all((output / ("ready-" + c)).is_file() for c in cases):
            require(
                time.monotonic() < deadline and all(j.poll() is None for j in jobs),
                "publisher startup failed",
            )
            time.sleep(0.02)
        release = time.monotonic()
        (output / "release-writers").touch()
        logs = [job.communicate(timeout=130)[0] for job in jobs]
        record["publish_seconds"] = time.monotonic() - release
        require(
            all(
                j.returncode == 0 and "publication unavailable" not in log
                for j, log in zip(jobs, logs)
            ),
            "publication failed",
        )
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()
    revision = dg.current(store)
    current, after = dg.manifest(store, revision)
    writer.verify(current, after)
    require(set(after) == set(before) | set(delta), "lost or unexpected keys")
    require(all(after[k] == v for k, v in before.items()), "replaced an existing key")
    require(
        all(after[k]["kernel.cu"] == v["kernel.cu"] for k, v in delta.items()),
        "incorrect published source",
    )
    require((revision != prior) == bool(delta), "unexpected revision")
    record.update(
        revision=revision,
        after=len(after),
        added=len(delta),
        finalization_seconds=time.monotonic() - started,
    )
    state.update(revision=revision, keys=expected, build=base["build"])
    return record


def seal():
    # Called by the CPU runner only after Cluster Run has stopped the worker.
    phase = ENV["DG_PHASE"]
    plan = json.loads(PLAN.read_text())
    require(phase == plan["phase"] and not plan.get("completed_worker"), "stale phase")
    require(
        ENV["DG_CLUSTER_OUTCOME"] == "success"
        and ENV["DG_CLUSTER_RESULT"] == "succeeded",
        "worker failed. No publication.",
    )
    plan["completed_worker"] = {
        k: ENV[k]
        for k in (
            "DG_CLUSTER_OUTCOME",
            "DG_CLUSTER_RESULT",
            "DG_CLUSTER_SECONDS",
            "DG_QUEUE_SECONDS",
        )
    }
    PLAN.write_text(json.dumps(plan))
    print("Read-only worker passed. Ready for independent validation.", flush=True)


def publish(phase):
    # This pod never imports the framework or executes worker-supplied code.
    # The untrusted file tree is mounted read-only and checked before copying.
    state = prepare_pod(phase, True)
    ENV.update(state["completed_worker"])
    sys.path.insert(0, str(COMPONENT))
    import recipe_deepgemm_cache as cache

    source = INPUTS
    require(
        source.resolve() == source
        and source.is_dir()
        and os.statvfs(source).f_flag & os.ST_RDONLY,
        "expected immutable input",
    )
    total = 0
    for num, path in enumerate(source.rglob("*")):
        info = path.lstat()
        total += info.st_size
        require(
            num < 200
            and total < 1024**3
            and (stat.S_ISREG(info.st_mode) or stat.S_ISDIR(info.st_mode)),
            "invalid worker output",
        )
    require(
        json.loads((source / "baseline.json").read_text())["build"]
        == cache.runtime_build(),
        "publisher build mismatch",
    )
    with tempfile.TemporaryDirectory(dir=PUBLISHER) as work:
        state["raw"] = str(Path(work).resolve())
        dest = Path(work) / phase
        shutil.copytree(source, dest, symlinks=True)
        for case in ROUNDS[phase]:
            incoming = dest / case / "export/deepgemm-cache-export" / case
            if incoming.exists():
                target = dest / "deepgemm-cache-export"
                target.mkdir(exist_ok=True)
                incoming.rename(target / case)
        record = finish(state, phase)
        record.update(
            publisher_uid=os.geteuid(),
            publisher_gid=os.getegid(),
            snapshot_uid=(
                Path(state["root"])
                / "v1"
                / state["build"].splitlines()[0]
                / state["build"].splitlines()[1]
                / ENV["PPU_CI_BOARD"]
                / "current"
                / "manifest.json"
            )
            .stat()
            .st_uid,
        )
        result = dict(
            report=record,
            continuation={k: state[k] for k in ("revision", "keys", "build")},
        )
        payload = base64.b64encode(
            json.dumps(result, separators=(",", ":")).encode()
        ).decode()
        print("DG_RECEIPT", phase, payload, flush=True)


def accept():
    phase = ENV["DG_PHASE"]
    plan = json.loads(PLAN.read_text())
    require(
        phase == plan["phase"] and plan.get("completed_worker"),
        "missing worker confirmation",
    )
    require(ENV["DG_PUBLISH_RESULT"] == "succeeded", "publisher failed")
    job = ENV["DG_PUBLISH_JOB"]
    require(re.fullmatch(r"[a-z0-9-]{1,100}", job), "bad job name")
    logs = Path(json.loads(state_file().read_text())["logs"])
    log = logs / job / "monitor.log"
    receipts = set(
        re.findall(
            r"DG_RECEIPT " + phase + r" ([A-Za-z0-9+/=]{20,12288})",
            log.read_text(errors="replace"),
        )
    )
    require(len(receipts) == 1, "publication receipt unavailable")
    result = json.loads(base64.b64decode(receipts.pop(), validate=True))
    record = result["report"]
    require(
        record["phase"] == phase
        and record["revision"] == result["continuation"]["revision"],
        "bad receipt",
    )
    record.update(
        publisher_cluster_seconds=ENV["DG_PUBLISH_SECONDS"],
        publisher_queue_seconds=ENV["DG_PUBLISH_QUEUE"],
    )
    plan.update(result["continuation"])
    plan.pop("completed_worker")
    phases = plan.get("phases", list(ROUNDS)) + ["done"]
    plan["phase"] = phases[phases.index(phase) + 1]
    PLAN.write_text(json.dumps(plan))
    emit(record)


def main():
    os.umask(0o077)
    operation = sys.argv[1]
    if operation == "prepare":
        prepare()
    elif operation in ("serve", "verify-fast"):
        import dg_live_fast

        dg_live_fast.run(sys.argv[2], operation == "verify-fast")
    elif operation in ("matrix-seal", "matrix-accept"):
        import dg_live_fast

        if operation == "matrix-seal":
            seal()
        dg_live_fast.accept(operation == "matrix-accept")
    elif operation in ("failed-observations", "failed-details"):
        import dg_live_fast

        if operation == "failed-observations":
            dg_live_fast.diagnose_failed()
        else:
            dg_live_fast.details()
    elif operation == "worker":
        worker(sys.argv[2])
    elif operation == "seal":
        seal()
    elif operation == "publish":
        publish(sys.argv[2])
    elif operation == "accept":
        accept()
    elif operation == "diagnose":
        logs = Path(ENV["DG_LOGS"])
        for path in logs.glob("*/monitor.log"):
            for payload in set(
                re.findall(
                    r"DG_MATRIX partial ([A-Za-z0-9+/=]{20,4096})",
                    path.read_text(errors="replace"),
                )
            ):
                emit(json.loads(base64.b64decode(payload, validate=True)))
            for role, line, kind in re.findall(
                r"DG_FAILURE (worker|publish) ([0-9]{1,4}) ([A-Za-z]{1,40})",
                path.read_text(errors="replace"),
            ):
                print("DG_FAILURE", role, line, kind)
            for case, kind in re.findall(
                r"DG_CASE_ERROR ([a-z]{1,10}) ([A-Za-z]{1,50})",
                path.read_text(errors="replace"),
            ):
                print("DG_CASE_ERROR", case, kind)
    elif operation == "clean":
        plan = json.loads(PLAN.read_text())
        run = plan["run"]
        require(re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*", run), "invalid run")
        base = CLEAN_BASE
        target = base / run
        require(
            base.resolve() == base
            and target.resolve() == target
            and not target.is_symlink(),
            "invalid private directory",
        )
        if target.exists():
            shutil.rmtree(target)
        require(not os.path.lexists(target), "cleanup failed")
        print("Deleted this run's private cache", run, flush=True)


if __name__ == "__main__":
    try:
        main()
    except (Exception, SystemExit) as error:
        if len(sys.argv) > 1 and sys.argv[1] in (
            "worker",
            "publish",
            "serve",
            "verify-fast",
        ):
            frames = traceback.extract_tb(error.__traceback__)
            line = next(
                (
                    f.lineno
                    for f in reversed(frames)
                    if f.filename == __file__ or f.filename.endswith("/dg_live_fast.py")
                ),
                0,
            )
            role = "worker" if sys.argv[1] in ("worker", "serve") else "publish"
            print("DG_FAILURE", role, line, type(error).__name__, flush=True)
            raise
        if isinstance(error, SystemExit):
            raise
        raise SystemExit(
            "Validation failed at line %s (%s)"
            % (error.__traceback__.tb_next.tb_lineno, type(error).__name__)
        ) from None

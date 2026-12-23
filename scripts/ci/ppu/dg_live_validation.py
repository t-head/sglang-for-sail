# SPDX-License-Identifier: Apache-2.0
"""Temporary release-scoped live cache check. Never reset the store."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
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
HANDOFF = ROOT / ".dg-private-worker"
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
    print(
        "CPU storage check",
        "directory",
        root.is_dir(),
        "read",
        os.access(root, os.R_OK),
        "write",
        os.access(root, os.W_OK),
        "traverse",
        os.access(root, os.X_OK),
        flush=True,
    )
    ready = root.is_dir() and os.access(root, os.R_OK | os.W_OK | os.X_OK)
    if ready:
        with tempfile.TemporaryDirectory(prefix=".dg-check-", dir=root) as scratch:
            test = Path(scratch)
            (test / "a").write_bytes(b"probe")
            os.link(test / "a", test / "b")
            (test / "pointer").symlink_to("b")
            (test / "pointer").replace(test / "current")
            require(
                (test / "current").read_bytes() == b"probe",
                "CPU publication check failed",
            )
        print("CPU access, hard link and pointer switch passed")
    else:
        print("CPU cannot read/write snapshot root. Only check the worker mount.")
    config_dir = config.staging_root(infra) / config.CONFIG_NAME
    settings = config.load_settings(config_dir, ENV["PPU_CI_K8S_CONFIG_SHA256"])
    cfg = {**ENV, **settings}
    resolved = recipe_image.resolve_target(cfg)
    digest = resolved["expected_digest"]
    require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest), "unpinned runtime")
    private = config_dir / "output/retained"
    require(
        private.is_dir()
        and not private.is_symlink()
        and private.stat().st_uid == os.geteuid()
        and private.stat().st_mode & 0o077 == 0,
        "unexpected private scratch",
    )
    runner = Path(ENV["RUNNER_TEMP"])
    component = runner / "snapshot-component"
    shutil.copytree(checkout / "scripts/ci/ppu/deepgemm", component)
    shutil.move(str(checkout), str(runner / "dg-checkout"))
    shutil.move(str(infra), str(runner / "dg-infra"))
    logs = tempfile.mkdtemp(prefix="dg-live-", dir=runner)
    env = dict(
        ENV,
        EXPECTED_IMAGE_DIGEST=digest,
        PPU_CI_LIGHT_PERF_CASE_IDS=" ".join(SHAPES),
        RECIPE_PPU_COUNT="1",
    )
    command = """
    export deepgemm_seed_publish="" PPU_CI_DEEPGEMM_SEED_MODE=""
    deepgemm_prepare light_perf "$1"
    [[ "$PPU_CI_DEEPGEMM_SEED_MODE" == per_case && "$deepgemm_seed_publish" == shared:* ]]
    printf '%s' "$deepgemm_seed_publish" > "$2"
    """
    marker = runner / "dg-approval"
    if ready:
        run_hook(command, env, component, private, marker)
    else:
        (ROOT / ".dg-check-access").write_text(str(root))
    raw = Path(
        tempfile.mkdtemp(prefix="dg-live-" + ENV["GITHUB_RUN_ID"] + "-", dir=private)
    )
    state_file().write_text(
        json.dumps(
            dict(
                raw=str(raw),
                digest=digest,
                root=str(root),
                target=marker.read_text() if ready else None,
                component=str(component),
            )
        )
    )
    # The worker's default NAS mounts are read-only. Expose only the single
    # disposable output directory, with no additional JIT or cache write mount.
    require(
        raw.is_absolute()
        and raw.resolve() == raw
        and not any(c in str(raw) for c in ":,\r\n"),
        "invalid output mount",
    )
    HANDOFF.write_text("/dg-case-output")
    with open(ENV["GITHUB_OUTPUT"], "a") as outputs:
        for k, v in (
            ("image", resolved["pull_ref"]),
            ("mounts", str(raw) + ":/dg-case-output:rw"),
            ("logs", logs),
        ):
            print("::add-mask::" + v, flush=True)
            print(k + "=" + v, file=outputs)
    print("Protected source, pinned component and runtime checked", digest, flush=True)


def worker(phase):
    output = Path(HANDOFF.read_text()) / phase
    output.mkdir(mode=0o700)
    check = ROOT / ".dg-check-access"
    config = check if check.exists() else ROOT / ".ppu-deepgemm-seed/ROOT"
    root = Path(config.read_text().strip())
    readonly_mount = root.is_dir() and bool(os.statvfs(root).f_flag & os.ST_RDONLY)
    if (
        not readonly_mount
        or not os.access(root, os.R_OK | os.X_OK)
        or os.access(root, os.W_OK)
    ):
        (output / "unsafe-storage").write_text(
            json.dumps(
                dict(
                    directory=root.is_dir(),
                    readonly_mount=readonly_mount,
                    readable=os.access(root, os.R_OK | os.X_OK),
                    writable=os.access(root, os.W_OK),
                )
            )
        )
        raise SystemExit("worker must have read-only access")
    with os.scandir(root) as entries:
        next(entries, None)
    (output / "storage-read-only").touch()
    if check.exists():
        return
    sys.path.insert(0, str(RUNTIME))
    import deepgemm_snapshot as dg
    import recipe_deepgemm_cache as cache

    build = cache.runtime_build()
    store = dg.namespace(root, *build.splitlines(), "ZW-M890P")
    require(not os.access(store, os.W_OK), "worker can write the selected namespace")
    baseline = dg.current(store) if os.path.lexists(store / "current") else None
    count = len(dg.manifest(store, baseline)[1]) if baseline else 0
    (output / "baseline.json").write_text(
        json.dumps(dict(build=build, count=count, revision=baseline))
    )
    os.chdir(ROOT)
    with tempfile.TemporaryDirectory(dir="/tmp") as temp:
        jobs = {}
        start = time.monotonic()
        for i, case in enumerate(ROUNDS[phase]):
            home = Path(temp) / case
            home.mkdir()
            env = dict(
                ENV,
                HOME=str(home),
                TMPDIR="/tmp",
                OMP_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="2",
                SGLANG_CACHE_DIR=str(home / "sg"),
                TRITON_CACHE_DIR=str(home / "triton"),
                XDG_CACHE_HOME=str(home / "cache"),
                PPU_CI_BOARD="ZW-M890P",
                PPU_CI_RECIPE_SOURCE_DIR=str(ROOT),
                PPU_CI_ARTIFACT_DIR=str(output),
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
    if (output / "unsafe-storage").exists():
        access = json.loads((output / "unsafe-storage").read_text())
        for key in ("directory", "readable", "writable", "readonly_mount"):
            print("PPU access", key, access[key] is True)
        raise SystemExit(
            "Shared store is missing, unreadable or writable in the worker"
        )
    cases = ROUNDS[phase]
    if (
        ENV["DG_CLUSTER_OUTCOME"] != "success"
        or ENV["DG_CLUSTER_RESULT"] != "succeeded"
    ):
        for case in cases:
            log = output / (case + ".log")
            if log.is_file():
                errors = re.findall(
                    r"^([A-Za-z]+(?:Error|Exception)):",
                    log.read_text(errors="replace"),
                    re.M,
                )
                print("Case error types", case, errors[-3:])
        raise SystemExit("Cluster Run did not pass. Skipping publication.")
    require((output / "storage-read-only").is_file(), "no worker access evidence")
    print("PPU cache mount read-only and listable", flush=True)
    require(state["target"], "CPU store unavailable. No kernels run or published.")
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
    state_file().write_text(json.dumps(state))
    emit(record)


def main():
    os.umask(0o077)
    operation = sys.argv[1]
    if operation == "prepare":
        prepare()
    elif operation == "worker":
        worker(sys.argv[2])
    elif operation == "finish":
        finish(json.loads(state_file().read_text()), ENV["DG_PHASE"])
    elif operation == "clean":
        raw = Path(json.loads(state_file().read_text())["raw"])
        require(
            raw.name.startswith("dg-live-" + ENV["GITHUB_RUN_ID"] + "-")
            and not raw.is_symlink(),
            "unexpected scratch",
        )
        shutil.rmtree(raw)
        state_file().unlink()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if len(sys.argv) > 1 and sys.argv[1] == "worker":
            raise
        raise SystemExit(
            "Validation failed at line %s (%s)"
            % (error.__traceback__.tb_next.tb_lineno, type(error).__name__)
        ) from None

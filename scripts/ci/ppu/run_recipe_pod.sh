#!/usr/bin/env bash
# The device plugin assigns the requested cards to this isolated worker Pod.
set -euo pipefail
umask 077
export PPU_CI_ARTIFACT_DIR=${PPU_CI_WORKER_ARTIFACT_DIR:?}
[[ -d "$PPU_CI_ARTIFACT_DIR" && ! -L "$PPU_CI_ARTIFACT_DIR" &&
    $(stat -c %a -- "$PPU_CI_ARTIFACT_DIR") == 700 ]] || exit 2
exec > "$PPU_CI_ARTIFACT_DIR/runtime.log" 2>&1
# The runtime image may use a different UID than the CPU runner.
# Return ownership before the runner validates and retains private evidence.
workload_pid=""
stop_workload() {
    local sig=${1:-TERM}
    local pid=${workload_pid:-}
    [[ -n "$pid" ]] || return 0
    local grace=${PPU_CI_POD_STOP_GRACE_SECONDS:-22}
    [[ "$grace" =~ ^[0-9]+$ ]] || grace=22
    local deadline=$(( $(date +%s) + grace ))
    kill -"$sig" -- "-$pid" 2>/dev/null || kill -"$sig" "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null; do
        if (( $(date +%s) >= deadline )); then
            python3 -I -B - "$pid" <<'PY' 2>/dev/null || true
import os
import signal
import subprocess
import sys

root_pid = int(sys.argv[1])
own_pid = os.getpid()
own_pgrp = os.getpgrp()
try:
    out = subprocess.check_output(
        ["ps", "-axo", "pid=,ppid=,pgid="],
        text=True,
        stderr=subprocess.DEVNULL,
    )
except Exception:
    raise SystemExit(0)
children = {}
pgids = {}
for line in out.splitlines():
    parts = line.split()
    if len(parts) != 3:
        continue
    try:
        p, pp, pg = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        continue
    children.setdefault(pp, []).append(p)
    pgids[p] = pg

seen = set()
stack = [root_pid]
while stack:
    cur = stack.pop()
    if cur in seen:
        continue
    seen.add(cur)
    stack.extend(children.get(cur, ()))

for pg in {pgids[p] for p in seen if p in pgids}:
    if pg > 1 and pg != own_pgrp:
        try:
            os.killpg(pg, signal.SIGKILL)
        except OSError:
            pass
for p in seen:
    if p > 1 and p != own_pid:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
PY
            kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
            break
        fi
        sleep 0.2
    done
    wait "$pid" 2>/dev/null || true
    workload_pid=""
}
on_signal() {
    local sig=$1 code=$2
    trap '' TERM INT
    set +e
    stop_workload "$sig"
    exit "$code"
}
run_pod_workload() {
    local rc=0
    python3 -I -B -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@" </dev/null &
    workload_pid=$!
    wait "$workload_pid" || rc=$?
    workload_pid=""
    return "$rc"
}
finish() {
    code=$?
    trap - EXIT
    trap '' TERM INT
    set +e
    stop_workload TERM
    if [[ "$(stat -c %u -- "$PPU_CI_ARTIFACT_DIR")" != "$(id -u)" ]]; then
        chown -Rh --reference="$PPU_CI_ARTIFACT_DIR" "$PPU_CI_ARTIFACT_DIR" || code=1
    fi
    exit "$code"
}
trap finish EXIT
trap 'on_signal TERM 143' TERM
trap 'on_signal INT 130' INT
cd /workspace/source
# Cluster Run preserves the CPU runner's checkout ownership in the archive.
# Trust this one unpacked checkout, then verify its candidate revision.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$PWD"
export PPU_CI_WHEEL_DIR="$PWD/wheels" PPU_CI_RECIPE_SOURCE_DIR="$PWD"
[[ $(git rev-parse HEAD) == "${PPU_CI_SOURCE_SHA:?}" ]]
if [[ "$TIER" == legacy ]]; then
    export SGLANG_TEST_METRICS_FILE="$PPU_CI_ARTIFACT_DIR/suite-metrics.jsonl"
    run_pod_workload bash scripts/ci/ppu/build_and_test.sh test
    exit
fi
printf '%s\n' wheel_verification > "$PPU_CI_ARTIFACT_DIR/worker-phase.txt"
skip_wheel_install="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"
[[ "$skip_wheel_install" == true || "$skip_wheel_install" == false ]] || exit 2
if [[ "$skip_wheel_install" == true ]]; then
    [[ "${PPU_CI_RECIPE_TREE_SHA256:?}" =~ ^[0-9a-f]{64}$ ]]
    actual_tree=$(python3 -B scripts/ci/ppu/recipe_bundle.py checkout-digest "$PPU_CI_SOURCE_SHA")
    [[ "$actual_tree" == "$PPU_CI_RECIPE_TREE_SHA256" ]]
    cache_key="$actual_tree"
else
    python3 -B scripts/ci/ppu/recipe_bundle.py check "$PPU_CI_WHEEL_DIR" "$PPU_CI_SOURCE_SHA"
    cache_key=$(python3 -B scripts/ci/ppu/recipe_bundle.py cache-key "$PPU_CI_WHEEL_DIR" "$PPU_CI_SOURCE_SHA")
fi
[[ -d "${PPU_CI_HF_CACHE_ROOT:?}/hub" && -d /recipe-jit ]]
[[ "${RECIPE_PPU_COUNT:?}" =~ ^(1|2|4|8|16)$ ]]
if [[ "$TIER" == model_sanity ]]; then
    [[ -d "${PPU_CI_GSM8K_PATH:?}" ]]
    export PPU_CI_EVAL_WHEEL_DIR="$PWD/evalscope-wheels"
fi
[[ "${PPU_CI_RECIPE_IMAGE_KEY:?}" =~ ^[0-9a-f]{64}$ ]]
export PPU_CI_SKIP_WHEEL_INSTALL="$skip_wheel_install"
export PPU_CI_RECIPE_JIT_DIR="/recipe-jit/sglang-ci/$PPU_CI_RECIPE_IMAGE_KEY/$cache_key/$MODEL_KEY"
run_pod_workload bash scripts/ci/ppu/recipe_container.sh "test/ppu/policy/models/$MODEL_KEY.yaml" "$TIER" --queue-s 0

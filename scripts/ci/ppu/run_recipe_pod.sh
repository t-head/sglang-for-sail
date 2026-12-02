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
if [[ ! "${PPU_CI_POD_STOP_GRACE_SECONDS:-}" =~ ^[0-9]+$ ]]; then
    PPU_CI_POD_STOP_GRACE_SECONDS=22
fi
export PPU_CI_POD_STOP_GRACE_SECONDS
workload_pid=""
workload_pgid=""
stop_workload() {
    local sig=${1:-TERM}
    local pgid=${workload_pgid:-}
    [[ -n "$pgid" ]] || return 0
    local helper_rc=0
    python3 -I -B - "$pgid" "$sig" "$PPU_CI_POD_STOP_GRACE_SECONDS" <<'PY' 2>/dev/null || helper_rc=$?
import os
import signal
import subprocess
import sys
import time

root_pgid = int(sys.argv[1])
sig_name = sys.argv[2]
grace = int(sys.argv[3])
sig_num = signal.SIGINT if sig_name == "INT" else signal.SIGTERM
own_pid = os.getpid()
pod_pid = os.getppid()
own_pgrp = os.getpgrp()
tracked_pids = {root_pgid}
tracked_pgids = {root_pgid}


def scan():
    try:
        out = subprocess.check_output(
            ["ps", "-axo", "pid=,ppid=,pgid=,stat="],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False, [], False
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) != 4:
            continue
        try:
            p, pp, pg = int(parts[0]), int(parts[1]), int(parts[2])
        except ValueError:
            continue
        if p <= 1 or p in (own_pid, pod_pid) or pg == own_pgrp:
            continue
        rows.append((p, pp, pg, parts[3]))
    changed = True
    while changed:
        changed = False
        for p, pp, pg, _ in rows:
            if (
                p in tracked_pids
                or pg in tracked_pgids
                or pp in tracked_pids
                or (pod_pid == 1 and pp == 1)
            ):
                if p not in tracked_pids:
                    tracked_pids.add(p)
                    changed = True
                if pg > 1 and pg != own_pgrp and pg not in tracked_pgids:
                    tracked_pgids.add(pg)
                    changed = True
    live_pids = []
    live_root = False
    for p, _pp, pg, st in rows:
        if st.startswith("Z"):
            continue
        if p in tracked_pids or pg in tracked_pgids:
            live_pids.append(p)
            if pg == root_pgid:
                live_root = True
    return True, live_pids, live_root


def is_proc_zombie(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            raw = fh.read()
    except OSError:
        return False
    rparen = raw.rfind(")")
    if rparen == -1:
        return False
    return raw[rparen + 2 :].lstrip().startswith("Z")


def probe_tracked_alive():
    for pg in tracked_pgids:
        if pg <= 1 or pg == own_pgrp:
            continue
        if pg == root_pgid:
            if tracked_pgids != {root_pgid} or tracked_pids != {root_pgid}:
                continue
            try:
                os.killpg(pg, 0)
                if not is_proc_zombie(pg):
                    return True
            except (ProcessLookupError, PermissionError):
                pass
            continue
        try:
            os.killpg(pg, 0)
            if not is_proc_zombie(pg):
                return True
        except (ProcessLookupError, PermissionError):
            pass
    for p in tracked_pids:
        if p <= 1 or p in (own_pid, pod_pid, root_pgid):
            continue
        try:
            os.kill(p, 0)
            if not is_proc_zombie(p):
                return True
        except (ProcessLookupError, PermissionError):
            pass
    return False


def send_sig(signo, *, include_root, targets):
    if include_root and root_pgid > 1 and root_pgid != own_pgrp:
        try:
            os.killpg(root_pgid, signo)
        except OSError:
            pass
    for pg in sorted(tracked_pgids):
        if pg > 1 and pg != own_pgrp and (include_root or pg != root_pgid):
            try:
                os.killpg(pg, signo)
            except OSError:
                pass
    for p in targets:
        if p > 1 and p not in (own_pid, pod_pid):
            try:
                os.kill(p, signo)
            except OSError:
                pass


ps_ok, live_pids, live_root = scan()
if ps_ok and not live_pids:
    raise SystemExit(0)
forwarded_sub = False
send_sig(
    sig_num,
    include_root=True,
    targets=live_pids if ps_ok else sorted(tracked_pids),
)
if ps_ok and not live_root:
    forwarded_sub = True
deadline = time.monotonic() + grace
while time.monotonic() < deadline:
    time.sleep(0.05)
    ps_ok, live_pids, live_root = scan()
    if ps_ok:
        if not live_pids:
            raise SystemExit(0)
        if not live_root and not forwarded_sub:
            send_sig(sig_num, include_root=False, targets=live_pids)
            forwarded_sub = True
    else:
        if not forwarded_sub:
            send_sig(sig_num, include_root=False, targets=sorted(tracked_pids))
            forwarded_sub = True
        if not probe_tracked_alive():
            raise SystemExit(0)

kill_deadline = time.monotonic() + 2.0
while True:
    send_sig(
        signal.SIGKILL,
        include_root=True,
        targets=live_pids if ps_ok else sorted(tracked_pids),
    )
    if time.monotonic() >= kill_deadline:
        ps_ok, live_pids, _ = scan()
        if (ps_ok and not live_pids) or (not ps_ok and not probe_tracked_alive()):
            raise SystemExit(0)
        raise SystemExit(1)
    time.sleep(0.05)
    ps_ok, live_pids, _ = scan()
    if (ps_ok and not live_pids) or (not ps_ok and not probe_tracked_alive()):
        raise SystemExit(0)
PY
    if (( helper_rc != 0 )); then
        kill -KILL -- "-$pgid" 2>/dev/null || kill -KILL "$pgid" 2>/dev/null || true
    fi
    if [[ -n "${workload_pid:-}" ]]; then
        local ticks=0 st=""
        while (( ticks < 20 )) && kill -0 "$workload_pid" 2>/dev/null; do
            st=""
            if [[ -r "/proc/$workload_pid/stat" ]]; then
                st=$(sed -n 's/.*) \([^ ]\).*/\1/p' "/proc/$workload_pid/stat" 2>/dev/null || true)
            else
                st=$(ps -o stat= -p "$workload_pid" 2>/dev/null || true)
            fi
            [[ "$st" == Z* ]] && break
            kill -KILL "$workload_pid" 2>/dev/null || true
            sleep 0.05
            ticks=$((ticks + 1))
        done
        if ! kill -0 "$workload_pid" 2>/dev/null || [[ "$st" == Z* ]]; then
            wait "$workload_pid" 2>/dev/null || true
        else
            helper_rc=1
        fi
    fi
    workload_pid=""
    workload_pgid=""
    return "$helper_rc"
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
    python3 -I -B -c 'import os, signal, sys; os.setsid(); signal.signal(signal.SIGINT, signal.SIG_DFL); signal.signal(signal.SIGQUIT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' "$@" </dev/null &
    workload_pid=$!
    workload_pgid=$workload_pid
    wait "$workload_pid" || rc=$?
    workload_pid=""
    return "$rc"
}
finish() {
    code=$?
    trap - EXIT
    trap '' TERM INT
    set +e
    local stop_rc=0
    stop_workload TERM || stop_rc=$?
    if (( stop_rc != 0 )); then
        echo "Warning: stop_workload left unkillable process(es) or scan failure (rc=$stop_rc)" >&2
        if (( code == 0 )); then
            code=1
        fi
    fi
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

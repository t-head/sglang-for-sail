#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Failsafe cluster cleanup executed from an `if: always()` workflow step when
# --prepare, cluster-run, or --finalize is cancelled or killed before completion.
set -euo pipefail
umask 077

state_file="${RUNNER_TEMP:-/tmp}/ppu-cleanup-state.json"
verified_marker="${RUNNER_TEMP:-/tmp}/ppu-cleanup-verified.json"
archive_committed_marker="${RUNNER_TEMP:-/tmp}/ppu-archive-committed.json"
context_file="${RUNNER_TEMP:-/tmp}/ppu-cluster-context.json"
if [[ ! -f "$state_file" ]]; then
    if [[ -f "$verified_marker" && ! -L "$verified_marker" ]]; then
        if [[ -f "$archive_committed_marker" && ! -L "$archive_committed_marker" ]]; then
            if [[ -f "$context_file" && ! -L "$context_file" ]]; then
                _ctx_log_dir=$(python3 -I -B - "$context_file" <<'PY' 2>/dev/null || true
import json, sys
from pathlib import Path
val = str(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("log_dir", ""))
if val.startswith("/") and ".." not in val.split("/"):
    print(val)
PY
                )
                if [[ -n "$_ctx_log_dir" && ! -L "$_ctx_log_dir" ]]; then
                    rm -rf -- "$_ctx_log_dir" || true
                fi
                rm -f -- "$context_file" || true
            fi
        fi
        cat -- "$verified_marker"
        exit 0
    fi
    printf '{"cleanup_verified": false, "schema": "ppu-cleanup/v1", "source": "missing_state"}\n'
    echo "::error::Cluster cleanup state is missing and no verified cleanup marker was recorded"
    exit 1
fi

export PATH="/opt/bin:$PATH"

read_state() {
    python3 -I -B - "$state_file" "$1" <<'PY'
import json, re, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
key = sys.argv[2]
val = str(data.get(key, ""))
if key == "job_name" and val and not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val):
    raise SystemExit(2)
if key == "namespace" and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", val):
    raise SystemExit(2)
if key == "nnodes" and not re.fullmatch(r"[0-9]+", val):
    raise SystemExit(2)
if key in ("run_id", "run_attempt") and val and not re.fullmatch(r"[0-9]+", val):
    raise SystemExit(2)
if key in ("source_stage_dir", "stage_root", "log_dir") and val and (not val.startswith("/") or ".." in val.split("/")):
    raise SystemExit(2)
if key == "prepare_completed":
    val = "true" if bool(data.get(key, True)) else "false"
print(val)
PY
}

JOB_NAME="${CLUSTER_JOB_NAME:-}"
if [[ -z "$JOB_NAME" ]]; then
    JOB_NAME=$(read_state job_name)
elif [[ ! "$JOB_NAME" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ]]; then
    echo "::error::Invalid job name in cleanup environment" >&2
    exit 2
fi
INPUT_NAMESPACE=$(read_state namespace)
INPUT_NNODES=$(read_state nnodes)
SOURCE_STAGE_DIR=$(read_state source_stage_dir)
STAGE_ROOT=$(read_state stage_root)
LOG_DIR=$(read_state log_dir)
PREPARE_COMPLETED=$(read_state prepare_completed)
STATE_RUN_ID=$(read_state run_id)
STATE_RUN_ATTEMPT=$(read_state run_attempt)
EFF_RUN_ID="${GITHUB_RUN_ID:-${STATE_RUN_ID:-0}}"
EFF_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-${STATE_RUN_ATTEMPT:-1}}"
LOCAL_STAGE_TARBALL=""
if [[ "$EFF_RUN_ID" =~ ^[1-9][0-9]*$ && "$EFF_RUN_ATTEMPT" =~ ^[1-9][0-9]*$ ]]; then
    LOCAL_STAGE_TARBALL="/tmp/source-${EFF_RUN_ID}-${EFF_RUN_ATTEMPT}.tar.gz"
fi

if [[ -z "$JOB_NAME" && -n "$LOG_DIR" && -d "$LOG_DIR" && ! -L "$LOG_DIR" ]]; then
    for _cand in "$LOG_DIR"/*; do
        [[ -d "$_cand" && ! -L "$_cand" ]] || continue
        _base=$(basename -- "$_cand")
        [[ "$_base" == "_setup" ]] && continue
        if [[ "$_base" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ]]; then
            JOB_NAME="$_base"
            break
        fi
    done
fi

if [[ -z "$SOURCE_STAGE_DIR" && -n "$JOB_NAME" && -n "$STAGE_ROOT" ]]; then
    SOURCE_STAGE_DIR="${STAGE_ROOT%/}/${EFF_RUN_ID}-${EFF_RUN_ATTEMPT}/${JOB_NAME}/source.tar.gz"
fi

state_sync_ok=true
if [[ -n "$JOB_NAME" || -n "$SOURCE_STAGE_DIR" ]]; then
    if jq \
        --arg job_name "$JOB_NAME" \
        --arg source_stage_dir "$SOURCE_STAGE_DIR" \
        '. + {job_name:$job_name, source_stage_dir:$source_stage_dir}' \
        "$state_file" > "${state_file}.tmp.$$" 2>/dev/null &&
        mv -- "${state_file}.tmp.$$" "$state_file" 2>/dev/null; then
        state_sync_ok=true
    else
        rm -f -- "${state_file}.tmp.$$" 2>/dev/null || true
        state_sync_ok=false
    fi
fi

count_lines() {
    if [[ -z "$1" ]]; then
        printf '0\n'
    else
        printf '%s\n' "$1" | wc -l | tr -d ' '
    fi
}

run_kubectl_timed() {
    local t=$1
    shift
    if command -v timeout >/dev/null 2>&1; then
        timeout "$t" kubectl "$@"
    else
        kubectl "$@"
    fi
}

private_log="${RUNNER_TEMP:-/tmp}/ppu-cleanup-failsafe.log"
cleanup_rc=0
leftover_pods=0
leftover_services=0
leftover_podgroups=0
leftover_staging=0

if [[ -n "$JOB_NAME" ]]; then
    {
        run_kubectl_timed 45s -n "$INPUT_NAMESPACE" delete pod -l "ppu-job=$JOB_NAME" --ignore-not-found=true --wait=true --timeout=35s || cleanup_rc=1
        if (( INPUT_NNODES > 0 )); then
            run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete svc "$JOB_NAME" --ignore-not-found=true || cleanup_rc=1
            run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete podgroups.scheduling.x-k8s.io "$JOB_NAME" --ignore-not-found=true || cleanup_rc=1
        fi
    } > "$private_log" 2>&1

    rem_pods=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name 2>/dev/null || printf '__error__')
    leftover_pods=1
    if [[ "$rem_pods" != "__error__" ]]; then
        leftover_pods=$(count_lines "$rem_pods")
    fi

    if (( INPUT_NNODES > 0 )); then
        rem_svc=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get svc "$JOB_NAME" --ignore-not-found -o name 2>/dev/null || printf '__error__')
        rem_pg=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get podgroups.scheduling.x-k8s.io "$JOB_NAME" --ignore-not-found -o name 2>/dev/null || printf '__error__')
        leftover_services=1
        leftover_podgroups=1
        [[ "$rem_svc" != "__error__" ]] && leftover_services=$(count_lines "$rem_svc")
        [[ "$rem_pg" != "__error__" ]] && leftover_podgroups=$(count_lines "$rem_pg")
    fi

    if [[ -n "$SOURCE_STAGE_DIR" ]]; then
        stage_parent=$(dirname -- "$SOURCE_STAGE_DIR")
        stage_parent_base=$(basename -- "$stage_parent")
        stage_parent_is_job_dir=false
        if [[ "$(basename -- "$SOURCE_STAGE_DIR")" == "source.tar.gz" ]]; then
            rm -f -- "$SOURCE_STAGE_DIR" || true
            if [[ "$stage_parent_base" == "$JOB_NAME" || "$stage_parent_base" == "${JOB_NAME}."* ]]; then
                stage_parent_is_job_dir=true
                rmdir -- "$stage_parent" 2>/dev/null || true
            fi
        fi
        if [[ -e "$SOURCE_STAGE_DIR" ]] || [[ "$stage_parent_is_job_dir" == true && -e "$stage_parent" ]]; then
            leftover_staging=1
        fi
    fi
else
    if [[ "$PREPARE_COMPLETED" == true ]] && [[ -z "$LOG_DIR" || ! -d "$LOG_DIR" || -L "$LOG_DIR" ]]; then
        cleanup_rc=1
    fi
fi

if [[ -n "$LOCAL_STAGE_TARBALL" ]]; then
    rm -f -- "$LOCAL_STAGE_TARBALL" 2>/dev/null || true
    if [[ -e "$LOCAL_STAGE_TARBALL" || -L "$LOCAL_STAGE_TARBALL" ]]; then
        leftover_staging=1
    fi
fi

[[ "$state_sync_ok" == true ]] || cleanup_rc=1

if (( cleanup_rc == 0 && leftover_pods == 0 && leftover_services == 0 && leftover_podgroups == 0 && leftover_staging == 0 )); then
    if [[ -f "$archive_committed_marker" && ! -L "$archive_committed_marker" ]] ||
        [[ ! -e "$context_file" && ! -L "$context_file" ]]; then
        if [[ -n "$LOG_DIR" ]]; then
            if [[ -L "$LOG_DIR" ]] || ! rm -rf -- "$LOG_DIR" || [[ -e "$LOG_DIR" || -L "$LOG_DIR" ]]; then
                cleanup_rc=1
            fi
        fi
        if (( cleanup_rc == 0 )) && [[ -n "$context_file" && ( -e "$context_file" || -L "$context_file" ) ]]; then
            if ! rm -f -- "$context_file" || [[ -e "$context_file" || -L "$context_file" ]]; then
                cleanup_rc=1
            fi
        fi
    fi
fi

verified=false
if (( cleanup_rc == 0 && leftover_pods == 0 && leftover_services == 0 && leftover_podgroups == 0 && leftover_staging == 0 )); then
    marker_tmp="${verified_marker}.tmp.$$"
    if printf '{"cleanup_verified": true, "leftover_podgroups": 0, "leftover_pods": 0, "leftover_services": 0, "leftover_staging": 0, "nnodes": %d, "schema": "ppu-cleanup/v1", "source": "always_failsafe"}\n' \
        "$INPUT_NNODES" > "$marker_tmp" && mv -- "$marker_tmp" "$verified_marker" &&
        rm -f -- "$state_file" && [[ ! -e "$state_file" && ! -L "$state_file" ]]; then
        verified=true
    else
        rm -f -- "$marker_tmp" 2>/dev/null || true
    fi
fi

printf '{"cleanup_verified": %s, "leftover_podgroups": %d, "leftover_pods": %d, "leftover_services": %d, "leftover_staging": %d, "nnodes": %d, "schema": "ppu-cleanup/v1", "source": "always_failsafe"}\n' \
    "$verified" "$leftover_podgroups" "$leftover_pods" "$leftover_services" "$leftover_staging" "$INPUT_NNODES"

if [[ "$verified" != true ]]; then
    echo "::error::Failsafe cluster cleanup left resources behind"
    exit 1
fi

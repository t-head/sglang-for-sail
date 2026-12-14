#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Failsafe cluster cleanup executed from an `if: always()` workflow step when
# --prepare, cluster-run, or --finalize is cancelled or killed before completion.
set -euo pipefail
umask 077

export PATH="/opt/bin:$PATH"

state_file="${RUNNER_TEMP:-/tmp}/ppu-cleanup-state.json"
verified_marker="${RUNNER_TEMP:-/tmp}/ppu-cleanup-verified.json"
archive_committed_marker="${RUNNER_TEMP:-/tmp}/ppu-archive-committed.json"
context_file="${RUNNER_TEMP:-/tmp}/ppu-cluster-context.json"
fallback_meta_file="${RUNNER_TEMP:-/tmp}/ppu-fallback-meta.json"

RAW_DIR=""
RESULTS_ROOT="${PPU_CI_PRIVATE_RESULTS_ROOT:-${PPU_CI_LOG_ROOT:-}}"
LOG_DIR=""
JOB_NAME="${CLUSTER_JOB_NAME:-}"
FALLBACK_KEY=""
EFFECTIVE_FALLBACK_KEY=""
EFF_RUN_ID="${GITHUB_RUN_ID:-0}"
EFF_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-1}"
fallback_archived=false

if [[ -n "$JOB_NAME" && ( "$JOB_NAME" == "_setup" || ! "$JOB_NAME" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ) ]]; then
    echo "::error::Invalid job name in cleanup environment" >&2
    exit 2
fi

hydrate_from_context() {
    [[ -f "$context_file" && ! -L "$context_file" ]] || return 0
    local ctx_vals
    ctx_vals=$(python3 -I -B - "$context_file" <<'PY' 2>/dev/null || true
import json, re, shlex, sys
from pathlib import Path
doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for key, var in (
    ("raw", "RAW_DIR"),
    ("log_dir", "LOG_DIR"),
    ("results_root", "RESULTS_ROOT"),
    ("log_root", "CTX_LOG_ROOT"),
    ("run_id", "EFF_RUN_ID"),
    ("run_attempt", "EFF_RUN_ATTEMPT"),
    ("fallback_key", "FALLBACK_KEY"),
):
    val = str(doc.get(key, "") or "")
    if key in ("raw", "log_dir", "results_root", "log_root") and val and (not val.startswith("/") or ".." in val.split("/")):
        val = ""
    if key in ("run_id", "run_attempt") and val and not val.isdigit():
        val = ""
    if key == "fallback_key" and val and (val == "_setup" or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val)):
        val = ""
    print(f"_CTX_{var}={shlex.quote(val)}")
PY
    )
    [[ -n "$ctx_vals" ]] || return 0
    eval "$ctx_vals"
    [[ -n "$RAW_DIR" || -z "${_CTX_RAW_DIR:-}" ]] || RAW_DIR="$_CTX_RAW_DIR"
    [[ -n "$LOG_DIR" || -z "${_CTX_LOG_DIR:-}" ]] || LOG_DIR="$_CTX_LOG_DIR"
    if [[ -z "$RESULTS_ROOT" ]]; then
        RESULTS_ROOT="${_CTX_RESULTS_ROOT:-${_CTX_CTX_LOG_ROOT:-}}"
    fi
    if [[ ( -z "$EFF_RUN_ID" || "$EFF_RUN_ID" == "0" ) && -n "${_CTX_EFF_RUN_ID:-}" ]]; then
        EFF_RUN_ID="$_CTX_EFF_RUN_ID"
    fi
    if [[ -z "${GITHUB_RUN_ATTEMPT:-}" && -n "${_CTX_EFF_RUN_ATTEMPT:-}" ]]; then
        EFF_RUN_ATTEMPT="$_CTX_EFF_RUN_ATTEMPT"
    fi
    [[ -n "$FALLBACK_KEY" || -z "${_CTX_FALLBACK_KEY:-}" ]] || FALLBACK_KEY="$_CTX_FALLBACK_KEY"
}

hydrate_from_fallback_meta() {
    [[ -f "$fallback_meta_file" && ! -L "$fallback_meta_file" ]] || return 0
    local meta_vals
    meta_vals=$(python3 -I -B - "$fallback_meta_file" <<'PY' 2>/dev/null || true
import json, re, shlex, sys
from pathlib import Path
doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for key, var in (
    ("fallback_key", "FALLBACK_KEY"),
    ("job_name", "JOB_NAME"),
    ("raw_dir", "RAW_DIR"),
    ("log_dir", "LOG_DIR"),
    ("results_root", "RESULTS_ROOT"),
    ("run_id", "EFF_RUN_ID"),
    ("run_attempt", "EFF_RUN_ATTEMPT"),
):
    val = str(doc.get(key, "") or "")
    if key in ("raw_dir", "log_dir", "results_root") and val and (not val.startswith("/") or ".." in val.split("/")):
        val = ""
    if key in ("run_id", "run_attempt") and val and not val.isdigit():
        val = ""
    if key in ("job_name", "fallback_key") and val and (val == "_setup" or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val)):
        val = ""
    print(f"_FM_{var}={shlex.quote(val)}")
PY
    )
    [[ -n "$meta_vals" ]] || return 0
    eval "$meta_vals"
    [[ -n "$FALLBACK_KEY" || -z "${_FM_FALLBACK_KEY:-}" ]] || FALLBACK_KEY="$_FM_FALLBACK_KEY"
    [[ -n "$JOB_NAME" || -z "${_FM_JOB_NAME:-}" ]] || JOB_NAME="$_FM_JOB_NAME"
    [[ -n "$RAW_DIR" || -z "${_FM_RAW_DIR:-}" ]] || RAW_DIR="$_FM_RAW_DIR"
    [[ -n "$LOG_DIR" || -z "${_FM_LOG_DIR:-}" ]] || LOG_DIR="$_FM_LOG_DIR"
    [[ -n "$RESULTS_ROOT" || -z "${_FM_RESULTS_ROOT:-}" ]] || RESULTS_ROOT="$_FM_RESULTS_ROOT"
    if [[ ( -z "$EFF_RUN_ID" || "$EFF_RUN_ID" == "0" ) && -n "${_FM_EFF_RUN_ID:-}" ]]; then
        EFF_RUN_ID="$_FM_EFF_RUN_ID"
    fi
    if [[ -z "${GITHUB_RUN_ATTEMPT:-}" && -n "${_FM_EFF_RUN_ATTEMPT:-}" ]]; then
        EFF_RUN_ATTEMPT="$_FM_EFF_RUN_ATTEMPT"
    fi
}

ensure_fallback_key() {
    if [[ -n "$FALLBACK_KEY" && "$FALLBACK_KEY" != "_setup" && "$FALLBACK_KEY" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ]]; then
        return 0
    fi
    if [[ -n "${LOG_DIR:-}" || -n "${RAW_DIR:-}" || -n "${RUNNER_TEMP:-}" ]]; then
        FALLBACK_KEY=$(python3 -I -B - "${LOG_DIR:-}" "${RAW_DIR:-}" "${RUNNER_TEMP:-}" <<'PY' 2>/dev/null || printf 'unscheduled'
import hashlib, sys
seed = "|".join(sys.argv[1:4]).encode("utf-8")
print("unscheduled-" + hashlib.sha256(seed).hexdigest()[:16])
PY
        )
    else
        FALLBACK_KEY="unscheduled"
    fi
}

sync_fallback_meta() {
    local tmp="${fallback_meta_file}.tmp.$$"
    mkdir -p -- "$(dirname -- "$fallback_meta_file")" 2>/dev/null || return 0
    if jq -n \
        --arg fallback_key "${FALLBACK_KEY:-}" \
        --arg job_name "${JOB_NAME:-}" \
        --arg log_dir "${LOG_DIR:-}" \
        --arg raw_dir "${RAW_DIR:-}" \
        --arg results_root "${RESULTS_ROOT:-}" \
        --arg run_id "${EFF_RUN_ID:-0}" \
        --arg run_attempt "${EFF_RUN_ATTEMPT:-1}" \
        '{fallback_key:$fallback_key, job_name:$job_name, log_dir:$log_dir, raw_dir:$raw_dir, results_root:$results_root, run_id:$run_id, run_attempt:$run_attempt}' \
        > "$tmp" 2>/dev/null && chmod 0600 "$tmp" 2>/dev/null && mv -- "$tmp" "$fallback_meta_file" 2>/dev/null; then
        return 0
    fi
    rm -f -- "$tmp" 2>/dev/null || true
    return 0
}

append_cluster_logs_to_raw() {
    [[ -n "$RAW_DIR" && -d "$RAW_DIR" && ! -L "$RAW_DIR" ]] || return 0
    [[ ! -L "$RAW_DIR/launcher.log" ]] || return 0
    [[ -n "$LOG_DIR" && -d "$LOG_DIR" && ! -L "$LOG_DIR" ]] || return 0
    local appended_marker="$LOG_DIR/.cluster-logs-appended"
    [[ ! -e "$appended_marker" && ! -L "$appended_marker" ]] || return 0
    local append_ok=true
    local f base
    if [[ -d "$LOG_DIR/_setup" && ! -L "$LOG_DIR/_setup" ]]; then
        for f in "$LOG_DIR/_setup"/*; do
            [[ -f "$f" && ! -L "$f" ]] || continue
            base=$(basename -- "$f")
            [[ "$base" == .* ]] && continue
            if ! {
                printf '\n=== [cluster-run:_setup/%s] ===\n' "$base"
                cat -- "$f"
            } >> "$RAW_DIR/launcher.log" 2>/dev/null; then
                append_ok=false
            fi
        done
    fi
    if [[ -n "$JOB_NAME" && -d "$LOG_DIR/$JOB_NAME" && ! -L "$LOG_DIR/$JOB_NAME" ]]; then
        for f in "$LOG_DIR/$JOB_NAME"/*; do
            [[ -f "$f" && ! -L "$f" ]] || continue
            base=$(basename -- "$f")
            case "$base" in
                pod-status*.json|pod-events.json|summary.json|launcher.log|.*) continue ;;
            esac
            if ! {
                printf '\n=== [cluster-run:%s] ===\n' "$base"
                cat -- "$f"
            } >> "$RAW_DIR/launcher.log" 2>/dev/null; then
                append_ok=false
            fi
        done
    fi
    if [[ "$append_ok" == true ]]; then
        : > "$appended_marker" 2>/dev/null || true
    fi
}

has_unarchived_logs() {
    python3 -I -B - "${LOG_DIR:-}" <<'PY' 2>/dev/null
import fnmatch, os, stat, sys
from pathlib import Path
raw_p = sys.argv[1]
if not raw_p:
    raise SystemExit(1)
p = Path(raw_p)
try:
    if not stat.S_ISDIR(p.lstat().st_mode):
        raise SystemExit(1)
except OSError:
    raise SystemExit(1)
for root, dirs, files in os.walk(p, followlinks=False):
    dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
    for fn in files:
        if fn == ".cluster-logs-appended" or fn.startswith("."):
            continue
        fp = Path(root) / fn
        try:
            st = fp.lstat()
            if not stat.S_ISREG(st.st_mode):
                continue
            if fnmatch.fnmatch(fn, "pod-status*.json") or fn == "pod-events.json" or st.st_size > 0:
                raise SystemExit(0)
        except OSError:
            pass
raise SystemExit(1)
PY
}

archive_uncommitted_diagnostics() {
    fallback_archived=false
    if [[ -f "$archive_committed_marker" && ! -L "$archive_committed_marker" ]]; then
        fallback_archived=true
        return 0
    fi
    hydrate_from_context
    hydrate_from_fallback_meta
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
    ensure_fallback_key
    sync_fallback_meta
    EFFECTIVE_FALLBACK_KEY="${JOB_NAME:-$FALLBACK_KEY}"
    append_cluster_logs_to_raw
    [[ -n "$RESULTS_ROOT" && -d "$RESULTS_ROOT" && ! -L "$RESULTS_ROOT" ]] || return 0
    if python3 -I -B - "$RESULTS_ROOT" "${EFF_RUN_ID:-0}" "${EFF_RUN_ATTEMPT:-1}" "$EFFECTIVE_FALLBACK_KEY" "${RAW_DIR:-}" "${LOG_DIR:-}" "${JOB_NAME:-}" <<'PY' >/dev/null 2>&1
import fnmatch
import hashlib
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

results_root = Path(sys.argv[1])
run_id = sys.argv[2] or "0"
run_attempt = sys.argv[3] or "1"
job_key = sys.argv[4] or "unscheduled"
raw_dir = Path(sys.argv[5]) if sys.argv[5] else None
log_dir = Path(sys.argv[6]) if sys.argv[6] else None
job_name = sys.argv[7] or ""

def safe_dir(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return stat.S_ISDIR(path.lstat().st_mode)
    except OSError:
        return False

def safe_reg(path: Path | None) -> bool:
    if path is None:
        return False
    try:
        return stat.S_ISREG(path.lstat().st_mode)
    except OSError:
        return False

nofollow_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)

def read_safe_bytes(src: Path) -> bytes:
    fd = os.open(src, nofollow_flags)
    with os.fdopen(fd, "rb") as inp:
        return inp.read()

def copy_safe(src: Path, dst: Path) -> int:
    dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(src, nofollow_flags)
    with os.fdopen(fd, "rb") as inp, dst.open("wb") as out:
        shutil.copyfileobj(inp, out, 1024 * 1024)
    dst.chmod(0o600)
    return dst.stat().st_size

def sha256_safe(path: Path) -> str:
    h = hashlib.sha256()
    fd = os.open(path, nofollow_flags)
    with os.fdopen(fd, "rb") as inp:
        for chunk in iter(lambda: inp.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

parent = results_root
for comp in ("sglang", "logs", "sglang-for-sail", f"{run_id}-{run_attempt}", "_fallback"):
    parent = parent / comp
    try:
        st = parent.lstat()
        if not stat.S_ISDIR(st.st_mode):
            raise SystemExit(1)
    except FileNotFoundError:
        parent.mkdir(mode=0o700)
    parent.chmod(0o700)

dest = parent / job_key
try:
    st = dest.lstat()
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise SystemExit(1)
except FileNotFoundError:
    pass

expected_snaps: dict[str, Path] = {}
expected_summary: Path | None = None
expected_log_chunks: list[bytes] = []

with tempfile.TemporaryDirectory(prefix=".fallback-", dir=parent) as tmp_str:
    tmp_dest = Path(tmp_str) / job_key
    tmp_dest.mkdir(mode=0o700)

    # Non-destructive retry seed: preserve existing archived files if retrying after log_dir deletion.
    if safe_dir(dest):
        for item in sorted(dest.iterdir()):
            if safe_reg(item):
                copy_safe(item, tmp_dest / item.name)
        prev_results = dest / "results"
        if safe_dir(prev_results):
            for item in sorted(prev_results.iterdir()):
                if safe_reg(item):
                    copy_safe(item, tmp_dest / "results" / item.name)

    if safe_dir(raw_dir):
        assert raw_dir is not None
        for rel in ("runtime.log", "worker-phase.txt", "recipe-phase.txt", "results/summary.json", "provenance.json"):
            if "/" in rel and not safe_dir(raw_dir / rel.split("/")[0]):
                continue
            src = raw_dir / rel
            if safe_reg(src):
                copy_safe(src, tmp_dest / rel)
        raw_launcher = raw_dir / "launcher.log"
        if safe_reg(raw_launcher):
            raw_bytes = read_safe_bytes(raw_launcher)
            dst_launcher = tmp_dest / "launcher.log"
            existing_bytes = read_safe_bytes(dst_launcher) if safe_reg(dst_launcher) else b""
            if not (existing_bytes and len(existing_bytes) > len(raw_bytes) and existing_bytes.startswith(raw_bytes)):
                copy_safe(raw_launcher, dst_launcher)
        for p in sorted(raw_dir.glob("pod-status*.json")):
            if safe_reg(p) and not os.path.lexists(tmp_dest / p.name):
                copy_safe(p, tmp_dest / p.name)
        raw_events = raw_dir / "pod-events.json"
        if safe_reg(raw_events) and not os.path.lexists(tmp_dest / "pod-events.json"):
            copy_safe(raw_events, tmp_dest / "pod-events.json")

    if safe_dir(log_dir):
        assert log_dir is not None
        log_entries: list[tuple[tuple[int, str, str], Path, str]] = []
        for walk_root, dirs, files in os.walk(log_dir, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not (Path(walk_root) / d).is_symlink())
            for fn in sorted(files):
                if fn == ".cluster-logs-appended" or fn.startswith("."):
                    continue
                fp = Path(walk_root) / fn
                if not safe_reg(fp):
                    continue
                rel_posix = fp.relative_to(log_dir).as_posix()
                top_dir = rel_posix.split("/", 1)[0] if "/" in rel_posix else ""
                if top_dir == "_setup":
                    pri = -1
                elif job_name and top_dir == job_name:
                    pri = 1
                else:
                    pri = 0
                log_entries.append(((pri, top_dir, rel_posix), fp, rel_posix))
        log_entries.sort(key=lambda row: row[0])

        dst_launcher = tmp_dest / "launcher.log"
        launcher_buf = read_safe_bytes(dst_launcher) if safe_reg(dst_launcher) else b""
        launcher_changed = False
        for _, fp, rel_posix in log_entries:
            fn = fp.name
            if fnmatch.fnmatch(fn, "pod-status*.json") or fn == "pod-events.json":
                copy_safe(fp, tmp_dest / fn)
                expected_snaps[fn] = fp
            elif fn == "summary.json":
                copy_safe(fp, tmp_dest / "cluster-summary.json")
                expected_summary = fp
            else:
                st_size = fp.lstat().st_size
                if st_size > 0:
                    data = read_safe_bytes(fp)
                    expected_log_chunks.append(data)
                    if data not in launcher_buf:
                        launcher_buf += f"\n=== [cluster-run:{rel_posix}] ===\n".encode("utf-8") + data
                        launcher_changed = True
        if launcher_changed:
            dst_launcher.write_bytes(launcher_buf)
            dst_launcher.chmod(0o600)

    has_any_archived = any(safe_reg(p) for p in tmp_dest.rglob("*"))
    if not has_any_archived:
        raise SystemExit(1)

    prev_backup = Path(tmp_str) / "prev-dest"
    moved_prev = False
    if os.path.lexists(dest):
        dest.rename(prev_backup)
        moved_prev = True
    try:
        tmp_dest.rename(dest)
    except Exception:
        if moved_prev and prev_backup.exists() and not os.path.lexists(dest):
            prev_backup.rename(dest)
        raise

# Post-commit verification BEFORE cleanup is allowed to delete $LOG_DIR.
if not safe_dir(dest):
    raise SystemExit(1)
if safe_dir(raw_dir):
    assert raw_dir is not None
    raw_launcher = raw_dir / "launcher.log"
    if safe_reg(raw_launcher) and raw_launcher.lstat().st_size > 0:
        dst_launcher = dest / "launcher.log"
        if not safe_reg(dst_launcher) or dst_launcher.lstat().st_size < raw_launcher.lstat().st_size:
            raise SystemExit(1)
for snap_name, src_snap in expected_snaps.items():
    dst_snap = dest / snap_name
    if not safe_reg(src_snap) or not safe_reg(dst_snap):
        raise SystemExit(1)
    if src_snap.lstat().st_size != dst_snap.lstat().st_size or sha256_safe(src_snap) != sha256_safe(dst_snap):
        raise SystemExit(1)
if expected_summary is not None:
    dst_sum = dest / "cluster-summary.json"
    if not safe_reg(expected_summary) or not safe_reg(dst_sum):
        raise SystemExit(1)
    if expected_summary.lstat().st_size != dst_sum.lstat().st_size or sha256_safe(expected_summary) != sha256_safe(dst_sum):
        raise SystemExit(1)
if expected_log_chunks:
    dst_launcher = dest / "launcher.log"
    if not safe_reg(dst_launcher):
        raise SystemExit(1)
    dest_launcher_bytes = read_safe_bytes(dst_launcher)
    for chunk in expected_log_chunks:
        if chunk not in dest_launcher_bytes:
            raise SystemExit(1)
PY
    then
        fallback_archived=true
    fi
}

if [[ ! -f "$state_file" ]]; then
    if [[ -f "$verified_marker" && ! -L "$verified_marker" ]]; then
        if [[ ! -f "$archive_committed_marker" || -L "$archive_committed_marker" ]]; then
            archive_uncommitted_diagnostics
        fi
        if [[ -f "$archive_committed_marker" && ! -L "$archive_committed_marker" ]]; then
            hydrate_from_context
            hydrate_from_fallback_meta
            if [[ -n "$LOG_DIR" && ! -L "$LOG_DIR" ]]; then
                rm -rf -- "$LOG_DIR" || true
            fi
            rm -f -- "$context_file" "$fallback_meta_file" || true
        elif [[ ! -e "$context_file" && ! -L "$context_file" ]] && { [[ "$fallback_archived" == true ]] || ! has_unarchived_logs; }; then
            if [[ -n "$LOG_DIR" && ! -L "$LOG_DIR" ]]; then
                rm -rf -- "$LOG_DIR" || true
            fi
        fi
        cat -- "$verified_marker"
        exit 0
    fi
    printf '{"cleanup_verified": false, "schema": "ppu-cleanup/v1", "source": "missing_state"}\n'
    echo "::error::Cluster cleanup state is missing and no verified cleanup marker was recorded"
    exit 1
fi

read_state() {
    python3 -I -B - "$state_file" "$1" <<'PY'
import json, re, sys
data = json.loads(open(sys.argv[1], encoding="utf-8").read())
key = sys.argv[2]
val = str(data.get(key, ""))
if key == "job_name" and val and (val == "_setup" or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val)):
    raise SystemExit(2)
if key == "fallback_key" and val and (val == "_setup" or not re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val)):
    raise SystemExit(2)
if key == "namespace" and not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", val):
    raise SystemExit(2)
if key == "nnodes" and not re.fullmatch(r"[0-9]+", val):
    raise SystemExit(2)
if key in ("run_id", "run_attempt") and val and not re.fullmatch(r"[0-9]+", val):
    raise SystemExit(2)
if key in ("source_stage_dir", "stage_root", "log_dir", "raw_dir", "results_root") and val and (not val.startswith("/") or ".." in val.split("/")):
    raise SystemExit(2)
if key == "mode" and val and not re.fullmatch(r"[a-z_]{1,32}", val):
    raise SystemExit(2)
if key == "prepare_completed":
    val = "true" if bool(data.get(key, True)) else "false"
print(val)
PY
}

if [[ -z "$JOB_NAME" ]]; then
    JOB_NAME=$(read_state job_name)
fi
FALLBACK_KEY=$(read_state fallback_key)
INPUT_NAMESPACE=$(read_state namespace)
INPUT_NNODES=$(read_state nnodes)
SOURCE_STAGE_DIR=$(read_state source_stage_dir)
STAGE_ROOT=$(read_state stage_root)
LOG_DIR=$(read_state log_dir)
RAW_DIR=$(read_state raw_dir)
STATE_RESULTS_ROOT=$(read_state results_root)
[[ -n "$RESULTS_ROOT" || -z "$STATE_RESULTS_ROOT" ]] || RESULTS_ROOT="$STATE_RESULTS_ROOT"
PREPARE_COMPLETED=$(read_state prepare_completed)
STATE_RUN_ID=$(read_state run_id)
STATE_RUN_ATTEMPT=$(read_state run_attempt)
EFF_RUN_ID="${GITHUB_RUN_ID:-${STATE_RUN_ID:-0}}"
EFF_RUN_ATTEMPT="${GITHUB_RUN_ATTEMPT:-${STATE_RUN_ATTEMPT:-1}}"
LOCAL_STAGE_TARBALL=""
if [[ "$EFF_RUN_ID" =~ ^[1-9][0-9]*$ && "$EFF_RUN_ATTEMPT" =~ ^[1-9][0-9]*$ ]]; then
    LOCAL_STAGE_TARBALL="/tmp/source-${EFF_RUN_ID}-${EFF_RUN_ATTEMPT}.tar.gz"
fi

hydrate_from_context
hydrate_from_fallback_meta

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
ensure_fallback_key
sync_fallback_meta

if [[ -z "$SOURCE_STAGE_DIR" && -n "$JOB_NAME" && -n "$STAGE_ROOT" ]]; then
    SOURCE_STAGE_DIR="${STAGE_ROOT%/}/${EFF_RUN_ID}-${EFF_RUN_ATTEMPT}/${JOB_NAME}/source.tar.gz"
fi

state_sync_ok=true
if [[ -n "$JOB_NAME" || -n "$SOURCE_STAGE_DIR" || -n "$FALLBACK_KEY" ]]; then
    if jq \
        --arg job_name "$JOB_NAME" \
        --arg source_stage_dir "$SOURCE_STAGE_DIR" \
        --arg fallback_key "$FALLBACK_KEY" \
        '. + {job_name:$job_name, source_stage_dir:$source_stage_dir, fallback_key:$fallback_key}' \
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
    local dur=$1
    shift
    if command -v timeout >/dev/null 2>&1; then
        timeout --signal=KILL "$dur" kubectl "$@"
    else
        kubectl "$@"
    fi
}

cleanup_rc=0
leftover_pods=0
leftover_services=0
leftover_podgroups=0
leftover_staging=0

if [[ -n "$JOB_NAME" ]]; then
    rem_pods=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name 2>/dev/null || printf '__error__')
    if [[ -n "$rem_pods" ]]; then
        run_kubectl_timed 30s -n "$INPUT_NAMESPACE" delete pod -l "ppu-job=$JOB_NAME" --ignore-not-found=true --wait=true --timeout=20s >/dev/null 2>&1 || true
    fi
    if (( INPUT_NNODES > 0 )); then
        run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete svc "$JOB_NAME" --ignore-not-found=true >/dev/null 2>&1 || true
        run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete podgroups.scheduling.x-k8s.io "$JOB_NAME" --ignore-not-found=true >/dev/null 2>&1 || true
    fi

    rem_pods=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name 2>/dev/null || printf '__error__')
    leftover_pods=1
    [[ "$rem_pods" != "__error__" ]] && leftover_pods=$(count_lines "$rem_pods")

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

archive_uncommitted_diagnostics

if (( cleanup_rc == 0 && leftover_pods == 0 && leftover_services == 0 && leftover_podgroups == 0 && leftover_staging == 0 )); then
    if [[ -f "$archive_committed_marker" && ! -L "$archive_committed_marker" ]]; then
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
        if (( cleanup_rc == 0 )) && [[ -n "$fallback_meta_file" && ( -e "$fallback_meta_file" || -L "$fallback_meta_file" ) ]]; then
            if ! rm -f -- "$fallback_meta_file" || [[ -e "$fallback_meta_file" || -L "$fallback_meta_file" ]]; then
                cleanup_rc=1
            fi
        fi
    elif [[ ! -e "$context_file" && ! -L "$context_file" ]] && { [[ "$fallback_archived" == true ]] || ! has_unarchived_logs; }; then
        if [[ -n "$LOG_DIR" ]]; then
            if [[ -L "$LOG_DIR" ]] || ! rm -rf -- "$LOG_DIR" || [[ -e "$LOG_DIR" || -L "$LOG_DIR" ]]; then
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
    echo "::error::Cluster cleanup verification failed" >&2
    exit 1
fi

#!/usr/bin/env bash
# Prepare inputs for the pinned t-head/ci-infra/cluster-run action and finalize private/public evidence.
set -euo pipefail
umask 077

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export SCRIPT_DIR
subcmd=${1:-}
if [[ $# -ne 1 ]] || [[ "$subcmd" != "--prepare" && "$subcmd" != "--finalize" ]]; then
    echo "::error::Usage: run_recipe_cluster.sh --prepare|--finalize" >&2
    exit 2
fi

if [[ "$subcmd" == "--prepare" && -n "${PPU_CI_K8S_CONFIG_SHA256:-}" &&
    "${PPU_CI_K8S_LOADED_CONFIG_SHA256:-}" != "$PPU_CI_K8S_CONFIG_SHA256" ]]; then
    exec python3 -I -B "$SCRIPT_DIR/recipe_cluster_config.py" "$subcmd"
fi

if [[ -z "${PPU_CI_POLICY_ROOT:-}" && -d "${GITHUB_WORKSPACE:-$PWD}/test/ppu/policy/models" && ! -L "${GITHUB_WORKSPACE:-$PWD}/test/ppu/policy/models" ]]; then
    export PPU_CI_POLICY_ROOT="${GITHUB_WORKSPACE:-$PWD}/test/ppu/policy/models"
fi

WORKER_POD_COUNT=1
export PATH="/opt/bin:$PATH"
cleanup_state="${RUNNER_TEMP:-/tmp}/ppu-cleanup-state.json"
cleanup_verified_marker="${RUNNER_TEMP:-/tmp}/ppu-cleanup-verified.json"
archive_committed_marker="${RUNNER_TEMP:-/tmp}/ppu-archive-committed.json"
context_file="${RUNNER_TEMP:-/tmp}/ppu-cluster-context.json"
fallback_meta_file="${RUNNER_TEMP:-/tmp}/ppu-fallback-meta.json"
verified_pods_dir=""
POD_STATUS_COLLECTION_OK=true

phase() {
    [[ -n "${raw:-}" && -d "${raw:-}" ]] || return 0
    printf '%s\n' "$1" > "$raw/recipe-phase.txt"
}

emit_mask() {
    local val="${1:-}" _mask
    case "$val" in
        ''|*[!0-9.]*)
            if [[ -n "$val" ]]; then
                _mask="${val//%/%25}"
                _mask="${_mask//$'\r'/%0D}"
                _mask="${_mask//$'\n'/%0A}"
                printf '::add-mask::%s\n' "$_mask" >&3
            fi
            ;;
    esac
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

write_cleanup_verified_marker() {
    local source_kind=$1
    mkdir -p -- "$(dirname -- "$cleanup_verified_marker")" || return 1
    local tmp="${cleanup_verified_marker}.tmp.$$"
    if printf '{"cleanup_verified": true, "schema": "ppu-cleanup/v1", "source": "%s"}\n' "$source_kind" > "$tmp" &&
        mv -- "$tmp" "$cleanup_verified_marker"; then
        return 0
    fi
    rm -f -- "$tmp" 2>/dev/null || true
    return 1
}

write_archive_committed_marker() {
    mkdir -p -- "$(dirname -- "$archive_committed_marker")" || return 1
    local tmp="${archive_committed_marker}.tmp.$$"
    if printf '{"archive_committed": true, "schema": "ppu-archive/v1"}\n' > "$tmp" &&
        mv -- "$tmp" "$archive_committed_marker"; then
        return 0
    fi
    rm -f -- "$tmp" 2>/dev/null || true
    return 1
}

write_cleanup_state() {
    mkdir -p -- "$(dirname -- "$cleanup_state")" || return 1
    jq -n \
        --arg job_name "${JOB_NAME:-}" \
        --arg fallback_key "${FALLBACK_KEY:-}" \
        --arg namespace "${INPUT_NAMESPACE:-ppu-sched}" \
        --argjson nnodes "${INPUT_NNODES:-0}" \
        --arg source_stage_dir "${SOURCE_STAGE_DIR:-}" \
        --arg stage_root "${stage_root:-}" \
        --arg log_dir "${log_dir:-}" \
        --arg raw_dir "${raw:-}" \
        --arg results_root "${PPU_CI_PRIVATE_RESULTS_ROOT:-${PPU_CI_LOG_ROOT:-}}" \
        --arg mode "${mode:-}" \
        --arg run_id "${GITHUB_RUN_ID:-0}" \
        --arg run_attempt "${GITHUB_RUN_ATTEMPT:-1}" \
        --argjson prepare_completed "${PREPARE_COMPLETED:-false}" \
        '{job_name:$job_name, fallback_key:$fallback_key, namespace:$namespace, nnodes:$nnodes, source_stage_dir:$source_stage_dir, stage_root:$stage_root, log_dir:$log_dir, raw_dir:$raw_dir, results_root:$results_root, mode:$mode, run_id:$run_id, run_attempt:$run_attempt, prepare_completed:$prepare_completed}' \
        > "${cleanup_state}.tmp"
    mv -- "${cleanup_state}.tmp" "$cleanup_state"
    [[ -s "$cleanup_state" ]]
}

write_fallback_meta() {
    mkdir -p -- "$(dirname -- "$fallback_meta_file")" || return 1
    local tmp="${fallback_meta_file}.tmp.$$"
    if jq -n \
        --arg fallback_key "${FALLBACK_KEY:-}" \
        --arg job_name "${JOB_NAME:-}" \
        --arg log_dir "${log_dir:-}" \
        --arg raw_dir "${raw:-}" \
        --arg results_root "${PPU_CI_PRIVATE_RESULTS_ROOT:-${PPU_CI_LOG_ROOT:-}}" \
        --arg run_id "${GITHUB_RUN_ID:-0}" \
        --arg run_attempt "${GITHUB_RUN_ATTEMPT:-1}" \
        '{fallback_key:$fallback_key, job_name:$job_name, log_dir:$log_dir, raw_dir:$raw_dir, results_root:$results_root, run_id:$run_id, run_attempt:$run_attempt}' \
        > "$tmp" && chmod 0600 "$tmp" && mv -- "$tmp" "$fallback_meta_file"; then
        return 0
    fi
    rm -f -- "$tmp" 2>/dev/null || true
    return 1
}

purge_archived_local_logs() {
    local fb_base="${PPU_CI_PRIVATE_RESULTS_ROOT:-${PPU_CI_LOG_ROOT:-}}"
    if [[ -n "$fb_base" && "$fb_base" == /* && ! -L "$fb_base" ]]; then
        local fb_root="$fb_base/sglang/logs/sglang-for-sail/${eff_run_id:-${GITHUB_RUN_ID:-0}}-${eff_run_attempt:-${GITHUB_RUN_ATTEMPT:-1}}/_fallback"
        local _fb_key
        for _fb_key in "${JOB_NAME:-}" "${FALLBACK_KEY:-}"; do
            [[ -n "$_fb_key" && "$_fb_key" != "_setup" && "$_fb_key" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ]] || continue
            if [[ -d "$fb_root/$_fb_key" && ! -L "$fb_root/$_fb_key" ]]; then
                rm -rf -- "$fb_root/$_fb_key" 2>/dev/null || true
            fi
        done
        if [[ -d "$fb_root" && ! -L "$fb_root" ]]; then
            rmdir -- "$fb_root" 2>/dev/null || true
        fi
    fi
    if [[ -n "${log_dir:-}" ]]; then
        if [[ -L "$log_dir" ]] || ! rm -rf -- "$log_dir" || [[ -e "$log_dir" || -L "$log_dir" ]]; then
            return 1
        fi
    fi
    if [[ -n "${context_file:-}" ]]; then
        if ! rm -f -- "$context_file" || [[ -e "$context_file" || -L "$context_file" ]]; then
            return 1
        fi
    fi
    if [[ -n "${fallback_meta_file:-}" ]]; then
        if ! rm -f -- "$fallback_meta_file" || [[ -e "$fallback_meta_file" || -L "$fallback_meta_file" ]]; then
            return 1
        fi
    fi
    return 0
}

patch_candidate_cleanup_failure() {
    local cand_path=$1
    [[ -f "$cand_path" ]] || return 0
    local tmp="${cand_path}.tmp.$$"
    if jq 'if .schema == "ppu-legacy-sanity/v1" then .outcome = "fail" else .outcome = "fail" | .failure_phase = "cleanup" end' "$cand_path" > "$tmp" 2>/dev/null &&
        mv -- "$tmp" "$cand_path" 2>/dev/null; then
        return 0
    fi
    rm -f -- "$tmp" 2>/dev/null || true
    return 1
}

cleanup_cluster_and_staging() {
    local rem_pods="" rem_svc="" rem_pg="" stage_parent=""
    if [[ -n "${LOCAL_STAGE_TARBALL:-}" ]]; then
        rm -f -- "$LOCAL_STAGE_TARBALL" 2>/dev/null || true
    fi
    rem_pods=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name 2>/dev/null || printf '__error__')
    if [[ -n "$rem_pods" ]]; then
        # Wait up to 35s for worker Pods to flush SIGTERM partial logs and worker-phase.txt before retain().
        run_kubectl_timed 45s -n "$INPUT_NAMESPACE" delete pod -l "ppu-job=$JOB_NAME" --ignore-not-found=true --wait=true --timeout=35s >> "$raw/launcher.log" 2>&1 || true
    fi
    if (( INPUT_NNODES > 0 )); then
        run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete svc "$JOB_NAME" --ignore-not-found=true >> "$raw/launcher.log" 2>&1 || true
        run_kubectl_timed 15s -n "$INPUT_NAMESPACE" delete podgroups.scheduling.x-k8s.io "$JOB_NAME" --ignore-not-found=true >> "$raw/launcher.log" 2>&1 || true
    fi
    if [[ -n "${SOURCE_STAGE_DIR:-}" && -e "$SOURCE_STAGE_DIR" ]]; then
        rm -f -- "$SOURCE_STAGE_DIR" 2>/dev/null || true
    fi
    if [[ -n "${SOURCE_STAGE_DIR:-}" && "$(basename -- "$SOURCE_STAGE_DIR")" == "source.tar.gz" ]]; then
        stage_parent=$(dirname -- "$SOURCE_STAGE_DIR")
        if [[ "$(basename -- "$stage_parent")" == "$JOB_NAME" || "$(basename -- "$stage_parent")" == "${JOB_NAME}."* ]]; then
            rmdir -- "$stage_parent" 2>/dev/null || true
        fi
    fi

    [[ "${state_sync_ok:-true}" == true ]] || return 1
    rem_pods=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pods -l "ppu-job=$JOB_NAME" -o name 2>/dev/null) || return 1
    [[ -z "$rem_pods" ]] || return 1
    if (( INPUT_NNODES > 0 )); then
        rem_svc=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get svc "$JOB_NAME" --ignore-not-found -o name 2>/dev/null) || return 1
        rem_pg=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get podgroups.scheduling.x-k8s.io "$JOB_NAME" --ignore-not-found -o name 2>/dev/null) || return 1
        [[ -z "$rem_svc" && -z "$rem_pg" ]] || return 1
    fi
    if [[ -n "${SOURCE_STAGE_DIR:-}" ]]; then
        [[ ! -e "$SOURCE_STAGE_DIR" ]] || return 1
        stage_parent=$(dirname -- "$SOURCE_STAGE_DIR")
        if [[ "$(basename -- "$SOURCE_STAGE_DIR")" == "source.tar.gz" ]] &&
            [[ "$(basename -- "$stage_parent")" == "$JOB_NAME" || "$(basename -- "$stage_parent")" == "${JOB_NAME}."* ]]; then
            [[ ! -e "$stage_parent" ]] || return 1
        fi
    fi
    if [[ -n "${LOCAL_STAGE_TARBALL:-}" ]]; then
        [[ ! -e "$LOCAL_STAGE_TARBALL" && ! -L "$LOCAL_STAGE_TARBALL" ]] || return 1
    fi
    return 0
}

finalize_local_cleanup() {
    local marker_source=${1:-orchestrator_trap}
    # Preserve $log_dir and $context_file until recipe_report.py commits the private
    # archive and writes $archive_committed_marker (interrupted-finalize safety).
    if write_cleanup_verified_marker "$marker_source" &&
        rm -f -- "$cleanup_state" &&
        [[ ! -e "$cleanup_state" && ! -L "$cleanup_state" ]]; then
        return 0
    fi
    return 1
}

verify_evalscope_wheels() {
    if [[ ! -d evalscope-wheels || -L evalscope-wheels ]]; then
        echo "evalscope-wheels directory is missing or is a symlink" >&2
        echo "::error::evalscope-wheels directory is missing or invalid" >&3
        return 1
    fi
    if [[ ! -f evalscope-wheels/SHA256SUMS || -L evalscope-wheels/SHA256SUMS || ! -s evalscope-wheels/SHA256SUMS ]]; then
        echo "evalscope-wheels/SHA256SUMS is missing, symlinked, or empty" >&2
        echo "::error::evalscope-wheels SHA256SUMS is missing or empty (likely truncated artifact download)" >&3
        return 1
    fi
    local expected_count actual_count actual_sums=""
    expected_count=$(wc -l < evalscope-wheels/SHA256SUMS | tr -d '[:space:]')
    if (
        cd evalscope-wheels &&
        shopt -s nullglob &&
        whls=(*.whl) &&
        (( ${#whls[@]} > 0 )) &&
        for w in "${whls[@]}"; do
            [[ -f "$w" && ! -L "$w" ]] || exit 1
        done &&
        sha256sum -- "${whls[@]}" | cmp -s SHA256SUMS -
    ); then
        return 0
    fi
    actual_sums=$(
        cd evalscope-wheels &&
        shopt -s nullglob &&
        reg_whls=() &&
        for w in *.whl; do
            [[ -f "$w" && ! -L "$w" ]] && reg_whls+=("$w")
        done &&
        if (( ${#reg_whls[@]} > 0 )); then
            sha256sum -- "${reg_whls[@]}"
        fi
    ) || true
    actual_count=$(find evalscope-wheels -maxdepth 1 -type f -name '*.whl' | wc -l | tr -d '[:space:]')
    echo "evalscope-wheels checksum verification failed (expected ${expected_count} entries in SHA256SUMS, found ${actual_count} wheel file(s))" >&2
    printf '%s\n' "$actual_sums" | python3 -I -B -c '
from pathlib import Path
import sys

manifest_path = Path(sys.argv[1])
actual_map = {}
for line in sys.stdin.read().splitlines():
    parts = line.split(None, 1)
    if len(parts) == 2:
        actual_map[parts[1].lstrip("*")] = parts[0]

seen = set()
notes = []
for raw in manifest_path.read_text(encoding="utf-8", errors="replace").splitlines():
    parts = raw.split(None, 1)
    if len(parts) != 2:
        notes.append("malformed SHA256SUMS entry")
        continue
    exp_sha, raw_name = parts[0], parts[1].lstrip("*")
    name = Path(raw_name).name
    if not raw_name.endswith(".whl") or name != raw_name or "/" in raw_name or "\\" in raw_name:
        notes.append(f"non-wheel or invalid manifest entry: {name!r}")
        continue
    seen.add(name)
    got_sha = actual_map.get(name)
    if got_sha is None:
        notes.append(f"missing wheel: {name}")
    elif got_sha != exp_sha:
        notes.append(f"checksum mismatch: {name}")

for extra in sorted(set(actual_map) - seen):
    notes.append(f"unexpected wheel: {extra}")
if not notes:
    notes.append("manifest order, format, symlink, or non-regular wheel mismatch")
for item in notes[:20]:
    print(f" - {item}")
if len(notes) > 20:
    print(f" - ... and {len(notes) - 20} more issue(s)")
' evalscope-wheels/SHA256SUMS >&2 || true
    echo "::error::evalscope-wheels checksum verification failed (expected ${expected_count} entries, found ${actual_count} wheel file(s); likely truncated artifact download)" >&3
    return 1
}

handoff_seed_image() {
    local pod=$1 snapshot digest tmp
    export PATH="/opt/bin:$PATH"
    snapshot=$(mktemp "$log_dir/seed-pod.XXXXXXXX") || return 1
    # Wait through queueing and image pull. The worker has its own shorter
    # deadline, starting only once the image has actually started.
    local deadline=$((SECONDS + (INPUT_TIMEOUT_MINUTES + 5) * 60))
    while (( SECONDS < deadline )); do
        if [[ -f "$raw/runtime.log" ]] &&
            run_kubectl_timed 10s -n "$INPUT_NAMESPACE" get pod "$pod" -o json > "$snapshot" 2>/dev/null &&
            jq -e 'any(.spec.containers[] | select(.name == "worker") | .volumeMounts[];
                       .mountPath == "/ppu-deepgemm-seeds" and .readOnly == true)' "$snapshot" >/dev/null &&
            digest=$(python3 -I -B "$SCRIPT_DIR/recipe_image.py" verify-pods "$snapshot" \
                --expected-repo "$EXPECTED_IMAGE_REPO" --expected-digest "$EXPECTED_IMAGE_DIGEST" 2>/dev/null); then
            tmp=$(mktemp "$raw/.seed-image.XXXXXXXX") || break
            printf '%s\n' "$digest" > "$tmp" && mv -fT -- "$tmp" "$raw/seed-image.txt"
            break
        fi
        sleep 2
    done
    rm -f -- "$snapshot"
}

record_runtime_image() {
    [[ "${POD_STATUS_COLLECTION_OK:-false}" == true ]] || return 1
    [[ -n "${verified_pods_dir:-}" && -d "$verified_pods_dir" && ! -L "$verified_pods_dir" ]] || return 1
    local count="${WORKER_POD_COUNT:-1}"
    local i
    local files=()
    for (( i = 0; i < count; i++ )); do
        local snap="$verified_pods_dir/pod-status-worker-$i.json"
        [[ -f "$snap" && ! -L "$snap" && -s "$snap" ]] || return 1
        files+=("$snap")
    done
    local public_digest
    public_digest=$(python3 -I -B "$SCRIPT_DIR/recipe_image.py" verify-pods "${files[@]}" \
        --expected-repo "$EXPECTED_IMAGE_REPO" \
        --expected-digest "$EXPECTED_IMAGE_DIGEST") || return 1
    if [[ "$SKIP_WHEEL_INSTALL" == true ]]; then
        jq -n --arg image "$public_digest" --arg tree "$RECIPE_TREE_SHA256" \
            '{runtime_image:$image, recipe_tree_sha256:$tree, install_mode:"prebuilt_image"}' \
            > "$raw/provenance.tmp" &&
            mv -- "$raw/provenance.tmp" "$raw/provenance.json"
    else
        jq --arg image "$public_digest" '. + {runtime_image:$image, install_mode:"wheel_overlay"}' \
            wheels/recipe-manifest.json > "$raw/provenance.tmp" &&
            mv -- "$raw/provenance.tmp" "$raw/provenance.json"
    fi
}

append_cluster_logs() {
    [[ -n "${log_dir:-}" && -d "$log_dir" && ! -L "$log_dir" ]] || return 0
    local appended_marker="$log_dir/.cluster-logs-appended"
    [[ ! -e "$appended_marker" && ! -L "$appended_marker" ]] || return 0
    local f
    if [[ -d "$log_dir/_setup" && ! -L "$log_dir/_setup" ]]; then
        for f in "$log_dir/_setup"/setup-*.log; do
            [[ -f "$f" && ! -L "$f" ]] || continue
            {
                printf '\n=== [cluster-run:%s] ===\n' "$(basename -- "$f")"
                cat -- "$f"
            } >> "$raw/launcher.log" 2>/dev/null || true
        done
    fi
    if [[ -n "${JOB_NAME:-}" && -d "$log_dir/$JOB_NAME" && ! -L "$log_dir/$JOB_NAME" ]]; then
        for f in stage.log submit.log monitor.log cleanup.log summary.log dmesg.log; do
            local path="$log_dir/$JOB_NAME/$f"
            [[ -f "$path" && ! -L "$path" ]] || continue
            {
                printf '\n=== [cluster-run:%s] ===\n' "$f"
                cat -- "$path"
            } >> "$raw/launcher.log" 2>/dev/null || true
        done
    fi
    : > "$appended_marker" 2>/dev/null || true
}

collect_pod_statuses() {
    POD_STATUS_COLLECTION_OK=true
    local _stale_files=()
    local _f
    shopt -s nullglob
    _stale_files=("$raw/pod-status.json" "$raw"/pod-status-worker-*.json)
    shopt -u nullglob
    for _f in "${_stale_files[@]}"; do
        if ! rm -f -- "$_f" || [[ -e "$_f" || -L "$_f" ]]; then
            POD_STATUS_COLLECTION_OK=false
            printf '[finalize] [error] failed to purge prior pod-status artifact: %s\n' "$_f" >> "$raw/launcher.log" 2>/dev/null || true
            return 1
        fi
    done
    if [[ -e "$raw/pod-status.json" || -L "$raw/pod-status.json" ]] || compgen -G "$raw/pod-status-worker-*.json" >/dev/null; then
        POD_STATUS_COLLECTION_OK=false
        return 1
    fi
    [[ -n "${JOB_NAME:-}" ]] || return 0
    local pods_tmp_base="${RUNNER_TEMP:-/tmp}"
    if [[ -n "${log_dir:-}" && -d "$log_dir" && ! -L "$log_dir" ]]; then
        pods_tmp_base=$(dirname -- "$log_dir")
    fi
    if ! verified_pods_dir=$(mktemp -d "${pods_tmp_base%/}/ppu-verified-pods.XXXXXX" 2>/dev/null); then
        local _fallback_base="${TMPDIR:-/tmp}"
        local _ws_phys="" _raw_phys="" _cand_phys=""
        _ws_phys=$(cd -- "${GITHUB_WORKSPACE:-$PWD}" 2>/dev/null && pwd -P || true)
        _raw_phys=$(cd -- "$raw" 2>/dev/null && pwd -P || true)
        if ! verified_pods_dir=$(mktemp -d "${_fallback_base%/}/ppu-verified-pods.XXXXXX" 2>/dev/null); then
            POD_STATUS_COLLECTION_OK=false
            return 1
        fi
        _cand_phys=$(cd -- "$verified_pods_dir" 2>/dev/null && pwd -P || true)
        if [[ -z "$_cand_phys" || ( -n "$_ws_phys" && "$_cand_phys" == "$_ws_phys"* ) || ( -n "$_raw_phys" && "$_cand_phys" == "$_raw_phys"* ) ]]; then
            rm -rf -- "$verified_pods_dir" 2>/dev/null || true
            verified_pods_dir=""
            POD_STATUS_COLLECTION_OK=false
            return 1
        fi
    fi
    chmod 0700 "$verified_pods_dir" || { POD_STATUS_COLLECTION_OK=false; return 1; }
    local count="${WORKER_POD_COUNT:-1}"
    local job_log_dir=""
    if [[ -n "${log_dir:-}" && -d "$log_dir/$JOB_NAME" && ! -L "$log_dir/$JOB_NAME" ]]; then
        job_log_dir="$log_dir/$JOB_NAME"
    fi
    local i out dest verified_dest snap live_phase
    for (( i = 0; i < count; i++ )); do
        dest="$raw/pod-status-worker-$i.json"
        verified_dest="$verified_pods_dir/pod-status-worker-$i.json"
        out=$(run_kubectl_timed 15s -n "$INPUT_NAMESPACE" get pod "$JOB_NAME-worker-$i" -o json 2>/dev/null || true)
        if [[ -n "$out" ]] && jq -e '.kind == "Pod" or .status != null' <<< "$out" >/dev/null 2>&1; then
            printf '%s\n' "$out" > "$verified_dest" && chmod 0600 "$verified_dest" || { POD_STATUS_COLLECTION_OK=false; continue; }
            cp -- "$verified_dest" "$dest" 2>/dev/null && chmod 0600 "$dest" 2>/dev/null || true
            if [[ "$i" == 0 ]]; then
                cp -- "$verified_dest" "$raw/pod-status.json" 2>/dev/null || true
                chmod 0600 "$raw/pod-status.json" 2>/dev/null || true
            fi
            live_phase=$(jq -r '.status.phase // ""' <<< "$out" 2>/dev/null || true)
            if [[ "${PREPARE_OUTCOME:-}" == success ]] &&
                [[ "$live_phase" == Running || "$live_phase" == Succeeded || "$live_phase" == Failed ]]; then
                phase cluster_worker
            fi
            continue
        fi
        if [[ -n "$job_log_dir" ]]; then
            snap=""
            if [[ -f "$job_log_dir/pod-status-worker-$i.json" && -s "$job_log_dir/pod-status-worker-$i.json" && ! -L "$job_log_dir/pod-status-worker-$i.json" ]]; then
                snap="$job_log_dir/pod-status-worker-$i.json"
            elif [[ "$i" == 0 && -f "$job_log_dir/pod-status.json" && -s "$job_log_dir/pod-status.json" && ! -L "$job_log_dir/pod-status.json" ]]; then
                snap="$job_log_dir/pod-status.json"
            fi
            if [[ -n "$snap" ]] && jq -e '.kind == "Pod" or .status != null' "$snap" >/dev/null 2>&1; then
                if cp -- "$snap" "$verified_dest" 2>/dev/null && chmod 0600 "$verified_dest" 2>/dev/null; then
                    cp -- "$verified_dest" "$dest" 2>/dev/null && chmod 0600 "$dest" 2>/dev/null || true
                else
                    POD_STATUS_COLLECTION_OK=false
                fi
            fi
        fi
        if [[ ! -s "$verified_dest" ]]; then
            POD_STATUS_COLLECTION_OK=false
            printf '[finalize] [warn] pod-status snapshot unavailable for %s-worker-%d (pod already removed before finalize)\n' \
                "$JOB_NAME" "$i" >> "$raw/launcher.log" 2>/dev/null || true
            if (( ${rc:-1} != 0 )); then
                jq -n --arg name "$JOB_NAME-worker-$i" --arg wf "${INPUT_WORKFLOW_STATUS:-failure}" \
                    '{kind:"Pod", metadata:{name:$name}, status:{phase:"Unknown", reason:"PodSnapshotUnavailable", message:"Pod was removed before status snapshot could be captured", workflowStatus:$wf}}' \
                    > "$dest" 2>/dev/null && chmod 0600 "$dest" 2>/dev/null || true
                if [[ "$i" == 0 && -s "$dest" ]]; then
                    cp -- "$dest" "$raw/pod-status.json" 2>/dev/null && chmod 0600 "$raw/pod-status.json" 2>/dev/null || true
                fi
            fi
        fi
    done
    if [[ ! -s "$raw/pod-status.json" && -s "$verified_pods_dir/pod-status-worker-0.json" ]]; then
        cp -- "$verified_pods_dir/pod-status-worker-0.json" "$raw/pod-status.json" 2>/dev/null || true
        chmod 0600 "$raw/pod-status.json" 2>/dev/null || true
    elif [[ ! -s "$raw/pod-status.json" && -n "$job_log_dir" && -f "$job_log_dir/pod-status.json" && -s "$job_log_dir/pod-status.json" && ! -L "$job_log_dir/pod-status.json" ]]; then
        cp -- "$job_log_dir/pod-status.json" "$raw/pod-status.json" 2>/dev/null || true
        chmod 0600 "$raw/pod-status.json" 2>/dev/null || true
    fi
}

persist_context() {
    local ctx_tmp="${context_file}.tmp.$$"
    python3 -I -B - "$ctx_tmp" <<'PY'
import json, os, sys
from pathlib import Path

payload = {
    "raw": os.environ["raw"],
    "log_dir": os.environ.get("log_dir", ""),
    "stage_root": os.environ.get("stage_root", ""),
    "mode": os.environ["mode"],
    "prepare_completed": os.environ.get("PREPARE_COMPLETED", "false") == "true",
    "worker_pod_count": int(os.environ.get("WORKER_POD_COUNT", "1")),
    "input_nnodes": int(os.environ.get("INPUT_NNODES", "0")),
    "input_namespace": os.environ.get("INPUT_NAMESPACE", "ppu-sched"),
    "exec_timeout_minutes": os.environ.get("EXEC_TIMEOUT_MINUTES", ""),
    "queue_timeout_minutes": os.environ.get("QUEUE_TIMEOUT_MINUTES", ""),
    "skip_wheel_install": os.environ.get("SKIP_WHEEL_INSTALL", "false"),
    "expected_image_repo": os.environ.get("EXPECTED_IMAGE_REPO", ""),
    "expected_image_digest": os.environ.get("EXPECTED_IMAGE_DIGEST", ""),
    "deepgemm_seed_publish": os.environ.get("deepgemm_seed_publish", ""),
    "recipe_tree_sha256": os.environ.get("RECIPE_TREE_SHA256", ""),
    "scratch_root": os.environ.get("PPU_CI_K8S_HOST_SCRATCH_ROOT", ""),
    "has_scratch_root": "PPU_CI_K8S_HOST_SCRATCH_ROOT" in os.environ,
    "results_root": os.environ.get("PPU_CI_PRIVATE_RESULTS_ROOT", ""),
    "has_results_root": "PPU_CI_PRIVATE_RESULTS_ROOT" in os.environ,
    "log_root": os.environ.get("PPU_CI_LOG_ROOT", ""),
    "has_log_root": "PPU_CI_LOG_ROOT" in os.environ,
    "stage_root_env": os.environ.get("PPU_CI_K8S_STAGE_ROOT", ""),
    "has_stage_root_env": "PPU_CI_K8S_STAGE_ROOT" in os.environ,
    "runtime_image_tag": os.environ.get("PPU_CI_RUNTIME_IMAGE_TAG", ""),
    "has_runtime_image_tag": "PPU_CI_RUNTIME_IMAGE_TAG" in os.environ,
    "runtime_image_digest": os.environ.get("PPU_CI_RUNTIME_IMAGE_DIGEST", ""),
    "has_runtime_image_digest": "PPU_CI_RUNTIME_IMAGE_DIGEST" in os.environ,
    "runtime_digest": os.environ.get("PPU_CI_K8S_RUNTIME_DIGEST", ""),
    "has_runtime_digest": "PPU_CI_K8S_RUNTIME_DIGEST" in os.environ,
    "recipe_image_repo": os.environ.get("PPU_CI_RECIPE_IMAGE_REPO", ""),
    "has_recipe_image_repo": "PPU_CI_RECIPE_IMAGE_REPO" in os.environ,
    "allowed_image_repos": os.environ.get("PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS", ""),
    "has_allowed_image_repos": "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS" in os.environ,
    "allow_multinode": os.environ.get("PPU_CI_ALLOW_MULTINODE_HOST_ACCESS", "false"),
    "has_allow_multinode": "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS" in os.environ,
    "run_id": os.environ.get("GITHUB_RUN_ID", "0"),
    "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
    "fallback_key": os.environ.get("FALLBACK_KEY", ""),
}
target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
target.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
target.chmod(0o600)
PY
    mv -- "$ctx_tmp" "$context_file"
}

if [[ "$subcmd" == "--prepare" ]]; then
    mode=${TIER:?}
    root=${PPU_CI_K8S_HOST_SCRATCH_ROOT:-${PPU_CI_PRIVATE_RESULTS_ROOT:-}}
    pod_root=${PPU_CI_K8S_PRIVATE_WORKER_ROOT:-}
    if [[ "$root" != /* || "$pod_root" != /* || ! -d "$root" || -L "$root" ]]; then
        echo "::error::PPU cluster private storage is not configured"
        exit 2
    fi
    if ! raw=$(mktemp -d "$root/cluster.${GITHUB_RUN_ID}.${GITHUB_RUN_ATTEMPT}.XXXXXXXX" 2>/dev/null); then
        echo "::error::PPU cluster private storage is unavailable"
        exit 2
    fi

    exec 3>&1 > "$raw/launcher.log" 2>&1
    export PPU_CI_ARTIFACT_DIR="$raw" raw mode
    unset CONTAINER_OPTIONS INPUT_HOST_VOLUMES
    export INPUT_NAMESPACE=ppu-sched INPUT_NNODES=0 INPUT_LAUNCH_MODE=each-node
    export INPUT_SOURCE_DIR=/workspace/source INPUT_DMESG_POLICY=never
    export SKIP_WHEEL_INSTALL="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"
    export EXPECTED_IMAGE_REPO="" EXPECTED_IMAGE_DIGEST="" RECIPE_TREE_SHA256=""
    export EXEC_TIMEOUT_MINUTES="" QUEUE_TIMEOUT_MINUTES="" OUTPUT_EXEC_TIMEOUT_MINUTES=""
    forward_exec_timeout="${PPU_CI_FORWARD_EXECUTION_TIMEOUT:-false}"
    [[ "$forward_exec_timeout" == true || "$forward_exec_timeout" == false ]] || exit 2

    rm -rf -- "${GITHUB_WORKSPACE:-$PWD}/ppu-public"
    rm -f -- "$cleanup_verified_marker" "$archive_committed_marker" "$cleanup_state" "$context_file" "$fallback_meta_file"
    FALLBACK_KEY="unscheduled-$(od -An -N8 -tx1 /dev/urandom | tr -d ' \t\r\n')"
    [[ "$FALLBACK_KEY" =~ ^unscheduled-[0-9a-f]{16}$ ]] || exit 2
    export FALLBACK_KEY
    export log_dir="" stage_root="" PREPARE_COMPLETED=false JOB_NAME="" SOURCE_STAGE_DIR=""
    write_cleanup_state false || {
        phase runner_preflight
        exit 2
    }
    persist_context || {
        phase runner_preflight
        exit 2
    }
    write_fallback_meta || {
        phase runner_preflight
        exit 2
    }

    runner_tmp_phys=$(python3 -I -B - "${RUNNER_TEMP:-/tmp}" "${GITHUB_WORKSPACE:-$PWD}" <<'PY'
import os, sys
from pathlib import Path

runner_tmp = Path(sys.argv[1])
workspace = Path(os.path.realpath(sys.argv[2]))
if runner_tmp.is_symlink():
    raise SystemExit(2)
runner_tmp.mkdir(parents=True, exist_ok=True)
phys = Path(os.path.realpath(runner_tmp))
if phys == workspace or workspace in phys.parents or phys in workspace.parents:
    raise SystemExit(2)
print(phys)
PY
    ) || {
        phase runner_preflight
        echo "::error::Unable to resolve private log directory outside workspace" >&3
        exit 2
    }
    stage_root=$(python3 -I -B - "$SCRIPT_DIR" "$GITHUB_WORKSPACE/.ppu-infra" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from recipe_cluster_config import staging_root
print(staging_root(Path(sys.argv[2])))
PY
    ) || {
        phase runner_preflight
        exit 2
    }
    # Derive stage_root strictly from the pinned .ppu-infra/cluster-run script (ignoring any
    # legacy runner PPU_CI_K8S_STAGE_ROOT value) so staging and cleanup paths never diverge.
    export stage_root

    if ! log_dir=$(mktemp -d "$runner_tmp_phys/ppu-cluster-logs.${GITHUB_RUN_ID}.${GITHUB_RUN_ATTEMPT}.XXXXXXXX" 2>/dev/null); then
        phase runner_preflight
        echo "::error::Unable to allocate private log directory" >&3
        exit 2
    fi
    chmod 0700 "$log_dir"
    export log_dir

    # Update durable cleanup state & cluster context right after log_dir allocation.
    write_cleanup_state false || {
        rm -rf -- "$log_dir" 2>/dev/null || true
        phase runner_preflight
        exit 2
    }
    persist_context || {
        rm -rf -- "$log_dir" 2>/dev/null || true
        phase runner_preflight
        exit 2
    }
    write_fallback_meta || {
        rm -rf -- "$log_dir" 2>/dev/null || true
        phase runner_preflight
        exit 2
    }

    phase runner_preflight
    [[ "$(git rev-parse HEAD)" == "${PPU_CI_SOURCE_SHA:?}" ]]
    infra_root="$GITHUB_WORKSPACE/.ppu-infra"
    [[ ! -L "$infra_root" && -d "$infra_root/cluster-run" ]]
    backend_sha=$(git -C "$infra_root" rev-parse HEAD)
    case "$backend_sha" in
        b8bccd58db59ba91b42fef8dd89749585afae94d) readonly_nas=false ;;
        0ef9756fe814ab970d4039847a903da2931b5f00) readonly_nas=true ;;
        *) exit 2 ;;
    esac
    [[ "$stage_root" == /* && ! -L "$stage_root" ]]
    [[ "$SKIP_WHEEL_INSTALL" == true || "$SKIP_WHEEL_INSTALL" == false ]]
    RECIPE_NNODES=${RECIPE_NNODES:-1}
    [[ "$RECIPE_NNODES" =~ ^[1-9][0-9]*$ ]]
    INPUT_HOST_VOLUMES=""
    case "$mode" in
        fast_sanity|model_sanity|e2e_perf|light_perf|unit_test)
            export PPU_CI_BOARD="${PPU_CI_BOARD:-ZW-M890P}"
            if [[ "$mode" == e2e_perf ]]; then
                [[ "$RECIPE_NNODES" == 4 && "$PPU_CI_BOARD" == ZW-M890P &&
                   "${RECIPE_PPU_COUNT:?}" == 8 &&
                   "${PPU_CI_ALLOW_MULTINODE_HOST_ACCESS:-false}" == true ]] || exit 2
            fi
            if [[ "$mode" == unit_test ]]; then
                case "$PPU_CI_BOARD:$MODEL_KEY" in
                    ZW-M890P:ppu-unit-[01]|OAM-810E:ppu-unit-810e-[01]) ;;
                    *) exit 2 ;;
                esac
                [[ "${RECIPE_PPU_COUNT:?}" == 1 && "$RECIPE_NNODES" == 1 &&
                   -d unit-test-deps && ! -L unit-test-deps ]]
            else
                [[ "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ && -f "test/ppu/policy/models/$MODEL_KEY.yaml" ]]
                case "$PPU_CI_BOARD" in
                    ZW-M890P) [[ "${RECIPE_PPU_COUNT:?}" =~ ^(2|4|8)$ ]] ;;
                    OAM-810E) [[ "${RECIPE_PPU_COUNT:?}" =~ ^(1|4|8|16)$ ]] ;;
                    *) exit 2 ;;
                esac
                PPU_CI_POLICY_ROOT="$GITHUB_WORKSPACE/test/ppu/policy/models" \
                    python3 -I -B "$SCRIPT_DIR/recipe_publish.py" --check-board "$MODEL_KEY" "$PPU_CI_BOARD"
            fi
            INPUT_NODE_SELECTOR="board-type=$PPU_CI_BOARD"
            WORKER_POD_COUNT=$RECIPE_NNODES
            if (( RECIPE_NNODES > 1 )); then
                if [[ "${PPU_CI_ALLOW_MULTINODE_HOST_ACCESS:-false}" != true ]]; then
                    echo "multi-node host access is not authorized for this run" >&2
                    exit 2
                fi
                [[ "$PPU_CI_BOARD" == ZW-M890P && "${RECIPE_PPU_COUNT:?}" == 8 ]] || exit 2
                INPUT_NNODES=$RECIPE_NNODES
                mkdir -p "$raw/ranks/barrier"
                for (( _rank = 1; _rank < RECIPE_NNODES; _rank++ )); do
                    mkdir -p "$raw/ranks/rank-$_rank/results"
                done
                export CONTAINER_OPTIONS=$'privileged: true\nhost_ipc: true\nhost_network: true\nshm_size: "128Gi"'
                INPUT_TIMEOUT_MINUTES=330
                if [[ "$mode" == fast_sanity ]]; then
                    QUEUE_TIMEOUT_MINUTES=${PPU_CI_MULTINODE_FAST_SANITY_QUEUE_TIMEOUT_MINUTES:-120}
                    EXEC_TIMEOUT_MINUTES=${PPU_CI_MULTINODE_FAST_SANITY_EXEC_TIMEOUT_MINUTES:-60}
                    [[ "$QUEUE_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ && "$EXEC_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ ]] || exit 2
                    if [[ "$forward_exec_timeout" == true ]]; then
                        if ! grep -q '^  execution_timeout_minutes:' "$infra_root/cluster-run/action.yml" 2>/dev/null; then
                            phase runner_preflight
                            echo "::error::PPU_CI_FORWARD_EXECUTION_TIMEOUT=true requires cluster-run execution_timeout_minutes support" >&3
                            exit 2
                        fi
                        INPUT_TIMEOUT_MINUTES=$QUEUE_TIMEOUT_MINUTES
                        OUTPUT_EXEC_TIMEOUT_MINUTES=$EXEC_TIMEOUT_MINUTES
                    else
                        INPUT_TIMEOUT_MINUTES=$(( QUEUE_TIMEOUT_MINUTES + EXEC_TIMEOUT_MINUTES ))
                        OUTPUT_EXEC_TIMEOUT_MINUTES=""
                    fi
                fi
            else
                [[ "${PPU_CI_ALLOW_MULTINODE_HOST_ACCESS:-false}" != true ]] || exit 2
                INPUT_NNODES=0
                export CONTAINER_OPTIONS='shm_size: "128Gi"'
                INPUT_TIMEOUT_MINUTES=330
                if [[ "$mode" == fast_sanity ]]; then
                    QUEUE_TIMEOUT_MINUTES=${PPU_CI_FAST_SANITY_QUEUE_TIMEOUT_MINUTES:-90}
                    EXEC_TIMEOUT_MINUTES=${PPU_CI_FAST_SANITY_EXEC_TIMEOUT_MINUTES:-30}
                    [[ "$QUEUE_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ && "$EXEC_TIMEOUT_MINUTES" =~ ^[1-9][0-9]*$ ]] || exit 2
                    if [[ "$forward_exec_timeout" == true ]]; then
                        if ! grep -q '^  execution_timeout_minutes:' "$infra_root/cluster-run/action.yml" 2>/dev/null; then
                            phase runner_preflight
                            echo "::error::PPU_CI_FORWARD_EXECUTION_TIMEOUT=true requires cluster-run execution_timeout_minutes support" >&3
                            exit 2
                        fi
                        INPUT_TIMEOUT_MINUTES=$QUEUE_TIMEOUT_MINUTES
                        OUTPUT_EXEC_TIMEOUT_MINUTES=$EXEC_TIMEOUT_MINUTES
                    else
                        INPUT_TIMEOUT_MINUTES=$(( QUEUE_TIMEOUT_MINUTES + EXEC_TIMEOUT_MINUTES ))
                        OUTPUT_EXEC_TIMEOUT_MINUTES=""
                    fi
                fi
            fi
            if [[ "$mode" == e2e_perf ]]; then
                EXEC_TIMEOUT_MINUTES=330
                if [[ "$forward_exec_timeout" == true ]]; then
                    if ! grep -q '^  execution_timeout_minutes:' "$infra_root/cluster-run/action.yml" 2>/dev/null; then
                        phase runner_preflight
                        echo "::error::PPU_CI_FORWARD_EXECUTION_TIMEOUT=true requires cluster-run execution_timeout_minutes support" >&3
                        exit 2
                    fi
                    OUTPUT_EXEC_TIMEOUT_MINUTES=$EXEC_TIMEOUT_MINUTES
                fi
            fi
            if [[ "$PPU_CI_BOARD" == OAM-810E && "$RECIPE_PPU_COUNT" == 16 ]]; then
                export CONTAINER_OPTIONS="${CONTAINER_OPTIONS}"$'\nmemory: "1600Gi"'
            fi
            [[ "$mode" != light_perf ]] || INPUT_TIMEOUT_MINUTES=130
            [[ "$mode" != unit_test ]] || INPUT_TIMEOUT_MINUTES=100
            INPUT_NPROC_PER_NODE=$RECIPE_PPU_COUNT
            resolved_image_json=$(python3 -I -B "$SCRIPT_DIR/recipe_image.py" resolve \
                --image-tag "${PPU_CI_RUNTIME_IMAGE_TAG:-}" \
                --image-digest "${PPU_CI_RUNTIME_IMAGE_DIGEST:-}")
            INPUT_IMAGE=$(jq -er '.pull_ref' <<< "$resolved_image_json")
            EXPECTED_IMAGE_REPO=$(jq -er '.expected_repo' <<< "$resolved_image_json")
            EXPECTED_IMAGE_DIGEST=$(jq -r '.expected_digest // ""' <<< "$resolved_image_json")
            PPU_CI_RECIPE_IMAGE_KEY=$(jq -er '.image_key' <<< "$resolved_image_json")
            [[ "$PPU_CI_RECIPE_IMAGE_KEY" =~ ^[0-9a-f]{64}$ ]]
            [[ "${PPU_CI_JIT_ROOT:?}" == /* && "$PPU_CI_JIT_ROOT" != *[:,$'\r\n']* ]]
            export INPUT_HOST_VOLUMES="$PPU_CI_JIT_ROOT:/recipe-jit"
            export PPU_CI_RECIPE_IMAGE_KEY RECIPE_NNODES WORKER_POD_COUNT
            export EXPECTED_IMAGE_REPO EXPECTED_IMAGE_DIGEST
            phase wheel_verification
            if [[ "$SKIP_WHEEL_INSTALL" == true ]]; then
                [[ -n "${PPU_CI_RUNTIME_IMAGE_TAG:-}${PPU_CI_RUNTIME_IMAGE_DIGEST:-}" ]]
                [[ ! -e wheels ]]
                RECIPE_TREE_SHA256=$(python3 -I -B "$SCRIPT_DIR/recipe_bundle.py" checkout-digest "$PPU_CI_SOURCE_SHA")
                [[ "$RECIPE_TREE_SHA256" =~ ^[0-9a-f]{64}$ ]]
                export PPU_CI_RECIPE_TREE_SHA256="$RECIPE_TREE_SHA256"
            else
                [[ -d wheels && ! -L wheels ]]
                python3 -I -B "$SCRIPT_DIR/recipe_bundle.py" check wheels "$PPU_CI_SOURCE_SHA"
            fi
            export PPU_CI_SKIP_WHEEL_INSTALL="$SKIP_WHEEL_INSTALL"
            if [[ "$mode" == model_sanity ]]; then
                verify_evalscope_wheels
            fi
            ;;
        legacy)
            [[ "$SKIP_WHEEL_INSTALL" == false ]]
            [[ "$RECIPE_NNODES" == 1 && "${PPU_CI_ALLOW_MULTINODE_HOST_ACCESS:-false}" != true ]]
            [[ -d wheels && ! -L wheels ]]
            [[ "${PPU_CI_BOARD:?}" == ZW-M890P || "$PPU_CI_BOARD" == OAM-810E ]]
            INPUT_NODE_SELECTOR="board-type=$PPU_CI_BOARD"
            INPUT_NPROC_PER_NODE=1
            INPUT_TIMEOUT_MINUTES=45
            INPUT_IMAGE=${PPU_CI_RUNTIME_IMAGE:?}
            export CONTAINER_OPTIONS='shm_size: "16Gi"'
            ;;
        *) exit 2 ;;
    esac
    if [[ "${PPU_CI_ALLOW_MULTINODE_HOST_ACCESS:-false}" != true ]]; then
        (( RECIPE_NNODES == 1 && INPUT_NNODES == 0 )) || exit 2
        [[ "$CONTAINER_OPTIONS" != *privileged* &&
           "$CONTAINER_OPTIONS" != *host_network* &&
           "$CONTAINER_OPTIONS" != *host_ipc* &&
           "$CONTAINER_OPTIONS" != *host_pid* ]] || exit 2
    fi

    export INPUT_NNODES INPUT_NODE_SELECTOR INPUT_NPROC_PER_NODE INPUT_TIMEOUT_MINUTES INPUT_IMAGE EXEC_TIMEOUT_MINUTES QUEUE_TIMEOUT_MINUTES
    if [[ -n "$EXEC_TIMEOUT_MINUTES" ]]; then
        exec_s=$(( EXEC_TIMEOUT_MINUTES * 60 ))
        queue_limit_m=${QUEUE_TIMEOUT_MINUTES:-}
        if [[ -n "$queue_limit_m" ]]; then
            export INPUT_COMMAND="timeout --signal=TERM --kill-after=30s ${exec_s}s bash -c 'if [[ \"\${PPU_DEADLINE:-}\" =~ ^[0-9]+\$ ]] && (( PPU_DEADLINE - \$(date +%s) < ${exec_s} )); then [[ -n \"\${PPU_CI_WORKER_ARTIFACT_DIR:-}\" ]] && printf \"cluster_submit\\n\" > \"\${PPU_CI_WORKER_ARTIFACT_DIR}/worker-phase.txt\" 2>/dev/null || true; echo \"::error::Fast sanity queue time exceeded ${queue_limit_m}m budget; aborting before truncated execution\" >&2; exit 124; fi; exec bash /workspace/source/scripts/ci/ppu/run_recipe_pod.sh'"
        else
            export INPUT_COMMAND="timeout --signal=TERM --kill-after=30s ${exec_s}s bash /workspace/source/scripts/ci/ppu/run_recipe_pod.sh"
        fi
    else
        export INPUT_COMMAND="exec bash /workspace/source/scripts/ci/ppu/run_recipe_pod.sh"
    fi
    PPU_CI_WORKER_ARTIFACT_DIR="${pod_root%/}/$(basename -- "$raw")"
    if [[ "$readonly_nas" == true ]]; then
        # The backend now mounts NAS roots read-only. Keep only this case's
        # private artifact directory writable inside its worker.
        host_worker_root=${pod_root%/}
        case "$host_worker_root" in
            /mnt/wl_nas/*) host_worker_root="/wl_nas/${host_worker_root#/mnt/wl_nas/}" ;;
            /wl_nas/*|/nas_aisw/*) ;;
            *) exit 2 ;;
        esac
        [[ "$host_worker_root" != *[:,$'\r\n']* ]]
        INPUT_HOST_VOLUMES="${INPUT_HOST_VOLUMES:+$INPUT_HOST_VOLUMES,}$host_worker_root/$(basename -- "$raw"):/ppu-case:rw"
        PPU_CI_WORKER_ARTIFACT_DIR=/ppu-case
    fi
    export PPU_CI_WORKER_ARTIFACT_DIR

    export deepgemm_seed_publish="" PPU_CI_DEEPGEMM_SEED_MODE=""
    seed_worker_pod=""
    if [[ "$mode" == fast_sanity && "$RECIPE_NNODES" == 1 &&
          ( "$readonly_nas" == true || "$EXPECTED_IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ) &&
          "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ &&
          "$PPU_CI_BOARD" =~ ^[A-Za-z0-9-]+$ && "$RECIPE_PPU_COUNT" =~ ^[0-9]+$ ]]; then
        seed_scope=""
        case "${GITHUB_EVENT_NAME:-}" in
            push|pull_request_target) seed_scope=protected ;;
            workflow_dispatch)
                if [[ "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" &&
                      "${GITHUB_REF:-}" == refs/heads/* ]]; then
                    seed_scope="dispatch/$(printf '%s' "$GITHUB_REF" | sha256sum | cut -d ' ' -f 1)"
                fi
                ;;
        esac
        if [[ -n "$seed_scope" && "$readonly_nas" == true ]]; then
            seed_root="$root/.deepgemm-seeds-v2/$seed_scope"
            if [[ "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]] &&
                { [[ "$seed_scope" == dispatch/* ]] ||
                  [[ "$GITHUB_EVENT_NAME" == push && "${GITHUB_REF_PROTECTED:-}" == true ]]; }; then
                (umask 077; mkdir -p -- "$seed_root")
                deepgemm_seed_publish="$seed_root/{image-digest}/$PPU_CI_BOARD/$RECIPE_PPU_COUNT/$MODEL_KEY"
            fi
            if [[ -d "$seed_root" && ! -L "$seed_root" ]]; then
                INPUT_HOST_VOLUMES+=",$host_worker_root/.deepgemm-seeds-v2/$seed_scope:/ppu-deepgemm-seeds:ro"
                PPU_CI_DEEPGEMM_SEED_MODE=resolve
                if [[ -n "$deepgemm_seed_publish" ]]; then
                    PPU_CI_DEEPGEMM_SEED_MODE=resolve-record
                fi
                # Reuse the exact pinned naming implementation and action inputs.
                job_name=$(INPUT_JOB_SUFFIX="" bash "$infra_root/cluster-run/scripts/job-name.sh")
                seed_worker_pod="$job_name-worker-0"
            fi
        elif [[ -n "$seed_scope" ]]; then
            # Within a pinned runtime and board, DeepGEMM checks each JIT
            # artifact against the generated kernel and compiler signature.
            seed_path="$root/.deepgemm-seeds-v2/$seed_scope/${EXPECTED_IMAGE_DIGEST#sha256:}/$PPU_CI_BOARD/$RECIPE_PPU_COUNT/$MODEL_KEY"
            seed_stage="$GITHUB_WORKSPACE/.ppu-deepgemm-seed"
            if [[ -d "$seed_path" && ! -L "$seed_path" && ! -e "$seed_stage" && ! -L "$seed_stage" ]]; then
                if (umask 077; mkdir -- "$seed_stage" &&
                    python3 -I -B "$SCRIPT_DIR/recipe_deepgemm_cache.py" "$seed_path" "$seed_stage"); then
                    PPU_CI_DEEPGEMM_SEED_MODE=restore
                else
                    rm -rf -- "$seed_stage"
                fi
            elif [[ "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]] &&
                { [[ "$seed_scope" == dispatch/* ]] ||
                  [[ "$GITHUB_EVENT_NAME" == push && "${GITHUB_REF_PROTECTED:-}" == true ]]; }; then
                deepgemm_seed_publish="$seed_path"
                PPU_CI_DEEPGEMM_SEED_MODE=record
            fi
        fi
    fi

    USER_ENV_JSON=$(python3 -I -B - <<'PY'
import json
import os
import re
import sys
from pathlib import PurePosixPath

sys.path.insert(0, os.environ.get("SCRIPT_DIR") or "scripts/ci/ppu")
from recipe_cluster_config import PINNED_MODEL_REVISION_SPECS

keys = ["TIER", "PPU_CI_SOURCE_SHA", "PPU_CI_WORKER_ARTIFACT_DIR"]
if os.environ["TIER"] == "legacy":
    keys += [
        "PPU_CI_TARGET_MODEL_PATH",
        "PPU_CI_EAGLE3_MODEL_PATH",
        "PPU_CI_DFLASH_MODEL_PATH",
        "PPU_CI_EVAL_CACHE",
    ]
    if os.environ.get("PPU_CI_SMALL_MODEL_PATH"):
        keys.append("PPU_CI_SMALL_MODEL_PATH")
else:
    keys += [
        "MODEL_KEY",
        "PPU_CI_BOARD",
        "RECIPE_PPU_COUNT",
        "RECIPE_NNODES",
        "PPU_CI_RECIPE_IMAGE_KEY",
        "PPU_CI_HF_CACHE_ROOT",
        "PPU_CI_SKIP_WHEEL_INSTALL",
    ]
    if os.environ.get("PPU_CI_SKIP_WHEEL_INSTALL") == "true":
        keys += ["PPU_CI_RECIPE_TREE_SHA256"]
    if os.environ["TIER"] == "model_sanity":
        keys += ["PPU_CI_GSM8K_PATH"]
    if os.environ["TIER"] == "unit_test":
        keys += [
            "PPU_CI_TARGET_MODEL_PATH", "PPU_CI_EAGLE3_MODEL_PATH",
            "PPU_CI_DFLASH_MODEL_PATH", "PPU_CI_EVAL_CACHE",
        ]
values = {key: os.environ.get(key, "") for key in keys}
if seed_mode := os.environ.get("PPU_CI_DEEPGEMM_SEED_MODE"):
    values["PPU_CI_DEEPGEMM_SEED_MODE"] = seed_mode
stop_grace = os.environ.get("PPU_CI_POD_STOP_GRACE_SECONDS")
if stop_grace is not None and stop_grace != "":
    if not re.fullmatch(r"[0-9]+", stop_grace) or int(stop_grace) > 25:
        raise ValueError("invalid worker input")
    values["PPU_CI_POD_STOP_GRACE_SECONDS"] = stop_grace
if os.environ["TIER"] != "legacy":
    spec = PINNED_MODEL_REVISION_SPECS.get(os.environ["MODEL_KEY"])
    if spec is not None:
        revision_key, pinned_repo = spec
        revision = os.environ[revision_key]
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("expected a pinned model snapshot")
        values["PPU_CI_HF_MODEL_REVISION"] = revision
        values["PPU_CI_HF_MODEL_REVISION_REPO"] = pinned_repo
for key, value in values.items():
    if not value or "," in value or any(ord(char) < 32 for char in value):
        raise ValueError(f"missing or invalid worker input: {key}")
    if key.startswith("PPU_CI_") and key not in (
        "PPU_CI_BOARD",
        "PPU_CI_DEEPGEMM_SEED_MODE",
        "PPU_CI_SOURCE_SHA",
        "PPU_CI_RECIPE_IMAGE_KEY",
        "PPU_CI_HF_MODEL_REVISION",
        "PPU_CI_HF_MODEL_REVISION_REPO",
        "PPU_CI_SKIP_WHEEL_INSTALL",
        "PPU_CI_RECIPE_TREE_SHA256",
        "PPU_CI_POD_STOP_GRACE_SECONDS",
    ):
        if not PurePosixPath(value).is_absolute() or ".." in PurePosixPath(value).parts:
            raise ValueError("expected an absolute worker path")
print(json.dumps(values))
PY
    )
    export USER_ENV_JSON
    EXTRA_ENV=$(jq -r 'to_entries | map("\(.key)=\(.value)") | join(",")' <<< "$USER_ENV_JSON")

    # Persist finalized cleanup state BEFORE deleting .ppu-infra or emitting ready output.
    export PREPARE_COMPLETED=true JOB_NAME="" SOURCE_STAGE_DIR=""
    write_cleanup_state true
    persist_context
    write_fallback_meta

    # Remove .ppu-infra so cluster-run stage-source.sh never tars it into the worker source archive.
    rm -rf -- "$infra_root"
    phase cluster_submit

    # Mask every internal path, image ref, and log directory on fd 3 BEFORE writing outputs
    # so step headers in the downstream `uses: t-head/ci-infra/cluster-run@...` step stay private.
    for _secret_val in \
        "$INPUT_IMAGE" \
        "$EXPECTED_IMAGE_REPO" \
        "${PPU_CI_JIT_ROOT:-}" \
        "${INPUT_HOST_VOLUMES:-}" \
        "$log_dir" \
        "$raw" \
        "$root" \
        "$pod_root" \
        "$stage_root" \
        "${PPU_CI_K8S_STAGE_ROOT:-}" \
        "$PPU_CI_WORKER_ARTIFACT_DIR" \
        "${PPU_CI_HF_CACHE_ROOT:-}" \
        "${PPU_CI_GSM8K_PATH:-}" \
        "${PPU_CI_TARGET_MODEL_PATH:-}" \
        "${PPU_CI_EAGLE3_MODEL_PATH:-}" \
        "${PPU_CI_DFLASH_MODEL_PATH:-}" \
        "${PPU_CI_EVAL_CACHE:-}" \
        "${PPU_CI_SMALL_MODEL_PATH:-}"; do
        emit_mask "$_secret_val"
    done
    if [[ -n "${PPU_CI_HF_MODEL_REVISION_REPO:-}" ]]; then
        emit_mask "${PPU_CI_HF_MODEL_REVISION_REPO}"
    fi

    _delim="__PPU_OUT_$(od -An -N8 -tx1 /dev/urandom | tr -d ' \t\r\n')__"
    {
        printf 'launch_mode=%s\n' "$INPUT_LAUNCH_MODE"
        printf 'nnodes=%s\n' "$INPUT_NNODES"
        printf 'nproc_per_node=%s\n' "$INPUT_NPROC_PER_NODE"
        printf 'command=%s\n' "$INPUT_COMMAND"
        printf 'image=%s\n' "$INPUT_IMAGE"
        printf 'namespace=%s\n' "$INPUT_NAMESPACE"
        printf 'timeout_minutes=%s\n' "$INPUT_TIMEOUT_MINUTES"
        printf 'execution_timeout_minutes=%s\n' "${OUTPUT_EXEC_TIMEOUT_MINUTES:-}"
        printf 'host_volumes=%s\n' "${INPUT_HOST_VOLUMES:-}"
        printf 'extra_env=%s\n' "$EXTRA_ENV"
        printf 'source_dir=%s\n' "$INPUT_SOURCE_DIR"
        printf 'node_selector=%s\n' "$INPUT_NODE_SELECTOR"
        printf 'dmesg_policy=%s\n' "$INPUT_DMESG_POLICY"
        printf 'log_dir=%s\n' "$log_dir"
        printf 'container_options<<%s\n%s\n%s\n' "$_delim" "$CONTAINER_OPTIONS" "$_delim"
        printf 'ready=true\n'
    } >> "$GITHUB_OUTPUT"
    if [[ -n "$seed_worker_pod" ]]; then
        # This runner has Kubernetes read access. No API credential is needed
        # by the worker. Close the Actions output FD in the background process.
        handoff_seed_image "$seed_worker_pod" </dev/null >>"$raw/launcher.log" 2>&1 3>&- &
    fi
    exit 0
fi

# --finalize
public_summary=${PPU_PUBLIC_SUMMARY:?}
PREPARE_OUTCOME=${PREPARE_OUTCOME:-failure}
CLUSTER_OUTCOME=${CLUSTER_OUTCOME:-skipped}
WORKFLOW_CANCELLED=${WORKFLOW_CANCELLED:-false}
JOB_NAME=${CLUSTER_JOB_NAME:-}
INPUT_JOB_STATUS=${CLUSTER_JOB_STATUS:-}
queue_s=${CLUSTER_QUEUE_SECONDS:-}

if [[ ! -f "$context_file" || -L "$context_file" ]]; then
    if [[ ! -f "$cleanup_state" && -z "${JOB_NAME:-}" ]]; then
        write_cleanup_verified_marker no_cluster_resources || true
    fi
    echo "::error::Cluster prepare context missing; unable to finalize private evidence" >&2
    exit 1
fi

ctx_exports=$(python3 -I -B - "$context_file" <<'PY'
import json, re, shlex, sys
from pathlib import Path

doc = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
raw_fk = str(doc.get("fallback_key", "") or "")
fallback_key = raw_fk if (re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", raw_fk) and raw_fk != "_setup") else ""
fields = {
    "raw": str(doc["raw"]),
    "log_dir": str(doc.get("log_dir", "")),
    "stage_root": str(doc.get("stage_root", "")),
    "mode": str(doc["mode"]),
    "PREPARE_COMPLETED": "true" if bool(doc.get("prepare_completed", True)) else "false",
    "WORKER_POD_COUNT": str(int(doc.get("worker_pod_count", 1))),
    "INPUT_NNODES": str(int(doc.get("input_nnodes", 0))),
    "INPUT_NAMESPACE": str(doc.get("input_namespace", "ppu-sched")),
    "SKIP_WHEEL_INSTALL": str(doc.get("skip_wheel_install", "false")),
    "EXPECTED_IMAGE_REPO": str(doc.get("expected_image_repo", "")),
    "EXPECTED_IMAGE_DIGEST": str(doc.get("expected_image_digest", "")),
    "deepgemm_seed_publish": str(doc.get("deepgemm_seed_publish", "")),
    "RECIPE_TREE_SHA256": str(doc.get("recipe_tree_sha256", "")),
    "EXEC_TIMEOUT_MINUTES": str(doc.get("exec_timeout_minutes", "")),
    "QUEUE_TIMEOUT_MINUTES": str(doc.get("queue_timeout_minutes", "")),
    "CTX_RUN_ID": str(doc.get("run_id", "0")),
    "CTX_RUN_ATTEMPT": str(doc.get("run_attempt", "1")),
    "FALLBACK_KEY": fallback_key,
}
for k, v in fields.items():
    print(f"export {k}={shlex.quote(v)}")

policy_restore = [
    ("PPU_CI_K8S_HOST_SCRATCH_ROOT", "scratch_root", "has_scratch_root"),
    ("PPU_CI_PRIVATE_RESULTS_ROOT", "results_root", "has_results_root"),
    ("PPU_CI_LOG_ROOT", "log_root", "has_log_root"),
    ("PPU_CI_K8S_STAGE_ROOT", "stage_root_env", "has_stage_root_env"),
    ("PPU_CI_RUNTIME_IMAGE_TAG", "runtime_image_tag", "has_runtime_image_tag"),
    ("PPU_CI_RUNTIME_IMAGE_DIGEST", "runtime_image_digest", "has_runtime_image_digest"),
    ("PPU_CI_K8S_RUNTIME_DIGEST", "runtime_digest", "has_runtime_digest"),
    ("PPU_CI_RECIPE_IMAGE_REPO", "recipe_image_repo", "has_recipe_image_repo"),
    ("PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS", "allowed_image_repos", "has_allowed_image_repos"),
    ("PPU_CI_ALLOW_MULTINODE_HOST_ACCESS", "allow_multinode", "has_allow_multinode"),
]
for env_name, val_key, has_key in policy_restore:
    val = str(doc.get(val_key, ""))
    present = bool(doc.get(has_key, bool(val)))
    if present:
        print(f"export {env_name}={shlex.quote(val)}")
    else:
        print(f"unset {env_name}")
PY
)
eval "$ctx_exports"
export TIER="${TIER:-$mode}"
trap '[[ -n "${verified_pods_dir:-}" ]] && rm -rf -- "$verified_pods_dir" 2>/dev/null || true' EXIT

eff_run_id="${GITHUB_RUN_ID:-${CTX_RUN_ID:-0}}"
eff_run_attempt="${GITHUB_RUN_ATTEMPT:-${CTX_RUN_ATTEMPT:-1}}"
export GITHUB_RUN_ID="$eff_run_id"
export GITHUB_RUN_ATTEMPT="$eff_run_attempt"
LOCAL_STAGE_TARBALL=""
if [[ "$eff_run_id" =~ ^[1-9][0-9]*$ && "$eff_run_attempt" =~ ^[1-9][0-9]*$ ]]; then
    LOCAL_STAGE_TARBALL="/tmp/source-${eff_run_id}-${eff_run_attempt}.tar.gz"
fi

if [[ -z "${JOB_NAME:-}" && -f "$cleanup_state" && ! -L "$cleanup_state" ]]; then
    JOB_NAME=$(python3 -I -B - "$cleanup_state" <<'PY' 2>/dev/null || true
import json, re, sys
from pathlib import Path
val = str(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("job_name", ""))
if val and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val):
    print(val)
PY
    )
fi

if [[ -z "${JOB_NAME:-}" && -n "${log_dir:-}" && -d "$log_dir" && ! -L "$log_dir" ]]; then
    for _cand in "$log_dir"/*; do
        [[ -d "$_cand" && ! -L "$_cand" ]] || continue
        _base=$(basename -- "$_cand")
        [[ "$_base" == "_setup" ]] && continue
        if [[ "$_base" =~ ^[a-z0-9][a-z0-9-]{1,62}$ ]]; then
            JOB_NAME="$_base"
            break
        fi
    done
fi

SOURCE_STAGE_DIR=""
if [[ -n "${JOB_NAME:-}" && -n "${stage_root:-}" ]]; then
    SOURCE_STAGE_DIR="${stage_root%/}/${eff_run_id}-${eff_run_attempt}/${JOB_NAME}/source.tar.gz"
fi

state_sync_ok=true
if [[ -n "${JOB_NAME:-}" && -f "$cleanup_state" && ! -L "$cleanup_state" ]]; then
    if jq \
        --arg job_name "$JOB_NAME" \
        --arg source_stage_dir "$SOURCE_STAGE_DIR" \
        '. + {job_name:$job_name, source_stage_dir:$source_stage_dir}' \
        "$cleanup_state" > "${cleanup_state}.tmp.$$" 2>/dev/null &&
        mv -- "${cleanup_state}.tmp.$$" "$cleanup_state" 2>/dev/null; then
        state_sync_ok=true
    else
        rm -f -- "${cleanup_state}.tmp.$$" 2>/dev/null || true
        state_sync_ok=false
    fi
fi

if [[ -z "${FALLBACK_KEY:-}" ]]; then
    for _fk_src in "$cleanup_state" "$fallback_meta_file"; do
        [[ -f "$_fk_src" && ! -L "$_fk_src" ]] || continue
        FALLBACK_KEY=$(python3 -I -B - "$_fk_src" <<'PY' 2>/dev/null || true
import json, re, sys
from pathlib import Path
val = str(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")).get("fallback_key", "") or "")
if val and val != "_setup" and re.fullmatch(r"[a-z0-9][a-z0-9-]{1,62}", val):
    print(val)
PY
        )
        [[ -n "${FALLBACK_KEY:-}" ]] && break
    done
fi
if [[ -n "${JOB_NAME:-}" || -n "${FALLBACK_KEY:-}" ]]; then
    write_fallback_meta 2>/dev/null || true
fi

exec 3>&1 >> "$raw/launcher.log" 2>&1
export PPU_CI_ARTIFACT_DIR="$raw"

if [[ "$WORKFLOW_CANCELLED" == true || "$PREPARE_OUTCOME" == cancelled || "$CLUSTER_OUTCOME" == cancelled || "$INPUT_JOB_STATUS" == cancelled ]]; then
    INPUT_WORKFLOW_STATUS=cancelled
    rc=1
elif [[ "$PREPARE_OUTCOME" == success && "$CLUSTER_OUTCOME" == success && "$INPUT_JOB_STATUS" == succeeded ]]; then
    INPUT_WORKFLOW_STATUS=success
    rc=0
else
    INPUT_WORKFLOW_STATUS=failure
    rc=1
fi
export INPUT_WORKFLOW_STATUS

set +e
append_cluster_logs
if [[ "$PREPARE_OUTCOME" == success && -n "${JOB_NAME:-}" ]] &&
    [[ -s "$log_dir/$JOB_NAME/monitor.log" || -f "$raw/worker-phase.txt" ]]; then
    phase cluster_worker
fi
if ! collect_pod_statuses; then
    rc=1
    [[ "$mode" == legacy ]] || phase image_resolution
fi

if (( rc == 0 )); then
    [[ "$queue_s" =~ ^[0-9]+$ ]] || rc=1
    if (( rc == 0 )) && [[ "${QUEUE_TIMEOUT_MINUTES:-}" =~ ^[1-9][0-9]*$ ]] &&
        (( queue_s > QUEUE_TIMEOUT_MINUTES * 60 )); then
        echo "[finalize] [error] queue duration ${queue_s}s exceeded ${QUEUE_TIMEOUT_MINUTES}m budget"
        rc=1
        if [[ "$INPUT_WORKFLOW_STATUS" != cancelled ]]; then
            printf 'cluster_submit\n' > "$raw/worker-phase.txt" 2>/dev/null || true
            phase cluster_submit
        fi
    fi
    if (( rc == 0 )) && [[ "$mode" != legacy ]]; then
        phase image_resolution
        if ! record_runtime_image; then
            rc=1
        elif ! jq --argjson queue "$queue_s" '.queue_s = $queue' "$raw/results/summary.json" > "$raw/summary.tmp" ||
            ! mv -- "$raw/summary.tmp" "$raw/results/summary.json"; then
            rc=1
        fi
    fi
else
    if [[ "$mode" != legacy && ! -f "$raw/provenance.json" ]]; then
        record_runtime_image || true
    fi
fi

# Clean up live Pods (triggering SIGTERM partial-log & phase flush into $raw), Services,
# PodGroups, staging artifacts, and runner-local state BEFORE retain() and SHA256SUMS,
# without clobbering recipe-phase.txt on success.
cluster_clean_ok=true
local_cleanup_marker_source="orchestrator_trap"
if [[ -n "${JOB_NAME:-}" ]]; then
    if ! cleanup_cluster_and_staging; then
        cluster_clean_ok=false
        rc=1
        phase cleanup
    fi
else
    local_cleanup_marker_source="no_cluster_resources"
    if [[ -n "${LOCAL_STAGE_TARBALL:-}" ]]; then
        rm -f -- "$LOCAL_STAGE_TARBALL" 2>/dev/null || true
        if [[ -e "$LOCAL_STAGE_TARBALL" || -L "$LOCAL_STAGE_TARBALL" ]]; then
            cluster_clean_ok=false
        fi
    fi
    if [[ "$PREPARE_COMPLETED" == true ]] && [[ -z "${log_dir:-}" || ! -d "$log_dir" || -L "$log_dir" ]]; then
        cluster_clean_ok=false
    fi
    if [[ "$cluster_clean_ok" != true ]]; then
        rc=1
        phase cleanup
    fi
fi
if [[ "$cluster_clean_ok" == true ]]; then
    if ! finalize_local_cleanup "$local_cleanup_marker_source"; then
        cluster_clean_ok=false
        rc=1
        phase cleanup
    fi
fi

export RECIPE_OUTCOME=failure
if (( rc == 0 )); then
    export RECIPE_OUTCOME=success
elif [[ "$INPUT_WORKFLOW_STATUS" == cancelled ]]; then
    export RECIPE_OUTCOME=cancelled
fi

if (( rc == 0 )) && [[ -n "$deepgemm_seed_publish" ]]; then
    if [[ "$deepgemm_seed_publish" == *'{image-digest}'* ]]; then
        seed_digest=$(jq -r '.runtime_image' "$raw/provenance.json")
        if [[ "$seed_digest" =~ ^@sha256:([0-9a-f]{64})$ ]]; then
            deepgemm_seed_publish=${deepgemm_seed_publish/\{image-digest\}/${BASH_REMATCH[1]}}
        else
            deepgemm_seed_publish=""
        fi
    fi
    if [[ -n "$deepgemm_seed_publish" && -d "$raw/deepgemm-cache-export" ]] &&
        ! python3 -I -B "$SCRIPT_DIR/recipe_deepgemm_cache.py" --publish \
        "$raw/deepgemm-cache-export" "$deepgemm_seed_publish"; then
        echo 'DeepGEMM seed publication unavailable; Fast Sanity passed.'
    fi
fi

if [[ "$mode" == legacy ]]; then
    export PPU_LEGACY_RETAINED=true
    (
        cd "$raw" || exit 1
        find . -type d -exec chmod 700 '{}' +
        find . -type f -exec chmod 600 '{}' +
        sums=$(mktemp)
        find . -type f -print0 | sort -z | xargs -0 -r sha256sum > "$sums"
        mv -- "$sums" SHA256SUMS
    ) || { rc=1; export PPU_LEGACY_RETAINED=false; }
    (( rc == 0 )) && export RECIPE_OUTCOME=success || export RECIPE_OUTCOME=failure
    candidate=""
    if ! candidate=$(mktemp 2>/dev/null) ||
        ! python3 -I -B "$SCRIPT_DIR/recipe_report.py" "$candidate" 2>/dev/null; then
        echo "::error::Single-device evidence could not be published" >&3
        rc=1
    fi
    if [[ "${PPU_LEGACY_RETAINED:-false}" == true && "$cluster_clean_ok" == true ]]; then
        if ! write_archive_committed_marker 2>/dev/null || ! purge_archived_local_logs 2>/dev/null; then
            cluster_clean_ok=false
            rc=1
            [[ -z "$candidate" ]] || patch_candidate_cleanup_failure "$candidate" || true
        fi
    fi
    if [[ -z "$candidate" || ! -f "$candidate" ]] ||
        ! python3 -I -B "$SCRIPT_DIR/recipe_publish.py" "$candidate" \
            ppu-public/legacy.json "$public_summary" >&3 2>/dev/null; then
        echo "::error::Single-device evidence could not be published" >&3
        rc=1
    fi
    if [[ -n "$candidate" ]]; then
        rm -f -- "$candidate" 2>/dev/null || rc=1
    fi
    if (( rc != 0 )); then
        echo "::error::Legacy PPU cluster job failed" >&3
    fi
    exit "$rc"
fi

python3 -I -B "$SCRIPT_DIR/recipe_report.py" "$raw/public-candidate.json" || rc=1
if [[ -f "$raw/public-candidate.json" ]] && jq -e '.private_retention == true' "$raw/public-candidate.json" >/dev/null 2>&1; then
    if ! write_archive_committed_marker || ( [[ "$cluster_clean_ok" == true ]] && ! purge_archived_local_logs ); then
        if [[ "$cluster_clean_ok" == true ]]; then
            cluster_clean_ok=false
            rc=1
            phase cleanup
            patch_candidate_cleanup_failure "$raw/public-candidate.json" || true
        fi
    fi
fi
if [[ ! -f "$raw/public-candidate.json" ]] ||
    ! python3 -I -B "$SCRIPT_DIR/recipe_publish.py" "$raw/public-candidate.json" \
        ppu-public/recipe.json "$public_summary" >&3; then
    echo "::error::PPU cluster result could not be published" >&3
    rc=1
fi
exit "$rc"

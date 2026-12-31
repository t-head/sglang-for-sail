#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced by Fast Sanity or executed around one Light Perf benchmark.
_deepgemm_component=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

# /recipe-jit is a different mount for every attempt and model. Keep the
# in-container path stable across Pods for Ninja's absolute paths. Never
# adopt an existing directory (including a concurrent benchmark's workspace).
_deepgemm_private_workdir() {
    local parent=$1 rank=$2
    if [[ -n "$rank" ]] && mkdir -m 700 -- "$parent/worker-$rank" 2>/dev/null; then
        printf '%s\n' "$parent/worker-$rank"
    else
        mktemp -d "$parent/sglang-recipe-deepgemm.XXXXXX"
    fi
}

# All mounts have to agree on the basename used by operator_cache.workspace.
# A previous invocation may have left files on just one of the mounts.
_deepgemm_pod_workdir() {
    local parent=$1 rank=$2 primary op work attempt
    local -a created
    shift 2
    (( $# )) || return 1
    for ((attempt = 0; attempt < 3; attempt++)); do
        primary=$(_deepgemm_private_workdir "$parent/$1" "$rank") || return 1
        created=("$primary")
        for op in "${@:2}"; do
            work="$parent/$op/${primary##*/}"
            if ! mkdir -m 700 -- "$work" 2>/dev/null; then
                # Remove only empty directories claimed by this attempt.
                rmdir -- "${created[@]}" || :
                rank=""  # Retry with a random name on every mount.
                continue 2
            fi
            created+=("$work")
        done
        printf '%s\n' "$primary"
        return 0
    done
    echo 'Could not reserve a private workspace across operator mounts.' >&2
    return 1
}

deepgemm_worker_prepare() {
    flashinfer_relocated=""
    local cache_work candidate_cache cache_parent=${TMPDIR:-/tmp} rank=""
    local -a copy_args
    seed_stage="$source_dir/.ppu-deepgemm-seed${1:+/$1}"
    cache_export="$artifact_dir/deepgemm-cache-export${1:+/$1}"
    unset PPU_CI_DEEPGEMM_HITS PPU_CI_DEEPGEMM_INCOMPLETE
    seed_mode=${PPU_CI_DEEPGEMM_SEED_MODE:-}
    if [[ -n "$seed_mode" ]]; then
        local rtc="" triton="" flashinfer="" tilelang=""
        if [[ -f "$source_dir/.ppu-deepgemm-seed/POD" ]]; then
            rank=${PPU_CI_NODE_RANK:-0}
            [[ "$rank" =~ ^[0-9]+$ ]] || return 1
            local op work
            candidate_cache=""
            local -a operators
            IFS=, read -r -a operators < "$source_dir/.ppu-deepgemm-seed/OPERATORS" || return 1
            cache_parent=/recipe-jit
            for op in "${operators[@]}"; do
                case "$op" in deepgemm|rtc|triton|flashinfer|tilelang) ;; *) return 1 ;; esac
                [[ -d "$cache_parent/$op" && ! -L "$cache_parent/$op" ]] || return 1
            done
            local invocation="" slot
            export PPU_CI_FLASHINFER_IMAGE=""
            if [[ -f "$source_dir/.ppu-deepgemm-seed/IMAGE" ]]; then
                read -r PPU_CI_FLASHINFER_IMAGE < "$source_dir/.ppu-deepgemm-seed/IMAGE" || return 1
            fi
            if [[ "$seed_mode" == shared_update ]]; then
                read -r invocation < "$source_dir/.ppu-deepgemm-seed/INVOCATION" || return 1
                [[ "$invocation" =~ ^[0-9a-f]{32}$ ]] || return 1
                cache_export="$cache_parent/exports/$invocation/rank-$rank${1:+/$1}"
                # Reserve before running, even if this worker exports zero keys.
                # A second execution under the same launch receipt invalidates
                # the entire rank/case, including any earlier successful exports.
                slot="$cache_parent/${operators[0]}/${cache_export#"$cache_parent"/}"
                mkdir -p -- "${slot%/*}" || return 1
                if ! mkdir -- "$slot" 2>/dev/null; then
                    [[ -d "$slot" && ! -L "$slot" ]] || return 1
                    mkdir -- "$slot/.duplicate" 2>/dev/null || [[ -d "$slot/.duplicate" ]] || return 1
                    seed_mode=shared
                    echo 'Duplicate operator worker. Skipping cache publication.' >&2
                fi
            fi
            cache_work=$(_deepgemm_pod_workdir "$cache_parent" "$rank${1:+-$1}" "${operators[@]}") || return 1
            for op in "${operators[@]}"; do
                work="$cache_parent/$op/${cache_work##*/}"
                cleanup_dirs+=("$work")
                case "$op" in
                    deepgemm) candidate_cache=$work ;;
                    rtc) rtc=$work ;;
                    triton) triton=$work ;;
                    flashinfer) flashinfer=$work ;;
                    tilelang) tilelang=$work ;;
                esac
            done
            touch "$cache_work/POD" || return 1
        else
            cache_work=$(_deepgemm_private_workdir "$cache_parent" "$rank") || return 1
            cleanup_dirs+=("$cache_work")
            candidate_cache="$cache_work/deepgemm"
            rtc="$cache_work/rtc"
            triton="$cache_work/triton"
            flashinfer="$cache_work/flashinfer"
            tilelang="$cache_work/tilelang"
            mkdir -m 700 -- "$candidate_cache" || return 1
        fi
        copy_args=("$seed_stage" "$candidate_cache")
        if [[ "$seed_mode" == shared || "$seed_mode" == shared_update ]]; then
            operator_work=$cache_work
            # The offline bundle uses this absolute container path. Restrict
            # the alias to Pods and never accept a root from the snapshot.
            local alias_root=""
            if [[ -n "$flashinfer" && -f "$cache_work/POD" ]]; then
                alias_root=/tmp/axmerged
            fi
            PPU_CI_FLASHINFER_ALIAS_ROOT="$alias_root" \
                python3 -I -B "$_deepgemm_component/operator_cache.py" prepare \
                "$source_dir/.ppu-deepgemm-seed" "$operator_work" || echo 'Operator restore skipped.'
            if [[ -n "$rtc" && -f "$rtc/config/acompute.cfg" ]]; then
                export ALIPPU_CONFIG_PATH="$rtc/config"
            fi
            if [[ -n "$triton" && -d "$triton/cache" ]]; then
                export TRITON_CACHE_DIR="$triton/cache"
            fi
            if [[ -n "$flashinfer" && -d "$flashinfer/cache" ]]; then
                # FlashInfer appends .cache/flashinfer to the workspace base.
                export FLASHINFER_WORKSPACE_BASE="$flashinfer/cache"
                # Rename on one filesystem via the scratch mount. Access the
                # very same files via the real offline build prefix inside the Pod.
                local import_root="${flashinfer%/*}/offline"
                if [[ -n "$alias_root" && -f "$flashinfer/USE_BUILD_PATH" &&
                      "$alias_root" -ef "$import_root" && ! -L "$import_root" &&
                      -d "$import_root/native" && ! -L "$import_root/native" ]]; then
                    mv -T -- "$flashinfer/cache" "$import_root/native/flashinfer" || return 1
                    flashinfer_relocated="$flashinfer"
                    export FLASHINFER_WORKSPACE_BASE="$alias_root/native/flashinfer"
                fi
            fi
            if [[ -n "$tilelang" && -d "$tilelang/cache" ]]; then
                export TILELANG_CACHE_DIR="$tilelang/cache"
                export TILELANG_TMP_DIR="$tilelang/tmp"
                mkdir -p -- "$TILELANG_TMP_DIR"
            fi
            if [[ -n "$candidate_cache" ]]; then
                export SGLANG_DG_CACHE_DIR="$candidate_cache"
                export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
            fi
            return 0
        fi
        if [[ "$seed_mode" == record || "$seed_mode" == private ]] ||
            python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" "${copy_args[@]}"; then
            if [[ "$seed_mode" == record || "$seed_mode" == refresh ]]; then
                export PPU_CI_DEEPGEMM_HITS="$cache_work/hits.json"
                export PPU_CI_DEEPGEMM_INCOMPLETE="$cache_work/usage-incomplete"
            fi
            export SGLANG_DG_CACHE_DIR="$candidate_cache"
            export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
        else
            # Never export the node-local fallback cache after a failed restore.
            seed_mode=""
        fi
    fi
}

deepgemm_worker_run() {
    local workload_rc=0
    python3 -I -B "$_deepgemm_component/worker.py" "$@" || workload_rc=$?
    local -a export_args=(export)
    # Release the build path even on failure so later cases can claim it.
    # Leave shared files and the other workers' scratch untouched.
    if [[ -n "${flashinfer_relocated:-}" ]]; then
        local native="${flashinfer_relocated%/*}/offline/native"
        if mv -T -- "$native/flashinfer" "$flashinfer_relocated/cache"; then
            rmdir -- "$native" || echo 'FlashInfer workspace cleanup skipped.' >&2
            export FLASHINFER_WORKSPACE_BASE="$flashinfer_relocated/cache"
            flashinfer_relocated=""
        else
            echo 'FlashInfer workspace move failed. Skipping FlashInfer export.' >&2
            export_args+=(--skip-flashinfer)
        fi
    fi
    if (( workload_rc != 0 )); then
        return "$workload_rc"
    fi
    if [[ "$seed_mode" == shared_update ]]; then
        python3 -I -B "$_deepgemm_component/operator_cache.py" "${export_args[@]}" \
            "$operator_work" "$cache_export" || echo 'Operator export skipped.'
        return 0
    elif [[ "$seed_mode" == record || "$seed_mode" == refresh ]]; then
        if [[ -e "$PPU_CI_DEEPGEMM_INCOMPLETE" ]]; then
            echo 'DeepGEMM case usage incomplete. Skipping cache export.'
            return 0
        fi
        export_args=(--export --hits "$PPU_CI_DEEPGEMM_HITS")
        if [[ "$seed_mode" == refresh ]]; then
            export_args+=(--baseline "$seed_stage")
        fi
    else
        return 0
    fi
    mkdir -p -- "${cache_export%/*}" || return 0
    python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" "${export_args[@]}" \
        "$DG_JIT_CACHE_DIR" "$cache_export" || echo 'DeepGEMM export skipped.'
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    source_dir=${PPU_CI_RECIPE_SOURCE_DIR:-/source}
    artifact_dir=${PPU_CI_ARTIFACT_DIR:-/artifacts}
    cleanup_dirs=()
    trap 'if (( ${#cleanup_dirs[@]} )); then rm -rf -- "${cleanup_dirs[@]}"; fi' EXIT
    case_id=$1
    shift
    [[ "$case_id" =~ ^[a-z0-9][a-z0-9_-]{0,127}$ ]] || exit 2
    read -r PPU_CI_DEEPGEMM_SEED_MODE < "$source_dir/.ppu-deepgemm-seed/$case_id/MODE" || exec "$@"
    deepgemm_worker_prepare "$case_id"
    if [[ -z "$seed_mode" && -n "${DG_JIT_CACHE_DIR:-}" ]]; then
        mkdir -p -- "$DG_JIT_CACHE_DIR"
    fi
    deepgemm_worker_run -- "$@"
fi

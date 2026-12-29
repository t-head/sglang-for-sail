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

deepgemm_worker_prepare() {
    local cache_work candidate_cache cache_parent=${TMPDIR:-/tmp} rank=""
    local -a copy_args
    seed_stage="$source_dir/.ppu-deepgemm-seed${1:+/$1}"
    cache_export="$artifact_dir/deepgemm-cache-export${1:+/$1}"
    unset PPU_CI_DEEPGEMM_HITS PPU_CI_DEEPGEMM_INCOMPLETE
    seed_mode=${PPU_CI_DEEPGEMM_SEED_MODE:-}
    if [[ -n "$seed_mode" ]]; then
        if [[ -f "$source_dir/.ppu-deepgemm-seed/POD" ]]; then
            rank=${PPU_CI_NODE_RANK:-0}
            [[ "$rank" =~ ^[0-9]+$ ]] || return 1
            cache_parent=/recipe-jit
            cache_export="$cache_parent/exports/rank-$rank${1:+/$1}"
        fi
        cache_work=$(_deepgemm_private_workdir "$cache_parent" "$rank") || return 1
        cleanup_dirs+=("$cache_work")
        candidate_cache="$cache_work/deepgemm"
        mkdir -m 700 -- "$candidate_cache" || return 1
        copy_args=("$seed_stage" "$candidate_cache")
        if [[ "$seed_mode" == shared || "$seed_mode" == shared_update ]]; then
            operator_work=$cache_work
            python3 -I -B "$_deepgemm_component/operator_cache.py" prepare \
                "$source_dir/.ppu-deepgemm-seed" "$operator_work" || echo 'Operator restore skipped.'
            if [[ -f "$operator_work/rtc/config/acompute.cfg" ]]; then
                export ALIPPU_CONFIG_PATH="$operator_work/rtc/config"
            fi
            if [[ -d "$operator_work/triton/cache" ]]; then
                export TRITON_CACHE_DIR="$operator_work/triton/cache"
            fi
            if [[ -d "$operator_work/flashinfer/cache" ]]; then
                # FlashInfer appends .cache/flashinfer to the workspace base.
                export FLASHINFER_WORKSPACE_BASE="$operator_work/flashinfer/cache"
            fi
            if [[ -d "$operator_work/tilelang/cache" ]]; then
                export TILELANG_CACHE_DIR="$operator_work/tilelang/cache"
                export TILELANG_TMP_DIR="$operator_work/tilelang/tmp"
                mkdir -p -- "$TILELANG_TMP_DIR"
            fi
            export SGLANG_DG_CACHE_DIR="$candidate_cache"
            export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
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
    python3 -I -B "$_deepgemm_component/worker.py" "$@" || return $?
    local -a export_args
    if [[ "$seed_mode" == shared_update ]]; then
        python3 -I -B "$_deepgemm_component/operator_cache.py" export \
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

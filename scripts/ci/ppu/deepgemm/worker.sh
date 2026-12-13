#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced by Fast Sanity or executed around one Light Perf benchmark.
_deepgemm_component=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

deepgemm_worker_prepare() {
    local cache_work candidate_cache
    unset PPU_CI_DEEPGEMM_HITS
    seed_mode=${PPU_CI_DEEPGEMM_SEED_MODE:-}
    if [[ -n "$seed_mode" ]]; then
        cache_work=$(mktemp -d "${TMPDIR:-/tmp}/sglang-recipe-deepgemm.XXXXXX")
        cleanup_dirs+=("$cache_work")
        candidate_cache="$cache_work/deepgemm"
        if [[ "$seed_mode" == record ]] ||
            python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" \
                "$source_dir/.ppu-deepgemm-seed" "$candidate_cache"; then
            if [[ "$seed_mode" == record || "$seed_mode" == refresh ]]; then
                export PPU_CI_DEEPGEMM_HITS="$cache_work/hits.json"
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
    python3 -I -B "$_deepgemm_component/worker.py" "$@"
    if [[ "$seed_mode" == record || "$seed_mode" == refresh ]]; then
        local export_args=(--export --hits "$PPU_CI_DEEPGEMM_HITS")
        if [[ "$seed_mode" == refresh ]]; then
            export_args+=(--baseline "$source_dir/.ppu-deepgemm-seed")
        fi
        python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" "${export_args[@]}" \
            "$DG_JIT_CACHE_DIR" "$artifact_dir/deepgemm-cache-export" || true
    fi
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    source_dir=${PPU_CI_RECIPE_SOURCE_DIR:-/source}
    artifact_dir=${PPU_CI_ARTIFACT_DIR:-/artifacts}
    cleanup_dirs=()
    trap 'if (( ${#cleanup_dirs[@]} )); then rm -rf -- "${cleanup_dirs[@]}"; fi' EXIT
    deepgemm_worker_prepare
    mkdir -p -- "$DG_JIT_CACHE_DIR"
    deepgemm_worker_run -- "$@"
fi

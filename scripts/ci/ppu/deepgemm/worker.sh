#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Sourced by Fast Sanity or executed around one Light Perf benchmark.
_deepgemm_component=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

deepgemm_worker_prepare() {
    local cache_work candidate_cache cache_parent=${TMPDIR:-/tmp}
    local -a copy_args
    seed_stage="$source_dir/.ppu-deepgemm-seed${1:+/$1}"
    cache_export="$artifact_dir/deepgemm-cache-export${1:+/$1}"
    unset PPU_CI_DEEPGEMM_HITS PPU_CI_DEEPGEMM_INCOMPLETE
    seed_mode=${PPU_CI_DEEPGEMM_SEED_MODE:-}
    if [[ -n "$seed_mode" ]]; then
        if [[ -f "$source_dir/.ppu-deepgemm-seed/POD" ]]; then
            local rank=${PPU_CI_NODE_RANK:-0}
            [[ "$rank" =~ ^[0-9]+$ ]] || return 1
            cache_parent=/recipe-jit
            cache_export="$cache_parent/exports/rank-$rank${1:+/$1}"
        fi
        cache_work=$(mktemp -d "$cache_parent/sglang-recipe-deepgemm.XXXXXX") || return 1
        cleanup_dirs+=("$cache_work")
        candidate_cache="$cache_work/deepgemm"
        mkdir -m 700 -- "$candidate_cache" || return 1
        copy_args=("$seed_stage" "$candidate_cache")
        if [[ "$seed_mode" == shared || "$seed_mode" == shared_update ]]; then
            seed_stage="$cache_work/baseline"
            copy_args=(--seed-shared --baseline "$seed_stage" "$source_dir/.ppu-deepgemm-seed" "$candidate_cache")
        fi
        if [[ "$seed_mode" == record || "$seed_mode" == private ]] ||
            python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" "${copy_args[@]}"; then
            if [[ "$seed_mode" == record || "$seed_mode" == refresh ]]; then
                export PPU_CI_DEEPGEMM_HITS="$cache_work/hits.json"
                export PPU_CI_DEEPGEMM_INCOMPLETE="$cache_work/usage-incomplete"
            fi
            if [[ "$seed_mode" == shared_update && "${TIER:-}" == model_sanity ]]; then
                export PPU_CI_DEEPGEMM_HITS="$artifact_dir/dg-observed.json"
            fi
            export SGLANG_DG_CACHE_DIR="$candidate_cache"
            export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
        elif [[ "$seed_mode" == shared || "$seed_mode" == shared_update ]]; then
            # Never use a partial copy or export from a failed restore.
            seed_mode=private
            export SGLANG_DG_CACHE_DIR="$cache_work/empty"
            export DG_JIT_CACHE_DIR="$SGLANG_DG_CACHE_DIR" DG_CACHE_DIR="$SGLANG_DG_CACHE_DIR"
            mkdir -m 700 -- "$SGLANG_DG_CACHE_DIR" || return 1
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
        if [[ -n "${PPU_CI_DEEPGEMM_HITS:-}" ]]; then
            python3 -IB - "$_deepgemm_component" "$DG_JIT_CACHE_DIR" "$seed_stage" "$artifact_dir" <<'VERIFY'
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from recipe_deepgemm_cache import keys,snapshot
cache,stage,out=map(Path,sys.argv[2:])
prior=snapshot(stage)
hits=set(json.loads((out/"dg-observed.json").read_text()))
added=keys(cache)-prior
assert hits<=prior
sig=lambda ks:hashlib.sha256("\n".join(sorted(ks)).encode()).hexdigest()
(out/"dg-counts.json").write_text(json.dumps(dict(restored=len(prior),used=len(hits),compiled=len(added),hits_sig=sig(hits),all_sig=sig(hits|added))))
VERIFY
        fi
        export_args=(--export-delta --baseline "$seed_stage")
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

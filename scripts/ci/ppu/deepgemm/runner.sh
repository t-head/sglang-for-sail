# SPDX-License-Identifier: Apache-2.0
# Sourced by the trusted Recipe runner.
_deepgemm_component=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

_deepgemm_snapshot_mode() {
    local target=$1 fallback=$2 stage=$3 can_publish=$4 source=$1
    [[ ! -L "$target" ]] || return 0
    # A lock alone is not a committed snapshot. CURRENT may legitimately be empty.
    if [[ ! -e "$target/CURRENT" && ! -L "$target/CURRENT" &&
          ! -e "$target/cache" && ! -L "$target/cache" ]]; then
        source=$fallback
    fi
    if [[ -d "$source" && ! -L "$source" ]]; then
        if (umask 077; mkdir -- "$stage" &&
            python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" --restore "$source" "$stage" >&3); then
            if [[ "$can_publish" == true ]]; then echo refresh; else echo restore; fi
        else
            rm -rf -- "$stage"
        fi
    elif [[ "$can_publish" == true && ! -e "$source" && ! -L "$source" ]]; then
        echo record
    fi
}

deepgemm_prepare() {
    local mode=$1 root=$2
    local scope base_scope="" case_path target fallback="" stage worker_component
    local can_publish=false case_id case_mode seed_mode publish=""
    local -a case_ids
    [[ "$mode" == fast_sanity || "$mode" == light_perf ]] || return 0
    [[ "$RECIPE_NNODES" == 1 && "$EXPECTED_IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ &&
       "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ && "$PPU_CI_BOARD" =~ ^[A-Za-z0-9-]+$ &&
       "$RECIPE_PPU_COUNT" =~ ^[0-9]+$ ]] || return 0
    local shared_mode=""
    if [[ -n "${PPU_CI_DEEPGEMM_SNAPSHOT_ROOT:-}" ]]; then
        # All jobs, including protected pushes, are read-only consumers.
        # The offline publisher has separate credentials and never sees PR output.
        shared_mode=private
        scope=""
    else
        scope=$(python3 -I -B "$_deepgemm_component/recipe_deepgemm_dispatch.py") || return 0
        [[ -n "$scope" ]] || return 0
        if [[ "$scope" == dispatch/* ]]; then
            base_scope=$(python3 -I -B "$_deepgemm_component/recipe_deepgemm_dispatch.py" --protected-scope) || return 0
            can_publish=true
        elif [[ "$GITHUB_EVENT_NAME" == push && "${GITHUB_REF_PROTECTED:-}" == true &&
                "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]]; then
            can_publish=true
        fi
    fi
    case_path="${EXPECTED_IMAGE_DIGEST#sha256:}/$PPU_CI_BOARD/$RECIPE_PPU_COUNT/$MODEL_KEY"
    stage="$GITHUB_WORKSPACE/.ppu-deepgemm-seed"
    worker_component="$GITHUB_WORKSPACE/.ppu-deepgemm-runtime"
    [[ ! -e "$stage" && ! -L "$stage" &&
       ! -e "$worker_component" && ! -L "$worker_component" ]] || return 0
    if [[ "$mode" == light_perf ]]; then
        # The planner supplies the policy's case IDs. Validate them before using them as paths.
        [[ "${PPU_CI_LIGHT_PERF_CASE_IDS:-}" =~ ^[a-z0-9][a-z0-9_-]{0,127}([\ ][a-z0-9][a-z0-9_-]{0,127})*$ ]] || return 0
        read -r -a case_ids <<< "$PPU_CI_LIGHT_PERF_CASE_IDS"
        case_path="light_perf/$case_path"
    fi
    if [[ -n "$shared_mode" ]]; then
        # Stage one verified snapshot per job. Workers copy it into separate JIT dirs.
        mkdir -m 700 -- "$stage" || return 1
        if python3 -I -B "$_deepgemm_component/deepgemm_snapshot.py" \
            --root "$PPU_CI_DEEPGEMM_SNAPSHOT_ROOT" --sdk "${PPU_CI_DEEPGEMM_SDK:-}" \
            --version "${PPU_CI_DEEPGEMM_VERSION:-}" --board "$PPU_CI_BOARD" \
            "$stage/.shared" >&3; then
            shared_mode=shared
        fi
    fi
    target="$root/.deepgemm-seeds-v2/$scope/$case_path"
    if [[ -n "$base_scope" ]]; then
        fallback="$root/.deepgemm-seeds-v2/$base_scope/$case_path"
    fi
    if [[ "$mode" == light_perf ]]; then
        [[ -n "$shared_mode" ]] || mkdir -m 700 -- "$stage" || return 1
        for case_id in "${case_ids[@]}"; do
            echo "DeepGEMM preparing case=$case_id" >&3
            case_mode=$shared_mode
            if [[ -z "$case_mode" ]]; then
                case_mode=$(_deepgemm_snapshot_mode "$target/$case_id" "${fallback:+$fallback/$case_id}" "$stage/$case_id" "$can_publish")
            fi
            mkdir -p -- "$stage/$case_id" || return 1
            printf '%s\n' "${case_mode:-private}" > "$stage/$case_id/MODE" || return 1
        done
        seed_mode=per_case
        if [[ "$can_publish" == true ]]; then publish=$target; fi
    elif [[ -n "$shared_mode" ]]; then
        seed_mode=$shared_mode
    else
        seed_mode=$(_deepgemm_snapshot_mode "$target" "$fallback" "$stage" "$can_publish")
        case "$seed_mode" in
            record|refresh) publish=$target ;;
        esac
    fi
    if [[ -n "$seed_mode" ]]; then
        mkdir -m 700 -- "$worker_component" || return 1
        cp -- "$_deepgemm_component"/{worker.sh,worker.py,recipe_deepgemm_cache.py,recipe_deepgemm_dispatch.py,recipe_deepgemm_usage.py} "$worker_component/" || return 1
        PPU_CI_DEEPGEMM_SEED_MODE=$seed_mode
        deepgemm_seed_publish=$publish
    fi
}

_deepgemm_publish_snapshot() {
    local baseline=$1 incoming=$2 target=$3 token=$4
    [[ -d "$incoming" ]] || return 0
    if ! PPU_CI_REF_TOKEN="$token" python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" \
        --publish --baseline "$baseline" "$incoming" "$target" >&3; then
        echo 'DeepGEMM seed publication unavailable. Recipe passed.' >&3
    fi
}

deepgemm_finalize() {
    local rc=$1 raw=$2 token=$3 stage="$GITHUB_WORKSPACE/.ppu-deepgemm-seed"
    local case_id case_mode
    local -a case_ids
    (( rc == 0 )) && [[ -n "$deepgemm_seed_publish" ]] || return 0
    if [[ "${TIER:-}" == light_perf ]]; then
        # Only publish cases present in the checked result and prepared by the trusted runner.
        read -r -a case_ids <<< "$PPU_CI_LIGHT_PERF_CASE_IDS"
        for case_id in "${case_ids[@]}"; do
            [[ "$case_id" =~ ^[a-z0-9][a-z0-9_-]{0,127}$ ]] || continue
            read -r case_mode < "$stage/$case_id/MODE" || continue
            [[ "$case_mode" == record || "$case_mode" == refresh ]] || continue
            jq -e --arg id "$case_id" '.case_status[$id] == true' "$raw/public-candidate.json" >/dev/null || continue
            echo "DeepGEMM publishing case=$case_id" >&3
            _deepgemm_publish_snapshot "$stage/$case_id" "$raw/deepgemm-cache-export/$case_id" "$deepgemm_seed_publish/$case_id" "$token"
        done
    else
        _deepgemm_publish_snapshot "$stage" "$raw/deepgemm-cache-export" "$deepgemm_seed_publish" "$token"
    fi
}

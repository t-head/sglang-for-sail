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

# Check the tested commit in both trusted runner phases. The default branch
# can dispatch Nightly against a different branch, so its SHA is not proof.
_deepgemm_shared_target() {
    [[ -z "${PPU_CI_EXTERNAL_WHEEL:-}" && "${PPU_CI_SOURCE_SHA:-}" =~ ^[0-9a-f]{40}$ &&
       "${PPU_CI_DEEPGEMM_PROTECTED_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]] || return 1
    case "${GITHUB_EVENT_NAME:-}" in
        push)
            [[ "${GITHUB_REF_PROTECTED:-}" == true && "${GITHUB_REF:-}" == refs/heads/?* &&
               "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]] || return 1
            ;;
        schedule|workflow_dispatch) ;;
        *) return 1 ;;
    esac
    [[ ( "${PPU_CI_DEEPGEMM_PODS:-}" == true || -d "${PPU_CI_OPERATOR_CACHE_ROOT:-}" ) &&
       "${EXPECTED_IMAGE_DIGEST:-}" =~ ^sha256:[0-9a-f]{64}$ ]] || return 1
    printf '%s/%s/%s\n' "$PPU_CI_OPERATOR_CACHE_ROOT" "$PPU_CI_BOARD" "$EXPECTED_IMAGE_DIGEST"
}

deepgemm_prepare() {
    export PPU_CI_CACHE_INVOCATION=""
    local mode=$1 root=$2
    local scope base_scope="" case_path target fallback="" stage worker_component
    local can_publish=false case_id case_mode seed_mode publish=""
    local -a case_ids
    if [[ -n "${PPU_CI_OPERATOR_CACHE_ROOT:-}" ]]; then
        case "$mode" in
            fast_sanity|model_sanity|e2e_perf) ;;
            light_perf) [[ "$RECIPE_NNODES" == 1 ]] || return 0 ;;
            *) return 0 ;;
        esac
    else
        [[ "$RECIPE_NNODES" == 1 && ( "$mode" == fast_sanity || "$mode" == light_perf ) ]] || return 0
    fi
    [[ "$RECIPE_NNODES" =~ ^[1-9][0-9]*$ && "$EXPECTED_IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ &&
       "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ && "$PPU_CI_BOARD" =~ ^[A-Za-z0-9-]+$ &&
       "$RECIPE_PPU_COUNT" =~ ^[0-9]+$ ]] || return 0
    local shared_mode="" shared_target
    if [[ -n "${PPU_CI_OPERATOR_CACHE_ROOT:-}" ]]; then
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
        # Only pass the mount location. The Pod resolves its own build before JIT.
        mkdir -m 700 -- "$stage" || return 1
        if [[ "$PPU_CI_OPERATOR_CACHE_ROOT" == /* && "$PPU_CI_OPERATOR_CACHE_ROOT" != *[$'\r\n']* ]]; then
            printf '%s\n' "$PPU_CI_OPERATOR_CACHE_ROOT" > "$stage/ROOT" || return 1
            local operators=deepgemm
            if [[ "${PPU_CI_DEEPGEMM_PODS:-}" == true ]]; then
                operators=${PPU_CI_OPERATOR_CACHES:-deepgemm}
                local scratch
                scratch=$(TIER="$mode" python3 -I -B "$_deepgemm_component/snapshot_pod.py" worker) || return 1
                # Only this worker's scratch is writable. The backend supplies the
                # read-only root and the runner separately mounts recipe evidence.
                export INPUT_HOST_VOLUMES="$scratch"
                printf '%s\n' operator-mounts > "$stage/POD" || return 1
                printf '%s\n' "$EXPECTED_IMAGE_DIGEST" > "$stage/IMAGE" || return 1
            fi
            printf '%s\n' "$operators" > "$stage/OPERATORS" || return 1
            shared_mode=shared
            if shared_target=$(_deepgemm_shared_target); then
                if [[ "${PPU_CI_DEEPGEMM_PODS:-}" == true ]]; then
                    # Bind the worker's exports to the trusted launcher receipt.
                    PPU_CI_CACHE_INVOCATION=$(python3 -I -B -c 'import uuid; print(uuid.uuid4().hex)') || return 1
                    printf '%s\n' "$PPU_CI_CACHE_INVOCATION" > "$stage/INVOCATION" || return 1
                fi
                shared_mode=shared_update
                publish="shared:$shared_target"
            fi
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
        cp -- "$_deepgemm_component"/{worker.sh,worker.py,operator_snapshot.py,native_cache.py,operator_cache.py,recipe_deepgemm_cache.py,recipe_deepgemm_dispatch.py,recipe_deepgemm_usage.py} "$worker_component/" || return 1
        PPU_CI_DEEPGEMM_SEED_MODE=$seed_mode
        deepgemm_seed_publish=$publish
    fi
}

_deepgemm_publish_case() {
    local stage=$1 raw=$2 token=$3 suffix=${4:+/$4}
    local incoming="$raw/deepgemm-cache-export$suffix"
    [[ -d "$incoming" && ! -L "$incoming" ]] || return 0
    if [[ "$deepgemm_seed_publish" == shared:* ]]; then
        if ! (umask 022; python3 -I -B "$_deepgemm_component/operator_cache.py" \
            publish "$incoming" "$PPU_CI_OPERATOR_CACHE_ROOT" >&3); then
            echo 'DeepGEMM shared publication unavailable. Recipe passed.' >&3
        fi
    elif ! PPU_CI_REF_TOKEN="$token" python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" \
        --publish --baseline "$stage$suffix" "$incoming" "$deepgemm_seed_publish$suffix" >&3; then
        echo 'DeepGEMM seed publication unavailable. Recipe passed.' >&3
    fi
}

deepgemm_finalize() {
    local rc=$1 raw=$2 token=$3 stage="$GITHUB_WORKSPACE/.ppu-deepgemm-seed"
    local case_id case_mode shared_target rank
    local -a case_ids
    (( rc == 0 )) && [[ -n "$deepgemm_seed_publish" ]] || return 0
    if [[ "$deepgemm_seed_publish" == shared:* ]]; then
        # A dedicated Pod publishes from checked evidence after the matrix.
        [[ "${PPU_CI_DEEPGEMM_PODS:-}" != true ]] || return 0
        shared_target=$(_deepgemm_shared_target) || return 0
        [[ "$deepgemm_seed_publish" == "shared:$shared_target" ]] || return 0
    fi
    if [[ "${TIER:-}" == light_perf ]]; then
        # Only publish cases present in the checked result and prepared by the trusted runner.
        read -r -a case_ids <<< "$PPU_CI_LIGHT_PERF_CASE_IDS"
        for case_id in "${case_ids[@]}"; do
            [[ "$case_id" =~ ^[a-z0-9][a-z0-9_-]{0,127}$ ]] || continue
            read -r case_mode < "$stage/$case_id/MODE" || continue
            if [[ "$deepgemm_seed_publish" == shared:* ]]; then
                [[ "$case_mode" == shared_update ]] || continue
            else
                [[ "$case_mode" == record || "$case_mode" == refresh ]] || continue
            fi
            jq -e --arg id "$case_id" '.case_status[$id] == true' "$raw/public-candidate.json" >/dev/null || continue
            echo "DeepGEMM publishing case=$case_id" >&3
            _deepgemm_publish_case "$stage" "$raw" "$token" "$case_id"
        done
    else
        _deepgemm_publish_case "$stage" "$raw" "$token"
        if [[ "$deepgemm_seed_publish" == shared:* ]]; then
            # Cluster Run puts rank 0 in raw and other ranks in isolated subdirectories.
            for ((rank=1; rank<${WORKER_POD_COUNT:-1}; rank++)); do
                _deepgemm_publish_case "$stage" "$raw/ranks/rank-$rank" "$token"
            done
        fi
    fi
}

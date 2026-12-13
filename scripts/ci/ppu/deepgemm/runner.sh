# SPDX-License-Identifier: Apache-2.0
# Sourced by the trusted Recipe runner.
_deepgemm_component=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

deepgemm_prepare() {
    local mode=$1 root=$2
    local seed_scope seed_root seed_case seed_target seed_path seed_stage
    local protected_scope can_publish tier_path=""
    case "$mode" in
        fast_sanity) ;;
        light_perf)
            [[ "$MODEL_KEY" == glm-5.3-flash ]] || return 0
            tier_path="light_perf/prefill/"
            ;;
        *) return 0 ;;
    esac
    if [[ "$RECIPE_NNODES" == 1 &&
          "$EXPECTED_IMAGE_DIGEST" =~ ^sha256:[0-9a-f]{64}$ &&
          "$MODEL_KEY" =~ ^[a-z0-9][a-z0-9.-]*$ &&
          "$PPU_CI_BOARD" =~ ^[A-Za-z0-9-]+$ && "$RECIPE_PPU_COUNT" =~ ^[0-9]+$ ]]; then
        seed_scope=""
        case "${GITHUB_EVENT_NAME:-}" in
            push|workflow_dispatch|pull_request_target)
                seed_scope=$(python3 -I -B "$_deepgemm_component/recipe_deepgemm_dispatch.py") || seed_scope=""
                ;;
        esac
        if [[ -n "$seed_scope" ]]; then
            # Within a pinned runtime and board, DeepGEMM checks each JIT
            # artifact against the generated kernel and compiler signature.
            seed_root="$root/.deepgemm-seeds-v2"
            seed_case="$tier_path${EXPECTED_IMAGE_DIGEST#sha256:}/$PPU_CI_BOARD/$RECIPE_PPU_COUNT/$MODEL_KEY"
            seed_target="$seed_root/$seed_scope/$seed_case"
            seed_path="$seed_target"
            # A failed first publish can leave only its lock. A committed empty
            # snapshot has CURRENT, while legacy snapshots have a cache directory.
            if [[ "$seed_scope" == dispatch/* && ! -L "$seed_target" &&
                  ! -e "$seed_target/CURRENT" && ! -L "$seed_target/CURRENT" &&
                  ! -e "$seed_target/cache" && ! -L "$seed_target/cache" ]]; then
                protected_scope=$(python3 -I -B "$_deepgemm_component/recipe_deepgemm_dispatch.py" --protected-scope) || protected_scope=""
                if [[ -n "$protected_scope" ]]; then
                    seed_path="$seed_root/$protected_scope/$seed_case"
                else
                    seed_path=""
                fi
            fi
            seed_stage="$GITHUB_WORKSPACE/.ppu-deepgemm-seed"
            can_publish=false
            if [[ "$seed_scope" == dispatch/* ]] ||
                [[ "$GITHUB_EVENT_NAME" == push && "${GITHUB_REF_PROTECTED:-}" == true &&
                   "${GITHUB_SHA:-}" == "$PPU_CI_SOURCE_SHA" ]]; then
                can_publish=true
            fi
            if [[ ! -e "$seed_stage" && ! -L "$seed_stage" && ! -L "$seed_path" ]]; then
                if [[ -d "$seed_path" ]]; then
                    if (umask 077; mkdir -- "$seed_stage" &&
                        python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" --restore "$seed_path" "$seed_stage" >&3); then
                        PPU_CI_DEEPGEMM_SEED_MODE=restore
                        if [[ "$can_publish" == true ]]; then
                            PPU_CI_DEEPGEMM_SEED_MODE=refresh
                        fi
                    else
                        rm -rf -- "$seed_stage"
                    fi
                elif [[ "$can_publish" == true && ! -e "$seed_path" ]]; then
                    PPU_CI_DEEPGEMM_SEED_MODE=record
                fi
                case "$PPU_CI_DEEPGEMM_SEED_MODE" in
                    record|refresh) deepgemm_seed_publish="$seed_target" ;;
                esac
            fi
        fi
    fi
    if [[ -n "$PPU_CI_DEEPGEMM_SEED_MODE" ]]; then
        # The candidate cannot supply or redirect this reserved worker path.
        local worker_component="$GITHUB_WORKSPACE/.ppu-deepgemm-runtime"
        mkdir -m 700 -- "$worker_component"
        cp -- "$_deepgemm_component"/{worker.sh,worker.py,recipe_deepgemm_cache.py,recipe_deepgemm_dispatch.py,recipe_deepgemm_usage.py} "$worker_component/"
    fi
}

deepgemm_finalize() {
    local rc=$1 raw=$2 ref_lookup_token=$3
    # Only a case with checked passing evidence may advance its shared snapshot.
    # The trusted runner owns the destination. Workers can only export a delta.
    if (( rc == 0 )) && [[ -n "$deepgemm_seed_publish" && -d "$raw/deepgemm-cache-export" ]]; then
        if ! PPU_CI_REF_TOKEN="$ref_lookup_token" python3 -I -B "$_deepgemm_component/recipe_deepgemm_cache.py" \
            --publish --baseline "$GITHUB_WORKSPACE/.ppu-deepgemm-seed" \
            "$raw/deepgemm-cache-export" "$deepgemm_seed_publish" >&3; then
            echo 'DeepGEMM seed publication unavailable. Recipe passed.' >&3
        fi
    fi
}

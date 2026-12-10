#!/usr/bin/env bash
set -euo pipefail
umask 077
artifact_dir=${PPU_CI_ARTIFACT_DIR:-/artifacts}
wheel_dir=${PPU_CI_WHEEL_DIR:-/wheels}
source_dir=${PPU_CI_RECIPE_SOURCE_DIR:-/source}
jit_dir=${PPU_CI_RECIPE_JIT_DIR:-/jit}
if [[ "${1:-}" != validate ]]; then
    case "${2:?}" in fast_sanity|model_sanity|e2e_perf|light_perf|unit_test) ;; *) exit 2 ;; esac
fi

phase() { printf '%s\n' "$1" > "$artifact_dir/worker-phase.txt"; }
phase runtime_dependencies
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
cleanup_dirs=()
cleanup() {
    if (( ${#cleanup_dirs[@]} > 0 )); then
        rm -rf -- "${cleanup_dirs[@]}"
    fi
}
trap cleanup EXIT
hf_home_dir=$(mktemp -d "${TMPDIR:-/tmp}/sglang-recipe-hf-home.XXXXXX")
cleanup_dirs+=("$hf_home_dir")
export HF_HOME="$hf_home_dir" HF_MODULES_CACHE="$hf_home_dir/modules" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [[ -n "${PPU_CI_HF_CACHE_ROOT:-}" ]]; then
    export HF_HUB_CACHE="$PPU_CI_HF_CACHE_ROOT/hub"
    export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
fi
export TRANSFORMERS_OFFLINE=1 SGLANG_IS_IN_CI=1 PYTHONDONTWRITEBYTECODE=1
export SGLANG_DG_CACHE_DIR="$jit_dir/sglang" DG_JIT_CACHE_DIR="$jit_dir/deepgemm"
export DG_CACHE_DIR="$jit_dir/deepgemm" TRITON_CACHE_DIR="$jit_dir/triton"
seed_mode=${PPU_CI_DEEPGEMM_SEED_MODE:-}
if [[ "${2:-}" == fast_sanity && -n "$seed_mode" ]]; then
    cache_work=$(mktemp -d "${TMPDIR:-/tmp}/sglang-recipe-deepgemm.XXXXXX")
    cleanup_dirs+=("$cache_work")
    candidate_cache="$cache_work/deepgemm"
    seed_source="$source_dir/.ppu-deepgemm-seed"
    if [[ "$seed_mode" == resolve || "$seed_mode" == resolve-record ]]; then
        image_digest=""
        for ((attempt = 0; attempt < 30; attempt++)); do
            if [[ -f "$artifact_dir/seed-image.txt" ]] &&
                read -r image_digest < "$artifact_dir/seed-image.txt" &&
                [[ "$image_digest" =~ ^@sha256:([0-9a-f]{64})$ ]]; then
                seed_source="/ppu-deepgemm-seeds/${BASH_REMATCH[1]}/$PPU_CI_BOARD/$RECIPE_PPU_COUNT/$MODEL_KEY"
                echo "DeepGEMM seed runtime image ${image_digest#@}"
                break
            fi
            sleep 1
        done
        if [[ "$seed_source" == /ppu-deepgemm-seeds/* && -d "$seed_source" ]] &&
            python3 -I -B "$source_dir/scripts/ci/ppu/recipe_deepgemm_cache.py" \
                "$seed_source" "$candidate_cache"; then
            seed_mode=restore
        elif [[ "$seed_mode" == resolve-record && "$seed_source" == /ppu-deepgemm-seeds/* ]]; then
            rm -rf -- "$candidate_cache"
            seed_mode=record
            echo 'DeepGEMM seed miss; recording this case'
        else
            rm -rf -- "$candidate_cache"
            seed_mode=cold
            echo 'DeepGEMM seed unavailable; using a private cold cache'
        fi
        export SGLANG_DG_CACHE_DIR="$candidate_cache"
        export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
    elif [[ "$seed_mode" == record ]] ||
        python3 -I -B "$source_dir/scripts/ci/ppu/recipe_deepgemm_cache.py" \
            "$source_dir/.ppu-deepgemm-seed" "$candidate_cache"; then
        export SGLANG_DG_CACHE_DIR="$candidate_cache"
        export DG_JIT_CACHE_DIR="$candidate_cache" DG_CACHE_DIR="$candidate_cache"
    fi
fi
mkdir -p "$SGLANG_DG_CACHE_DIR" "$DG_JIT_CACHE_DIR" "$TRITON_CACHE_DIR"
cd "$source_dir"
skip_wheel_install="${PPU_CI_SKIP_WHEEL_INSTALL:-false}"
[[ "$skip_wheel_install" == true || "$skip_wheel_install" == false ]] || exit 2
checker=scripts/ci/ppu/check_dependencies.py
python3 -I -B "$checker" snapshot "$artifact_dir/dependencies-before.json"
if [[ "$skip_wheel_install" == false ]]; then
    triton_kernels_backup=$(mktemp -d)
    cleanup_dirs+=("$triton_kernels_backup")
    python3 -I -B "$checker" backup-triton-kernels "$triton_kernels_backup"
    # The release image owns the SDK, PyTorch, DeepGEMM, FlashMLA and EvalScope.
    python3 -I -B -m pip uninstall -y sgl-kernel >/dev/null 2>&1 || true
    python3 -I -B -m pip install --no-deps --no-index --force-reinstall "$wheel_dir/"*.whl
    python3 -I -B "$checker" restore-triton-kernels "$triton_kernels_backup"
    missing=$(python3 -I -B "$checker" missing-wheels "$wheel_dir/runtime-deps")
    if [[ -n "$missing" ]]; then
        mapfile -t extra <<< "$missing"
        python3 -I -B -m pip install --no-deps --no-index "${extra[@]}"
    fi
    python3 -I -B "$checker" snapshot "$artifact_dir/dependencies-after.json"
    python3 -I -B "$checker" check "$artifact_dir/dependencies-before.json" "$artifact_dir/dependencies-after.json"
fi
if [[ "${2:-}" == unit_test ]]; then
    python3 -I -B -m pip install --no-index --find-links unit-test-deps pytest tabulate
fi
if [[ "${2:-}" == model_sanity && -n "${PPU_CI_EVAL_WHEEL_DIR:-}" ]]; then
    phase eval_environment
    (cd "$PPU_CI_EVAL_WHEEL_DIR" && sha256sum -- *.whl | cmp -s SHA256SUMS -)
    eval_dir=$(mktemp -d)
    cleanup_dirs+=("$eval_dir")
    python3 -I -B -m pip install --no-index --ignore-installed --target "$eval_dir" \
        --find-links "$PPU_CI_EVAL_WHEEL_DIR" 'evalscope==1.15.0'
    export PPU_CI_EVAL_SITE="$eval_dir"
    python3 -I -S -B -c 'import sys; sys.path.insert(0, sys.argv[1]); from evalscope import TaskConfig, run_task' "$eval_dir"
fi
phase recipe_validation
if [[ "${2:-}" != unit_test ]]; then
    python3 -I -B scripts/ci/ppu/ppu_recipe.py validate --all --require-sglang-parser
fi
if [[ "${1:-}" == validate ]]; then
    exit 0
fi
phase platform_check
python3 -I -B - "$artifact_dir/runtime-versions.json" <<'PY'
import json
import os
import re
import sys
from importlib import metadata
from pathlib import Path

import sglang
import torch
from sglang.srt.platforms import current_platform

expected_width = int(os.environ.get("RECIPE_PPU_COUNT", "8"))
assert current_platform.is_sail(), "candidate must select the SAIL platform"
assert torch.cuda.device_count() == expected_width, "candidate device count must match the Recipe allocation"


SAFE_VERSION_RE = re.compile(
    r"\d+(?:\.\d+){1,3}(?:(?:a|b|rc|\.post|\.dev)\d+){0,2}(?:\+[A-Za-z0-9_-]{1,24})?"
)
BASE_VERSION_RE = re.compile(
    r"\d+(?:\.\d+){1,3}(?:(?:a|b|rc|\.post|\.dev)\d+){0,2}"
)


def safe_version(dist_name, fallback=None):
    try:
        value = metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        value = fallback
    if not isinstance(value, str):
        return None
    if SAFE_VERSION_RE.fullmatch(value):
        return value
    if "+" in value:
        base = value.split("+", 1)[0]
        if BASE_VERSION_RE.fullmatch(base):
            return base
    return None


versions = {}
sglang_ver = safe_version("sglang", getattr(sglang, "__version__", None))
if not sglang_ver:
    raise SystemExit("Unable to determine installed sglang version")
versions["sglang"] = sglang_ver
for pkg in ("sgl-kernel", "sglang-kernel"):
    kernel_ver = safe_version(pkg)
    if kernel_ver:
        versions["sgl_kernel"] = kernel_ver
        break
torch_ver = safe_version("torch", getattr(torch, "__version__", None))
if torch_ver:
    versions["torch"] = torch_ver
Path(sys.argv[1]).write_text(json.dumps(versions, sort_keys=True) + "\n", encoding="utf-8")
PY
# Reuse the Recipe allocation before loading model weights; keep logs private.
python3 -I -B - "$source_dir" "$artifact_dir" <<'PY'
import subprocess
import sys
from pathlib import Path

import torch

if torch.cuda.get_device_capability() == (8, 0) and torch.cuda.device_count() >= 2:
    result = subprocess.run(
        [
            sys.executable,
            "-I", "-B", str(Path(sys.argv[1]) / "test/run_suite.py"),
            "--hw", "ppu",
            "--suite", "extra-test-2-gpu-ppu-sm80",
            "--timeout-per-file", "1200",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    Path(sys.argv[2], "sm80-int8-megamoe.log").write_text(result.stdout, encoding="utf-8")
    print(result.stdout, end="", flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
    if "Test Summary: 1/1 passed" not in result.stdout.splitlines():
        raise SystemExit("SM80 INT8 MegaMoE suite did not execute its registered test")
PY
if [[ "${2:-}" == unit_test ]]; then
    case "${PPU_CI_BOARD:?}:$MODEL_KEY" in
        ZW-M890P:ppu-unit-[01]|OAM-810E:ppu-unit-810e-[01]) ;;
        *) exit 2 ;;
    esac
    phase model_cache_check
    # Resolve MLA in the shared cache before switching to the suite's private HF cache.
    if ! SGLANG_TEST_MLA_MODEL=$(python3 -I -B - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/ci/ppu"))
from recipe_runner import cached_model_path

snapshot, _ = cached_model_path("deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct", None)
print(snapshot)
PY
    ); then
        printf '%s\n' 'FlashMLA checkpoint is missing or incomplete in the shared offline HF cache.' >&2
        SGLANG_TEST_MLA_MODEL=
    fi
    export SGLANG_TEST_MLA_MODEL
    HOME=$(mktemp -d)
    cleanup_dirs+=("$HOME")
    export HOME XDG_CACHE_HOME="$HOME/.cache"
    export HF_HOME="$HOME/hf-cache"
    export SGLANG_TEST_FA3_MODEL="${PPU_CI_TARGET_MODEL_PATH:?}"
    # Keep HF_HUB_CACHE on the shared cache until the private links are ready.
    python3 -I -B - "$HF_HOME/hub" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "scripts/ci/ppu"))
from prepare_runtime import main

main(private_hub=Path(sys.argv[1]))
PY
    export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
    phase unit_test
    mkdir -p "$artifact_dir/results"
    bash scripts/ci/ppu/run_unit_suite.sh ppu "${MODEL_KEY##*-}" "$artifact_dir/results/summary.json"
    exit 0
fi
# The wrapper adds only the checked-in executor directory to the isolated path.
python3 -I -B - "$@" <<'PY'
import runpy
import sys
from pathlib import Path
executor = Path.cwd() / "scripts/ci/ppu"
sys.path.insert(0, str(executor))
runpy.run_path(str(executor / "recipe_runner.py"), run_name="__main__")
PY
if [[ "${2:-}" == fast_sanity && "$seed_mode" == record ]]; then
    python3 -I -B scripts/ci/ppu/recipe_deepgemm_cache.py \
        "$DG_JIT_CACHE_DIR" "$artifact_dir/deepgemm-cache-export" || true
fi

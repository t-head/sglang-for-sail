# SPDX-License-Identifier: Apache-2.0
"""Load task-scoped Cluster Run configuration without emitting its values."""

import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

BACKEND_SHA = "b8bccd58db59ba91b42fef8dd89749585afae94d"
CONFIG_NAME = ".sglang-recipe-ci-v0523"
PINNED_MODEL_REVISION_SPECS = {
    "glm-5.3": (
        "PPU_CI_GLM53_MODEL_REVISION",
        "T-HEAD/GLM-5.3-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken",
    ),
    "glm-5.3-tp4": (
        "PPU_CI_GLM53_MODEL_REVISION",
        "T-HEAD/GLM-5.3-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken",
    ),
    "deepseek-v4-flash": (
        "PPU_CI_DSV4_FLASH_MODEL_REVISION",
        "T-HEAD/DeepSeek-V4-Flash-0731-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken",
    ),
    "deepseek-v4-flash-tp8": (
        "PPU_CI_DSV4_FLASH_MODEL_REVISION",
        "T-HEAD/DeepSeek-V4-Flash-0731-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken",
    ),
}
SETTINGS = {
    "PPU_CI_K8S_STAGE_ROOT",
    "PPU_CI_K8S_PRIVATE_WORKER_ROOT",
    "PPU_CI_PRIVATE_RESULTS_ROOT",
    "PPU_CI_K8S_RUNTIME_DIGEST",
    "PPU_CI_RUNTIME_IMAGE",
    "PPU_CI_RECIPE_IMAGE_REPO",
    "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
    "PPU_CI_JIT_ROOT",
    "PPU_CI_HF_CACHE_ROOT",
    "PPU_CI_GLM53_MODEL_REVISION",
    "PPU_CI_DSV4_FLASH_MODEL_REVISION",
    "PPU_CI_GLM53_MODEL_PATH",
    "PPU_CI_DSV4_FLASH_MODEL_PATH",
    "PPU_CI_GSM8K_PATH",
    "PPU_CI_TARGET_MODEL_PATH",
    "PPU_CI_EAGLE3_MODEL_PATH",
    "PPU_CI_DFLASH_MODEL_PATH",
    "PPU_CI_MLA_MODEL_PATH",
    "PPU_CI_EVAL_CACHE",
}


def staging_root(backend):
    # The pinned Action defines the shared staging mount. Read its contract
    # locally so the mount path never needs to appear in this repository.
    stage_script = backend / "cluster-run/scripts/stage-source.sh"
    manifest_path = (
        stage_script
        if stage_script.is_file() and not stage_script.is_symlink()
        else backend / "cluster-run/action.yml"
    )
    manifest = manifest_path.read_text(encoding="utf-8")
    (root,) = re.findall(
        r'^\s*STAGE_TARBALL="(/[A-Za-z0-9_./-]+)/\$\{GITHUB_RUN_ID\}-',
        manifest,
        re.MULTILINE,
    )
    return Path(root)


def load_settings(directory, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError("invalid configuration digest")
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if os.fstat(fd).st_mode & 0o007:
            raise ValueError("configuration directory is accessible to others")
        # Keep existing workflow runs pinned to their original configuration.
        try:
            handle = os.open(
                f"config.{expected}.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd
            )
        except FileNotFoundError:
            handle = os.open("config.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
        with os.fdopen(handle, "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o007:
                raise ValueError("invalid configuration permissions")
            payload = stream.read(8193)
    finally:
        os.close(fd)
    if len(payload) > 8192 or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("configuration digest mismatch")
    document = json.loads(payload)
    values = document["settings"]
    if set(values) - SETTINGS or not all(isinstance(v, str) for v in values.values()):
        raise ValueError("unknown configuration key")
    return values


def resolve_retention_root(environ, values, fallback):
    env_root = (environ.get("PPU_CI_PRIVATE_RESULTS_ROOT") or "").strip()
    if env_root:
        return env_root, "env"
    config_root = (values.get("PPU_CI_PRIVATE_RESULTS_ROOT") or "").strip()
    if config_root:
        return config_root, "config"
    return str(fallback), "fallback"


def _verify_retention_root(retention_root_raw, retention_source, environ):
    from recipe_retention import (
        ensure_retention_base,
        probe_retention_writable,
        validate_retention_root,
    )

    status = {
        "external_retention_root": retention_source != "fallback",
        "retention_root_valid": False,
        "retention_source": retention_source,
        "retention_writable": False,
    }
    try:
        validated_root = validate_retention_root(retention_root_raw, environ)
        status["retention_root_valid"] = True
        retention_base = ensure_retention_base(validated_root)
        probe_retention_writable(retention_base)
        status["retention_writable"] = True
    except (KeyError, TypeError, ValueError, OSError):
        print(json.dumps({"private_retention_check": status}, sort_keys=True))
        raise
    return validated_root, status


def pinned_revision(environ):
    """Bind private snapshot pins to the resolved checkpoint even after a policy rename."""
    if environ.get("TIER") == "unit_test":
        return None
    if "PPU_CI_CASE_CONTRACT" not in environ:
        return PINNED_MODEL_REVISION_SPECS.get(environ["MODEL_KEY"])

    from recipe_publish import _planned_case

    policy = (
        Path(environ["GITHUB_WORKSPACE"])
        / "test/ppu/policy/models"
        / (environ["MODEL_KEY"] + ".yaml")
    )
    case = _planned_case(policy, environ)
    for key, repo in PINNED_MODEL_REVISION_SPECS.values():
        if repo == case["checkpoint_repo"]:
            return key, repo
    return None


def job_timeouts(environ):
    """Map the selected test budgets to runner inputs within the authorized job envelope."""
    tier = environ["TIER"]
    limits = json.loads(environ["PPU_CI_JOB_TIMEOUTS"])
    multi = int(environ["RECIPE_NNODES"]) > 1
    key = "multinode_" + tier if multi and tier.endswith("_sanity") else tier
    chosen = limits[key]
    if not isinstance(chosen, dict):
        raise ValueError("invalid timeout settings")
    models = chosen.get("models", {})
    if type(models) is not dict:
        raise ValueError("invalid model timeouts")
    override = models.get(environ["MODEL_KEY"], {})
    if type(override) is not dict:
        raise ValueError("invalid model timeout")
    queue = override.get("queue", chosen.get("queue"))
    execution = override.get("execution", chosen["execution"])
    maximum = {
        "fast_sanity": (165 if environ["PPU_CI_BOARD"] == "OAM-810E" else 120),
        "multinode_fast_sanity": 180,
        "model_sanity": 330,
        "multinode_model_sanity": 330,
        "light_perf": 130,
        "unit_test": 100,
        "e2e_perf": 330,
    }[key]
    if type(execution) is not int or not 1 <= execution <= maximum:
        raise ValueError("invalid execution budget")
    prefix = "PPU_CI_" + key.upper()
    result = {prefix + "_EXEC_TIMEOUT_MINUTES": str(execution)}
    if tier.endswith("_sanity"):
        if type(queue) is not int or not 1 <= queue <= maximum - execution:
            raise ValueError("invalid queue budget")
        result[prefix + "_QUEUE_TIMEOUT_MINUTES"] = str(queue)
    return result


def main():
    backend = Path(os.environ["GITHUB_WORKSPACE"]) / ".ppu-infra"
    head = subprocess.check_output(
        ["git", "-C", str(backend), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
    )
    if head.decode().strip() != BACKEND_SHA:
        raise ValueError("Cluster Run revision mismatch")
    directory = staging_root(backend) / CONFIG_NAME
    expected = os.environ["PPU_CI_K8S_CONFIG_SHA256"]
    values = load_settings(directory, expected)
    if sys.argv[1:] == ["--prepare"] and "PPU_CI_JOB_TIMEOUTS" in os.environ:
        values.update(job_timeouts(os.environ))
    retained = directory / "output/retained"
    retained.mkdir(mode=0o700, exist_ok=True)
    info = retained.lstat()
    if not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError("invalid private results directory")
    if info.st_uid != os.geteuid():
        raise ValueError("the runner does not own the private results directory")
    retention_root_raw, retention_source = resolve_retention_root(
        os.environ, values, retained
    )
    if sys.argv[1:] == ["--check"]:
        from recipe_cluster_diagnostics import publish_recent_failures

        validated_root, status = _verify_retention_root(
            retention_root_raw, retention_source, os.environ
        )
        print("PPU cluster private configuration verified")
        print(json.dumps({"private_retention_check": status}, sort_keys=True))
        publish_recent_failures(
            validated_root,
            int(os.environ["GITHUB_RUN_ID"]),
            model_filter=os.environ.get("PPU_CI_MODEL_FILTER", ""),
            fallback_root=retained.resolve(strict=True),
        )
        return
    if os.environ.get("TIER") != "legacy":
        _verify_retention_root(retention_root_raw, retention_source, os.environ)
    launcher = str(Path(__file__).resolve().with_name("run_recipe_cluster.sh"))
    os.execvpe(
        "bash",
        ["bash", launcher, *sys.argv[1:]],
        {
            **os.environ,
            **values,
            "PPU_CI_K8S_HOST_SCRATCH_ROOT": str(retained),
            "PPU_CI_PRIVATE_RESULTS_ROOT": retention_root_raw,
            "PPU_CI_K8S_LOADED_CONFIG_SHA256": expected,
        },
    )


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError):
        print(
            "::error::PPU cluster private configuration is unavailable or invalid",
            file=sys.stderr,
        )
        raise SystemExit(2) from None

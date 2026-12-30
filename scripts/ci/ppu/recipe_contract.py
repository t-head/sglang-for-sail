# SPDX-License-Identifier: Apache-2.0
"""Freeze the public evidence inputs with the tested revision's own resolver."""

import json
import os
import re

from ppu_recipe import (
    DEFAULT_POLICY_ROOT,
    GSM8K_GOLDEN_BAND_ABS,
    REPO_ROOT,
    _load_yaml,
    golden_path_for,
    resolve_recipe,
)
from recipe_performance import BENCH_WORKLOAD_FIELDS, performance_limits
from recipe_select import BOARD_BY_HARDWARE


def _accuracy_gate(resolved):
    relative, chip = golden_path_for(resolved)
    path = DEFAULT_POLICY_ROOT.parents[2] / relative
    if chip == "810e" and not path.exists():
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("missing checked-in accuracy golden")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if (
        doc["model"] != resolved["golden_model_key"]
        or doc["chip"] != chip
        or doc["tolerance"] != {"mode": "band", "abs": GSM8K_GOLDEN_BAND_ABS}
        or type(doc["score"]) not in (int, float)
        or not 0 <= doc["score"] <= 1
    ):
        raise ValueError("invalid accuracy golden")
    return {"score": doc["score"], "band": GSM8K_GOLDEN_BAND_ABS}


def _light_gate(case):
    shape, threshold = case["input"], case["threshold"]
    floor = threshold["min_tokens_per_s"]
    ratio = 1 - threshold.get("allowed_drop_ratio", 0)
    return {
        "metric": threshold["metric"],
        "batch_size": shape["batch_size"],
        "output_len": shape["output_len"],
        "minimum": {
            str(length): (floor[length] if isinstance(floor, dict) else floor) * ratio
            for length in shape["input_len"]
        },
    }


def case_contract(row, tier, sha):
    model = row["model"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
        raise ValueError("invalid model key")
    path = DEFAULT_POLICY_ROOT / "models" / f"{model}.yaml"
    policy = _load_yaml(path)
    cases = row["light_perf_case_ids"].split() if tier == "light_perf" else [None]
    nodes, width = row.get("nnodes", 1), row["ppu_count"]
    board = row.get("board", "ZW-M890P")
    if not cases:
        raise ValueError("empty Light Perf selection")
    checkpoint_repos = set()
    for case in cases:
        resolved = resolve_recipe(
            REPO_ROOT / policy["recipe"], policy_path=path, tier=tier, case_id=case
        )
        checkpoint_repos.add(resolved["hf_model_id"])
        if (
            BOARD_BY_HARDWARE[resolved["hardware"]] != board
            or resolved["nodes"] != nodes
            or resolved["ppu_count"] != width * nodes
        ):
            raise ValueError(f"plan and resolved allocation differ for {model}")

    if len(checkpoint_repos) != 1:
        raise ValueError(f"selected cases must share a checkpoint for {model}")
    # Keep server commands, paths and any private settings out of Actions outputs.
    result = {
        "model": model,
        "checkpoint_repo": checkpoint_repos.pop(),
        "tier": tier,
        "source": sha,
        "board": board,
        "nodes": nodes,
        "width": width,
    }
    if tier in {"model_sanity", "e2e_perf"}:
        result["golden_model_key"] = resolved.get("golden_model_key")
    if tier == "model_sanity":
        result["accuracy"] = _accuracy_gate(resolved)
    if tier == "light_perf":
        selected = policy["tiers"][tier]["cases"]
        if cases != [case["id"] for case in selected]:
            raise ValueError("Light Perf selection differs from policy")
        result["light"] = {case["id"]: _light_gate(case) for case in selected}
    if tier == "e2e_perf":
        result["limits"] = {
            name: performance_limits(stage["metrics"])
            for name, stage in resolved["golden"]["performance"].items()
        }
        settings = policy["tiers"][tier]
        result["deployment"] = settings.get("deployment")
        result["golden_profile"] = settings.get("golden_profile")
        result["stages"] = [
            {
                key: stage[key]
                for key in sorted(BENCH_WORKLOAD_FIELDS | {"id", "repeats"})
            }
            for stage in resolved["stages"]
        ]
    return result


def contracts(matrix, tier, sha):
    if tier == "unit_test":
        return {}
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("expected the tested commit SHA")
    result = {}
    for row in matrix["include"]:
        if row.get("validation_error"):
            # The workflow rejects these rows before it requests any devices.
            continue
        if row["model"] in result:
            raise ValueError("duplicate selected policy")
        result[row["model"]] = case_contract(row, tier, sha)
    return result


if __name__ == "__main__":
    plan = contracts(
        json.loads(os.environ["PLAN"]), os.environ["TIER"], os.environ["SOURCE_SHA"]
    )
    print(json.dumps(plan, separators=(",", ":"), allow_nan=False))

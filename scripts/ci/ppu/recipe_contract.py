# SPDX-License-Identifier: Apache-2.0
"""Freeze the public evidence inputs with the tested revision's own resolver."""

import json
import os
import re

from ppu_recipe import DEFAULT_POLICY_ROOT
from recipe_performance import BENCH_WORKLOAD_FIELDS
from recipe_policy import resolve_test
from recipe_select import BOARD_BY_HARDWARE


def case_contract(row, tier, sha):
    model = row["model"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model):
        raise ValueError("invalid model key")
    path = DEFAULT_POLICY_ROOT / "models" / f"{model}.yaml"
    cases = row["light_perf_case_ids"].split() if tier == "light_perf" else [None]
    nodes, width = row.get("nnodes", 1), row["ppu_count"]
    board = row.get("board", "ZW-M890P")
    if not cases:
        raise ValueError("empty Light Perf selection")
    checkpoint_repos = set()
    for case in cases:
        resolved = resolve_test(path, tier=tier, case_id=case)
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
    if tier == "e2e_perf":
        result["deployment"] = resolved["deployment"]
        result["golden_profile"] = resolved.get("golden_profile")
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

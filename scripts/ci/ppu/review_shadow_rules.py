# SPDX-License-Identifier: Apache-2.0
"""Rank runnable Model Sanity policies using the merged PR's paths and recipes."""

import ast
from pathlib import Path

from ppu_recipe import DEFAULT_POLICY_ROOT, REPO_ROOT, _load_yaml, resolve_recipe

ENVIRON = "python/sglang/srt/environ.py"
COMMUNICATION = (
    "python/sglang/srt/distributed/",
    "python/sglang/srt/managers/scheduler_pp",
    "python/sglang/srt/hardware_backend/sail/sail_ipc",
    "python/sglang/kernels/ops/communication/",
    "python/sglang/kernels/jit/csrc/distributed/",
    "python/sglang/kernels/jit/include/sgl_kernel/distributed/",
)
# Runtime module names differ from the model IDs in the serving recipes.
FAMILIES = {
    "deepseek_v4": "deepseek-ai/DeepSeek-V4",
    "glm5_next": "zai-org/GLM-5",
    "kimi_k25": "moonshotai/Kimi-K2",
    "minimax_m3": "MiniMaxAI/MiniMax-M3",
    "qwen4_exp": "Qwen/Qwen3.8",
}


def deprecated_names(source):
    """Read literal deprecated_name arguments without importing runtime code."""
    return {
        node.value.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.keyword)
        and node.arg == "deprecated_name"
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and node.value.value.isidentifier()
    }


def rule_cases(changed, catalog):
    """Return ordered policy keys and reasons, including candidates over budget."""
    paths = set(changed)
    communication = any(path.startswith(COMMUNICATION) for path in paths)
    modules = {
        Path(path).stem
        for path in paths
        if path.startswith(
            (
                "python/sglang/srt/models/",
                "python/sglang/srt/arg_groups/model_overrides/",
            )
        )
        and path.endswith(".py")
    }
    families = {
        family
        for module, family in FAMILIES.items()
        if any(name == module or name.startswith(module + "_") for name in modules)
    }
    check_env = ENVIRON in paths or any(
        p.startswith(("test/ppu/recipes/", "test/ppu/policy/models/")) for p in paths
    )
    if not (check_env or communication or families):
        return {}
    aliases = (
        deprecated_names((REPO_ROOT / ENVIRON).read_text()) if check_env else set()
    )
    risks, topology, policies, recipes, representatives = {}, {}, {}, {}, {}
    for key in sorted(catalog):
        policy_path = DEFAULT_POLICY_ROOT / "models" / f"{key}.yaml"
        doc = _load_yaml(policy_path)
        if policy_path.relative_to(REPO_ROOT).as_posix() in paths:
            policies[key] = "Model Sanity policy changed"
        if doc["recipe"] in paths:
            recipes[key] = "Serving recipe changed"
        family = next((f for f in families if doc["model_id"].startswith(f)), None)
        inspect_env = aliases and (
            ENVIRON in paths or key in policies or key in recipes
        )
        if not (inspect_env or communication or family):
            continue
        plan = resolve_recipe(
            REPO_ROOT / doc["recipe"], policy_path=policy_path, tier="model_sanity"
        )
        if inspect_env:
            old = sorted(aliases.intersection(plan["server_env"]))
            if old:
                risks[key] = (
                    "Model Sanity uses deprecated environment names: " + ", ".join(old)
                )
        if (
            communication
            and plan["nodes"] > 1
            and plan["tp_size"] > 1
            and plan["pp_size"] > 1
        ):
            topology[key] = "Communication changed. Cover multi-node TP and PP together"
        if family:
            # Prefer single-node decode with the default weights, then a stable key.
            rank = (
                plan["nodes"] > 1,
                plan["preset"] != "decode",
                plan["variant"] != "default",
                key,
            )
            if family not in representatives or rank < representatives[family]:
                representatives[family] = rank

    ranked = {}
    for group in (risks, topology, policies, recipes):
        for key, reason in group.items():
            ranked.setdefault(key, reason)
    for family, rank in sorted(representatives.items()):
        ranked.setdefault(rank[-1], f"Runtime implementation changed for {family}")
    return ranked

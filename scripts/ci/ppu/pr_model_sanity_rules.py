# SPDX-License-Identifier: Apache-2.0
"""Rank runnable Model Sanity policies using the approved PR's paths and recipes."""

import ast
from pathlib import Path

import yaml
from ppu_recipe import (
    DEFAULT_POLICY_ROOT,
    REPO_ROOT,
    ValidationError,
    _load_yaml,
    _resolve_recipe_from_doc,
    _run_git,
    resolve_recipe,
)

ENVIRON = "python/sglang/srt/environ.py"
MODELS = "python/sglang/srt/models/"
SCHEDULER = "python/sglang/srt/managers/scheduler.py"
RECIPES = "test/ppu/recipes/"
POLICIES = "test/ppu/policy/models/"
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
    # Qwen4Exp and its draft model inherit the Qwen3.5 runtime.
    "qwen3_5": "Qwen/Qwen3.8",
    "qwen4_exp": "Qwen/Qwen3.8",
}
# Match exact paths for shared modules. Kimi uses the DeepSeek V2 runtime,
# which also imports the shared utilities and weight loader.
DEEPSEEK_V2_CONSUMERS = ("deepseek_v4", "glm5_next", "kimi_k25")
SHARED_MODELS = {
    MODELS + "deepseek_v2.py": DEEPSEEK_V2_CONSUMERS,
    MODELS + "deepseek_common/utils.py": (*DEEPSEEK_V2_CONSUMERS, "minimax_m3"),
    MODELS + "deepseek_common/deepseek_weight_loader.py": DEEPSEEK_V2_CONSUMERS,
    MODELS + "minimax_common/minimax_weight_loader.py": ("minimax_m3",),
}


def deprecated_names(source):
    """Read aliases and retired registry keys without executing runtime code."""
    tree = ast.parse(source)
    keys = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == "deprecated_name"
    ]
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or not isinstance(
            node.value, ast.Dict
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(
            isinstance(t, ast.Name) and t.id in {"_DEPRECATED_ENVS", "REMOVED_ENVS"}
            for t in targets
        ):
            keys.extend(node.value.keys)
    return {
        key.value
        for key in keys
        if isinstance(key, ast.Constant)
        and isinstance(key.value, str)
        and key.value.isidentifier()
    }


def recipe_only(changed):
    """Limit suggestions when there is no independent runtime change to cover."""
    return any(p.startswith(RECIPES) for p in changed) and all(
        p.startswith((RECIPES, POLICIES)) or p.endswith((".md", ".mdx", ".rst"))
        for p in changed
    )


def _base_recipe(base_ref, path):
    # Read only the changed YAML from the same parent as the path diff.
    if not base_ref:
        return None
    result = _run_git(REPO_ROOT, "show", "--end-of-options", f"{base_ref}:{path}")
    if result.returncode:
        return None
    try:
        doc = yaml.safe_load(result.stdout)
    except (yaml.YAMLError, UnicodeError):
        return None
    return doc if isinstance(doc, dict) else None


def _recipe_change(base, policy, plan):
    """Compare effective Model Sanity settings, including inherited overrides."""
    fallback = "Recipe baseline unavailable or incompatible. Keeping policy"
    if base is None:
        return fallback
    try:
        before = _resolve_recipe_from_doc(
            base, recipe_label=policy["recipe"], policy=policy, tier="model_sanity"
        )
    except (ValidationError, KeyError, TypeError, AttributeError, IndexError):
        # An added preset or an older schema may not resolve with this policy.
        return fallback
    if before == plan:
        return None
    preset = plan["preset"] or "baseline"
    return f"Effective Model Sanity configuration changed ({plan['variant']}, {preset})"


def rule_cases(changed, catalog, *, base_ref=None):
    """Return all matching policies in priority order with their reasons."""
    paths = set(changed)
    communication = SCHEDULER in paths or any(
        path.startswith(COMMUNICATION) for path in paths
    )
    modules = {
        Path(path).stem
        for path in paths
        if path.startswith((MODELS, "python/sglang/srt/arg_groups/model_overrides/"))
        and path.endswith(".py")
    }
    families = {
        family
        for module, family in FAMILIES.items()
        if any(name == module or name.startswith(module + "_") for name in modules)
    }
    for path in paths.intersection(SHARED_MODELS):
        families.update(FAMILIES[module] for module in SHARED_MODELS[path])
    check_env = ENVIRON in paths or any(
        p.startswith((RECIPES, POLICIES)) for p in paths
    )
    if not (check_env or communication or families):
        return {}
    aliases = (
        deprecated_names((REPO_ROOT / ENVIRON).read_text()) if check_env else set()
    )
    if ENVIRON in paths and base_ref:
        # An alias can disappear entirely while a policy still sets the old key.
        previous = _run_git(
            REPO_ROOT, "show", "--end-of-options", f"{base_ref}:{ENVIRON}"
        )
        if previous.returncode:
            raise RuntimeError("Cannot read the merge-base environment registry")
        aliases.update(deprecated_names(previous.stdout))
    risks, topology, policies, recipes, representatives = {}, {}, {}, {}, {}
    baselines = {}
    for key in sorted(catalog):
        policy_path = DEFAULT_POLICY_ROOT / "models" / f"{key}.yaml"
        doc = _load_yaml(policy_path)
        if policy_path.relative_to(REPO_ROOT).as_posix() in paths:
            policies[key] = "Model Sanity policy changed"
        recipe = doc["recipe"]
        recipe_changed = recipe in paths and key not in policies
        family = next((f for f in families if doc["model_id"].startswith(f)), None)
        inspect_env = aliases and (ENVIRON in paths or key in policies)
        if not (recipe_changed or inspect_env or communication or family):
            continue
        plan = resolve_recipe(
            REPO_ROOT / recipe, policy_path=policy_path, tier="model_sanity"
        )
        if recipe_changed:
            if recipe not in baselines:
                baselines[recipe] = _base_recipe(base_ref, recipe)
            reason = _recipe_change(baselines[recipe], doc, plan)
            if reason:
                recipes[key] = reason
        if inspect_env or key in recipes:
            old = sorted(aliases.intersection(plan["server_env"]))
            if old:
                risks[key] = (
                    "Model Sanity uses deprecated or removed environment names: "
                    + ", ".join(old)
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

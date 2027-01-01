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
    golden_path_for,
    resolve_recipe,
)

ENVIRON = "python/sglang/srt/environ.py"
MODELS = "python/sglang/srt/models/"
OVERRIDES = "python/sglang/srt/arg_groups/model_overrides/"
DEEPSEEK_COMMON = MODELS + "deepseek_common/"
ATTENTION = DEEPSEEK_COMMON + "attention_forward_methods/"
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
    MODELS + "qwen2_moe.py": ("qwen3_5",),
    MODELS + "deepseek_v41_vit.py": ("deepseek_v4",),
    DEEPSEEK_COMMON + "cp_moe_fp8_transport.py": ("glm5_next",),
    MODELS + "deepseek_v2.py": DEEPSEEK_V2_CONSUMERS,
    OVERRIDES + "deepseek_v2.py": ("glm5_next", "kimi_k25"),
    DEEPSEEK_COMMON + "__init__.py": (*DEEPSEEK_V2_CONSUMERS, "minimax_m3"),
    DEEPSEEK_COMMON + "utils.py": (*DEEPSEEK_V2_CONSUMERS, "minimax_m3"),
    DEEPSEEK_COMMON + "deepseek_weight_loader.py": DEEPSEEK_V2_CONSUMERS,
    DEEPSEEK_COMMON + "moe_transport.py": ("deepseek_v4",),
    DEEPSEEK_COMMON + "decoder_swa_bounded_replay.py": ("deepseek_v4",),
    DEEPSEEK_COMMON + "attention_backend_handler.py": DEEPSEEK_V2_CONSUMERS,
    # triton_qk_rmsnorm.py is only imported by the ROCm forward path.
    ATTENTION + "__init__.py": DEEPSEEK_V2_CONSUMERS,
    ATTENTION + "forward_methods.py": DEEPSEEK_V2_CONSUMERS,
    ATTENTION + "forward_mha.py": DEEPSEEK_V2_CONSUMERS,
    ATTENTION + "forward_mla.py": DEEPSEEK_V2_CONSUMERS,
    MODELS + "minimax_common/minimax_weight_loader.py": ("minimax_m3",),
}


def _legacy_env_names(envs):
    """Mirror the startup check for SGL_ aliases of registered Envs fields."""
    for field in envs.body:
        if not isinstance(field, (ast.Assign, ast.AnnAssign)):
            continue
        value = field.value
        if not (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id.startswith("Env")
        ):
            continue
        targets = field.targets if isinstance(field, ast.Assign) else [field.target]
        for target in targets:
            if isinstance(target, ast.Name) and target.id.startswith("SGLANG_"):
                yield "SGL_" + target.id.removeprefix("SGLANG_")


def deprecated_names(source):
    """Read aliases and retired registry keys without executing runtime code."""
    tree = ast.parse(source)
    keys = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.keyword) and node.arg == "deprecated_name"
    ]
    legacy = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Envs":
            legacy.update(_legacy_env_names(node))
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
    return legacy | {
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
        if path.startswith((MODELS, OVERRIDES))
        and not path.startswith(DEEPSEEK_COMMON)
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
    check_accuracy = any(
        p.startswith("test/ppu/golden/accuracy_") and p.endswith(".json") for p in paths
    )
    if not (check_env or communication or families or check_accuracy):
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
        # Git reports canonical paths even when policies spell them differently.
        recipe = (REPO_ROOT / doc["recipe"]).resolve().relative_to(REPO_ROOT).as_posix()
        recipe_changed = recipe in paths and key not in policies
        inspect_env = aliases and (ENVIRON in paths or key in policies)
        if not (
            recipe_changed or inspect_env or communication or families or check_accuracy
        ):
            continue
        plan = resolve_recipe(
            REPO_ROOT / recipe, policy_path=policy_path, tier="model_sanity"
        )
        if check_accuracy and golden_path_for(plan)[0] in paths:
            policies.setdefault(key, "Model Sanity accuracy Golden changed")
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
        # The serving recipe can supply the model ID when the policy omits it.
        family = next((f for f in families if plan["model_id"].startswith(f)), None)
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

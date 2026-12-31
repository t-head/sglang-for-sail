# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm-project/vllm-sail@c67bf6a (Apache-2.0).
"""Bind CI workloads to serving recipes without duplicating their deployment configuration."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import ppu_recipe as serving
from ppu_recipe import (
    _UNSET,
    POLICY_SCHEMA,
    POLICY_TIERS,
    SUPPORTED_HARDWARE,
    ValidationError,
    _apply_flag_entries,
    _canonical_flags,
    _check_keys,
    _effective_variant_identity,
    _merge_json_flag,
    _remove_flag_entries,
    _render_entries,
    _scan_text,
    _validate_hardware_precision,
    _walk_strings,
    golden_path_for,
)
from recipe_performance import (
    BENCH_WORKLOAD_FIELDS,
    ONLINE_REFERENCE,
    ONLINE_SHAPE,
    load_performance_golden,
    online_workload,
    pd_allocation,
    validate_deployment_name,
    validate_performance_golden_metrics,
    validate_performance_workload,
)

ALLOWED_CACHE_MODES = frozenset({"sanity_throughput_guard", "prefix_reuse_bench"})
STEADY_STATE_METRIC = "steady_state_output_throughput"
LIGHT_PERF_METRICS = {
    "one_batch": {"prefill_throughput", "median_decode_throughput"},
    "one_batch_server": {
        "input_throughput",
        "output_throughput",
        "overall_throughput",
        STEADY_STATE_METRIC,
    },
}


def _recipe_path(policy: Mapping[str, Any], *, context: str, base_dir: Path) -> Path:
    recipes_root = (base_dir / "test" / "ppu" / "recipes").resolve()
    if not isinstance(policy.get("recipe"), str) or not policy["recipe"].strip():
        raise ValidationError(f"{context}.recipe must be a nonempty path string")
    rel = Path(policy["recipe"])
    recipe_path = rel if rel.is_absolute() else (base_dir / rel)
    if (
        not recipe_path.resolve().is_relative_to(recipes_root)
        or not recipe_path.is_file()
    ):
        raise ValidationError(
            f"{context}: referenced recipe not found: {policy['recipe']}"
        )
    return recipe_path


def _bind_policy(
    raw: Mapping[str, Any], recipe: Mapping[str, Any], *, context: str, tier: str | None
) -> dict[str, Any]:
    """Resolve references in a copy. A selected job ignores unrelated tiers."""
    policy = copy.deepcopy(dict(raw))
    variant = policy.get("variant", "default")
    if not isinstance(variant, str) or not variant.strip():
        raise ValidationError(f"{context}.variant must be non-empty string")
    model = recipe.get("model")
    if not isinstance(model, Mapping) or not model.get("model_id"):
        raise ValidationError(f"{context}: referenced recipe is missing model.model_id")
    policy.setdefault("model_id", model["model_id"])
    variants = recipe.get("variants", {})
    if not isinstance(variants, Mapping) or variant not in variants:
        raise ValidationError(
            f"{context}: unknown variant {variant!r} in {policy.get('recipe')}"
        )
    selected = variants[variant]
    if not isinstance(selected, Mapping):
        raise ValidationError(f"{context}: selected recipe variant must be a mapping")
    if "hardware" not in policy:
        policy["hardware"] = serving._infer_variant_hardware(
            selected, context=f"{context}.variants.{variant}"
        )
    # Only CI needs a baseline ID. The selected asset is the default for new policies.
    if "golden_model_key" not in policy:
        assets = selected.get("assets") or recipe.get("ppu", {}).get("assets", {})
        policy["golden_model_key"] = assets.get("model")
    key = policy["golden_model_key"]
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", key):
        raise ValidationError(f"{context}: invalid golden_model_key")
    tiers = policy.get("tiers")
    if not isinstance(tiers, dict):
        return policy
    light = tiers.get("light_perf")
    if tier in (None, "light_perf") and isinstance(light, dict):
        light.setdefault("hardware", policy["hardware"])
        light.setdefault("variant", variant)
    sanity = tiers.get("model_sanity")
    if isinstance(sanity, dict) and "benchmark" in sanity:
        return policy
    if (
        tier in (None, "model_sanity")
        and isinstance(sanity, dict)
        and "preset" in sanity
    ):
        preset = sanity.pop("preset")
        if not isinstance(preset, str) or not preset.strip():
            raise ValidationError(
                f"{context}.tiers.model_sanity.preset must be a nonempty string"
            )
        if isinstance(sanity.get("stages"), list):
            for stage in sanity["stages"]:
                if isinstance(stage, dict):
                    if stage.get("preset", preset) != preset:
                        raise ValidationError(
                            f"{context}: all shared-server stages must agree on preset"
                        )
                    stage["preset"] = preset
    return policy


def policy_hardware(raw: Mapping[str, Any], *, context: str) -> str:
    """Filter jobs by board before validating any workload or deployment."""
    if "hardware" in raw:
        return raw["hardware"]
    path = _recipe_path(raw, context=context, base_dir=serving.REPO_ROOT)
    target = {key: raw[key] for key in ("recipe", "variant") if key in raw}
    return _bind_policy(target, serving._load_yaml(path), context=context, tier=None)[
        "hardware"
    ]


def load_policy(
    policy_path: Path, *, tier: str | None = None, base_dir: Path | None = None
) -> dict[str, Any]:
    """Read CI settings with model identity and deployment defaults inherited from the recipe."""
    raw = serving._load_yaml(policy_path)
    context = str(policy_path)
    path = _recipe_path(raw, context=context, base_dir=base_dir or serving.REPO_ROOT)
    return _bind_policy(raw, serving._load_yaml(path), context=context, tier=tier)


def default_checkpoint(policy: Mapping[str, Any]) -> str:
    """Checkpoint provided by the container when no snapshot is selected."""
    path = _recipe_path(policy, context="container", base_dir=serving.REPO_ROOT)
    recipe = serving._load_yaml(path)
    return recipe["ppu"].get("hf_model_id") or recipe["model"]["model_id"]


def _light_perf_engine(engine, metric):
    # A steady-state window needs per-request timestamps from a running server.
    return "one_batch_server" if metric == STEADY_STATE_METRIC else engine


def _one_batch_kv_budget(shape, flags):
    # Direct one_batch prefill is unchunked. Leave room for activations instead
    # of allowing the serving cache to fill all available device memory.
    # Round each sequence up for paged allocation and reserve one extra page
    # per request. Keep the aggregate on a 4K token boundary for pool alignment.
    page = int(flags.get("--page-size") or 128)
    if page <= 0:
        raise ValidationError("one_batch requires a positive --page-size")
    length = max(shape["input_len"]) + shape["output_len"]
    pages_per_request = (length + page - 1) // page + 1
    tokens = shape["batch_size"] * pages_per_request * page
    return ((tokens + 4095) // 4096) * 4096


def checkpoint_lookup_id(identity: Mapping[str, Any]) -> str:
    """Private quantizations can share the public model ID but not its weights."""
    repo = identity["hf_model_id"]
    if identity.get("requires_assets_map"):
        return f"{repo.split('/')[0]}/{identity['assets']['model']}"
    return repo


def resolve_test_from_doc(
    recipe: Mapping[str, Any],
    *,
    recipe_label: str,
    policy: Mapping[str, Any] | None = None,
    policy_label: str = "",
    tier: str | None = None,
    variant: str | None = None,
    hardware: str | None = None,
    preset: str | None = None,
    case_id: str | None = None,
    cache: str | None = None,
    dummy_weights: bool = False,
    layer_override: Any = _UNSET,
    assets_map_path: Path | None = None,
    cache_revision: str | None = None,
    host: str = "127.0.0.1",
    port: int = 9985,
    served_model_name: str | None = None,
    include_runner_flags: bool = True,
    plan_assets: bool = False,
) -> dict[str, Any]:
    """Apply only CI switches to a serving plan and compute its cache identity."""
    if policy is not None:
        policy = _bind_policy(
            policy, recipe, context=policy_label or recipe_label, tier=tier
        )
    if policy is None and tier == "light_perf":
        raise ValidationError("light_perf requires a policy")

    if case_id is not None and tier != "light_perf":
        raise ValidationError("--case-id is only supported for light_perf")

    eff_cache = cache
    eff_dummy = dummy_weights
    eff_layers: int | str | None = None if layer_override is _UNSET else layer_override
    eff_preset = preset
    eff_variant = (
        variant
        if variant is not None
        else (policy.get("variant") if policy is not None else None) or "default"
    )
    benchmark_engine = None
    kv_cache_tokens = None

    if policy is not None:
        if tier is None:
            raise ValidationError("--tier is required when --policy is supplied")
        policy_model_id = policy.get("model_id")
        recipe_model_id = recipe["model"]["model_id"]
        if policy_model_id != recipe_model_id:
            raise ValidationError(
                f"{policy_label or recipe_label}: policy model_id {policy_model_id!r} "
                f"does not match recipe model.model_id {recipe_model_id!r}"
            )
        tiers = policy.get("tiers", {})
        if tier not in tiers:
            raise ValidationError(f"{policy_label}: tier {tier!r} not found")
        tier_cfg = tiers[tier]
        if tier == "fast_sanity":
            if eff_cache is None:
                eff_cache = tier_cfg.get("cache", "enabled")
            if not dummy_weights:
                eff_dummy = bool(tier_cfg.get("dummy_weights", True))
            if layer_override is _UNSET and "layer_override" in tier_cfg:
                eff_layers = tier_cfg["layer_override"]
            if eff_preset is None:
                eff_preset = tier_cfg.get("preset")
        elif tier == "model_sanity":
            if "benchmark" in tier_cfg:
                if (
                    eff_cache not in (None, "disabled")
                    or eff_dummy
                    or eff_layers is not None
                    or (preset is not None and preset != tier_cfg.get("preset"))
                    or eff_variant != policy.get("variant", "default")
                ):
                    raise ValidationError(
                        "online benchmarks require the selected full model and disabled cache"
                    )
                eff_cache = "disabled"
                eff_preset = tier_cfg.get("preset")
            stages = tier_cfg.get("stages", [])
            if eff_cache is None and stages:
                eff_cache = stages[0].get("cache", "enabled")
            for st in stages:
                if eff_preset is None and st.get("preset"):
                    eff_preset = st["preset"]
                    break
        elif tier == "light_perf":
            hardware = tier_cfg["hardware"]
            eff_dummy = tier_cfg["dummy_weights"]
            case = next(
                (case for case in tier_cfg["cases"] if case["id"] == case_id), None
            )
            if case is None:
                raise ValidationError("light_perf requires a case ID from the policy")
            if preset is not None:
                raise ValidationError(
                    "light_perf selects the serving preset from the case"
                )
            eff_variant = case.get("variant", tier_cfg["variant"])
            eff_preset = case.get("preset")
            benchmark_engine = _light_perf_engine(
                case.get("engine", tier_cfg["engine"]), case["threshold"]["metric"]
            )
            if benchmark_engine == "one_batch":
                kv_cache_tokens = tier_cfg.get("kv_cache_tokens")
            if eff_cache is None:
                eff_cache = case.get("cache")

    policy_hw = policy.get("hardware") if policy is not None else None
    if hardware is not None and policy_hw is not None and policy_hw != hardware:
        raise ValidationError(
            f"{recipe_label}: requested hardware {hardware!r} conflicts with policy hardware {policy_hw!r}"
        )
    assets_map = serving._load_assets_map(assets_map_path)
    result = serving._resolve_server_from_doc(
        recipe,
        recipe_label=recipe_label,
        variant=eff_variant,
        preset=eff_preset,
        hardware=hardware if hardware is not None else policy_hw,
        assets_map=assets_map,
        host=host,
        port=port,
        served_model_name=served_model_name,
        # Planning a CI job precedes loading the private checkpoint mapping.
        # Once an assets file is supplied, validate every required entry.
        runtime=include_runner_flags
        and (not plan_assets or assets_map_path is not None),
    )
    if recipe["variants"][eff_variant].get("requires_assets_map"):
        result["requires_assets_map"] = True
    if policy is not None:
        result["golden_model_key"] = policy["golden_model_key"]
        if tier == "model_sanity" and "benchmark" in tier_cfg:
            if (
                type(tier_cfg.get("devices")) is not int
                or tier_cfg["devices"] != result["ppu_count"]
            ):
                raise ValidationError(
                    "online performance reference device count does not match the recipe"
                )
            if tier_cfg.get("cuda_log_stderr") is True:
                result["server_env"]["CUDA_LOG_FILE"] = "stderr"
            if tier_cfg.get("cuda_graph_sync") is True:
                result["server_env"]["SGLANG_DEBUG_CUDA_GRAPH_SYNC"] = "1"
            if tier_cfg.get("cuda_peek") is True:
                result["server_env"]["SGLANG_DEBUG_CUDA_PEEK"] = "1"
            result["online_bench"] = tier_cfg
            result["gsm8k"] = tier_cfg["benchmark"] == "decode"
        if (
            tier == "model_sanity"
            and tier_cfg.get("accuracy_baseline_established") is False
        ):
            result["accuracy_baseline_established"] = False
    if tier == "model_sanity":
        # Simulated acceptance is a throughput-only setting. Evaluate the
        # actual draft/verifier pair when scoring the same deployment.
        for key in tuple(result["server_env"]):
            if key.startswith("SGLANG_SIMULATE_ACC_"):
                del result["server_env"][key]
    ordered = serving._parse_flag_entries(result["flags"])
    if eff_cache == "enabled":
        ordered = _remove_flag_entries(ordered, ["--disable-radix-cache"])
    elif eff_cache == "disabled":
        ordered = _apply_flag_entries(ordered, ["--disable-radix-cache"])
    elif eff_cache is not None:
        raise ValidationError(f"unsupported cache value: {eff_cache!r}")

    if tier == "light_perf" and eff_layers is not None:
        raise ValidationError("light_perf requires the full model")
    if tier == "light_perf" and case["threshold"]["metric"] == STEADY_STATE_METRIC:
        # Inspect the final deployment, including preset removals. A synthetic
        # draft model cannot measure the acceptance of the deployed weights.
        if not any(
            name == "--speculative-algorithm" and value for name, value, _ in ordered
        ):
            raise ValidationError(
                f"{case_id}: steady-state decode requires speculative decoding"
            )
        eff_dummy = False
    if benchmark_engine == "one_batch" and kv_cache_tokens is None:
        flags = {name: value for name, value, _ in ordered}
        if "--max-total-tokens" not in flags:
            kv_cache_tokens = _one_batch_kv_budget(case["input"], flags)
    if kv_cache_tokens is not None:
        if any(flag == "--max-total-tokens" for flag, _, _ in ordered):
            raise ValidationError(
                "kv_cache_tokens conflicts with recipe --max-total-tokens"
            )
        ordered = _apply_flag_entries(
            ordered, ["--max-total-tokens", str(kv_cache_tokens)]
        )
    if include_runner_flags and tier != "light_perf":
        ordered = _apply_flag_entries(ordered, ["--enable-metrics"])
    if eff_dummy:
        # DummyModelLoader rejects options meant for loading checkpoint weights.
        ordered = _remove_flag_entries(ordered, ["--model-loader-extra-config"])
        ordered = _apply_flag_entries(ordered, ["--load-format", "dummy"])
    if eff_layers is not None:
        if type(eff_layers) is not int or eff_layers < 1:
            raise ValidationError(
                f"layer_override must be a positive int or None, got {eff_layers!r}"
            )
        ordered = _merge_json_flag(
            ordered,
            "--json-model-override-args",
            {"num_hidden_layers": eff_layers},
        )

    eff_assets = result["assets"]
    if (
        tier == "light_perf"
        and assets_map_path is not None
        and not set(eff_assets.values()) <= assets_map.keys()
    ):
        raise ValidationError(
            f"{recipe_label}: light_perf requires model and tokenizer asset mappings"
        )
    flags_only = _render_entries(ordered)
    resolved_model, resolved_tokenizer = (
        result["resolved_model"],
        result["resolved_tokenizer"],
    )
    if benchmark_engine:
        argv = (
            serving.model_argv(
                f"sglang.benchmark.{benchmark_engine}",
                resolved_model,
                resolved_tokenizer,
            )
            + flags_only
        )
        result.update(benchmark_engine=benchmark_engine, case_id=case_id)
    else:
        argv = serving.server_argv(
            resolved_model,
            resolved_tokenizer,
            result["served_name"],
            host,
            port,
            flags_only,
        )

    digest_payload: dict[str, Any] = {
        "framework": recipe["ppu"]["framework"],
        "model_id": recipe["model"]["model_id"],
        "hf_model_id": result["hf_model_id"],
        "variant": eff_variant,
        "hardware": result["hardware"],
        "preset": eff_preset,
        "tier": tier,
        "cache": eff_cache,
        "dummy_weights": eff_dummy,
        "layer_override": eff_layers,
        "flags": _canonical_flags(ordered),
        "server_env": dict(sorted(result["server_env"].items())),
    }
    if "online_bench" in result:
        digest_payload["online_workload"] = online_workload(tier_cfg)
    if eff_assets != recipe["ppu"]["assets"]:
        digest_payload["assets"] = dict(sorted(eff_assets.items()))
    if resolved_tokenizer != resolved_model:
        digest_payload["distinct_tokenizer"] = resolved_tokenizer
    if cache_revision is not None:
        digest_payload["cache_revision"] = cache_revision
    if benchmark_engine is not None:
        digest_payload["benchmark_engine"] = benchmark_engine
        digest_payload["case_id"] = case_id
    config_digest = hashlib.sha256(
        json.dumps(digest_payload, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
    ).hexdigest()
    result.update(
        argv=argv,
        flags=flags_only,
        tier=tier,
        config_digest=config_digest,
        layer_override=eff_layers,
        dummy_weights=eff_dummy,
    )
    return result


def resolve_test(policy_path: Path, *, tier: str, **options: Any) -> dict[str, Any]:
    """Resolve one CI job. The policy is the sole source of its recipe reference."""
    return resolve_config(None, policy_path=policy_path, tier=tier, **options)


def resolve_config(
    recipe_path: Path | None,
    *,
    policy_path: Path | None = None,
    tier: str | None = None,
    variant: str | None = None,
    hardware: str | None = None,
    preset: str | None = None,
    case_id: str | None = None,
    cache: str | None = None,
    dummy_weights: bool = False,
    layer_override: Any = _UNSET,
    assets_map_path: Path | None = None,
    cache_revision: str | None = None,
    host: str = "127.0.0.1",
    port: int = 9985,
    served_model_name: str | None = None,
) -> dict[str, Any]:
    """Resolve recipe + optional policy tier into effective SGLang argv, env, and digest."""
    if case_id is not None and tier != "light_perf":
        raise ValidationError("--case-id is only supported for light_perf")
    policy = None
    if policy_path is not None:
        policy = serving._load_yaml(policy_path)
        referenced = _recipe_path(
            policy, context=str(policy_path), base_dir=serving.REPO_ROOT
        )
        if recipe_path is not None and recipe_path.resolve() != referenced.resolve():
            raise ValidationError(
                f"{tier} recipe must match the validated policy reference"
            )
        recipe_path = referenced
    if recipe_path is None:
        raise ValidationError("a recipe or policy is required")
    recipe = serving._load_yaml(recipe_path)
    serving.validate_serving_recipe_structure(
        recipe, context=str(recipe_path), validate_expansions=False
    )
    if policy is not None:
        policy = _bind_policy(policy, recipe, context=str(policy_path), tier=tier)
        perf = _validate_bound_policy(
            policy,
            recipe,
            context=str(policy_path),
            base_dir=serving.REPO_ROOT,
            tier=tier,
        )
    if tier == "e2e_perf":
        if policy is None:
            raise ValidationError(
                "e2e_perf requires a policy with a selected deployment"
            )
        if (
            preset is not None
            or cache not in (None, perf["pd_config"]["cache"])
            or dummy_weights
            or (layer_override is not _UNSET and layer_override is not None)
        ):
            raise ValidationError(
                "e2e_perf requires full weights and the selected deployment cache and role presets"
            )
        if hardware is not None and hardware != policy["hardware"]:
            raise ValidationError("e2e_perf hardware conflicts with policy")
        if variant is not None and variant != policy.get("variant", "default"):
            raise ValidationError("e2e_perf variant conflicts with policy")
        assert perf is not None
        for role in perf["pd_config"]["roles"].values():
            role["resolved"] = resolve_test_from_doc(
                recipe,
                recipe_label=str(recipe_path),
                preset=role["preset"],
                variant=policy.get("variant", "default"),
                hardware=policy["hardware"],
                cache=role.get("cache", perf["pd_config"]["cache"]),
                assets_map_path=assets_map_path,
                plan_assets=True,
                cache_revision=cache_revision,
                host="0.0.0.0",
                port=role["port"],
                served_model_name=served_model_name,
            )
        roles = list(perf["pd_config"]["roles"].values())
        for prefill in (role for role in roles if role["kind"] == "prefill"):
            for decode in (role for role in roles if role["kind"] == "decode"):
                serving._validate_pd_disagg_pair(
                    prefill["resolved"],
                    decode["resolved"],
                    context=f"{recipe_path}:pd_pair",
                )
        resolved = copy.deepcopy(roles[0]["resolved"])
        nodes, width = pd_allocation(perf["pd_config"]["nodes"], policy["hardware"])
        resolved.update(
            perf,
            tier=tier,
            preset=None,
            nodes=nodes,
            devices_per_node=width,
            ppu_count=nodes * width,
            topology={"kind": "pd_disagg", "nodes": nodes, "devices_per_node": width},
        )
        resolved.pop("config_digest")
        resolved["config_digest"] = hashlib.sha256(
            json.dumps(resolved, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return resolved

    resolved = resolve_test_from_doc(
        recipe,
        recipe_label=str(recipe_path),
        policy=policy,
        plan_assets=policy is not None,
        policy_label=str(policy_path) if policy_path is not None else "",
        tier=tier,
        variant=variant,
        hardware=hardware,
        preset=preset,
        case_id=case_id,
        cache=cache,
        dummy_weights=dummy_weights,
        layer_override=layer_override,
        assets_map_path=assets_map_path,
        cache_revision=cache_revision,
        host=host,
        port=port,
        served_model_name=served_model_name,
    )
    if tier != "light_perf" and resolved["topology"]["kind"] == "pd_disagg":
        role = resolved["topology"]["role"]
        peer_role = "decode" if role == "prefill" else "prefill"
        suffix = resolved["preset"].removeprefix(f"pd_{role}")
        peer_preset = f"pd_{peer_role}{suffix}"
        peer_resolved = resolve_test_from_doc(
            recipe,
            recipe_label=str(recipe_path),
            variant=resolved["variant"],
            hardware=resolved["hardware"],
            preset=peer_preset,
            plan_assets=policy is not None,
            cache=cache,
            dummy_weights=dummy_weights,
            layer_override=layer_override,
            assets_map_path=assets_map_path,
            cache_revision=cache_revision,
            host=host,
            port=port,
            served_model_name=served_model_name,
        )
        prefill_res, decode_res = (
            (resolved, peer_resolved)
            if role == "prefill"
            else (peer_resolved, resolved)
        )
        serving._validate_pd_disagg_pair(
            prefill_res,
            decode_res,
            context=f"{recipe_path}:{resolved['variant']}:{resolved['hardware']}:pd_pair",
        )
    return resolved


def _validate_stage_cache_rules(
    stage: dict[str, Any],
    *,
    resolved_flags: list[str],
    context: str,
) -> None:
    kind = stage.get("kind")
    cache = stage.get("cache")
    cache_mode = stage.get("cache_mode")
    if kind in {"sanity", "evalscope"}:
        if cache != "enabled":
            raise ValidationError(f"{context}: kind={kind!r} requires cache='enabled'")
        if any(
            f in resolved_flags for f in ("--disable-cuda-graph", "--enforce-eager")
        ):
            raise ValidationError(
                f"{context}: kind={kind!r} cannot run with --disable-cuda-graph or --enforce-eager"
            )
    elif kind == "bench":
        if cache == "enabled" and cache_mode not in ALLOWED_CACHE_MODES:
            raise ValidationError(
                f"{context}: bench with cache='enabled' requires cache_mode in {sorted(ALLOWED_CACHE_MODES)}"
            )
        if cache not in {"enabled", "disabled"}:
            raise ValidationError(f"{context}: invalid bench cache={cache!r}")
        bench_input = stage.get("input")
        if isinstance(bench_input, dict) and "range_ratio" in bench_input:
            ratio = bench_input["range_ratio"]
            if (
                isinstance(ratio, bool)
                or not isinstance(ratio, int | float)
                or not (0.0 <= float(ratio) <= 1.0)
            ):
                raise ValidationError(
                    f"{context}: input.range_ratio must be in [0.0, 1.0], got {ratio!r}"
                )


def _validate_performance_workload(workload: Any, *, context: str) -> None:
    try:
        validate_performance_workload(workload)
    except ValueError as exc:
        raise ValidationError(f"{context}: {exc}") from exc


def _validate_e2e_perf(
    cfg: Any,
    *,
    recipe: Mapping[str, Any],
    variant: str,
    hardware: str,
    context: str,
    base_dir: Path,
    golden_model_key: str,
) -> dict[str, Any]:
    """Resolve the policy's named deployment and check workloads against the Golden."""
    cfg = _check_keys(
        cfg,
        allowed={
            "deployment",
            "stages",
            "golden_profile",
            "baseline_established",
            "gsm8k",
            "accuracy_baseline_established",
        },
        required={"deployment", "stages"},
        context=context,
    )
    name = cfg["deployment"]
    try:
        validate_deployment_name(name)
    except ValueError as exc:
        raise ValidationError(f"{context}: {exc}") from exc
    if name not in recipe.get("deployments", {}):
        raise ValidationError(f"{context}: unknown PD deployment {name!r}")
    pd = serving.resolve_pd_deployment(
        recipe["deployments"][name],
        recipe=recipe,
        variant=variant,
        hardware=hardware,
        context=context,
    )
    if "gsm8k" in cfg and cfg["gsm8k"] is not True:
        raise ValidationError(f"{context}: set gsm8k to true or omit it")
    if "accuracy_baseline_established" in cfg and (
        not cfg.get("gsm8k") or cfg["accuracy_baseline_established"] is not False
    ):
        raise ValidationError(f"{context}: accuracy collection requires gsm8k: true")
    if "baseline_established" in cfg and cfg["baseline_established"] is not False:
        raise ValidationError(f"{context}: only false enables performance collection")
    profile = cfg.get("golden_profile")
    if "golden_profile" in cfg and profile is None:
        raise ValidationError(f"{context}: invalid performance Golden profile")
    golden_rel, chip = golden_path_for(
        {
            "golden_model_key": golden_model_key,
            "hardware": hardware,
            "tier": "e2e_perf",
            "golden_profile": profile,
        }
    )
    golden_path = base_dir / golden_rel
    if not golden_path.resolve().is_relative_to(
        (base_dir / "test/ppu/golden").resolve()
    ):
        raise ValidationError(f"{context}: unsafe performance Golden path")
    try:
        golden = load_performance_golden(
            golden_path,
            model=golden_model_key,
            chip=chip,
            collect=cfg.get("baseline_established") is False,
        )
    except (OSError, ValueError) as exc:
        raise ValidationError(f"{context}: invalid performance Golden: {exc}") from exc
    stages = cfg["stages"]
    if type(stages) is not list or not stages:
        raise ValidationError(f"{context}: e2e_perf requires benchmark stages")
    stage_keys = BENCH_WORKLOAD_FIELDS | {"id", "kind", "timeout_s", "repeats"}
    workloads = {}
    sample_count = 0
    for stage in stages:
        _check_keys(stage, allowed=stage_keys, required=stage_keys, context=context)
        if (
            type(stage["id"]) is not str
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", stage["id"])
            or stage["id"] in workloads
            or stage["kind"] != "bench"
        ):
            raise ValidationError(
                f"{context}: benchmark stages require unique IDs and kind=bench"
            )
        workload = {key: stage[key] for key in BENCH_WORKLOAD_FIELDS}
        _validate_performance_workload(workload, context=context)
        if workload["cache"] != pd["cache"]:
            raise ValidationError(
                f"{context}: workload cache conflicts with PD deployment"
            )
        if type(stage["timeout_s"]) is not int or stage["timeout_s"] <= 0:
            raise ValidationError(f"{context}: timeout_s must be a positive integer")
        if type(stage["repeats"]) is not int or not 1 <= stage["repeats"] <= 10:
            raise ValidationError(f"{context}: repeats must be an integer in [1, 10]")
        sample_count += len(stage["concurrencies"]) * stage["repeats"]
        workloads[stage["id"]] = workload
    if sample_count > 32:
        raise ValidationError(
            f"{context}: configured performance samples must not exceed 32"
        )
    if golden is not None:
        ids = set(workloads)
        _check_keys(golden["performance"], allowed=ids, required=ids, context=context)
        for stage_id, baseline in golden["performance"].items():
            _check_keys(
                baseline,
                allowed={"workload", "metrics"},
                required={"workload", "metrics"},
                context=context,
            )
            _validate_performance_workload(baseline["workload"], context=context)
            if baseline["workload"] != workloads[stage_id]:
                raise ValidationError(
                    f"{context}: performance Golden workload mismatch for {stage_id}"
                )
            try:
                validate_performance_golden_metrics(
                    baseline["metrics"], workloads[stage_id]["engine"]
                )
            except ValueError as exc:
                raise ValidationError(f"{context}: {exc}") from exc
    result = {
        "deployment": name,
        "pd_config": pd,
        "golden_model_key": golden_model_key,
        "golden": golden,
        "stages": copy.deepcopy(stages),
    }
    for key in ("baseline_established", "gsm8k", "accuracy_baseline_established"):
        if key in cfg:
            result[key] = cfg[key]
    if profile is not None:
        result["golden_profile"] = profile
    return result


def _validate_light_perf(
    tier, recipe: Mapping[str, Any] | None, *, context: str
) -> None:
    keys = {"engine", "hardware", "variant", "dummy_weights", "cases"}
    _check_keys(
        tier,
        allowed=keys | {"kv_cache_tokens"},
        required=keys,
        context=context,
    )
    if tier["engine"] not in tuple(LIGHT_PERF_METRICS) or tier["hardware"] not in (
        "zhenwu_810e",
        "zhenwu_m890",
    ):
        raise ValidationError(f"{context}: invalid engine or hardware")
    if type(tier["dummy_weights"]) is not bool:
        raise ValidationError(f"{context}: dummy_weights must be a boolean")
    if recipe is None:
        raise ValidationError(f"{context}: requires a recipe")
    if not isinstance(tier["variant"], str) or tier["variant"] not in recipe.get(
        "variants", {}
    ):
        raise ValidationError(f"{context}: unknown recipe variant")
    cases = tier["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValidationError(f"{context}: cases must be a nonempty list")
    seen = set()
    for index, case in enumerate(cases):
        location = f"{context}.cases[{index}]"
        keys = {"id", "input", "threshold"}
        _check_keys(
            case,
            allowed=keys
            | {
                "engine",
                "cache",
                "variant",
                "preset",
                "warmup_per_shape",
                "samples_per_shape",
            },
            required=keys,
            context=location,
        )
        engine = case.get("engine", tier["engine"])
        if engine not in tuple(LIGHT_PERF_METRICS) or case.get("cache") not in (
            None,
            "enabled",
            "disabled",
        ):
            raise ValidationError(f"{location}: invalid benchmark engine or cache")
        case_id = case["id"]
        if (
            not isinstance(case_id, str)
            or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", case_id)
            or case_id in seen
        ):
            raise ValidationError(f"{location}: expected a unique case ID")
        seen.add(case_id)
        if "variant" in case:
            variant = case["variant"]
            if not isinstance(variant, str) or variant not in recipe["variants"]:
                raise ValidationError(f"{location}: unknown recipe variant")
            # All cases in a job share the cached checkpoint and tokenizer.
            identities = [
                _effective_variant_identity(
                    recipe["ppu"], recipe["model"], recipe["variants"][name]
                )
                for name in (tier["variant"], variant)
            ]
            if bool(
                recipe["variants"][tier["variant"]].get("requires_assets_map")
            ) != bool(recipe["variants"][variant].get("requires_assets_map")) or any(
                identities[0][key] != identities[1][key]
                for key in ("assets", "hf_model_id")
            ):
                raise ValidationError(f"{location}: cases must share model assets")
        if "preset" in case:
            preset = case["preset"]
            if not isinstance(preset, str) or preset not in recipe.get("presets", {}):
                raise ValidationError(f"{location}: unknown recipe preset")
        keys = {"batch_size", "input_len", "output_len"}
        shape = _check_keys(
            case["input"], allowed=keys, required=keys, context=location
        )
        lengths = shape["input_len"]
        if (
            not isinstance(lengths, list)
            or not lengths
            or any(type(n) is not int or n <= 0 for n in lengths)
            or len(set(lengths)) != len(lengths)
            or any(
                type(shape[key]) is not int or shape[key] <= 0
                for key in ("batch_size", "output_len")
            )
        ):
            raise ValidationError(f"{location}: expected positive, distinct shapes")
        if "warmup_per_shape" in case and (
            type(case["warmup_per_shape"]) is not bool or shape["output_len"] != 1
        ):
            raise ValidationError(
                f"{location}: warmup_per_shape requires a boolean and prefill"
            )
        if "samples_per_shape" in case and (
            type(case["samples_per_shape"]) is not int
            or case["samples_per_shape"] not in (1, 3)
            or shape["output_len"] != 1
        ):
            raise ValidationError(
                f"{location}: samples_per_shape must be 1 or 3 for prefill"
            )
        threshold = _check_keys(
            case["threshold"],
            allowed={
                "metric",
                "min_tokens_per_s",
                "allowed_drop_ratio",
                "baseline_established",
            },
            required={"metric"},
            context=location,
        )
        metric = threshold["metric"]
        engine = _light_perf_engine(engine, metric)
        if "kv_cache_tokens" in tier and metric != STEADY_STATE_METRIC:
            budget = tier["kv_cache_tokens"]
            needed = shape["batch_size"] * (max(lengths) + shape["output_len"])
            if engine != "one_batch" or type(budget) is not int or budget < needed:
                raise ValidationError(
                    f"{location}: kv_cache_tokens requires one_batch and at least {needed} tokens"
                )
        if "baseline_established" in threshold:
            if threshold["baseline_established"] is not False or set(threshold) != {
                "metric",
                "baseline_established",
            }:
                raise ValidationError(
                    f"{location}: calibration cannot specify a throughput floor"
                )
        elif "min_tokens_per_s" not in threshold:
            raise ValidationError(f"{location}: missing min_tokens_per_s")
        floor = threshold.get("min_tokens_per_s")
        allowed_drop = threshold.get("allowed_drop_ratio", 0)
        if isinstance(floor, dict):
            if any(type(length) is not int for length in floor) or set(floor) != set(
                lengths
            ):
                raise ValidationError(
                    f"{location}: throughput thresholds must cover every input length"
                )
            floors = floor.values()
        elif "min_tokens_per_s" in threshold:
            floors = (floor,)
        else:
            floors = ()
        if (
            not isinstance(metric, str)
            or metric not in LIGHT_PERF_METRICS[engine]
            or (
                metric
                in (
                    "median_decode_throughput",
                    STEADY_STATE_METRIC,
                    "output_throughput",
                    "overall_throughput",
                )
                and shape["output_len"] <= 1
            )
            or type(allowed_drop) not in (int, float)
            or not 0 <= allowed_drop < 1
            or any(
                type(value) not in (int, float) or not 0 < value < math.inf
                for value in floors
            )
        ):
            raise ValidationError(f"{location}: invalid throughput threshold")


def validate_policy_structure(
    policy: dict[str, Any],
    *,
    context: str,
    base_dir: Path | None = None,
    tier: str | None = None,
) -> dict[str, Any] | None:
    """Validate structure, cache guardrails, and redaction for ``ppu-test-policy/v1``."""
    base_dir = base_dir or serving.REPO_ROOT
    rec_doc = None
    if isinstance(policy, dict) and "recipe" in policy:
        recipe_path = _recipe_path(policy, base_dir=base_dir, context=context)
        rec_doc = serving._load_yaml(recipe_path)
        serving.validate_serving_recipe_structure(
            rec_doc, context=str(recipe_path), validate_expansions=False
        )
        policy = _bind_policy(policy, rec_doc, context=context, tier=tier)
    return _validate_bound_policy(
        policy, rec_doc, context=context, base_dir=base_dir, tier=tier
    )


def _validate_bound_policy(
    policy: dict[str, Any],
    rec_doc: Mapping[str, Any] | None,
    *,
    context: str,
    base_dir: Path,
    tier: str | None,
) -> dict[str, Any] | None:
    _check_keys(
        policy,
        allowed={
            "schema_version",
            "model_id",
            "recipe",
            "variant",
            "golden_model_key",
            "hardware",
            "frameworks",
            "measurement",
            "accuracy_gate",
            "eval_defaults",
            "replaces_legacy_cases",
            "scope",
            "stages",
            "tiers",
        },
        required={"schema_version", "model_id", "hardware"},
        context=context,
    )
    if policy["schema_version"] != POLICY_SCHEMA:
        raise ValidationError(f"{context}: schema_version must be {POLICY_SCHEMA!r}")
    if (
        not isinstance(policy["hardware"], str)
        or policy["hardware"] not in SUPPORTED_HARDWARE
    ):
        raise ValidationError(
            f"{context}.hardware invalid: {policy['hardware']!r}; "
            f"expected one of {sorted(SUPPORTED_HARDWARE)}"
        )
    if policy.get("scope", "both") not in ("pr", "nightly", "both"):
        raise ValidationError(f"{context}: invalid policy scope")
    if (
        policy.get("scope") == "nightly"
        and {"fast_sanity", "light_perf"} & policy.get("tiers", {}).keys()
    ):
        raise ValidationError(f"{context}: Fast Sanity and Light Perf belong to PR CI")
    if "tiers" not in policy and "stages" not in policy:
        raise ValidationError(f"{context}: policy must define 'tiers' or 'stages'")
    if not isinstance(policy["model_id"], str) or not policy["model_id"].strip():
        raise ValidationError(f"{context}.model_id must be non-empty string")
    if "variant" in policy and (
        not isinstance(policy["variant"], str) or not policy["variant"].strip()
    ):
        raise ValidationError(f"{context}.variant must be non-empty string")
    policy_variant = policy.get("variant", "default")

    if rec_doc is not None:
        recipe_model_id = rec_doc["model"]["model_id"]
        if policy["model_id"] != recipe_model_id:
            raise ValidationError(
                f"{context}: policy model_id {policy['model_id']!r} does not match "
                f"recipe {policy['recipe']} model.model_id {recipe_model_id!r}"
            )
        var_cfg = rec_doc["variants"][policy_variant]
        _validate_hardware_precision(
            hardware=policy["hardware"],
            precision=var_cfg.get("precision"),
            context=f"{context} ({policy['recipe']}#{policy_variant})",
        )
        var_explicit_hw = var_cfg.get("hardware")
        if var_explicit_hw is not None and var_explicit_hw != policy["hardware"]:
            raise ValidationError(
                f"{context}: variant {policy_variant!r} in {policy['recipe']} targets hardware "
                f"{var_explicit_hw!r}, incompatible with policy hardware {policy['hardware']!r}"
            )

    tiers = policy.get("tiers", {})
    if tier is not None:
        if not isinstance(tiers, dict) or tier not in tiers:
            raise ValidationError(f"{context}: selected tier not found")
        tiers = {tier: tiers[tier]}
    if tiers:
        _check_keys(
            tiers,
            allowed=POLICY_TIERS,
            context=f"{context}.tiers",
        )
    perf = None
    if "e2e_perf" in tiers:
        if rec_doc is None:
            raise ValidationError(f"{context}: e2e_perf requires a standard recipe")
        perf = _validate_e2e_perf(
            tiers["e2e_perf"],
            recipe=rec_doc,
            variant=policy_variant,
            hardware=policy["hardware"],
            golden_model_key=policy["golden_model_key"],
            context=f"{context}.tiers.e2e_perf",
            base_dir=base_dir,
        )
    if "replaces_legacy_cases" in policy and tier is None:
        cases = policy["replaces_legacy_cases"]
        if (
            not isinstance(cases, list)
            or not cases
            or any(not isinstance(case, str) or not case.strip() for case in cases)
            or len(set(cases)) != len(cases)
        ):
            raise ValidationError(
                f"{context}.replaces_legacy_cases must be a nonempty list of unique case IDs"
            )
        if "model_sanity" not in tiers:
            raise ValidationError(
                f"{context}.replaces_legacy_cases requires tiers.model_sanity"
            )
    if tiers:
        if "light_perf" in tiers:
            _validate_light_perf(
                tiers["light_perf"], rec_doc, context=f"{context}.tiers.light_perf"
            )
        if "fast_sanity" in tiers:
            fs = _check_keys(
                tiers["fast_sanity"],
                allowed={
                    "dummy_weights",
                    "layer_override",
                    "fallback_full_layers",
                    "cache",
                    "preset",
                    "probe",
                    "pr_default",
                },
                required={"dummy_weights", "cache", "probe"},
                context=f"{context}.tiers.fast_sanity",
            )
            lo = fs.get("layer_override")
            if (
                fs["dummy_weights"] is not True
                or (
                    "layer_override" in fs
                    and lo is not None
                    and (type(lo) is not int or lo <= 0)
                )
                or (
                    "fallback_full_layers" in fs
                    and type(fs["fallback_full_layers"]) is not bool
                )
            ):
                raise ValidationError(
                    f"{context}: invalid fast sanity weight or layer policy"
                )
            if "pr_default" in fs and type(fs["pr_default"]) is not bool:
                raise ValidationError(
                    f"{context}: tiers.fast_sanity.pr_default must be a bool"
                )
            if fs["cache"] not in ("enabled", "disabled"):
                raise ValidationError(
                    f"{context}.tiers.fast_sanity.cache must be 'enabled' or 'disabled'"
                )
            if rec_doc is not None:
                resolve_test_from_doc(
                    rec_doc,
                    recipe_label=policy["recipe"],
                    variant=policy_variant,
                    hardware=policy["hardware"],
                    preset=fs.get("preset"),
                    cache=fs.get("cache"),
                    tier="fast_sanity",
                    plan_assets=True,
                )
        if (
            "model_sanity" in tiers
            and isinstance(tiers["model_sanity"], dict)
            and "benchmark" in tiers["model_sanity"]
        ):
            ms = _check_keys(
                tiers["model_sanity"],
                allowed={
                    "benchmark",
                    "preset",
                    "ready_timeout_s",
                    "cuda_log_stderr",
                    "cuda_graph_sync",
                    "cuda_peek",
                    "performance_baseline_established",
                    "devices",
                    "accuracy_baseline_established",
                    *ONLINE_SHAPE,
                    *ONLINE_REFERENCE,
                },
                required={"benchmark", *ONLINE_SHAPE},
                context=f"{context}.tiers.model_sanity",
            )
            if policy.get("scope") != "nightly" or rec_doc is None:
                raise ValidationError(
                    f"{context}: online benchmarks require a Nightly recipe policy"
                )
            for key in ("cuda_log_stderr", "cuda_graph_sync", "cuda_peek"):
                if key in ms and type(ms[key]) is not bool:
                    raise ValidationError(f"{context}: {key} must be a boolean")
            if "accuracy_baseline_established" in ms and (
                ms["benchmark"] != "decode"
                or ms["accuracy_baseline_established"] is not False
            ):
                raise ValidationError(
                    f"{context}: accuracy collection requires a decode benchmark"
                )
            if "ready_timeout_s" in ms and (
                type(ms["ready_timeout_s"]) is not int or ms["ready_timeout_s"] <= 0
            ):
                raise ValidationError(f"{context}: invalid online serving timeout")
            try:
                online_workload(ms)
            except ValueError as exc:
                raise ValidationError(f"{context}: {exc}") from exc
            resolve_test_from_doc(
                rec_doc,
                recipe_label=policy["recipe"],
                policy=policy,
                tier="model_sanity",
                plan_assets=True,
            )
        elif "model_sanity" in tiers:
            ms = _check_keys(
                tiers["model_sanity"],
                allowed={"stages", "ready_timeout_s", "accuracy_baseline_established"},
                required={"stages"},
                context=f"{context}.tiers.model_sanity",
            )
            if (
                "accuracy_baseline_established" in ms
                and ms["accuracy_baseline_established"] is not False
            ):
                raise ValidationError(
                    f"{context}.tiers.model_sanity: only false enables accuracy collection"
                )
            if "ready_timeout_s" in ms and (
                type(ms["ready_timeout_s"]) is not int or ms["ready_timeout_s"] <= 0
            ):
                raise ValidationError(
                    f"{context}.tiers.model_sanity.ready_timeout_s must be a positive integer"
                )
            if not isinstance(ms["stages"], list):
                raise ValidationError(
                    f"{context}.tiers.model_sanity.stages must be a list"
                )
            seen_kinds: set[str] = set()
            for idx, stage in enumerate(ms["stages"]):
                _check_keys(
                    stage,
                    allowed={
                        "id",
                        "kind",
                        "cache",
                        "cache_mode",
                        "preset",
                        "dataset",
                        "limit",
                        "seed",
                        "eval_batch_size",
                        "generation",
                        "probe",
                        "engine",
                        "input",
                        "concurrencies",
                        "request_count_by_concurrency",
                        "warmup_count_by_concurrency",
                    },
                    required={"id", "kind", "cache"},
                    context=f"{context}.tiers.model_sanity.stages[{idx}]",
                )
                stage_kind = stage["kind"]
                if stage_kind not in {"sanity", "evalscope", "bench"}:
                    raise ValidationError(
                        f"{context}.tiers.model_sanity.stages[{idx}]: invalid kind {stage_kind!r}"
                    )
                if stage_kind in seen_kinds:
                    raise ValidationError(
                        f"{context}.tiers.model_sanity: duplicate stage kind {stage_kind!r}"
                    )
                seen_kinds.add(stage_kind)
                flags: list[str] = []
                if rec_doc is not None:
                    resolved = resolve_test_from_doc(
                        rec_doc,
                        recipe_label=policy["recipe"],
                        variant=policy_variant,
                        hardware=policy["hardware"],
                        preset=stage.get("preset"),
                        cache=stage.get("cache"),
                        tier="model_sanity",
                        plan_assets=True,
                    )
                    flags = resolved["flags"]
                _validate_stage_cache_rules(
                    stage,
                    resolved_flags=flags,
                    context=f"{context}.tiers.model_sanity.stages[{idx}]",
                )
                if stage.get("cache") != "enabled":
                    raise ValidationError(
                        f"{context}.tiers.model_sanity.stages[{idx}]: requires cache='enabled' for shared model_sanity server"
                    )
                dataset_ref = stage.get("dataset")
                if dataset_ref is not None:
                    if not isinstance(dataset_ref, str) or "@" not in dataset_ref:
                        raise ValidationError(
                            f"{context}.tiers.model_sanity.stages[{idx}].dataset must be <id>@<version>"
                        )
                    ds_id, ds_ver = dataset_ref.split("@", 1)
                    ds_path = (
                        base_dir
                        / "test"
                        / "ppu"
                        / "policy"
                        / "datasets"
                        / f"{ds_id}.yaml"
                    )
                    if not ds_path.is_file():
                        raise ValidationError(
                            f"{context}: referenced dataset definition not found: {dataset_ref}"
                        )
                    ds_doc = serving._load_yaml(ds_path)
                    if (
                        ds_doc.get("id") != ds_id
                        or str(ds_doc.get("version")) != ds_ver
                    ):
                        raise ValidationError(
                            f"{context}: dataset {dataset_ref} version mismatch in {ds_path}"
                        )
            missing_kinds = sorted({"sanity", "evalscope", "bench"} - seen_kinds)
            if missing_kinds:
                raise ValidationError(
                    f"{context}.tiers.model_sanity: missing required stage kind(s): {', '.join(missing_kinds)}"
                )
            stage_presets = {stage.get("preset") for stage in ms["stages"]}
            if len(stage_presets) > 1:
                raise ValidationError(
                    f"{context}.tiers.model_sanity: all shared-server stages must agree on preset, "
                    f"got {sorted(str(p) for p in stage_presets)}"
                )

    for idx, stage in enumerate(policy.get("stages", []) if tier is None else []):
        _validate_stage_cache_rules(
            stage, resolved_flags=[], context=f"{context}.stages[{idx}]"
        )

    public_policy = policy if tier is None else {**policy, "tiers": tiers, "stages": []}
    for loc, s in _walk_strings(public_policy, context):
        findings = _scan_text(s, context=loc, allow_loopback=False)
        if findings:
            raise ValidationError("; ".join(findings))
    return perf

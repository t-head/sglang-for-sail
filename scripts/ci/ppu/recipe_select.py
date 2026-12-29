# SPDX-License-Identifier: Apache-2.0
"""Select CI policies declaring the tier, with capacity isolation for multi-node flagships."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

import yaml
from ppu_recipe import (
    DEFAULT_POLICY_ROOT,
    MAX_DEFAULT_810E_FAST_SANITY,
    POLICY_TIERS,
    REPO_ROOT,
    _load_yaml,
    golden_path_for,
    resolve_launched_gpu_ids,
    validate_paths,
)
from recipe_performance import MAX_PD_NODES
from recipe_policy import load_policy, policy_hardware, resolve_test

_BASE_DEFAULT_POLICY_ROOT = DEFAULT_POLICY_ROOT

SINGLE_NODE_MAX_DEVICES_BY_HARDWARE: dict[str, int] = {
    "zhenwu_m890": 8,
    "zhenwu_810e": 16,
}
SINGLE_NODE_WIDTHS_BY_HARDWARE: dict[str, frozenset[int]] = {
    "zhenwu_m890": frozenset({1, 2, 4, 8}),
    "zhenwu_810e": frozenset({1, 2, 4, 8, 16}),
}
BOARD_BY_HARDWARE: dict[str, str] = {
    "zhenwu_m890": "ZW-M890P",
    "zhenwu_810e": "OAM-810E",
}
SINGLE_NODE_CLUSTER_WIDTHS = frozenset({2, 4, 8})
ALL_CLUSTER_WIDTHS = frozenset({1, 2, 4, 8, 16})


def cluster_allocation(policy_path, tier, *, settings=None):
    if tier != "light_perf":
        nodes, width = cluster_topology(policy_path, tier)
        return width, nodes
    if settings is None:
        settings = load_policy(policy_path, tier=tier)["tiers"][tier]
    plans = [
        resolve_test(policy_path, tier=tier, case_id=case["id"])
        for case in settings["cases"]
    ]
    allocations = {
        (plan["hardware"], plan["ppu_count"], plan["nodes"]) for plan in plans
    }
    if len(allocations) != 1:
        raise ValueError("light_perf cases must use the same allocation")
    ((board, total, nodes),) = allocations
    if nodes != 1 and (
        nodes != 2
        or board != "zhenwu_m890"
        or total != 16
        or any(plan["benchmark_engine"] != "one_batch_server" for plan in plans)
    ):
        raise ValueError("multi-node light_perf requires one_batch_server on 2×8 890P")
    width = total // nodes
    if width not in SINGLE_NODE_WIDTHS_BY_HARDWARE[board] or any(
        plan["devices_per_node"] != width
        or plan["topology"]["kind"] != ("single_node" if nodes == 1 else "multi_node")
        for plan in plans
    ):
        raise ValueError(f"unsupported cluster topology for policy {policy_path.stem}")
    return width, nodes


def _allowed_cluster_widths(
    max_devices: int | None, *, hardware: str | None = None, tier: str | None = None
) -> frozenset[int]:
    if hardware == "zhenwu_810e":
        base = SINGLE_NODE_WIDTHS_BY_HARDWARE["zhenwu_810e"]
    elif hardware == "zhenwu_m890":
        base = (
            frozenset({1, 2, 4, 8, 16})
            if max_devices is not None
            else SINGLE_NODE_WIDTHS_BY_HARDWARE["zhenwu_m890"]
        )
        if tier == "model_sanity":
            base = base - {1}
    else:
        base = (
            ALL_CLUSTER_WIDTHS
            if max_devices is not None
            else SINGLE_NODE_CLUSTER_WIDTHS
        )
    if max_devices is None:
        return base
    return frozenset(w for w in base if w <= max_devices)


def _matrix_entry(
    key: str, nodes: int, width: int, hardware: str
) -> dict[str, int | str]:
    entry: dict[str, int | str] = {"model": key, "ppu_count": width}
    if nodes > 1:
        entry["nnodes"] = nodes
    if hardware == "zhenwu_810e":
        entry["board"] = BOARD_BY_HARDWARE[hardware]
    return entry


def supports_multinode_allocation(
    tier: str, hardware: str, nodes: int, devices_per_node: int
) -> bool:
    if hardware == "zhenwu_810e":
        return tier == "model_sanity" and (nodes, devices_per_node) == (2, 16)
    return hardware == "zhenwu_m890" and nodes >= 2 and devices_per_node == 8


def cluster_topology(
    policy_path: Path,
    tier: str,
    *,
    max_devices: int | None = None,
    resolved: dict | None = None,
) -> tuple[int, int]:
    if resolved is None:
        resolved = resolve_test(policy_path, tier=tier)
    topology = resolved["topology"]
    total_width = int(resolved["ppu_count"])
    hw = resolved["hardware"]
    kind = topology["kind"]
    nodes = topology["nodes"]
    devices_per_node = topology["devices_per_node"]
    if tier == "e2e_perf":
        # The current host-network pool reserves whole M890P hosts for isolation.
        if (
            kind == "pd_disagg"
            and "pd_config" in resolved
            and hw == "zhenwu_m890"
            and type(nodes) is int
            and 1 <= nodes <= MAX_PD_NODES
            and type(devices_per_node) is int
            and devices_per_node == 8
            and total_width == nodes * devices_per_node
            and (max_devices is None or devices_per_node <= max_devices)
        ):
            return (nodes, devices_per_node)
        raise ValueError(f"unsupported e2e_perf topology for policy {policy_path.stem}")
    allowed_widths = _allowed_cluster_widths(max_devices, hardware=hw, tier=tier)
    if (
        kind == "single_node"
        and nodes == 1
        and devices_per_node == total_width
        and devices_per_node in allowed_widths
    ):
        launched_gpus = resolve_launched_gpu_ids(resolved, context=policy_path.stem)
        if launched_gpus != list(range(devices_per_node)):
            raise ValueError(
                f"unsupported cluster topology for policy {policy_path.stem}"
            )
        return (1, devices_per_node)
    if (
        kind in {"multi_node", "multi_node_ep"}
        and type(nodes) is int
        and supports_multinode_allocation(tier, hw, nodes, devices_per_node)
        and nodes * devices_per_node == total_width
    ):
        return (nodes, devices_per_node)
    raise ValueError(f"unsupported cluster topology for policy {policy_path.stem}")


def cluster_width(
    policy_path: Path,
    tier: str,
    *,
    max_devices: int | None = None,
    resolved: dict | None = None,
) -> int:
    nodes, devices_per_node = cluster_topology(
        policy_path,
        tier,
        max_devices=max_devices,
        resolved=resolved,
    )
    if nodes != 1:
        raise ValueError(f"unsupported cluster topology for policy {policy_path.stem}")
    return devices_per_node


def select(
    tier: str,
    model_filter: str = "",
    *,
    hardware: str | None = None,
    max_devices: int | None = None,
    changed_files: Sequence[str] | None = None,
    include_all_810e: bool = False,
    topology: str = "all",
    mark_generate_only: bool = False,
) -> dict[str, list[dict[str, int | str]]]:
    if topology not in {"all", "single_node", "multi_node"}:
        raise ValueError(f"unsupported topology filter: {topology!r}")
    if hardware in {"", "all"}:
        hardware = None
    if hardware is not None and hardware not in BOARD_BY_HARDWARE:
        raise ValueError(f"unsupported hardware filter: {hardware!r}")
    policy_root = (
        DEFAULT_POLICY_ROOT
        if DEFAULT_POLICY_ROOT != _BASE_DEFAULT_POLICY_ROOT
        else (REPO_ROOT / "test" / "ppu" / "policy")
    )
    if tier != "e2e_perf":
        validate_paths(
            sorted(policy_root.rglob("*.yaml")),
            sglang_parser_mode="skip",
            policy_tier=tier,
        )
    models: dict[str, Path] = {}
    policy_docs: dict[str, dict] = {}
    requested_keys = (
        {key.strip() for key in model_filter.split(",")} if model_filter else set()
    )
    for path in sorted((policy_root / "models").glob("*.yaml")):
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", path.stem):
            raise ValueError("invalid policy model key")
        try:
            doc = _load_yaml(path)
        except ValueError:
            if tier != "e2e_perf":
                raise
            if path.stem in requested_keys:
                models[path.stem], policy_docs[path.stem] = path, {}
            continue
        tiers = doc.get("tiers")
        if (isinstance(tiers, dict) and tier in tiers) or (
            tier == "e2e_perf"
            and path.stem in requested_keys
            and not isinstance(tiers, dict)
        ):
            models[path.stem] = path
            policy_docs[path.stem] = doc

    if tier == "e2e_perf":
        requested = (
            [key.strip() for key in model_filter.split(",")]
            if model_filter
            else list(models)
        )
        if model_filter and (
            any(not key for key in requested)
            or len(requested) != len(set(requested))
            or set(requested) - set(models)
        ):
            raise ValueError(
                "model filter must contain distinct policy model keys for this tier"
            )
        include = []
        for key in requested:
            pol_path, pol_doc = models[key], policy_docs[key]
            try:
                declared_hw = (
                    policy_hardware(pol_doc, context=str(pol_path))
                    if hardware
                    else None
                )
            except (ValueError, TypeError, KeyError, OSError, OverflowError):
                include.append({"model": key, "validation_error": True})
                continue
            if (
                hardware is not None
                and isinstance(declared_hw, str)
                and declared_hw in BOARD_BY_HARDWARE
                and declared_hw != hardware
            ):
                if model_filter:
                    raise ValueError(
                        f"recipe policy {key!r} targets different hardware"
                    )
                continue
            try:
                resolved = resolve_test(pol_path, tier=tier)
                nodes, width = cluster_topology(pol_path, tier, resolved=resolved)
                if hardware is not None and resolved["hardware"] != hardware:
                    raise ValueError("hardware mismatch")
                if max_devices is not None and width > max_devices:
                    continue
                if topology == "single_node" and nodes != 1:
                    continue
                if topology == "multi_node" and nodes < 2:
                    continue
                entry = _matrix_entry(key, nodes, width, resolved["hardware"])
                if (
                    mark_generate_only
                    and (stages := resolved["stages"])
                    and all(stage["engine"] == "sglang_bench" for stage in stages)
                ):
                    entry["generate_only"] = True
                include.append(entry)
            except (ValueError, TypeError, KeyError, OSError, OverflowError):
                include.append({"model": key, "validation_error": True})
        if not include and topology == "all":
            raise ValueError("no policies found for this tier")
        return {"include": include}

    if tier == "light_perf":
        requested = (
            [key.strip() for key in model_filter.split(",")]
            if model_filter
            else list(models)
        )
        if (
            not requested
            or any(not key for key in requested)
            or len(requested) != len(set(requested))
            or set(requested) - models.keys()
        ):
            raise ValueError(
                "model filter must contain distinct policy model keys for this tier"
            )
        include = []
        for key in requested:
            settings = load_policy(models[key], tier=tier)["tiers"][tier]
            board_hw = settings["hardware"]
            width, nodes = cluster_allocation(models[key], tier, settings=settings)
            if hardware is not None and hardware != board_hw:
                continue
            if max_devices is not None and width > max_devices:
                continue
            if (topology == "single_node" and nodes != 1) or (
                topology == "multi_node" and nodes == 1
            ):
                continue
            include.append(
                {
                    **_matrix_entry(key, nodes, width, board_hw),
                    "board": BOARD_BY_HARDWARE[board_hw],
                    "light_perf_case_ids": " ".join(
                        case["id"] for case in settings["cases"]
                    ),
                }
            )
        return {"include": include}

    if model_filter:
        requested = [key.strip() for key in model_filter.split(",")]
        if (
            not requested
            or any(not key for key in requested)
            or len(requested) != len(set(requested))
            or set(requested) - set(models)
        ):
            raise ValueError(
                "model filter must contain distinct policy model keys for this tier"
            )
        include: list[dict[str, int | str]] = []
        for key in requested:
            pol_path = models[key]
            resolved = resolve_test(pol_path, tier=tier)
            topo = resolved["topology"]
            res_hw = resolved["hardware"]
            if topo["kind"] == "pd_disagg" or (
                tier == "fast_sanity"
                and topo["kind"] == "multi_node_ep"
                and (hardware is not None or topology == "single_node")
            ):
                raise ValueError(
                    f"recipe policy {key!r} requires topology {topo['kind']!r} "
                    f"(nodes={topo['nodes']}), which is not runnable on single-node CI"
                )
            if hardware is not None and res_hw != hardware:
                raise ValueError(
                    f"recipe policy {key!r} targets hardware {res_hw!r}, "
                    f"which is not runnable on single-node {hardware!r} CI"
                )
            eff_max = (
                max_devices
                if max_devices is not None
                else SINGLE_NODE_MAX_DEVICES_BY_HARDWARE.get(res_hw)
            )
            if (
                topo["nodes"] == 1
                and eff_max is not None
                and int(resolved["ppu_count"]) > eff_max
            ):
                raise ValueError(
                    f"recipe policy {key!r} requires {resolved['ppu_count']} devices, "
                    f"exceeding single-node {res_hw!r} CI runner limit ({eff_max})"
                )
            nodes, devices_per_node = cluster_topology(
                pol_path, tier, max_devices=eff_max, resolved=resolved
            )
            if topology == "single_node" and nodes != 1:
                continue
            if topology == "multi_node" and nodes < 2:
                continue
            include.append(_matrix_entry(key, nodes, devices_per_node, res_hw))
        return {"include": include}

    changed_set = {
        Path(p).as_posix().lstrip("./")
        for p in (changed_files or ())
        if p and p.strip()
    }
    include = []
    for key, pol_path in models.items():
        pol_doc = policy_docs[key]
        resolved = resolve_test(pol_path, tier=tier)
        topo = resolved["topology"]
        res_hw = resolved["hardware"]
        width = int(resolved["ppu_count"])
        if topo["kind"] == "pd_disagg":
            continue
        if topo["nodes"] > 1:
            if topo["kind"] not in {"multi_node", "multi_node_ep"}:
                continue
            if tier == "fast_sanity" or topology == "single_node":
                continue
            if hardware is not None and res_hw != hardware:
                continue
            nodes, devices_per_node = cluster_topology(
                pol_path, tier, resolved=resolved
            )
            include.append(_matrix_entry(key, nodes, devices_per_node, res_hw))
            continue

        if topology == "multi_node":
            continue
        if topo["kind"] != "single_node":
            continue
        if hardware is not None and res_hw != hardware:
            continue
        eff_max = (
            max_devices
            if max_devices is not None
            else SINGLE_NODE_MAX_DEVICES_BY_HARDWARE.get(res_hw)
        )
        allowed_widths = _allowed_cluster_widths(eff_max, hardware=res_hw, tier=tier)
        if eff_max is not None and width > eff_max:
            continue
        if topo["devices_per_node"] != width or width not in allowed_widths:
            continue
        if tier == "fast_sanity" and res_hw == "zhenwu_810e" and not include_all_810e:
            is_pr_default = pol_doc["tiers"]["fast_sanity"].get("pr_default", True)
            pol_rel = f"test/ppu/policy/models/{key}.yaml"
            rec_rel = Path(pol_doc["recipe"]).as_posix()
            watch_files = {pol_rel, rec_rel}
            if resolved.get("golden_model_key"):
                watch_files.add(golden_path_for(resolved)[0])
            touched = bool(changed_set & watch_files)
            if not is_pr_default and not touched:
                continue
        validated_width = cluster_width(
            pol_path, tier, max_devices=eff_max, resolved=resolved
        )
        include.append(_matrix_entry(key, 1, validated_width, res_hw))

    if tier == "fast_sanity" and not changed_set and not include_all_810e:
        selected_810e = [e for e in include if e.get("board") == "OAM-810E"]
        if len(selected_810e) > MAX_DEFAULT_810E_FAST_SANITY:
            raise ValueError(
                f"default OAM-810E fast_sanity selection exceeds pool cap "
                f"({len(selected_810e)} > {MAX_DEFAULT_810E_FAST_SANITY})"
            )
    if not include and topology == "all":
        raise ValueError("no runnable single-node policies found for this tier")
    return {"include": include}


class _PolicyLoader(yaml.SafeLoader):
    def compose_mapping_node(self, anchor):
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key_node, _ in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            # Check explicit keys before YAML merge expansion.
            tag = key_node.tag
            if tag == "tag:yaml.org,2002:merge":
                key = (tag, key_node.value)
            elif tag == "tag:yaml.org,2002:value":
                key = key_node.value
            else:
                key = self.construct_object(key_node)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, "duplicate mapping key", key_node.start_mark
                )
            seen.add(key)
        return node


def has_cases(
    tier: str, root: Path = DEFAULT_POLICY_ROOT, *, model_filter: str = ""
) -> bool:
    """Discover declarations in the selected policies without allocating devices."""
    requested = [key.strip() for key in model_filter.split(",")] if model_filter else []
    if len(requested) != len(set(requested)) or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", key) for key in requested
    ):
        raise ValueError("model filter must contain distinct policy model keys")
    models = root / "models"
    for directory in (root.parent.parent, root.parent, root, models):
        if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
            raise ValueError("invalid policy directory")
    found = False
    for path in sorted(models.glob("*.yaml")):
        if requested and path.stem not in requested:
            continue
        if (
            path.is_symlink()
            or not path.is_file()
            or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", path.stem)
        ):
            raise ValueError("invalid policy file")
        try:
            doc = yaml.load(path.read_text(encoding="utf-8"), Loader=_PolicyLoader)
        except yaml.YAMLError:
            raise ValueError(f"invalid policy YAML: {path.name}") from None
        if isinstance(doc, dict) and "tiers" not in doc:
            stages = doc.get("stages")
            if (
                isinstance(stages, list)
                and stages
                and all(isinstance(s, dict) for s in stages)
            ):
                continue
        tiers = doc.get("tiers") if isinstance(doc, dict) else None
        if (
            not isinstance(tiers, dict)
            or not tiers
            or tiers.keys() - POLICY_TIERS
            or any(not isinstance(config, dict) for config in tiers.values())
        ):
            raise ValueError(f"invalid tiers: {path.name}")
        found |= tier in tiers
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "tier", choices=("fast_sanity", "model_sanity", "e2e_perf", "light_perf")
    )
    parser.add_argument("--model-filter", default="")
    parser.add_argument("--changed-files-file", type=Path, default=None)
    parser.add_argument("--include-all-810e", action="store_true")
    parser.add_argument(
        "--topology",
        choices=("all", "single_node", "multi_node"),
        default="all",
    )
    parser.add_argument(
        "--hardware",
        choices=("all", *sorted(BOARD_BY_HARDWARE)),
        default="all",
    )
    parser.add_argument(
        "--has-cases",
        action="store_true",
        help="check tier presence without allocating devices",
    )
    args = parser.parse_args()
    if args.has_cases:
        print(json.dumps(has_cases(args.tier, model_filter=args.model_filter)))
        return
    changed_files = (
        args.changed_files_file.read_text(encoding="utf-8").splitlines()
        if args.changed_files_file is not None
        else None
    )
    mark_generate_only = os.environ.get("PPU_CI_SELECT_GENERATE_ONLY") == "true"
    print(
        json.dumps(
            select(
                args.tier,
                args.model_filter,
                hardware=None if args.hardware == "all" else args.hardware,
                changed_files=changed_files,
                include_all_810e=args.include_all_810e,
                topology=args.topology,
                mark_generate_only=mark_generate_only,
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()

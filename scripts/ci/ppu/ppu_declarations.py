# SPDX-License-Identifier: Apache-2.0
"""Read public tier declarations before any PR-supplied planner runs."""

import argparse
import json
import re
from pathlib import Path

import yaml

MODELS = Path("test/ppu/policy/models")
RECIPES = "test/ppu/recipes/"
TIERS = {"fast_sanity", "model_sanity", "light_perf", "e2e_perf", "nightly", "release"}


class _PolicyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = super().construct_mapping(node, deep=deep)
        if len(result) != len(node.value):
            raise ValueError("Duplicate PPU policy key")
        return result


def declared_models(root: Path, tier: str) -> list[str]:
    policies = sorted((root / MODELS).glob("*.yaml"))
    if not policies:
        raise ValueError("Missing PPU policies at the approved revision")
    models = []
    for path in policies:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", path.stem):
            raise ValueError("Invalid PPU policy name")
        policy = yaml.load(path.read_text(encoding="utf-8"), Loader=_PolicyLoader)
        if not isinstance(policy, dict):
            raise ValueError(f"Invalid PPU policy: {path.name}")
        tiers = policy.get("tiers")
        if (
            "tiers" not in policy
            and isinstance(policy.get("stages"), list)
            and policy["stages"]
        ):
            continue
        if (
            not isinstance(tiers, dict)
            or not tiers
            or tiers.keys() - TIERS
            or not all(isinstance(value, dict) for value in tiers.values())
        ):
            raise ValueError(f"Invalid PPU tier declarations: {path.name}")
        if tier in tiers:
            models.append(path.stem)
    return models


def advice_catalog(root: Path, changed: bytes) -> list[str]:
    catalog = declared_models(root, "model_sanity")
    if not catalog or not changed.endswith(b"\0"):
        raise ValueError("Missing Model Sanity declarations or incomplete Git delta")
    paths = changed[:-1].decode(errors="surrogateescape").split("\0")
    if any(path.startswith(RECIPES) for path in paths) and all(
        path.startswith((RECIPES, MODELS.as_posix() + "/"))
        or path.endswith((".md", ".mdx", ".rst"))
        for path in paths
    ):
        return []
    return catalog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed-files", type=Path)
    args = parser.parse_args()
    if args.changed_files is None:
        print("has_cases=" + json.dumps(bool(declared_models(Path.cwd(), "e2e_perf"))))
    else:
        catalog = advice_catalog(Path.cwd(), args.changed_files.read_bytes())
        print("advice_catalog=" + json.dumps(catalog, separators=(",", ":")))


if __name__ == "__main__":
    main()

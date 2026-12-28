# SPDX-License-Identifier: Apache-2.0
"""Compatibility between the release planner and candidate policy documents."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ppu_recipe as recipe
import recipe_select
import yaml


class PolicyTransitionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.object(recipe, "REPO_ROOT", self.root))
        self.enterContext(patch.object(recipe_select, "REPO_ROOT", self.root))
        self.path = self.root / "test/ppu/policy/models/example.yaml"
        self.path.parent.mkdir(parents=True)
        self.source = self.root / "test/ppu/recipes/fixture/Example.yaml"
        self.source.parent.mkdir(parents=True)
        self.source.write_text(
            """schema_version: ppu-serving/v1
ppu:
  framework: sglang
  visibility: public
  assets: {model: example, tokenizer: example}
  hf_model_id: fixture/Example
  topology: {kind: single_node, nodes: 1, devices_per_node: 2}
model:
  model_id: fixture/Example
  base_args: [--tp-size, "2"]
variants:
  default:
    precision: bf16
    hardware: zhenwu_810e
presets:
  decode:
    variants: [default]
    args: [--trust-remote-code]
"""
        )
        self.sanity = {
            "preset": "decode",
            "ready_timeout_s": 1800,
            "stages": [
                {"id": kind, "kind": kind, "cache": "enabled"}
                for kind in ("sanity", "evalscope", "bench")
            ],
        }
        self.sanity["stages"][-1]["cache_mode"] = "sanity_throughput_guard"
        self.policy = {
            "schema_version": "ppu-test-policy/v1",
            "recipe": self.source.relative_to(self.root).as_posix(),
            "golden_model_key": "example_v2",
            "tiers": {"model_sanity": self.sanity},
        }

    def resolve(self):
        self.path.write_text(yaml.safe_dump(self.policy))
        return recipe.resolve_recipe(
            self.source, policy_path=self.path, tier="model_sanity"
        )

    def test_inherited_policy_and_legacy_stages_resolve_the_same_server(self):
        plan = self.resolve()
        self.assertEqual(plan["golden_model_key"], "example_v2")
        self.assertEqual(plan["model_id"], "fixture/Example")
        self.assertEqual(plan["hardware"], "zhenwu_810e")
        self.assertEqual(plan["preset"], "decode")
        self.assertIn("--trust-remote-code", plan["flags"])
        self.assertEqual(
            recipe_select.select("model_sanity", "example")["include"],
            [{"model": "example", "board": "OAM-810E", "ppu_count": 2}],
        )
        self.assertEqual(
            recipe_select.select("model_sanity"),
            recipe_select.select("model_sanity", "example"),
        )
        with self.assertRaises(ValueError):
            recipe_select.select("model_sanity", "example", max_devices=1)
        self.policy.update(model_id="fixture/Example", hardware="zhenwu_810e")
        del self.policy["golden_model_key"]
        del self.sanity["ready_timeout_s"], self.sanity["preset"]
        for stage in self.sanity["stages"]:
            stage["preset"] = "decode"
        previous = self.resolve()
        self.assertEqual(previous["golden_model_key"], "example")
        self.assertEqual(previous["argv"], plan["argv"])

    def test_standalone_selection_does_not_consume_pd_roles(self):
        doc = yaml.safe_load(self.source.read_bytes())
        doc["deployments"] = {"run": {"roles": {}}}
        doc["presets"]["pd_prefill_alt"] = {
            "topology": {"kind": "pd_disagg", "role": "prefill"},
            "args": ["--port", "12345"],
        }
        self.source.write_text(yaml.safe_dump(doc))
        self.assertNotIn("12345", self.resolve()["argv"])
        self.sanity["preset"] = "pd_prefill_alt"
        with self.assertRaises(recipe.ValidationError):
            self.resolve()

    def test_policy_respects_explicit_recipe_and_variant_golden_keys(self):
        doc = yaml.safe_load(self.source.read_bytes())
        doc["ppu"]["golden_model_key"] = "reference"
        for variant_key, conflict in ((None, "other"), ("alternate", "reference")):
            with self.subTest(variant_key=variant_key):
                if variant_key:
                    doc["variants"]["default"]["golden_model_key"] = variant_key
                self.source.write_text(yaml.safe_dump(doc))
                self.policy["golden_model_key"] = conflict
                with self.assertRaisesRegex(
                    recipe.ValidationError, "policy Golden key conflicts with recipe"
                ):
                    recipe.validate_policy_structure(
                        self.policy,
                        context="fixture",
                        base_dir=self.root,
                        tier="model_sanity",
                    )

                expected = variant_key or "reference"
                self.policy["golden_model_key"] = expected
                self.assertEqual(self.resolve()["golden_model_key"], expected)
                del self.policy["golden_model_key"]
                self.assertEqual(self.resolve()["golden_model_key"], expected)

    def test_explicit_variant_override_cannot_bypass_golden_key_check(self):
        doc = yaml.safe_load(self.source.read_bytes())
        doc["variants"]["alternate"] = {
            **doc["variants"]["default"],
            "allow_shared_fields": ["assets", "hf_model_id", "served_name"],
            "golden_model_key": "alternate",
        }
        doc["presets"]["decode"]["variants"].append("alternate")
        self.source.write_text(yaml.safe_dump(doc))
        self.path.write_text(yaml.safe_dump(self.policy))
        with self.assertRaisesRegex(
            recipe.ValidationError, "policy Golden key conflicts with recipe"
        ):
            recipe.resolve_recipe(
                self.source,
                policy_path=self.path,
                tier="model_sanity",
                variant="alternate",
            )

    def test_conflicts_and_unsafe_golden_keys_are_rejected(self):
        for name, value in (
            ("hardware", "zhenwu_m890"),
            ("model_id", "other/Model"),
            ("golden_model_key", "../other"),
        ):
            with (
                self.subTest(name=name),
                patch.dict(self.policy, {name: value}),
                self.assertRaises(recipe.ValidationError),
            ):
                self.resolve()
        for invalid in (True, 0, -1, "100"):
            with (
                self.subTest(timeout=invalid),
                patch.dict(self.sanity, ready_timeout_s=invalid),
                self.assertRaises(recipe.ValidationError),
            ):
                self.resolve()
        self.sanity["stages"][0]["preset"] = "prefill"
        with self.assertRaises(recipe.ValidationError):
            self.resolve()

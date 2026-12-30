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

    def test_model_sanity_must_use_the_referenced_recipe(self):
        other = self.source.with_name("Other.yaml")
        other.write_text(
            self.source.read_text().replace("fixture/Example", "fixture/Other")
        )
        self.path.write_text(yaml.safe_dump(self.policy))
        with self.assertRaisesRegex(
            recipe.ValidationError,
            "model_sanity recipe must match the validated policy",
        ):
            recipe.resolve_recipe(other, policy_path=self.path, tier="model_sanity")

    def test_policy_golden_key_only_overrides_model_sanity(self):
        # Fast Sanity and Light Perf both support a single 810E device.
        doc = yaml.safe_load(self.source.read_bytes())
        doc["ppu"]["topology"]["devices_per_node"] = 1
        doc["model"]["base_args"] = ["--tp-size", "1"]
        self.source.write_text(yaml.safe_dump(doc))
        self.policy.update(model_id="fixture/Example", hardware="zhenwu_810e")
        del self.sanity["ready_timeout_s"], self.sanity["preset"]
        self.policy["tiers"]["fast_sanity"] = {
            "dummy_weights": True,
            "cache": "enabled",
            "probe": {},
        }
        self.policy["tiers"]["light_perf"] = {
            "engine": "one_batch_server",
            "hardware": "zhenwu_810e",
            "variant": "default",
            "dummy_weights": True,
            "cases": [
                {
                    "id": "prefill",
                    "input": {"batch_size": 1, "input_len": [16], "output_len": 1},
                    "threshold": {"metric": "input_throughput", "min_tokens_per_s": 1},
                }
            ],
        }
        self.assertEqual(self.resolve()["golden_model_key"], "example_v2")
        for tier, case_id in (("fast_sanity", None), ("light_perf", "prefill")):
            with self.subTest(tier=tier):
                self.assertEqual(
                    recipe_select.select(tier)["include"][0]["model"], "example"
                )
                plan = recipe.resolve_recipe(
                    self.source, policy_path=self.path, tier=tier, case_id=case_id
                )
                self.assertEqual(plan["golden_model_key"], "example")
        recipe.validate_paths([self.path], sglang_parser_mode="skip")

    def test_legacy_policy_without_recipe_does_not_accept_golden_key(self):
        self.policy.update(model_id="fixture/Example", hardware="zhenwu_810e")
        del self.policy["recipe"], self.sanity["ready_timeout_s"], self.sanity["preset"]
        with self.assertRaisesRegex(
            recipe.ValidationError, "unknown key.*golden_model_key"
        ):
            self.resolve()
        del self.policy["golden_model_key"]
        self.assertEqual(self.resolve()["golden_model_key"], "example")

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

    def test_neutral_bf16_uses_shared_or_stage_preset_hardware(self):
        doc = yaml.safe_load(self.source.read_bytes())
        del doc["variants"]["default"]["hardware"]
        doc["presets"]["decode"]["hardware"] = "zhenwu_810e"
        self.source.write_text(yaml.safe_dump(doc))
        for shared in (True, False):
            with self.subTest(shared=shared):
                if not shared:
                    del self.sanity["preset"]
                    for stage in self.sanity["stages"]:
                        stage["preset"] = "decode"
                self.assertEqual(self.resolve()["hardware"], "zhenwu_810e")
                (row,) = recipe_select.select("model_sanity")["include"]
                self.assertEqual(row["board"], "OAM-810E")
                with (
                    patch.dict(self.policy, hardware="zhenwu_m890"),
                    self.assertRaisesRegex(recipe.ValidationError, "incompatible"),
                ):
                    self.resolve()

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

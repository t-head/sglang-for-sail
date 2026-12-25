# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for the boundary between serving and CI."""

import contextlib
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import ppu_recipe as serving
import recipe_policy as policy
import recipe_publish
import yaml
from recipe_test_fixtures import use_catalog


class RecipeBoundaryTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(use_catalog())
        self.models = serving.REPO_ROOT / "test/ppu/policy/models"
        self.path = self.models / "glm-5.3.yaml"
        self.raw = serving._load_yaml(self.path)
        self.recipe = serving.REPO_ROOT / self.raw["recipe"]

    def test_serving_does_not_load_ci_or_inject_test_flags(self):
        with patch.object(policy, "resolve_test_from_doc", side_effect=AssertionError):
            plan = serving.resolve_server(self.recipe)
        self.assertIn("sglang.launch_server", plan["argv"])
        self.assertFalse({"--enable-metrics", "--load-format"} & set(plan["flags"]))
        self.assertNotIn("tier", plan)
        self.assertNotIn("layer_override", plan)
        job = policy.resolve_test(self.path, tier="fast_sanity")
        self.assertIn("--enable-metrics", job["argv"])
        self.assertIn("--load-format", job["flags"])
        self.assertEqual(plan, serving.resolve_server(self.recipe))

    def test_loader_and_kv_cache_flags_by_tier(self):
        option = "--model-loader-extra-config"
        budget_flag = "--max-total-tokens"
        for slug in ("fixture-loader", "fixture-loader-810e-bf16"):
            path = self.models / f"{slug}.yaml"
            raw = serving._load_yaml(path)
            server = serving.resolve_server(
                serving.REPO_ROOT / raw["recipe"], variant=raw.get("variant")
            )
            argv = server["argv"]
            self.assertIn(option, argv)
            self.assertNotIn(budget_flag, argv)
            value = argv[argv.index(option) + 1]
            light = raw["tiers"]["light_perf"]
            cases = light["cases"]
            jobs = [("fast_sanity", None)] + [("light_perf", c["id"]) for c in cases]
            for tier, case_id in jobs:
                with self.subTest(model=slug, tier=tier, case_id=case_id):
                    job = policy.resolve_test(path, tier=tier, case_id=case_id)
                    args = job["argv"]
                    self.assertEqual(args[args.index("--load-format") + 1], "dummy")
                    self.assertNotIn(option, args)
                    self.assertNotIn(value, args)
                    if tier == "light_perf":
                        self.assertEqual(args.count(budget_flag), 1)
                        self.assertEqual(
                            args[args.index(budget_flag) + 1],
                            str(light["kv_cache_tokens"]),
                        )
                    else:
                        self.assertNotIn(budget_flag, args)
            if "model_sanity" in raw["tiers"]:
                real = policy.resolve_test(path, tier="model_sanity")["argv"]
                self.assertIn(option, real)
                self.assertEqual(real[real.index(option) + 1], value)
                self.assertNotIn(budget_flag, real)

    def test_light_perf_kv_cache_requires_one_batch_and_room_for_output(self):
        raw = serving._load_yaml(self.models / "fixture-loader.yaml")
        light = raw["tiers"]["light_perf"]
        required = max(
            max(case["input"]["input_len"]) + case["input"]["output_len"]
            for case in light["cases"]
        )
        for budget in (-1, 0, required - 1):
            with self.subTest(budget=budget):
                light["kv_cache_tokens"] = budget
                with self.assertRaisesRegex(serving.ValidationError, "kv_cache_tokens"):
                    policy.validate_policy_structure(raw, context="policy")
        light["kv_cache_tokens"] = required
        policy.validate_policy_structure(raw, context="policy")
        light["cases"][0]["engine"] = "one_batch_server"
        with self.assertRaisesRegex(serving.ValidationError, "kv_cache_tokens"):
            policy.validate_policy_structure(raw, context="policy")

    def test_automatic_kv_budget_respects_pages_and_recipe_limit(self):
        shape = {"batch_size": 64, "input_len": [2048, 4096], "output_len": 1536}
        self.assertEqual(
            policy._one_batch_kv_budget(shape, {"--page-size": "128"}), 368640
        )
        self.assertEqual(
            policy._one_batch_kv_budget(shape, {"--page-size": "256"}), 376832
        )
        path = self.models / "fixture-server.yaml"
        raw = serving._load_yaml(path)
        recipe = serving._load_yaml(serving.REPO_ROOT / raw["recipe"])
        recipe["model"].setdefault("base_args", []).extend(
            ["--max-total-tokens", "524288"]
        )
        case = raw["tiers"]["light_perf"]["cases"][0]
        plan = policy.resolve_test_from_doc(
            recipe,
            recipe_label=raw["recipe"],
            policy=raw,
            tier="light_perf",
            case_id=case["id"],
        )
        flags = plan["flags"]
        self.assertEqual(flags.count("--max-total-tokens"), 1)
        self.assertEqual(flags[flags.index("--max-total-tokens") + 1], "524288")

    def test_per_shape_sampling_only_applies_to_prefill(self):
        raw = serving._load_yaml(self.models / "fixture-server.yaml")
        prefill, decode = raw["tiers"]["light_perf"]["cases"]
        prefill.update(warmup_per_shape=True, samples_per_shape=3)
        policy.validate_policy_structure(raw, context="policy")
        prefill["engine"] = "one_batch_server"
        prefill["threshold"]["metric"] = "input_throughput"
        policy.validate_policy_structure(raw, context="policy")
        for target, key, value in (
            (prefill, "warmup_per_shape", "true"),
            (decode, "warmup_per_shape", True),
            (decode, "samples_per_shape", 3),
            (prefill, "samples_per_shape", True),
            (prefill, "samples_per_shape", 2),
        ):
            with (
                self.subTest(case=target["id"], key=key, value=value),
                patch.dict(target, {key: value}),
                self.assertRaisesRegex(serving.ValidationError, key),
            ):
                policy.validate_policy_structure(raw, context="policy")

    def test_recipe_edit_propagates_without_policy_edits(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            recipe = root / self.raw["recipe"]
            recipe.parent.mkdir(parents=True)
            raw = serving._load_yaml(self.recipe)
            raw["model"].setdefault("base_args", []).extend(["--log-level", "warning"])
            recipe.write_text(yaml.safe_dump(raw), encoding="utf-8")
            with patch.object(serving, "REPO_ROOT", root):
                server = serving.resolve_server(recipe)
                job = policy.resolve_test(self.path, tier="fast_sanity")
            for plan in (server, job):
                self.assertEqual(
                    plan["argv"][plan["argv"].index("--log-level") + 1], "warning"
                )
            self.assertEqual(job["model_id"], server["model_id"])
            self.assertEqual(job["hardware"], server["hardware"])

    def test_policy_inherits_without_mutating_or_silencing_conflicts(self):
        original = copy.deepcopy(self.raw)
        policy.validate_policy_structure(self.raw, context="policy")
        self.assertEqual(self.raw, original)
        plan = policy.load_policy(self.path)
        self.assertNotIn("hardware", self.raw)
        self.assertNotIn("model_id", self.raw)
        self.assertEqual(
            plan["model_id"], serving.resolve_server(self.recipe)["model_id"]
        )
        for key, bad in (
            ("model_id", "unrelated-model"),
            ("hardware", "unrecognised"),
            ("variant", "absent"),
        ):
            with self.subTest(key=key), self.assertRaises(serving.ValidationError):
                policy.validate_policy_structure(
                    {**self.raw, key: bad}, context="bad policy"
                )

    def test_publisher_uses_deployment_for_pd_capacity(self):
        path = self.models / "pd-fixture.yaml"
        plan = policy.resolve_test(path, tier="e2e_perf")
        contract = recipe_publish._performance_contract(path)
        self.assertEqual(contract.deployment, plan["deployment"])
        self.assertEqual(contract.allocation, (plan["nodes"], plan["devices_per_node"]))
        self.assertEqual(contract.golden, plan["golden"])
        self.assertEqual(
            set(contract.workloads), {stage["id"] for stage in plan["stages"]}
        )

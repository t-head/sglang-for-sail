# SPDX-License-Identifier: Apache-2.0
"""A privileged publisher must not need the test revision's YAML dialect."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recipe_cluster_config
import recipe_contract
import recipe_publish
import recipe_select
import yaml
from recipe_performance import BENCH_METRICS


class BranchLocalEvidence(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.policy = self.root / "test/ppu/policy/models/fixture.yaml"
        self.policy.parent.mkdir(parents=True)
        self.golden = self.root / "test/ppu/golden"
        self.golden.mkdir()
        self.accuracy = dict(
            schema_version=2,
            model="new_key",
            chip="890p",
            score=0.91,
            tolerance={"mode": "band", "abs": 0.02},
        )
        (self.golden / "accuracy_new_key_890p.json").write_text(
            json.dumps(self.accuracy)
        )
        self.tier = "model_sanity"
        self.sha = "a" * 40
        self.row = {"model": "fixture", "ppu_count": 4}
        self.policy.write_text("recipe: test/ppu/recipes/new-format.yaml\n")
        self.enterContext(
            patch.object(recipe_contract, "DEFAULT_POLICY_ROOT", self.policy.parents[1])
        )
        self.enterContext(
            patch.dict(
                os.environ,
                MODEL_KEY="fixture",
                TIER=self.tier,
                PPU_CI_SOURCE_SHA=self.sha,
                PPU_CI_BOARD="ZW-M890P",
                RECIPE_NNODES="1",
                RECIPE_PPU_COUNT="4",
            )
        )
        self.resolve = self.enterContext(patch.object(recipe_contract, "resolve_test"))
        self.resolve.return_value = {
            "hardware": "zhenwu_m890",
            "nodes": 1,
            "ppu_count": 4,
            "golden_model_key": "new_key",
            "hf_model_id": "org/model",
            "argv": ["do-not-publish"],
        }

    def plan(self):
        contracts = recipe_contract.contracts(
            {"include": [self.row]}, self.tier, self.sha
        )
        raw = json.dumps(contracts["fixture"])
        self.assertNotIn("do-not-publish", raw)
        os.environ["PPU_CI_CASE_CONTRACT"] = raw
        # The launcher has no parser for the fixture's version of the policy.
        self.policy.write_text("future_schema: {unknown_to_base: true}\n")
        return contracts["fixture"]

    def test_accuracy_reads_only_planned_checked_in_golden(self):
        self.plan()
        path = self.golden / "accuracy_new_key_890p.json"
        doc = self.accuracy
        path.write_text(json.dumps(doc))
        contract = recipe_publish._policy_contract(self.policy)
        self.assertEqual(contract["expected_golden_score"], 0.91)
        path.write_text(json.dumps({**doc, "chip": "810e"}))
        with self.assertRaises(ValueError):
            recipe_publish._policy_contract(self.policy)

    def test_810e_plan_cannot_drop_an_accuracy_gate(self):
        self.row["board"] = os.environ["PPU_CI_BOARD"] = "OAM-810E"
        self.resolve.return_value["hardware"] = "zhenwu_810e"
        path = self.golden / "accuracy_new_key_810e.json"
        path.write_text(json.dumps(dict(self.accuracy, chip="810e")))
        case = self.plan()
        self.assertEqual(
            recipe_publish._policy_contract(self.policy)["expected_golden_score"], 0.91
        )
        for key in (None, "missing"):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(ValueError, "checked-in"),
            ):
                os.environ["PPU_CI_CASE_CONTRACT"] = json.dumps(
                    {**case, "golden_model_key": key}
                )
                recipe_publish._policy_contract(self.policy)

    def test_private_checkpoint_lookup_uses_planned_repository(self):
        case = self.plan()
        paths = {"org/model": "/weights/model", "org/other": "/weights/other"}
        env = dict(os.environ, GITHUB_WORKSPACE=str(self.root))
        self.assertEqual(
            recipe_cluster_config._checkpoint_env(paths, env),
            {
                "PPU_CI_CHECKPOINT_REPO": "org/model",
                "PPU_CI_CHECKPOINT_PATH": "/weights/model",
            },
        )
        self.assertEqual(
            recipe_cluster_config._checkpoint_env({"org/other": "/weights/other"}, env),
            {},
        )
        for invalid in (
            {"checkpoint_repo": "../other"},
            {"source": "b" * 40},
            {"model": "other"},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                env["PPU_CI_CASE_CONTRACT"] = json.dumps({**case, **invalid})
                recipe_cluster_config._checkpoint_env(paths, env)

    def test_accuracy_plan_cannot_replace_or_relax_golden(self):
        case = self.plan()
        for gate in (None, {"score": 0.9, "band": 0.02}, {"score": 0.91, "band": 0.5}):
            os.environ["PPU_CI_CASE_CONTRACT"] = json.dumps({**case, "accuracy": gate})
            with self.subTest(gate=gate), self.assertRaises(ValueError):
                recipe_publish._policy_contract(self.policy)

    def test_light_perf_requires_the_selected_measurements(self):
        self.tier = os.environ["TIER"] = "light_perf"
        self.row["light_perf_case_ids"] = "decode"
        case = dict(
            id="decode",
            input=dict(batch_size=8, input_len=[32, 64], output_len=16),
            threshold=dict(
                metric="output_throughput",
                min_tokens_per_s={32: 10, 64: 20},
                allowed_drop_ratio=0.1,
            ),
        )
        policy = {"recipe": "fixture", "tiers": {self.tier: {"cases": [case]}}}
        with patch.object(recipe_contract, "load_policy", return_value=policy):
            self.plan()
        recipe_publish._planned_case(self.policy)
        rows = [
            dict(batch_size=8, input_len=n, output_len=16, tokens_per_s=s)
            for n, s in ((32, 9), (64, 18))
        ]
        result = dict(metric="output_throughput", rows=rows)
        payload = dict(
            outcome="pass", case_status={"decode": True}, throughput={"decode": result}
        )
        payload.update(
            schema="ppu-sanity/v1",
            model="fixture",
            tier=self.tier,
            source_sha=self.sha,
            route="native-build + sglang-release-runtime",
            runtime_image="@sha256:" + "b" * 64,
            recipe_tree_sha256="c" * 64,
            private_retention=True,
            queue_s=0,
        )
        os.environ["PPU_CI_POLICY_ROOT"] = str(self.policy.parent)
        recipe_publish.validate(payload)
        for bad in (
            {},
            {"decode": dict(result, rows=rows[:1])},
            {"decode": dict(result, rows=rows[:1] * 2)},
            {"decode": dict(result, rows=[rows[0], dict(rows[1], tokens_per_s=17)])},
            {"decode": dict(result, metric="prefill_throughput")},
        ):
            with self.subTest(measurements=bad), self.assertRaises(ValueError):
                recipe_publish.validate(dict(payload, throughput=bad))

        case["threshold"] = {"metric": result["metric"], "baseline_established": False}
        with patch.object(recipe_contract, "load_policy", return_value=policy):
            self.plan()
        with self.assertRaises(ValueError):
            recipe_publish.validate(payload)
        result["baseline_established"] = False
        recipe_publish.validate(payload)
        rows[0]["tokens_per_s"] = 0
        with self.assertRaises(ValueError):
            recipe_publish.validate(payload)

    def test_plan_is_bound_to_source_and_execution_shape(self):
        case = self.plan()
        for change in (
            {"source": "b" * 40},
            {"board": "OAM-810E"},
            {"nodes": 2},
            {"width": 8},
            {"nodes": True},
            {"tier": "fast_sanity"},
            {"model": "other"},
            {"golden_model_key": "../other"},
            {"score": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                os.environ["PPU_CI_CASE_CONTRACT"] = json.dumps({**case, **change})
                recipe_publish._policy_header(self.policy)
        for raw in ("", "null", "{}", "[]"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                os.environ["PPU_CI_CASE_CONTRACT"] = raw
                recipe_publish._policy_header(self.policy)

    def test_mismatched_or_duplicate_selection_rejected(self):
        for rows in (
            [self.row, self.row],
            [{**self.row, "ppu_count": 8}],
            [{**self.row, "board": "OAM-810E"}],
        ):
            with self.assertRaises(ValueError):
                recipe_contract.contracts({"include": rows}, self.tier, self.sha)

    def test_performance_uses_the_planned_workload_and_repeats(self):
        self.tier = os.environ["TIER"] = "e2e_perf"
        workload = {
            "engine": "sglang_bench",
            "cache": "enabled",
            "ignore_eos": True,
            "input": {
                "input_length": 64,
                "output_length": 8,
                "range_ratio": 1.0,
                "prefix_length": 8,
            },
            "concurrencies": [1, 2],
            "request_count": 8,
            "warmup_count": 1,
            "seed": 42,
        }
        self.row["nnodes"] = 2
        os.environ["RECIPE_NNODES"] = "2"
        self.resolve.return_value.update(
            deployment="1p1d",
            golden_profile="chat",
            nodes=2,
            ppu_count=8,
            stages=[dict(workload, id="test", repeats=2)],
        )
        rules = {
            name: dict(direction=direction, unit=unit, value=1, tolerance_pct=10)
            for name, (direction, unit) in BENCH_METRICS.items()
        }
        self.resolve.return_value["golden"] = {
            "performance": {"test": {"metrics": rules}}
        }
        case = self.plan()
        recipe_publish._validate_performance({"outcome": "fail"}, self.policy)
        with self.assertRaisesRegex(ValueError, "deployment"):
            recipe_publish._validate_performance(
                {"outcome": "fail", "deployment": "other"}, self.policy
            )
        reference = {"test": {"workload": workload, "metrics": rules}}
        golden = dict(
            schema_version=2, model="new_key", chip="890p", performance=reference
        )
        path = self.golden / "performance_new_key_890p_chat.json"
        path.write_text(json.dumps(golden))
        contract = recipe_publish._performance_contract(self.policy)
        self.assertEqual(contract.deployment, "1p1d")
        self.assertEqual(contract.allocation, (2, 4))
        self.assertEqual(
            contract.expected, {("test", c, 8, r) for c in (1, 2) for r in (1, 2)}
        )
        for change in ({"deployment": None}, {"golden_profile": "../other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                os.environ["PPU_CI_CASE_CONTRACT"] = json.dumps({**case, **change})
                recipe_publish._performance_contract(self.policy)
        os.environ["PPU_CI_CASE_CONTRACT"] = json.dumps(case)
        workload["seed"] = 43
        path.write_text(json.dumps(golden))
        with self.assertRaisesRegex(ValueError, "workload"):
            recipe_publish._performance_contract(self.policy)

    def test_chat_metrics_use_the_checked_in_tolerances(self):
        self.tier = os.environ["TIER"] = "e2e_perf"
        self.resolve.return_value["deployment"] = "chat"
        workload = {
            "engine": "sglang_chat_bench",
            "cache": "enabled",
            "ignore_eos": True,
            "input": {
                "input_length": 1024,
                "output_length": 16,
                "range_ratio": 1,
                "prefix_length": 32,
            },
            "concurrencies": [8],
            "request_count": 64,
            "warmup_count": 1,
            "seed": 42,
        }
        self.resolve.return_value["stages"] = [dict(workload, id="test", repeats=1)]
        metrics = dict(
            output_throughput=100,
            output_throughput_per_ppu=25,
            ttft_mean_ms=2,
            tpot_mean_ms=1,
        )
        rules = {}
        for k, (direction, unit) in BENCH_METRICS.items():
            rule = dict(direction=direction, unit=unit, value=metrics[k])
            if direction == "higher":
                rule["tolerance_pct"] = 10
            rules[k] = rule
        self.resolve.return_value["golden"] = {
            "performance": {"test": {"metrics": rules}}
        }
        case = self.plan()
        path = self.golden / "performance_new_key_890p.json"
        golden = dict(
            schema_version=2,
            model="new_key",
            chip="890p",
            performance={"test": dict(workload=workload, metrics=rules)},
        )
        path.write_text(json.dumps(golden))
        payload = dict(
            outcome="pass",
            ppu_count=4,
            deployment="chat",
            performance=[
                dict(
                    id="test",
                    requests=64,
                    repeat=1,
                    concurrency=8,
                    workload=workload,
                    metrics=metrics,
                    golden_passed=True,
                )
            ],
        )
        recipe_publish._validate_performance(payload, self.policy)
        with patch.dict(
            os.environ,
            PPU_CI_CASE_CONTRACT=json.dumps(
                dict(case, limits={"test": {"output_throughput": 1}})
            ),
        ):
            with self.assertRaises(ValueError):
                recipe_publish._validate_performance(payload, self.policy)
        with self.assertRaisesRegex(ValueError, "deployment"):
            recipe_publish._validate_performance(
                {**payload, "deployment": "another"}, self.policy
            )
        metrics.update(output_throughput=80, output_throughput_per_ppu=20)
        with self.assertRaisesRegex(ValueError, "golden gate"):
            recipe_publish._validate_performance(payload, self.policy)

    def test_tier_probe_rejects_invalid_inputs_even_after_match(self):
        root = self.policy.parents[1]
        self.policy.write_text("stages: [{kind: server}]")
        self.assertFalse(recipe_select.has_cases("e2e_perf", root))
        self.policy.write_text("tiers: {e2e_perf: {}}")
        self.assertTrue(recipe_select.has_cases("e2e_perf", root))
        bad = self.policy.with_name("z.yaml")
        for text in (
            "{}",
            "teirs: {e2e_perf: {}}",
            "stages: {}",
            "stages: []",
            "tiers: {}",
            "tiers: []",
            "tiers: [",
            "tiers: {e2e_perf: null}",
            "tiers: {unsupported: {}}",
            "tiers: {}\ntiers: {}",
            "not a mapping",
            "tiers: {x: 1, x: 2}",
        ):
            bad.write_text(text)
            with self.assertRaises(ValueError):
                recipe_select.has_cases("e2e_perf", root)

    def test_tier_probe_uses_exact_model_filter(self):
        root = self.policy.parents[1]
        self.policy.write_text("tiers: {e2e_perf: {}}")
        other = self.policy.with_name("sanity-only.yaml")
        other.write_text("tiers: {fast_sanity: {}}")

        def probe(names):
            return recipe_select.has_cases("e2e_perf", root, model_filter=names)

        self.assertTrue(probe("fixture"))
        self.assertTrue(probe("sanity-only, fixture"))
        self.assertFalse(probe("sanity-only"))
        self.assertFalse(probe("absent-model"))
        for names in ("fixture,fixture", "../fixture", "fixture,", " ", "x/y"):
            with self.subTest(names=names), self.assertRaises(ValueError):
                probe(names)
        other.write_text("tiers: [")
        self.assertTrue(probe("fixture"))
        with self.assertRaises(ValueError):
            probe("fixture,sanity-only")

    def test_workflow_binds_all_pools_to_the_same_plan(self):
        root = Path(__file__).resolve().parents[3]
        jobs = yaml.load(
            (root / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )["jobs"]
        plan = jobs["plan"]
        step = next(s for s in plan["steps"] if s.get("id") == "contracts")
        self.assertIn("scripts/ci/ppu/recipe_contract.py", step["run"])
        self.assertEqual(step["env"]["SOURCE_SHA"], "${{ steps.plan.outputs.source }}")
        self.assertEqual(step["env"]["PLAN"], "${{ steps.plan.outputs.all_models }}")
        for pool in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            env = jobs[pool]["env"]
            self.assertIn(
                "fromJSON(needs.plan.outputs.contracts)[matrix.model]",
                env["PPU_CI_CASE_CONTRACT"],
            )
            self.assertIn("needs.plan.outputs.source-sha", env["PPU_CI_SOURCE_SHA"])

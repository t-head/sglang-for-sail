# SPDX-License-Identifier: Apache-2.0
"""Exercise PD and accuracy baseline collection without access to a model server."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ppu_recipe
import recipe_cluster_config
import recipe_policy
import recipe_publish
import recipe_runner as runner
from recipe_performance import pd_allocation
from recipe_test_fixtures import ROOT, use_catalog
from test_recipe_ci import fast_result
from test_recipe_pd_runtime import Response, measurement


class BaselineCollectionTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.ppu = root / "test/ppu"
        shutil.copytree(ROOT / "test/ppu", self.ppu)
        self.enterContext(use_catalog(root))
        self.enterContext(patch.object(runner, "RESULTS", root))
        self.enterContext(patch.object(runner, "phase"))
        self.policy = self.ppu / "policy/models/pd-fixture.yaml"
        self.original = self.policy.read_text()
        self.golden = self.ppu / "golden/accuracy_pd_fixture_890p.json"
        self.recipe = self.ppu / "recipes/fixture/PD.yaml"

    def configure(self, *settings, tier="e2e_perf"):
        header = f"  {tier}:"
        self.policy.write_text(
            self.original.replace(
                header, header + "".join(f"\n    {s}" for s in settings)
            )
        )
        return recipe_policy.resolve_test(self.policy, tier=tier)

    def new_pd(self):
        return self.configure(
            "golden_profile: new",
            "baseline_established: false",
            "gsm8k: true",
            "accuracy_baseline_established: false",
        )

    def samples(self, config):
        stage = config["stages"][0]
        with (
            patch.object(
                runner,
                "bench",
                return_value=measurement(
                    stage["input"], stage["request_count"], stage["concurrencies"][0]
                ),
            ),
            patch.object(runner, "urlopen", return_value=Response(b"Cache flushed.")),
        ):
            return runner._pd_performance(
                config, {"leader": "http://worker"}, "http://router", lambda: None
            )

    def test_private_quantization_plans_symbolically_but_requires_its_own_checkpoint(
        self,
    ):
        self.recipe.write_text(
            self.recipe.read_text().replace(
                "hardware: zhenwu_m890",
                "hardware: zhenwu_m890\n    requires_assets_map: true",
            )
        )
        with self.assertRaisesRegex(
            ppu_recipe.ValidationError, "requires local asset mapping"
        ):
            ppu_recipe.resolve_recipe(self.recipe)
        assets = self.ppu / "weights.json"
        checkpoints = {
            "fixture/PD": "/models/public",
            "fixture/pd-fixture": "/models/quant",
        }
        for tier in ("model_sanity", "e2e_perf"):
            with self.subTest(tier=tier), patch.dict(os.environ, {}, clear=True):
                config = self.configure(tier=tier)
                self.assertTrue(config["requires_assets_map"])
                job = dict(
                    TIER=tier,
                    MODEL_KEY=self.policy.stem,
                    GITHUB_WORKSPACE=str(self.ppu.parents[1]),
                )
                self.assertEqual(
                    recipe_cluster_config._checkpoint_env(
                        {"fixture/PD": "/models/public"}, job
                    ),
                    {},
                )
                with self.assertRaisesRegex(ValueError, "requires local asset mapping"):
                    runner._checkpoint_target(config)
                os.environ.update(
                    recipe_cluster_config._checkpoint_env(checkpoints, job)
                )
                self.assertEqual(
                    runner._checkpoint_target(config), ("fixture/pd-fixture", None)
                )
                self.assertEqual(os.environ["PPU_CI_CHECKPOINT_PATH"], "/models/quant")
                assets.write_text("{}")
                with self.assertRaisesRegex(
                    ppu_recipe.ValidationError, "requires local asset mapping"
                ):
                    recipe_policy.resolve_test(
                        self.policy, tier=tier, assets_map_path=assets
                    )
                assets.write_text(json.dumps({"pd-fixture": "/models/quant"}))
                plan = recipe_policy.resolve_test(
                    self.policy, tier=tier, assets_map_path=assets
                )
                self.assertEqual(plan["resolved_model"], "/models/quant")

    def test_pd_collection_requires_complete_evidence_without_claiming_a_gate(self):
        config = self.new_pd()
        self.assertIsNone(config["golden"])
        samples = self.samples(config)
        self.assertIs(samples[0]["baseline_established"], False)
        self.assertNotIn("golden_passed", samples[0])
        result = fast_result()
        del result["layer_override"], result["sse_verified"]
        result.update(
            model=self.policy.stem,
            tier="e2e_perf",
            collection="e2e_perf",
            ppu_count=config["ppu_count"],
            bench_s=10,
            deployment=config["deployment"],
            performance=samples,
            gsm8k_count=1319,
            gsm8k_correct=1200,
            gsm8k_score=1200 / 1319,
            baseline_established=False,
            eval_s=5,
        )
        recipe_publish.validate(result)
        for invalid in (
            dict(gsm8k_correct=0),
            dict(gsm8k_count=1318),
            dict(golden_score=1.0),
            dict(baseline_established=True),
            dict(performance=[]),
            dict(performance=[dict(samples[0], golden_passed=True)]),
            dict(performance=[dict(samples[0], baseline_established=True)]),
            dict(performance=[dict(samples[0], metrics={})]),
            dict(performance=[dict(samples[0], requests=1)]),
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                recipe_publish.validate({**result, **invalid})
        with self.assertRaises(ValueError):
            recipe_publish.validate(
                {k: v for k, v in result.items() if k not in recipe_publish.GSM8K}
            )

    def test_existing_performance_gate_cannot_be_silently_downgraded(self):
        for flags in (
            ("baseline_established: false",),
            ("baseline_established: 0",),
            ("golden_profile: absent",),
            ("gsm8k: false",),
            ("accuracy_baseline_established: false",),
        ):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.configure(*flags)
            with self.assertRaises(ValueError):
                recipe_publish._performance_contract(self.policy)
        config = self.configure("gsm8k: true")
        self.assertIs(self.samples(config)[0]["golden_passed"], True)
        with self.assertRaises(ValueError):
            self.samples(dict(config, baseline_established=False))

    def test_evaluation_routes_to_pd_and_checks_checkpoint_across_tp(self):
        config = self.new_pd()
        options = []

        def run_task(task_cfg):
            options.append(task_cfg)
            return {"gsm8k": SimpleNamespace(score=1285 / 1319, num=1319)}

        self.enterContext(
            patch.dict(
                sys.modules,
                evalscope=SimpleNamespace(TaskConfig=dict, run_task=run_task),
            )
        )
        self.enterContext(
            patch.object(runner, "read_eval_reviews", return_value=({}, 1285))
        )
        router = "http://router"
        initial = runner.evaluate(None, config, router)
        self.assertEqual(options[0]["api_url"], router + "/v1")
        self.assertIsNone(options[0]["limit"])
        self.assertFalse(initial["baseline_established"])
        self.assertNotIn("golden_score", initial)
        self.assertNotIn("accuracy_within_band", initial)
        ref = json.loads(
            (self.ppu / "golden/accuracy_fixture_multinode_890p.json").read_text()
        )
        ref.update(model=config["golden_model_key"], checkpoint=config["hf_model_id"])
        self.assertNotEqual(ref["serving"]["ppu_count"], config["ppu_count"])
        self.golden.write_text(json.dumps(ref))
        gated = runner.evaluate(None, config, router)
        self.assertTrue(gated["baseline_established"])
        self.assertTrue(gated["accuracy_within_band"])
        self.assertEqual(options[1]["generation_config"], ref["generation"])
        for change in (
            {"checkpoint": "other/repo"},
            {"chip": "810e"},
            {"precision": "int8"},
        ):
            self.golden.write_text(json.dumps({**ref, **change}))
            with self.assertRaisesRegex(ValueError, "contract mismatch"):
                runner.evaluate(None, config, router)

    def test_model_sanity_requires_explicit_m890_collection(self):
        with self.assertRaises(ValueError):
            self.configure("accuracy_baseline_established: true", tier="model_sanity")
        result = fast_result()
        del result["layer_override"]
        result.update(
            model=self.policy.stem,
            tier="model_sanity",
            bench_s=10,
            gsm8k_count=1319,
            gsm8k_correct=1200,
            gsm8k_score=1200 / 1319,
            baseline_established=False,
            eval_s=5,
            c1_passed=True,
            c16_passed=True,
            cache_mode="sanity_throughput_guard",
            kv_gauge_zero_verified=True,
        )
        self.configure(tier="model_sanity")
        with self.assertRaisesRegex(ValueError, "missing checked-in"):
            recipe_publish.validate(result)
        config = self.configure(
            "accuracy_baseline_established: false", tier="model_sanity"
        )
        self.assertIs(config["accuracy_baseline_established"], False)
        recipe_publish.validate(result)
        with self.assertRaises(ValueError):
            recipe_publish.validate({**result, "golden_score": 0.95})

    def test_810e_pd_rejects_unsupported_host_counts(self):
        for count in (1, 3, 5):
            nodes = {str(i): {"rank": i, "devices": 8} for i in range(count)}
            with (
                self.subTest(count=count),
                self.assertRaisesRegex(ValueError, "allocation"),
            ):
                pd_allocation(nodes, "zhenwu_810e")

    def test_810e_reservation_uses_full_hosts_for_narrow_roles(self):
        self.recipe.write_text(
            self.recipe.read_text()
            .replace("zhenwu_m890", "zhenwu_810e")
            .replace("mxfp4_fp8", "w8a8_int8")
            .replace("rank: 2, devices: 8", "rank: 2, devices: 16")
            .replace("rank: 3, devices: 8", "rank: 3, devices: 16")
        )
        config = self.new_pd()
        self.assertEqual(
            (config["nodes"], config["devices_per_node"], config["ppu_count"]),
            (4, 16, 64),
        )
        self.assertEqual(
            recipe_publish._performance_contract(self.policy).allocation, (4, 16)
        )
        with patch.dict(os.environ, PPU_CI_POLICY_ROOT=str(self.policy.parent)):
            for board, width, count in (
                ("OAM-810E", 16, 4),
                ("OAM-810E", 8, 4),
                ("OAM-810E", 16, 2),
                ("ZW-M890P", 8, 4),
            ):
                with patch.object(
                    sys,
                    "argv",
                    [
                        "recipe_publish.py",
                        "--check-board",
                        self.policy.stem,
                        board,
                        "--check-pd-allocation",
                        str(count),
                        str(width),
                    ],
                ):
                    self.assertEqual(
                        recipe_publish.main(),
                        0 if (board, width, count) == ("OAM-810E", 16, 4) else 1,
                    )

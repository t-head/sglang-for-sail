# SPDX-License-Identifier: Apache-2.0
"""Exercise the real-weight online workload and the public evidence gate."""

import copy
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recipe_policy
import recipe_publish
import recipe_runner as runner
import recipe_select
from recipe_test_fixtures import ROOT, use_catalog
from test_recipe_ci import fast_result


class OnlineNightlyTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        shutil.copytree(ROOT / "test/ppu", root / "test/ppu")
        self.enterContext(use_catalog(root))
        self.policy = root / "test/ppu/policy/models/pd-fixture.yaml"
        self.header = self.policy.read_text().split("tiers:")[0]
        self.devices = recipe_policy.resolve_test(self.policy, tier="model_sanity")[
            "ppu_count"
        ]

    def configure(self, role="prefill", *, collect=False, extra=""):
        reference = (
            "    performance_baseline_established: false\n"
            if collect
            else "    golden_tps_per_ppu: 100.0\n    tolerance_pct: 15\n    result_id: 42\n"
        )
        self.policy.write_text(
            self.header
            + "scope: nightly\ntiers:\n  model_sanity:\n"
            + f"    benchmark: {role}\n    devices: {self.devices}\n"
            + "    input_length: 4000\n"
            + f"    output_length: {1 if role == 'prefill' else 1500}\n"
            + "    concurrency: 16\n    request_count: 160\n    warmup_count: 160\n    seed: 42\n"
            + reference
            + extra
        )
        return recipe_policy.resolve_test(self.policy, tier="model_sanity")

    def run_case(self, config, duration=10):
        with (
            patch.object(
                runner,
                "bench",
                side_effect=[
                    {"duration": 1.0, "total_input_tokens": 640000},
                    {"duration": duration, "total_input_tokens": 639840},
                ],
            ) as bench,
            patch.object(
                runner, "run_evaluation", return_value={"accuracy_within_band": True}
            ) as evaluate,
        ):
            result = runner._run_online_benchmark(config)
        self.assertEqual(
            [c.args[2:] for c in bench.call_args_list],
            [(16, 160, "warmup"), (16, 160, "measure")],
        )
        self.assertEqual(
            bench.call_args_list[0].args[0], bench.call_args_list[1].args[0]
        )
        self.assertTrue(all(c.kwargs["gsp"] for c in bench.call_args_list))
        if config["gsm8k"]:
            evaluate.assert_called_once_with(None, config)
        else:
            evaluate.assert_not_called()
        return result

    def payload(self, result):
        payload = dict(
            fast_result(), tier="model_sanity", model=self.policy.stem, **result
        )
        del payload["sse_verified"], payload["layer_override"]
        return payload

    def test_offline_text_uses_only_unambiguous_snapshot_without_ref(self):
        with (
            tempfile.TemporaryDirectory() as hub,
            patch.dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_CACHE=hub),
        ):
            repo = Path(hub) / "datasets--anon8231489123--ShareGPT_Vicuna_unfiltered"
            sample = repo / "snapshots/one/ShareGPT_V3_unfiltered_cleaned_split.json"
            with self.assertRaisesRegex(ValueError, "ShareGPT"):
                runner._offline_random_dataset()
            sample.parent.mkdir(parents=True)
            sample.write_text("[]")
            self.assertEqual(runner._offline_random_dataset(), str(sample))
            other = repo / "snapshots/two" / sample.name
            other.parent.mkdir()
            other.write_text("[]")
            with self.assertRaisesRegex(ValueError, "ShareGPT"):
                runner._offline_random_dataset()
            (repo / "refs").mkdir()
            (repo / "refs/main").write_text("two")
            self.assertIsNone(runner._offline_random_dataset())

    def test_online_client_does_not_flush_after_warmup(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(os.environ, SGLANG_IS_IN_CI="1"),
            patch.object(runner.subprocess, "run") as run,
        ):
            path = Path(folder) / "bench.jsonl"
            path.write_text("{}")
            runner._run_bench_command([], path, 5, None, preserve_cache=True)
            self.assertEqual(run.call_args.kwargs["env"]["SGLANG_IS_IN_CI"], "0")
            self.assertEqual(os.environ["SGLANG_IS_IN_CI"], "1")

    def test_prefill_uses_measured_pass_and_validates_evidence(self):
        config = self.configure()
        self.assertFalse(config["dummy_weights"])
        self.assertIn("--disable-radix-cache", config["argv"])
        result = self.run_case(config)
        self.assertEqual(
            result["online"]["tokens_per_s_per_ppu"], 640000 / 10 / self.devices
        )
        payload = self.payload(result)
        recipe_publish.validate(payload)
        for key, wrong in (
            ("tokens_per_s_per_ppu", 1),
            ("ppu_count", 999),
            ("total_input_tokens", 1),
            ("passed", 1),
            ("concurrency", 8),
        ):
            bad = copy.deepcopy(payload)
            bad["online"][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                recipe_publish.validate(bad)
        del payload["online"]
        with self.assertRaises(ValueError):
            recipe_publish.validate(payload)

    def test_decode_needs_accuracy_even_if_performance_fails(self):
        config = self.configure("decode")
        result = self.run_case(config, duration=10000)
        self.assertEqual(
            result["online"]["tokens_per_s_per_ppu"], 240000 / 10000 / self.devices
        )
        self.assertEqual(result["outcome"], "fail")
        with self.assertRaises(ValueError):
            recipe_publish.validate(self.payload(dict(result, outcome="pass")))

    def test_collect_does_not_claim_a_regression_gate(self):
        config = self.configure(collect=True)
        payload = self.payload(self.run_case(config))
        self.assertNotIn("passed", payload["online"])
        self.assertFalse(payload["online"]["baseline_established"])
        recipe_publish.validate(payload)
        with self.assertRaises(ValueError):
            self.configure(collect=True, extra="    golden_tps_per_ppu: 1\n")

    def test_online_uses_the_selected_recipe_and_real_weights_only(self):
        self.configure()
        for override in (
            dict(dummy_weights=True),
            dict(cache="enabled"),
            dict(layer_override=2),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                recipe_policy.resolve_test(self.policy, tier="model_sanity", **override)
        with self.assertRaises(ValueError):
            self.configure(extra="    accuracy_baseline_established: false\n")

    def test_single_card_890p_model_sanity_is_online_only(self):
        for online in (False, True):
            widths = recipe_select._allowed_cluster_widths(
                8, hardware="zhenwu_m890", tier="model_sanity", online_bench=online
            )
            self.assertEqual(1 in widths, online)

    def test_new_workload_cannot_be_requested_as_a_pr_case(self):
        self.configure("decode")
        with self.assertRaises(ValueError):
            recipe_select.select("model_sanity", self.policy.stem, scope="pr")
        with self.assertRaises(ValueError):
            recipe_select.select("model_sanity", self.policy.stem)
        selected = recipe_select.select(
            "model_sanity", self.policy.stem, scope="nightly"
        )
        self.assertEqual(
            [job["model"] for job in selected["include"]], [self.policy.stem]
        )

# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the stdlib-only trusted recipe reader."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import recipe_publish as publish


class TrustedRecipeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "test/ppu"
        self.recipe = self.root / "recipes/example.yaml"
        self.policy = self.root / "policy/models/example.yaml"
        self.recipe.parent.mkdir(parents=True)
        self.policy.parent.mkdir(parents=True)
        self.write_policy("")

    def write_policy(self, fields):
        self.policy.write_text("recipe: test/ppu/recipes/example.yaml\n" + fields)

    def test_block_flow_and_wrapped_variants_are_equivalent(self):
        self.write_policy("hardware: zhenwu_810e\n")
        variants = (
            "variants:\n  default:\n    precision: bf16\n    hardware: zhenwu_810e\n    assets: {model: selected}",
            "variants: {default: {precision: bf16, hardware: zhenwu_810e, assets: {model: selected}}} # inline",
            "variants:\n  default: {precision: bf16, # wrapped\n    assets: {model: selected},\n    hardware: zhenwu_810e}",
            """variants: {other: {precision: fp8}, 'default': {
              precision: bf16, extra_args: ["a,b}", "hardware: zhenwu_m890"],
              assets: {model: selected}, "hardware": zhenwu_810e}}""",
        )
        for text in variants:
            with self.subTest(text=text):
                self.recipe.write_text(text)
                contract = publish._policy_contract(self.policy)
                self.assertEqual(contract["expected_board"], "OAM-810E")
                self.assertEqual(contract["golden_model_key"], "selected")

    def test_null_hardware_keeps_explicit_policy_board(self):
        for value in ("", "~", "null", "NULL", "Null"):
            for hardware in ("zhenwu_m890", "zhenwu_810e"):
                with self.subTest(value=value, hardware=hardware):
                    self.write_policy(f"hardware: {hardware}\n")
                    self.recipe.write_text(
                        "variants:\n  default:\n    precision: bf16\n"
                        f"    hardware: {value}\n"
                    )
                    self.assertEqual(
                        publish._policy_contract(self.policy)["hardware"], hardware
                    )

    def test_reject_unknown_duplicate_and_conflicting_fields(self):
        self.write_policy("hardware: zhenwu_m890\n")
        for text in (
            "variants: {other: {precision: bf16}}",
            "variants: {default: {precision: bf16}, default: {precision: fp8}}",
            "variants: {default: {precision: bf16, hardware: ~, 'hardware': zhenwu_m890}}",
            "variants:\n  default:\n    hardware:\n    hardware: zhenwu_m890",
            "variants: {default: {precision: bf16, hardware: 'null'}}",
            "variants: {default: {precision: bf16, hardware: zhenwu_810e}}",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.recipe.write_text(text)
                publish._policy_contract(self.policy)

    def test_selected_tier_stage_and_case_choose_the_board(self):
        self.recipe.write_text(
            "ppu: {golden_model_key: sample}\n"
            "variants: {default: {precision: bf16, hardware: null}}\n"
            "presets:\n  decode: {hardware: zhenwu_810e}\n"
            "  prefill: {hardware: zhenwu_m890}\n"
        )
        self.write_policy(
            "tiers:\n"
            "  fast_sanity: {preset: prefill}\n"
            "  model_sanity:\n    stages:\n      - id: sanity\n        preset: decode\n"
            "  light_perf:\n    cases:\n    - {id: decode, preset: decode}\n"
        )
        golden = self.root / "golden/accuracy_sample_810e.json"
        golden.parent.mkdir()
        golden.write_text(
            '{"schema_version": 2, "model": "sample", "chip": "810e", "score": 0.95}'
        )
        self.assertEqual(
            publish._policy_contract(self.policy)["expected_golden_score"], 0.95
        )
        for tier, board in (
            ("fast_sanity", "ZW-M890P"),
            ("model_sanity", "OAM-810E"),
            ("light_perf", "OAM-810E"),
        ):
            with self.subTest(tier=tier):
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-B",
                        publish.__file__,
                        "--check-board",
                        "example",
                        board,
                        "--tier",
                        tier,
                    ],
                    env={**os.environ, "PPU_CI_POLICY_ROOT": str(self.policy.parent)},
                    check=True,
                )
        self.write_policy("tiers:\n  model_sanity:\n    preset: decode\n")
        self.assertEqual(publish._policy_contract(self.policy)["chip"], "810e")
        self.write_policy(
            "tiers:\n  light_perf:\n    cases: [{preset: decode}, {preset: prefill}]\n"
        )
        with self.assertRaisesRegex(ValueError, "mixed boards"):
            publish._policy_header(self.policy, tier="light_perf")

    def test_quoted_performance_keys(self):
        original = publish.MODEL_POLICY_ROOT / "deepseek-v4.1-flash-1017.yaml"
        expected = publish._performance_contract(original)
        stages = original.read_text().rsplit("\n    stages:\n", 1)[1]
        key = "deepseek_v41_flash_1017_mxfp4"
        golden = f"performance_{key}_890p.json"
        (self.root / "golden").mkdir()
        shutil.copyfile(
            original.parents[2] / "golden" / golden, self.root / "golden" / golden
        )
        self.recipe.write_text(
            f"ppu: {{golden_model_key: {key}}}\n"
            "variants: {default: {precision: fp8}}\n"
            "deployments:\n  '2p1d':\n    nodes:\n"
            + "".join(f"      node-{i}: {{rank: {i}, devices: 8}}\n" for i in range(4))
        )
        self.write_policy(
            "tiers:\n  e2e_perf:\n    \"pd\": '2p1d'\n    'stages':\n" + stages
        )
        self.assertEqual(publish._performance_contract(self.policy), expected)
        with self.assertRaises(ValueError):
            publish._performance_yaml_scalars("pd: one\n'pd': two")

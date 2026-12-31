# SPDX-License-Identifier: Apache-2.0
"""Keep the trusted publisher compatible across the Recipe / Policy migration."""

import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import recipe_publish as publisher


class PublisherTransitionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        ppu = self.root / "test/ppu"
        self.policy = ppu / "policy/models/fixture.yaml"
        self.recipe = ppu / "recipes/demo/fixture.yaml"
        self.golden = ppu / "golden/accuracy_reference_810e.json"
        for path in (self.policy, self.recipe, self.golden):
            path.parent.mkdir(parents=True)
        self.enterContext(
            patch.dict(os.environ, PPU_CI_POLICY_ROOT=str(self.policy.parent))
        )
        self.recipe.write_text(
            "ppu:\n  assets: {model: base}\n"
            "variants:\n"
            "  default:\n    precision: mxfp4\n"
            "  alternate:\n    precision: bf16\n    hardware: zhenwu_810e\n"
        )
        self.header = "recipe: test/ppu/recipes/demo/fixture.yaml\n"
        self.policy.write_text(
            self.header + "variant: alternate\ngolden_model_key: reference\n"
        )
        self.golden.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "chip": "810e",
                    "model": "reference",
                    "score": 0.92,
                }
            )
        )

    def test_inherited_hardware_and_policy_golden(self):
        contract = publisher._policy_contract(self.policy)
        self.assertEqual(contract["expected_board"], "OAM-810E")
        self.assertEqual(contract["expected_golden_score"], 0.92)
        self.policy.write_text(self.header)
        contract = publisher._policy_contract(self.policy)
        self.assertEqual(contract["expected_board"], "ZW-M890P")
        self.assertEqual(contract["golden_model_key"], "base")

    def test_legacy_board_only_and_explicit_policy_reference(self):
        self.policy.write_text("hardware: zhenwu_810e\n")
        self.assertEqual(
            publisher._policy_header(self.policy)["expected_board"], "OAM-810E"
        )
        self.policy.write_text(
            self.header
            + "variant: alternate\nhardware: zhenwu_810e\ngolden_model_key: reference\n"
        )
        self.assertEqual(
            publisher._policy_contract(self.policy)["expected_golden_score"], 0.92
        )
        for text in (
            "ppu: {golden_model_key: old_default}\nvariants:\n"
            "  alternate: {precision: bf16}\n",
            "ppu:\n  golden_model_key: old_default\nvariants:\n"
            "  alternate: {precision: bf16}\n",
            "variants:\n  alternate: {precision: bf16, golden_model_key: old}\n",
            "variants:\n  alternate:\n    precision: bf16\n    golden_model_key: old\n",
        ):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(ValueError, "golden_model_key"),
            ):
                self.recipe.write_text(text)
                publisher._policy_header(self.policy)

    def test_non_mapping_golden_is_rejected(self):
        self.golden.write_text("[]")
        with self.assertRaisesRegex(ValueError, "invalid checked-in golden"):
            publisher._policy_contract(self.policy)

    def test_bf16_inherits_shared_or_stage_preset_hardware(self):
        self.recipe.write_text(
            "variants:\n  default:\n    precision: bf16\n"
            "presets:\n  decode:\n    hardware: zhenwu_810e\n"
            "  prefill:\n    hardware: zhenwu_m890\n"
        )
        header = self.header + "golden_model_key: reference\ntiers:\n  model_sanity:\n"
        for shared in (True, False):
            stage_preset = "" if shared else "        preset: decode\n"
            policy = header + ("    preset: decode\n" if shared else "")
            policy += "    stages:\n" + "".join(
                f"      - kind: {kind}\n{stage_preset}"
                for kind in ("sanity", "evalscope", "bench")
            )
            with self.subTest(shared=shared):
                self.policy.write_text(policy)
                contract = publisher._policy_contract(self.policy)
                self.assertEqual(contract["expected_board"], "OAM-810E")
                self.assertEqual(contract["expected_golden_score"], 0.92)
            with self.subTest(shared=shared, conflict=True):
                self.policy.write_text("hardware: zhenwu_m890\n" + policy)
                with self.assertRaises(ValueError):
                    publisher._policy_contract(self.policy)
        self.policy.write_text(
            header + "    stages:\n      - preset: decode\n      - preset: prefill\n"
        )
        with self.assertRaises(ValueError):
            publisher._policy_contract(self.policy)

    def test_flow_variant_identity_ignores_quoted_and_nested_fields(self):
        self.policy.write_text(self.header + "hardware: zhenwu_m890\n")
        for extra in (
            'extra_args: ["--chat-template", "demo, hardware: other"]',
            "extra_env: {model: other, golden_model_key: unrelated, precision: fp8}",
        ):
            with self.subTest(extra=extra):
                self.recipe.write_text(
                    f"variants:\n  default: {{precision: bf16, {extra}, "
                    "assets: {model: reference, tokenizer: reference}}\n"
                )
                contract = publisher._policy_contract(self.policy)
                self.assertEqual(contract["expected_board"], "ZW-M890P")
                self.assertEqual(contract["golden_model_key"], "reference")
        self.recipe.write_text(
            "variants:\n  default: {precision: bf16, hardware: zhenwu_m890, "
            "'hardware': zhenwu_m890}\n"
        )
        with self.assertRaises(ValueError):
            publisher._policy_contract(self.policy)

    def test_multiline_flow_variant_keeps_only_direct_fields(self):
        self.policy.write_text(self.header)
        self.recipe.write_text(
            "variants:\n  default: {precision: bf16, # note, hardware: ignored\n"
            "    extra_args: [--chat-template, don't, 'it''s, hardware: ignored'],\n"
            '    hardware: zhenwu_810e, assets: {model: "reference"}\n'
            "  }\n"
        )
        contract = publisher._policy_contract(self.policy)
        self.assertEqual(contract["expected_board"], "OAM-810E")
        self.assertEqual(contract["expected_golden_score"], 0.92)

    def test_board_check_uses_only_the_selected_tier(self):
        self.recipe.write_text(
            "variants:\n  default: {precision: bf16}\n"
            "presets:\n  decode: {hardware: zhenwu_810e}\n"
        )
        self.policy.write_text(
            self.header + "tiers:\n  model_sanity:\n    stages: [{preset: decode}]\n"
            "  fast_sanity: {cache: enabled}\n"
        )
        for tier, board in (("model_sanity", "OAM-810E"), ("fast_sanity", "ZW-M890P")):
            with self.subTest(tier=tier):
                subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-S",
                        "-B",
                        publisher.__file__,
                        "--check-board",
                        "fixture",
                        board,
                    ],
                    env={**os.environ, "TIER": tier},
                    check=True,
                )

    def test_invalid_identity_is_not_inferred_from_result(self):
        for fields in (
            "variant: unknown\n",
            "variant: alternate\nhardware: zhenwu_m890\n",
            "golden_model_key: ../escape\n",
            "golden_model_key: a\ngolden_model_key: b\n",
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                self.policy.write_text(self.header + fields)
                publisher._policy_contract(self.policy)
        self.policy.write_text(self.header)
        for fields in (
            "    precision: unknown\n",
            "    hardware: zhenwu_m890\n    hardware: zhenwu_810e\n",
        ):
            self.recipe.write_text("variants:\n  default:\n" + fields)
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                publisher._policy_header(self.policy)

    def test_mtp_summary_and_legacy_rows(self):
        shape = dict(batch_size=16, input_len=256, output_len=64, tokens_per_s=750.0)
        row = dict(
            shape,
            samples=3,
            output_throughput=710.0,
            acc_length=2.2,
            steady_state_window_s=1.5,
            spec_accept_rate=0.6,
        )
        throughput = {
            "legacy": dict(metric="input_throughput", rows=[shape]),
            "overall": dict(metric="overall_throughput", rows=[shape]),
            "decode": dict(metric="steady_state_output_throughput", rows=[row]),
        }
        cases = dict.fromkeys(throughput, True)
        publisher.validate_light_perf_throughput(throughput, cases)
        output = io.StringIO()
        publisher.write_light_perf_throughput(output, throughput)
        self.assertIn("60.00%", output.getvalue())
        for extra in (
            dict(samples=True),
            dict(acc_length=0),
            dict(spec_accept_rate=1.2),
            dict(output_throughput=math.nan),
            dict(steady_state_window_s=math.inf),
            dict(private_details="unexpected"),
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                throughput["decode"]["rows"] = [{**row, **extra}]
                publisher.validate_light_perf_throughput(throughput, cases)
        throughput["decode"]["rows"] = [shape]
        with self.assertRaises(ValueError):
            publisher.validate_light_perf_throughput(throughput, cases)
        throughput["decode"]["rows"] = [row]
        throughput["legacy"]["rows"] = [row]
        with self.assertRaises(ValueError):
            publisher.validate_light_perf_throughput(throughput, cases)

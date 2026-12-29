# SPDX-License-Identifier: Apache-2.0
"""PD-only variants must not expose a synthetic standalone deployment."""

import unittest
from unittest.mock import patch

import ppu_recipe as serving
from recipe_test_fixtures import ROOT, use_catalog


class PDOnlyTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(use_catalog())
        self.path = ROOT / "test/ppu/recipes/fixture/PD.yaml"
        self.recipe = serving._load_yaml(self.path)
        self.variant = self.recipe["variants"]["default"]
        # Move the fixture's shared TP setting to the prefill role. The decode
        # role already declares its own TP. Keep common backend flags.
        parallelism = self.recipe["model"].pop("base_args")
        self.recipe["model"]["base_args"] = ["--trust-remote-code"]
        self.recipe["presets"]["pd_prefill"]["args"].extend(parallelism)
        self.enterContext(patch.object(serving, "_load_yaml", return_value=self.recipe))

    def test_only_pd_roles_are_exposed(self):
        self.variant["pd_only"] = True
        serving.validate_serving_recipe_structure(self.recipe, context="fixture")
        with self.assertRaisesRegex(serving.ValidationError, "select pd_prefill"):
            serving.resolve_server(self.path)
        targets = serving._iter_variant_preset_targets(self.recipe, context="fixture")
        self.assertCountEqual(
            [preset for _, preset, _ in targets], ["pd_prefill", "pd_decode"]
        )
        for _, preset, _ in targets:
            self.assertIn(
                "--disaggregation-mode",
                serving.resolve_server(self.path, preset=preset)["flags"],
            )

    def test_mixed_standalone_and_pd_remain_supported(self):
        self.variant["pd_only"] = False
        self.assertEqual(serving.resolve_server(self.path)["ppu_count"], 1)
        del self.variant["pd_only"]
        self.variant["extra_args"] = ["--tp-size", "4"]
        self.assertEqual(serving.resolve_server(self.path)["ppu_count"], 4)
        self.recipe["model"]["base_args"] = self.variant.pop("extra_args")
        self.assertEqual(serving.resolve_server(self.path)["ppu_count"], 4)

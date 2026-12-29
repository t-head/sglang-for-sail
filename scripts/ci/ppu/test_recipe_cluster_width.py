# SPDX-License-Identifier: Apache-2.0
"""Verify the trusted launcher's compatibility allocation boundaries."""

import subprocess
import unittest
from pathlib import Path


class RecipeClusterWidthTest(unittest.TestCase):
    def test_narrow_recipe_allocations_are_single_node_and_tier_specific(self):
        source = Path(__file__).with_name("run_recipe_cluster.sh").read_text()
        start = source.index("valid_recipe_width() {")
        check = source[start : source.index("\n}", start) + 2]
        cases = []
        for board, width, tiers in (
            ("ZW-M890P", 1, {"fast_sanity", "light_perf"}),
            ("OAM-810E", 2, {"fast_sanity", "model_sanity", "light_perf"}),
            ("ZW-M890P", 3, set()),
            ("OAM-810E", 32, set()),
            ("unknown", 2, set()),
        ):
            for nodes in (1, 2):
                for tier in ("fast_sanity", "model_sanity", "light_perf", "e2e_perf"):
                    expected = nodes == 1 and tier in tiers
                    args = f"{board} {width} {tier} {nodes}"
                    cases.append((args, expected))
        script = [check, "unset PPU_CI_ONLINE_MODEL_SANITY"]
        for args, expected in cases:
            command = f"valid_recipe_width {args}"
            if not expected:
                command = "! " + command
            script.append(f"{command} || {{ echo '{args}'; exit 1; }}")
        script.extend(
            [
                "export PPU_CI_ONLINE_MODEL_SANITY=true",
                "valid_recipe_width ZW-M890P 1 model_sanity 1 || exit 1",
                "! valid_recipe_width ZW-M890P 1 model_sanity 2 || exit 1",
                "! valid_recipe_width ZW-M890P 1 e2e_perf 1 || exit 1",
            ]
        )
        result = subprocess.run(
            ["bash"], input="\n".join(script), capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

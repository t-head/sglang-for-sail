# SPDX-License-Identifier: Apache-2.0
"""Check the trust boundary between Nightly approval and the cache runner."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_cluster_config import load_settings

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


class NightlyCacheTest(unittest.TestCase):
    def test_snapshot_root_comes_from_the_actions_variable(self):
        nightly = workflow("nightly-test-ppu.yml")
        key = "PPU_CI_DEEPGEMM_SNAPSHOT_ROOT"
        self.assertEqual(
            nightly["env"][key], "${{ vars.PPU_CI_DEEPGEMM_SNAPSHOT_ROOT }}"
        )
        for name in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            with self.subTest(job=name):
                job = nightly["jobs"][name]
                self.assertNotIn(key, job.get("env", {}))
                for step in job["steps"]:
                    self.assertNotIn(key, step.get("env", {}))

    def test_private_config_rejects_snapshot_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            config = directory / "config.json"
            for key in (
                "PPU_CI_DEEPGEMM_SNAPSHOT_ROOT",
                "PPU_CI_DEEPGEMM_SDK",
                "PPU_CI_DEEPGEMM_VERSION",
            ):
                data = json.dumps({"settings": {key: "stale"}}).encode()
                config.write_bytes(data)
                config.chmod(0o600)
                with self.assertRaisesRegex(ValueError, "unknown configuration key"):
                    load_settings(directory, hashlib.sha256(data).hexdigest())

    def test_only_protected_source_approval_reaches_recipe_jobs(self):
        gate = workflow("ppu-approval.yml")
        approval = gate["jobs"]["approval"]
        self.assertEqual(
            gate["on"]["workflow_call"]["outputs"]["protected_sha"]["value"],
            "${{ jobs.approval.outputs.protected_sha }}",
        )
        self.assertEqual(
            approval["outputs"]["protected_sha"],
            "${{ steps.policy.outputs.protected_sha }}",
        )
        policy = next(s for s in approval["steps"] if s.get("id") == "policy")
        self.assertIn(
            "res.approved && res.protectedTarget ? res.sha : ''",
            policy["with"]["script"],
        )
        jobs = workflow("nightly-test-ppu.yml")["jobs"]
        self.assertEqual(
            jobs["plan"]["outputs"]["protected-source-sha"],
            "${{ needs.pr-gate.outputs.protected_sha }}",
        )
        for name in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            with self.subTest(job=name):
                job = jobs[name]
                self.assertEqual(
                    job["env"]["PPU_CI_DEEPGEMM_PROTECTED_SHA"],
                    "${{ needs.plan.outputs.input-artifact-id == '' && needs.plan.outputs.protected-source-sha || '' }}",
                )
                (component,) = [
                    s
                    for s in job["steps"]
                    if s.get("with", {}).get("path") == ".ppu-trusted-ci/.deepgemm-ci"
                ]
                self.assertEqual(component["with"]["ref"], "refs/heads/sail_ci_cd")
                self.assertIn("env.TIER == 'model_sanity'", component["if"])
                if name == "recipe-sanity-multinode":
                    self.assertIn("env.TIER == 'e2e_perf'", component["if"])
                prepare = next(s for s in job["steps"] if s.get("id") == "prepare")
                self.assertIn(
                    'mv -T -- "$component" "$trusted/scripts/ci/ppu/deepgemm"',
                    prepare["run"],
                )

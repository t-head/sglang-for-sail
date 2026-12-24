# SPDX-License-Identifier: Apache-2.0
"""Exercise the release executor using the real workflow plan, without device jobs."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from ppu_recipe import REPO_ROOT


class RequiredDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_recipe_pd_workflow import workflow

        cls.pr = workflow("pr-test-ppu.yml")["jobs"]
        cls.nightly = workflow("nightly-test-ppu.yml")["jobs"]
        cls.sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()

    def test_approval_cannot_leak_to_full_nightly_or_manual_runs(self):
        from test_recipe_pd_workflow import caller_context, job_enabled, rendered

        gate = self.nightly["pr-gate"]
        for label, matrix, enabled, approval in (
            ("run-ci-ppu", "", False, "run-ci-ppu-nightly"),
            ("run-ci-ppu", "[{}]", True, "run-ci-ppu"),
            ("run-ci-ppu-nightly", "", True, "run-ci-ppu-nightly"),
            ("run-ci-ppu-multinode", "", True, "run-ci-ppu-nightly"),
        ):
            ctx = caller_context(label, tier="model_sanity", pr_model_matrix=matrix)
            self.assertEqual(job_enabled(gate, ctx, {}), enabled)
            self.assertEqual(rendered(gate["with"]["label"], ctx), approval)
        job = self.pr["ppu-model-sanity"]
        self.assertEqual(job["with"]["tier"], "model_sanity")
        self.assertEqual(
            job["with"]["wheel_artifact_id"],
            self.pr["ppu-fast-sanity"]["with"]["wheel_artifact_id"],
        )
        self.assertEqual(job["with"]["skip_wheel_build"], "true")
        self.assertEqual(
            job["with"]["pr_model_matrix"], "${{ inputs.pr_model_matrix }}"
        )
        self.assertNotIn("ppu-model-sanity", self.pr["pr-test-ppu-finish"]["needs"])

    def run_plan(self, chosen, **change):
        from test_recipe_pd_workflow import step

        env = dict(
            os.environ,
            TIER="model_sanity",
            EVENT_NAME="pull_request_target",
            EVENT_ACTION="labeled",
            TRIGGER_LABEL="run-ci-ppu",
            PR_NUMBER="42",
            PR_HEAD=self.sha,
            APPROVED_SHA=self.sha,
            INPUT_REF=self.sha,
            INPUT_TARGET_REF="",
            MULTINODE_APPROVED="true",
            MULTINODE_APPROVED_SHA=self.sha,
            MODEL_FILTER="",
            PR_MODEL_MATRIX=chosen,
            HARDWARE_FILTER="",
            SKIP_BUILD="true",
            WHEEL_RUN="",
            WHEEL_ID="99",
            GITHUB_RUN_ID="101",
            WORKFLOW_REF="t-head/sglang-for-sail/.github/workflows/pr-test-ppu.yml@refs/heads/sail_ci_cd",
            IMAGE_TAG="",
            IMAGE_DIGEST="",
        )
        env.update(change)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out"
            result = subprocess.run(
                ["bash", "-c", step(self.nightly["plan"], "plan")["run"]],
                cwd=REPO_ROOT,
                env={**env, "GITHUB_OUTPUT": str(output)},
                capture_output=True,
                text=True,
            )
            outputs = (
                dict(line.split("=", 1) for line in output.read_text().splitlines())
                if output.exists()
                else {}
            )
            return result, outputs

    def run_guard(self, chosen, outputs):
        check = next(
            s
            for s in self.nightly["plan"]["steps"]
            if "Require the exact approved" in s.get("name", "")
        )
        return subprocess.run(
            ["bash", "-c", check["run"]],
            cwd=REPO_ROOT,
            env=dict(
                os.environ,
                EXPECTED=chosen,
                HEAD_SHA=self.sha,
                WHEEL_ID="99",
                GITHUB_RUN_ID="101",
                PLAN=json.dumps(outputs),
            ),
            capture_output=True,
            text=True,
        )

    def test_real_selector_and_workflow_preserve_every_case_and_wheel(self):
        from recipe_select import select

        catalog = select("model_sanity")["include"]
        chosen = json.dumps(
            [{"board": "ZW-M890P", "nnodes": 1, **row} for row in catalog]
        )
        result, outputs = self.run_plan(chosen)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        guard = self.run_guard(chosen, outputs)
        self.assertEqual(guard.returncode, 0, guard.stdout + guard.stderr)
        for name, value in (
            ("source", "b" * 40),
            ("artifact", "100"),
            ("run_id", "102"),
            ("skip_wheel_install", "true"),
            ("has_810e", "false"),
            ("deduped_noop", "true"),
            ("models", '{"include":[]}'),
            ("models_810e", '{"include":[]}'),
            ("multinode_models", '{"include":[]}'),
        ):
            with self.subTest(name=name):
                self.assertNotEqual(
                    self.run_guard(chosen, {**outputs, name: value}).returncode, 0
                )
        for change in (
            {"PR_MODEL_MATRIX": "[]"},
            {"WHEEL_ID": ""},
            {"MULTINODE_APPROVED": "false"},
            {"PR_HEAD": "b" * 40},
            {"WORKFLOW_REF": "other.yml"},
            {"MODEL_FILTER": catalog[0]["model"]},
        ):
            with self.subTest(change=change):
                result, _ = self.run_plan(chosen, **change)
                self.assertNotEqual(result.returncode, 0)

    def test_optional_execution_is_scoped_to_routine_approved_prs(self):
        from test_recipe_pd_workflow import caller_context, job_enabled, workflow

        contract = workflow("pr-test-ppu.yml")["on"]["workflow_call"]
        self.assertEqual(contract["inputs"]["pr_model_matrix"]["default"], "")
        self.assertEqual(
            contract["outputs"]["model-sanity-result"]["value"],
            "${{ jobs.ppu-model-sanity.outputs.sanity-result }}",
        )
        job = self.pr["ppu-model-sanity"]
        needs = {key: {"result": "success", "outputs": {}} for key in job["needs"]}
        needs["pr-gate"]["outputs"] = {"approved": "true", "sha": self.sha}
        needs["check-changes"]["outputs"] = {"source-sha": self.sha, "ppu": "true"}
        needs["ppu-build"]["outputs"] = {"wheel-artifact-id": "99"}
        for matrix, enabled in [("", False), ("[]", False), ("[{}]", True)]:
            ctx = caller_context("run-ci-ppu", pr_model_matrix=matrix)
            self.assertEqual(job_enabled(job, ctx, needs), enabled)
        for kwargs in (
            {"run_legacy_sanity": True},
            {"ppu_lane": "e2e-perf"},
            {"event": "workflow_dispatch"},
            {"event": "push"},
        ):
            ctx = caller_context("run-ci-ppu", pr_model_matrix="[{}]", **kwargs)
            self.assertFalse(job_enabled(job, ctx, needs))
        needs["pr-gate"]["outputs"]["sha"] = "b" * 40
        self.assertFalse(
            job_enabled(
                job, caller_context("run-ci-ppu", pr_model_matrix="[{}]"), needs
            )
        )

    def test_reject_malformed_or_empty_matrices_before_selection(self):
        for invalid in (
            "[]",
            "null",
            "{}",
            "[{}]",
            "invalid",
            '[{"model":"one,two"}]',
            '[{"model":"one"},{"model":"one"}]',
        ):
            result, _ = self.run_plan(invalid)
            self.assertNotEqual(result.returncode, 0, invalid)

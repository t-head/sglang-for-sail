# SPDX-License-Identifier: Apache-2.0
"""Exercise the release executor using the real workflow plan, without device jobs."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from ppu_recipe import REPO_ROOT

PR_CALLER = (
    "t-head/sglang-for-sail/.github/workflows/pr-test-ppu.yml@refs/heads/sail_ci_cd"
)


class RequiredDispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from recipe_select import select
        from recipe_test_fixtures import ROOT as fixture_root
        from recipe_test_fixtures import use_catalog
        from test_recipe_pd_workflow import workflow

        # The plan runs the selector in a child process. Give both selectors
        # the same three resource pools even when live multi-node jobs are paused.
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.workspace = Path(tmp.name)
        shutil.copytree(fixture_root / "test/ppu", cls.workspace / "test/ppu")
        shutil.copytree(
            REPO_ROOT / "scripts/ci/ppu",
            cls.workspace / "scripts/ci/ppu",
            ignore=shutil.ignore_patterns("fixtures", "test_*.py", "__pycache__"),
        )
        with use_catalog():
            cls.catalog = select("model_sanity")["include"]

        cls.pr = workflow("pr-test-ppu.yml")["jobs"]
        cls.nightly = workflow("nightly-test-ppu.yml")["jobs"]
        cls.git_dir, cls.sha = subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir", "HEAD"], cwd=REPO_ROOT, text=True
        ).splitlines()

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

    def test_only_routine_pr_matrix_reuses_ordinary_approval_for_multi_node(self):
        from test_recipe_pd_workflow import caller_context, rendered

        gate = self.nightly["pr-gate-multinode"]
        for event, tier, matrix, caller in (
            ("pull_request_target", "model_sanity", "", PR_CALLER),
            ("pull_request_target", "model_sanity", "[{}]", "other.yml"),
            ("pull_request_target", "fast_sanity", "[{}]", PR_CALLER),
            ("workflow_dispatch", "model_sanity", "[{}]", PR_CALLER),
            ("schedule", "model_sanity", "", "nightly.yml"),
        ):
            ctx = caller_context(
                "run-ci-ppu", event=event, tier=tier, pr_model_matrix=matrix
            )
            ctx["github"]["workflow_ref"] = caller
            with self.subTest(context=ctx):
                self.assertEqual(
                    rendered(gate["with"]["label"], ctx), "run-ci-ppu-multinode"
                )

    def run_plan(self, chosen, **change):
        from test_recipe_pd_workflow import step

        env = dict(
            os.environ,
            GIT_DIR=self.git_dir,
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
            WORKFLOW_REF=PR_CALLER,
            IMAGE_TAG="",
            IMAGE_DIGEST="",
        )
        env.update(change)
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out"
            result = subprocess.run(
                ["bash", "-s"],
                input=step(self.nightly["plan"], "plan")["run"],
                cwd=self.workspace,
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

    def test_one_label_reaches_multi_node_worker_but_cannot_start_full_nightly(self):
        from test_recipe_pd_workflow import caller_context, job_enabled, rendered

        row = next(r for r in self.catalog if r.get("nnodes", 1) > 1)
        chosen = json.dumps([{"board": "ZW-M890P", **row}])
        ctx = caller_context("run-ci-ppu", tier="model_sanity", pr_model_matrix=chosen)
        ctx["github"]["workflow_ref"] = PR_CALLER
        needs = {}
        for name in ("pr-gate", "pr-gate-multinode"):
            job = self.nightly[name]
            self.assertTrue(job_enabled(job, ctx, {}))
            label = rendered(job["with"]["label"], ctx)
            self.assertEqual(label, "run-ci-ppu")
            needs[name] = {
                "result": "success",
                "outputs": {"approved": "true", "sha": self.sha},
            }
        self.assertTrue(job_enabled(self.nightly["plan"], ctx, needs))
        result, outputs = self.run_plan(chosen)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_guard(chosen, outputs).returncode, 0)
        self.assertEqual(outputs["has_multi_node"], "true")
        self.assertEqual(outputs["has_single_node"], "false")
        needs.update(
            {
                "plan": {
                    "result": "success",
                    "outputs": {
                        "source-sha": outputs["source"],
                        "tier": outputs["tier"],
                        "has-multi-node": outputs["has_multi_node"],
                        "input-artifact-id": outputs["artifact"],
                    },
                },
                "ppu-build": {"result": "skipped"},
                "recipe-sanity": {"result": "skipped"},
                "evalscope-wheels": {"result": "success"},
            }
        )
        worker = self.nightly["recipe-sanity-multinode"]
        self.assertTrue(job_enabled(worker, ctx, needs))
        needs["pr-gate-multinode"]["outputs"]["sha"] = "b" * 40
        self.assertFalse(job_enabled(worker, ctx, needs))
        result, _ = self.run_plan(chosen, MULTINODE_APPROVED="false")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("current run-ci-ppu approval", result.stderr)
        result, _ = self.run_plan(
            "",
            TRIGGER_LABEL="run-ci-ppu-nightly",
            MODEL_FILTER=row["model"],
            WORKFLOW_REF=PR_CALLER.replace("pr-test-ppu", "nightly-test-ppu"),
            MULTINODE_APPROVED="false",
            MULTINODE_APPROVED_SHA="",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("run-ci-ppu-multinode approval", result.stderr)

    def test_real_selector_and_workflow_preserve_every_case_and_wheel(self):
        catalog = self.catalog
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

    def test_reviewed_three_pool_matrix(self):
        chosen = json.dumps(
            [
                {"model": model, "board": board, "nnodes": nodes, "ppu_count": width}
                for model, board, nodes, width in (
                    ("fixture-server", "ZW-M890P", 1, 4),
                    ("fixture-server-810e-w8a8", "OAM-810E", 1, 4),
                    ("fixture-multinode", "ZW-M890P", 2, 8),
                )
            ]
        )
        result, outputs = self.run_plan(chosen)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.run_guard(chosen, outputs).returncode, 0)
        for pool, row in zip(
            ("models", "models_810e", "multinode_models"), json.loads(chosen)
        ):
            self.assertEqual(
                [item["model"] for item in json.loads(outputs[pool])["include"]],
                [row["model"]],
            )

    def matrix_requested(self, raw):
        from test_recipe_pd_workflow import step

        check = step(self.pr["lane-validation"], "matrix")
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "out"
            subprocess.run(
                ["bash", "-c", check["run"]],
                env=dict(os.environ, PR_MODEL_MATRIX=raw, GITHUB_OUTPUT=str(output)),
                capture_output=True,
                check=True,
            )
            return dict(line.split("=", 1) for line in output.read_text().splitlines())[
                "requested"
            ]

    def test_reject_invalid_matrix_before_scheduling(self):
        for raw in ("[", "   ", "null", "{}", '"[]"', "[] []", "[ ] trailing"):
            with (
                self.subTest(raw=raw),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                self.matrix_requested(raw)

    def test_output_distinguishes_omission_from_early_failure(self):
        from test_recipe_pd_workflow import rendered, workflow

        value = workflow("pr-test-ppu.yml")["on"]["workflow_call"]["outputs"][
            "model-sanity-result"
        ]["value"]
        for raw, requested, status, summary, expected in (
            ("", "false", "skipped", "", ""),
            ("[ ]", "false", "skipped", "", ""),
            ("invalid", "", "skipped", "", "failure"),
            ("[{}]", "true", "failure", "", "failure"),
            ("[{}]", "true", "cancelled", "", "cancelled"),
            ("[{}]", "true", "skipped", "", "failure"),
            ("[{}]", "true", "success", "", "failure"),
            ("[{}]", "true", "success", "success", "success"),
            ("[{}]", "true", "failure", "cancelled", "cancelled"),
            ("[{}]", "true", "failure", "failure", "failure"),
        ):
            jobs = {
                "lane-validation": {"outputs": {"model-requested": requested}},
                "ppu-model-sanity": {
                    "result": status,
                    "outputs": {"sanity-result": summary},
                },
            }
            with self.subTest(raw=raw, status=status, summary=summary):
                self.assertEqual(
                    rendered(value, {"jobs": jobs, "inputs": {"pr_model_matrix": raw}}),
                    expected,
                )

    def test_release_outputs_only_confirm_executed_jobs(self):
        from test_recipe_pd_workflow import rendered, workflow

        outputs = workflow("pr-test-ppu.yml")["on"]["workflow_call"]["outputs"]
        nested = workflow("nightly-test-ppu.yml")["on"]["workflow_call"]["outputs"]
        for lane, finish, test in (
            ("fast_sanity", "pr-test-ppu-finish", "ppu-fast-sanity"),
            ("e2e-perf", "pr-test-ppu-e2e-perf-finish", "ppu-e2e-perf"),
        ):
            for result in ("success", "skipped", "cancelled", "failure"):
                executed = rendered(
                    nested["executed"]["value"],
                    {
                        "jobs": {
                            "plan": {"result": "success"},
                            "recipe-sanity-finish": {
                                "result": result,
                                "outputs": {"result": "success"},
                            },
                        }
                    },
                )
                ctx = {
                    "inputs": {"ppu_lane": lane, "pr_model_matrix": "[{}]"},
                    "jobs": {
                        "lane-validation": {"outputs": {"model-requested": "true"}},
                        "ppu-build": {"result": "success"},
                        finish: {"result": "success"},
                        test: {"outputs": {"executed": executed}},
                        "ppu-model-sanity": {
                            "result": result,
                            "outputs": {"executed": executed},
                        },
                    },
                }
                self.assertEqual(
                    rendered(outputs["execution-result"]["value"], ctx),
                    lane if result == "success" else "",
                )
                self.assertEqual(
                    rendered(outputs["executed-model-matrix"]["value"], ctx),
                    "[{}]" if result == "success" else "",
                )

    def test_optional_execution_is_scoped_to_routine_approved_prs(self):
        from test_recipe_pd_workflow import caller_context, job_enabled, workflow

        contract = workflow("pr-test-ppu.yml")["on"]["workflow_call"]
        self.assertEqual(contract["inputs"]["pr_model_matrix"]["default"], "")
        self.assertEqual(
            self.pr["lane-validation"]["outputs"]["model-requested"],
            "${{ steps.matrix.outputs.requested }}",
        )
        job = self.pr["ppu-model-sanity"]
        needs = {key: {"result": "success", "outputs": {}} for key in job["needs"]}
        needs["pr-gate"]["outputs"] = {"approved": "true", "sha": self.sha}
        needs["check-changes"]["outputs"] = {"source-sha": self.sha, "ppu": "true"}
        needs["ppu-build"]["outputs"] = {"wheel-artifact-id": "99"}
        for matrix, enabled in [
            ("", False),
            ("[]", False),
            ("[ ]", False),
            (" \n[\t]\n", False),
            ("[{}]", True),
        ]:
            requested = self.matrix_requested(matrix)
            self.assertEqual(requested, str(enabled).lower())
            needs["lane-validation"]["outputs"]["model-requested"] = requested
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

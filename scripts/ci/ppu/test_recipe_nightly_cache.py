# SPDX-License-Identifier: Apache-2.0
"""Check the trust boundary between Nightly approval and the cache runner."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_cluster_config import load_settings
from test_recipe_pd_workflow import job_enabled, rendered

WORKFLOWS = Path(__file__).resolve().parents[3] / ".github/workflows"


def workflow(name):
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


class NightlyCacheTest(unittest.TestCase):
    def test_operator_cache_root_comes_from_the_actions_variable(self):
        nightly = workflow("nightly-test-ppu.yml")
        self.assertEqual(
            nightly["env"]["PPU_CI_OPERATOR_CACHES"],
            "deepgemm,rtc,triton,flashinfer,tilelang",
        )
        key = "PPU_CI_OPERATOR_CACHE_ROOT"
        self.assertEqual(nightly["env"][key], "${{ vars.PPU_CI_OPERATOR_CACHE_ROOT }}")
        maintenance = nightly["jobs"]["deepgemm-maintenance"]
        needs = {
            "plan": {"result": "success", "outputs": {"tier": "fast_sanity"}},
            "recipe-sanity": {"result": "success"},
            "recipe-sanity-810e": {"result": "skipped"},
            "recipe-sanity-multinode": {"result": "skipped"},
        }
        self.assertFalse(job_enabled(maintenance, {"vars": {}}, needs))
        self.assertTrue(job_enabled(maintenance, {"vars": {key: "/cache"}}, needs))
        for name in (*needs, "deepgemm-maintenance"):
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
                "PPU_CI_OPERATOR_CACHE_ROOT",
                "PPU_CI_OPERATOR_CACHES",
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
        for name in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            with self.subTest(job=name):
                job = jobs[name]
                self.assertEqual(
                    job["env"]["PPU_CI_DEEPGEMM_PROTECTED_SHA"],
                    "${{ needs.plan.outputs.protected-source-sha }}",
                )
                (component,) = [
                    s
                    for s in job["steps"]
                    if s.get("with", {}).get("path") == ".ppu-trusted-ci/.deepgemm-ci"
                ]
                self.assertEqual(component["with"]["ref"], "refs/heads/sail_ci_cd")
                self.assertIn("env.TIER == 'model_sanity'", component["if"])
                self.assertIn("env.TIER == 'e2e_perf'", component["if"])
                if name != "recipe-sanity-multinode":
                    self.assertIn("env.TIER == 'light_perf'", component["if"])
                prepare = next(s for s in job["steps"] if s.get("id") == "prepare")
                self.assertIn(
                    'mv -T -- "$component" "$trusted/scripts/ci/ppu/deepgemm"',
                    prepare["run"],
                )

    def test_image_only_and_external_artifacts_cannot_authorize_publication(self):
        jobs = workflow("nightly-test-ppu.yml")["jobs"]
        gate = jobs["plan"]["outputs"]["protected-source-sha"]
        maintenance = jobs["deepgemm-maintenance"]["env"]
        sha = "a" * 40
        for skip, artifact, run, protected, expected in (
            ("false", "", "", sha, sha),
            ("false", "17", "42", sha, sha),
            ("false", "17", "41", sha, ""),
            ("false", "", "", "", ""),
            ("true", "", "", sha, ""),
        ):
            with self.subTest(skip=skip, run=run, protected=protected):
                outputs = dict(skip_wheel_install=skip, artifact=artifact, run_id=run)
                context = {
                    "github": {"run_id": "42"},
                    "steps": {"plan": {"outputs": outputs}},
                    "needs": {"pr-gate": {"outputs": {"protected_sha": protected}}},
                }
                self.assertEqual(rendered(gate, context), expected)
                context["needs"]["plan"] = {
                    "outputs": {
                        "source-sha": sha,
                        "skip-wheel-install": skip,
                        "input-run-id": run,
                        "input-artifact-id": artifact,
                    }
                }
                self.assertEqual(
                    rendered(maintenance["PPU_CI_SOURCE_SHA"], context),
                    sha if skip == "false" else "",
                )
                self.assertEqual(
                    rendered(maintenance["PPU_CI_EXTERNAL_WHEEL"], context),
                    artifact if run == "41" else "",
                )

    def test_maintenance_is_separate_and_cleanup_does_not_depend_on_publication(self):
        from recipe_cluster_config import BACKEND_SHA

        nightly = workflow("nightly-test-ppu.yml")
        jobs = nightly["jobs"]
        maintenance = jobs["deepgemm-maintenance"]
        self.assertEqual(
            maintenance["permissions"], {"actions": "read", "contents": "read"}
        )
        self.assertIn("always()", maintenance["if"])
        self.assertNotIn("PPU_CI_DEEPGEMM_PODS", nightly["env"])
        self.assertEqual(maintenance["continue-on-error"], "true")
        action = f"t-head/ci-infra/cluster-run@{BACKEND_SHA}"
        for job_name in (
            "recipe-sanity",
            "recipe-sanity-810e",
            "recipe-sanity-multinode",
        ):
            self.assertIn(job_name, maintenance["needs"])
            job = jobs[job_name]
            self.assertEqual(job["env"]["PPU_CI_DEEPGEMM_PODS"], "true")
            backend = next(
                s for s in job["steps"] if s.get("with", {}).get("path") == ".ppu-infra"
            )
            self.assertEqual(backend["with"]["ref"], BACKEND_SHA)
            self.assertEqual(
                next(s["uses"] for s in job["steps"] if s.get("id") == "cluster"),
                action,
            )
        checkouts = [
            s["with"]
            for s in maintenance["steps"]
            if s.get("uses", "").startswith("actions/checkout@")
        ]
        self.assertEqual(
            [x["ref"] for x in checkouts],
            ["${{ job.workflow_sha }}", "refs/heads/sail_ci_cd", BACKEND_SHA],
        )
        self.assertTrue(all(x["persist-credentials"] == "false" for x in checkouts))
        component = checkouts[1]
        self.assertEqual(component["repository"], "t-head/sglang-for-sail")
        self.assertEqual(component["sparse-checkout"], "scripts/ci/ppu/deepgemm")
        entry = f"{component['path']}/{component['sparse-checkout']}/snapshot_pod.py"
        steps = {s["id"]: s for s in maintenance["steps"] if "id" in s}
        self.assertIn("steps.store.outputs.eligible == 'true'", steps["approve"]["if"])
        self.assertIn("steps.approve.outputs.publish == 'true'", steps["publish"]["if"])
        self.assertIn("!cancelled()", steps["publish"]["if"])
        self.assertEqual(
            steps["clean"]["if"], "always() && steps.store.outcome == 'success'"
        )
        for role, mount in (("publish", "publish_mount"), ("clean", "cleanup_mount")):
            self.assertEqual(steps[role]["uses"], action)
            spec = steps[role]["with"]
            self.assertEqual(
                spec["host_volumes"], "${{ steps.store.outputs." + mount + " }}"
            )
            self.assertEqual(spec["image"], "${{ steps.store.outputs.image }}")
            self.assertTrue(spec["command"].endswith(f" {entry} {role}"))
            self.assertNotIn("model_filter", spec["command"])

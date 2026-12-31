# SPDX-License-Identifier: Apache-2.0
"""Check the trust boundary between Nightly approval and the cache runner."""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml
from recipe_cluster_config import CONFIG_NAME, load_settings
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

    def test_maintenance_uses_the_pinned_default_even_with_a_test_override(self):
        script = Path(__file__).with_name("prepare_deepgemm_maintenance.py")
        repo = "registry.example.org/team/runtime"
        pinned = repo + "@sha256:" + "a" * 64
        for default in ("", repo + ":latest", pinned):
            with self.subTest(default=default), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                backend = root / ".ppu-infra/cluster-run"
                backend.mkdir(parents=True)
                (backend / "action.yml").write_text(
                    f'STAGE_TARBALL="{root}/${{GITHUB_RUN_ID}}-test"\n'
                )
                settings = root / CONFIG_NAME
                settings.mkdir(mode=0o700)
                data = json.dumps(
                    {"settings": {"PPU_CI_K8S_RUNTIME_DIGEST": default}}
                ).encode()
                config = settings / "config.json"
                config.write_bytes(data)
                config.chmod(0o600)
                output = root / "output"
                output.touch()
                subprocess.run(
                    [sys.executable, "-I", "-B", str(script)],
                    cwd=root,
                    env={
                        "PPU_CI_K8S_CONFIG_SHA256": hashlib.sha256(data).hexdigest(),
                        "PPU_CI_RECIPE_IMAGE_REPO": repo,
                        "PPU_CI_RUNTIME_IMAGE_DIGEST": "sha256:" + "b" * 64,
                        "GITHUB_OUTPUT": str(output),
                        "RUNNER_TEMP": str(root),
                    },
                    capture_output=True,
                    check=True,
                    timeout=10,
                )
                if default == pinned:
                    self.assertIn(f"image={pinned}", output.read_text().splitlines())
                else:
                    self.assertEqual(output.read_text(), "")
                    self.assertFalse(list(root.glob("dg-maintenance-*")))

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

    def test_nested_gate_preserves_the_approved_source_branch(self):
        gate = workflow("ppu-approval.yml")
        approval = gate["jobs"]["approval"]
        self.assertEqual(
            gate["on"]["workflow_call"]["outputs"]["source_branch"]["value"],
            "${{ jobs.approval.outputs.source_branch }}",
        )
        self.assertEqual(
            approval["outputs"]["source_branch"],
            "${{ steps.policy.outputs.source_branch }}",
        )
        policy = next(s for s in approval["steps"] if s.get("id") == "policy")
        self.assertEqual(policy["env"]["SOURCE_BRANCH"], "${{ inputs.source_branch }}")
        self.assertIn(
            "sourceBranch: process.env.SOURCE_BRANCH", policy["with"]["script"]
        )
        self.assertIn(
            "core.setOutput('source_branch', res.sourceBranch", policy["with"]["script"]
        )
        caller = workflow("pr-test-ppu.yml")["jobs"]
        for name, job in caller.items():
            if job.get("uses") != "./.github/workflows/nightly-test-ppu.yml":
                continue
            with self.subTest(job=name):
                gate_id = "pr-gate-perf" if name == "ppu-e2e-perf" else "pr-gate"
                self.assertIn(gate_id, job["needs"])
                self.assertEqual(
                    job["with"]["ref"], "${{ needs.check-changes.outputs.source-sha }}"
                )
                self.assertEqual(
                    job["with"]["source_branch"],
                    "${{ needs." + gate_id + ".outputs.source_branch }}",
                )
        nightly = workflow("nightly-test-ppu.yml")
        self.assertNotIn("source_branch", nightly["on"]["workflow_dispatch"]["inputs"])
        for name in ("pr-gate", "pr-gate-multinode"):
            inputs = nightly["jobs"][name]["with"]
            self.assertEqual(
                inputs["source_branch"], "${{ inputs.source_branch || '' }}"
            )
            self.assertEqual(
                inputs["dispatch_target"], "${{ inputs.target_ref || '' }}"
            )
        self.assertEqual(policy["env"]["CALLER_WORKFLOW"], "${{ github.workflow_ref }}")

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
        self.assertIn("prepare_deepgemm_maintenance.py", steps["runtime"]["run"])
        self.assertEqual(steps["store"]["if"], "steps.runtime.outputs.image != ''")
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
            self.assertEqual(spec["image"], "${{ steps.runtime.outputs.image }}")
            self.assertEqual(spec["log_dir"], "${{ steps.runtime.outputs.logs }}")
            self.assertTrue(spec["command"].endswith(f" {entry} {role}"))
            self.assertNotIn("model_filter", spec["command"])

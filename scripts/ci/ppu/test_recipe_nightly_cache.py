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
    def test_failed_evidence_download_skips_approval_but_not_cleanup(self):
        from test_recipe_pd_workflow import expression, step

        job = workflow("nightly-test-ppu.yml")["jobs"]["deepgemm-maintenance"]
        download = next(
            s
            for s in job["steps"]
            if s.get("uses", "").startswith("actions/download-artifact@")
        )
        for outcome, cancelled, approved in (
            ("failure", False, False),
            ("skipped", False, False),
            ("success", True, False),
            ("success", False, True),
        ):
            with self.subTest(download=outcome, cancelled=cancelled):
                steps = {
                    "store": {"outcome": "success", "outputs": {"eligible": "true"}},
                    download.get("id"): {"outcome": outcome},
                }
                context = {"cancelled": cancelled, "steps": steps}
                self.assertEqual(
                    expression(step(job, "approve")["if"], context), approved
                )
                self.assertTrue(expression(step(job, "clean")["if"], context))

    def test_downloaded_evidence_can_contain_failed_recipes(self):
        import os
        from unittest.mock import patch

        component = os.environ.get("PPU_CI_TEST_DEEPGEMM_COMPONENT")
        if not component or not (Path(component) / "snapshot_pod.py").is_file():
            self.skipTest("Snapshot Pod component checkout is unavailable")
        with patch.object(sys, "path", [component, *sys.path]), patch.dict(sys.modules):
            import snapshot_pod

        plan = dict(eligible=True, source="a" * 40, run="42-2", tier="fast_sanity")
        matrix = {"include": [{"model": "model-a"}, {"model": "model-b"}]}
        with tempfile.TemporaryDirectory() as tmp:
            evidence = Path(tmp)
            for model, outcome in (("model-a", "pass"), ("model-b", "fail")):
                row = dict(
                    source_sha=plan["source"],
                    tier=plan["tier"],
                    model=model,
                    outcome=outcome,
                    runtime_image="@sha256:" + "b" * 64,
                )
                if outcome == "pass":
                    row["cache_invocation"] = "c" * 32
                folder = evidence / f"fast_sanity-{model}-2"
                folder.mkdir()
                (folder / "recipe.json").write_text(json.dumps(row))
                # A partial download and a fully downloaded mixed matrix both
                # select A. Only the workflow knows if the transfer succeeded.
                cases = snapshot_pod.approved(plan, matrix, evidence)
                self.assertEqual([case[1] for case in cases], ["model-a"])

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
                    jobs["deepgemm-maintenance"]["env"][
                        "PPU_CI_DEEPGEMM_PROTECTED_SHA"
                    ],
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
                evidence = next(s for s in job["steps"] if s.get("id") == "evidence")
                self.assertEqual(
                    evidence["env"]["PPU_CI_CACHE_INVOCATION"],
                    "${{ steps.prepare.outputs.cache_invocation }}",
                )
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

    def test_only_trusted_builds_can_authorize_publication(self):
        jobs = workflow("nightly-test-ppu.yml")["jobs"]
        gate = jobs["plan"]["outputs"]["protected-source-sha"]
        maintenance = jobs["deepgemm-maintenance"]["env"]
        sha = "a" * 40
        ref = "refs/heads/release/test"
        repo = "t-head/sglang-for-sail"
        caller = f"{repo}/.github/workflows/pr-test-ppu.yml@{ref}"
        local = dict(
            artifact="",
            run="",
            wheel="",
            build="",
            workflow=caller.replace("pr-test", "nightly-test"),
        )
        default_ref = "refs/heads/sail_ci_cd"
        dispatcher = f"{repo}/.github/workflows/nightly-dispatch-ppu.yml@{default_ref}"
        nightly = dict(
            local,
            branch=default_ref,
            workflow=dispatcher,
            revision="b" * 40,
            trusted=False,
        )
        for name, changes, expected in (
            ("protected producer", {}, sha),
            ("protected local build", local, sha),
            ("ordinary caller at same commit", dict(local, trusted=False), ""),
            ("untrusted local workflow", dict(local, executing="b" * 40), ""),
            ("untrusted local caller", dict(local, revision="b" * 40), ""),
            ("different executor with trusted wheel", dict(executing="b" * 40), ""),
            ("unknown executor", dict(local, executing=""), ""),
            ("different executor repository", dict(local, repo="other/fork"), ""),
            ("default branch dispatches release", nightly, sha),
            (
                "default branch manual nightly",
                dict(nightly, workflow=dispatcher.replace("dispatch", "test")),
                sha,
            ),
            (
                "default branch with a stale release executor",
                dict(nightly, executing="c" * 40),
                "",
            ),
            (
                "default dispatcher passing a wheel",
                dict(nightly, artifact="17", wheel="17", run="42", build=sha),
                "",
            ),
            ("unknown default caller", dict(nightly, workflow=caller), ""),
            (
                "ordinary branch selects protected Light Perf target",
                dict(
                    nightly,
                    branch="refs/heads/feature",
                    executing="b" * 40,
                    workflow=dispatcher.replace(default_ref, "refs/heads/feature"),
                ),
                "",
            ),
            ("image only", dict(artifact="", run="", wheel="", skip="true"), ""),
            ("same run, unprotected caller", dict(trusted=False), ""),
            (
                "same run, unknown producer",
                dict(workflow=caller.replace("pr-test", "other")),
                "",
            ),
            ("different workflow revision", dict(revision="b" * 40), ""),
            ("different build source", dict(build="b" * 40), ""),
            ("different artifact", dict(wheel="18"), ""),
            ("different run", dict(run="41"), ""),
            ("explicit run lookup", dict(lookup="42"), ""),
            ("unapproved or stale push", dict(protected=""), ""),
            ("unapproved local build", dict(protected="", artifact="", wheel=""), ""),
            ("wrong approval", dict(protected="b" * 40), ""),
        ):
            with self.subTest(name=name):
                artifact = changes.get("artifact", "17")
                context = {
                    "github": {
                        "run_id": "42",
                        "run_attempt": "2",
                        "ref_protected": changes.get("trusted", True),
                        "ref": changes.get("branch", ref),
                        "workflow_ref": changes.get("workflow", caller),
                        "workflow_sha": changes.get("revision", sha),
                    },
                    "job": {
                        "workflow_repository": changes.get("repo", repo),
                        "workflow_sha": changes.get("executing", sha),
                    },
                    "inputs": {
                        "ref": changes.get("build", sha),
                        "wheel_artifact_id": changes.get("wheel", "17"),
                        "wheel_artifact_run_id": changes.get("lookup", ""),
                    },
                    "steps": {
                        "plan": {
                            "outputs": {
                                "skip_wheel_install": changes.get("skip", "false"),
                                "source": sha,
                                "artifact": artifact,
                                "run_id": changes.get("run", "42"),
                            }
                        }
                    },
                    "needs": {
                        "pr-gate": {
                            "outputs": {
                                "protected_sha": changes.get("protected", sha),
                            }
                        }
                    },
                }
                approved = rendered(gate, context)
                self.assertEqual(approved, expected)
                context["needs"]["plan"] = {
                    "outputs": {
                        "source-sha": sha,
                        "protected-source-sha": approved,
                        "protected-attempt": "2",
                        "input-artifact-id": artifact,
                    }
                }
                self.assertEqual(
                    rendered(maintenance["PPU_CI_SOURCE_SHA"], context), sha
                )
                self.assertEqual(
                    rendered(maintenance["PPU_CI_DEEPGEMM_PROTECTED_SHA"], context),
                    expected,
                )
                self.assertEqual(
                    rendered(maintenance["PPU_CI_EXTERNAL_WHEEL"], context),
                    "" if expected else artifact,
                )

    def test_publication_requires_a_fresh_check_of_the_original_branch(self):
        from test_recipe_pd_workflow import expression, step

        gate = workflow("ppu-approval.yml")
        approval = gate["jobs"]["approval"]
        self.assertIn(
            "res.approved && res.protectedTarget ? res.protectedBranch : ''",
            step(approval, "policy")["with"]["script"],
        )
        self.assertEqual(
            approval["outputs"]["protected_branch"],
            "${{ steps.policy.outputs.protected_branch }}",
        )
        self.assertEqual(
            gate["on"]["workflow_call"]["outputs"]["protected_branch"]["value"],
            "${{ jobs.approval.outputs.protected_branch }}",
        )
        jobs = workflow("nightly-test-ppu.yml")["jobs"]
        self.assertEqual(
            jobs["plan"]["outputs"]["protected-branch"],
            "${{ needs.pr-gate.outputs.protected_branch }}",
        )
        job = jobs["deepgemm-maintenance"]
        check = step(job, "revalidate")
        publish = step(job, "publish")
        self.assertIs(job["steps"][job["steps"].index(publish) - 1], check)
        self.assertEqual(
            check["env"]["APPROVED_CACHE_BRANCH"],
            "${{ needs.plan.outputs.protected-branch }}",
        )
        script = check["with"]["script"]
        self.assertIn("await approved.canPublishCache(", script)
        self.assertIn("branch: process.env.APPROVED_CACHE_BRANCH", script)
        self.assertIn("sha: process.env.PPU_CI_SOURCE_SHA", script)
        self.assertIn("protectedSha: process.env.PPU_CI_DEEPGEMM_PROTECTED_SHA", script)
        for ready, outcome, result, cancelled, allowed in (
            ("true", "success", "true", False, True),
            ("true", "success", "false", False, False),
            ("true", "failure", "true", False, False),
            ("true", "skipped", "", False, False),
            ("true", "success", "true", True, False),
            ("false", "skipped", "", False, False),
        ):
            with self.subTest(
                ready=ready, outcome=outcome, result=result, cancelled=cancelled
            ):
                steps = {
                    "store": {"outcome": "success"},
                    "approve": {"outcome": "success", "outputs": {"publish": ready}},
                    "revalidate": {"outcome": outcome, "outputs": {"result": result}},
                }
                context = {"steps": steps, "cancelled": cancelled}
                self.assertEqual(
                    expression(check["if"], context), not cancelled and ready == "true"
                )
                self.assertEqual(expression(publish["if"], context), allowed)
                self.assertTrue(expression(step(job, "clean")["if"], context))

    def test_partial_rerun_cannot_reuse_an_old_approval(self):
        policy = workflow("ppu-approval.yml")
        output = policy["on"]["workflow_call"]["outputs"]["protected_attempt"]
        self.assertEqual(
            output["value"], "${{ jobs.approval.outputs.protected_attempt }}"
        )
        self.assertEqual(
            policy["jobs"]["approval"]["outputs"]["protected_attempt"],
            "${{ github.run_attempt }}",
        )
        jobs = workflow("nightly-test-ppu.yml")["jobs"]
        self.assertEqual(
            jobs["plan"]["outputs"]["protected-attempt"],
            "${{ needs.pr-gate.outputs.protected_attempt }}",
        )
        ctx = {
            "github": {"run_attempt": "2"},
            "needs": {
                "plan": {
                    "outputs": {
                        "source-sha": "a" * 40,
                        "protected-source-sha": "a" * 40,
                        "protected-attempt": "1",
                    }
                }
            },
        }
        env = jobs["deepgemm-maintenance"]["env"]
        self.assertEqual(rendered(env["PPU_CI_SOURCE_SHA"], ctx), "a" * 40)
        self.assertEqual(rendered(env["PPU_CI_DEEPGEMM_PROTECTED_SHA"], ctx), "")

    def test_pr_workflow_uses_its_own_build_for_the_approved_commit(self):
        jobs = workflow("pr-test-ppu.yml")["jobs"]
        build = jobs["ppu-build"]
        source = "${{ needs.check-changes.outputs.source-sha }}"
        self.assertEqual(build["env"]["PPU_CI_SOURCE_SHA"], source)
        self.assertEqual(
            build["outputs"]["wheel-artifact-id"],
            "${{ steps.wheels.outputs.artifact-id }}",
        )
        for name in (
            "ppu-fast-sanity",
            "ppu-model-sanity",
            "ppu-light-perf",
            "ppu-e2e-perf",
        ):
            with self.subTest(job=name):
                job = jobs[name]
                self.assertIn("ppu-build", job["needs"])
                self.assertEqual(job["with"]["ref"], source)
                self.assertEqual(
                    job["with"]["wheel_artifact_id"],
                    "${{ needs.ppu-build.outputs.wheel-artifact-id }}",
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

# SPDX-License-Identifier: Apache-2.0
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "deepgemm"))
import cleanup_deepgemm_branch as branch_cleanup
import recipe_deepgemm_dispatch as branch_dispatch

ROOT = Path(__file__).resolve().parents[3]
BRANCHES = {
    "release-v0523": "release/v0.5.23",
    "release-v100": "release/v1.0.0",
    "sail-v101": "sail/v1.0.1",
}


class WorkflowLoader(yaml.BaseLoader):
    # Keep the Actions key "on" as a string and reject duplicate mapping keys.
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key at {node.start_mark}")
        return mapping


def workflow_event_names(workflow):
    events = workflow["on"]
    return {events} if isinstance(events, str) else set(events)


def recipe_secrets(runtime_secret):
    return {
        "PPU_CI_K8S_RUNTIME_DIGEST": f"${{{{ secrets.{runtime_secret} }}}}",
        "PPU_CI_RECIPE_IMAGE_REPO": "${{ secrets.PPU_CI_RECIPE_IMAGE_REPO }}",
        "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "${{ secrets.PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS }}",
    }


def run_node(source, **payload):
    result = subprocess.run(
        ["node", "-e", source],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
        env={"PATH": os.environ["PATH"]},
    )
    return json.loads(result.stdout)


class TestWorkflowTriggers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workflows = {
            name: yaml.load(
                (ROOT / ".github/workflows" / f"{name}-test-ppu.yml").read_text(),
                Loader=WorkflowLoader,
            )
            for name in ("pr", "nightly")
        }
        cls.dispatch = yaml.load(
            (ROOT / ".github/workflows/nightly-dispatch-ppu.yml").read_text(),
            Loader=WorkflowLoader,
        )

    def assert_events(self, events):
        pr, nightly = events["pr"], events["nightly"]
        for unused in ("push", "pull_request"):
            self.assertNotIn(unused, pr)
            self.assertNotIn(unused, nightly)
        self.assertCountEqual(
            pr["pull_request_target"]["branches"], ["release/**", "sail/**"]
        )
        self.assertCountEqual(
            nightly["pull_request_target"]["branches"], BRANCHES.values()
        )
        self.assertCountEqual(
            pr["pull_request_target"]["types"],
            "opened synchronize reopened edited labeled unlabeled ready_for_review converted_to_draft".split(),
        )
        self.assertCountEqual(
            nightly["pull_request_target"]["types"],
            "labeled synchronize reopened ready_for_review".split(),
        )
        self.assertCountEqual(
            pr["workflow_dispatch"]["inputs"],
            "preflight_only model_filter run_model_sanity run_all_tests run_legacy_sanity".split(),
        )
        self.assertCountEqual(
            pr["workflow_call"]["inputs"],
            "legacy_call ref run_all_tests run_legacy_sanity".split(),
        )
        self.assertEqual(
            pr["workflow_call"]["inputs"]["legacy_call"]["default"], "true"
        )
        self.assertCountEqual(
            nightly["workflow_dispatch"]["inputs"],
            "target_ref model_filter image_ref image_tag image_digest skip_wheel_build wheel_artifact_run_id hardware_filter".split(),
        )

    def test_nightly_test_manual_dispatch_uses_shared_planner(self):
        nightly = self.workflows["nightly"]
        form = nightly["on"]["workflow_dispatch"]["inputs"]
        dispatch = self.dispatch["on"]["workflow_dispatch"]["inputs"]
        contract = self.dispatch["on"]["workflow_call"]
        manual = nightly["jobs"]["manual"]
        self.assertEqual(manual["uses"], "./.github/workflows/nightly-dispatch-ppu.yml")
        self.assertEqual(form["image_ref"], dispatch["image_ref"])
        self.assertEqual(form["target_ref"]["default"], "release/v1.0.0")
        self.assertEqual(
            {key: spec["type"] for key, spec in form.items()},
            {key: spec["type"] for key, spec in contract["inputs"].items()},
        )
        self.assertEqual(
            manual["with"], {key: f"${{{{ inputs.{key} }}}}" for key in form}
        )
        self.assertEqual(manual["secrets"], recipe_secrets("PPU_CI_K8S_RUNTIME_DIGEST"))
        self.assertLessEqual(manual["secrets"].keys(), contract["secrets"].keys())
        for name in BRANCHES:
            job = self.dispatch["jobs"][name]
            self.assertLessEqual(job["secrets"].keys(), contract["secrets"].keys())
            for run_id in ("", "1234567"):
                scope = self.nightly_scope(event="workflow_dispatch")
                scope["inputs"].update(
                    skip_wheel_build=True, wheel_artifact_run_id=run_id
                )
                fields = self.evaluate_workflow(
                    {
                        key: job["with"][key]
                        for key in ("skip_wheel_build", "wheel_artifact_run_id")
                    },
                    scope,
                )
                self.assertEqual(
                    fields, {"skip_wheel_build": True, "wheel_artifact_run_id": run_id}
                )

    def test_nightly_test_manual_dispatch_is_isolated_from_pr_approval(self):
        jobs = self.workflows["nightly"]["jobs"]
        conditions = {
            name: jobs[name]["if"] for name in ("manual", "require-target-branch")
        }
        for event, branch, repo, expected, rejected in (
            ("workflow_dispatch", "sail_ci_cd", "t-head/sglang-for-sail", True, False),
            ("workflow_dispatch", "feature", "t-head/sglang-for-sail", False, True),
            ("workflow_dispatch", "sail_ci_cd", "contributor/fork", False, False),
            (
                "pull_request_target",
                "sail_ci_cd",
                "t-head/sglang-for-sail",
                False,
                False,
            ),
        ):
            with self.subTest(event=event, branch=branch, repo=repo):
                scope = self.nightly_scope(event=event, branch=branch, repository=repo)
                result = self.evaluate_workflow(conditions, scope)
                self.assertEqual(
                    result, {"manual": expected, "require-target-branch": rejected}
                )

    def run_nightly_plan(self, scope):
        job = self.dispatch["jobs"]["plan"]
        planner = next(s for s in job["steps"] if s.get("id") == "refs")
        outputs = run_node(
            r"""
const {script, env, eventName, root} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const localRequire = require('node:module').createRequire(root + '/package.json');
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const plan = new AsyncFunction('context', 'core', 'require', 'process', script);
const outputs = {};
plan({eventName}, {setOutput: (k, v) => { outputs[k] = v; }}, localRequire, {env})
  .then(() => console.log(JSON.stringify(outputs)))
  .catch(error => { console.error(error.message); process.exitCode = 1; });
""",
            script=planner["with"]["script"],
            env=self.evaluate_workflow(planner["env"], scope),
            eventName=scope["github"]["event_name"],
            root=str(ROOT),
        )
        scope["steps"] = {"refs": {"outputs": outputs}}
        return self.evaluate_workflow(job["outputs"], scope)

    def test_nightly_image_policy_comes_from_trusted_settings(self):
        scope = self.nightly_scope(event="workflow_dispatch")
        repo = "ghcr.io/example/runtime"
        scope["inputs"]["image_ref"] = f"{repo}:nightly"
        for default, allowlist in (
            ("", "   "),
            ("registry.example/team/runtime:v1", ""),
            (f"{repo}:v1", "ghcr.io/unrelated/"),
        ):
            with self.subTest(default=default, allowlist=allowlist):
                scope["secrets"] = {
                    "PPU_CI_K8S_RUNTIME_DIGEST": default,
                    "PPU_CI_RECIPE_IMAGE_REPO": repo,
                    "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": allowlist,
                }
                with self.assertRaises(subprocess.CalledProcessError) as exc:
                    self.run_nightly_plan(scope)
                self.assertIn("allowlist", exc.exception.stderr)
                self.assertNotIn(repo, exc.exception.stderr)

    def test_nightly_image_dispatch_uses_existing_release_interfaces(self):
        image = self.dispatch["on"]["workflow_dispatch"]["inputs"]["image_ref"]
        self.assertEqual(image["default"], "")
        self.assertEqual(image["type"], "string")
        jobs = self.dispatch["jobs"]
        planner = next(s for s in jobs["plan"]["steps"] if s.get("id") == "refs")
        for expression in planner["env"].values():
            self.assertNotIn("secrets.PPU_CI_RECIPE_IMAGE_REPO", expression)
        for key in ("image_ref", "image_tag", "image_digest"):
            self.assertEqual(planner["env"][key.upper()], f"${{{{ inputs.{key} }}}}")
        self.assertEqual(
            jobs["plan"]["outputs"]["image"], "${{ steps.refs.outputs.image }}"
        )
        self.assertNotIn("image_ref", jobs["performance"]["with"])
        self.assertEqual(
            jobs["performance"]["secrets"]["PPU_CI_RECIPE_IMAGE_REPO"],
            "${{ secrets.PPU_CI_RECIPE_IMAGE_REPO }}",
        )

        repo = "ghcr.io/example/runtime"
        digest = "sha256:" + "a" * 64
        original = "registry.example/team/default"
        expressions = {}
        for name in BRANCHES:
            job = jobs[name]
            self.assertNotIn("image_ref", job["with"])
            for key in (
                "PPU_CI_K8S_RUNTIME_DIGEST",
                "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
            ):
                self.assertEqual(job["secrets"][key], f"${{{{ secrets.{key} }}}}")
            expressions[f"{name}-repo"] = job["secrets"]["PPU_CI_RECIPE_IMAGE_REPO"]
            expressions[f"{name}-tag"] = job["with"]["image_tag"]
            expressions[f"{name}-digest"] = job["with"]["image_digest"]

        scope = self.nightly_scope(cron="0 16 * * *")
        scope["vars"].update(
            PPU_NIGHTLY_IMAGE_TAG_V0523="nightly-0523",
            PPU_NIGHTLY_IMAGE_TAG_V100="nightly-100",
            PPU_NIGHTLY_IMAGE_TAG_V101="nightly-101",
        )
        for event, override, tag, pin, configured, allowed, runtime in (
            ("workflow_dispatch", repo, "nightly", "", "", repo, ""),
            ("workflow_dispatch", repo, "nightly", "", "", f"{original},\n{repo}", ""),
            ("workflow_dispatch", repo, "", digest, "", f" {repo}\r\n", ""),
            ("workflow_dispatch", repo, "", digest, "", "  ghcr.io/example/  ", ""),
            (
                "workflow_dispatch",
                repo,
                "nightly",
                "",
                f" {repo}\n",
                f"{original},{repo}",
                "",
            ),
            ("workflow_dispatch", repo, "nightly", "", "", "", f"\t{repo}  "),
            ("workflow_dispatch", repo, "", digest, original, "ghcr.io/example/", ""),
            ("workflow_dispatch", repo, "nightly", "", repo, f"{original},{repo}", ""),
            ("workflow_dispatch", repo, "", digest, original, f"{original},{repo}", ""),
            ("workflow_dispatch", repo, "nightly", "", "", "", repo),
            ("workflow_dispatch", repo, "nightly", "", original, "", f"{repo}:stable"),
            ("workflow_dispatch", "", "legacy", digest, original, "", ""),
            ("workflow_dispatch", "", "", "", "", "", ""),
            ("schedule", "", "", "", original, "", ""),
        ):
            with self.subTest(
                event=event, repo=override, allowed=allowed, configured=configured
            ):
                scope["github"]["event_name"] = event
                scope["secrets"] = {
                    "PPU_CI_K8S_RUNTIME_DIGEST": runtime,
                    "PPU_CI_RECIPE_IMAGE_REPO": configured,
                    "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": allowed,
                }
                if override:
                    scope["inputs"] = {
                        "image_ref": f"{override}@{pin}" if pin else f"{override}:{tag}"
                    }
                else:
                    scope["inputs"] = {"image_tag": tag, "image_digest": pin}
                outputs = self.run_nightly_plan(scope)
                for secret in filter(None, scope["secrets"].values()):
                    self.assertNotIn(secret, outputs["image"])
                    # The Actions runner also registers trimmed nonempty lines.
                    for line in secret.splitlines():
                        if line.strip():
                            self.assertNotIn(line.strip(), outputs["image"])
                scope["needs"]["plan"] = {"outputs": outputs}
                values = self.evaluate_workflow(expressions, scope)
                for name, scheduled in (
                    ("release-v0523", "nightly-0523"),
                    ("release-v100", "nightly-100"),
                    ("sail-v101", "nightly-101"),
                ):
                    self.assertEqual(values[f"{name}-repo"], override or configured)
                    self.assertEqual(
                        values[f"{name}-tag"], scheduled if event == "schedule" else tag
                    )
                    self.assertEqual(values[f"{name}-digest"], pin)

        # GitHub can omit a job output that it suspects contains a secret.
        scope["needs"]["plan"]["outputs"] = {"image": ""}
        for name in BRANCHES:
            with self.assertRaises(subprocess.CalledProcessError):
                self.evaluate_workflow({"repo": expressions[f"{name}-repo"]}, scope)

    def test_branch_delete_delegates_to_same_commit_cleanup(self):
        path = ROOT / ".github/workflows/ppu-deepgemm-delete.yml"
        workflow = yaml.load(path.read_text(), Loader=WorkflowLoader)
        self.assertEqual(workflow_event_names(workflow), {"delete"})
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        cleanup = workflow["jobs"]["cleanup"]
        self.assertIn("github.event.ref_type == 'branch'", cleanup["if"])
        self.assertEqual(
            cleanup["uses"],
            "./.github/workflows/ppu-deepgemm-cleanup.yml",
        )
        self.assertNotIn("secrets", cleanup)
        workflow = yaml.load(
            (ROOT / cleanup["uses"]).read_text(), Loader=WorkflowLoader
        )
        self.assertEqual(workflow_event_names(workflow), {"workflow_call"})
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        steps = workflow["jobs"]["cleanup"]["steps"]
        self.assertEqual(steps[0]["with"]["ref"], "${{ github.sha }}")
        self.assertEqual(steps[1]["with"]["repository"], "t-head/ci-infra")
        self.assertEqual(
            steps[-1]["run"],
            "python3 -I -B scripts/ci/ppu/deepgemm/cleanup_deepgemm_branch.py",
        )

    def test_cleanup_resolves_scratch_and_removes_only_deleted_branch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            stage_script = root / ".ppu-infra/cluster-run/scripts/stage-source.sh"
            stage_script.parent.mkdir(parents=True)
            stage_script.write_text(
                f'STAGE_TARBALL="{root}/staging/${{GITHUB_RUN_ID}}-bundle.tar.gz"\n'
            )
            config = root / "staging" / branch_cleanup.CONFIG_NAME
            scratch = config / "output/retained"
            scratch.mkdir(parents=True, mode=0o700)
            config.chmod(0o700)
            archive = root / "evidence"
            payload = json.dumps(
                {"settings": {"PPU_CI_PRIVATE_RESULTS_ROOT": str(archive)}}
            ).encode()
            digest = hashlib.sha256(payload).hexdigest()
            (config / f"config.{digest}.json").write_bytes(payload)
            (config / f"config.{digest}.json").chmod(0o600)

            scope = hashlib.sha256(b"refs/heads/topic/deleted").hexdigest()
            cache = scratch / ".deepgemm-seeds-v2"
            deleted = cache / "dispatch" / scope
            other_scope = hashlib.sha256(b"refs/heads/topic/other").hexdigest()
            other = cache / "dispatch" / other_scope
            protected = cache / "protected"
            archived_copy = archive / ".deepgemm-seeds-v2/dispatch" / scope
            for path in (deleted, other, protected, archived_copy):
                (path / "image/board/4/model").mkdir(parents=True)

            event = root / "delete.json"
            event.write_text(json.dumps({"ref_type": "branch", "ref": "topic/deleted"}))
            env = {
                "GITHUB_EVENT_NAME": "delete",
                "GITHUB_EVENT_PATH": str(event),
                "GITHUB_WORKSPACE": str(root),
                "PPU_CI_K8S_CONFIG_SHA256": digest,
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
            }
            with (
                patch.dict(os.environ, env),
                patch.object(
                    branch_cleanup.subprocess,
                    "check_output",
                    return_value=branch_cleanup.BACKEND_SHA.encode(),
                ),
                patch.object(
                    branch_dispatch, "branch_head", return_value="live"
                ) as head,
            ):
                branch_cleanup.main()
                self.assertTrue(deleted.is_dir())
                head.assert_called_once_with("refs/heads/topic/deleted")
                head.return_value = None
                branch_cleanup.main()
                branch_cleanup.main()

            self.assertFalse(deleted.exists())
            for path in (other, protected, archived_copy):
                self.assertTrue(path.is_dir())

    def test_live_workflow_events_and_delegation(self):
        self.assert_events(
            {name: workflow["on"] for name, workflow in self.workflows.items()}
        )
        approval_workflow = yaml.load(
            (ROOT / ".github/workflows/ppu-approval.yml").read_text(),
            Loader=WorkflowLoader,
        )
        self.assertIn(
            "target_branch", approval_workflow["on"]["workflow_call"]["outputs"]
        )
        self.assertIn("target_branch", approval_workflow["jobs"]["approval"]["outputs"])
        self.assertIn("reason", approval_workflow["on"]["workflow_call"]["outputs"])
        self.assertIn("reason", approval_workflow["jobs"]["approval"]["outputs"])
        self.assertEqual(
            approval_workflow["on"]["workflow_call"]["outputs"]["push_id"]["value"],
            "${{ jobs.approval.outputs.push_id }}",
        )
        self.assertEqual(
            approval_workflow["jobs"]["approval"]["outputs"]["push_id"],
            "${{ steps.policy.outputs.push_id }}",
        )
        for name, workflow in self.workflows.items():
            jobs = workflow["jobs"]
            self.assertEqual(
                jobs["pr-gate"]["uses"], "./.github/workflows/ppu-approval.yml"
            )
            for job, branch in BRANCHES.items():
                self.assertEqual(
                    jobs[job]["uses"],
                    f"t-head/sglang-for-sail/.github/workflows/{name}-test-ppu.yml@{branch}",
                )
                job_if = jobs[job]["if"]
                self.assertIn(
                    f"needs.pr-gate.outputs.target_branch == '{branch}'", job_if
                )
                self.assertNotIn("github.base_ref", job_if)
        self.assertIn("pr-test-ppu-finish", self.workflows["pr"]["jobs"])
        jobs = self.workflows["pr"]["jobs"]
        selection = jobs["plan-model-sanity"]["outputs"]
        self.assertEqual(selection["push_id"], "${{ needs.pr-gate.outputs.push_id }}")
        self.assertEqual(selection["attempt"], "${{ github.run_attempt }}")
        notice = jobs["notify-multinode"]
        self.assertEqual(notice["needs"], ["pr-gate", "plan-model-sanity"])
        self.assertEqual(str(notice["continue-on-error"]).lower(), "true")
        self.assertEqual(notice["permissions"]["pull-requests"], "write")
        self.assertEqual(
            jobs["plan-model-sanity"]["permissions"]["pull-requests"], "read"
        )
        self.assertEqual(notice["steps"][0]["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertNotIn("notify-multinode", jobs["release-v100"]["needs"])
        self.assertNotIn("run-ci-ppu-multinode", str(jobs["plan-model-sanity"]))
        self.assertEqual(
            self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["needs"],
            [
                "pr-gate",
                "copilot-review-gate",
                "plan-performance",
                "plan-model-sanity",
                "release-v0523",
                "release-v100",
                "sail-v101",
            ],
        )
        for name, workflow in self.workflows.items():
            conc = workflow["concurrency"]["group"]
            gate_if = workflow["jobs"]["pr-gate"]["if"]
            self.assertNotIn('"run-ci"', conc)
            self.assertNotIn('"run-ci"', gate_if)
        nightly_jobs = self.workflows["nightly"]["jobs"]
        self.assertEqual(
            nightly_jobs["pr-gate-multinode"]["uses"],
            "./.github/workflows/ppu-approval.yml",
        )
        self.assertEqual(
            nightly_jobs["pr-gate-multinode"]["with"]["label"],
            "run-ci-ppu-multinode",
        )
        self.assertIn("multinode-", self.workflows["nightly"]["concurrency"]["group"])
        self.assertIn("run-ci-ppu-nightly", nightly_jobs["release-v0523"]["if"])
        self.assertEqual(
            nightly_jobs["release-v100"]["needs"],
            ["pr-gate", "pr-gate-multinode"],
        )
        self.assertIn(
            "needs.pr-gate-multinode.outputs.sha == needs.pr-gate.outputs.sha",
            nightly_jobs["release-v100"]["if"],
        )
        finish_steps = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["steps"]
        result_step = next(
            step
            for step in finish_steps
            if step.get("name") == "Require lane results for the approved PR head"
        )
        self.assertEqual(
            result_step["env"]["PPU_RUN_ATTEMPT"], "${{ github.run_attempt }}"
        )
        self.assertGreaterEqual(int(result_step["with"]["retries"]), 1)
        docs = next(step for step in finish_steps if step.get("id") == "docs")
        self.assertIn("canSkipPpu", docs["with"]["script"])
        skip = next(
            step for step in finish_steps if step.get("name", "").startswith("SKIP")
        )
        self.assertEqual(skip["if"], "steps.docs.outputs.result == 'true'")
        self.assertIn("GITHUB_STEP_SUMMARY", skip["run"])
        tiers = json.loads((ROOT / "scripts/ci/opt_in_ci_tiers.json").read_text())
        self.assertEqual(
            tiers["ppu-extra"],
            {
                "label": "run-ci-ppu-extra",
                "workflows": [".github/workflows/pr-test-ppu-extra.yml"],
            },
        )

    def test_pr_runtime_secrets_by_target_branch(self):
        runtime_secrets = {
            "release-v0523": "PPU_CI_K8S_RUNTIME_DIGEST",
            "release-v100": "PPU_CI_K8S_RUNTIME_DIGEST_V100",
            "sail-v101": "PPU_CI_K8S_RUNTIME_DIGEST_V101",
        }
        for name, workflow in self.workflows.items():
            for job in BRANCHES:
                with self.subTest(workflow=name, job=job):
                    self.assertEqual(
                        workflow["jobs"][job]["secrets"],
                        recipe_secrets(runtime_secrets[job]),
                    )

    def routing(
        self,
        label="run-ci-ppu",
        action="labeled",
        branch="release/v1.0.0",
        event="pull_request_target",
        approved="true",
        gate=None,
        cancellation="skipped",
        attempt=1,
        run_id=10,
        pr_number=589,
        head_sha="a" * 40,
        state="open",
        merged=False,
        plan="success",
        has_cases="true",
        selection="success",
        selection_sha="a" * 40,
        selection_matrix="[]",
        push_id="101",
        selection_push="101",
        review="success",
        fork=False,
        draft=False,
        stacked=False,
        retarget=False,
        **inputs,
    ):
        workflow = self.workflows["pr"]
        jobs = workflow["jobs"]
        expressions = {
            "run_name": workflow["run-name"],
            "group": workflow["concurrency"]["group"],
            "cancel": jobs["cancel-stale-ppu-runs"]["if"],
            "gate": jobs["pr-gate"]["if"],
            "review": jobs["copilot-review-gate"]["if"],
            "review_name": jobs["copilot-review-gate"]["name"],
            "fork_request": jobs["request-fork-review"]["if"],
            "label": jobs["pr-gate"]["with"]["label"],
            "plan": jobs["plan-performance"]["if"],
            "selection": jobs["plan-model-sanity"]["if"],
            "matrix": jobs["release-v100"]["with"]["pr_model_matrix"],
            "v100": jobs["release-v100"]["if"],
            "v101": jobs["sail-v101"]["if"],
            "sha": jobs["release-v100"]["with"]["ref"],
            "lane": jobs["release-v100"]["with"]["ppu_lane"],
            "finish": jobs["pr-test-ppu-finish"]["name"],
            "finish_lane": jobs["pr-test-ppu-finish"]["env"]["PPU_LANE"],
            "docs_if": next(
                step["if"]
                for step in jobs["pr-test-ppu-finish"]["steps"]
                if step.get("id") == "docs"
            ),
            "v0523": jobs["release-v0523"]["if"],
            "finish_if": jobs["pr-test-ppu-finish"]["if"],
        }
        scope = {
            "inputs": {
                "legacy_call": False,
                "run_legacy_sanity": False,
                "run_model_sanity": False,
                "ref": "",
                **inputs,
            },
            "github": {
                "event_name": event,
                "repository": "org/repo",
                "run_id": run_id,
                "run_attempt": attempt,
                "ref": "refs/heads/sail_ci_cd",
                "event": {
                    "action": action,
                    "changes": {"base": {"ref": {"from": "main"}}} if retarget else {},
                    "label": {"name": label},
                    "pull_request": {
                        "number": pr_number,
                        "state": state,
                        "merged": merged,
                        "draft": draft,
                        "base": {"ref": "topic" if stacked else branch},
                        "stack": {"base": {"ref": branch if stacked else ""}},
                        "head": {
                            "repo": {"full_name": "fork/repo" if fork else "org/repo"},
                            "sha": head_sha,
                        },
                        "labels": [
                            {"name": "run-ci-ppu"},
                            {"name": "run-ci-ppu-e2e-perf"},
                        ],
                    },
                },
            },
            "needs": {
                "cancel-stale-ppu-runs": {"result": cancellation},
                "pr-gate": {
                    "result": gate,
                    "outputs": {
                        "approved": approved,
                        "sha": head_sha,
                        "push_id": push_id,
                        "target_branch": branch,
                    },
                },
                "copilot-review-gate": {"result": review, "outputs": {}},
                "plan-model-sanity": {
                    "result": selection,
                    "outputs": {
                        "source": selection_sha,
                        "matrix": selection_matrix,
                        "push_id": selection_push,
                    },
                },
                "plan-performance": {
                    "result": plan,
                    "outputs": {"has_cases": has_cases},
                },
            },
        }
        metadata = next(
            step
            for step in jobs["copilot-review-gate"]["steps"]
            if step.get("id") == "metadata_approval"
        )
        return self.evaluate_workflow(expressions, scope, metadata=metadata)

    @staticmethod
    def evaluate_workflow(expressions, scope, *, metadata=None):
        return run_node(
            r"""
const vm = require('node:vm');
const {expressions, scope, metadata, root} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const context = vm.createContext(Object.assign(scope, {
  fromJSON: JSON.parse, always: () => true, cancelled: () => false,
  join: (values, separator) => values.join(separator),
  contains: (values, value) => values.includes(value),
  format: (pattern, ...args) => pattern.replace(/\{(\d+)\}/g, (_, i) => args[i]),
}));
function evaluate(text) {
  return vm.runInContext(text.replace(/'(?:[^']|'')*'|\.([A-Za-z_]\w*-[\w-]+)/g,
    (match, key) => key ? `[${JSON.stringify(key)}]` : match), context, {timeout: 1000});
}
function resolve(text) {
  const exact = text.match(/^\s*\$\{\{([\s\S]*?)\}\}\s*$/);
  if (exact) return evaluate(exact[1]);
  return text.includes('${{') ? text.replace(/\$\{\{([\s\S]*?)\}\}/g,
    (_, expression) => evaluate(expression)) : evaluate(text);
}
const gate = scope.needs['pr-gate'];
if (gate?.result === null) gate.result = resolve(expressions.gate) ? 'success' : 'skipped';
if (expressions.plan && !resolve(expressions.plan)) {
  scope.needs['plan-performance'] = {result: 'skipped', outputs: {}};
}
if (expressions.selection && !resolve(expressions.selection)) {
  scope.needs['plan-model-sanity'] = {result: 'skipped', outputs: {}};
}
if (expressions.finish_lane) scope.env = {PPU_LANE: resolve(expressions.finish_lane)};
(async () => {
  if (metadata && resolve(expressions.review) && resolve(metadata.if)) {
    const localRequire = require('node:module').createRequire(root + '/package.json');
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    const capture = new AsyncFunction('require', 'core', 'github', 'context', metadata.with.script);
    const payload = structuredClone(scope.github.event);
    if (!payload.pull_request.stack.base.ref) delete payload.pull_request.stack;
    // Run the dispatcher's routing logic without making any approval API calls.
    localRequire('./scripts/ci/ppu/ppu_review_recovery.cjs').snapshotMetadataApproval = async () => null;
    const outputs = scope.needs['copilot-review-gate'].outputs;
    const core = {setOutput(key, value) { outputs[key] = String(value); }};
    await capture(localRequire, core, {}, {eventName: scope.github.event_name, payload});
  }
  console.log(JSON.stringify(Object.fromEntries(
    Object.entries(expressions).map(([name, text]) => [name, resolve(text)]))));
})();
""",
            expressions=expressions,
            scope=scope,
            metadata=metadata,
            root=str(ROOT),
        )

    @staticmethod
    def nightly_scope(
        cron="0 18 * * *",
        *,
        event="schedule",
        target="release/v1.0.0",
        disabled="",
        repository="t-head/sglang-for-sail",
        branch="sail_ci_cd",
        job_result="skipped",
        evidence="",
    ):
        return {
            "github": {
                "repository": repository,
                "ref": f"refs/heads/{branch}",
                "ref_name": branch,
                "event_name": event,
                "event": {"schedule": cron},
            },
            "inputs": {"hardware_filter": ""},
            "vars": {
                "PPU_NIGHTLY_TARGET_REF": target,
                "PPU_NIGHTLY_SCHEDULE_DISABLED": disabled,
            },
            "needs": {
                "performance": {
                    "result": job_result,
                    "outputs": {"sanity-result": evidence},
                },
            },
        }

    def test_nightly_performance_schedule_isolated_from_sanity(self):
        workflow = self.dispatch
        self.assertEqual(
            [item["cron"] for item in workflow["on"]["schedule"]],
            ["0 16 * * *", "5 16 * * *", "0 18 * * *"],
        )
        jobs = workflow["jobs"]
        performance = jobs["performance"]
        self.assertEqual(performance["uses"], jobs["release-v100"]["uses"])
        self.assertEqual(performance["with"]["tier"], "e2e_perf")
        self.assertNotIn("model_filter", performance["with"])
        self.assertNotIn("hardware_filter", performance["with"])
        self.assertEqual(workflow["concurrency"]["queue"], "max")
        expressions = {
            "group": workflow["concurrency"]["group"],
            "sanity": jobs["plan"]["if"],
            "performance": performance["if"],
            "finish": jobs["performance-finish"]["if"],
            "target": performance["with"]["target_ref"],
        }
        for cron, event, group, sanity, perf in (
            ("0 16 * * *", "schedule", "nightly-dispatch-m890", True, False),
            ("5 16 * * *", "schedule", "nightly-dispatch-810e", True, False),
            ("0 18 * * *", "schedule", "nightly-pd-perf", False, True),
            ("", "workflow_dispatch", "nightly-dispatch-m890", True, False),
        ):
            with self.subTest(cron=cron, event=event):
                target = "release/v1.0.1"
                values = self.evaluate_workflow(
                    expressions, self.nightly_scope(cron, event=event, target=target)
                )
                self.assertEqual(values["group"], f"sglang-ppu-{group}")
                self.assertEqual(values["target"], target)
                self.assertEqual(values["sanity"], sanity)
                self.assertEqual(values["performance"], perf)
                self.assertEqual(values["finish"], perf)
        for override in (
            {"disabled": "true"},
            {"repository": "contributor/fork"},
            {"branch": "release/v1.0.0"},
        ):
            with self.subTest(**override):
                values = self.evaluate_workflow(
                    expressions, self.nightly_scope(**override)
                )
                self.assertFalse(values["performance"])
                self.assertFalse(values["finish"])

    def test_nightly_v101_requires_caller_verification_before_passing_secrets(self):
        jobs = self.dispatch["jobs"]
        guard = jobs["verify-sail-v101"]
        self.assertEqual(guard["permissions"], {"contents": "read"})
        self.assertNotIn("secrets", str(guard))
        self.assertEqual(guard["needs"], ["plan", "release-v0523", "release-v100"])
        self.assertEqual(guard["outputs"]["sha"], "${{ steps.verify.outputs.result }}")
        self.assertEqual(guard["steps"][0]["with"]["result-encoding"], "string")
        self.assertEqual(jobs["sail-v101"]["needs"], ["plan", "verify-sail-v101"])
        self.assertEqual(jobs["performance-v101"]["needs"], "verify-sail-v101")
        expressions = {
            "verify": guard["if"],
            "target": guard["steps"][0]["env"]["TARGET"],
            "sanity": jobs["sail-v101"]["if"],
            "perf": jobs["performance-v101"]["if"],
        }
        for name in ("sail-v101", "performance-v101"):
            self.assertEqual(
                jobs[name]["with"]["target_ref"],
                "${{ needs.verify-sail-v101.outputs.sha }}",
            )
        branch, sha = "sail/v1.0.1", "a" * 40
        for event, cron, selected, perf in (
            ("workflow_dispatch", "", branch, False),
            ("workflow_dispatch", "", sha, False),
            ("schedule", "0 16 * * *", branch, False),
            ("schedule", "5 16 * * *", branch, False),
            ("schedule", "0 18 * * *", "", True),
        ):
            scope = self.nightly_scope(cron, event=event, target=branch if perf else "")
            scope["needs"]["plan"] = {
                "result": "skipped" if perf else "success",
                "outputs": {"v101": selected},
            }
            for status, verified in (
                ("failure", sha),
                ("skipped", ""),
                ("cancelled", ""),
                ("success", ""),
                ("success", sha),
            ):
                with self.subTest(
                    event=event, cron=cron, selected=selected, status=status
                ):
                    scope["needs"]["verify-sail-v101"] = {
                        "result": status,
                        "outputs": {"sha": verified},
                    }
                    result = self.evaluate_workflow(expressions, scope)
                    self.assertTrue(result["verify"])
                    self.assertEqual(result["target"], selected or branch)
                    accepted = status == "success" and verified == sha
                    self.assertEqual(result["sanity"], accepted and not perf)
                    self.assertEqual(result["perf"], accepted and perf)
        for options in (
            {"target": "release/v1.0.0"},
            {"target": branch, "disabled": "true"},
            {"target": branch, "repository": "other/fork"},
            {"target": branch, "branch": "other"},
            {"target": branch, "event": "workflow_dispatch"},
        ):
            scope = self.nightly_scope(**options)
            scope["needs"]["plan"] = {"result": "skipped", "outputs": {"v101": ""}}
            self.assertFalse(
                self.evaluate_workflow({"verify": guard["if"]}, scope)["verify"]
            )

    def test_nightly_performance_requires_target_and_successful_evidence(self):
        jobs = self.dispatch["jobs"]
        finish = jobs["performance-finish"]
        self.assertEqual(finish["needs"], ["performance", "performance-v101"])
        step = finish["steps"][0]
        expressions = {
            "performance": jobs["performance"]["if"],
            "finish": finish["if"],
            **step["env"],
        }
        for target, result, evidence in (
            ("", "skipped", ""),
            ("release/v1.0.0", "skipped", ""),
            ("release/v1.0.0", "failure", "success"),
            ("release/v1.0.0", "cancelled", ""),
            ("release/v1.0.0", "success", ""),
            ("release/v1.0.0", "success", "failure"),
            ("release/v1.0.0", "success", "success"),
        ):
            with self.subTest(target=target, result=result, evidence=evidence):
                values = self.evaluate_workflow(
                    expressions,
                    self.nightly_scope(
                        target=target, job_result=result, evidence=evidence
                    ),
                )
                self.assertEqual(values["performance"], bool(target))
                self.assertTrue(values["finish"])
                checked = subprocess.run(
                    ["bash", "-e", "-c", step["run"]],
                    env={
                        "PATH": os.environ["PATH"],
                        **{key: values[key] for key in step["env"]},
                    },
                    text=True,
                    capture_output=True,
                )
                self.assertEqual(
                    checked.returncode == 0,
                    bool(target) and result == evidence == "success",
                )
                if not target:
                    self.assertIn(
                        "PPU_NIGHTLY_TARGET_REF repository variable", checked.stdout
                    )

    def cancel_runs(
        self,
        runs,
        groups,
        errors=None,
        completed=None,
        *,
        action="converted_to_draft",
        live_sha="a" * 40,
    ):
        job = self.workflows["pr"]["jobs"]["cancel-stale-ppu-runs"]
        return run_node(
            r"""
const {script, runs, groups, errors, completed, action, liveSha} =
  JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const calls = {groups: [], cancelled: [], reads: []};
const context = {repo: {owner: 't-head', repo: 'sglang-for-sail'}, runId: 100,
  payload: {action, pull_request: {number: 589, head: {sha: 'a'.repeat(40)}}}};
const github = {
  request: async (route, params) => {
    if (route !== 'GET /repos/{owner}/{repo}/actions/concurrency_groups/{concurrency_group_name}' ||
        params.headers['X-GitHub-Api-Version'] !== '2026-03-10' ||
        params.owner !== context.repo.owner || params.repo !== context.repo.repo) {
      throw new Error('Unexpected concurrency group request');
    }
    const name = params.concurrency_group_name;
    calls.groups.push(name);
    if (errors[name]) throw Object.assign(new Error('Group request failed'), {status: errors[name]});
    if (!(name in groups)) throw Object.assign(new Error('Inactive group'), {status: 404});
    return {data: {group_name: name, group_members: groups[name]}};
  },
  rest: {pulls: {get: async () => ({data: {head: {sha: liveSha}}})}, actions: {
    getWorkflowRun: async ({run_id}) => {
      calls.reads.push(run_id);
      if (completed.includes(run_id) && calls.cancelled.includes(run_id)) {
        return {data: {...runs[run_id], status: 'completed'}};
      }
      return {data: runs[run_id]};
    },
    cancelWorkflowRun: async ({run_id}) => {
      calls.cancelled.push(run_id);
      if (errors[run_id]) throw Object.assign(new Error('Cancellation failed'), {status: errors[run_id]});
    },
  }},
};
const AsyncFunction = Object.getPrototypeOf(async function() {}).constructor;
(async () => {
  try {
    await new AsyncFunction('github', 'context', script)(github, context);
    process.stdout.write(JSON.stringify({ok: true, calls}));
  } catch (error) {
    process.stdout.write(JSON.stringify({ok: false, error: error.message, calls}));
  }
})();
""",
            script=job["steps"][0]["with"]["script"],
            runs={
                run_id: {
                    "id": run_id,
                    "run_number": run_id,
                    "workflow_id": 7,
                    "event": "pull_request_target",
                    "status": "in_progress",
                    **fields,
                }
                for run_id, fields in {100: {"run_number": 10}, **runs}.items()
            },
            groups=groups,
            errors=errors or {},
            completed=completed or [],
            action=action,
            liveSha=live_sha,
        )

    def test_label_events_keep_independent_lanes(self):
        for label, lane, finish in (
            ("run-ci-ppu", "fast_sanity", "pr-test-ppu-finish"),
            ("run-ci-ppu-e2e-perf", "e2e-perf", "pr-test-ppu-e2e-perf-finish"),
        ):
            for action, approved in (("labeled", "true"), ("unlabeled", "false")):
                with self.subTest(label=label, action=action):
                    route = self.routing(label, action=action, approved=approved)
                    self.assertEqual(route["group"], f"pr-test-ppu-dispatch-{lane}-589")
                    self.assertEqual(route["finish"], finish)
                    self.assertEqual(route["cancel"], lane == "fast_sanity")
                    self.assertTrue(route["gate"])
                    self.assertTrue(route["finish_if"])
                    self.assertEqual(route["v100"], action == "labeled")
                    self.assertFalse(route["v0523"])
                    self.assertEqual(route["label"], label)
                    self.assertEqual(route["sha"], "a" * 40)
                    self.assertEqual(route["lane"], lane)
                    self.assertEqual(route["finish_lane"], lane)
                    title = "PPU CI" if lane == "fast_sanity" else "PPU Performance"
                    self.assertEqual(route["run_name"], f"{title} for PR #589")
        self.assertEqual(
            self.workflows["pr"]["concurrency"]["cancel-in-progress"], "true"
        )

    def test_synchronize_retains_required_fast_sanity_checks(self):
        for branch in BRANCHES.values():
            for result in ("success", "failure", "cancelled"):
                with self.subTest(branch=branch, cleanup=result):
                    route = self.routing(
                        action="synchronize",
                        branch=branch,
                        approved="false",
                        cancellation=result,
                    )
                    self.assertTrue(route["cancel"])
                    self.assertTrue(route["gate"])
                    self.assertFalse(route["v100"])
                    self.assertFalse(route["v0523"])
                    self.assertTrue(route["finish_if"])
                    self.assertTrue(route["docs_if"])
                    self.assertEqual(route["finish"], "pr-test-ppu-finish")

    def test_approve_ci_rerun_of_synchronize_delegates_in_fast_sanity_group(self):
        route = self.routing(action="synchronize", cancellation="failure", attempt=2)
        self.assertEqual(route["run_name"], "PPU CI for PR #589")
        self.assertTrue(route["gate"])
        self.assertTrue(route["v100"])
        self.assertTrue(route["finish_if"])
        self.assertEqual(route["sha"], "a" * 40)
        self.assertEqual(route["label"], "run-ci-ppu")
        self.assertEqual(route["lane"], "fast_sanity")
        self.assertEqual(route["finish"], "pr-test-ppu-finish")
        self.assertEqual(route["group"], "pr-test-ppu-dispatch-fast_sanity-589")

    def test_draft_cleanup_never_delegates(self):
        for branch in BRANCHES.values():
            with self.subTest(branch=branch):
                route = self.routing(action="converted_to_draft", branch=branch)
                self.assertEqual(route["run_name"], "PPU cleanup for PR #589")
                self.assertTrue(route["cancel"])
                for job in ("gate", "v100", "v0523", "finish_if"):
                    self.assertFalse(route[job], job)
                self.assertEqual(route["finish"], "ignored-ppu-dispatch-finish")
                self.assertEqual(
                    route["group"], "pr-test-ppu-dispatch-lifecycle-10-589"
                )

    def test_cleanup_preserves_newer_runs_in_targeted_lanes(self):
        runs = {i: {} for i in (1, 2, 101, 102)}
        groups = {
            f"pr-test-ppu-dispatch-{lane}-589": [{"run_id": i}, {"run_id": i + 100}]
            for i, lane in enumerate(("fast_sanity", "e2e-perf"), start=1)
        }
        for action, cancelled in (("synchronize", [2]), ("converted_to_draft", [1, 2])):
            with self.subTest(action=action):
                result = self.cancel_runs(runs, groups, action=action)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["calls"]["cancelled"], cancelled)
                self.assertEqual(
                    101 in result["calls"]["reads"], action == "converted_to_draft"
                )
                self.assertIn(102, result["calls"]["reads"])

    def test_fast_sanity_label_cleans_only_older_performance_on_other_heads(self):
        runs = {
            i: {"run_number": number, "head_sha": sha}
            for i, number, sha in (
                (1, 7, "b" * 40),
                (2, 8, "a" * 40),
                (3, 9, None),
                (4, 11, "c" * 40),
            )
        }
        group = "pr-test-ppu-dispatch-e2e-perf-589"
        groups = {
            group: [{"run_id": i} for i in runs],
            "pr-test-ppu-dispatch-fast_sanity-589": [{"run_id": 1}],
        }
        for action in ("labeled", "unlabeled"):
            with self.subTest(action=action):
                result = self.cancel_runs(runs, groups, action=action)
                self.assertTrue(result["ok"], result)
                self.assertEqual(result["calls"]["groups"], [group])
                self.assertEqual(result["calls"]["cancelled"], [1])
                stale = self.cancel_runs(runs, groups, action=action, live_sha="c" * 40)
                self.assertTrue(stale["ok"], stale)
                self.assertEqual(stale["calls"]["groups"], [])
                self.assertEqual(stale["calls"]["cancelled"], [])

    def test_cancellation_preserves_unrelated_runs(self):
        runs = {
            2: {"workflow_id": 8},
            3: {"event": "workflow_dispatch"},
            4: {"status": "completed"},
        }
        groups = {
            "pr-test-ppu-dispatch-fast_sanity-589": [
                {"run_id": 100},
                {"run_id": 2},
                {"run_id": 3},
                {"run_id": 4},
                {"run_id": 5, "job_id": 50},
            ],
            "pr-test-ppu-dispatch-e2e-perf-590": [{"run_id": 6}],
            "sglang-ppu-nightly": [{"run_id": 7}],
        }
        result = self.cancel_runs(runs, groups)
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["calls"]["cancelled"], [])
        self.assertEqual(result["calls"]["reads"], [100, 2, 3, 4])
        self.assertEqual(
            result["calls"]["groups"],
            [
                "pr-test-ppu-dispatch-fast_sanity-589",
                "pr-test-ppu-dispatch-e2e-perf-589",
            ],
        )

    def test_inactive_groups_and_cancellation_races(self):
        result = self.cancel_runs({}, {})
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["calls"]["cancelled"], [])
        runs = {1: {}}
        groups = {"pr-test-ppu-dispatch-e2e-perf-589": [{"run_id": 1}]}
        result = self.cancel_runs(runs, groups, errors={1: 409}, completed=[1])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["calls"]["cancelled"], [1])
        for status in (403, 409, 500):
            result = self.cancel_runs(runs, groups, errors={1: status})
            self.assertFalse(result["ok"], result)
            self.assertEqual(result["error"], "Cancellation failed")
        result = self.cancel_runs(
            {}, {}, errors={"pr-test-ppu-dispatch-fast_sanity-589": 403}
        )
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["calls"]["cancelled"], [])

    def test_cancellation_permissions_and_independent_gate(self):
        jobs = self.workflows["pr"]["jobs"]
        job = jobs["cancel-stale-ppu-runs"]
        self.assertEqual(
            job["permissions"], {"actions": "write", "pull-requests": "read"}
        )
        self.assertEqual(job["runs-on"], "ubuntu-latest")
        self.assertEqual(len(job["steps"]), 1)
        self.assertEqual(job["steps"][0]["uses"], "actions/github-script@v8")
        self.assertNotIn("secrets", job)
        self.assertNotIn("cancel-stale-ppu-runs", jobs["pr-gate"].get("needs", []))
        for target in BRANCHES:
            self.assertIn("!cancelled()", jobs[target]["if"])
            self.assertIn("needs.pr-gate.result == 'success'", jobs[target]["if"])
        for action in (
            "opened",
            "reopened",
            "ready_for_review",
            "labeled",
            "unlabeled",
        ):
            self.assertFalse(self.routing("documentation", action=action)["cancel"])
        self.assertFalse(self.routing(action="synchronize", legacy_call=True)["cancel"])
        for event in ("workflow_dispatch", "workflow_call"):
            self.assertFalse(self.routing(event=event, action="synchronize")["cancel"])

    def test_non_label_events_do_not_approve_performance(self):
        for action in (
            "opened",
            "synchronize",
            "reopened",
            "ready_for_review",
            "converted_to_draft",
        ):
            with self.subTest(action=action):
                result = self.routing("run-ci-ppu-e2e-perf", action=action)
                self.assertEqual(result["lane"], "fast_sanity")
                self.assertEqual(result["label"], "run-ci-ppu")
                draft = action == "converted_to_draft"
                self.assertEqual(result["gate"], not draft)
                self.assertEqual(result["v100"], not draft)
                self.assertEqual(result["finish_if"], not draft)
                self.assertEqual(
                    result["finish"],
                    "ignored-ppu-dispatch-finish" if draft else "pr-test-ppu-finish",
                )
        for action in ("labeled", "unlabeled"):
            for label in (
                "run-ci",
                "documentation",
                "run-ci-ppu-nightly",
                "run-ci-ppu-multinode",
            ):
                result = self.routing(label, action=action, gate="skipped")
                self.assertFalse(result["gate"])
                self.assertTrue(result["finish_if"])
                self.assertIn("review-only-", result["group"])
                self.assertEqual(result["finish"], "pr-test-ppu-finish")

    def test_approval_and_performance_cases_control_delegation(self):
        for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
            for branch in (*BRANCHES.values(), "unknown"):
                result = self.routing(label, branch=branch, approved="false")
                self.assertFalse(result["plan"])
                self.assertFalse(result["v100"])
                self.assertFalse(result["v0523"])
            for gate in ("failure", "cancelled"):
                result = self.routing(label, gate=gate)
                self.assertTrue(result["finish_if"])
                self.assertFalse(result["plan"])
                self.assertFalse(result["v100"])
                self.assertFalse(result["v0523"])
        for branch in BRANCHES.values():
            for status, cases in (
                ("success", "true"),
                ("success", "false"),
                ("failure", "true"),
            ):
                perf = self.routing(
                    "run-ci-ppu-e2e-perf", branch=branch, plan=status, has_cases=cases
                )
                self.assertTrue(perf["plan"])
                self.assertEqual(perf["run_name"], "PPU Performance for PR #589")
                has_cases = status == "success" and cases == "true"
                self.assertEqual(perf["v100"], branch == "release/v1.0.0" and has_cases)
                self.assertEqual(perf["v101"], branch == "sail/v1.0.1" and has_cases)
                self.assertFalse(perf["v0523"])
        sanity = self.routing(branch="release/v0.5.23")
        self.assertFalse(sanity["plan"])
        self.assertTrue(sanity["v0523"])
        self.assertNotIn(
            "ppu_lane", self.workflows["pr"]["jobs"]["release-v0523"]["with"]
        )

    def test_policy_resolvers_only_check_out_literal_version_branches(self):
        selection = yaml.load(
            (ROOT / ".github/workflows/ppu-model-selection.yml").read_text(),
            Loader=WorkflowLoader,
        )["jobs"]["test-selection"]
        versions = ("release/v1.0.0", "sail/v1.0.1")
        self.assertCountEqual(selection["strategy"]["matrix"]["branch"], versions)
        for job, selector in (
            (
                self.workflows["pr"]["jobs"]["plan-model-sanity"],
                "needs.pr-gate.outputs.target_branch",
            ),
            (selection, "matrix.branch"),
        ):
            with self.subTest(selector=selector):
                checkouts = [
                    step
                    for step in job["steps"]
                    if step.get("with", {}).get("path") == "release"
                ]
                self.assertCountEqual(
                    [(step["if"], step["with"]["ref"]) for step in checkouts],
                    [
                        (f"{selector} == '{branch}'", f"refs/heads/{branch}")
                        for branch in versions
                    ],
                )
                for step in checkouts:
                    self.assertTrue(step["uses"].startswith("actions/checkout@"))
                    self.assertNotIn("repository", step["with"])
                    self.assertEqual(step["with"]["persist-credentials"], "false")

    def test_sail_dispatch_uses_the_approved_version_and_push(self):
        jobs = self.workflows["pr"]["jobs"]
        self.assertEqual(jobs["sail-v101"]["with"], jobs["release-v100"]["with"])
        for change in (
            {},
            {"selection_push": "102"},
            {"approved": "false"},
            {"selection": "failure"},
        ):
            result = self.routing(branch="sail/v1.0.1", **change)
            self.assertEqual(result["v101"], not change)
            self.assertFalse(result["v100"])
            self.assertFalse(result["v0523"])
        nightly = self.dispatch["jobs"]
        self.assertEqual(
            nightly["performance-v101"]["uses"], nightly["sail-v101"]["uses"]
        )
        scope = self.nightly_scope(target="sail/v1.0.1")
        scope["needs"]["verify-sail-v101"] = {
            "result": "success",
            "outputs": {"sha": "a" * 40},
        }
        scope["needs"]["performance-v101"] = {
            "result": "success",
            "outputs": {"sanity-result": "success"},
        }
        result = self.evaluate_workflow(
            {
                "v100": nightly["performance"]["if"],
                "v101": nightly["performance-v101"]["if"],
                **nightly["performance-finish"]["steps"][0]["env"],
            },
            scope,
        )
        self.assertFalse(result["v100"])
        self.assertTrue(result["v101"])
        self.assertEqual(result["JOB_RESULT"], "success")
        self.assertEqual(result["PERFORMANCE_RESULT"], "success")

    def test_only_approved_v100_routine_prs_forward_a_current_matrix(self):
        for matrix in ("[]", '[{"model":"deepseek-v4-flash-tp8"}]'):
            result = self.routing(selection_matrix=matrix)
            self.assertTrue(result["selection"])
            self.assertEqual(result["matrix"], matrix)
            self.assertTrue(result["v100"])
        for change in (
            {"selection": "failure"},
            {"selection": "cancelled"},
            {"selection": "skipped"},
            {"selection_sha": "b" * 40},
            {"selection_push": "102"},
            {"push_id": "", "selection_push": ""},
            {"selection_matrix": ""},
            {"approved": "false"},
        ):
            self.assertFalse(self.routing(**change)["v100"], change)
        for change in (
            {"branch": "release/v0.5.23"},
            {"label": "run-ci-ppu-e2e-perf"},
            {"label": "run-ci-ppu-multinode"},
            {"run_legacy_sanity": True},
            {"event": "workflow_dispatch"},
            {"event": "workflow_call", "legacy_call": True},
            {"approved": "false"},
        ):
            result = self.routing(**change)
            self.assertFalse(result["selection"], change)
            self.assertEqual(result["matrix"], "", change)

    def test_policy_gate_runs_for_every_ci_branch_pr(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/ppu-model-selection.yml").read_text(),
            Loader=WorkflowLoader,
        )
        self.assertEqual(workflow["on"]["pull_request"]["branches"], ["sail_ci_cd"])
        self.assertNotIn("paths", workflow["on"]["pull_request"])
        gate = workflow["jobs"]["policy-gate"]
        self.assertEqual(gate["name"], "PPU CI policy gate")
        self.assertEqual(gate["needs"], "test-selection")
        self.assertIn("always()", gate["if"])
        self.assertIn("github.base_ref == 'sail_ci_cd'", gate["if"])
        self.assertEqual(
            gate["steps"][0]["env"]["RESULT"], "${{ needs.test-selection.result }}"
        )
        self.assertIn('"$RESULT" != success', gate["steps"][0]["run"])

    def test_review_scope_is_independent_of_ppu_executor_support(self):
        selection = yaml.load(
            (ROOT / ".github/workflows/ppu-model-selection.yml").read_text(),
            Loader=WorkflowLoader,
        )
        target = selection["on"]["pull_request_target"]
        self.assertCountEqual(target["branches"], ["release/**", "sail/**"])
        self.assertCountEqual(
            target["types"],
            ["opened", "synchronize", "reopened", "ready_for_review", "edited"],
        )
        gate = self.workflows["pr"]["jobs"]["copilot-review-gate"]
        self.assertEqual(gate["needs"], "pr-gate")
        self.assertIn("!cancelled()", gate["if"])
        review = next(s for s in gate["steps"] if s.get("id") == "review")
        self.assertEqual(
            review["env"]["PR_HEAD"],
            "${{ github.event.pull_request.head.sha }}",
        )
        self.assertIn("--wait-seconds 900", review["run"])
        timeout = next(s for s in gate["steps"] if s.get("id") == "no_response")
        self.assertEqual(timeout["if"], "steps.review.outputs.no_response == 'true'")
        self.assertIn("acceptNoResponse", timeout["with"]["script"])
        self.assertEqual(timeout["env"]["PR_GATE"], "${{ toJSON(needs.pr-gate) }}")
        self.assertEqual(
            gate["outputs"]["timeout_sha"], "${{ steps.no_response.outputs.sha }}"
        )
        self.assertIn("gate.outputs.push_id", timeout["with"]["script"])
        self.assertEqual(
            gate["outputs"]["timeout_push_id"],
            "${{ steps.no_response.outputs.push_id }}",
        )
        finish = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["steps"][-2]
        self.assertEqual(
            finish["env"]["COPILOT_TIMEOUT_SHA"],
            "${{ needs.copilot-review-gate.outputs.timeout_sha }}",
        )
        for branch in (
            "release/v0.5.21",
            "release/v0.5.22",
            "release/future",
            "sail/future",
            "sail/next/test",
        ):
            for stacked in (False, True):
                route = self.routing(
                    action="synchronize", branch=branch, stacked=stacked, fork=True
                )
                self.assertTrue(route["review"], branch)
                self.assertEqual(route["review_name"], "copilot-review-gate")
                for job in (
                    "gate",
                    "fork_request",
                    "cancel",
                    "selection",
                    "v0523",
                    "v100",
                    "v101",
                    "finish_if",
                ):
                    self.assertFalse(route[job], (branch, job))
        for branch in BRANCHES.values():
            self.assertTrue(self.routing(branch=branch, stacked=True)["gate"])

    def test_only_real_review_events_publish_the_gate_name(self):
        for change in (
            {"action": "opened", "draft": True},
            {"action": "converted_to_draft"},
            {"event": "workflow_dispatch"},
            {"event": "workflow_call", "legacy_call": True},
        ):
            result = self.routing(**change)
            self.assertFalse(result["review"], change)
            self.assertEqual(result["review_name"], "ignored-copilot-review")
        retarget = self.routing(action="edited", retarget=True)
        self.assertTrue(retarget["review"])
        self.assertTrue(retarget["gate"])

    def test_metadata_events_recheck_review_without_dispatching_ppu(self):
        for action in ("edited", "labeled", "unlabeled"):
            for fork in (False, True):
                with self.subTest(action=action, fork=fork):
                    result = self.routing(
                        action=action,
                        label="documentation",
                        branch="sail/v1.0.1",
                        fork=fork,
                        approved="",
                        push_id="",
                    )
                    self.assertTrue(result["review"])
                    self.assertEqual(result["review_name"], "copilot-review-gate")
                    self.assertEqual(result["run_name"], "PPU checks for PR #589")
                    self.assertTrue(result["finish_if"])
                    self.assertEqual(result["finish"], "pr-test-ppu-finish")
                    self.assertFalse(result["docs_if"])
                    for job in (
                        "gate",
                        "fork_request",
                        "cancel",
                        "selection",
                        "plan",
                        "v0523",
                        "v100",
                        "v101",
                    ):
                        self.assertFalse(result[job], job)

    def test_metadata_finish_only_runs_for_supported_open_prs(self):
        for branch in BRANCHES.values():
            result = self.routing(action="edited", branch=branch, stacked=True)
            self.assertTrue(result["finish_if"])
            self.assertEqual(result["finish"], "pr-test-ppu-finish")
            self.assertFalse(result["gate"])
        for change in (
            {"draft": True},
            {"state": "closed"},
            {"branch": "release/future"},
            {"branch": "sail/future", "stacked": True},
            {"event": "workflow_dispatch"},
            {"event": "workflow_call", "legacy_call": True},
        ):
            with self.subTest(change=change):
                result = self.routing(action="edited", **change)
                self.assertFalse(result["finish_if"])
                self.assertEqual(result["finish"], "ignored-ppu-dispatch-finish")

    def test_finish_chooses_exactly_one_verification_path(self):
        finish = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]
        steps = finish["steps"]
        reuse = next(step for step in steps if step.get("id") == "reuse")
        self.assertIn("ppu_reuse.cjs", reuse["with"]["script"])
        self.assertEqual(
            reuse["env"]["REVIEW_RESULT"], "${{ needs.copilot-review-gate.result }}"
        )
        self.assertNotIn("continue-on-error", reuse)
        self.assertIn("github.event.pull_request.head.sha", steps[-2]["env"]["PR_HEAD"])
        self.assertEqual(
            reuse["env"]["CHECK_ADVICE"],
            "${{ needs.copilot-review-gate.outputs.copilot_advice }}",
        )
        final = steps[-1]
        self.assertEqual(
            final["name"],
            "Verified PPU source / ${{ steps.reuse.outputs.run_id }} / ${{ steps.reuse.outputs.attempt }}",
        )
        self.assertIn("assertCurrent", final["with"]["script"])
        self.assertNotIn("continue-on-error", final)
        self.assertEqual(
            reuse["env"]["TIMEOUT_PUSH_ID"],
            "${{ needs.copilot-review-gate.outputs.timeout_push_id }}",
        )
        checks = {
            "reuse": reuse["if"],
            "lane": next(
                step["if"]
                for step in steps
                if step.get("name") == "Require lane results for the approved PR head"
            ),
            "recheck": steps[-2]["if"],
            "final": final["if"],
        }
        for gate, docs, expected in (
            ("skipped", "", {"reuse", "recheck", "final"}),
            ("success", "false", {"lane", "recheck"}),
            ("failure", "false", {"lane", "recheck"}),
            ("cancelled", "false", {"lane", "recheck"}),
            ("success", "true", set()),
        ):
            with self.subTest(gate=gate, docs=docs):
                scope = {
                    "needs": {"pr-gate": {"result": gate}},
                    "steps": {"docs": {"outputs": {"result": docs}}},
                }
                values = self.evaluate_workflow(checks, scope)
                self.assertEqual({key for key, run in values.items() if run}, expected)

    def test_ppu_retries_and_metadata_completion_reconcile_the_latest_attempt(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/slash-command-handler.yml").read_text(),
            Loader=WorkflowLoader,
        )
        self.assertCountEqual(
            workflow["on"]["workflow_run"]["types"], ["in_progress", "completed"]
        )
        jobs = workflow["jobs"]
        job = jobs["refresh_ppu_checks"]
        self.assertEqual(
            job["permissions"],
            {"actions": "write", "contents": "read", "pull-requests": "read"},
        )
        self.assertEqual(job["concurrency"], jobs["resume_ppu"]["concurrency"])
        self.assertEqual(job["steps"][0]["with"]["ref"], "${{ github.sha }}")
        self.assertIn("ppu_refresh.cjs", job["steps"][1]["with"]["script"])
        self.assertIn("github.event.action == 'completed'", jobs["resume_ppu"]["if"])
        self.assertIn("github.event.workflow_run.run_attempt > 1", job["if"])
        self.assertIn("'PPU CI for PR #'", job["if"])
        self.assertIn("'PPU checks for PR #'", job["if"])
        self.assertIn("github.event.action == 'completed'", job["if"])
        self.assertIn(
            "github.event.workflow_run.head_sha", workflow["concurrency"]["group"]
        )

    def test_review_only_timeout_forwards_the_verified_push_to_finish(self):
        gate = self.workflows["pr"]["jobs"]["copilot-review-gate"]
        steps = {s["id"]: s for s in gate["steps"] if "id" in s}
        before = steps["metadata_approval"]
        after = steps["no_response"]
        self.assertLess(
            list(steps).index("metadata_approval"), list(steps).index("review")
        )
        self.assertEqual(before["if"], "needs.pr-gate.result == 'skipped'")
        self.assertEqual(
            gate["outputs"]["reuse_ppu"],
            "${{ steps.metadata_approval.outputs.reuse_ppu }}",
        )
        self.assertEqual(
            after["env"]["METADATA_APPROVAL"],
            "${{ steps.metadata_approval.outputs.result }}",
        )
        result = run_node(
            """
const {before, after} = JSON.parse(require('fs').readFileSync(0));
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const outputs = {};
const core = {
  warning() {}, summary: {addRaw() {return this;}, async write() {}},
  setOutput(key, value) {outputs[key] = String(value);},
};
const policy = {
  isMetadataReview: () => true,
  resolveTargetBranch: () => 'release/v1.0.0',
  async snapshotMetadataApproval() {return {pushId: '101'};},
  async acceptNoResponse({snapshot, gate}) {
    if (snapshot?.pushId !== '101' || gate.result !== 'skipped') throw Error('lost approval');
    return 'sha';
  },
};
const run = (script, env) => new AsyncFunction('require', 'core', 'github', 'context', 'process', script)(
  () => policy, core, {}, {payload: {pull_request: {}}}, {env});
(async () => {
  const snapshot = await run(before);
  await run(after, {PR_GATE: '{"result":"skipped","outputs":{}}', METADATA_APPROVAL: JSON.stringify(snapshot)});
  policy.snapshotMetadataApproval = async () => {throw Error('API unavailable');};
  console.log(JSON.stringify({outputs, unavailable: await run(before)}));
})();
""",
            before=before["with"]["script"],
            after=after["with"]["script"],
        )
        self.assertEqual(
            result,
            {
                "outputs": {"reuse_ppu": "true", "sha": "sha", "push_id": "101"},
                "unavailable": None,
            },
        )

    def test_closed_and_merged_pr_metadata_cannot_publish_the_gate(self):
        for merged in (False, True):
            for action in ("edited", "labeled", "unlabeled"):
                with self.subTest(merged=merged, action=action):
                    route = self.routing(
                        action=action,
                        label="documentation",
                        state="closed",
                        merged=merged,
                    )
                    self.assertFalse(route["review"])
                    self.assertEqual(route["review_name"], "ignored-copilot-review")
                    self.assertFalse(route["gate"])
        reopened = self.routing(action="reopened")
        self.assertTrue(reopened["review"])
        self.assertEqual(reopened["review_name"], "copilot-review-gate")

    def test_metadata_burst_replaces_only_reviews_for_the_same_pr_head(self):
        # An unapproved fork can still be waiting for its first review.
        def metadata(action="edited", **kwargs):
            return self.routing(
                action=action,
                label="documentation",
                branch="sail/v1.0.1",
                fork=True,
                approved="",
                push_id="",
                **kwargs,
            )

        burst = [
            metadata(action, run_id=run_id)
            for run_id, action in enumerate(
                ("edited", "edited", "labeled", "unlabeled"), start=10
            )
        ]
        self.assertEqual(
            self.workflows["pr"]["concurrency"]["cancel-in-progress"], "true"
        )
        group = burst[0]["group"]
        for route in burst:
            self.assertEqual(route["group"], group)
            self.assertTrue(route["review"])
            self.assertEqual(route["review_name"], "copilot-review-gate")
            self.assertFalse(route["fork_request"])
            self.assertFalse(route["cancel"])
            self.assertFalse(route["v101"])

        # A retry belongs to the old check suite. It must not cancel a newer one.
        for other in (
            metadata(run_id=10, attempt=2),
            metadata(pr_number=590),
            metadata(head_sha="b" * 40),
            metadata(draft=True),
            metadata(state="closed"),
            self.routing(action="synchronize"),
            self.routing(action="edited", retarget=True),
            self.routing(label="run-ci-ppu"),
            self.routing(label="run-ci-ppu-e2e-perf"),
        ):
            self.assertNotEqual(other["group"], group)

    def test_review_gate_blocks_all_executors_and_keeps_fork_requests_isolated(self):
        jobs = self.workflows["pr"]["jobs"]
        gate = jobs["copilot-review-gate"]
        self.assertEqual(
            gate["permissions"], {"contents": "read", "pull-requests": "read"}
        )
        self.assertEqual(gate["steps"][0]["with"]["ref"], "${{ github.workflow_sha }}")
        self.assertEqual(
            jobs["request-fork-review"]["with"]["approved_fork_sha"],
            "${{ needs.pr-gate.outputs.sha }}",
        )
        self.assertIn(
            "copilot_review.py", jobs["pr-test-ppu-finish"]["steps"][-2]["run"]
        )
        for branch, target in (
            ("release/v0.5.23", "v0523"),
            ("release/v1.0.0", "v100"),
            ("sail/v1.0.1", "v101"),
        ):
            self.assertFalse(self.routing(branch=branch)["fork_request"])
            self.assertTrue(self.routing(branch=branch, fork=True)["fork_request"])
            denied = self.routing(branch=branch, fork=True, approved="false")
            self.assertTrue(denied["review"])
            self.assertFalse(denied["fork_request"])
            for review in ("skipped", "failure", "cancelled"):
                for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
                    result = self.routing(label, branch=branch, review=review)
                    self.assertFalse(result[target])
                    self.assertFalse(result["selection"])

    def test_review_timeout_marker_requires_approval_and_an_explicit_timeout(self):
        jobs = self.workflows["pr"]["jobs"]
        self.assertEqual(
            jobs["copilot-review-gate"]["outputs"]["timed_out"],
            "${{ steps.review.outputs.timed_out }}",
        )
        steps = jobs["pr-test-ppu-finish"]["steps"]
        prepare = next(s for s in steps if s.get("id") == "recovery")
        upload = next(
            s for s in steps if s.get("with", {}).get("name") == "ppu-review-timeout"
        )
        self.assertIn("steps.recovery.outcome == 'success'", upload["if"])
        for approved, push_id, timed_out, lane, plan, expected in (
            ("true", "101", "true", "fast_sanity", "skipped", True),
            ("false", "101", "true", "fast_sanity", "skipped", False),
            ("true", "", "true", "fast_sanity", "skipped", False),
            ("true", "101", "", "fast_sanity", "skipped", False),
            ("true", "101", "true", "e2e-perf", "failure", False),
            ("true", "101", "true", "e2e-perf", "success", True),
        ):
            scope = {
                "github": {"run_attempt": 2},
                "env": {"PPU_LANE": lane},
                "needs": {
                    "pr-gate": {
                        "result": "success",
                        "outputs": {
                            "approved": approved,
                            "push_id": push_id,
                            "target_branch": "release/v1.0.0",
                        },
                    },
                    "copilot-review-gate": {
                        "result": "failure",
                        "outputs": {"timed_out": timed_out},
                    },
                    "plan-performance": {"result": plan},
                },
            }
            result = self.evaluate_workflow(
                {"prepare": prepare["if"], "name": upload["name"]}, scope
            )
            self.assertEqual(result["prepare"], expected)
            self.assertEqual(
                result["name"], f"Copilot timeout / release/v1.0.0 / {push_id} / 2"
            )

    def test_review_recovery_only_uses_trusted_scheduled_code_and_serializes_commands(
        self,
    ):
        workflow = yaml.load(
            (ROOT / ".github/workflows/ppu-review-recovery.yml").read_text(),
            Loader=WorkflowLoader,
        )
        self.assertEqual(set(workflow["on"]), {"schedule"})
        self.assertEqual(workflow["permissions"]["actions"], "read")
        scan = workflow["jobs"]["discover"]
        self.assertIn("t-head/sglang-for-sail", scan["if"])
        resume = workflow["jobs"]["resume"]
        self.assertEqual(
            resume["permissions"],
            {"contents": "read", "pull-requests": "read", "actions": "write"},
        )
        self.assertEqual(resume["needs"], "discover")
        self.assertEqual(
            resume["concurrency"]["group"],
            "ppu-command-PPU CI for PR #${{ matrix.candidate.number }}",
        )
        self.assertEqual(resume["steps"][-1]["with"]["retries"], "0")
        for job in [scan, resume]:
            checkout = job["steps"][0]["with"]
            self.assertEqual(checkout["ref"], "${{ github.sha }}")
            self.assertEqual(checkout["persist-credentials"], "false")
            self.assertNotIn("download-artifact", str(job))

    def test_finish_rechecks_advice_against_the_verified_plan(self):
        jobs = self.workflows["pr"]["jobs"]
        planner = jobs["plan-model-sanity"]
        self.assertEqual(
            planner["outputs"]["advice_catalog"],
            "${{ steps.plan.outputs.advice_catalog }}",
        )
        steps = jobs["pr-test-ppu-finish"]["steps"]
        install, recheck = steps[-3:-1]
        self.assertIn("markdown-it-py", install["run"])
        self.assertIn("copilot_review.py", recheck["run"])
        for name, expr in {
            "MODEL_SANITY_RESULT": "result",
            "MODEL_SANITY_MATRIX": "outputs.matrix",
            "ADVICE_CATALOG": "outputs.advice_catalog",
        }.items():
            self.assertEqual(
                recheck["env"][name], "${{ needs.plan-model-sanity." + expr + " }}"
            )
        self.assertEqual(
            recheck["env"]["REUSED_PPU_RESULT"], "${{ steps.reuse.outputs.result }}"
        )
        for result, catalog, blocking, reused, expected in (
            ("success", '["model-a"]', "true", "", True),
            ("success", '["model-a"]', "false", "", False),
            ("success", "[]", "true", "", False),
            ("skipped", "", "true", "", False),
            ("skipped", "", "true", "null", False),
            ("skipped", "", "true", '{"executed":[]}', True),
        ):
            scope = {
                "steps": {"reuse": {"outputs": {"result": reused}}},
                "needs": {
                    "plan-model-sanity": {
                        "result": result,
                        "outputs": {"advice_catalog": catalog},
                    },
                    "copilot-review-gate": {"outputs": {"copilot_advice": blocking}},
                },
            }
            self.assertEqual(
                self.evaluate_workflow({"install": install["if"]}, scope)["install"],
                expected,
            )

    def test_request_requires_approved_fork_sha_and_advice_requires_blocking_round(
        self,
    ):
        request = yaml.load(
            (ROOT / ".github/workflows/ppu-model-selection.yml").read_text(),
            Loader=WorkflowLoader,
        )["jobs"]["request-review"]
        self.assertEqual(request["permissions"], {"pull-requests": "write"})
        self.assertFalse(any("uses" in step for step in request["steps"]))
        planner = self.workflows["pr"]["jobs"]["plan-model-sanity"]
        collect = next(s for s in planner["steps"] if s.get("id") == "review")
        repo = "t-head/sglang-for-sail"
        sha = "a" * 40
        for head_repo, approved, expected in (
            (repo, "", True),
            ("contributor/fork", "", False),
            ("contributor/fork", "b" * 40, False),
            ("contributor/fork", sha, True),
        ):
            scope = {
                "github": {
                    "repository": repo,
                    "event_name": "pull_request_target",
                    "run_attempt": 1,
                    "event": {
                        "action": "synchronize",
                        "pull_request": {
                            "head": {"repo": {"full_name": head_repo}, "sha": sha}
                        },
                    },
                },
                "inputs": {"approved_fork_sha": approved},
                "needs": {
                    "pr-gate": {"result": "success"},
                    "copilot-review-gate": {"outputs": {"copilot_advice": "false"}},
                },
            }
            expressions = {"request": request["if"], "collect": collect["if"]}
            self.assertEqual(
                self.evaluate_workflow(expressions, scope),
                {"request": expected, "collect": False},
            )
        scope["needs"]["copilot-review-gate"]["outputs"]["copilot_advice"] = "true"
        self.assertTrue(self.evaluate_workflow(expressions, scope)["collect"])

    def test_copilot_review_is_scoped_to_the_pr_even_for_identical_heads(self):
        workflow = yaml.load(
            (ROOT / ".github/workflows/ppu-model-selection.yml").read_text(),
            Loader=WorkflowLoader,
        )
        script = workflow["jobs"]["request-review"]["steps"][0]["run"]
        # Same head, different histories. PR 41 is reviewed, PR 44 hit the cap.
        stub = r"""
gh() {
  case "$*" in
    "api repos/org/repo/pulls/$PR --jq "*) echo "$PR_HEAD" ;;
    *"repos/org/repo/pulls/41/reviews?"*)
      jq -n --arg sha "$PR_HEAD" '[[{user: {id: 175728472, type: "Bot"},
        commit_id: $sha, submitted_at: "now"}]]' ;;
    *"repos/org/repo/pulls/42/reviews?"*) echo '[[]]' ;;
    *"repos/org/repo/pulls/43/reviews?"*|*"repos/org/repo/pulls/44/reviews?"*)
      jq -n --arg pr "$PR" '
        def review($sha): {user:{id:175728472,type:"Bot"},commit_id:$sha,submitted_at:"now"};
        [[review("a"),review("b")],
         [review("b"),(review("c") | .submitted_at=null),(review("c") | .user.type="User")]
         + (if $pr=="44" then [review("c")] else [] end)]' ;;
    *"repos/org/repo/pulls/$PR/copilot-code-review") echo "requested $PR" >&2 ;;
    *) echo "unexpected API call: $*" >&2; return 1 ;;
  esac
}
"""
        for pr, expected in (
            ("41", ""),
            ("42", "requested 42"),
            ("43", "requested 43"),
            ("44", ""),
        ):
            with self.subTest(pr=pr):
                result = subprocess.run(
                    ["bash", "-c", stub + script],
                    env={
                        "PATH": os.environ["PATH"],
                        "GITHUB_REPOSITORY": "org/repo",
                        "PR_HEAD": "a" * 40,
                        "PR": pr,
                    },
                    text=True,
                    capture_output=True,
                    timeout=10,
                    check=True,
                )
                self.assertEqual(result.stderr.strip(), expected)

    def test_manual_and_legacy_groups_and_finish_trust_are_preserved(self):
        for event in ("workflow_dispatch", "workflow_call"):
            for inputs, group in (
                ({}, "recipe"),
                ({"legacy_call": True}, "reusable"),
                ({"run_legacy_sanity": True}, "legacy"),
                ({"run_model_sanity": True}, "model-sanity"),
            ):
                result = self.routing("run-ci-ppu-e2e-perf", event=event, **inputs)
                self.assertEqual(result["group"], f"pr-test-ppu-dispatch-{group}-589")
                self.assertFalse(result["gate"])
        checkout = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["steps"][0]
        self.assertEqual(
            checkout["with"]["repository"], "${{ job.workflow_repository }}"
        )
        self.assertEqual(checkout["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertEqual(checkout["with"]["persist-credentials"], "false")
        self.assertEqual(
            self.workflows["pr"]["permissions"],
            {"actions": "read", "contents": "read", "pull-requests": "read"},
        )
        finish_steps = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["steps"]
        script = next(
            step["with"]["script"]
            for step in finish_steps
            if step.get("name") == "Require lane results for the approved PR head"
        )
        self.assertIn("lane: process.env.PPU_LANE", script)
        self.assertIn("runAttempt: Number(process.env.PPU_RUN_ATTEMPT)", script)

    def test_documentation_skip_only_applies_to_fast_sanity(self):
        self.assertTrue(self.routing("run-ci-ppu", approved="false")["docs_if"])
        self.assertFalse(
            self.routing("run-ci-ppu-e2e-perf", approved="false")["docs_if"]
        )

    def test_missing_value_is_detected_on_its_own_event(self):
        for name, event, prop, required in (
            ("pr", "pull_request_target", "types", "synchronize"),
            ("nightly", "pull_request_target", "types", "synchronize"),
            ("nightly", "workflow_dispatch", "inputs", "image_ref"),
            ("pr", "workflow_dispatch", "inputs", "run_legacy_sanity"),
        ):
            with self.subTest(workflow=name, event=event, required=required):
                events = copy.deepcopy(
                    {key: value["on"] for key, value in self.workflows.items()}
                )
                values = events[name][event][prop]
                if isinstance(values, dict):
                    del values[required]
                else:
                    values.remove(required)
                with self.assertRaises(AssertionError):
                    self.assert_events(events)

    def test_equivalent_yaml_and_duplicate_keys(self):
        compact = "on:\n  pull_request_target:\n    types: [opened, synchronize]\n"
        spaced = "'on' :\n  pull_request_target :\n    types:  [ \"opened\", 'synchronize' ]\n"
        self.assertEqual(
            yaml.load(compact, Loader=WorkflowLoader),
            yaml.load(spaced, Loader=WorkflowLoader),
        )
        with self.assertRaises(ValueError):
            yaml.load(compact + "  pull_request_target: {}\n", Loader=WorkflowLoader)


if __name__ == "__main__":
    unittest.main()

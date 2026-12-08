# SPDX-License-Identifier: Apache-2.0
import copy
import json
import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[3]
BRANCHES = {"release-v0523": "release/v0.5.23", "release-v100": "release/v1.0.0"}


class WorkflowLoader(yaml.BaseLoader):
    # Keep the Actions key "on" as a string and reject duplicate mapping keys.
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"Duplicate YAML key at {node.start_mark}")
        return mapping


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

    def assert_events(self, events):
        pr, nightly = events["pr"], events["nightly"]
        for unused in ("push", "pull_request"):
            self.assertNotIn(unused, pr)
            self.assertNotIn(unused, nightly)
        for workflow in (pr, nightly):
            self.assertCountEqual(
                workflow["pull_request_target"]["branches"], BRANCHES.values()
            )
        self.assertCountEqual(
            pr["pull_request_target"]["types"],
            "opened synchronize reopened labeled unlabeled ready_for_review converted_to_draft".split(),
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
            "target_ref model_filter image_tag image_digest skip_wheel_build wheel_artifact_run_id".split(),
        )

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
        self.assertEqual(
            self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["needs"],
            ["pr-gate", "release-v0523", "release-v100"],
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
        expected_secrets = {
            key: f"${{{{ secrets.{key} }}}}"
            for key in (
                "PPU_CI_K8S_RUNTIME_DIGEST",
                "PPU_CI_RECIPE_IMAGE_REPO",
                "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
            )
        }
        for name, workflow in self.workflows.items():
            for job in BRANCHES:
                with self.subTest(workflow=name, job=job):
                    secrets = workflow["jobs"][job]["secrets"]
                    self.assertNotEqual(secrets, "inherit")
                    self.assertEqual(secrets, expected_secrets)
        tiers = json.loads((ROOT / "scripts/ci/opt_in_ci_tiers.json").read_text())
        self.assertEqual(
            tiers["ppu-extra"],
            {
                "label": "run-ci-ppu-extra",
                "workflows": [".github/workflows/pr-test-ppu-extra.yml"],
            },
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
        **inputs,
    ):
        workflow = self.workflows["pr"]
        jobs = workflow["jobs"]
        expressions = {
            "group": workflow["concurrency"]["group"],
            "cancel": jobs["cancel-stale-ppu-runs"]["if"],
            "gate": jobs["pr-gate"]["if"],
            "label": jobs["pr-gate"]["with"]["label"],
            "v100": jobs["release-v100"]["if"],
            "sha": jobs["release-v100"]["with"]["ref"],
            "lane": jobs["release-v100"]["with"]["ppu_lane"],
            "finish": jobs["pr-test-ppu-finish"]["name"],
            "finish_lane": jobs["pr-test-ppu-finish"]["steps"][1]["env"]["PPU_LANE"],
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
                "run_id": 10,
                "ref": "refs/heads/sail_ci_cd",
                "event": {
                    "action": action,
                    "label": {"name": label},
                    "pull_request": {
                        "number": 589,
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
                        "sha": "a" * 40,
                        "target_branch": branch,
                    },
                },
            },
        }
        script = r"""
const fs = require('node:fs');
const vm = require('node:vm');
const {expressions, scope} = JSON.parse(fs.readFileSync(0, 'utf8'));
Object.assign(scope, {fromJSON: JSON.parse, always: () => true, cancelled: () => false,
  contains: (values, value) => values.includes(value),
  format: (pattern, ...args) => pattern.replace(/\{(\d+)\}/g, (_, i) => args[i])});
function evaluate(text) {
  const expression = text.replace(/'(?:[^']|'')*'|\.([A-Za-z_][\w-]*)/g,
    (match, key) => key ? '[' + JSON.stringify(key) + ']' : match);
  return vm.runInNewContext(expression, scope, {timeout: 1000});
}
function resolve(text) {
  const exact = text.match(/^\s*\$\{\{([\s\S]*?)\}\}\s*$/);
  if (exact) return evaluate(exact[1]);
  if (text.includes('${{')) return text.replace(/\$\{\{([\s\S]*?)\}\}/g,
    (_, expression) => evaluate(expression));
  return evaluate(text);
}
if (scope.needs['pr-gate'].result === null) {
  scope.needs['pr-gate'].result = resolve(expressions.gate) ? 'success' : 'skipped';
}
process.stdout.write(JSON.stringify(Object.fromEntries(
  Object.entries(expressions).map(([name, text]) => [name, resolve(text)]))));
"""
        result = subprocess.run(
            ["node", "-e", script],
            input=json.dumps({"expressions": expressions, "scope": scope}),
            text=True,
            capture_output=True,
            check=True,
            env={"PATH": os.environ["PATH"]},
        )
        return json.loads(result.stdout)

    def cancel_runs(self, runs, groups, errors=None, completed=None, arrivals=None):
        script = r"""
const fs = require('node:fs');
const {script, runs, groups, errors, completed, arrivals} = JSON.parse(fs.readFileSync(0, 'utf8'));
const calls = {groups: [], cancelled: [], reads: []};
const context = {repo: {owner: 't-head', repo: 'sglang-for-sail'}, runId: 100,
  payload: {pull_request: {number: 589}}};
const github = {
  request: async (route, params) => {
    if (route !== 'GET /repos/{owner}/{repo}/actions/concurrency_groups/{concurrency_group_name}' ||
        params.headers['X-GitHub-Api-Version'] !== '2026-03-10' ||
        params.owner !== context.repo.owner || params.repo !== context.repo.repo) {
      throw new Error('Unexpected concurrency group request');
    }
    const name = params.concurrency_group_name;
    calls.groups.push(name);
    if (arrivals[name]) groups[name] = [...(groups[name] || []), ...arrivals[name]];
    if (errors[name]) throw Object.assign(new Error('Group request failed'), {status: errors[name]});
    if (!(name in groups)) throw Object.assign(new Error('Inactive group'), {status: 404});
    return {data: {group_name: name, group_members: groups[name]}};
  },
  rest: {actions: {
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
"""
        job = self.workflows["pr"]["jobs"]["cancel-stale-ppu-runs"]
        result = subprocess.run(
            ["node", "-e", script],
            input=json.dumps(
                {
                    "script": job["steps"][0]["with"]["script"],
                    "runs": {
                        100: {
                            "id": 100,
                            "run_number": 10,
                            "workflow_id": 7,
                            "event": "pull_request_target",
                            "status": "in_progress",
                        },
                        **runs,
                    },
                    "groups": groups,
                    "errors": errors or {},
                    "completed": completed or [],
                    "arrivals": arrivals or {},
                }
            ),
            text=True,
            capture_output=True,
            check=True,
            env={"PATH": os.environ["PATH"]},
        )
        return json.loads(result.stdout)

    def test_label_orders_keep_independent_lanes(self):
        for order in (
            ("run-ci-ppu", "run-ci-ppu-e2e-perf"),
            ("run-ci-ppu-e2e-perf", "run-ci-ppu"),
        ):
            active = {}
            for label in order:
                with self.subTest(order=order, label=label):
                    result = self.routing(label)
                    lane = "e2e-perf" if label.endswith("e2e-perf") else "fast_sanity"
                    self.assertEqual(
                        result["group"], f"pr-test-ppu-dispatch-{lane}-589"
                    )
                    self.assertTrue(result["gate"])
                    self.assertTrue(result["v100"])
                    self.assertEqual(result["label"], label)
                    self.assertEqual(result["sha"], "a" * 40)
                    self.assertEqual(result["lane"], lane)
                    self.assertEqual(result["finish_lane"], lane)
                    self.assertEqual(
                        result["finish"],
                        "pr-test-ppu-e2e-perf-finish"
                        if lane == "e2e-perf"
                        else "pr-test-ppu-finish",
                    )
                    active[result["group"]] = label
            self.assertCountEqual(active.values(), order)
        self.assertEqual(
            self.workflows["pr"]["concurrency"]["cancel-in-progress"], "true"
        )

    def test_unlabel_only_cancels_its_own_lane(self):
        for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
            labeled = self.routing(label)
            unlabeled = self.routing(label, action="unlabeled", approved="false")
            self.assertEqual(unlabeled["group"], labeled["group"])
            self.assertTrue(unlabeled["gate"])
            self.assertFalse(unlabeled["v100"])
            self.assertFalse(unlabeled["v0523"])
            self.assertEqual(unlabeled["finish"], labeled["finish"])
            self.assertFalse(labeled["cancel"])
            self.assertFalse(unlabeled["cancel"])

    def test_lifecycle_events_cancel_both_older_lanes(self):
        runs = {
            i: {
                "id": i,
                "run_number": i,
                "workflow_id": 7,
                "event": "pull_request_target",
                "status": "in_progress" if i == 1 else "queued",
            }
            for i in (1, 2)
        }
        groups = {
            f"pr-test-ppu-dispatch-{lane}-589": [{"run_id": i}]
            for i, lane in enumerate(("fast_sanity", "e2e-perf"), start=1)
        }
        for action in ("synchronize", "converted_to_draft"):
            route = self.routing(action=action, cancellation="success")
            self.assertTrue(route["cancel"])
            self.assertFalse(route["gate"])
            self.assertFalse(route["v100"])
            self.assertFalse(route["v0523"])
            self.assertFalse(route["finish_if"])
            self.assertEqual(route["finish"], "ignored-ppu-dispatch-finish")
            self.assertEqual(route["group"], "pr-test-ppu-dispatch-lifecycle-10-589")
            for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
                self.assertNotEqual(route["group"], self.routing(label)["group"])
            result = self.cancel_runs(runs, groups)
            self.assertTrue(result["ok"], result)
            self.assertEqual(result["calls"]["cancelled"], [1, 2])

    def test_lifecycle_events_skip_approval_with_live_labels(self):
        for action in ("synchronize", "converted_to_draft"):
            for branch in BRANCHES.values():
                for approved in ("true", "false"):
                    with self.subTest(action=action, branch=branch, approved=approved):
                        route = self.routing(
                            action=action,
                            branch=branch,
                            approved=approved,
                            cancellation="success",
                        )
                        self.assertTrue(route["cancel"])
                        for job in ("gate", "v100", "v0523", "finish_if"):
                            self.assertFalse(route[job], job)
                        self.assertEqual(route["finish"], "ignored-ppu-dispatch-finish")

    def test_label_arriving_during_cleanup_keeps_its_delegation(self):
        runs = {
            i: {
                "id": i,
                "run_number": i,
                "workflow_id": 7,
                "event": "pull_request_target",
                "status": "in_progress",
            }
            for i in (1, 2, 101)
        }
        groups = {
            f"pr-test-ppu-dispatch-{lane}-589": [{"run_id": i}]
            for i, lane in enumerate(("fast_sanity", "e2e-perf"), start=1)
        }
        for action in ("synchronize", "converted_to_draft"):
            for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
                with self.subTest(action=action, label=label):
                    labeled = self.routing(label)
                    self.assertTrue(labeled["gate"])
                    self.assertTrue(labeled["v100"])
                    self.assertTrue(labeled["finish_if"])
                    self.assertEqual(labeled["label"], label)
                    result = self.cancel_runs(
                        runs,
                        groups,
                        arrivals={labeled["group"]: [{"run_id": 101}]},
                    )
                    self.assertTrue(result["ok"], result)
                    self.assertIn(101, result["calls"]["reads"])
                    self.assertEqual(result["calls"]["cancelled"], [1, 2])
                    cleanup = self.routing(action=action, cancellation="success")
                    for job in ("gate", "v100", "v0523", "finish_if"):
                        self.assertFalse(cleanup[job], job)
                    self.assertNotEqual(cleanup["group"], labeled["group"])
                    unlabeled = self.routing(
                        label, action="unlabeled", approved="false"
                    )
                    self.assertEqual(unlabeled["group"], labeled["group"])
                    self.assertFalse(unlabeled["v100"])

    def test_cancellation_preserves_newer_and_unrelated_runs(self):
        runs = {
            1: {
                "id": 1,
                "run_number": 11,
                "workflow_id": 7,
                "event": "pull_request_target",
                "status": "in_progress",
            },
            2: {
                "id": 2,
                "run_number": 9,
                "workflow_id": 8,
                "event": "pull_request_target",
                "status": "in_progress",
            },
            3: {
                "id": 3,
                "run_number": 8,
                "workflow_id": 7,
                "event": "workflow_dispatch",
                "status": "in_progress",
            },
            4: {
                "id": 4,
                "run_number": 7,
                "workflow_id": 7,
                "event": "pull_request_target",
                "status": "completed",
            },
        }
        groups = {
            "pr-test-ppu-dispatch-fast_sanity-589": [
                {"run_id": 100},
                {"run_id": 1},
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
        self.assertEqual(result["calls"]["reads"], [100, 1, 2, 3, 4])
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
        runs = {
            1: {
                "id": 1,
                "run_number": 9,
                "workflow_id": 7,
                "event": "pull_request_target",
                "status": "in_progress",
            }
        }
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

    def test_cancellation_permissions_and_gate_dependency(self):
        jobs = self.workflows["pr"]["jobs"]
        job = jobs["cancel-stale-ppu-runs"]
        self.assertEqual(job["permissions"], {"actions": "write"})
        self.assertEqual(job["runs-on"], "ubuntu-latest")
        self.assertEqual(len(job["steps"]), 1)
        self.assertEqual(job["steps"][0]["uses"], "actions/github-script@v8")
        self.assertNotIn("secrets", job)
        self.assertEqual(jobs["pr-gate"]["needs"], "cancel-stale-ppu-runs")
        for target in BRANCHES:
            self.assertIn("!cancelled()", jobs[target]["if"])
            self.assertIn("needs.pr-gate.result == 'success'", jobs[target]["if"])
        for result in ("failure", "cancelled"):
            self.assertFalse(
                self.routing(action="synchronize", cancellation=result)["gate"]
            )
        for action in (
            "opened",
            "reopened",
            "ready_for_review",
            "labeled",
            "unlabeled",
        ):
            self.assertFalse(self.routing(action=action)["cancel"])
        self.assertFalse(self.routing(action="synchronize", legacy_call=True)["cancel"])
        for event in ("workflow_dispatch", "workflow_call"):
            self.assertFalse(self.routing(event=event, action="synchronize")["cancel"])

    def test_node_subprocess_environment_is_isolated(self):
        with mock.patch.dict(
            os.environ,
            {
                "NODE_OPTIONS": "--ppu-test-invalid-option",
                "PPU_TEST_SENTINEL": "excluded",
            },
        ):
            with mock.patch.object(subprocess, "run", wraps=subprocess.run) as run:
                self.assertTrue(self.routing()["gate"])
            self.assertEqual(run.call_args.kwargs["env"], {"PATH": os.environ["PATH"]})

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
                lifecycle = action in ("synchronize", "converted_to_draft")
                self.assertEqual(result["gate"], not lifecycle)
                self.assertEqual(result["v100"], not lifecycle)
                self.assertEqual(result["finish_if"], not lifecycle)
                self.assertEqual(
                    result["finish"],
                    "ignored-ppu-dispatch-finish"
                    if lifecycle
                    else "pr-test-ppu-finish",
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
                self.assertFalse(result["finish_if"])
                self.assertIn("ignored-label-10", result["group"])
                self.assertEqual(result["finish"], "ignored-ppu-dispatch-finish")

    def test_denied_approval_and_unsupported_performance_target(self):
        for label in ("run-ci-ppu", "run-ci-ppu-e2e-perf"):
            for branch in (*BRANCHES.values(), "unknown"):
                result = self.routing(label, branch=branch, approved="false")
                self.assertFalse(result["v100"])
                self.assertFalse(result["v0523"])
            for gate in ("failure", "cancelled"):
                result = self.routing(label, gate=gate)
                self.assertTrue(result["finish_if"])
                self.assertFalse(result["v100"])
                self.assertFalse(result["v0523"])
        for action in ("labeled", "unlabeled"):
            perf = self.routing(
                "run-ci-ppu-e2e-perf", action=action, branch="release/v0.5.23"
            )
            self.assertFalse(perf["v100"])
            self.assertFalse(perf["v0523"])
        self.assertTrue(self.routing(branch="release/v0.5.23")["v0523"])
        self.assertNotIn(
            "ppu_lane", self.workflows["pr"]["jobs"]["release-v0523"]["with"]
        )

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
        script = self.workflows["pr"]["jobs"]["pr-test-ppu-finish"]["steps"][1]["with"][
            "script"
        ]
        self.assertIn("lane: process.env.PPU_LANE", script)
        self.assertIn("runAttempt: Number(process.env.PPU_RUN_ATTEMPT)", script)

    def test_missing_value_is_detected_on_its_own_event(self):
        for name, event, prop, required in (
            ("pr", "pull_request_target", "types", "synchronize"),
            ("nightly", "pull_request_target", "types", "synchronize"),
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

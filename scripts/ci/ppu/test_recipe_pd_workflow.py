# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression checks for performance routing through Recipe CI."""

import copy
import fnmatch
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import recipe_publish
import recipe_select
import yaml

ROOT = Path(__file__).resolve().parents[3]
MODEL = "deepseek-v4.1-flash-1017"
SHA = "a" * 40


def workflow(name):
    return yaml.load(
        (ROOT / ".github/workflows" / name).read_text(encoding="utf-8"),
        Loader=yaml.BaseLoader,
    )


def step(job, step_id):
    return next(item for item in job["steps"] if item.get("id") == step_id)


class Expression:
    """Evaluate only the GitHub expression subset used by the caller tests."""

    TOKEN = re.compile(
        r"\s*(&&|\|\||==|!=|[!(),]|'(?:''|[^'])*'|[A-Za-z_][A-Za-z0-9_.-]*|[0-9]+)"
    )
    PRECEDENCE = {"||": 1, "&&": 2, "==": 3, "!=": 3}

    def __init__(self, source, context):
        self.context = context
        self.tokens = []
        source = source.strip()
        while source:
            match = self.TOKEN.match(source)
            if not match:
                raise ValueError(f"Unsupported expression: {source}")
            self.tokens.append(match[1])
            source = source[match.end() :].lstrip()
        self.tokens.append(None)
        self.index = 0

    def take(self, expected=None):
        token = self.tokens[self.index]
        if expected is not None and token != expected:
            raise ValueError(f"Expected {expected}, got {token}")
        self.index += 1
        return token

    def parse(self, precedence=1):
        token = self.take()
        if token == "!":
            value = not self.parse(4)
        elif token == "(":
            value = self.parse()
            self.take(")")
        elif token.startswith("'"):
            value = token[1:-1].replace("''", "'")
        elif token in ("true", "false", "null"):
            value = {"true": True, "false": False, "null": None}[token]
        elif token.isdigit():
            value = int(token)
        elif self.tokens[self.index] == "(":
            self.take("(")
            args = []
            if self.tokens[self.index] != ")":
                args.append(self.parse())
                while self.tokens[self.index] == ",":
                    self.take(",")
                    args.append(self.parse())
            self.take(")")
            functions = {
                "always": lambda: True,
                "cancelled": lambda: self.context.get("cancelled", False),
                "fromjson": json.loads,
                "tojson": json.dumps,
                "format": lambda template, *items: template.format(*items),
                "contains": lambda items, item: (
                    item.casefold() in items.casefold()
                    if isinstance(items, str)
                    else item.casefold() in [entry.casefold() for entry in items]
                ),
                "startswith": lambda value, prefix: value.casefold().startswith(
                    prefix.casefold()
                ),
            }
            value = functions[token.lower()](*args)
        else:
            value = self.context
            for part in token.split("."):
                value = value.get(part, "") if isinstance(value, dict) else ""
        while self.PRECEDENCE.get(self.tokens[self.index], 0) >= precedence:
            operator = self.take()
            right = self.parse(self.PRECEDENCE[operator] + 1)
            if operator == "&&":
                value = right if value else value
            elif operator == "||":
                value = value if value else right
            else:
                left = value.casefold() if isinstance(value, str) else value
                right = right.casefold() if isinstance(right, str) else right
                value = (left == right) == (operator == "==")
        return value

    def evaluate(self):
        value = self.parse()
        if self.tokens[self.index] is not None:
            raise ValueError(f"Unconsumed tokens: {self.tokens[self.index :]}")
        return value


def expression(source, context):
    return Expression(source, context).evaluate()


def rendered(source, context):
    def text(value):
        if isinstance(value, bool):
            return str(value).lower()
        return "" if value is None else str(value)

    return re.sub(
        r"\$\{\{(.*?)\}\}",
        lambda match: text(expression(match[1], context)),
        source,
        flags=re.DOTALL,
    )


def job_context(job, context, needs):
    # GitHub exposes only direct dependencies in a job's needs context.
    dependencies = job.get("needs", [])
    if isinstance(dependencies, str):
        dependencies = [dependencies]
    return {
        **context,
        "needs": {key: needs.get(key, {}) for key in dependencies},
    }


def job_enabled(job, context, needs):
    context = job_context(job, context, needs)
    condition = job.get("if", "true")
    if not re.search(r"\b(always|cancelled|success|failure)\(", condition):
        if context.get("cancelled") or any(
            item.get("result") != "success" for item in context["needs"].values()
        ):
            return False
    return bool(expression(condition, context))


def run_step(item, context):
    env = {key: rendered(value, context) for key, value in item.get("env", {}).items()}
    return subprocess.run(
        ["bash", "-e", "-o", "pipefail", "-c", item["run"]],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=5,
    )


LANES = {
    "fast_sanity": ("pr-gate", "ppu-fast-sanity", "pr-test-ppu-finish"),
    "e2e-perf": ("pr-gate-perf", "ppu-e2e-perf", "pr-test-ppu-e2e-perf-finish"),
}


def caller_context(label="", action="labeled", event="pull_request_target", **inputs):
    github = {
        "event_name": event,
        "event": {"action": action, "label": {"name": label}},
        "run_id": 101,
        "ref": "refs/heads/release/test",
        "base_ref": "release/test",
        "sha": SHA,
        "repository": "t-head/sglang-for-sail",
    }
    if event == "pull_request_target":
        github["event"]["pull_request"] = {
            "number": 42,
            "head": {"sha": SHA},
            "labels": [{"name": "run-ci-ppu"}, {"name": "run-ci-ppu-e2e-perf"}],
        }
    return {"github": github, "inputs": inputs}


class NightlyPerformanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nightly = workflow("nightly-test-ppu.yml")

    def test_scheduled_performance_uses_a_separate_queue_from_the_dispatcher(self):
        context = caller_context(event="schedule", tier="e2e_perf")
        group = rendered(self.nightly["concurrency"]["group"], context)
        self.assertNotEqual(group, "sglang-ppu-nightly-pd-perf")

    def test_single_node_display_name_matches_effective_tier(self):
        job = self.nightly["jobs"]["recipe-sanity"]
        for requested, effective, name in (
            ("model_sanity", "e2e_perf", "E2E Performance"),
            ("e2e_perf", "e2e_perf", "E2E Performance"),
            ("fast_sanity", "fast_sanity", "Fast Sanity"),
            ("model_sanity", "model_sanity", "Model Sanity"),
            ("light_perf", "light_perf", "Light Performance"),
            ("ppu_unit_test", "unit_test", "PPU Unit Tests"),
        ):
            with self.subTest(requested=requested, effective=effective):
                context = {
                    "inputs": {"tier": requested},
                    "needs": {"plan": {"outputs": {"tier": effective}}},
                    "matrix": {"model": MODEL},
                }
                self.assertEqual(rendered(job["name"], context), f"{name} ({MODEL})")

    def test_recipe_timeouts_match_effective_tier(self):
        for requested, tier, single, multi in (
            ("fast_sanity", "e2e_perf", 360, 360),
            ("light_perf", "e2e_perf", 360, 360),
            ("ppu_unit_test", "e2e_perf", 360, 360),
            ("fast_sanity", "fast_sanity", 135, 195),
            ("light_perf", "light_perf", 140, 360),
            ("ppu_unit_test", "unit_test", 110, 360),
            ("model_sanity", "model_sanity", 360, 360),
        ):
            needs = {"plan": {"outputs": {"tier": tier}}}
            for job_id, model, expected in (
                ("recipe-sanity", MODEL, single),
                ("recipe-sanity-810e", MODEL, single),
                (
                    "recipe-sanity-810e",
                    "glm-5.3-flash-810e-w8a8",
                    180 if tier == "fast_sanity" else single,
                ),
                ("recipe-sanity-multinode", MODEL, multi),
            ):
                with self.subTest(
                    requested=requested, tier=tier, job=job_id, model=model
                ):
                    job = self.nightly["jobs"][job_id]
                    context = job_context(
                        job,
                        {"inputs": {"tier": requested}, "matrix": {"model": model}},
                        needs,
                    )
                    self.assertEqual(
                        rendered(job["timeout-minutes"], context), str(expected)
                    )

    def test_single_node_host_access_is_performance_only(self):
        job = self.nightly["jobs"]["recipe-sanity"]
        key = "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"
        self.assertEqual(job["env"][key], "false")
        for tier, expected in (
            ("e2e_perf", "true"),
            ("fast_sanity", "false"),
            ("model_sanity", "false"),
        ):
            context = {"needs": {"plan": {"outputs": {"tier": tier}}}}
            self.assertEqual(
                rendered(step(job, "prepare")["env"][key], context), expected
            )
        context = caller_context(event="schedule", tier="e2e_perf")
        for approved in ("true", "false"):
            needs = {
                "pr-gate": {
                    "result": "success",
                    "outputs": {"approved": approved, "sha": SHA},
                },
                "pr-gate-multinode": {
                    "result": "success",
                    "outputs": {"approved": "false"},
                },
            }
            self.assertEqual(
                job_enabled(self.nightly["jobs"]["plan"], context, needs),
                approved == "true",
            )


class PerformanceWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nightly = workflow("nightly-test-ppu.yml")
        cls.pr = workflow("pr-test-ppu.yml")

    def caller_needs(self, context, *, filter_outputs=None):
        jobs = self.pr["jobs"]
        needs = {name: {"result": "skipped", "outputs": {}} for name in jobs}
        validation = run_step(jobs["lane-validation"]["steps"][0], context)
        needs["lane-validation"]["result"] = (
            "success" if validation.returncode == 0 else "failure"
        )
        for gate, execution, _ in LANES.values():
            if job_enabled(jobs[gate], context, needs):
                needs[gate] = {
                    "result": "success",
                    "outputs": {"approved": "true", "sha": SHA},
                }
        if job_enabled(jobs["check-changes"], context, needs):
            check_context = job_context(jobs["check-changes"], context, needs)
            check_context["steps"] = {
                "filter": {
                    "outputs": filter_outputs
                    if filter_outputs is not None
                    else {"ppu": "true"}
                }
            }
            needs["check-changes"] = {
                "result": "success",
                "outputs": {
                    "ppu": rendered(
                        jobs["check-changes"]["outputs"]["ppu"], check_context
                    ),
                    "source-sha": SHA,
                },
            }
            for key in ("ppu-ci-selftest", "ppu-build", "ppu-cluster-config"):
                needs[key]["result"] = "success"
            if context["inputs"].get("preflight_only"):
                needs["ppu-build"]["result"] = "skipped"
            executions = {
                execution: "sanity-result" for _, execution, _ in LANES.values()
            }
            executions.update(
                {
                    "cpu-unit-test": "result",
                    "ppu-unit-test": "sanity-result",
                    "ppu-light-perf": "sanity-result",
                }
            )
            for execution, result_output in executions.items():
                if job_enabled(jobs[execution], context, needs):
                    needs[execution] = {
                        "result": "success",
                        "outputs": {result_output: "success"},
                    }
        return needs

    def finish_result(self, finish, context, needs):
        job = self.pr["jobs"][finish]
        return run_step(job["steps"][0], job_context(job, context, needs))

    def test_dispatch_default_and_collection_to_tier(self):
        inputs = self.nightly["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(inputs["collection"]["default"], "ptg")
        self.assertEqual(inputs["collection"]["options"], ["ptg", "e2e_perf"])
        for collection, tier, expected in (
            ("ptg", "", "model_sanity"),
            ("ptg", "model_sanity", "model_sanity"),
            ("ptg", "light_perf", "light_perf"),
            ("ptg", "ppu_unit_test", "unit_test"),
            ("ptg", "cpu_unit_test", "cpu_unit_test"),
            ("e2e_perf", "model_sanity", "e2e_perf"),
            ("e2e_perf", "light_perf", "e2e_perf"),
            ("e2e_perf", "ppu_unit_test", "e2e_perf"),
            ("e2e_perf", "cpu_unit_test", "e2e_perf"),
        ):
            with self.subTest(collection=collection, tier=tier):
                self.assertEqual(
                    rendered(
                        self.nightly["env"]["TIER"],
                        {"inputs": {"collection": collection, "tier": tier}},
                    ),
                    expected,
                )
        call = self.nightly["on"]["workflow_call"]["inputs"]
        self.assertEqual(call["tier"]["default"], "model_sanity")
        self.assertNotIn("collection", call)

    def test_effective_dispatch_tier_controls_dependencies(self):
        jobs = self.nightly["jobs"]
        for collection in ("ptg", "e2e_perf"):
            for tier in (
                "model_sanity",
                "light_perf",
                "ppu_unit_test",
                "cpu_unit_test",
            ):
                context = caller_context(
                    event="workflow_dispatch", collection=collection, tier=tier
                )
                effective = rendered(self.nightly["env"]["TIER"], context)
                context["env"] = {"TIER": effective}
                needs = {
                    "plan": {
                        "result": "success",
                        "outputs": {"tier": effective},
                    }
                }
                with self.subTest(collection=collection, tier=tier):
                    self.assertEqual(
                        job_enabled(jobs["pr-gate"], context, {}),
                        effective != "cpu_unit_test",
                    )
                    self.assertEqual(
                        job_enabled(jobs["cpu-unit-test"], context, {}),
                        effective == "cpu_unit_test",
                    )
                    self.assertEqual(
                        job_enabled(jobs["evalscope-wheels"], context, needs),
                        effective == "model_sanity",
                    )
                    for item in jobs["plan"]["steps"]:
                        if "offline test dependencies" in item.get("name", ""):
                            self.assertEqual(
                                expression(item["if"], context),
                                effective == "unit_test",
                            )

    def test_plan_and_runtime_admit_each_ppu_tier_but_reject_old_perf_tier(self):
        sources = [step(self.nightly["jobs"]["plan"], "plan")["run"]]
        sources += [
            (ROOT / "scripts/ci/ppu" / filename).read_text()
            for filename in ("run_recipe_pod.sh", "recipe_container.sh")
        ]
        for source in sources:
            match = re.search(r"case .* in (fast_sanity[^)]*)\)", source)
            self.assertIsNotNone(match)
            for tier, expected in (
                ("fast_sanity", 0),
                ("model_sanity", 0),
                ("e2e_perf", 0),
                ("light_perf", 0),
                ("unit_test", 0),
                ("e2e-perf", 2),
            ):
                with self.subTest(tier=tier, source=sources.index(source)):
                    result = subprocess.run(
                        [
                            "bash",
                            "-c",
                            f'case "$TIER" in {match[1]}) ;; *) exit 2 ;; esac',
                        ],
                        env={"TIER": tier, "PATH": os.environ["PATH"]},
                        capture_output=True,
                        timeout=5,
                    )
                    self.assertEqual(result.returncode, expected)

    def test_auxiliary_workloads_follow_only_fast_approval(self):
        jobs = self.pr["jobs"]
        for lane, (gate, _, finish) in LANES.items():
            context = caller_context(jobs[gate]["with"]["label"], ppu_lane=lane)
            needs = self.caller_needs(context)
            for auxiliary in ("cpu-unit-test", "ppu-unit-test", "ppu-light-perf"):
                with self.subTest(lane=lane, auxiliary=auxiliary):
                    self.assertEqual(
                        job_enabled(jobs[auxiliary], context, needs),
                        lane == "fast_sanity",
                    )
                    missing_output = {
                        **needs,
                        auxiliary: {**needs[auxiliary], "outputs": {}},
                    }
                    self.assertEqual(
                        self.finish_result(finish, context, missing_output).returncode
                        == 0,
                        lane == "e2e-perf",
                    )

    def test_release_push_checks_only_changes_in_that_push(self):
        jobs = self.pr["jobs"]
        inputs = step(jobs["check-changes"], "filter")["with"]
        filters = yaml.safe_load(inputs["filters"])
        release = "refs/heads/release/v1.0.0"
        for path, ref, protected, expected in (
            ("sgl-kernel/csrc/example.cu", release, True, True),
            ("python/sglang/srt/model_executor/model_runner.py", release, True, True),
            ("README.md", release, True, False),
            ("sgl-kernel/csrc/example.cu", release, False, False),
            ("sgl-kernel/csrc/example.cu", "refs/heads/main", True, False),
        ):
            with self.subTest(path=path, ref=ref, protected=protected):
                context = caller_context(event="push")
                context["github"].update(ref=ref, ref_protected=protected)
                before = "b" * 40
                context["github"]["event"]["before"] = before
                pinned = ref == release and protected
                self.assertEqual(
                    rendered(inputs["base"], context), before if pinned else ""
                )
                self.assertEqual(
                    rendered(inputs["ref"], context), SHA if pinned else ""
                )
                outputs = {
                    name: str(
                        any(fnmatch.fnmatchcase(path, pat) for pat in patterns)
                    ).lower()
                    for name, patterns in filters.items()
                }
                needs = self.caller_needs(context, filter_outputs=outputs)
                for job in ("ppu-fast-sanity", "ppu-light-perf"):
                    self.assertEqual(job_enabled(jobs[job], context, needs), expected)

    def test_light_perf_push_routing_and_required_result(self):
        caller = self.pr["jobs"]["ppu-light-perf"]
        gate = self.nightly["jobs"]["pr-gate"]
        finish = "pr-test-ppu-finish"
        for ref, protected, expected in (
            ("refs/heads/release/v1.0.0", True, True),
            ("refs/heads/release/v1.0.0", False, False),
            ("refs/heads/main", True, False),
            ("refs/heads/topic/test", True, False),
            ("refs/tags/release/v1.0.0", True, False),
        ):
            with self.subTest(ref=ref, protected=protected):
                context = caller_context(event="push")
                context["github"].update(ref=ref, ref_protected=protected)
                needs = self.caller_needs(context)
                self.assertEqual(job_enabled(caller, context, needs), expected)
                self.assertEqual(needs["ppu-unit-test"]["result"], "skipped")
                for tier, enabled in (
                    ("light_perf", expected),
                    ("ppu_unit_test", False),
                ):
                    nested = {**context, "inputs": {"tier": tier}}
                    self.assertEqual(job_enabled(gate, nested, {}), enabled)
                self.assertEqual(
                    self.finish_result(finish, context, needs).returncode, 0
                )
                needs["ppu-light-perf"] = {"result": "skipped", "outputs": {}}
                self.assertEqual(
                    self.finish_result(finish, context, needs).returncode != 0, expected
                )
                needs["pr-gate"]["outputs"]["approved"] = "false"
                self.assertFalse(job_enabled(caller, context, needs))

    def test_single_perf_owner_shares_build_and_preserves_sanity(self):
        jobs = self.pr["jobs"]
        perf = jobs["ppu-e2e-perf"]
        fast = jobs["ppu-fast-sanity"]
        self.assertEqual(perf["uses"], fast["uses"])
        self.assertEqual(perf["with"]["tier"], "e2e_perf")
        for key in ("ref", "skip_wheel_build", "wheel_artifact_id"):
            self.assertEqual(perf["with"][key], fast["with"][key])
        self.assertEqual(perf["permissions"], fast["permissions"])
        self.assertEqual(perf["secrets"], fast["secrets"])
        self.assertEqual(jobs["pr-gate-perf"]["with"]["label"], "run-ci-ppu-e2e-perf")
        self.assertIn(
            "github.event.label.name == 'run-ci-ppu-e2e-perf'",
            jobs["pr-gate-perf"]["if"],
        )
        self.assertNotIn("e2e_perf", fast["with"]["tier"])
        self.assertNotIn(
            "e2e_perf", self.nightly["jobs"]["pr-gate"]["if"].split("fromJSON")[1]
        )
        self.assertIn(
            "needs.pr-gate-perf.outputs.sha == needs.check-changes.outputs.source-sha",
            perf["if"],
        )
        for name in ("ppu-ci-selftest", "ppu-build", "ppu-cluster-config"):
            self.assertIn("!cancelled()", jobs[name]["if"])
        for event in ("labeled", "synchronize", "reopened"):
            self.assertIn(event, self.pr["on"]["pull_request_target"]["types"])

    def test_both_label_orders_keep_active_lane_and_check_independent(self):
        jobs = self.pr["jobs"]
        self.assertEqual(self.pr["concurrency"]["cancel-in-progress"], "true")
        for order in (tuple(LANES), tuple(reversed(LANES))):
            for reusable in (False, True):
                active = {}
                for index, lane in enumerate(order):
                    with self.subTest(order=order, reusable=reusable, lane=lane):
                        gate, execution, finish = LANES[lane]
                        label = jobs[gate]["with"]["label"]
                        context = caller_context(
                            label,
                            **({"ppu_lane": lane, "ref": SHA} if reusable else {}),
                        )
                        context["github"]["run_id"] += index
                        # The second label arrives while the first run is still active.
                        context["github"]["event"]["pull_request"]["labels"] = [
                            {"name": jobs[LANES[item][0]]["with"]["label"]}
                            for item in order[: index + 1]
                        ]
                        group = rendered(self.pr["concurrency"]["group"], context)
                        self.assertNotIn(
                            group, active, "Second label cancels first lane"
                        )
                        needs = self.caller_needs(context)
                        for candidate, (
                            other_gate,
                            other_execution,
                            other_finish,
                        ) in LANES.items():
                            own = candidate == lane
                            self.assertEqual(
                                job_enabled(jobs[other_gate], context, needs), own
                            )
                            self.assertEqual(
                                job_enabled(jobs[other_execution], context, needs), own
                            )
                            self.assertEqual(
                                job_enabled(jobs[other_finish], context, needs), own
                            )
                        check_name = rendered(jobs[finish]["name"], context)
                        self.assertEqual(check_name, finish)
                        self.assertEqual(
                            self.finish_result(finish, context, needs).returncode, 0
                        )
                        active[group] = check_name
                self.assertEqual(
                    set(active.values()), {item[2] for item in LANES.values()}
                )

    def test_default_nonlabel_and_reusable_lane_gates(self):
        call_input = self.pr["on"]["workflow_call"]["inputs"]["ppu_lane"]
        self.assertEqual(call_input["type"], "string")
        self.assertEqual(call_input["default"], "fast_sanity")
        cases = [
            (caller_context(action=action), "fast_sanity")
            for action in ("opened", "synchronize", "reopened", "ready_for_review")
        ]
        cases += [
            (caller_context(action="synchronize", ppu_lane=lane), lane)
            for lane in LANES
        ]
        cases += [
            (caller_context(event=event, action=""), "fast_sanity")
            for event in ("push", "workflow_dispatch")
        ]
        for context, lane in cases:
            with self.subTest(context=context, lane=lane):
                needs = self.caller_needs(context)
                for candidate, (gate, execution, finish) in LANES.items():
                    own = candidate == lane
                    for job in (gate, execution, finish):
                        self.assertEqual(
                            job_enabled(self.pr["jobs"][job], context, needs), own
                        )
                    if own:
                        if lane == "e2e-perf":
                            self.assertEqual(execution, "ppu-e2e-perf")
                            self.assertEqual(
                                rendered(
                                    self.pr["jobs"][execution]["with"]["tier"],
                                    job_context(
                                        self.pr["jobs"][execution], context, needs
                                    ),
                                ),
                                "e2e_perf",
                            )
                        self.assertEqual(
                            self.finish_result(finish, context, needs).returncode, 0
                        )
        context = caller_context(event="workflow_dispatch", ppu_lane="e2e-perf")
        needs = self.caller_needs(context)
        for gate, execution, finish in LANES.values():
            for job in (gate, execution, finish):
                self.assertFalse(job_enabled(self.pr["jobs"][job], context, needs))

    def test_invalid_input_and_explicit_label_mismatch_are_rejected(self):
        cases = [
            caller_context(label, ppu_lane=lane)
            for label, lane in (
                ("run-ci-ppu", "e2e-perf"),
                ("run-ci-ppu-e2e-perf", "fast_sanity"),
                ("run-ci-ppu", "model_sanity"),
                ("run-ci-ppu-e2e-perf", "typo"),
                ("run-ci-ppu", "FAST_SANITY"),
                ("run-ci-ppu", ""),
                ("run-ci-ppu-e2e-perf", None),
            )
        ]
        cases.append(caller_context(action="synchronize", ppu_lane="typo"))
        for context in cases:
            with self.subTest(context=context):
                needs = self.caller_needs(context)
                self.assertEqual(needs["lane-validation"]["result"], "failure")
                for gate, execution, finish in LANES.values():
                    self.assertFalse(job_enabled(self.pr["jobs"][gate], context, needs))
                    self.assertFalse(
                        job_enabled(self.pr["jobs"][execution], context, needs)
                    )
                    if job_enabled(self.pr["jobs"][finish], context, needs):
                        self.assertNotEqual(
                            self.finish_result(finish, context, needs).returncode, 0
                        )

    def test_ignored_labels_do_not_cancel_or_complete_either_lane(self):
        lane_groups = {
            rendered(
                self.pr["concurrency"]["group"],
                caller_context(self.pr["jobs"][gate]["with"]["label"]),
            )
            for gate, _, _ in LANES.values()
        }
        for lane in (None, *LANES):
            context = caller_context(
                "documentation", **({"ppu_lane": lane} if lane else {})
            )
            needs = self.caller_needs(context)
            group = rendered(self.pr["concurrency"]["group"], context)
            self.assertIn("ignored-label-101", group)
            self.assertNotIn(group, lane_groups)
            context["github"]["run_id"] += 1
            self.assertNotEqual(
                group, rendered(self.pr["concurrency"]["group"], context)
            )
            for gate, execution, finish in LANES.values():
                for job in (gate, execution, finish):
                    self.assertFalse(job_enabled(self.pr["jobs"][job], context, needs))

    def test_legacy_model_and_preflight_preserve_separate_run_modes(self):
        jobs = self.pr["jobs"]
        groups = set()
        for inputs, tier in (
            ({}, "fast_sanity"),
            ({"run_model_sanity": True}, "model_sanity"),
            ({"preflight_only": True}, "cluster_preflight"),
            ({"run_legacy_sanity": True}, None),
        ):
            context = caller_context(event="workflow_dispatch", **inputs)
            needs = self.caller_needs(context)
            group = rendered(self.pr["concurrency"]["group"], context)
            if not inputs.get("preflight_only"):
                self.assertNotIn(group, groups)
                groups.add(group)
            fast = jobs["ppu-fast-sanity"]
            self.assertEqual(job_enabled(fast, context, needs), tier is not None)
            self.assertFalse(job_enabled(jobs["pr-gate-perf"], context, needs))
            if tier is None:
                self.assertTrue(job_enabled(jobs["ppu-legacy-sanity"], context, needs))
                self.assertFalse(
                    job_enabled(jobs["pr-test-ppu-finish"], context, needs)
                )
                self.assertEqual(
                    rendered(jobs["pr-test-ppu-finish"]["name"], context),
                    "legacy-only-pr-test-ppu-finish",
                )
            else:
                self.assertEqual(rendered(fast["with"]["tier"], context), tier)
                self.assertEqual(
                    self.finish_result("pr-test-ppu-finish", context, needs).returncode,
                    0,
                )
        self.assertEqual(len(groups), 3)

    def test_each_execution_requires_its_fresh_approved_sha(self):
        for lane, (gate, execution, _) in LANES.items():
            context = caller_context(
                self.pr["jobs"][gate]["with"]["label"], ppu_lane=lane
            )
            for approved, sha in (("false", SHA), ("true", "b" * 40), ("true", "")):
                needs = self.caller_needs(context)
                needs[gate]["outputs"].update(approved=approved, sha=sha)
                with self.subTest(lane=lane, approved=approved, sha=sha):
                    self.assertFalse(
                        job_enabled(self.pr["jobs"][execution], context, needs)
                    )

    def test_selector_canonical_1p1d_and_safe_invalid_entry(self):
        self.assertEqual(
            recipe_select.select("e2e_perf"),
            {"include": [{"model": MODEL, "ppu_count": 8}]},
        )
        with mock.patch.object(
            recipe_select,
            "resolve_recipe",
            side_effect=ValueError("private raw command"),
        ):
            selected = recipe_select.select("e2e_perf", MODEL)
        self.assertEqual(
            selected, {"include": [{"model": MODEL, "validation_error": True}]}
        )
        self.assertNotIn("private", json.dumps(selected))

    def test_pr_plan_routes_single_and_multi_node_with_the_approved_sha_and_wheel(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        matrix = recipe_select.select("e2e_perf")
        multi_node = {"model": "synthetic-pd", "ppu_count": 8, "nnodes": 3}
        matrix["include"].append(multi_node)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            (scripts / "recipe_image.py").write_text(
                "# Input validation is mocked.\n", encoding="utf-8"
            )
            (scripts / "recipe_select.py").write_text(
                "import os, sys\n"
                "assert sys.argv[1] == os.environ['TIER']\n"
                "assert '--topology' not in sys.argv\n"
                "print(os.environ['TEST_MATRIX'])\n",
                encoding="utf-8",
            )
            (root / "git").write_text(
                f"#!/bin/sh\nprintf '%s\\n' '{SHA}'\n", encoding="utf-8"
            )
            (root / "git").chmod(0o700)
            out = root / "out"
            env = {
                **os.environ,
                "PATH": f"{root}:{os.environ['PATH']}",
                "TIER": "e2e_perf",
                "APPROVED_SHA": SHA,
                "MULTINODE_APPROVED": "false",
                "MULTINODE_APPROVED_SHA": "",
                "INPUT_REF": "",
                "INPUT_TARGET_REF": "",
                "MODEL_FILTER": "",
                "HARDWARE_FILTER": "",
                "IMAGE_TAG": "",
                "IMAGE_DIGEST": "",
                "PR_HEAD": SHA,
                "PR_NUMBER": "",
                "EVENT_NAME": "pull_request_target",
                "EVENT_ACTION": "labeled",
                "TRIGGER_LABEL": "run-ci-ppu-e2e-perf",
                "SKIP_BUILD": "true",
                "WHEEL_ID": "123",
                "WHEEL_RUN": "",
                "GITHUB_RUN_ID": "456",
                "GITHUB_OUTPUT": str(out),
                "TEST_MATRIX": json.dumps(matrix),
            }

            def run_plan(**updates):
                out.unlink(missing_ok=True)
                return subprocess.run(
                    ["bash", "-c", run],
                    cwd=root,
                    env={**env, **updates},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )

            result = run_plan()
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
            self.assertEqual(outputs["tier"], "e2e_perf")
            self.assertEqual(outputs["source"], SHA)
            self.assertEqual(outputs["artifact"], "123")
            self.assertEqual(outputs["run_id"], "456")
            self.assertEqual(outputs["skip_wheel_install"], "false")
            self.assertEqual(
                json.loads(outputs["multinode_models"])["include"], [multi_node]
            )
            self.assertEqual(
                json.loads(outputs["models"])["include"],
                [{"model": MODEL, "ppu_count": 8}],
            )
            for update in (
                {"APPROVED_SHA": "b" * 40},
                {"APPROVED_SHA": ""},
                {"TIER": "model_sanity", "MODEL_FILTER": MODEL},
                {"TIER": "e2e-perf"},
            ):
                result = subprocess.run(
                    ["bash", "-c", run],
                    cwd=root,
                    env={**env, **update},
                    capture_output=True,
                    timeout=10,
                )
                self.assertNotEqual(
                    result.returncode, 0, (update, result.stdout, result.stderr)
                )

            manual = {
                "PR_HEAD": "",
                "EVENT_NAME": "workflow_dispatch",
                "EVENT_ACTION": "",
                "MANUAL_TARGET_E2E": "true",
                "INPUT_TARGET_REF": SHA,
                "IMAGE_TAG": "pinned-image",
                "MODEL_FILTER": MODEL,
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
            }
            result = run_plan(**{**manual, "INPUT_TARGET_REF": "c" * 40})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not match the approved source", result.stderr)

            result = run_plan(**manual)
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
            self.assertEqual(outputs["source"], SHA)
            self.assertEqual(outputs["no_perf_cases"], "true")
            self.assertEqual(outputs["skip_wheel_install"], "true")
            self.assertEqual(json.loads(outputs["all_models"]), {"include": []})
            self.assertIn("no matching e2e_perf policy", (root / "summary").read_text())

            policies = root / "test/ppu/policy/models"
            policies.mkdir(parents=True)
            policy = policies / f"{MODEL}.yaml"
            policy.write_text("tiers: {e2e_perf: {}, e2e_perf: {}}\n")
            result = run_plan(**manual)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Duplicate keys", result.stderr)
            policy.write_text("tiers: {e2e_perf: {}}\n")
            result = run_plan(**manual, TEST_MATRIX='{"include": []}')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("No models selected", result.stderr)

            result = run_plan(**manual, WHEEL_ID="")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "Build the target wheel or supply its wheel artifact", result.stderr
            )
            result = run_plan(**manual)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("\nskip_wheel_install=false\n", out.read_text())

            result = run_plan(
                **manual,
                WHEEL_ID="",
                TEST_MATRIX=json.dumps(
                    {"include": [{**multi_node, "generate_only": True}]}
                ),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("\nskip_wheel_install=true\n", out.read_text())

    def test_plan_selects_upstream_workloads_without_evaluator(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        light_matrix = recipe_select.select("light_perf", "qwen3.8-27b")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            (scripts / "recipe_image.py").write_text("pass\n", encoding="utf-8")
            (scripts / "recipe_select.py").write_text(
                "import sys\n"
                "assert sys.argv[1] == 'light_perf'\n"
                f"print({json.dumps(light_matrix)!r})\n",
                encoding="utf-8",
            )
            (scripts / "run_unit_suite.sh").write_text("exit 0\n", encoding="utf-8")
            (root / "git").write_text(
                f"#!/bin/sh\nprintf '%s\\n' '{SHA}'\n", encoding="utf-8"
            )
            (root / "git").chmod(0o700)
            out = root / "out"
            env = {
                "PATH": f"{root}:{os.environ['PATH']}",
                "APPROVED_SHA": SHA,
                "MULTINODE_APPROVED": "false",
                "MULTINODE_APPROVED_SHA": "",
                "INPUT_REF": "",
                "INPUT_TARGET_REF": "",
                "MODEL_FILTER": "",
                "HARDWARE_FILTER": "",
                "IMAGE_TAG": "",
                "IMAGE_DIGEST": "",
                "PR_HEAD": "",
                "PR_NUMBER": "",
                "EVENT_NAME": "workflow_dispatch",
                "EVENT_ACTION": "",
                "TRIGGER_LABEL": "",
                "SKIP_BUILD": "true",
                "WHEEL_ID": "123",
                "WHEEL_RUN": "",
                "GITHUB_RUN_ID": "456",
                "GITHUB_OUTPUT": str(out),
            }
            for tier, width in (("light_perf", 1), ("unit_test", 4)):
                with self.subTest(tier=tier):
                    result = subprocess.run(
                        ["bash", "-e", "-o", "pipefail", "-c", run],
                        cwd=root,
                        env={**env, "TIER": tier},
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    outputs = dict(
                        line.split("=", 1) for line in out.read_text().splitlines()
                    )
                    self.assertEqual(outputs["tier"], tier)
                    self.assertEqual(outputs["source"], SHA)
                    self.assertEqual(outputs["has_single_node"], "true")
                    self.assertEqual(outputs["has_multi_node"], "false")
                    matrix = json.loads(outputs["all_models"])
                    self.assertEqual(len(matrix["include"]), width)
                    if tier == "light_perf":
                        self.assertEqual(matrix, light_matrix)
                    else:
                        self.assertEqual(
                            {item["board"] for item in matrix["include"]},
                            {"ZW-M890P", "OAM-810E"},
                        )
                    out.unlink()

    def test_existing_multinode_slot_eval_skip_and_checked_public_only(self):
        jobs = self.nightly["jobs"]
        multi = jobs["recipe-sanity-multinode"]
        self.assertIn("'E2E Performance'", multi["name"])
        self.assertIn(
            "${{ matrix.nnodes }}x${{ matrix.ppu_count || 8 }}", multi["name"]
        )
        self.assertEqual(multi["strategy"]["max-parallel"], "1")
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes || 2 }}")
        self.assertEqual(
            multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count || 8 }}"
        )
        self.assertEqual(multi["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "true")
        self.assertEqual(multi["runs-on"], jobs["recipe-sanity"]["runs-on"])
        self.assertIn("needs.plan.outputs.tier == 'e2e_perf'", multi["if"])
        self.assertIn(
            "needs.pr-gate-multinode.outputs.sha == needs.plan.outputs.source-sha",
            multi["if"],
        )
        self.assertIn(
            "needs.plan.outputs.tier == 'model_sanity'", jobs["evalscope-wheels"]["if"]
        )
        for name in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            job = jobs[name]
            cluster = step(job, "cluster")
            self.assertEqual(
                cluster["uses"],
                "t-head/ci-infra/cluster-run@b8bccd58db59ba91b42fef8dd89749585afae94d",
            )
            self.assertEqual(
                cluster["with"]["execution_timeout_minutes"],
                "${{ steps.prepare.outputs.execution_timeout_minutes }}",
            )
            prepare = step(job, "prepare")["run"]
            self.assertIn("--prepare", prepare)
            self.assertIn("--finalize", step(job, "finalize")["run"])
            result = subprocess.run(
                ["bash", "-c", prepare],
                env={**os.environ, "RECIPE_VALIDATION_ERROR": "true"},
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(
                result.stdout,
                "::error::Selected recipe validation failed before allocation\n",
            )
            evidence = step(job, "evidence")["run"]
            for marker in (
                "--verify-only",
                'record.get("source_sha")',
                'record.get("tier")',
                'record.get("outcome") != expected_outcome',
                '"pass" if os.environ.get("CLUSTER_OUTCOME") == "success" else "fail"',
                "passed=true",
            ):
                self.assertIn(marker, evidence)
            uploads = [
                s for s in job["steps"] if s.get("uses") == "actions/upload-artifact@v4"
            ]
            self.assertEqual(
                [s["with"]["path"] for s in uploads], ["ppu-public/recipe.json"]
            )
            evaluator = next(
                s
                for s in job["steps"]
                if s.get("name") == "Fetch the isolated evaluator wheelhouse"
            )
            self.assertEqual(evaluator["if"], "env.TIER == 'model_sanity'")
            for stage in ("prepare", "cluster", "finalize", "evidence"):
                self.assertIn(
                    f"steps.{stage}.outcome == 'success'", job["outputs"]["result"]
                )
            self.assertIn(
                "steps.evidence.outputs.passed == 'true'", job["outputs"]["result"]
            )
            self.assertIn("cleanup_recipe_cluster.sh", str(job["steps"]))
        for filename in (
            "run_recipe_cluster.sh",
            "run_recipe_pod.sh",
            "recipe_container.sh",
        ):
            text = (ROOT / "scripts/ci/ppu" / filename).read_text()
            self.assertIn("fast_sanity|model_sanity|e2e_perf", text)
            self.assertNotIn("ppu_e2e_runner", text)
        container = (ROOT / "scripts/ci/ppu/recipe_container.sh").read_text()
        self.assertIn("validate --all --require-sglang-parser", container)
        self.assertIn('"${2:-}" == model_sanity', container)
        self.assertIn('executor / "recipe_runner.py"', container)
        self.assertIn("HF_HUB_OFFLINE=1", container)
        self.assertIn("sglang-recipe-hf-home.XXXXXX", container)
        cluster = (ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text()
        self.assertNotIn("import yaml", cluster)
        self.assertNotIn("from ppu_recipe", cluster)

    def test_finish_preserves_valid_execution_but_rejects_invalid_or_missing_attempt(
        self,
    ):
        run = step(self.nightly["jobs"]["recipe-sanity-finish"], "summary")["run"]
        with tempfile.TemporaryDirectory() as directory:
            env = {
                **os.environ,
                "GITHUB_OUTPUT": str(Path(directory) / "out"),
                "SINGLE_RESULT": "skipped",
                "E810_RESULT": "skipped",
                "MULTI_RESULT": "success",
                "HAS_SINGLE": "false",
                "HAS_810E": "false",
                "HAS_MULTI": "true",
            }
            for update, expected in (
                ({}, 0),
                ({"SINGLE_RESULT": "failure", "HAS_SINGLE": "true"}, 1),
                ({"MULTI_RESULT": "skipped"}, 1),
            ):
                result = subprocess.run(
                    ["bash", "-c", run],
                    env={**env, **update},
                    capture_output=True,
                    timeout=5,
                )
                self.assertEqual(result.returncode, expected)

    def test_independent_finish_shell_success_and_opposite_lane_is_ignored(self):
        jobs = self.pr["jobs"]
        common = {
            "lane-validation",
            "check-changes",
            "ppu-ci-selftest",
            "ppu-build",
            "ppu-cluster-config",
        }
        for lane, (gate, execution, finish) in LANES.items():
            expected_needs = common | {gate, execution}
            if lane == "fast_sanity":
                expected_needs |= {"cpu-unit-test", "ppu-unit-test", "ppu-light-perf"}
            self.assertEqual(set(jobs[finish]["needs"]), expected_needs)
            context = caller_context(jobs[gate]["with"]["label"], ppu_lane=lane)
            other_gate, other_execution, other_finish = next(
                endpoints for name, endpoints in LANES.items() if name != lane
            )
            for status in ("success", "failure", "cancelled", "skipped"):
                with self.subTest(lane=lane, opposite_status=status):
                    needs = self.caller_needs(context)
                    needs[other_gate] = {
                        "result": status,
                        "outputs": {"approved": "true", "sha": SHA},
                    }
                    needs[other_execution] = {
                        "result": status,
                        "outputs": {"sanity-result": "success"},
                    }
                    self.assertTrue(job_enabled(jobs[finish], context, needs))
                    self.assertFalse(job_enabled(jobs[other_finish], context, needs))
                    result = self.finish_result(finish, context, needs)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    # Opposite-lane evidence cannot satisfy this lane's completion.
                    needs[execution]["outputs"] = {}
                    self.assertNotEqual(
                        self.finish_result(finish, context, needs).returncode, 0
                    )

    def test_each_finish_shell_fails_closed_on_every_dependency_and_missing_evidence(
        self,
    ):
        jobs = self.pr["jobs"]
        for lane, (gate, execution, finish) in LANES.items():
            context = caller_context(jobs[gate]["with"]["label"], ppu_lane=lane)
            for dependency in jobs[finish]["needs"]:
                for status in ("failure", "cancelled", "skipped", "missing"):
                    with self.subTest(lane=lane, dependency=dependency, status=status):
                        needs = self.caller_needs(context)
                        if status == "missing":
                            del needs[dependency]
                        else:
                            needs[dependency]["result"] = status
                        failing_context = {
                            **context,
                            "cancelled": status == "cancelled",
                        }
                        self.assertTrue(
                            job_enabled(jobs[finish], failing_context, needs)
                        )
                        result = self.finish_result(finish, failing_context, needs)
                        self.assertNotEqual(result.returncode, 0, result.stdout)
            for dependency, output, value in (
                (gate, "approved", "false"),
                (gate, "approved", ""),
                (execution, "sanity-result", "failure"),
                (execution, "sanity-result", "cancelled"),
                (execution, "sanity-result", "skipped"),
                (execution, "sanity-result", ""),
                ("check-changes", "ppu", ""),
            ):
                with self.subTest(
                    lane=lane, dependency=dependency, output=output, value=value
                ):
                    needs = self.caller_needs(context)
                    needs[dependency]["outputs"][output] = value
                    self.assertNotEqual(
                        self.finish_result(finish, context, needs).returncode, 0
                    )

    def test_finish_gate_denied_or_failed_approval_does_not_pass(self):
        jobs = self.pr["jobs"]
        for lane, (gate, _, finish) in LANES.items():
            context = caller_context(jobs[gate]["with"]["label"], ppu_lane=lane)
            for status in ("success", "failure", "cancelled", "skipped"):
                needs = {key: {"result": "skipped", "outputs": {}} for key in jobs}
                needs["lane-validation"]["result"] = "success"
                needs[gate] = {"result": status, "outputs": {"approved": "false"}}
                with self.subTest(lane=lane, status=status):
                    self.assertEqual(
                        job_enabled(jobs[finish], context, needs), status != "success"
                    )
                    self.assertNotEqual(
                        self.finish_result(finish, context, needs).returncode, 0
                    )

    def test_fast_preflight_and_out_of_scope_finish_exceptions_are_not_perf_success(
        self,
    ):
        jobs = self.pr["jobs"]
        context = caller_context(
            event="workflow_dispatch", preflight_only=True, run_unit_tests=True
        )
        needs = self.caller_needs(context)
        finish = "pr-test-ppu-finish"
        self.assertEqual(needs["cpu-unit-test"]["result"], "skipped")
        self.assertEqual(needs["ppu-unit-test"]["result"], "skipped")
        self.assertEqual(self.finish_result(finish, context, needs).returncode, 0)
        for dependency in set(jobs[finish]["needs"]) - {
            "cpu-unit-test",
            "ppu-unit-test",
            "ppu-light-perf",
        }:
            altered = json.loads(json.dumps(needs))
            altered[dependency]["result"] = (
                "success" if dependency == "ppu-build" else "skipped"
            )
            self.assertNotEqual(
                self.finish_result(finish, context, altered).returncode, 0
            )
        needs["ppu-fast-sanity"]["outputs"] = {}
        self.assertNotEqual(self.finish_result(finish, context, needs).returncode, 0)

        for lane, (gate, execution, finish) in LANES.items():
            context = caller_context(jobs[gate]["with"]["label"], ppu_lane=lane)
            needs = self.caller_needs(context)
            needs["check-changes"]["outputs"]["ppu"] = "false"
            for key in (
                "ppu-ci-selftest",
                "ppu-build",
                "ppu-cluster-config",
                execution,
            ):
                needs[key] = {"result": "skipped", "outputs": {}}
            self.assertTrue(job_enabled(jobs[finish], context, needs))
            self.assertEqual(
                self.finish_result(finish, context, needs).returncode == 0,
                lane == "fast_sanity",
            )

        context = caller_context(
            "run-ci-ppu-e2e-perf", ppu_lane="e2e-perf", preflight_only=True
        )
        needs = self.caller_needs(context)
        self.assertFalse(job_enabled(jobs["ppu-e2e-perf"], context, needs))
        self.assertTrue(
            job_enabled(jobs["pr-test-ppu-e2e-perf-finish"], context, needs)
        )
        self.assertNotEqual(
            self.finish_result(
                "pr-test-ppu-e2e-perf-finish", context, needs
            ).returncode,
            0,
        )


class PerformancePublicationTest(unittest.TestCase):
    """Publication-only fixtures; no production Golden or launcher dependencies."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.policy = self.root / "test/ppu/policy/models/publication-fixture.yaml"
        self.golden_path = (
            self.root / "test/ppu/golden/performance_publication_fixture_890p.json"
        )
        recipe = self.root / "test/ppu/recipes/fixture.yaml"
        for path in (self.policy, self.golden_path, recipe):
            path.parent.mkdir(parents=True, exist_ok=True)
        recipe.write_text("ppu:\n  golden_model_key: publication_fixture\n")
        patcher = mock.patch.dict(
            os.environ, PPU_CI_POLICY_ROOT=str(self.policy.parent)
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.stages = [
            {
                "id": "bench-fixture",
                "kind": "bench",
                "engine": "sglang_bench",
                "input": {
                    "input_length": 1024,
                    "output_length": 128,
                    "range_ratio": 1.0,
                    "prefix_length": 512,
                },
                "concurrencies": [4],
                "request_count": 8,
                "warmup_count": 2,
                "seed": 42,
                "ignore_eos": True,
                "cache": "enabled",
                "timeout_s": 900,
                "repeats": 1,
            },
            {
                "id": "bench-long-fixture",
                "kind": "bench",
                "engine": "sglang_bench",
                "input": {
                    "input_length": 2048,
                    "output_length": 256,
                    "range_ratio": 1.0,
                    "prefix_length": 1024,
                },
                "concurrencies": [1, 4],
                "request_count": 16,
                "warmup_count": 4,
                "seed": 43,
                "ignore_eos": True,
                "cache": "enabled",
                "timeout_s": 900,
                "repeats": 2,
            },
        ]
        self.configure()

    @staticmethod
    def workload(stage):
        return {
            key: copy.deepcopy(value)
            for key, value in stage.items()
            if key not in {"id", "kind", "timeout_s", "repeats"}
        }

    def write_policy(self, nodes=None, stages=None, block_concurrency=False):
        if nodes is None:
            nodes = self.nodes
        if stages is None:
            stages = self.stages
        lines = [
            "recipe: test/ppu/recipes/fixture.yaml",
            "hardware: zhenwu_m890",
            "tiers:",
            "  e2e_perf:",
            "    pd:",
            "      nodes:",
        ]
        for name, rank, width in nodes:
            lines.append(
                f"        {name}: {{rank: {json.dumps(rank)}, "
                f"devices: {json.dumps(width)}}}"
            )
        lines.append("    stages:")
        for stage in stages:
            lines.append(f"      - id: {json.dumps(stage['id'])}")
            for key, value in stage.items():
                if key == "id":
                    continue
                if key == "input":
                    lines.append("        input:")
                    lines.extend(
                        f"          {field}: {json.dumps(scalar)}"
                        for field, scalar in value.items()
                    )
                elif key == "concurrencies" and block_concurrency:
                    lines.append("        concurrencies:")
                    lines.extend(f"          - {item}" for item in value)
                else:
                    lines.append(f"        {key}: {json.dumps(value)}")
        self.policy.write_text("\n".join(lines) + "\n")

    def write_golden(self, golden=None):
        self.golden_path.write_text(
            json.dumps(self.golden if golden is None else golden)
        )

    def configure(self, nnodes=3, width=4, stages=None):
        if stages is not None:
            self.stages = stages
        self.nodes = [(f"node-{rank}", rank, width) for rank in range(nnodes)]
        self.allocation = nnodes * width
        self.golden = {
            "schema_version": 2,
            "model": "publication_fixture",
            "chip": "890p",
            "performance": {},
        }
        metrics = {
            "output_throughput": (3200, "higher", "tok/s"),
            "output_throughput_per_ppu": (
                3200 / self.allocation,
                "higher",
                "tok/s/PPU",
            ),
            "ttft_mean_ms": (100, "lower", "ms"),
            "tpot_mean_ms": (10, "lower", "ms"),
        }
        for stage in self.stages:
            self.golden["performance"][stage["id"]] = {
                "workload": self.workload(stage),
                "metrics": {
                    name: {
                        "value": value,
                        "direction": direction,
                        "unit": unit,
                        "tolerance_pct": 10,
                    }
                    for name, (value, direction, unit) in metrics.items()
                },
            }
        self.write_policy()
        self.write_golden()

    def result(self):
        samples = []
        for stage in self.stages:
            reference = self.golden["performance"][stage["id"]]
            for concurrency in stage["concurrencies"]:
                for repeat in range(1, stage["repeats"] + 1):
                    samples.append(
                        {
                            "id": stage["id"],
                            "concurrency": concurrency,
                            "requests": stage["request_count"],
                            "repeat": repeat,
                            "workload": self.workload(stage),
                            "metrics": {
                                name: rule["value"]
                                for name, rule in reference["metrics"].items()
                            },
                            "golden_passed": True,
                        }
                    )
        return {
            "schema": "ppu-sanity/v1",
            "model": "publication-fixture",
            "tier": "e2e_perf",
            "source_sha": SHA,
            "runtime_image": "@sha256:" + "c" * 64,
            "route": "native-build + sglang-release-runtime",
            "private_retention": True,
            "recipe_tree_sha256": "d" * 64,
            "outcome": "pass",
            "queue_s": 0,
            "cold_start_s": 1,
            "config_digest": "e" * 64,
            "parser_checked": True,
            "collection": "e2e_perf",
            "ppu_count": self.allocation,
            "bench_s": 900,
            "performance": samples,
        }

    def test_variable_topology_and_multi_stage_publication(self):
        for nnodes, width in ((1, 2), (2, 4), (3, 8), (6, 2), (4, 8), (64, 8)):
            with self.subTest(nnodes=nnodes, width=width):
                self.configure(nnodes, width)
                result = self.result()
                recipe_publish.validate(result)
                allocation, expected, _, _ = recipe_publish._performance_contract(
                    self.policy
                )
                self.assertEqual(allocation, nnodes * width)
                self.assertEqual(
                    expected,
                    {
                        ("bench-fixture", 4, 8, 1),
                        ("bench-long-fixture", 1, 16, 1),
                        ("bench-long-fixture", 1, 16, 2),
                        ("bench-long-fixture", 4, 16, 1),
                        ("bench-long-fixture", 4, 16, 2),
                    },
                )
                artifact = self.root / f"artifact-{nnodes}-{width}.json"
                summary = self.root / "summary"
                console = io.StringIO()
                recipe_publish.publish(result, artifact, summary, console)
                self.assertEqual(json.loads(artifact.read_text()), result)
                self.assertEqual(artifact.read_text(), console.getvalue())
                self.assertIn(console.getvalue().strip(), summary.read_text())

    def test_allocation_rejects_bad_counts_ranks_widths_and_names(self):
        cases = [
            [],
            [(f"n{i}", i, 4) for i in range(65)],
            [("p", 0, 4), ("d", 2, 4)],
            [("p", 0, 4), ("d", 0, 4)],
            [("p", 0, 4), ("p", 1, 4)],
            [("p", 0, 4), ("d", 1, 8)],
            [("p", 0, 1)],
            [("p", 0, 16)],
            [("p", True, 4)],
            [("p", 0, True)],
            [("p", 0, "4")],
            [("p", 0, 4.0)],
        ]
        for nodes in cases:
            with self.subTest(nodes=nodes):
                self.write_policy(nodes=nodes)
                with self.assertRaises(ValueError):
                    recipe_publish.validate(self.result())
        self.write_policy()
        result = self.result()
        result["ppu_count"] = 4  # Per-node normalization must not pass.
        with self.assertRaisesRegex(ValueError, "allocation does not match"):
            recipe_publish.validate(result)
        result = self.result()
        result["performance"][1]["metrics"]["output_throughput_per_ppu"] = 800
        with self.assertRaisesRegex(ValueError, "normalization"):
            recipe_publish.validate(result)

    def test_bench_samples_require_exact_request_counts(self):
        result = self.result()
        recipe_publish.validate(result)
        for index, request_count in ((0, 8), (1, 16)):
            for requests in (
                request_count - 1,
                request_count + 1,
                0,
                100001,
                True,
                float(request_count),
                str(request_count),
            ):
                changed = copy.deepcopy(result)
                changed["performance"][index]["requests"] = requests
                with (
                    self.subTest(index=index, requests=requests),
                    self.assertRaises(ValueError),
                ):
                    recipe_publish.validate(changed)

    def test_workloads_bind_policy_golden_and_samples(self):
        mismatch = "workload does not match policy"
        for field, value in (("input_length", 3072), ("output_length", 384)):
            with self.subTest(field=field):
                result = self.result()
                result["performance"][1]["workload"]["input"][field] = value
                with self.assertRaisesRegex(ValueError, mismatch):
                    recipe_publish.validate(result)
                golden = copy.deepcopy(self.golden)
                golden_input = golden["performance"]["bench-long-fixture"]["workload"][
                    "input"
                ]
                golden_input[field] = value
                self.write_golden(golden)
                with self.assertRaisesRegex(ValueError, mismatch):
                    recipe_publish.validate(self.result())
                self.write_golden()
                stages = copy.deepcopy(self.stages)
                stages[1]["input"][field] = value
                self.write_policy(stages=stages)
                with self.assertRaisesRegex(ValueError, mismatch):
                    recipe_publish.validate(self.result())
                self.write_policy()

    def test_required_and_unknown_sample_fields_and_metrics(self):
        for index, field in ((1, "workload"), (0, "metrics")):
            result = self.result()
            result["performance"][index].pop(field)
            with self.subTest(index=index, field=field), self.assertRaises(ValueError):
                recipe_publish.validate(result)
        for index in (0, 1):
            for metric in self.result()["performance"][index]["metrics"]:
                for outcome in ("pass", "fail"):
                    result = self.result()
                    result["outcome"] = outcome
                    result["performance"][index]["metrics"].pop(metric)
                    with self.subTest(index=index, metric=metric, outcome=outcome):
                        with self.assertRaises(ValueError):
                            recipe_publish.validate(result)
            for section, field, value in (
                (None, "raw_trace", "secret"),
                ("workload", "timeout_s", 900),
                ("metrics", "extra_metric", 1),
            ):
                result = self.result()
                sample = result["performance"][index]
                (sample if section is None else sample[section])[field] = value
                with (
                    self.subTest(index=index, section=section),
                    self.assertRaises(ValueError),
                ):
                    recipe_publish.validate(result)
        for value in (0, -1, True, "40", float("inf"), float("nan")):
            result = self.result()
            result["performance"][1]["metrics"]["tpot_mean_ms"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                recipe_publish.validate(result)

    def test_every_configured_sample_required_and_duplicates_rejected(self):
        result = self.result()
        for index in range(len(result["performance"])):
            changed = copy.deepcopy(result)
            changed["performance"].pop(index)
            with (
                self.subTest(index=index),
                self.assertRaisesRegex(ValueError, "lacks configured samples"),
            ):
                recipe_publish.validate(changed)
        for field, value in (("id", "unknown"), ("concurrency", 2), ("repeat", 3)):
            changed = copy.deepcopy(result)
            changed["performance"][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                recipe_publish.validate(changed)
        result["performance"][-1] = copy.deepcopy(result["performance"][1])
        with self.assertRaisesRegex(ValueError, "duplicate or unconfigured"):
            recipe_publish.validate(result)
        result = self.result()
        result["outcome"] = "fail"
        result["performance"] = result["performance"][1:2]
        recipe_publish.validate(result)
        result["performance"][0]["golden_passed"] = False
        result["performance"][0]["metrics"]["tpot_mean_ms"] = 12
        recipe_publish.validate(result)
        result["performance"][0]["golden_passed"] = True
        with self.assertRaisesRegex(ValueError, "golden gate failed"):
            recipe_publish.validate(result)

    def test_golden_metric_specs_are_exact_for_each_stage_even_on_failure(self):
        for stage in self.stages:
            for field, value in (
                ("direction", "lower"),
                ("unit", "requests/s"),
                ("value", True),
                ("value", float("inf")),
                ("tolerance_pct", -1),
                ("tolerance_pct", 100),
                ("extra", "secret"),
            ):
                golden = copy.deepcopy(self.golden)
                rule = golden["performance"][stage["id"]]["metrics"][
                    "output_throughput"
                ]
                rule[field] = value
                self.write_golden(golden)
                result = self.result()
                result["outcome"] = "fail"
                for sample in result["performance"]:
                    sample["golden_passed"] = False
                with (
                    self.subTest(stage=stage["id"], field=field),
                    self.assertRaises(ValueError),
                ):
                    recipe_publish.validate(result)
            for metric, remove in (("ttft_mean_ms", True), ("unknown", False)):
                golden = copy.deepcopy(self.golden)
                metrics = golden["performance"][stage["id"]]["metrics"]
                if remove:
                    metrics.pop(metric)
                else:
                    metrics[metric] = copy.deepcopy(metrics["output_throughput"])
                self.write_golden(golden)
                result = self.result()
                result["outcome"] = "fail"
                with (
                    self.subTest(stage=stage["id"], metric=metric),
                    self.assertRaises(ValueError),
                ):
                    recipe_publish.validate(result)

    def test_golden_boundaries_apply_directional_tolerance(self):
        self.configure(2, 4)
        for index in (0, 1):
            sample = self.result()["performance"][index]
            rules = self.golden["performance"][sample["id"]]["metrics"]
            for metric, rule in rules.items():
                result = self.result()
                measured = result["performance"][index]
                boundary = rule["value"] * (
                    0.9 if rule["direction"] == "higher" else 1.1
                )
                measured["metrics"][metric] = boundary
                if metric == "output_throughput":
                    measured["metrics"]["output_throughput_per_ppu"] = (
                        boundary / self.allocation
                    )
                elif metric == "output_throughput_per_ppu":
                    measured["metrics"]["output_throughput"] = (
                        boundary * self.allocation
                    )
                with self.subTest(index=index, metric=metric):
                    recipe_publish.validate(result)
                    if metric in {"output_throughput", "output_throughput_per_ppu"}:
                        measured["metrics"]["output_throughput"] *= 0.99
                        measured["metrics"]["output_throughput_per_ppu"] *= 0.99
                    else:
                        measured["metrics"][metric] *= (
                            0.99 if rule["direction"] == "higher" else 1.01
                        )
                    with self.assertRaisesRegex(ValueError, "golden gate failed"):
                        recipe_publish.validate(result)

    def test_yaml_stage_fields_duplicates_and_budgets_fail_closed(self):
        self.write_policy(block_concurrency=True)
        recipe_publish.validate(self.result())
        original = self.policy.read_text()
        for before, after in (
            ('kind: "bench"', 'kind: "unknown"'),
            ('engine: "sglang_bench"', 'engine: "unknown"'),
            ('engine: "sglang_bench"', 'engine: "sglang_bench"garbage'),
            ("request_count: 16", "request_count: 16\n        unknown: 1"),
            ("request_count: 16", "request_count: 16\n        request_count: 16"),
            ("request_count: 16", "request_count: 3"),
            ("input_length: 2048", "input_length: 2048\n          input_length: 2048"),
            ("input_length: 2048", "input_length: 2048\n          unknown: 1"),
            ("input_length: 2048", "input_length: true"),
            ("prefix_length: 1024", "prefix_length: 4096"),
            ("timeout_s: 900", "timeout_s: 0"),
            ("timeout_s: 900", "timeout_s: true"),
            ("repeats: 2", "repeats: 0"),
            ("repeats: 2", "repeats: 11"),
            ("repeats: 2", "repeats: true"),
            ('- id: "bench-long-fixture"', '- id: "bench-fixture"'),
            ("          - 4", "          - 4\n          - 4"),
            ("          - 4", "          - invalid"),
            ("        input:", "        input: {}"),
        ):
            self.policy.write_text(original.replace(before, after, 1))
            with self.subTest(after=after), self.assertRaises(ValueError):
                recipe_publish.validate(self.result())

    def test_aggregate_sample_limit_across_stages(self):
        stages = copy.deepcopy(self.stages)
        stages[0]["repeats"] = 2
        stages[1].update(concurrencies=[1, 2, 4, 8, 16], repeats=6)
        self.configure(stages=stages)
        result = self.result()
        self.assertEqual(len(result["performance"]), 32)
        recipe_publish.validate(result)
        self.stages[0]["repeats"] = 3
        self.write_policy()
        with self.assertRaisesRegex(ValueError, "sample count"):
            recipe_publish.validate(result)
        oversized = self.result()
        self.assertEqual(len(oversized["performance"]), 33)
        with self.assertRaisesRegex(ValueError, "invalid performance samples"):
            recipe_publish.validate(oversized)

    def test_failure_without_samples_does_not_require_golden(self):
        result = self.result()
        result["performance"] = []
        with self.assertRaisesRegex(ValueError, "lacks configured samples"):
            recipe_publish.validate(result)
        result.update(outcome="fail", failure_phase="readiness_timeout")
        self.golden_path.unlink()
        recipe_publish.validate(result)

    def test_cli_is_stdlib_only_binds_identity_and_redacts_rejection(self):
        source = self.root / "result.json"
        result = self.result()
        source.write_text(json.dumps(result))
        command = [
            sys.executable,
            "-I",
            "-S",
            str(ROOT / "scripts/ci/ppu/recipe_publish.py"),
            str(source),
            "--verify-only",
            "--cluster-outcome",
            "success",
        ]
        env = {
            **os.environ,
            "PPU_CI_SOURCE_SHA": SHA,
            "MODEL_KEY": result["model"],
            "TIER": "e2e_perf",
            "PPU_CI_BOARD": "ZW-M890P",
        }
        completed = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=10
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        for update in (
            {"PPU_CI_SOURCE_SHA": "f" * 40},
            {"MODEL_KEY": "wrong-model"},
            {"TIER": "model_sanity"},
            {"PPU_CI_BOARD": "OAM-810E"},
        ):
            completed = subprocess.run(
                command,
                env={**env, **update},
                capture_output=True,
                text=True,
                timeout=10,
            )
            with self.subTest(update=update):
                self.assertEqual(completed.returncode, 1)
                self.assertEqual(completed.stdout, "")
                self.assertEqual(
                    completed.stderr,
                    "PPU result rejected by the public evidence gate\n",
                )
        result["performance"][1]["raw_trace"] = "secret-production-trace"
        source.write_text(json.dumps(result))
        completed = subprocess.run(
            command, env=env, capture_output=True, text=True, timeout=10
        )
        self.assertEqual(completed.returncode, 1)
        self.assertEqual(completed.stdout, "")
        self.assertEqual(
            completed.stderr, "PPU result rejected by the public evidence gate\n"
        )
        artifact = self.root / "rejected.json"
        with self.assertRaises(ValueError):
            recipe_publish.publish(
                result, artifact, self.root / "summary", io.StringIO()
            )
        self.assertFalse(artifact.exists())


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: Apache-2.0
"""CPU-only regression checks for performance routing through Recipe CI."""

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import recipe_select
import yaml
from recipe_test_fixtures import use_catalog

ROOT = Path(__file__).resolve().parents[3]
MODEL = "pd-fixture"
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

    def test_selector_normal_4x8_and_safe_invalid_entry(self):
        self.enterContext(use_catalog())
        self.assertIn(
            {"model": MODEL, "ppu_count": 8, "nnodes": 4},
            recipe_select.select("e2e_perf")["include"],
        )
        with mock.patch.object(
            recipe_select,
            "resolve_test",
            side_effect=ValueError("private raw command"),
        ):
            selected = recipe_select.select("e2e_perf", MODEL)
        self.assertEqual(
            selected, {"include": [{"model": MODEL, "validation_error": True}]}
        )
        self.assertNotIn("private", json.dumps(selected))

    def test_multinode_preflight_matches_selected_pd_deployment(self):
        # Keep both allocations in one synthetic catalog. The privileged
        # launcher must reject a matrix entry copied from the other deployment.
        with tempfile.TemporaryDirectory() as temp, use_catalog() as source:
            root = Path(temp).resolve()
            shutil.copytree(source / "test", root / "test")
            policies = root / "test/ppu/policy/models"
            recipe = root / "test/ppu/recipes/fixture/PD.yaml"
            text = recipe.read_text(encoding="utf-8")
            deployment = text.split("deployments:\n", 1)[1]
            small = re.sub(
                r"^      prefill-1:.*?(?=^      decode)",
                "",
                deployment,
                flags=re.M | re.S,
            )
            small = small.replace("2p1d", "1p1d")
            small = small.replace("rank: 2", "rank: 1").replace("rank: 3", "rank: 2")
            recipe.write_text(text + small, encoding="utf-8")
            policy = (policies / f"{MODEL}.yaml").read_text(encoding="utf-8")
            (policies / "pd-small.yaml").write_text(
                policy.replace("2p1d", "1p1d"), encoding="utf-8"
            )
            with use_catalog(root):
                for key, nodes, other in ((MODEL, 4, 3), ("pd-small", 3, 4)):
                    with self.subTest(key=key):
                        self.assertEqual(
                            recipe_select.cluster_allocation(
                                policies / f"{key}.yaml", "e2e_perf"
                            ),
                            (8, nodes),
                        )
                        self.assertEqual(
                            recipe_select.select(
                                "e2e_perf", key, hardware="zhenwu_m890"
                            ),
                            {
                                "include": [
                                    {"model": key, "ppu_count": 8, "nnodes": nodes}
                                ]
                            },
                        )
                        for count, width in (
                            (nodes, 8),
                            (other, 8),
                            (nodes * 2, 4),
                        ):
                            result = subprocess.run(
                                [
                                    sys.executable,
                                    "-ISB",
                                    str(ROOT / "scripts/ci/ppu/recipe_publish.py"),
                                    "--check-board",
                                    key,
                                    "ZW-M890P",
                                    "--check-pd-allocation",
                                    str(count),
                                    str(width),
                                ],
                                env={**os.environ, "PPU_CI_POLICY_ROOT": str(policies)},
                                capture_output=True,
                                text=True,
                                timeout=10,
                            )
                            self.assertEqual(
                                result.returncode,
                                0 if (count, width) == (nodes, 8) else 1,
                                result.stderr,
                            )

    def test_plan_routes_perf_without_multinode_approval_and_binds_sha(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        matrix = {
            "include": [
                {"model": MODEL, "ppu_count": 8, "nnodes": 4},
                {"model": "pd-small", "ppu_count": 8, "nnodes": 3},
                {"model": "invalid-selected", "validation_error": True},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            (scripts / "recipe_image.py").write_text(
                "# Input validation is mocked.\n", encoding="utf-8"
            )
            (scripts / "recipe_select.py").write_text(
                "import json, os, sys\n"
                "assert sys.argv[1] == os.environ['TIER']\n"
                "assert '--topology' not in sys.argv\n"
                f"print({json.dumps(matrix)!r})\n",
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
            }
            result = subprocess.run(
                ["bash", "-c", run],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            outputs = dict(line.split("=", 1) for line in out.read_text().splitlines())
            self.assertEqual(outputs["tier"], "e2e_perf")
            self.assertEqual(outputs["source"], SHA)
            self.assertEqual(
                json.loads(outputs["multinode_models"])["include"],
                matrix["include"][:2],
            )
            self.assertEqual(
                json.loads(outputs["models"])["include"], matrix["include"][2:]
            )
            for update in (
                {"APPROVED_SHA": "b" * 40},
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

    def test_plan_selects_upstream_workloads_without_evaluator(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        light_matrix = {
            "include": [
                {
                    "model": "fixture-light",
                    "board": "ZW-M890P",
                    "ppu_count": 1,
                    "light_perf_case_ids": "fixture_prefill fixture_decode",
                }
            ]
        }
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
        self.assertIn("${{ matrix.nnodes }}x${{ matrix.ppu_count }}", multi["name"])
        self.assertEqual(multi["strategy"]["max-parallel"], "1")
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes }}")
        self.assertEqual(multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count }}")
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


if __name__ == "__main__":
    unittest.main()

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
from textwrap import indent
from unittest import mock

import recipe_select
import yaml
from recipe_test_fixtures import use_catalog

ROOT = Path(__file__).resolve().parents[3]
MODEL = "pd-fixture"
SMALL_MODEL = "pd-small"
SINGLE_MODEL = "pd-collocated"
SHA = "a" * 40


def install_pd_allocations(source, root):
    """Keep three policy-selected allocations in the same synthetic catalog."""
    shutil.copytree(source / "test", root / "test")
    ppu = root / "test/ppu"
    recipe = ppu / "recipes/fixture/PD.yaml"
    text = recipe.read_text(encoding="utf-8")
    base, deployments = text.split("deployments:\n", 1)
    small = re.sub(
        r"^      prefill-1:.*?(?=^      decode)", "", deployments, flags=re.M | re.S
    )
    small = small.replace('"2p1d"', '"1p1d"')
    small = small.replace("rank: 2", "rank: 1").replace("rank: 3", "rank: 2")

    doc = yaml.safe_load(text)
    presets = {}
    for kind in ("prefill", "decode"):
        preset = doc["presets"][f"pd_{kind}"]
        args = preset["args"] if kind == "prefill" else preset["args"][2:-6]
        presets[f"pd_{kind}_collocated"] = {
            **preset,
            "topology": {**preset["topology"], "nodes": 1, "devices_per_node": 4},
            "args": ["--tp-size", "4", *args],
        }
    collocated = doc["deployments"]["2p1d"]
    roles = collocated["roles"]
    del roles["prefill-1"]
    for name, kind, start in (("prefill-0", "prefill", 0), ("decode", "decode", 4)):
        roles[name].update(
            preset=f"pd_{kind}_collocated",
            placements=[
                {"node": "prefill-0", "devices": list(range(start, start + 4))}
            ],
            port=2000 + start,
            nccl_port=2020 + start,
            bootstrap_port=2030 + start,
        )
    del roles["decode"]["dist_port"]
    del collocated["nodes"]
    text = (
        base
        + indent(yaml.safe_dump(presets, sort_keys=False), "  ")
        + "deployments:\n"
        + deployments
        + small
        + "  collocated:\n    nodes:\n      prefill-0: {rank: 0, devices: 8}\n"
        + indent(yaml.safe_dump(collocated, sort_keys=False), "    ")
    )
    recipe.write_text(text, encoding="utf-8")

    policies = ppu / "policy/models"
    policy = (policies / f"{MODEL}.yaml").read_text(encoding="utf-8")
    for model, deployment in ((SMALL_MODEL, "1p1d"), (SINGLE_MODEL, "collocated")):
        (policies / f"{model}.yaml").write_text(
            re.sub(
                r"(?m)^    deployment: .+$", f"    deployment: {deployment}", policy
            ),
            encoding="utf-8",
        )
    return policies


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
                    if effective == "e2e_perf":
                        needs["plan"]["outputs"]["has-pd-gsm8k"] = "true"
                        self.assertTrue(
                            job_enabled(jobs["evalscope-wheels"], context, needs)
                        )
                        needs["plan"]["outputs"]["deduped-noop"] = "true"
                        self.assertFalse(
                            job_enabled(jobs["evalscope-wheels"], context, needs)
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

    def test_selector_preserves_fixture_allocation_and_safe_invalid_entry(self):
        root = self.enterContext(use_catalog())
        policy = root / f"test/ppu/policy/models/{MODEL}.yaml"
        nodes = recipe_select.resolve_test(policy, tier="e2e_perf")["topology"]["nodes"]
        expected = {"model": MODEL, "ppu_count": 8}
        if nodes > 1:
            expected["nnodes"] = nodes
        self.assertIn(expected, recipe_select.select("e2e_perf")["include"])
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

    def test_preflight_matches_selected_pd_deployment(self):
        with tempfile.TemporaryDirectory() as temp, use_catalog() as source:
            root = Path(temp).resolve()
            policies = install_pd_allocations(source, root)
            with use_catalog(root):
                for key, nodes, other in (
                    (MODEL, 4, 3),
                    (SMALL_MODEL, 3, 4),
                    (SINGLE_MODEL, 1, 3),
                ):
                    with self.subTest(key=key):
                        self.assertEqual(
                            recipe_select.cluster_allocation(
                                policies / f"{key}.yaml", "e2e_perf"
                            ),
                            (8, nodes),
                        )
                        entry = {"model": key, "ppu_count": 8}
                        if nodes > 1:
                            entry["nnodes"] = nodes
                        self.assertEqual(
                            recipe_select.select(
                                "e2e_perf", key, hardware="zhenwu_m890"
                            ),
                            {"include": [entry]},
                        )
                    for count, width in ((nodes, 8), (other, 8), (nodes * 2, 4)):
                        with self.subTest(key=key, count=count, width=width):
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

    def test_selector_requires_exact_explicit_pd_allocation(self):
        root = self.enterContext(use_catalog())
        policy = root / f"test/ppu/policy/models/{MODEL}.yaml"
        resolved = recipe_select.resolve_test(policy, tier="e2e_perf")
        collocated = {
            **resolved,
            "ppu_count": 8,
            "topology": {**resolved["topology"], "nodes": 1},
        }
        entry = {"model": MODEL, "ppu_count": 8}
        with mock.patch.object(recipe_select, "resolve_test", return_value=collocated):
            self.assertEqual(
                recipe_select.select("e2e_perf", MODEL), {"include": [entry]}
            )
            self.assertEqual(
                recipe_select.select("e2e_perf", MODEL, topology="multi_node"),
                {"include": []},
            )
            self.assertEqual(
                recipe_select.select("e2e_perf", MODEL, mark_generate_only=True),
                {"include": [dict(entry, generate_only=True)]},
            )
            collocated["stages"] = [
                *collocated["stages"],
                {"engine": "sglang_chat_bench"},
            ]
            self.assertEqual(
                recipe_select.select("e2e_perf", MODEL, mark_generate_only=True),
                {"include": [entry]},
            )
        accurate = {**collocated, "gsm8k": True, "stages": resolved["stages"]}
        with mock.patch.object(recipe_select, "resolve_test", return_value=accurate):
            self.assertEqual(
                recipe_select.select("e2e_perf", MODEL, mark_generate_only=True),
                {"include": [dict(entry, gsm8k=True)]},
            )
        for nodes in (2, 4, 64):
            plan = {
                **resolved,
                "ppu_count": nodes * 8,
                "topology": {**resolved["topology"], "nodes": nodes},
            }
            with (
                self.subTest(nodes=nodes),
                mock.patch.object(recipe_select, "resolve_test", return_value=plan),
            ):
                self.assertEqual(
                    recipe_select.select("e2e_perf", MODEL, topology="multi_node"),
                    {"include": [dict(entry, nnodes=nodes)]},
                )
        for plan in (
            {
                **resolved,
                "ppu_count": 65 * 8,
                "topology": {**resolved["topology"], "nodes": 65},
            },
            {
                **collocated,
                "ppu_count": 4,
                "topology": {**collocated["topology"], "devices_per_node": 4},
            },
            {**collocated, "hardware": "zhenwu_810e"},
            {**collocated, "ppu_count": 32},
            {
                **collocated,
                "topology": {**collocated["topology"], "kind": "single_node"},
            },
            {key: value for key, value in collocated.items() if key != "pd_config"},
        ):
            with self.assertRaises(ValueError):
                recipe_select.cluster_topology(policy, "e2e_perf", resolved=plan)
        with self.assertRaises(ValueError):
            recipe_select.cluster_topology(policy, "fast_sanity", resolved=collocated)

    def test_plan_routes_perf_without_multinode_approval_and_binds_sha(self):
        run = step(self.nightly["jobs"]["plan"], "plan")["run"]
        single = {"model": SINGLE_MODEL, "ppu_count": 8}
        multi = {"model": MODEL, "ppu_count": 8, "nnodes": 4}
        small = {"model": SMALL_MODEL, "ppu_count": 8, "nnodes": 3}
        invalid = {"model": "invalid-selected", "validation_error": True}
        matrix = {"include": [single, multi, small, invalid]}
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
                "assert os.environ['PPU_CI_SELECT_GENERATE_ONLY'] == os.environ['EXPECT_MARKER']\n"
                "print(os.environ['MATRIX'])\n",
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
                "MATRIX": json.dumps(matrix),
                "EXPECT_MARKER": "false",
                "MANUAL_E2E_PERF": "false",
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

            for update, artifact, run_id in (
                ({}, "123", "456"),
                ({"SKIP_BUILD": "false", "WHEEL_ID": ""}, "", ""),
            ):
                with self.subTest(update=update):
                    result = run_plan(**update)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    outputs = dict(
                        line.split("=", 1) for line in out.read_text().splitlines()
                    )
                    self.assertEqual(outputs["tier"], "e2e_perf")
                    self.assertNotIn("nightly_queue_minutes", outputs)
                    self.assertNotIn("nightly_job_minutes", outputs)
                    self.assertEqual(outputs["has_pd_gsm8k"], "false")
                    self.assertEqual(outputs["source"], SHA)
                    self.assertEqual(outputs["artifact"], artifact)
                    self.assertEqual(outputs["run_id"], run_id)
                    self.assertEqual(outputs["skip_wheel_install"], "false")
                    self.assertEqual(
                        json.loads(outputs["multinode_models"])["include"],
                        [multi, small],
                    )
                    self.assertEqual(
                        json.loads(outputs["models"])["include"], [single, invalid]
                    )
            for update in (
                {"APPROVED_SHA": "b" * 40},
                {"APPROVED_SHA": "", "MATRIX": json.dumps({"include": [single]})},
                {"TIER": "model_sanity", "MODEL_FILTER": MODEL},
                {"TIER": "e2e-perf"},
            ):
                result = run_plan(**update)
                self.assertNotEqual(result.returncode, 0, (update, result.stdout))

            pd_accuracy = dict(multi, board="OAM-810E", ppu_count=16, gsm8k=True)
            result = run_plan(MATRIX=json.dumps({"include": [single, pd_accuracy]}))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("has_pd_gsm8k=true", out.read_text())
            for entry in (
                dict(pd_accuracy, ppu_count=8),
                dict(pd_accuracy, nnodes=1),
                dict(pd_accuracy, gsm8k="true"),
            ):
                with self.subTest(entry=entry):
                    result = run_plan(MATRIX=json.dumps({"include": [entry]}))
                    self.assertNotEqual(result.returncode, 0)
            generate = dict(multi, generate_only=True)
            image_only = {
                "PR_HEAD": "",
                "EVENT_NAME": "workflow_dispatch",
                "WHEEL_ID": "",
                "IMAGE_TAG": "test",
                "EXPECT_MARKER": "true",
            }
            for entries in (
                [single],
                [multi],
                [generate, single],
                [generate, invalid],
                [dict(generate, gsm8k=True)],
            ):
                with self.subTest(entries=entries):
                    result = run_plan(
                        **image_only, MATRIX=json.dumps({"include": entries})
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "requires confirmed Generate-only stages", result.stderr
                    )
            for entry in (generate, dict(single, generate_only=True)):
                result = run_plan(**image_only, MATRIX=json.dumps({"include": [entry]}))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("skip_wheel_install=true", out.read_text())

            manual = {
                "EVENT_NAME": "workflow_dispatch",
                "MANUAL_E2E_PERF": "true",
                "PR_HEAD": "",
                "INPUT_TARGET_REF": SHA,
                "SKIP_BUILD": "false",
                "WHEEL_ID": "",
                "GITHUB_STEP_SUMMARY": str(root / "summary"),
            }
            policies = root / "test/ppu/policy/models"

            def assert_no_cases(**updates):
                result = run_plan(**(manual | updates))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("no matching e2e_perf policy", result.stdout)
                self.assertIn(
                    "Skipping E2E performance", (root / "summary").read_text()
                )
                outputs = dict(
                    line.split("=", 1) for line in out.read_text().splitlines()
                )
                self.assertEqual(outputs["source"], SHA)
                self.assertEqual(outputs["no_perf_cases"], "true")
                self.assertEqual(outputs["skip_wheel_install"], "true")
                for key in ("all_models", "models", "models_810e", "multinode_models"):
                    self.assertEqual(json.loads(outputs[key]), {"include": []})
                for flag in ("has_single_node", "has_810e", "has_multi_node"):
                    self.assertEqual(outputs[flag], "false")
                needs = {
                    "plan": {
                        "result": "success",
                        "outputs": {
                            key.replace("_", "-"): val for key, val in outputs.items()
                        },
                    }
                }
                for name in (
                    "ppu-build",
                    "evalscope-wheels",
                    "recipe-sanity",
                    "recipe-sanity-810e",
                    "recipe-sanity-multinode",
                    "recipe-sanity-finish",
                ):
                    self.assertFalse(
                        job_enabled(self.nightly["jobs"][name], {}, needs), name
                    )

            (scripts / "recipe_image.py").unlink()
            assert_no_cases()
            (scripts / "recipe_image.py").write_text("# Input validation is mocked.\n")
            policies.mkdir(parents=True)
            (policies / "sanity-only.yaml").write_text("tiers: {fast_sanity: {}}\n")
            assert_no_cases()
            perf_policy = policies / f"{MODEL}.yaml"
            with use_catalog() as catalog:
                shutil.copyfile(catalog / perf_policy.relative_to(root), perf_policy)
            assert_no_cases(MODEL_FILTER="sanity-only")
            assert_no_cases(MODEL_FILTER="absent-model")
            result = run_plan(**manual, MODEL_FILTER=MODEL)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotIn("no_perf_cases", out.read_text())
            self.assertIn("skip_wheel_install=false", out.read_text())
            self.assertIn("nightly_queue_minutes=720", out.read_text())
            self.assertIn("nightly_job_minutes=1080", out.read_text())

            empty_matrix = json.dumps({"include": []})
            for updates in (
                {**manual, "MATRIX": empty_matrix},
                {**manual, "MODEL_FILTER": f"{MODEL},{MODEL}"},
                {**manual, "APPROVED_SHA": "b" * 40, "MODEL_FILTER": "absent-model"},
                {**manual, "APPROVED_SHA": "", "MODEL_FILTER": "absent-model"},
                {**manual, "INPUT_REF": "b" * 40, "MODEL_FILTER": "absent-model"},
                {"EVENT_NAME": "schedule", "MATRIX": empty_matrix},
                {"EVENT_NAME": "pull_request_target", "MATRIX": empty_matrix},
            ):
                with self.subTest(updates=updates):
                    result = run_plan(**updates)
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertNotIn("no matching e2e_perf policy", result.stdout)

            for malformed in (
                "tiers: [",
                "tiers: []",
                "tiers: {e2e_perf: null}",
                "tiers: {e2e_perf: {}}\ntiers: {}",
                "tiers: {unsupported: {}}",
            ):
                with self.subTest(malformed=malformed):
                    perf_policy.write_text(malformed)
                    result = run_plan(**manual, MODEL_FILTER=MODEL)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn("no matching e2e_perf policy", result.stdout)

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

    def test_single_node_perf_name_timeout_and_scoped_host_access(self):
        jobs = self.nightly["jobs"]
        single = jobs["recipe-sanity"]
        allow = "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"
        self.assertEqual(single["env"][allow], "false")
        e810 = jobs["recipe-sanity-810e"]
        self.assertEqual(e810["env"][allow], "false")
        self.assertNotIn(allow, step(e810, "prepare")["env"])
        for tier, expected, title, timeout in (
            ("e2e_perf", "true", "E2E Performance", 360),
            ("light_perf", "false", "Light Performance", 180),
        ):
            context = {
                "inputs": {"tier": "light_perf"},
                "needs": {"plan": {"outputs": {"tier": tier}}},
                "matrix": {"model": MODEL},
            }
            self.assertEqual(
                rendered(step(single, "prepare")["env"][allow], context), expected
            )
            self.assertEqual(rendered(single["name"], context), f"{title} ({MODEL})")
            self.assertEqual(rendered(single["timeout-minutes"], context), str(timeout))

        multi = jobs["recipe-sanity-multinode"]
        for tier, minutes, expected in (
            ("fast_sanity", "", "195"),
            ("model_sanity", "", "360"),
            ("e2e_perf", "", "360"),
            ("model_sanity", "960", "960"),
            ("e2e_perf", "1080", "1080"),
        ):
            outputs = {"tier": tier, "nightly-job-minutes": minutes}
            context = {
                "inputs": {"tier": tier},
                "needs": {"plan": {"outputs": outputs}},
            }
            self.assertEqual(rendered(multi["timeout-minutes"], context), expected)
            if minutes:
                for job in (single, e810):
                    self.assertEqual(
                        rendered(job["timeout-minutes"], context), expected
                    )

    def test_trusted_prepare_reserves_entire_pd_host_and_creates_barrier(self):
        import hashlib

        scripts = ROOT / "scripts/ci/ppu"
        with tempfile.TemporaryDirectory() as directory, use_catalog() as source:
            root = Path(directory).resolve()
            workspace, trusted, scratch = (
                root / name for name in ("src", "trusted", "raw")
            )
            backend = workspace / ".ppu-infra/cluster-run"
            policies = install_pd_allocations(source, workspace)
            for path in (backend, trusted, scratch, workspace / "wheels"):
                path.mkdir(parents=True)
            (policies / "fixture-810e.yaml").write_text("hardware: zhenwu_810e\n")
            pd_810e = "pd-fixture-810e"
            recipe = workspace / "test/ppu/recipes/fixture/PD.yaml"
            recipe.with_name("PD810E.yaml").write_text(
                recipe.read_text()
                .replace("zhenwu_m890", "zhenwu_810e")
                .replace("mxfp4_fp8", "w8a8_int8")
            )
            (policies / f"{pd_810e}.yaml").write_text(
                (policies / f"{MODEL}.yaml")
                .read_text()
                .replace("fixture/PD.yaml", "fixture/PD810E.yaml")
                .replace(
                    "  e2e_perf:\n",
                    "  e2e_perf:\n    baseline_established: false\n"
                    "    gsm8k: true\n    accuracy_baseline_established: false\n",
                )
            )
            wheels = workspace / "evalscope-wheels"
            wheels.mkdir()
            (wheels / "test.whl").write_bytes(b"test")
            (wheels / "SHA256SUMS").write_text(
                f"{hashlib.sha256(b'test').hexdigest()}  test.whl\n"
            )
            for name in (
                "run_recipe_cluster.sh",
                "recipe_cluster_config.py",
                "recipe_publish.py",
                "recipe_image.py",
            ):
                (trusted / name).symlink_to(scripts / name)
            (trusted / "recipe_bundle.py").write_text(
                "# Bundle verification tested separately.\n"
            )
            git = root / "git"
            git.write_text(
                '#!/bin/sh\nif [ "$1" = -C ]; then\n'
                '  printf "%s\\n" 497f428746aa63fa29d2035c2f2063a7c64aad6a\n'
                f'else\n  printf "%s\\n" {SHA}\nfi\n'
            )
            git.chmod(0o700)
            env = {
                "PATH": f"{root}:{os.environ['PATH']}",
                "GITHUB_WORKSPACE": str(workspace),
                "GITHUB_RUN_ID": "123",
                "GITHUB_RUN_ATTEMPT": "1",
                "RUNNER_TEMP": str(root / "runner"),
                "PPU_CI_SOURCE_SHA": SHA,
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(scratch),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(root / "worker-view"),
                "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.example/ppu@sha256:{'b' * 64}",
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_FORWARD_EXECUTION_TIMEOUT": "true",
            }
            for tier, model, board, nodes, width, allow, status in (
                ("e2e_perf", SINGLE_MODEL, "ZW-M890P", 1, 8, False, 2),
                ("e2e_perf", MODEL, "ZW-M890P", 4, 8, False, 2),
                ("e2e_perf", MODEL, "ZW-M890P", "", 8, True, 2),
                ("e2e_perf", MODEL, "ZW-M890P", 0, 8, True, 2),
                ("e2e_perf", MODEL, "ZW-M890P", 65, 8, True, 2),
                ("e2e_perf", MODEL, "ZW-M890P", 2**64 + 2, 8, True, 2),
                ("e2e_perf", SINGLE_MODEL, "ZW-M890P", 1, 4, True, 2),
                ("e2e_perf", pd_810e, "OAM-810E", 2, 16, True, 1),
                ("e2e_perf", pd_810e, "OAM-810E", 3, 16, True, 2),
                ("e2e_perf", pd_810e, "OAM-810E", 4, 8, True, 2),
                ("e2e_perf", pd_810e, "OAM-810E", 4, 16, False, 2),
                ("e2e_perf", pd_810e, "OAM-810E", 4, 16, True, 0),
                ("fast_sanity", MODEL, "ZW-M890P", 1, 8, True, 2),
                ("fast_sanity", "fixture-810e", "OAM-810E", 1, 16, True, 2),
                ("fast_sanity", "fixture-810e", "OAM-810E", 1, 16, False, 0),
                ("e2e_perf", SINGLE_MODEL, "ZW-M890P", 1, 8, True, 0),
                ("e2e_perf", SMALL_MODEL, "ZW-M890P", 3, 8, True, 0),
                ("e2e_perf", MODEL, "ZW-M890P", 4, 8, True, 0),
                ("e2e_perf", MODEL, "ZW-M890P", 1, 8, True, 1),
                ("e2e_perf", SINGLE_MODEL, "ZW-M890P", 2, 8, True, 1),
                ("e2e_perf", SMALL_MODEL, "ZW-M890P", 4, 8, True, 1),
                ("e2e_perf", MODEL, "ZW-M890P", 3, 8, True, 1),
                ("e2e_perf", MODEL, "ZW-M890P", 64, 8, True, 1),
            ):
                with self.subTest(
                    tier=tier,
                    model=model,
                    board=board,
                    nodes=nodes,
                    width=width,
                    allow=allow,
                ):
                    backend.mkdir(parents=True, exist_ok=True)
                    (backend / "action.yml").write_text(
                        f'STAGE_TARBALL="{root}/stage/${{GITHUB_RUN_ID}}-x"\n'
                        "  execution_timeout_minutes:\n"
                    )
                    out = root / "output"
                    out.unlink(missing_ok=True)
                    result = subprocess.run(
                        ["bash", str(trusted / "run_recipe_cluster.sh"), "--prepare"],
                        cwd=workspace,
                        env={
                            **env,
                            "GITHUB_OUTPUT": str(out),
                            "TIER": tier,
                            "MODEL_KEY": model,
                            "RECIPE_NNODES": str(nodes),
                            "RECIPE_PPU_COUNT": str(width),
                            "PPU_CI_BOARD": board,
                            "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": str(allow).lower(),
                            "PPU_CI_PD_GSM8K": str(model == pd_810e).lower(),
                            "PPU_CI_NIGHTLY_QUEUE_MINUTES": "720" if nodes == 1 else "",
                            "PPU_CI_GSM8K_PATH": str(root / "gsm8k"),
                        },
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    context = json.loads(
                        (root / "runner/ppu-cluster-context.json").read_text()
                    )
                    raw = Path(context["raw"])
                    log = (raw / "launcher.log").read_text()
                    self.assertEqual(result.returncode, status, log)
                    self.assertEqual(
                        (raw / "ranks/barrier").is_dir(),
                        status == 0 and tier == "e2e_perf",
                    )
                    if status:
                        self.assertFalse(out.exists())
                        if tier == "e2e_perf":
                            if status == 1:
                                self.assertIn("PPU board check rejected", log)
                            elif not nodes or not 1 <= nodes <= 64:
                                self.assertIn(
                                    "PD node count must be provided in 1..64", log
                                )
                            elif not allow:
                                self.assertIn("host access is not authorized", log)
                            else:
                                self.assertIn("Unsupported whole-host allocation", log)
                        continue
                    output = out.read_text()
                    self.assertEqual(
                        f"PPU_CI_GSM8K_PATH={root}/gsm8k" in output, model == pd_810e
                    )
                    self.assertEqual("PPU_CI_PD_GSM8K=true" in output, model == pd_810e)
                    self.assertIn("launch_mode=each-node\n", output)
                    worker_dir = root / "worker-view" / raw.name
                    self.assertIn(
                        f"host_volumes={root}/jit:/recipe-jit,{raw}:{worker_dir}:rw\n",
                        output,
                    )
                    self.assertIn(f"nnodes={nodes if nodes > 1 else 0}\n", output)
                    self.assertIn(f"nproc_per_node={width}\n", output)
                    self.assertIn("ready=true\n", output)
                    self.assertEqual(context["worker_pod_count"], nodes)
                    for flag in ("host_network", "host_ipc", "privileged"):
                        self.assertEqual(
                            f"{flag}: true\n" in output, tier == "e2e_perf"
                        )
                    self.assertNotIn("host_pid", output)
                    if tier == "e2e_perf":
                        queue = 720 if nodes == 1 else 330
                        self.assertIn(f"\ntimeout_minutes={queue}\n", output)
                        self.assertIn("execution_timeout_minutes=330\n", output)
                        self.assertEqual(
                            {p.parent.name for p in raw.glob("ranks/rank-*/results")},
                            {f"rank-{rank}" for rank in range(1, nodes)},
                        )
                    else:
                        self.assertIn('memory: "1600Gi"\n', output)

    def test_pd_worker_accepts_bounded_whole_host_allocations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            (root / "cache/hub").mkdir(parents=True)
            (root / "jit").mkdir()
            pod = scripts / "run_recipe_pod.sh"
            pod.write_text(
                (ROOT / "scripts/ci/ppu" / pod.name)
                .read_text()
                .replace("/workspace/source", str(root))
                .replace("/recipe-jit", str(root / "jit"))
            )
            for name, text in {
                "recipe_bundle.py": "print('test-cache-key')\n",
                "recipe_multinode_rendezvous.sh": "printf '192.0.2.1:29500\\n'\n",
                "recipe_multinode_gid_index.sh": "printf '3\\n'\n",
                "recipe_multinode_gloo_iface.sh": "printf 'eth0\\n'\n",
                "recipe_container.sh": (
                    'printf "%s/%s\\n" "$PPU_CI_NODE_RANK" "$PPU_CI_NNODES"'
                    ' > "$PPU_CI_ARTIFACT_DIR/invocation"\n'
                    'if [[ -n "${PPU_CI_EVAL_WHEEL_DIR:-}" ]]; then\n'
                    '    printf "%s" "$PPU_CI_EVAL_WHEEL_DIR"'
                    ' > "$PPU_CI_ARTIFACT_DIR/eval-wheels"\n'
                    "fi\n"
                ),
            }.items():
                (scripts / name).write_text(text)
            git = root / "git"
            git.write_text(f"#!/bin/sh\nprintf '%s\\n' '{SHA}'\n")
            git.chmod(0o700)
            # The worker uses GNU stat; these tests also run on non-GNU hosts.
            stat = root / "stat"
            stat.write_text(
                f"#!{sys.executable}\n"
                "import os, stat, sys\n"
                "st = os.lstat(sys.argv[-1])\n"
                "print(format(stat.S_IMODE(st.st_mode), 'o')"
                " if sys.argv[2] == '%a' else st.st_uid)\n"
            )
            stat.chmod(0o700)
            for nodes, rank, board, width, accepted in (
                (1, 0, "ZW-M890P", 8, True),
                (2, 1, "ZW-M890P", 8, True),
                (4, 3, "ZW-M890P", 8, True),
                (6, 5, "ZW-M890P", 8, True),
                (64, 63, "ZW-M890P", 8, True),
                ("", 0, "ZW-M890P", 8, False),
                (0, 0, "ZW-M890P", 8, False),
                (65, 0, "ZW-M890P", 8, False),
                (2**64 + 2, 0, "ZW-M890P", 8, False),
                (2, 2, "ZW-M890P", 8, False),
                (2, 2**64, "ZW-M890P", 8, False),
                (1, 0, "ZW-M890P", 4, False),
                (1, 0, "OAM-810E", 16, False),
                (2, 0, "OAM-810E", 16, True),
                (2, 1, "OAM-810E", 16, True),
                (3, 0, "OAM-810E", 16, False),
                (4, 3, "OAM-810E", 16, True),
                (4, 3, "OAM-810E", 8, False),
            ):
                with (
                    self.subTest(nodes=nodes, rank=rank, board=board, width=width),
                    tempfile.TemporaryDirectory(dir=root) as artifacts,
                ):
                    raw = Path(artifacts)
                    result = subprocess.run(
                        ["bash", str(pod)],
                        env={
                            "PATH": f"{root}:{os.environ['PATH']}",
                            "TIER": "e2e_perf",
                            "MODEL_KEY": MODEL,
                            "PPU_CI_BOARD": board,
                            "RECIPE_PPU_COUNT": str(width),
                            "RECIPE_NNODES": str(nodes),
                            "NODE_RANK": str(rank),
                            "PPU_CI_WORKER_ARTIFACT_DIR": str(raw),
                            "PPU_CI_SOURCE_SHA": SHA,
                            "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                            "PPU_CI_RECIPE_IMAGE_KEY": "a" * 64,
                            "PPU_CI_PD_GSM8K": str(board == "OAM-810E").lower(),
                            "PPU_CI_GSM8K_PATH": str(root / "cache"),
                        },
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if not accepted:
                        self.assertEqual(result.returncode, 2, result.stderr)
                        self.assertFalse((raw / "ranks").exists())
                        continue
                    worker = raw if rank == 0 else raw / f"ranks/rank-{rank}"
                    self.assertEqual(
                        result.returncode, 0, (worker / "runtime.log").read_text()
                    )
                    self.assertEqual(
                        (worker / "invocation").read_text(), f"{rank}/{nodes}\n"
                    )
                    wheels = worker / "eval-wheels"
                    if rank == 0 and board == "OAM-810E":
                        self.assertEqual(
                            wheels.read_text(), str(root / "evalscope-wheels")
                        )
                    else:
                        self.assertFalse(wheels.exists())

    def test_existing_multinode_slot_eval_skip_and_checked_public_only(self):
        jobs = self.nightly["jobs"]
        multi = jobs["recipe-sanity-multinode"]
        self.assertIn("'E2E Performance'", multi["name"])
        self.assertIn("${{ matrix.nnodes }}x${{ matrix.ppu_count }}", multi["name"])
        self.assertNotIn("max-parallel", multi["strategy"])
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes }}")
        self.assertEqual(multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count }}")
        single = jobs["recipe-sanity"]["env"]
        self.assertEqual(single["RECIPE_NNODES"], "1")
        for tier, row, width in (
            ("e2e_perf", {}, ""),
            ("e2e_perf", {"ppu_count": 8}, "8"),
            ("model_sanity", {}, "8"),
            ("model_sanity", {"ppu_count": 4}, "4"),
        ):
            context = {"needs": {"plan": {"outputs": {"tier": tier}}}, "matrix": row}
            self.assertEqual(rendered(single["RECIPE_PPU_COUNT"], context), width)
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
                "t-head/ci-infra/cluster-run@497f428746aa63fa29d2035c2f2063a7c64aad6a",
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
            for tier, gsm8k, enabled in (
                ("model_sanity", False, True),
                ("e2e_perf", False, False),
                ("e2e_perf", True, True),
                ("fast_sanity", True, False),
            ):
                with self.subTest(job=name, tier=tier, gsm8k=gsm8k):
                    context = {
                        "needs": {"plan": {"outputs": {"tier": tier}}},
                        "matrix": {"gsm8k": gsm8k},
                    }
                    flag = rendered(job["env"]["PPU_CI_PD_GSM8K"], context)
                    self.assertEqual(
                        flag, "true" if tier == "e2e_perf" and gsm8k else "false"
                    )
                    self.assertEqual(
                        expression(
                            evaluator["if"],
                            {"env": {"TIER": tier, "PPU_CI_PD_GSM8K": flag}},
                        ),
                        enabled,
                    )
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
                "NEEDS_EVALSCOPE": "false",
                "EVALSCOPE_RESULT": "skipped",
                "HAS_SINGLE": "false",
                "HAS_810E": "false",
                "HAS_MULTI": "true",
            }
            for update, expected in (
                ({}, 0),
                ({"SINGLE_RESULT": "failure", "HAS_SINGLE": "true"}, 1),
                ({"MULTI_RESULT": "skipped"}, 1),
                ({"NEEDS_EVALSCOPE": "true"}, 1),
                ({"NEEDS_EVALSCOPE": "true", "EVALSCOPE_RESULT": "success"}, 0),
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

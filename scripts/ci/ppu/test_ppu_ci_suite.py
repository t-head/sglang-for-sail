import fnmatch
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

RUNNER = Path(__file__).resolve().parents[3] / "test/run_suite.py"
# Only core smoke coverage is required; additional registered UTs remain unrestricted.
REQUIRED_CORE_SMOKE = {
    "core/test_basic_sanity.py",
    "core/test_basic_sanity_eagle3.py",
    "core/test_basic_sanity_dflash.py",
}
REGISTRY_MODULE = "sglang.test.ci.ci_register"
registry_path = RUNNER.parent.parent / "python/sglang/test/ci/ci_register.py"
registry_spec = importlib.util.spec_from_file_location(REGISTRY_MODULE, registry_path)
registry = importlib.util.module_from_spec(registry_spec)
# The infrastructure tests need the real registration parser but no inference runtime.
with patch.dict(sys.modules, {REGISTRY_MODULE: registry}):
    registry_spec.loader.exec_module(registry)
    from run_speculative_sanity import select_tests


def load_runner(path=RUNNER):
    spec = importlib.util.spec_from_file_location("ppu_suite_runner", path)
    runner = importlib.util.module_from_spec(spec)
    # Exercise discovery without importing device code or installing UI dependencies.
    with patch.dict(
        sys.modules,
        {
            REGISTRY_MODULE: registry,
            "tabulate": SimpleNamespace(),
            "sglang.test.ci.ci_utils": SimpleNamespace(run_unittest_files=Mock()),
        },
    ):
        spec.loader.exec_module(runner)
    runner.pretty_print_tests = Mock()
    return runner


class TestPPUCISuite(unittest.TestCase):
    def test_single_ppu_registration_selects_board_estimate(self):
        suite = "extra-test-1-gpu-ppu"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test_case.py"
            path.write_text(
                f'register_ppu_ci(est_time={{"sm89": 114, "sm80": 443}}, suite="{suite}")\n'
                f'register_cpu_ci(17, "base-a-test-cpu")\n'
            )
            for board, expected in (("", 114), ("ZW-M890P", 114), ("OAM-810E", 443)):
                with (
                    self.subTest(board=board),
                    patch.dict(os.environ, PPU_CI_BOARD=board),
                ):
                    tests, _ = registry.ut_parse_one_file(str(path))
                    self.assertEqual(
                        [(t.effective_suite, t.est_time) for t in tests],
                        [(suite, expected), ("base-a-test-cpu", 17)],
                    )
            path.write_text(f'register_ppu_ci(15, "{suite}")\n')
            with patch.dict(os.environ, PPU_CI_BOARD="OAM-810E"):
                self.assertEqual(
                    registry.ut_parse_one_file(str(path))[0][0].est_time, 15
                )
            for value in ('{"sm89": 114}', '{"sm89": 114, "sm80": duration}'):
                path.write_text(f'register_ppu_ci({value}, "{suite}")\n')
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(ValueError, "PPU est_time"),
                ):
                    registry.ut_parse_one_file(str(path))

    def test_manual_checks_are_not_ci_registered(self):
        files = list(Path(__file__).parent.glob("test_ppu_ci_*.py"))
        self.assertCountEqual(
            [path.name for path in files],
            [
                "test_ppu_ci_dependencies.py",
                "test_ppu_ci_docker.py",
                "test_ppu_ci_suite.py",
            ],
        )
        for path in files:
            with self.subTest(path=path.name):
                self.assertEqual(registry.ut_parse_one_file(str(path)), ([], True))
        self.assertEqual(
            list((RUNNER.parent / "registered").rglob("test_ppu_ci_*.py")), []
        )

    def test_qsa_shared_k_numerical_suite_is_ppu_only(self):
        path = (
            RUNNER.parent
            / "registered/kernels/ops/attention/qsa/test_qsa_shared_k_verify.py"
        )
        tests = registry.collect_tests([str(path)])
        self.assertEqual(
            [(test.backend, test.effective_suite) for test in tests],
            [(registry.HWBackend.PPU, "extra-test-1-gpu-ppu")],
        )

    def test_gdn_registrations_use_current_suites(self):
        registered = RUNNER.parent / "registered"
        paths = [
            "unit/layers/attention/test_gdn_pla_prefill.py",
            "unit/layers/attention/test_mamba_track_state_dtype.py",
            "kernels/ops/attention/test_gdn_pla_prefill.py",
        ]
        tests = registry.collect_tests([str(registered / path) for path in paths])
        self.assertEqual(len(tests), 3)
        self.assertCountEqual(
            [(test.backend, test.effective_suite) for test in tests],
            [
                (registry.HWBackend.CPU, "base-a-test-cpu"),
                (registry.HWBackend.CPU, "base-a-test-cpu"),
                (registry.HWBackend.PPU, "extra-test-1-gpu-ppu"),
            ],
        )

    def assert_ppu_suite_registrations(self, registered):
        files = [
            str(path)
            for path in registered.rglob("*.py")
            if path.name not in ("conftest.py", "__init__.py")
        ]
        tests = registry.collect_tests(files)
        runner = load_runner()
        ppu_tests = [test for test in tests if test.backend == registry.HWBackend.PPU]
        runner.validate_all_suites(ppu_tests)
        enabled, _ = runner.filter_tests(
            ppu_tests,
            registry.HWBackend.PPU,
            runner.PER_COMMIT_SUITES[registry.HWBackend.PPU],
        )
        self.assertTrue(enabled, "The PPU suite must not be empty")
        enabled_paths = {
            Path(test.filename).relative_to(registered).as_posix() for test in enabled
        }
        missing = REQUIRED_CORE_SMOKE - enabled_paths
        self.assertFalse(
            missing, f"Required PPU core smoke tests are not enabled: {sorted(missing)}"
        )
        for test in enabled:
            with self.subTest(path=test.filename):
                _, has_main = registry.ut_parse_one_file(test.filename)
                self.assertTrue(
                    has_main, "Registered PPU tests need a main entry point"
                )

    def test_ppu_suite_has_runnable_registrations(self):
        self.assert_ppu_suite_registrations(RUNNER.parent / "registered")

    def test_core_smoke_deregistration_or_filtering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            registered = Path(tmp) / "registered"
            (registered / "core").mkdir(parents=True)
            for name in REQUIRED_CORE_SMOKE:
                (registered / name).write_bytes(
                    (RUNNER.parent / "registered" / name).read_bytes()
                )
            # An additional kernel must be allowed without extending the core subset.
            (registered / "test_new_kernel.py").write_text(
                "from sglang.test.ci.ci_register import register_ppu_ci\n"
                'register_ppu_ci(est_time=1, suite="extra-test-1-gpu-ppu")\n'
                'if __name__ == "__main__":\n    print("fixture")\n'
            )
            self.assert_ppu_suite_registrations(registered)
            for name in sorted(REQUIRED_CORE_SMOKE):
                path = registered / name
                original = path.read_text()
                registration = next(
                    line
                    for line in original.splitlines()
                    if line.startswith("register_ppu_ci(")
                )
                for state in ("removed", "disabled", "nightly"):
                    with self.subTest(path=name, state=state):
                        replacement = {
                            "removed": "",
                            "disabled": registration[:-1] + ', disabled="fixture")',
                            "nightly": registration[:-1] + ", nightly=True)",
                        }[state]
                        path.write_text(original.replace(registration, replacement))
                        if state == "removed":
                            remaining = registry.collect_tests([str(path)])
                            self.assertTrue(remaining)
                            self.assertTrue(
                                all(
                                    test.backend != registry.HWBackend.PPU
                                    for test in remaining
                                )
                            )
                        with self.assertRaisesRegex(
                            AssertionError, "Required PPU core smoke"
                        ):
                            self.assert_ppu_suite_registrations(registered)
                        path.write_text(original)

    def test_new_ppu_registration_is_discovered_without_a_file_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "test/run_suite.py"
            registered = script.parent / "registered/nested"
            registered.mkdir(parents=True)
            script.write_bytes(RUNNER.read_bytes())

            def add_test(
                name, marker="register_ppu_ci", options="", suite="extra-test-1-gpu-ppu"
            ):
                path = registered / name
                path.write_text(
                    f"from sglang.test.ci.ci_register import {marker}\n"
                    f'{marker}(est_time=1, suite="{suite}"{options})\n'
                    'raise RuntimeError("Discovery must not execute test modules")\n'
                    'if __name__ == "__main__":\n    print("fixture")\n'
                )
                return str(path)

            expected = {add_test("test_existing.py")}
            add_test("test_disabled.py", options=', disabled="unsupported"')
            add_test("test_nightly.py", options=", nightly=True")
            add_test("test_cpu.py", marker="register_cpu_ci", suite="base-a-test-cpu")
            runner = load_runner(script)
            for added in (False, True):
                if added:
                    expected.add(add_test("test_new_kernel.py"))
                with (
                    self.subTest(added=added),
                    patch.object(
                        runner, "run_unittest_files", return_value=0
                    ) as execute,
                    patch.object(
                        sys,
                        "argv",
                        [str(script), "--hw", "ppu", "--suite", "extra-test-1-gpu-ppu"],
                    ),
                ):
                    with self.assertRaises(SystemExit) as result:
                        runner.main()
                    self.assertEqual(result.exception.code, 0)
                    self.assertEqual(
                        {test.filename for test in execute.call_args.args[0]}, expected
                    )

    def test_ppu_suite_contains_both_speculative_sanity_files(self):
        registered = RUNNER.parent / "registered"
        ppu_tests = select_tests(RUNNER.parent.parent)
        self.assertCountEqual(
            [
                Path(test.filename).relative_to(registered).as_posix()
                for test in ppu_tests
            ],
            ["core/test_basic_sanity_eagle3.py", "core/test_basic_sanity_dflash.py"],
        )

    def test_runtime_requires_a_nonempty_fully_passing_summary(self):
        source = Path(__file__).with_name("build_and_test.sh").read_text()
        marker = 'cd "$artifacts"\n'
        self.assertIn(marker, source)
        script = (
            "\n".join(source.splitlines()[:2])
            + "\n"
            + marker
            + source.split(marker, 1)[1]
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo with spaces"
            (root / "scripts/ci/ppu").mkdir(parents=True)
            (root / "test").mkdir(parents=True)
            artifacts = root / "artifacts"
            artifacts.mkdir()
            fixture = (
                "import os, sys\n"
                "sys.stderr.buffer.write(bytes.fromhex(os.environ['FIXTURE_RAW']))\n"
                "sys.stderr.buffer.flush()\n"
                "print(os.environ['FIXTURE_SUMMARY'], file=sys.stderr)\n"
                "sys.exit(int(os.environ['FIXTURE_EXIT']))\n"
            )
            (root / "scripts/ci/ppu/run_speculative_sanity.py").write_text(fixture)
            (root / "test/run_suite.py").write_text(fixture)
            cases = (
                ("Test Summary: 1/1 passed", 0, 0),
                ("Test Summary: 19/19 passed", 0, 0),
                ("Test Summary: 20/20 passed", 0, 0),
                ("Test Summary: 0/0 passed", 0, 1),
                ("Test Summary: 19/20 passed", 0, 1),
                ("Test Summary: 21/20 passed", 0, 1),
                ("Test Summary: 20/20 passed", 7, 7),
                ("Test Summary: 20/20 passed (incomplete)", 0, 1),
                ("Test Summary: 1/1 passed\nTest Summary: 1/1 passed", 0, 1),
                ("", 0, 1),
            )
            cases = tuple((*case, "") for case in cases) + (
                ("Test Summary: 20/20 passed", 0, 0, "ff0a"),
                ("Test Summary: 19/20 passed", 255, 255, "ff0a"),
                ("Test Summary: 20/20 passed", 255, 255, "ff0a"),
                ("", 255, 255, "ff0a"),
            )
            for phase in ("legacy", "test"):
                for summary, exit_code, expected, raw in cases:
                    with self.subTest(
                        phase=phase, summary=summary, exit_code=exit_code, raw=raw
                    ):
                        result = subprocess.run(
                            ["bash", "-c", script],
                            env=dict(
                                os.environ,
                                phase=phase,
                                repo=str(root),
                                artifacts=str(artifacts),
                                FIXTURE_SUMMARY=summary,
                                FIXTURE_EXIT=str(exit_code),
                                FIXTURE_RAW=raw,
                            ),
                            capture_output=True,
                            timeout=10,
                        )
                        self.assertEqual(
                            result.returncode, expected, result.stdout + result.stderr
                        )
                        self.assertNotIn(b"UnicodeDecodeError", result.stderr)
                        if raw:
                            self.assertIn(
                                bytes.fromhex(raw),
                                (artifacts / "sanity.log").read_bytes(),
                            )


class TestPPUCIWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        cls.workflow = yaml.safe_load(path.read_text())
        cls.jobs = cls.workflow["jobs"]

    def test_cooldown_is_rechecked_before_work_on_partial_reruns(self):
        root = RUNNER.parent.parent / ".github/workflows"
        action = "t-head/sglang-for-sail/.github/actions/ppu-rerun-cooldown@sail_ci_cd"
        approval = yaml.safe_load((root / "ppu-approval.yml").read_text())
        gate = approval["jobs"]["approval"]
        cooldown, marker = gate["steps"][-2:]
        self.assertEqual(cooldown["id"], "cooldown")
        self.assertEqual(cooldown["uses"], action)
        self.assertEqual(marker["name"], "PPU cooldown denied")
        self.assertEqual(
            marker["if"],
            "failure() && steps.cooldown.outcome == 'failure' && "
            "steps.cooldown.outputs.denial-reason == 'cooldown'",
        )
        self.assertEqual(gate["outputs"]["approval-label"], "${{ inputs.label }}")
        self.assertEqual(cooldown["with"]["approval-label"], "${{ inputs.label }}")
        self.assertEqual(
            approval[True]["workflow_call"]["outputs"]["approval-label"]["value"],
            "${{ jobs.approval.outputs.approval-label }}",
        )
        self.assertIn(
            "steps.cooldown.outcome == 'success'", gate["outputs"]["approved"]
        )
        self.assertIn("github.run_attempt", gate["outputs"]["cooldown-attempt"])
        self.assertEqual(approval["permissions"]["actions"], "read")
        self.assertEqual(approval["permissions"]["pull-requests"], "read")

        for name, parent, protected in (
            ("pr-test-ppu", "check-changes", ("ppu-ci-selftest", "ppu-build")),
            ("nightly-test-ppu", "pr-gate", ("plan",)),
            (
                "nightly-test-ppu",
                "plan",
                (
                    "ppu-build",
                    "evalscope-wheels",
                    "recipe-sanity",
                    "recipe-sanity-810e",
                    "recipe-sanity-multinode",
                ),
            ),
            (
                "pr-test-cpu-unit",
                "cpu-unit-approval",
                ("cpu-unit-plan", "cpu-unit-shard"),
            ),
        ):
            workflow = yaml.safe_load((root / f"{name}.yml").read_text())
            jobs = workflow["jobs"]
            if parent in ("check-changes", "plan"):
                expected = "needs.pr-gate.outputs.approval-label"
                if parent == "check-changes":
                    expected += " || needs.pr-gate-perf.outputs.approval-label"
                self.assertEqual(
                    jobs[parent]["outputs"]["approval-label"], "${{ " + expected + " }}"
                )
                self.assertIn(
                    "needs.pr-gate.outputs.cooldown-attempt",
                    jobs[parent]["outputs"]["cooldown-attempt"],
                )
            for job_id in protected:
                with self.subTest(workflow=name, job=job_id):
                    job = jobs[job_id]
                    step = job["steps"][0]
                    self.assertEqual(step["uses"], action)
                    self.assertEqual(
                        step["with"]["approval-label"],
                        "${{ needs." + parent + ".outputs.approval-label }}",
                    )
                    if job_id == "recipe-sanity-multinode":
                        self.assertEqual(
                            step["with"]["require-multinode"],
                            "${{ needs.plan.outputs.tier != 'e2e_perf' && "
                            "needs.pr-gate-multinode.outputs.approval-label != 'run-ci-ppu' }}",
                        )
                    elif job_id == "plan":
                        self.assertEqual(
                            step["with"]["require-multinode"],
                            "${{ github.event.action == 'labeled' && "
                            "github.event.label.name == 'run-ci-ppu-multinode' }}",
                        )
                    on_pr = "github.event_name == 'pull_request_target'"
                    stale = (
                        f"needs.{parent}.outputs.cooldown-attempt != github.run_attempt"
                    )
                    if job_id == "recipe-sanity-multinode":
                        # A fresh primary gate can coexist with cached multi-node approval.
                        self.assertEqual(step["if"], on_pr)
                    elif job_id == "plan":
                        self.assertEqual(
                            step["if"],
                            f"{on_pr} && ({stale} || "
                            "github.event.label.name == 'run-ci-ppu-multinode')",
                        )
                    else:
                        self.assertEqual(step["if"], f"{on_pr} && {stale}")
                    permissions = job.get("permissions", workflow["permissions"])
                    self.assertEqual(permissions["actions"], "read")
                    self.assertEqual(permissions["pull-requests"], "read")

    def test_runtime_image_is_only_configured_by_runner_environment(self):
        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        for event in ("workflow_dispatch", "workflow_call"):
            self.assertNotIn("runtime_image", workflow["on"][event]["inputs"])
        self.assertNotIn("PPU_CI_RUNTIME_IMAGE", path.read_text())

    def test_shared_ci_changes_do_not_require_ppu_labels(self):
        """Shared CI edits must not opt unrelated PRs into the PPU label gate."""
        step = next(
            step
            for step in self.jobs["check-changes"]["steps"]
            if step.get("id") == "filter"
        )
        patterns = yaml.safe_load(step["with"]["filters"])["ppu"]
        for path, expected in (
            ("python/sglang/test/ci/ci_register.py", False),
            ("python/sglang/test/ci/ci_utils.py", False),
            ("test/run_suite.py", False),
            ("test/registered/core/test_basic_sanity_eagle3.py", False),
            ("test/registered/core/test_basic_sanity_dflash.py", False),
            (".github/workflows/pr-test-ppu.yml", True),
            ("scripts/ci/ppu/run_test.sh", True),
            ("python/sglang/srt/platforms/sail.py", True),
            ("scripts/ci/ppu/test_ppu_ci_suite.py", True),
        ):
            with self.subTest(path=path):
                self.assertEqual(
                    any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns),
                    expected,
                )

    def test_release_code_and_explicit_label_are_in_scope(self):
        check = self.jobs["check-changes"]
        step = next(step for step in check["steps"] if step.get("id") == "filter")
        patterns = yaml.safe_load(step["with"]["filters"])["release-code"]
        for path in (
            "python/sglang/srt/managers/scheduler.py",
            "python/sglang/kernels/aot/csrc/elementwise/topk.cu",
            "sgl-kernel/csrc/elementwise/example.cu",
        ):
            with self.subTest(path=path):
                self.assertTrue(
                    any(fnmatch.fnmatchcase(path, pattern) for pattern in patterns)
                )
        output = check["outputs"]["ppu"]
        self.assertIn("steps.filter.outputs.release-code == 'true'", output)
        self.assertIn("startsWith(github.base_ref, 'release/')", output)
        self.assertIn("github.base_ref == 'yuhe/v1.0.0'", output)
        self.assertIn("needs.pr-gate.outputs.approved == 'true'", output)

    def test_cluster_jobs_use_fresh_approval_and_thead_cpu_runner(self):
        for name, cluster_jobs in (
            ("pr-test-ppu", ("ppu-cluster-config", "ppu-legacy-sanity")),
            ("nightly-test-ppu", ("cluster-preflight", "recipe-sanity")),
        ):
            with self.subTest(workflow=name):
                source = RUNNER.parent.parent / f".github/workflows/{name}.yml"
                workflow = yaml.load(source.read_text(), Loader=yaml.BaseLoader)
                self.assertIn("pull_request_target", workflow["on"])
                self.assertNotIn("pull_request", workflow["on"])
                jobs = workflow["jobs"]
                self.assertEqual(
                    jobs["pr-gate"]["uses"], "./.github/workflows/ppu-approval.yml"
                )
                for job in cluster_jobs:
                    self.assertEqual(jobs[job]["runs-on"], "k8s-runner-group-cpu-thead")
        approval = yaml.load(
            (RUNNER.parent.parent / ".github/workflows/ppu-approval.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        self.assertIn("sha", approval["on"]["workflow_call"]["outputs"])
        nightly = yaml.load(
            (
                RUNNER.parent.parent / ".github/workflows/nightly-test-ppu.yml"
            ).read_text(),
            Loader=yaml.BaseLoader,
        )
        plan_checkout = next(
            step["with"]["ref"]
            for step in nightly["jobs"]["plan"]["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        self.assertTrue(
            plan_checkout.startswith("${{ needs.pr-gate.outputs.sha ||"),
            plan_checkout,
        )
        pr_checkout = self.jobs["check-changes"]["steps"][0]["with"]["ref"]
        self.assertTrue(
            pr_checkout.startswith("${{ needs.pr-gate.outputs.sha ||"),
            pr_checkout,
        )

    def test_protected_recipe_job_forwards_matrix_device_count(self):
        source = RUNNER.parent.parent / ".github/workflows/nightly-test-ppu.yml"
        workflow = yaml.load(source.read_text(), Loader=yaml.BaseLoader)
        job = workflow["jobs"]["recipe-sanity"]
        self.assertIn("matrix.ppu_count", job["env"]["RECIPE_PPU_COUNT"])

    def test_device_jobs_require_build_and_cpu_checks(self):
        selftests = self.jobs["ppu-ci-selftest"]
        self.assertEqual(selftests["runs-on"], "ubuntu-latest")
        self.assertCountEqual(selftests["needs"], ["check-changes"])
        self.assertCountEqual(
            self.jobs["check-changes"]["needs"], ["pr-gate", "pr-gate-perf"]
        )
        self.assertIn(
            "bash scripts/ci/ppu/run_selftests.sh", selftests["steps"][-1]["run"]
        )
        for job in ("ppu-build", "ppu-cluster-config"):
            self.assertCountEqual(
                self.jobs[job]["needs"], ["check-changes", "ppu-ci-selftest"]
            )
        self.assertCountEqual(
            self.jobs["ppu-legacy-sanity"]["needs"],
            ["check-changes", "pr-gate", "ppu-build", "ppu-cluster-config"],
        )
        common = [
            "lane-validation",
            "check-changes",
            "ppu-ci-selftest",
            "ppu-build",
            "ppu-cluster-config",
        ]
        self.assertCountEqual(
            self.jobs["pr-test-ppu-finish"]["needs"],
            common
            + [
                "pr-gate",
                "ppu-fast-sanity",
                "cpu-unit-test",
                "ppu-unit-test",
                "ppu-light-perf",
            ],
        )
        self.assertCountEqual(
            self.jobs["pr-test-ppu-e2e-perf-finish"]["needs"],
            common + ["pr-gate-perf", "ppu-e2e-perf"],
        )
        self.assertEqual(
            self.jobs["ppu-legacy-sanity"]["if"],
            "!cancelled() && inputs.run_legacy_sanity == true && needs.check-changes.outputs.ppu == 'true' && needs.ppu-build.result == 'success' && needs.ppu-cluster-config.result == 'success'",
        )
        self.assertIn(
            "needs.pr-gate.result != 'success'",
            self.jobs["pr-test-ppu-finish"]["if"],
        )
        runtime = RUNNER.parent.parent / "scripts/ci/ppu/build_and_test.sh"
        self.assertNotIn("--hw cpu", runtime.read_text())

    def test_lint_and_pr_workflows_wire_recipe_validation_and_command_diff(self):
        lint_wf = yaml.load(
            (RUNNER.parent.parent / ".github/workflows/lint.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        lint = lint_wf["jobs"]["lint"]
        selftest = self.jobs["ppu-ci-selftest"]
        self.assertEqual(lint["permissions"], {"contents": "read"})
        self.assertEqual(
            selftest["permissions"],
            {"actions": "read", "contents": "read", "pull-requests": "read"},
        )
        for job in (lint, selftest):
            recipe_step = next(
                step
                for step in job["steps"]
                if "ppu_recipe.py render-matrix" in step.get("run", "")
            )
            if job is lint:
                self.assertEqual(recipe_step.get("if"), "${{ !cancelled() }}")
            checkout = next(
                step["with"]
                for step in job["steps"]
                if step.get("uses", "").startswith("actions/checkout@")
                and not step["with"].get("path")
            )
            self.assertEqual(
                recipe_step["env"]["MATRIX_REPOSITORY"],
                checkout.get("repository", "${{ github.repository }}"),
            )
            run = recipe_step["run"]
            self.assertIn("ppu_recipe.py validate --all --sglang-parser skip", run)
            self.assertIn("ppu_recipe.py diff", run)
            self.assertIn(
                '--github-source "$MATRIX_REPOSITORY@$(git rev-parse HEAD)"', run
            )
            self.assertIn('--output "$RUNNER_TEMP/PPU-Recipe-CI-Matrix.md"', run)
            self.assertIn('--summary "$GITHUB_STEP_SUMMARY"', run)
            upload = next(
                step
                for step in job["steps"]
                if step.get("with", {}).get("name") == "ppu-recipe-matrix"
            )
            self.assertTrue(upload["uses"].startswith("actions/upload-artifact@"))
            self.assertEqual(
                upload["with"]["path"], "${{ runner.temp }}/PPU-Recipe-CI-Matrix.md"
            )

    def test_jobs_check_out_the_triggering_ref_and_verify_the_pinned_sha(self):
        check = self.jobs["check-changes"]
        self.assertIn("github.sha", check["steps"][0]["with"]["ref"])
        self.assertIn(
            "github.event.pull_request.head.sha", check["outputs"]["source-sha"]
        )
        for name in ("ppu-build", "ppu-legacy-sanity"):
            with self.subTest(job=name):
                job = self.jobs[name]
                checkout = next(
                    step
                    for step in job["steps"]
                    if step.get("uses", "").startswith("actions/checkout@")
                )
                self.assertEqual(
                    checkout["with"]["ref"],
                    "${{ needs.check-changes.outputs.source-sha }}",
                )
                self.assertEqual(
                    job["env"]["PPU_CI_SOURCE_SHA"],
                    "${{ needs.check-changes.outputs.source-sha }}",
                )

    def test_sanity_runs_on_every_ppu_generation_with_private_retention(self):
        sanity = self.jobs["ppu-legacy-sanity"]
        self.assertEqual(sanity["runs-on"], "k8s-runner-group-cpu-thead")
        self.assertIs(sanity["strategy"]["fail-fast"], False)
        self.assertEqual(
            sanity["strategy"]["matrix"]["board"], ["ZW-M890P", "OAM-810E"]
        )
        self.assertIn("matrix.board", sanity["name"])
        uploads = [
            step
            for step in sanity["steps"]
            if step.get("uses", "").startswith("actions/upload-artifact@")
        ]
        self.assertEqual(len(uploads), 1)
        self.assertEqual(uploads[0]["with"]["path"], "ppu-public/legacy.json")
        self.assertEqual(
            uploads[0]["if"], "always() && steps.evidence.outputs.approved == 'true'"
        )
        steps = {step["id"]: step for step in sanity["steps"] if "id" in step}
        self.assertIn(
            'recipe_publish.py" --verify-only ppu-public/legacy.json',
            steps["evidence"]["run"],
        )
        self.assertEqual(
            steps["cluster"]["uses"],
            "t-head/ci-infra/cluster-run@497f428746aa63fa29d2035c2f2063a7c64aad6a",
        )
        self.assertEqual(
            steps["cluster"]["with"]["log_dir"],
            "${{ steps.prepare.outputs.log_dir }}",
        )
        self.assertIn(
            'exec bash "$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --prepare',
            steps["prepare"]["run"],
        )
        self.assertIn(
            'exec bash "$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --finalize',
            steps["finalize"]["run"],
        )
        expected_cancelled = (
            "${{ (job.status == 'cancelled' || steps.prepare.outcome == 'cancelled'"
            " || steps.cluster.outcome == 'cancelled') && 'true' || 'false' }}"
        )
        self.assertEqual(
            steps["finalize"]["env"]["WORKFLOW_CANCELLED"],
            expected_cancelled,
        )
        for wf_name in ("pr-test-ppu.yml", "nightly-test-ppu.yml"):
            wf = yaml.load(
                (RUNNER.parent.parent / ".github/workflows" / wf_name).read_text(),
                Loader=yaml.BaseLoader,
            )
            for key, val in (wf.get("env") or {}).items():
                self.assertNotIn("cancelled()", str(val), f"{wf_name} env.{key}")
            for job_id, job in (wf.get("jobs") or {}).items():
                for key, val in (job.get("env") or {}).items():
                    self.assertNotIn(
                        "cancelled()", str(val), f"{wf_name} jobs.{job_id}.env.{key}"
                    )
                for step in job.get("steps") or []:
                    for key, val in (step.get("env") or {}).items():
                        self.assertNotIn(
                            "cancelled()",
                            str(val),
                            f"{wf_name} jobs.{job_id}.steps.{key}",
                        )
                job_steps = job.get("steps") or []
                for idx, step in enumerate(job_steps):
                    if str(step.get("uses", "")).startswith(
                        "t-head/ci-infra/cluster-run@"
                    ):
                        prep = next(
                            (s for s in job_steps if s.get("id") == "prepare"), None
                        )
                        self.assertIsNotNone(prep, f"{wf_name}:{job_id}")
                        opt_in = (prep.get("env") or {}).get(
                            "PPU_CI_FORWARD_EXECUTION_TIMEOUT"
                        ) == "true"
                        self.assertEqual(
                            opt_in,
                            "execution_timeout_minutes" in (step.get("with") or {}),
                            f"{wf_name}:{job_id}",
                        )
                        if wf_name == "nightly-test-ppu.yml":
                            self.assertTrue(opt_in, f"{wf_name}:{job_id}")
                            self.assertEqual(
                                (step.get("with") or {}).get(
                                    "execution_timeout_minutes"
                                ),
                                "${{ steps.prepare.outputs.execution_timeout_minutes }}",
                                f"{wf_name}:{job_id}",
                            )
                            if job_id in (
                                "recipe-sanity",
                                "recipe-sanity-810e",
                                "recipe-sanity-multinode",
                            ):
                                self.assertIn(
                                    "steps.evidence.outputs.passed == 'true'",
                                    job["outputs"]["result"],
                                    f"{wf_name}:{job_id}",
                                )
                    if "cleanup_recipe_cluster.sh" in str(step.get("run", "")):
                        self.assertTrue(
                            any(
                                "--finalize" in str(later.get("run", ""))
                                for later in job_steps[idx + 1 :]
                            ),
                            f"{wf_name}:{job_id} missing post-cleanup finalize recovery",
                        )

    def test_legacy_mode_is_explicit_and_separate_from_recipe_ci(self):
        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        for event in ("workflow_dispatch", "workflow_call"):
            self.assertEqual(
                workflow["on"][event]["inputs"]["run_legacy_sanity"]["default"], "false"
            )
        self.assertIn("inputs.run_legacy_sanity", workflow["concurrency"]["group"])
        self.assertIn(
            "inputs.run_legacy_sanity", self.jobs["check-changes"]["outputs"]["ppu"]
        )
        self.assertIn(
            "inputs.run_legacy_sanity != true", self.jobs["ppu-fast-sanity"]["if"]
        )
        self.assertIn(
            "legacy-only-pr-test-ppu-finish", self.jobs["pr-test-ppu-finish"]["name"]
        )

    def test_fast_model_filter_is_available_only_for_manual_dispatch(self):
        path = RUNNER.parent.parent / ".github/workflows/pr-test-ppu.yml"
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        triggers = workflow["on"]
        dispatch_filter = triggers["workflow_dispatch"]["inputs"]["model_filter"]
        self.assertEqual(dispatch_filter["type"], "string")
        self.assertEqual(dispatch_filter["default"], "")
        self.assertNotIn("model_filter", triggers["workflow_call"]["inputs"])
        dispatch_model_sanity = triggers["workflow_dispatch"]["inputs"][
            "run_model_sanity"
        ]
        self.assertEqual(dispatch_model_sanity["type"], "boolean")
        self.assertEqual(dispatch_model_sanity["default"], "false")
        self.assertNotIn("run_model_sanity", triggers["workflow_call"]["inputs"])
        self.assertIn("inputs.run_model_sanity", workflow["concurrency"]["group"])
        self.assertEqual(
            self.jobs["ppu-fast-sanity"]["with"]["model_filter"],
            "${{ github.event_name == 'workflow_dispatch' && inputs.model_filter || '' }}",
        )
        self.assertEqual(
            self.jobs["ppu-fast-sanity"]["with"]["tier"],
            "${{ inputs.preflight_only && 'cluster_preflight' || (github.event_name == 'workflow_dispatch' && inputs.run_model_sanity && 'model_sanity' || 'fast_sanity') }}",
        )

    def test_finish_requires_each_recipe_dependency_when_in_scope(self):
        for finish_name, gate, execution in (
            ("pr-test-ppu-finish", "pr-gate", "ppu-fast-sanity"),
            ("pr-test-ppu-e2e-perf-finish", "pr-gate-perf", "ppu-e2e-perf"),
        ):
            job = self.jobs[finish_name]
            finish = job["steps"][0]
            core = {"lane-validation", gate, "check-changes"}
            for dependency in job["needs"]:
                for status in ("success", "failure", "cancelled", "skipped"):
                    for in_scope in (True, False):
                        with self.subTest(
                            finish=finish_name,
                            dependency=dependency,
                            status=status,
                            in_scope=in_scope,
                        ):
                            needs = {
                                name: {
                                    "result": "success"
                                    if in_scope or name in core
                                    else "skipped"
                                }
                                for name in job["needs"]
                            }
                            needs[dependency] = {"result": status}
                            result = subprocess.run(
                                ["bash", "-e", "-o", "pipefail", "-c", finish["run"]],
                                env=dict(
                                    os.environ,
                                    NEEDS_JSON=json.dumps(needs),
                                    PREFLIGHT_ONLY="false",
                                    FAST_APPROVED=str(gate == "pr-gate").lower(),
                                    PERF_APPROVED=str(gate == "pr-gate-perf").lower(),
                                    SANITY_RESULT=needs[execution]["result"],
                                    PERF_RESULT=needs[execution]["result"],
                                    REQUIRE_UNIT_TESTS="true",
                                    CPU_UNIT_RESULT=needs.get("cpu-unit-test", {}).get(
                                        "result", ""
                                    ),
                                    PPU_UNIT_RESULT=needs.get("ppu-unit-test", {}).get(
                                        "result", ""
                                    ),
                                    REQUIRE_LIGHT_PERF="true",
                                    LIGHT_PERF_RESULT=needs.get(
                                        "ppu-light-perf", {}
                                    ).get("result", ""),
                                    PPU_IN_SCOPE=str(in_scope).lower(),
                                ),
                                capture_output=True,
                                text=True,
                                timeout=10,
                            )
                            allowed = (
                                {"success"}
                                if in_scope or dependency in core
                                else {"success", "skipped"}
                            )
                            expected = status in allowed and (
                                in_scope or gate == "pr-gate"
                            )
                            self.assertEqual(
                                result.returncode == 0,
                                expected,
                                result.stdout + result.stderr,
                            )

    def test_finish_requires_evidence_for_selected_workloads(self):
        job = self.jobs["pr-test-ppu-finish"]
        for dependency, requirement_key, evidence_key in (
            ("cpu-unit-test", "REQUIRE_UNIT_TESTS", "CPU_UNIT_RESULT"),
            ("ppu-unit-test", "REQUIRE_UNIT_TESTS", "PPU_UNIT_RESULT"),
            ("ppu-light-perf", "REQUIRE_LIGHT_PERF", "LIGHT_PERF_RESULT"),
        ):
            for required, status, evidence, expected in (
                ("true", "success", "", False),
                ("true", "success", "success", True),
                ("true", "skipped", "", False),
                ("false", "skipped", "", True),
            ):
                with self.subTest(
                    dependency=dependency,
                    required=required,
                    status=status,
                    evidence=evidence,
                ):
                    needs = {name: {"result": "success"} for name in job["needs"]}
                    needs[dependency] = {"result": status}
                    env = dict(
                        os.environ,
                        NEEDS_JSON=json.dumps(needs),
                        PREFLIGHT_ONLY="false",
                        FAST_APPROVED="true",
                        SANITY_RESULT="success",
                        REQUIRE_UNIT_TESTS="true",
                        CPU_UNIT_RESULT="success",
                        PPU_UNIT_RESULT="success",
                        REQUIRE_LIGHT_PERF="true",
                        LIGHT_PERF_RESULT="success",
                        PPU_IN_SCOPE="true",
                    )
                    env[requirement_key] = required
                    env[evidence_key] = evidence
                    result = subprocess.run(
                        ["bash", "-e", "-o", "pipefail", "-c", job["steps"][0]["run"]],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(
                        result.returncode == 0, expected, result.stdout + result.stderr
                    )

    def test_cpu_unit_workflow_rejects_unapproved_or_incomplete_shards(self):
        path = RUNNER.parent.parent / self.jobs["cpu-unit-test"]["uses"]
        workflow = yaml.load(path.read_text(), Loader=yaml.BaseLoader)
        finish = workflow["jobs"]["cpu-unit-finish"]
        self.assertCountEqual(finish["needs"], ["cpu-unit-approval", "cpu-unit-shard"])
        self.assertEqual(finish["if"], "always()")
        step = finish["steps"][0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            for approved, shard_result in (
                ("true", "success"),
                ("true", "failure"),
                ("true", "cancelled"),
                ("true", "skipped"),
                ("false", "skipped"),
                ("false", "success"),
                ("", "skipped"),
            ):
                with self.subTest(approved=approved, shard_result=shard_result):
                    output.write_text("")
                    result = subprocess.run(
                        ["bash", "-e", "-c", step["run"]],
                        env=dict(
                            os.environ,
                            APPROVED=approved,
                            SHARD_RESULT=shard_result,
                            GITHUB_OUTPUT=str(output),
                        ),
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    expected = (approved, shard_result) == ("true", "success")
                    self.assertEqual(result.returncode == 0, expected, result.stdout)
                    self.assertEqual(
                        output.read_text(), "result=success\n" if expected else ""
                    )


@unittest.skipUnless(
    sys.platform == "linux" and shutil.which("flock"),
    "PPU infrastructure selftests require Linux and util-linux flock",
)
class TestPPUManualSelftests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.repo = self.root / "repo with spaces"
        directory = self.repo / "scripts/ci/ppu"
        directory.mkdir(parents=True)
        self.script = directory / "run_selftests.sh"
        source = Path(__file__).with_name("run_selftests.sh")
        self.assertTrue(source.is_file(), "Manual selftest entry point is missing")
        self.script.write_bytes(source.read_bytes())
        self.files = [
            "test_ppu_ci_dependencies.py",
            "test_ppu_ci_docker.py",
            "test_ppu_ci_suite.py",
        ]
        self.result_path = self.root / "executed.jsonl"
        self.env = dict(
            os.environ,
            FIXTURE_RESULTS=str(self.result_path),
            FIXTURE_FAILURE="",
            SGLANG_IS_IN_CI="1",
            SGLANG_TEST_MAX_RETRY="9",
            PYTHONDONTWRITEBYTECODE="0",
            HF_HUB_OFFLINE="0",
            PYTHONPATH=str(self.root / "installed"),
        )
        for folder, value in (
            (self.repo / "python", "source"),
            (self.root / "installed", "installed"),
        ):
            folder.mkdir()
            (folder / "selftest_fixture.py").write_text(f"ORIGIN = {value!r}\n")
        for name in self.files:
            (directory / name).write_text(
                "import json, os, unittest\n"
                "from pathlib import Path\n"
                "from selftest_fixture import ORIGIN\n"
                "class Check(unittest.TestCase):\n"
                "    def test_environment(self):\n"
                "        with open(os.environ['FIXTURE_RESULTS'], 'a') as output:\n"
                "            output.write(json.dumps(Path(__file__).name) + '\\n')\n"
                "        self.assertEqual(ORIGIN, 'source')\n"
                "        for key, value in {'SGLANG_IS_IN_CI': '0', 'SGLANG_TEST_MAX_RETRY': '0',\n"
                "                           'HF_HUB_OFFLINE': '1',\n"
                "                           'PYTHONDONTWRITEBYTECODE': '1'}.items():\n"
                "            self.assertEqual(os.environ[key], value)\n"
                "        self.assertNotEqual(Path(__file__).name, os.environ['FIXTURE_FAILURE'])\n"
                "unittest.main()\n"
            )

    def run_entry(self, env=None):
        return subprocess.run(
            [shutil.which("bash"), str(self.script)],
            cwd=self.root,
            env=self.env if env is None else env,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_runs_all_files_from_unrelated_working_directory(self):
        result = self.run_entry()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(
            [json.loads(line) for line in self.result_path.read_text().splitlines()],
            self.files,
        )
        self.assertEqual(result.stderr.count("Ran 1 test"), 3)
        self.assertEqual(list(self.repo.rglob("__pycache__")), [])

    def test_stops_and_propagates_test_failure_or_missing_file(self):
        target = self.script.parent / self.files[1]
        original = target.read_bytes()
        for failure, code in (("assertion", 1), ("exit", 7), ("missing", 2)):
            with self.subTest(failure=failure):
                target.write_bytes(original)
                self.result_path.write_text("")
                self.env["FIXTURE_FAILURE"] = target.name
                if failure == "exit":
                    target.write_text("import sys\nsys.exit(7)\n")
                elif failure == "missing":
                    target.unlink()
                result = self.run_entry()
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                executed = self.result_path.read_text()
                self.assertIn(self.files[0], executed)
                self.assertNotIn(self.files[2], executed)

    def test_missing_prerequisites_fail_before_running_tests(self):
        tools = self.root / "tools"
        tools.mkdir()
        uname = tools / "uname"
        uname.write_text("#!/bin/sh\nprintf '%s\\n' Linux\n")
        uname.chmod(0o755)
        commands = ("flock", "git", "jq", "python3")
        for name in commands:
            (tools / name).symlink_to(shutil.which(name))
        for missing in ("Linux", *commands):
            with self.subTest(missing=missing):
                if missing == "Linux":
                    uname.write_text("#!/bin/sh\nprintf '%s\\n' Darwin\n")
                else:
                    (tools / missing).unlink()
                result = self.run_entry(dict(self.env, PATH=str(tools)))
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertIn(missing, result.stderr)
                self.assertFalse(self.result_path.exists())
                if missing == "Linux":
                    uname.write_text("#!/bin/sh\nprintf '%s\\n' Linux\n")
                else:
                    (tools / missing).symlink_to(shutil.which(missing))


class TestPPURuntimeCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = RUNNER.parent.parent / "scripts/ci/ppu/prepare_runtime.py"
        spec = importlib.util.spec_from_file_location("ppu_prepare_runtime", path)
        cls.prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.prepare)

    def test_hub_ref_resolves_offline_without_writing_checkpoint(self):
        """A newline in refs/main makes offline hub lookups miss the snapshot."""
        from huggingface_hub import hf_hub_download

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text('{"model_type": "llama"}')
            hub = root / "hub"
            self.prepare.prepare_model_cache(hub, {"test/model": checkpoint})
            resolved = hf_hub_download(
                "test/model", "config.json", cache_dir=hub, local_files_only=True
            )
            self.assertEqual(Path(resolved).resolve(), checkpoint / "config.json")
            self.assertEqual(list(checkpoint.iterdir()), [checkpoint / "config.json"])

    def test_eval_cache_copy_is_independent_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            (source / "mmlu").mkdir(parents=True)
            data = source / "mmlu/test.jsonl"
            marker = source / "mmlu/test.jsonl.sha256"
            content = b'{"question": "fixture"}\n'
            digest = hashlib.sha256(content).hexdigest()
            data.write_bytes(content)
            marker.write_text(digest + "\n")
            with patch.object(self.prepare, "MMLU_SHA256", digest):
                destination = root / "private"
                self.prepare.prepare_mmlu_cache(source, destination)
                copied = destination / "mmlu/test.jsonl"
                self.assertFalse(copied.is_symlink())
                self.assertFalse(copied.samefile(data))
                self.assertEqual(copied.read_bytes(), content)
                copied.write_text("private cache update")
                self.assertEqual(data.read_bytes(), content)
                for corrupt in (data, marker):
                    with self.subTest(corrupt=corrupt.name):
                        original = corrupt.read_bytes()
                        corrupt.write_text("corrupted")
                        with self.assertRaisesRegex(ValueError, "MMLU"):
                            self.prepare.prepare_mmlu_cache(source, root / "rejected")
                        self.assertFalse((root / "rejected").exists())
                        corrupt.write_bytes(original)
                marker.unlink()
                with self.assertRaises(FileNotFoundError):
                    self.prepare.prepare_mmlu_cache(source, root / "missing")


class TestPPUBuildProvenance(unittest.TestCase):
    def test_build_rejects_wrong_revision_and_uncommitted_inputs(self):
        """HEAD alone cannot identify a build that also consumes uncommitted files."""
        source = RUNNER.parent.parent / "scripts/ci/ppu/build_and_test.sh"
        for state in ("revision", "tracked", "untracked", "ignored"):
            with self.subTest(state=state), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                repo = root / "repo"
                script = repo / "scripts/ci/ppu/build_and_test.sh"
                script.parent.mkdir(parents=True)
                script.write_bytes(source.read_bytes())
                (repo / ".gitignore").write_text("ignored\n")
                (repo / "tracked").write_text("committed")
                wheels = root / "wheels"
                wheels.mkdir()
                env = dict(
                    os.environ,
                    GIT_CONFIG_GLOBAL=os.devnull,
                    GIT_CONFIG_NOSYSTEM="1",
                    GIT_AUTHOR_NAME="Fixture",
                    GIT_AUTHOR_EMAIL="fixture@example.invalid",
                    GIT_COMMITTER_NAME="Fixture",
                    GIT_COMMITTER_EMAIL="fixture@example.invalid",
                    PPU_CI_ARTIFACT_DIR=str(root / "artifacts"),
                    PPU_CI_WHEEL_DIR=str(wheels),
                    PPU_SDK=str(root / "missing-sdk"),
                )
                for args in (
                    ("init", "-q"),
                    ("add", "."),
                    ("commit", "-qm", "fixture"),
                ):
                    subprocess.run(["git", "-C", str(repo), *args], env=env, check=True)
                sha = subprocess.check_output(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"], env=env, text=True
                ).strip()
                env["PPU_CI_SOURCE_SHA"] = "0" * 40 if state == "revision" else sha
                if state != "revision":
                    (repo / state).write_text("uncommitted")
                result = subprocess.run(
                    ["bash", str(script), "build"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Source checkout", result.stdout + result.stderr)

    def test_runtime_rejects_unlisted_wheel_before_installation(self):
        """A valid manifest must not leave additional installable wheels unchecked."""
        script = RUNNER.parent.parent / "scripts/ci/ppu/build_and_test.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wheels = root / "wheels"
            (wheels / "runtime-deps").mkdir(parents=True)
            files = ("source-sha.txt", "./sglang.whl", "./runtime-deps/sailify.whl")
            manifest = []
            for name in files:
                content = b"fixture"
                (wheels / name).write_bytes(content)
                manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            (wheels / "SHA256SUMS").write_text("".join(manifest))
            (wheels / "unchecked.whl").write_text("not covered by the manifest")
            result = subprocess.run(
                ["bash", str(script), "test"],
                env=dict(
                    os.environ,
                    PPU_CI_SOURCE_SHA="fixture",
                    PPU_CI_ARTIFACT_DIR=str(root / "artifacts"),
                    PPU_CI_WHEEL_DIR=str(wheels),
                ),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Wheel manifest", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()

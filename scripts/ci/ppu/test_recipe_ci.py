# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import copy
import io
import itertools
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml
from ppu_recipe import (
    ALLOWED_PRESET_SLOTS,
    DEFAULT_AUTHORING_DOC,
    MAX_DEFAULT_810E_FAST_SANITY,
    REPO_ROOT,
    SGLANG_SENSITIVE_DEST_NAMES,
    ValidationError,
    _format_flags_and_env,
    _is_credential_flag,
    _is_mla_model,
    _load_yaml,
    _md_code,
    _redact_error_text,
    _render_ci_coverage_summary,
    _scan_text,
    _validate_flag_list,
    golden_path_for,
    iter_recipe_catalog_entries,
)
from ppu_recipe import main as ppu_recipe_main
from ppu_recipe import (
    render_ci_matrix_markdown,
    render_resolved_diff_markdown,
    resolve_launched_gpu_ids,
    resolve_recipe,
    scan_stray_serving_recipes,
    substitute_validation_placeholders,
    validate_flags_with_parser,
    validate_paths,
    validate_serving_recipe_structure,
    verify_secret_flag_registry_parity,
)
from recipe_bundle import sha256, wheel_inventory
from recipe_cluster_config import BACKEND_SHA, CONFIG_NAME, load_settings
from recipe_cluster_diagnostics import (
    _archive_outcome,
    diagnostic_codes,
    recent_failures,
)
from recipe_commands import light_perf_argv
from recipe_policy import load_policy, resolve_test, validate_policy_structure
from recipe_publish import main as publish_recipe
from recipe_publish import (
    publish,
    validate,
    validate_legacy,
    validate_light_perf_throughput,
)
from recipe_report import legacy_result
from recipe_report import main as report_recipe
from recipe_retention import retain
from recipe_runner import (
    MODEL_SANITY_QUESTIONS,
    cached_model_path,
    check_one_batch_results,
    light_perf_worker_args,
    metrics_zero,
    probes,
    read_eval_reviews,
    run,
    run_light_perf,
)
from recipe_select import SINGLE_NODE_WIDTHS_BY_HARDWARE, cluster_width, select
from recipe_test_fixtures import ROOT as FIXTURE_ROOT
from recipe_test_fixtures import use_catalog
from unit_test_summary import MAX_UNIT_TEST_SUMMARY_BYTES

CI_INFRA_PIN = "ba98a604774ac1d5c5bcbf69fcb5694fd91f3d51"
CI_INFRA_ACTION = f"t-head/ci-infra/cluster-run@{CI_INFRA_PIN}"
DEFAULT_POLICY_ROOT = FIXTURE_ROOT / "test/ppu/policy"


def setUpModule():
    stack = contextlib.ExitStack()
    unittest.addModuleCleanup(stack.close)
    stack.enter_context(use_catalog())


def _chat_response(content, *, reasoning=None, finish="stop"):
    choice = {
        "message": {"content": content, "reasoning_content": reasoning},
        "finish_reason": finish,
    }
    return io.BytesIO(json.dumps({"choices": [choice]}).encode())


def _chat_stream(*, done=True):
    stream = io.BytesIO(
        b'data: {"choices":[{"delta":{"content":"Paris"},"finish_reason":"stop"}]}\n\n'
        + (b"data: [DONE]\n\n" if done else b"")
    )
    stream.headers = Mock()
    stream.headers.get_content_type.return_value = "text/event-stream"
    return stream


def _parse_github_output(path: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    if not path.is_file():
        return outputs
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if "<<" in line and ("=" not in line or line.index("<<") < line.index("=")):
            key, delim = line.split("<<", 1)
            chunk = []
            while idx < len(lines) and lines[idx] != delim:
                chunk.append(lines[idx])
                idx += 1
            if idx < len(lines) and lines[idx] == delim:
                idx += 1
            outputs[key] = "\n".join(chunk)
        elif "=" in line:
            key, val = line.split("=", 1)
            outputs[key] = val
    return outputs


def _parse_extra_env(raw: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not raw:
        return parsed
    for pair in raw.split(","):
        if not pair:
            continue
        key, val = pair.split("=", 1)
        parsed[key] = val
    return parsed


def _strip_mask_commands(stdout: str) -> str:
    # GitHub Actions runner consumes ::add-mask:: directives internally and never logs them.
    return "\n".join(
        line for line in stdout.splitlines() if not line.startswith("::add-mask::")
    )


def _copy_policy_inputs(workspace: Path) -> None:
    shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
    shutil.copytree(FIXTURE_ROOT / "test/ppu/recipes", workspace / "test/ppu/recipes")


def _run_prepare_then_finalize(
    scripts: Path,
    workspace: Path,
    base_env: dict[str, str],
    *,
    simulate_cluster=None,
    job_name: str = "sglang-test-job-abcd1234",
    queue_seconds: str = "3",
    timeout: int = 20,
):
    root = workspace.parent
    out_file = root / "gha-output"
    summary_file = root / "gha-summary"
    out_file.write_text("", encoding="utf-8")
    prep_env = {
        **base_env,
        "GITHUB_OUTPUT": str(out_file),
        "PPU_PUBLIC_SUMMARY": str(summary_file),
    }
    prep_proc = subprocess.run(
        ["bash", str(scripts / "run_recipe_cluster.sh"), "--prepare"],
        cwd=workspace,
        env=prep_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    outputs = _parse_github_output(out_file)
    prep_outcome = "success" if prep_proc.returncode == 0 else "failure"
    cluster_outcome = "skipped"
    cluster_status = ""
    if prep_proc.returncode == 0 and outputs.get("ready") == "true":
        log_dir = Path(outputs["log_dir"])
        setup_dir = log_dir / "_setup"
        job_log_dir = log_dir / job_name
        setup_dir.mkdir(parents=True, exist_ok=True)
        job_log_dir.mkdir(parents=True, exist_ok=True)
        (
            setup_dir
            / f"setup-{base_env.get('GITHUB_RUN_ID', '1')}-{base_env.get('GITHUB_RUN_ATTEMPT', '1')}.log"
        ).write_text("kubectl ready\n", encoding="utf-8")
        worker_env = _parse_extra_env(outputs.get("extra_env", ""))
        if simulate_cluster is not None:
            cluster_outcome, cluster_status = simulate_cluster(
                outputs, worker_env, job_log_dir
            )
        else:
            cluster_outcome, cluster_status = "success", "succeeded"
    fin_out = root / "gha-finalize-output"
    fin_out.write_text("", encoding="utf-8")
    fin_env = {
        **base_env,
        "GITHUB_OUTPUT": str(fin_out),
        "PPU_PUBLIC_SUMMARY": str(summary_file),
        "PREPARE_OUTCOME": prep_outcome,
        "CLUSTER_OUTCOME": cluster_outcome,
        "CLUSTER_JOB_NAME": job_name if cluster_outcome != "skipped" else "",
        "CLUSTER_JOB_STATUS": cluster_status,
        "CLUSTER_QUEUE_SECONDS": queue_seconds,
    }
    fin_proc = subprocess.run(
        ["bash", str(scripts / "run_recipe_cluster.sh"), "--finalize"],
        cwd=workspace,
        env=fin_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return prep_proc, outputs, fin_proc, summary_file


class TestLightPerf(unittest.TestCase):
    def test_policy_cannot_override_recipe_server_args(self):
        path = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        for level in ("tier", "case"):
            with self.subTest(level=level):
                policy = _load_yaml(path)
                tier = policy["tiers"]["light_perf"]
                settings = tier if level == "tier" else tier["cases"][0]
                settings["benchmark"] = {"args": ["--mem-fraction-static", "0.5"]}
                with self.assertRaisesRegex(
                    ValidationError,
                    r"tiers\.light_perf"
                    + (r"\.cases\[0\]" if level == "case" else "")
                    + r": unknown key\(s\): benchmark",
                ):
                    validate_policy_structure(
                        policy, context=str(path), tier="light_perf"
                    )

    def test_light_perf_rejects_unknown_or_unrelated_variants(self):
        path = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        policy = _load_yaml(path)
        case = policy["tiers"]["light_perf"]["cases"][0]
        for variant, reason in (
            ("missing", "unknown recipe variant"),
            ("fp8", "cases must share model assets"),
        ):
            with self.subTest(variant=variant):
                case["variant"] = variant
                with self.assertRaisesRegex(ValidationError, reason):
                    validate_policy_structure(
                        policy, context=str(path), tier="light_perf"
                    )

    def test_light_perf_calibration_requires_valid_measurements(self):
        path = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        policy = _load_yaml(path)
        case = policy["tiers"]["light_perf"]["cases"][0]
        threshold = case["threshold"]
        metric = threshold["metric"]
        threshold["baseline_established"] = False
        with self.assertRaisesRegex(ValidationError, "calibration"):
            validate_policy_structure(policy, context=str(path), tier="light_perf")
        case["threshold"] = {"metric": metric}
        with self.assertRaisesRegex(ValidationError, "min_tokens_per_s"):
            validate_policy_structure(policy, context=str(path), tier="light_perf")
        case["threshold"]["baseline_established"] = False
        validate_policy_structure(policy, context=str(path), tier="light_perf")
        shape = case["input"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "data.jsonl"
            for value, expected in (
                (1.0, True),
                (0, False),
                (-1, False),
                (None, False),
            ):
                rows = [
                    {
                        **shape,
                        "run_name": case["id"],
                        "input_len": length,
                        metric: value,
                    }
                    for length in shape["input_len"]
                ]
                output.write_text("".join(json.dumps(row) + "\n" for row in rows))
                passed, _ = check_one_batch_results(output, case)
                self.assertEqual(passed, expected)

    def test_server_batch_throughput_checks_all_tokens_and_the_selected_metric(self):
        path = DEFAULT_POLICY_ROOT / "models/fixture-server.yaml"
        policy = _load_yaml(path)
        case = policy["tiers"]["light_perf"]["cases"][1]
        metric = "overall_throughput"
        case["threshold"] = {
            "metric": metric,
            "min_tokens_per_s": 100,
            "allowed_drop_ratio": 0.1,
        }
        validate_policy_structure(policy, context=str(path), tier="light_perf")
        shape = case["input"]
        row = {
            **shape,
            "input_len": shape["input_len"][0],
            "run_name": case["id"],
            "output_throughput": 10000,
            "total_output_tokens": shape["batch_size"] * shape["output_len"],
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "server.jsonl"
            for value, expected in ((90, True), (89, False), (None, False)):
                output.write_text(json.dumps({**row, metric: value}))
                passed, rows = check_one_batch_results(
                    output, case, engine="one_batch_server"
                )
                self.assertEqual(passed, expected)
                if expected:
                    validate_light_perf_throughput(
                        {case["id"]: {"metric": metric, "rows": rows}},
                        {case["id"]: True},
                    )
            row["total_output_tokens"] -= 1
            output.write_text(json.dumps({**row, metric: 200}))
            with self.assertRaisesRegex(ValueError, "requested tokens"):
                check_one_batch_results(output, case, engine="one_batch_server")
        case["engine"] = "one_batch"
        with self.assertRaisesRegex(ValidationError, "throughput threshold"):
            validate_policy_structure(policy, context=str(path), tier="light_perf")

    def test_steady_state_decode_uses_real_checkpoint_with_dummy_prefill(self):
        src = DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml"
        policy = _load_yaml(src)
        light = policy["tiers"]["light_perf"]
        prefill, decode = light["cases"]
        decode["threshold"] = {
            "metric": "steady_state_output_throughput",
            "baseline_established": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.yaml"
            path.write_text(yaml.safe_dump(policy))
            with (
                patch("recipe_runner.RESULTS", Path(directory) / "results"),
                patch.dict(os.environ, {"RECIPE_PPU_COUNT": "1"}),
                patch(
                    "recipe_runner.cached_model_path",
                    return_value=(directory, "a" * 40),
                ) as cached,
                patch("recipe_runner._run_light_perf_cases") as run,
            ):
                run_light_perf(path, None, 0)
            self.assertTrue(cached.call_args.kwargs["require_weights"])
            first, second = run.call_args.args[1]
            self.assertEqual(first["benchmark_engine"], "one_batch")
            self.assertTrue(first["dummy_weights"])
            self.assertIn("--load-format", first["argv"])
            self.assertEqual(
                first["argv"][first["argv"].index("--max-total-tokens") + 1],
                str(light["kv_cache_tokens"]),
            )
            self.assertNotIn("--model-loader-extra-config", first["argv"])
            self.assertEqual(second["benchmark_engine"], "one_batch_server")
            self.assertFalse(second["dummy_weights"])
            self.assertNotIn("--load-format", second["argv"])
            self.assertIn("--model-loader-extra-config", second["argv"])
            self.assertIn("--speculative-algorithm", second["argv"])
            self.assertNotIn("--max-total-tokens", second["argv"])
            argv = light_perf_argv(
                second["argv"],
                decode,
                engine=second["benchmark_engine"],
                output=Path("out"),
            )
            self.assertEqual(
                argv[argv.index("--batch-size") + 1 : argv.index("--input-len")],
                [str(decode["input"]["batch_size"])] * 3,
            )
            prefill["threshold"] = decode["threshold"]
            with self.assertRaisesRegex(ValidationError, "throughput threshold"):
                validate_policy_structure(policy, context=str(path), tier="light_perf")

    def test_steady_state_decode_requires_speculative_recipe(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/fixture-server.yaml")
        case = policy["tiers"]["light_perf"]["cases"][1]
        case["threshold"] = {
            "metric": "steady_state_output_throughput",
            "baseline_established": False,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.yaml"
            path.write_text(yaml.safe_dump(policy))
            with self.assertRaisesRegex(ValidationError, "requires speculative"):
                resolve_test(path, tier="light_perf", case_id=case["id"])

    def test_prefill_checks_the_median_of_each_complete_shape(self):
        case = {
            "id": "prefill",
            "input": {"batch_size": 1, "input_len": [16, 32], "output_len": 1},
            "warmup_per_shape": True,
            "samples_per_shape": 3,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.jsonl"
            for engine, metric in (
                ("one_batch", "prefill_throughput"),
                ("one_batch_server", "input_throughput"),
            ):
                case["threshold"] = {"metric": metric, "baseline_established": False}
                argv = light_perf_argv([], case, engine=engine, output=path)
                self.assertEqual(
                    argv[:10],
                    [
                        "--batch-size",
                        "1",
                        "--input-len",
                        *(["16"] * 3),
                        *(["32"] * 3),
                        "--output-len",
                    ],
                )

                def check(*values):
                    rows = [
                        {
                            **case["input"],
                            "run_name": case["id"],
                            "input_len": length,
                            "total_output_tokens": 1,
                            metric: value,
                        }
                        for length, value in zip([16] * 3 + [32] * 4, values)
                    ]
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    return check_one_batch_results(path, case, engine=engine)

                samples = (120, 10, 90, 180, 240, 70)
                passed, rows = check(*samples)
                self.assertTrue(passed)
                self.assertEqual([row["tokens_per_s"] for row in rows], [90, 180])
                with self.assertRaisesRegex(ValueError, "missing"):
                    check(*samples[:-1])
                with self.assertRaisesRegex(ValueError, "duplicate"):
                    check(*samples, 150)
                case["threshold"] = {
                    "metric": metric,
                    "min_tokens_per_s": {16: 100, 32: 200},
                    "allowed_drop_ratio": 0.10,
                }
                self.assertTrue(check(*samples)[0])
                self.assertFalse(check(120, 10, 89, *samples[3:])[0])
                self.assertFalse(check(120, 0, 90, *samples[3:])[0])
                self.assertFalse(check(120, None, 90, *samples[3:])[0])

    def test_steady_state_requires_complete_samples_and_reports_median(self):
        metric = "steady_state_output_throughput"
        case = {
            "id": "spec_decode",
            "input": {"batch_size": 4, "input_len": [32], "output_len": 16},
            "threshold": {"metric": metric, "baseline_established": False},
        }
        row = {
            "run_name": case["id"],
            "batch_size": 4,
            "input_len": 32,
            "output_len": 16,
            "total_output_tokens": 64,
            "output_throughput": 50,
            "acc_length": 1.0,
            "spec_accept_rate": 0.0,
            "steady_state_window_s": 0.25,
            metric: 100,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "server.jsonl"

            def check(*rows):
                path.write_text("".join(json.dumps(x) + "\n" for x in rows))
                return check_one_batch_results(path, case, engine="one_batch_server")

            passed, measurements = check(
                {**row, metric: 110},
                {**row, metric: 70},
                {**row, "acc_length": 2.0, "spec_accept_rate": 0.5},
            )
            self.assertTrue(passed)
            (summary,) = measurements
            self.assertEqual(summary["tokens_per_s"], 100)
            self.assertEqual(summary["spec_accept_rate"], 0.5)
            self.assertEqual(summary["samples"], 3)
            data = {
                case["id"]: {
                    "metric": metric,
                    "rows": measurements,
                    "baseline_established": False,
                }
            }
            validate_light_perf_throughput(data, {case["id"]: True})
            for key, invalid in (
                ("spec_accept_rate", 1.1),
                ("samples", True),
                ("tokens_per_s", 0),
                ("steady_state_window_s", None),
            ):
                with (
                    self.subTest(key=key),
                    patch.dict(summary, {key: invalid}),
                    self.assertRaises(ValueError),
                ):
                    validate_light_perf_throughput(data, {case["id"]: True})
            with self.assertRaisesRegex(ValueError, "missing"):
                check(row, row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                check(row, row, row, row)
            for key, invalid in (
                (metric, None),
                ("total_output_tokens", 63),
                ("spec_accept_rate", -1),
                ("acc_length", float("inf")),
                ("steady_state_window_s", 0),
            ):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    check(row, {**row, key: invalid}, row)
            case["threshold"] = {
                "metric": metric,
                "min_tokens_per_s": 100,
                "allowed_drop_ratio": 0.1,
            }
            self.assertTrue(check({**row, metric: 90})[0])
            self.assertFalse(check({**row, metric: 89})[0])

    def test_light_perf_groups_single_node_cases(self):
        for model in ("glm-5.3", "glm-5.3-flash"):
            with self.subTest(model=model):
                path = DEFAULT_POLICY_ROOT / "models" / f"{model}.yaml"
                cases = _load_yaml(path)["tiers"]["light_perf"]["cases"]
                (job,) = select("light_perf", model)["include"]
                self.assertEqual(
                    job,
                    {
                        "model": model,
                        "ppu_count": 8,
                        "board": "ZW-M890P",
                        "light_perf_case_ids": " ".join(case["id"] for case in cases),
                    },
                )
                for case in cases:
                    plan = resolve_test(path, tier="light_perf", case_id=case["id"])
                    self.assertEqual(plan["ppu_count"], 8)
                    self.assertEqual(plan["hardware"], "zhenwu_m890")
                    self.assertTrue(plan["dummy_weights"])

    def test_multi_node_light_perf_worker_args(self):
        config = {
            "nodes": 2,
            "argv": [
                "python3",
                "-I",
                "-B",
                "-m",
                "sglang.benchmark.one_batch_server",
                "--node-rank",
                "0",
                "--dist-init-addr",
                "node0:29500",
            ],
        }
        for rank, module in enumerate(
            ("sglang.benchmark.one_batch_server", "sglang.launch_server")
        ):
            argv, actual_rank = light_perf_worker_args(
                config,
                {
                    "NNODES": "2",
                    "NODE_RANK": str(rank),
                    "MASTER_ADDR": "worker-0",
                    "MASTER_PORT": "29500",
                },
            )
            self.assertEqual(actual_rank, rank)
            self.assertEqual(argv[4], module)
            self.assertEqual(argv[argv.index("--dist-init-addr") + 1], "worker-0:29500")
            self.assertEqual(argv[argv.index("--node-rank") + 1], str(rank))

    def test_server_decode_requires_full_generation(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/fixture-server.yaml")
        case = next(
            case
            for case in policy["tiers"]["light_perf"]["cases"]
            if case["threshold"]["metric"] == "output_throughput"
        )
        threshold = case["threshold"]
        floor = threshold["min_tokens_per_s"] * (1 - threshold["allowed_drop_ratio"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.jsonl"
            row = {
                "run_name": case["id"],
                "batch_size": 64,
                "input_len": 4096,
                "output_len": 1536,
                "output_throughput": floor,
                "total_output_tokens": 64 * 1536,
            }
            output.write_text(json.dumps(row) + "\n")
            passed, measurements = check_one_batch_results(
                output, case, engine="one_batch_server"
            )
            self.assertTrue(passed)
            self.assertEqual(
                measurements,
                [
                    {
                        "batch_size": 64,
                        "input_len": 4096,
                        "output_len": 1536,
                        "tokens_per_s": floor,
                    }
                ],
            )
            row["total_output_tokens"] -= 1
            output.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "did not generate"):
                check_one_batch_results(output, case, engine="one_batch_server")

    def test_manual_workflow_selects_the_light_perf_board_and_width(self):
        nightly = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        dispatch = nightly["on"]["workflow_dispatch"]["inputs"]
        self.assertEqual(dispatch["tier"]["type"], "choice")
        self.assertEqual(dispatch["tier"]["default"], "model_sanity")
        self.assertIn("light_perf", dispatch["tier"]["options"])
        self.assertEqual(
            nightly["jobs"]["plan"]["outputs"]["pr-target-branch"],
            "${{ needs.pr-gate.outputs.target_branch }}",
        )
        for name in ("recipe-sanity", "recipe-sanity-810e"):
            job = nightly["jobs"][name]
            self.assertEqual(
                job["env"]["PPU_CI_PR_TARGET_BRANCH"],
                "${{ needs.plan.outputs.pr-target-branch }}",
            )
            self.assertEqual(
                job["env"]["PPU_CI_LIGHT_PERF_CASE_IDS"],
                "${{ matrix.light_perf_case_ids }}",
            )
            component = next(
                step
                for step in job["steps"]
                if step.get("with", {}).get("path") == ".ppu-trusted-ci/.deepgemm-ci"
            )
            self.assertIn("env.TIER == 'light_perf'", component["if"])
            self.assertIn("env.TIER == 'fast_sanity'", component["if"])
            finalize = next(
                step for step in job["steps"] if step.get("id") == "finalize"
            )
            self.assertIn(
                "github.event.pull_request.head.repo.id == github.event.repository.id",
                finalize["env"]["PPU_CI_REF_TOKEN"],
            )
            self.assertNotIn("matrix.model", component["if"])
            self.assertEqual(component["with"]["ref"], "refs/heads/sail_ci_cd")
        self.assertIn("model_filter", dispatch)
        self.assertCountEqual(
            [entry["model"] for entry in select("light_perf")["include"]],
            [
                path.stem
                for path in (DEFAULT_POLICY_ROOT / "models").glob("*.yaml")
                if "light_perf" in _load_yaml(path).get("tiers", {})
            ],
        )
        for job in select("light_perf")["include"]:
            model = job["model"]
            path = DEFAULT_POLICY_ROOT / "models" / f"{model}.yaml"
            cases = _load_yaml(path)["tiers"]["light_perf"]["cases"]
            self.assertEqual(
                job["light_perf_case_ids"].split(), [case["id"] for case in cases]
            )
            for case in cases:
                with self.subTest(model=model, case=case["id"]):
                    config = resolve_test(path, tier="light_perf", case_id=case["id"])
                    self.assertEqual(
                        job["ppu_count"], config["topology"]["devices_per_node"]
                    )
                    self.assertEqual(
                        job["board"],
                        {"zhenwu_m890": "ZW-M890P", "zhenwu_810e": "OAM-810E"}[
                            config["hardware"]
                        ],
                    )
        self.assertIn("cpu_unit_test", dispatch["tier"]["options"])
        self.assertIn("ppu_unit_test", dispatch["tier"]["options"])
        self.assertNotIn("unit_test", dispatch["tier"]["options"])
        self.assertIn(
            "github.event_name == 'workflow_dispatch'", nightly["jobs"]["pr-gate"]["if"]
        )
        self.assertEqual(dispatch["target_ref"]["default"], "")
        for gate in ("pr-gate", "pr-gate-multinode"):
            inputs = nightly["jobs"][gate]["with"]
            self.assertEqual(
                inputs["ref"], "${{ inputs.target_ref || inputs.ref || '' }}"
            )
            self.assertIn(
                "github.event_name == 'workflow_dispatch'",
                inputs["allow_release_target"],
            )
            for tier in ("light_perf", "ppu_unit_test"):
                self.assertIn(
                    f"inputs.tier == '{tier}'", inputs["allow_release_target"]
                )
        plan_checkout = next(
            step["with"]
            for step in nightly["jobs"]["plan"]["steps"]
            if step.get("uses", "").startswith("actions/checkout@")
        )
        self.assertTrue(
            plan_checkout["ref"].startswith("${{ needs.pr-gate.outputs.sha ||")
        )
        cpu_call = nightly["jobs"]["cpu-unit-test"]
        self.assertIn("inputs.tier == 'cpu_unit_test'", cpu_call["if"])
        cpu_workflow = yaml.load(
            (REPO_ROOT / cpu_call["uses"]).read_text(), Loader=yaml.BaseLoader
        )
        cpu_jobs = cpu_workflow["jobs"]
        self.assertEqual(set(cpu_workflow["on"]), {"workflow_call"})
        self.assertEqual(cpu_jobs["cpu-unit-approval"]["with"]["label"], "run-ci-ppu")
        cpu_shard = cpu_jobs["cpu-unit-shard"]
        self.assertEqual(
            cpu_shard["strategy"]["matrix"]["shard"],
            [str(shard) for shard in range(16)],
        )
        self.assertEqual(
            cpu_shard["steps"][-1]["env"]["UNIT_TEST_SHARD_COUNT"],
            "${{ strategy.job-total }}",
        )
        pr_workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(),
            Loader=yaml.BaseLoader,
        )
        pr_jobs = pr_workflow["jobs"]
        ppu_call = pr_jobs["ppu-unit-test"]
        pr_cpu_call = pr_jobs["cpu-unit-test"]
        self.assertEqual(
            pr_cpu_call["if"],
            ppu_call["if"].replace(
                "needs.ppu-build.result == 'success' && "
                "needs.ppu-cluster-config.result == 'success' && ",
                "",
            ),
        )
        self.assertEqual(pr_cpu_call["needs"], ["check-changes", "pr-gate"])
        self.assertEqual(pr_cpu_call["uses"], cpu_call["uses"])
        self.assertEqual(pr_cpu_call["with"]["ref"], ppu_call["with"]["ref"])
        cpu_result = cpu_workflow["on"]["workflow_call"]["outputs"]["result"]["value"]
        self.assertEqual(cpu_result, "${{ jobs.cpu-unit-finish.outputs.result }}")
        self.assertIn("cpu-unit-test", pr_jobs["pr-test-ppu-finish"]["needs"])
        self.assertEqual(ppu_call["with"]["tier"], "ppu_unit_test")
        self.assertEqual(
            ppu_call["with"]["wheel_artifact_id"],
            pr_jobs["ppu-fast-sanity"]["with"]["wheel_artifact_id"],
        )
        self.assertIn("ppu-unit-test", pr_jobs["pr-test-ppu-finish"]["needs"])
        light_perf_call = pr_jobs["ppu-light-perf"]
        self.assertEqual(light_perf_call["needs"], ppu_call["needs"])
        self.assertEqual(light_perf_call["uses"], ppu_call["uses"])
        self.assertEqual(
            light_perf_call["with"], {**ppu_call["with"], "tier": "light_perf"}
        )
        pr_dispatch = pr_workflow["on"]["workflow_dispatch"]["inputs"]
        for key in ("type", "default"):
            self.assertEqual(
                pr_dispatch["run_light_perf"][key],
                pr_dispatch["run_unit_tests"][key],
            )
        finish = pr_jobs["pr-test-ppu-finish"]
        self.assertIn("ppu-light-perf", finish["needs"])
        finish_env = finish["steps"][0]["env"]
        self.assertEqual(
            finish_env["CPU_UNIT_RESULT"], "${{ needs.cpu-unit-test.outputs.result }}"
        )

    def test_unit_test_summaries_include_only_the_requested_details(self):
        from unit_test_summary import read_failures, write_cpu_summary

        path = "test/registered/unit/test_example.py"
        failures = read_failures(
            [
                f"python3 /source/{path}",
                "FAIL: test_value (__main__.Example.test_value)",
                "AssertionError: 1 != 2",
                "ERROR: test_type (__main__.Example.test_type)",
                "TypeError: unexpected argument",
                "Exception: retry() exceed maximum number of retries.",
                f"✗ FAILED: /source/{path} returned exit code 1",
            ]
        )
        case = f"{path}::test_value"
        other_case = f"{path}::test_type"
        self.assertEqual(
            failures,
            {
                case: "AssertionError: 1 != 2",
                other_case: "TypeError: unexpected argument",
            },
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "cpu.md"
            write_cpu_summary(summary, failures, False)
            self.assertIn(case, summary.read_text())
            self.assertIn("AssertionError: 1 != 2", summary.read_text())
            summary = root / "ppu.md"
            payload = {
                "schema": "ppu-sanity/v1",
                "tier": "unit_test",
                "model": "ppu-unit-0",
                "source_sha": "a" * 40,
                "route": "prebuilt-image",
                "private_retention": True,
                "outcome": "fail",
                "failure_phase": "unit_test",
                "failed_tests": list(failures),
            }
            publish(payload, root / "result.json", summary, io.StringIO())
            self.assertIn(case, summary.read_text())
            self.assertNotIn("AssertionError", summary.read_text())
            with self.assertRaisesRegex(ValueError, "invalid PPU unit test failures"):
                validate({**payload, "failed_tests": ["../not-a-test"]})

    def test_report_renders_throughput_in_job_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            source = root / "scratch"
            measurements = source / "results/one-batch-fixture"
            measurements.mkdir(parents=True)
            root.joinpath("archive").mkdir(mode=0o700)
            source.joinpath("launcher.log").touch()
            source.joinpath("provenance.json").write_text(
                json.dumps(
                    {
                        "runtime_image": "@sha256:" + "b" * 64,
                        "recipe_tree_sha256": "c" * 64,
                    }
                )
            )
            case_id = "loader_tp1_prefill"
            relative = f"one-batch-fixture/{case_id}.jsonl"
            row = {
                "batch_size": 1,
                "input_len": 4096,
                "output_len": 1,
                "tokens_per_s": 10229.67,
            }
            throughput = {"metric": "prefill_throughput", "rows": [row]}
            measurements.joinpath(f"{case_id}.jsonl").write_text(
                json.dumps({**row, "private_detail": "/private/benchmark"}) + "\n"
            )
            source.joinpath("results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "queue_s": 0,
                        "cases": {
                            case_id: {
                                "passed": True,
                                "baseline_established": False,
                                "results": relative,
                                "throughput": throughput,
                            }
                        },
                    }
                )
            )
            public = root / "public.json"
            with (
                patch.dict(
                    os.environ,
                    {
                        "TIER": "light_perf",
                        "MODEL_KEY": "fixture-loader",
                        "PPU_CI_SOURCE_SHA": "a" * 40,
                        "GITHUB_RUN_ID": "12345",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "GITHUB_WORKSPACE": str(root / "workspace"),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(root / "archive"),
                        "PPU_CI_ARTIFACT_DIR": str(source),
                        "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                        "RECIPE_OUTCOME": "success",
                    },
                ),
                patch.object(sys, "argv", ["recipe_report", str(public)]),
            ):
                self.assertEqual(report_recipe(), 0)
            payload = json.loads(public.read_text())
            self.assertEqual(payload["case_status"], {case_id: True})
            self.assertNotIn(relative, public.read_text())
            artifact = root / "artifact.json"
            summary = root / "job-summary.md"
            console = io.StringIO()
            publish(payload, artifact, summary, console)
            evidence = json.loads(artifact.read_text())
            validate(evidence)
            self.assertNotIn("throughput", evidence)
            self.assertEqual(json.loads(console.getvalue()), evidence)
            output = io.StringIO()
            with (
                patch.object(
                    sys,
                    "argv",
                    [
                        "recipe_publish",
                        str(public),
                        str(root / "out.json"),
                        str(root / "summary.md"),
                    ],
                ),
                contextlib.redirect_stdout(output),
            ):
                self.assertEqual(publish_recipe(), 0)
            canonical, baseline = output.getvalue().splitlines()
            self.assertEqual(json.loads(canonical), evidence)
            self.assertEqual(
                json.loads(baseline.removeprefix("Light Perf Prefill ")),
                {"case": case_id, "metric": "prefill_throughput", **row},
            )
            self.assertIn(
                f"| `{case_id}` | 1 | 4096 | 1 | `prefill_throughput` | 10229.67 |",
                summary.read_text(),
            )
            self.assertIn("Baseline collection only", summary.read_text())
            self.assertNotIn("/private/benchmark", summary.read_text())
            with self.assertRaisesRegex(
                ValueError, "invalid Light Perf throughput measurement"
            ):
                publish(
                    {
                        **payload,
                        "throughput": {
                            case_id: {
                                **throughput,
                                "rows": [{**row, "tokens_per_s": "invalid"}],
                            }
                        },
                    },
                    artifact,
                    summary,
                    console,
                )
            retained = (
                root
                / "archive/sglang/logs/sglang-for-sail/12345-1/aaaaaaaaaaaa/light_perf"
            )
            self.assertTrue((retained / "fixture-loader/results" / relative).is_file())
            with self.assertRaisesRegex(ValueError, "lacks evidence"):
                validate({**evidence, "case_status": {case_id: False}})

    def test_light_perf_recipe_to_benchmark_results(self):
        policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        doc = _load_yaml(policy)
        cases = {case["id"]: case for case in doc["tiers"]["light_perf"]["cases"]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            assets = root / "assets.json"
            assets.write_text(json.dumps({"glm-5.3-mxfp4": directory}))
            for failed_case, outcome in [(None, "pass"), (next(iter(cases)), "fail")]:
                results = root / outcome
                results.mkdir()

                def sample(case, length):
                    # Fail one shape only. Other samples stay within the allowed drop.
                    if (
                        case["id"] == failed_case
                        and length == case["input"]["input_len"][0]
                    ):
                        return 0.0
                    threshold = case["threshold"]
                    baseline = threshold.get("min_tokens_per_s", 1.0)
                    if isinstance(baseline, dict):
                        baseline = baseline[length]
                    return baseline * (1 - threshold.get("allowed_drop_ratio", 0) / 2)

                def benchmark(argv, *, start_new_session, **kwargs):
                    self.assertTrue(start_new_session)

                    def values(flag):
                        index = argv.index(flag) + 1
                        return list(
                            itertools.takewhile(
                                lambda arg: not arg.startswith("--"), argv[index:]
                            )
                        )

                    self.assertEqual(argv[4], "sglang.benchmark.one_batch")
                    self.assertEqual(values("--model-path"), [directory])
                    self.assertEqual(values("--tp-size"), ["8"])
                    self.assertEqual(values("--load-format"), ["dummy"])
                    (run_name,) = values("--run-name")
                    case = cases[run_name]
                    serving = resolve_recipe(
                        FIXTURE_ROOT / doc["recipe"],
                        preset=case.get("preset"),
                        dummy_weights=True,
                        assets_map_path=assets,
                    )
                    flags = argv[
                        argv.index("--tokenizer-path") + 2 : argv.index("--batch-size")
                    ]
                    self.assertEqual(flags.count("--max-total-tokens"), 1)
                    budget_index = flags.index("--max-total-tokens")
                    shape = case["input"]
                    self.assertGreaterEqual(
                        int(flags[budget_index + 1]),
                        shape["batch_size"]
                        * (max(shape["input_len"]) + shape["output_len"]),
                    )
                    del flags[budget_index : budget_index + 2]
                    self.assertEqual(
                        flags,
                        [
                            flag
                            for flag in serving["flags"]
                            if flag != "--enable-metrics"
                        ],
                    )
                    self.assertNotIn("--host", argv)
                    input_lengths = list(map(int, values("--input-len")))
                    self.assertEqual(input_lengths, shape["input_len"])
                    self.assertEqual(values("--batch-size"), [str(shape["batch_size"])])
                    self.assertEqual(values("--output-len"), [str(shape["output_len"])])
                    output = Path(*values("--result-filename"))
                    rows = [
                        {
                            "run_name": run_name,
                            "batch_size": int(values("--batch-size")[0]),
                            "input_len": length,
                            "output_len": int(values("--output-len")[0]),
                            case["threshold"]["metric"]: sample(case, length),
                        }
                        for length in input_lengths
                    ]
                    output.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    process = Mock()

                    process.wait.return_value = 0
                    return process

                with (
                    patch("recipe_runner.RESULTS", results),
                    patch.dict(os.environ, {"RECIPE_PPU_COUNT": "8"}),
                    patch(
                        "recipe_runner.subprocess.Popen", side_effect=benchmark
                    ) as launch,
                    patch("recipe_runner._stop_process_group") as cleanup,
                ):
                    summary = run_light_perf(policy, assets, 0)
                self.assertEqual(launch.call_count, len(cases))
                self.assertEqual(cleanup.call_count, len(cases))
                self.assertEqual(summary["outcome"], outcome)
                self.assertEqual(list(summary["cases"]), list(cases))
                for case_id, case in cases.items():
                    result = summary["cases"][case_id]
                    self.assertEqual(result["passed"], case_id != failed_case)
                    data = result["throughput"]
                    self.assertEqual(data["metric"], case["threshold"]["metric"])
                    self.assertEqual(
                        [row["input_len"] for row in data["rows"]],
                        case["input"]["input_len"],
                    )
                    for row in data["rows"]:
                        self.assertEqual(
                            row["tokens_per_s"],
                            sample(case, row["input_len"]),
                        )

            with (
                patch.dict(os.environ, {"RECIPE_PPU_COUNT": "4"}),
                patch("recipe_runner.RESULTS", results),
                patch("recipe_runner.subprocess.Popen") as launch,
            ):
                with self.assertRaisesRegex(ValueError, "allocation has 4"):
                    run_light_perf(policy, assets, 0)
                launch.assert_not_called()

    def test_every_light_perf_case_uses_its_planned_cache_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for job in select("light_perf")["include"]:
                policy = DEFAULT_POLICY_ROOT / "models" / (job["model"] + ".yaml")
                doc = _load_yaml(policy)
                settings = doc["tiers"]["light_perf"]
                cases = [case["id"] for case in settings["cases"]]
                self.assertEqual(job["light_perf_case_ids"].split(), cases)
                assets = root / "assets.json"
                paths = {}
                for case in settings["cases"]:
                    case_id = case["id"]
                    config = resolve_test(policy, tier="light_perf", case_id=case_id)
                    paths.update(dict.fromkeys(config["assets"].values(), directory))
                    serving = resolve_recipe(
                        FIXTURE_ROOT / doc["recipe"],
                        variant=case.get("variant", doc.get("variant", "default")),
                        preset=case.get("preset"),
                        cache=case.get("cache"),
                        dummy_weights=settings["dummy_weights"],
                    )
                    with self.subTest(model=job["model"], case=case_id):
                        self.assertFalse(
                            (case.get("preset") or "").startswith("light_perf")
                        )
                        benchmark_flags = list(config["flags"])
                        if (
                            config["benchmark_engine"] == "one_batch"
                            and "--max-total-tokens" not in serving["flags"]
                        ):
                            index = benchmark_flags.index("--max-total-tokens")
                            budget = int(benchmark_flags[index + 1])
                            shape = case["input"]
                            self.assertGreaterEqual(
                                budget,
                                shape["batch_size"]
                                * (max(shape["input_len"]) + shape["output_len"]),
                            )
                            if "kv_cache_tokens" in settings:
                                self.assertEqual(budget, settings["kv_cache_tokens"])
                            del benchmark_flags[index : index + 2]
                        self.assertEqual(
                            benchmark_flags,
                            [
                                flag
                                for flag in serving["flags"]
                                if flag != "--enable-metrics"
                            ],
                        )
                        for key in ("server_env", "topology", "precision", "assets"):
                            self.assertEqual(config[key], serving[key], key)
                assets.write_text(json.dumps(paths))
                for mode in ("", "per_case"):
                    with (
                        self.subTest(model=job["model"], mode=mode),
                        patch("recipe_runner.RESULTS", root),
                        patch.dict(
                            os.environ,
                            {
                                "PPU_CI_DEEPGEMM_SEED_MODE": mode,
                                "RECIPE_PPU_COUNT": str(job["ppu_count"]),
                            },
                        ),
                        patch("recipe_runner.subprocess.Popen") as launch,
                        patch("recipe_runner._stop_process_group"),
                        patch(
                            "recipe_runner.check_one_batch_results",
                            return_value=(True, []),
                        ),
                    ):
                        launch.return_value.wait.return_value = 0
                        summary = run_light_perf(policy, assets, 0)
                        self.assertEqual(list(summary["cases"]), cases)
                        self.assertEqual(launch.call_count, len(cases))
                        for case, call in zip(settings["cases"], launch.call_args_list):
                            case_id = case["id"]
                            self.assertEqual(
                                call.kwargs["env"].get(
                                    "SGLANG_BENCHMARK_WARMUP_PER_SHAPE"
                                ),
                                "1" if case.get("warmup_per_shape") else None,
                            )
                            argv = call.args[0]
                            if "sglang.benchmark.one_batch_server" in argv:
                                self.assertEqual(
                                    call.kwargs["env"][
                                        "SGLANG_BENCH_SERVER_STARTUP_TIMEOUT"
                                    ],
                                    "3600",
                                )
                            self.assertEqual(
                                argv[argv.index("--run-name") + 1], case_id
                            )
                            if mode:
                                self.assertEqual(argv[7], case_id.rsplit("_", 1)[-1])
                                self.assertEqual(
                                    argv[8], launch.call_args_list[0].args[0][8]
                                )
                                self.assertEqual(
                                    argv[:3],
                                    [
                                        "bash",
                                        str(
                                            FIXTURE_ROOT
                                            / ".ppu-deepgemm-runtime/worker.sh"
                                        ),
                                        case_id,
                                    ],
                                )
                            else:
                                self.assertNotIn(
                                    str(
                                        FIXTURE_ROOT / ".ppu-deepgemm-runtime/worker.sh"
                                    ),
                                    argv,
                                )

    def test_light_perf_handoff_lives_on_private_pod_mount_until_decode(self):
        policy = DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            pod = root / ".ppu-deepgemm-seed/POD"
            pod.parent.mkdir()
            mount = root / "recipe-jit/deepgemm"
            jit = mount / "sglang-ci/model/deepgemm"
            jit.mkdir(parents=True)
            local = root / "tmp"
            local.mkdir()
            with (
                patch("recipe_runner.REPO_ROOT", root),
                patch("recipe_runner.RESULTS", root / "results"),
                patch("tempfile.tempdir", str(local)),
                patch.dict(
                    os.environ,
                    {
                        "PPU_CI_DEEPGEMM_SEED_MODE": "per_case",
                        "DG_JIT_CACHE_DIR": str(jit),
                        "RECIPE_PPU_COUNT": "1",
                    },
                ),
                patch(
                    "recipe_runner.cached_model_path",
                    return_value=(directory, "a" * 40),
                ),
                patch("recipe_runner._run_light_perf_cases") as run,
            ):
                # A legacy worker keeps its case caches under TMPDIR.
                run_light_perf(policy, None, 0)
                self.assertEqual(run.call_args.args[3].parent, local)
                pod.write_text("operator-mounts\n")
                run_light_perf(policy, None, 0)
                first = run.call_args.args[3]
                self.assertEqual(first.parent, jit)
                self.assertFalse(first.exists())

                sibling = mount / "worker-0-prefill"
                sibling.mkdir()
                binary = sibling / "kernel.cubin"
                binary.write_bytes(b"compiled")

                def fail_decode(cases, plans, queue_s, handoff):
                    (handoff / "0").mkdir()
                    os.link(binary, handoff / "0/kernel.cubin")
                    raise RuntimeError("decode failed")

                run.side_effect = fail_decode
                with self.assertRaisesRegex(RuntimeError, "decode failed"):
                    run_light_perf(policy, None, 0)
                second = run.call_args.args[3]
                self.assertEqual(second.parent, jit)
                self.assertNotEqual(first, second)
                self.assertFalse(second.exists())
                self.assertEqual(binary.stat().st_nlink, 1)
                self.assertTrue(jit.is_dir())

    def _run_deepgemm_case(self, root, artifacts, case, code):
        return subprocess.check_output(
            [
                "bash",
                str(root / ".ppu-deepgemm-runtime/worker.sh"),
                case,
                sys.executable,
                "-I",
                "-B",
                str(REPO_ROOT / "scripts/ci/ppu/light_perf_deepgemm.py"),
                case,
                str(root / "handoff"),
                sys.executable,
                "-c",
                "import os, pathlib\n"
                "cache = pathlib.Path(os.environ['DG_JIT_CACHE_DIR']) / 'cache'\n"
                + code,
            ],
            cwd=root,
            env={
                **os.environ,
                "PPU_CI_RECIPE_SOURCE_DIR": str(root),
                "PPU_CI_ARTIFACT_DIR": str(artifacts),
                "TMPDIR": str(root),
            },
            text=True,
        )

    def test_decode_borrows_only_missing_prefill_kernels_and_exports_only_hits(self):
        component = os.environ.get("PPU_CI_TEST_DEEPGEMM_COMPONENT")
        if not component or not (Path(component) / "worker.sh").is_file():
            self.skipTest("DeepGEMM component checkout is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            runtime = root / ".ppu-deepgemm-runtime"
            shutil.copytree(component, runtime)
            stage = root / ".ppu-deepgemm-seed"
            publishing = sys.platform == "linux"
            for case, mode in (
                ("prefill", "record" if publishing else "private"),
                ("decode", "refresh" if publishing else "restore"),
            ):
                (stage / case).mkdir(parents=True)
                (stage / case / "MODE").write_text(mode + "\n")
            restored = stage / "decode/cache/kernel.shared"
            restored.mkdir(parents=True)
            (restored / "kernel.cu").write_text("source")
            (restored / "kernel.cubin").write_text("decode")

            self._run_deepgemm_case(
                root,
                root,
                "prefill",
                """
for name in ("shared", "needed", "unused"):
    path = cache / ("kernel." + name)
    path.mkdir(parents=True)
    (path / "kernel.cu").write_text("source")
    (path / "kernel.cubin").write_text("prefill")
""",
            )
            output = self._run_deepgemm_case(
                root,
                root,
                "decode",
                """
assert (cache / "kernel.shared/kernel.cubin").read_text() == "decode"
borrowed = cache / "kernel.needed/kernel.cubin"
assert borrowed.samefile("handoff/cache/kernel.needed/kernel.cubin")
assert borrowed.read_text() == "prefill"
""",
            )
            if publishing:
                self.assertIn("prefill offered_keys=2 used_keys=1", output)
                exported = root / "deepgemm-cache-export/decode"
                self.assertEqual(
                    json.loads((exported / "USED").read_text()),
                    ["kernel.needed", "kernel.shared"],
                )
                self.assertEqual(
                    [p.name for p in (exported / "cache").iterdir()], ["kernel.needed"]
                )

    def test_incomplete_decode_report_preserves_snapshot_and_benchmark_status(self):
        component = os.environ.get("PPU_CI_TEST_DEEPGEMM_COMPONENT")
        if not component or not (Path(component) / "worker.sh").is_file():
            self.skipTest("DeepGEMM component checkout is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            runtime = root / ".ppu-deepgemm-runtime"
            shutil.copytree(component, runtime)
            # Keep the outer worker's trace valid. Vary just the borrowed-kernel report.
            (runtime / "recipe_deepgemm_usage.py").write_text(
                """from contextlib import contextmanager
from pathlib import Path
import os
@contextmanager
def track_usage(cache, output):
    try:
        yield
    finally:
        if str(output) == os.environ["PPU_CI_DEEPGEMM_HITS"]:
            output.write_text("[]")
        else:
            report = Path(os.environ["PPU_CI_ARTIFACT_DIR"]) / "trace.json"
            if report.exists():
                output.write_bytes(report.read_bytes())
"""
            )
            shared = root / "snapshots/decode"
            for directory in (
                shared / "cache/kernel.old",
                root / "handoff/cache/kernel.borrowed",
            ):
                directory.mkdir(parents=True)
                (directory / "kernel.cu").write_text("source")
                (directory / "kernel.cubin").write_text("binary")
            current = shared / "CURRENT"
            current.write_text("kernel.old\n")
            stage = root / ".ppu-deepgemm-seed/decode"
            shutil.copytree(shared, stage)
            (stage / "MODE").write_text("refresh\n")
            for name, report, status in (
                ("missing", None, 0),
                ("corrupt", b"invalid JSON", 0),
                ("unknown-key", b'["kernel.unknown"]', 0),
                ("failed-benchmark", None, 23),
                ("empty", b"[]", 0),
            ):
                with self.subTest(name=name):
                    artifacts = root / name
                    artifacts.mkdir()
                    if report is not None:
                        (artifacts / "trace.json").write_bytes(report)
                    code = 'assert (cache / "kernel.borrowed/kernel.cubin").read_text() == "binary"'
                    if name == "empty":
                        code = (
                            'assert (cache / "kernel.borrowed/kernel.cubin").exists()'
                        )
                    code += f"\nraise SystemExit({status})"
                    if status:
                        with self.assertRaises(subprocess.CalledProcessError) as error:
                            self._run_deepgemm_case(root, artifacts, "decode", code)
                        self.assertEqual(error.exception.returncode, status)
                    else:
                        self._run_deepgemm_case(root, artifacts, "decode", code)
                    export = artifacts / "deepgemm-cache-export/decode"
                    self.assertEqual(export.exists(), name == "empty")
                    (artifacts / "public-candidate.json").write_text(
                        json.dumps({"case_status": {"decode": status == 0}})
                    )
                    subprocess.run(
                        [
                            "bash",
                            "-euc",
                            """
exec 3>&1
source "$1/runner.sh"
GITHUB_WORKSPACE=$PWD TIER=light_perf PPU_CI_LIGHT_PERF_CASE_IDS=decode
deepgemm_seed_publish=$2
deepgemm_finalize "$3" "$4" ""
""",
                            "test",
                            component,
                            shared.parent,
                            str(status),
                            artifacts,
                        ],
                        cwd=root,
                        check=True,
                    )
                    self.assertEqual(
                        current.read_bytes(),
                        b"" if name == "empty" else b"kernel.old\n",
                    )
                    self.assertEqual(
                        (shared / "cache/kernel.old").exists(), name != "empty"
                    )

    def test_server_light_perf_reserves_time_for_measurement(self):
        policy = DEFAULT_POLICY_ROOT / "models/fixture-server.yaml"
        cases = load_policy(policy, tier="light_perf")["tiers"]["light_perf"]["cases"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan = resolve_test(policy, tier="light_perf", case_id=cases[0]["id"])
            assets = root / "assets.json"
            assets.write_text(
                json.dumps(dict.fromkeys(plan["assets"].values(), directory))
            )
            key = "SGLANG_BENCH_SERVER_STARTUP_TIMEOUT"
            with (
                patch("recipe_runner.RESULTS", root),
                patch.dict(
                    os.environ, {"RECIPE_PPU_COUNT": str(plan["ppu_count"]), key: "600"}
                ),
                patch("recipe_runner.subprocess.Popen") as launch,
                patch("recipe_runner._stop_process_group"),
                patch("recipe_runner.check_one_batch_results", return_value=(True, [])),
            ):
                launch.return_value.wait.return_value = 0
                run_light_perf(policy, assets, 0)
                self.assertEqual(os.environ[key], "600")
                self.assertEqual(
                    [call.kwargs["env"][key] for call in launch.call_args_list],
                    ["600", "3600"],
                )
                self.assertEqual(
                    [
                        call.kwargs["timeout"]
                        for call in launch.return_value.wait.call_args_list
                    ],
                    [3600, 4500],
                )

    def test_benchmark_timeout_stops_group_and_reports_light_perf(self):
        policy = DEFAULT_POLICY_ROOT / "models/glm-5.3-flash.yaml"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            results.mkdir()
            assets = root / "assets.json"
            assets.write_text(json.dumps({"glm-5.3-flash-mxfp4": directory}))
            process = Mock()

            process.wait.side_effect = subprocess.TimeoutExpired("one_batch", 3600)
            with (
                patch("recipe_runner.RESULTS", results),
                patch.dict(os.environ, {"RECIPE_PPU_COUNT": "8"}),
                patch("recipe_runner.subprocess.Popen", return_value=process),
                patch("recipe_runner._stop_process_group") as cleanup,
            ):
                with self.assertRaises(subprocess.TimeoutExpired):
                    run_light_perf(policy, assets, 0)
                cleanup.assert_called_once_with(process)

            public = root / "public.json"
            with (
                patch("recipe_report.retain"),
                patch.dict(
                    os.environ,
                    {
                        "TIER": "light_perf",
                        "MODEL_KEY": "glm-5.3-flash",
                        "PPU_CI_SOURCE_SHA": "a" * 40,
                        "PPU_CI_ARTIFACT_DIR": directory,
                        "RECIPE_OUTCOME": "failure",
                    },
                ),
                patch.object(sys, "argv", ["recipe_report", str(public)]),
            ):
                self.assertEqual(report_recipe(), 1)
            self.assertEqual(
                json.loads(public.read_text())["failure_phase"], "light_perf"
            )

    def test_missing_prefill_shape_fails(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/glm-5.3-flash.yaml")
        case = policy["tiers"]["light_perf"]["cases"][0]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "result.jsonl"
            output.touch()
            with self.assertRaisesRegex(ValueError, "missing one_batch results"):
                check_one_batch_results(output, case)

    def test_prefill_thresholds_must_cover_every_input_length(self):
        path = DEFAULT_POLICY_ROOT / "models/glm-5.3-flash.yaml"
        policy = _load_yaml(path)
        case = policy["tiers"]["light_perf"]["cases"][0]
        case["threshold"]["min_tokens_per_s"].pop(4096)
        with self.assertRaisesRegex(ValidationError, "must cover every input length"):
            validate_policy_structure(policy, context=str(path))


def fast_result():
    return {
        "schema": "ppu-sanity/v1",
        "model": "glm-5.3",
        "tier": "fast_sanity",
        "source_sha": "a" * 40,
        "recipe_tree_sha256": "0" * 64,
        "config_digest": "c" * 64,
        "outcome": "pass",
        "runtime_image": "@sha256:" + "d" * 64,
        "route": "native-build + sglang-release-runtime",
        "parser_checked": True,
        "sse_verified": True,
        "private_retention": True,
        "queue_s": 2,
        "cold_start_s": 3.0,
        "layer_override": None,
    }


class RecipeContractTest(unittest.TestCase):
    def test_e2e_perf_rejects_case_id_before_policy_resolution(self):
        policy = DEFAULT_POLICY_ROOT / "models/pd-fixture.yaml"
        recipe = FIXTURE_ROOT / _load_yaml(policy)["recipe"]
        for policy_path in (policy, None):
            with (
                self.subTest(policy=policy_path),
                patch("ppu_recipe._load_yaml") as load,
                self.assertRaisesRegex(
                    ValidationError, "only supported for light_perf"
                ),
            ):
                resolve_recipe(
                    recipe, policy_path=policy_path, tier="e2e_perf", case_id="bench"
                )
            load.assert_not_called()

    def test_selected_sanity_and_e2e_tiers_ignore_light_perf(self):
        for model, tier in (
            ("glm-5.3", "fast_sanity"),
            ("pd-fixture", "e2e_perf"),
        ):
            path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
            policy = _load_yaml(path)
            policy["tiers"]["light_perf"] = {"invalid": True}
            load = _load_yaml
            with (
                self.subTest(tier=tier),
                patch(
                    "ppu_recipe._load_yaml",
                    side_effect=lambda candidate: (
                        policy if candidate == path else load(candidate)
                    ),
                ),
                patch("recipe_policy._validate_light_perf") as light_validator,
                patch("ppu_recipe.validate_flags_with_parser") as parser_check,
            ):
                validate_policy_structure(policy, context=str(path), tier=tier)
                result = validate_paths(
                    [path],
                    policy_tier=tier,
                    sglang_parser_mode="required",
                    parser=argparse.ArgumentParser(),
                )
                self.assertEqual(result["validated_files"], [str(path)])
                self.assertEqual(result["checked_flag_sets"], 0)
                light_validator.assert_not_called()
                parser_check.assert_not_called()
            with self.assertRaises(ValidationError):
                validate_policy_structure(policy, context=str(path))

    def test_selected_light_perf_ignores_other_tiers_and_checks_expanded_flags(self):
        path = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        policy = _load_yaml(path)
        policy["tiers"]["fast_sanity"] = {"invalid": True}
        policy["tiers"]["model_sanity"] = {"invalid": True}
        policy["tiers"]["e2e_perf"] = {"invalid": True}
        load = _load_yaml
        with (
            patch(
                "ppu_recipe._load_yaml",
                side_effect=lambda candidate: (
                    policy if candidate == path else load(candidate)
                ),
            ),
            patch("recipe_policy._validate_e2e_perf") as e2e_validator,
            patch("ppu_recipe.validate_flags_with_parser") as parser_check,
        ):
            validate_policy_structure(policy, context=str(path), tier="light_perf")
            result = validate_paths(
                [path],
                policy_tier="light_perf",
                sglang_parser_mode="required",
                parser=argparse.ArgumentParser(),
            )
            self.assertEqual(
                result["checked_flag_sets"], len(policy["tiers"]["light_perf"]["cases"])
            )
            self.assertTrue(result["parser_checked"])
            self.assertEqual(parser_check.call_count, result["checked_flag_sets"])
            e2e_validator.assert_not_called()
        with self.assertRaises(ValidationError):
            validate_policy_structure(policy, context=str(path))

    def test_e2e_selector_preserves_pd_allocation_and_failure_entries(self):
        model = "pd-fixture"
        policy_rel = f"test/ppu/policy/models/{model}.yaml"
        self.assertEqual(
            select("e2e_perf", model, hardware="zhenwu_m890"),
            {"include": [{"model": model, "ppu_count": 8, "nnodes": 4}]},
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            policy_path = root / policy_rel
            policy = _load_yaml(policy_path)
            recipe_path = root / policy["recipe"]
            recipe = _load_yaml(recipe_path)
            tier = policy["tiers"]["e2e_perf"]

            # Reserve two whole hosts while using just four cards per role.
            deployment = recipe["deployments"][tier["deployment"]]
            recipe["deployments"] = {"two-host": deployment}
            deployment["nodes"] = {
                "prefill-0": {"rank": 0, "devices": 8},
                "decode-0": {"rank": 1, "devices": 8},
            }
            roles = deployment["roles"]
            del roles["prefill-1"]
            del roles["decode"]["dist_port"]
            for name, role in roles.items():
                preset = recipe["presets"][role["preset"]]
                preset["topology"].update(nodes=1, devices_per_node=4)
                args = preset["args"] if name == "prefill-0" else preset["args"][2:-6]
                preset["args"] = ["--tp-size", "4", *args]
                role["placements"] = [
                    dict(role["placements"][0], devices=list(range(4)))
                ]
            recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
            tier["deployment"] = "two-host"
            policy_path.write_text(yaml.safe_dump(policy))
            invalid = {"include": [{"model": model, "validation_error": True}]}
            with use_catalog(root):
                self.assertEqual(
                    select("e2e_perf", model),
                    {"include": [{"model": model, "ppu_count": 8, "nnodes": 2}]},
                )
                del tier["deployment"]
                policy_path.write_text(yaml.safe_dump(policy))
                self.assertEqual(select("e2e_perf", model), invalid)

                policy["tiers"]["e2e_perf"] = {"invalid": True}
                policy_path.write_text(yaml.safe_dump(policy))
                self.assertEqual(select("e2e_perf", model), invalid)

    def test_fast_probe_accepts_reasoning_only_completion_with_complete_sse(self):
        sampling = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
        settings = {"prompt": "Compute 6 * 7.", "max_tokens": 16, **sampling}
        answer = {
            "message": {"content": None, "reasoning_content": "reasoning text"},
            "finish_reason": "length",
        }
        stream = io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"R"},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        stream.headers = Mock()
        stream.headers.get_content_type.return_value = "text/event-stream"
        with tempfile.TemporaryDirectory() as temp:
            results = Path(temp) / "results"
            results.mkdir()
            with patch("recipe_runner.RESULTS", results):
                response = io.BytesIO(json.dumps({"choices": [answer]}).encode())
                with patch(
                    "recipe_runner.request", side_effect=(response, stream)
                ) as request:
                    probes(settings, fast=True)
                for call in request.call_args_list:
                    payload = json.loads(call.args[1])
                    self.assertEqual({key: payload[key] for key in sampling}, sampling)
                self.assertEqual(
                    json.loads((results / "chat-probe-response.json").read_text()),
                    answer,
                )
                for choice in (
                    dict(answer, finish_reason=None),
                    dict(answer, message={"content": " "}),
                ):
                    with self.subTest(choice=choice):
                        response = io.BytesIO(
                            json.dumps({"choices": [choice]}).encode()
                        )
                        with patch("recipe_runner.request", return_value=response):
                            with self.assertRaisesRegex(
                                ValueError, "non-streaming response"
                            ):
                                probes(settings, fast=True)

    def test_whitespace_probe_requires_confirmed_dummy_generation(self):
        settings = {"prompt": "Answer briefly.", "max_tokens": 16}
        message = {"content": "", "reasoning_content": "\n" * 16}
        answer = {"message": message, "finish_reason": "length"}

        def response(choice, tokens):
            body = {"choices": [choice], "usage": {"completion_tokens": tokens}}
            return io.BytesIO(json.dumps(body).encode())

        stream = io.BytesIO(
            b'data: {"choices":[{"delta":{"reasoning_content":"\\n"},"finish_reason":"length"}]}\n\n'
            b"data: [DONE]\n\n"
        )
        stream.headers = Mock()
        stream.headers.get_content_type.return_value = "text/event-stream"
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("recipe_runner.RESULTS", Path(temp)),
        ):
            with patch(
                "recipe_runner.request", side_effect=(response(answer, 16), stream)
            ) as request:
                probes(settings, fast=True)
                self.assertEqual(request.call_count, 2)

            for choice, tokens in (
                (answer, 0),
                (answer, 15),
                (answer, "16"),
                (dict(answer, finish_reason=None), 16),
                (dict(answer, finish_reason="error"), 16),
                (
                    dict(answer, message={"content": "", "reasoning_content": None}),
                    16,
                ),
            ):
                with (
                    self.subTest(choice=choice, tokens=tokens),
                    patch(
                        "recipe_runner.request", return_value=response(choice, tokens)
                    ),
                    self.assertRaisesRegex(ValueError, "non-streaming response"),
                ):
                    probes(settings, fast=True)

    def test_model_sanity_scores_ten_independent_answers_before_streaming(self):
        probe = {"max_tokens": 128}
        prompts = [prompt for prompt, _ in MODEL_SANITY_QUESTIONS]
        self.assertEqual(len(set(prompts)), 10)
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("recipe_runner.RESULTS", Path(temp) / "results") as results,
        ):
            results.mkdir()
            for score in (0, 5, 6, 10):
                responses = [
                    _chat_response(ans)
                    for ans in (
                        "PARIS.",
                        "42",
                        "Tokyo",
                        "Mars",
                        "Tuesday",
                        "cold",
                        "**Earth**",
                        "January",
                        "A",
                        "blue",
                    )
                ]
                if score == 0:
                    responses = [
                        _chat_response("\n" * 16, finish="length") for _ in prompts
                    ]
                elif score < 10:
                    # Neither of the former single questions is a hard gate.
                    responses[:4] = [
                        _chat_response("Parisian", reasoning="Paris"),
                        _chat_response("12", reasoning="42"),
                        _chat_response(None, reasoning="Tokyo", finish="length"),
                        _chat_response("NotMars"),
                    ]
                    responses[4] = _chat_response(
                        "TUESDAY." if score == 6 else "Monday"
                    )
                responses.append(_chat_stream())
                with (
                    self.subTest(score=score),
                    patch("recipe_runner.request", side_effect=responses) as request,
                ):
                    if score < 6:
                        with self.assertRaisesRegex(ValueError, f"{score}/10 correct"):
                            probes(probe, fast=False)
                    else:
                        probes(probe, fast=False)
                    sent = [json.loads(call.args[1]) for call in request.call_args_list]
                    self.assertEqual(
                        [p["messages"] for p in sent if not p.get("stream")],
                        [[{"role": "user", "content": q}] for q in prompts],
                    )
                    self.assertEqual(len(sent), 11 if score >= 6 else 10)
                    if score >= 6:
                        self.assertEqual(sent[-1], {**sent[0], "stream": True})
                    report = json.loads(
                        (results / "chat-probe-response.json").read_text()
                    )
                    self.assertEqual(report["correct"], score)
                    self.assertEqual(report["required"], 6)
                    self.assertEqual(report["total"], 10)
                    self.assertEqual(len(report["answers"]), 10)

    def test_model_sanity_scores_only_complete_final_answers(self):
        # GLM can return the reasoning and final answer in the same content field.
        responses = [
            _chat_response("Choosing a city.</think>\n**Paris**"),
            _chat_response("42", finish="length"),
            _chat_response("<think>Tokyo</think>Osaka"),
            _chat_response("Mars</think>"),
            _chat_response("First draft</think>Rechecking</think>Tuesday."),
            _chat_response(None, reasoning="cold"),
            *[_chat_response(ans) for _, ans in MODEL_SANITY_QUESTIONS[6:]],
            _chat_stream(),
        ]
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("recipe_runner.RESULTS", Path(temp) / "results") as results,
            patch("recipe_runner.request", side_effect=responses),
        ):
            results.mkdir()
            probes({"max_tokens": 128}, fast=False)
            report = json.loads((results / "chat-probe-response.json").read_text())
        self.assertEqual(report["correct"], 6)
        self.assertEqual(
            [item["correct"] for item in report["answers"][:6]],
            [True, False, False, False, True, False],
        )

    def test_model_sanity_requires_complete_stream(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("recipe_runner.RESULTS", Path(temp) / "results") as results,
        ):
            results.mkdir()
            responses = [_chat_response(ans) for _, ans in MODEL_SANITY_QUESTIONS]
            responses.append(_chat_stream(done=False))
            with patch("recipe_runner.request", side_effect=responses):
                with self.assertRaisesRegex(ValueError, "incomplete SSE"):
                    probes({"max_tokens": 128}, fast=False)

    def test_model_sanity_preserves_answers_on_invalid_finish(self):
        # A protocol error must still fail after enough correct answers to pass.
        prior = [
            {"message": {"content": ans}, "finish_reason": "stop"}
            for _, ans in MODEL_SANITY_QUESTIONS[:6]
        ]
        prompt, expected = MODEL_SANITY_QUESTIONS[len(prior)]
        for failure in (
            {"finish_reason": "abort", "error": "request aborted"},
            {"finish_reason": "tool_calls", "message": {"content": expected}},
            {"finish_reason": None, "message": {"content": expected}},
            {"message": {"content": expected}},
        ):
            with (
                self.subTest(failure=failure),
                tempfile.TemporaryDirectory() as temp,
                patch("recipe_runner.RESULTS", Path(temp) / "results") as results,
                patch(
                    "recipe_runner._chat_completion",
                    side_effect=[{"choices": [item]} for item in [*prior, failure]],
                ) as chat,
            ):
                results.mkdir()
                with self.assertRaisesRegex(ValueError, "incomplete non-streaming"):
                    probes({"max_tokens": 128}, fast=False)
                self.assertEqual(chat.call_count, len(prior) + 1)
                report = json.loads((results / "chat-probe-response.json").read_text())
                self.assertEqual(report["correct"], len(prior))
                self.assertEqual(report["total"], len(prior) + 1)
                self.assertEqual(report["required"], 6)
                self.assertEqual(
                    [item["response"] for item in report["answers"][:-1]], prior
                )
                self.assertEqual(
                    report["answers"][-1],
                    {
                        "prompt": prompt,
                        "expected": expected,
                        "correct": False,
                        "response": failure,
                    },
                )

    def test_sanity_matrices_match_policy_catalog(self):
        # Production inputs are validated by validate --all and render-matrix in CI.
        paths = sorted((DEFAULT_POLICY_ROOT / "models").glob("*.yaml"))
        for tier in ("fast_sanity", "model_sanity"):
            expected = []
            on_change = set()
            for path in paths:
                tiers = _load_yaml(path)["tiers"]
                if tier not in tiers:
                    continue
                plan = resolve_test(path, tier=tier)
                hardware = plan["hardware"]
                topology = plan["topology"]
                width = topology["devices_per_node"]
                entry = {"model": path.stem, "ppu_count": width}
                if topology["kind"] == "single_node":
                    if width not in SINGLE_NODE_WIDTHS_BY_HARDWARE[hardware]:
                        continue
                elif tier == "model_sanity" and topology["kind"] in {
                    "multi_node",
                    "multi_node_ep",
                }:
                    entry["nnodes"] = topology["nodes"]
                else:
                    continue
                if hardware == "zhenwu_810e":
                    entry["board"] = "OAM-810E"
                    if tier == "fast_sanity" and not tiers[tier].get(
                        "pr_default", True
                    ):
                        on_change.add(path.stem)
                expected.append(entry)

            with self.subTest(tier=tier):
                self.assertTrue(expected)
                self.assertEqual(
                    select(tier)["include"],
                    [entry for entry in expected if entry["model"] not in on_change],
                )
                if tier == "fast_sanity":
                    self.assertEqual(
                        select(tier, include_all_810e=True)["include"], expected
                    )

    def test_nightly_exact_filter(self):
        self.assertEqual(
            select("model_sanity", "glm-5.3"),
            {"include": [{"model": "glm-5.3", "ppu_count": 8}]},
        )
        self.assertEqual(
            select("model_sanity", "deepseek-v4-flash"),
            {"include": [{"model": "deepseek-v4-flash", "ppu_count": 4}]},
        )
        with self.assertRaises(ValueError):
            select("model_sanity", "glm")
        with self.assertRaises(ValueError):
            select("model_sanity", "glm-5.3,glm-5.3")
        with self.assertRaises(ValueError):
            select("model_sanity", "fixture-loader")

    def test_plan_rejects_width_mismatch_and_multiple_nodes(self):
        policy = DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml"
        resolved = resolve_test(policy, tier="fast_sanity")
        for topology in (
            {"kind": "single_node", "nodes": 1, "devices_per_node": 8},
            {"kind": "multi_node_ep", "nodes": 2, "devices_per_node": 2},
        ):
            with (
                self.subTest(topology=topology),
                patch(
                    "recipe_select.resolve_test",
                    return_value={**resolved, "topology": topology},
                ) as resolve,
            ):
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    cluster_width(policy, "fast_sanity")
                resolve.assert_called_once_with(policy, tier="fast_sanity")

    def test_both_sanity_tiers_inherit_serving_identity_and_golden_key(self):
        for path in sorted((DEFAULT_POLICY_ROOT / "models").glob("*.yaml")):
            doc = _load_yaml(path)
            if not {"fast_sanity", "model_sanity"}.issubset(doc["tiers"]):
                continue
            with self.subTest(policy=path.name):
                fast = resolve_test(path, tier="fast_sanity")
                nightly = resolve_test(path, tier="model_sanity")
                for key in (
                    "model_id",
                    "hf_model_id",
                    "assets",
                    "hardware",
                    "golden_model_key",
                ):
                    self.assertEqual(fast[key], nightly[key])
                self.assertEqual(golden_path_for(fast), golden_path_for(nightly))
                self.assertIn("dummy", fast["flags"])
                self.assertNotIn("--load-format", nightly["flags"])
                stages = load_policy(path, tier="model_sanity")["tiers"][
                    "model_sanity"
                ]["stages"]
                (eval_stage,) = [s for s in stages if s["kind"] == "evalscope"]
                self.assertIsNone(eval_stage["limit"])

    def test_fast_sanity_policy_rejects_an_unknown_cache_value(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml")
        policy["tiers"]["fast_sanity"]["cache"] = "auto"
        with self.assertRaisesRegex(ValidationError, r"fast_sanity\.cache"):
            validate_policy_structure(policy, context="test")

    def test_cache_is_per_case_and_preserves_speculation(self):
        path = DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml"
        prefill, decode = _load_yaml(path)["tiers"]["light_perf"]["cases"]
        for case, disabled in ((decode, True), (prefill, False)):
            with self.subTest(case=case["id"]):
                flags = resolve_test(path, tier="light_perf", case_id=case["id"])[
                    "flags"
                ]
                self.assertEqual("--disable-radix-cache" in flags, disabled)
                self.assertEqual(
                    flags[flags.index("--speculative-algorithm") + 1], "NEXTN"
                )

    def test_policy_switches(self):
        policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        recipe = FIXTURE_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        self.assertEqual(
            resolved["argv"][:5], ["python3", "-I", "-B", "-m", "sglang.launch_server"]
        )
        self.assertIsNone(resolved["layer_override"])
        self.assertNotIn("--json-model-override-args", resolved["flags"])
        self.assertIn("dummy", resolved["flags"])
        self.assertNotIn("--disable-radix-cache", resolved["flags"])
        explicit_override = resolve_recipe(
            recipe, policy_path=policy, tier="fast_sanity", layer_override=2
        )
        self.assertIn('{"num_hidden_layers":2}', explicit_override["flags"])
        self.assertNotEqual(
            explicit_override["config_digest"], resolved["config_digest"]
        )
        perf = resolve_recipe(recipe, cache="disabled")
        self.assertIn("--disable-radix-cache", perf["flags"])
        self.assertNotIn("--load-format", perf["flags"])

    def test_fast_runs_each_model_directly_with_full_layers(self):
        @contextlib.contextmanager
        def ready(config, label, timings, timeout):
            timings["cold_start_s"] = 3.0
            yield

        for job in select("fast_sanity")["include"]:
            model, width = job["model"], job["ppu_count"]
            policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
            if _load_yaml(policy).get("variant", "default") != "default":
                continue  # Mapped non-default checkpoints are covered separately.
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory() as temp,
                patch.dict(
                    os.environ,
                    {
                        "PPU_RECIPE_CONTAINER_MODEL": temp,
                        "RECIPE_PPU_COUNT": str(width),
                    },
                ),
                patch("recipe_runner.RESULTS", Path(temp) / "results"),
                patch("recipe_runner.server", side_effect=ready) as server,
                patch("recipe_runner.probes") as probes,
            ):
                result = run(
                    DEFAULT_POLICY_ROOT / f"models/{model}.yaml", "fast_sanity", 0
                )
                self.assertEqual(server.call_count, 1)
                config, label, _, timeout = server.call_args.args
                self.assertEqual((label, timeout), ("fast_full", 3600))
                self.assertEqual(config["ppu_count"], width)
                self.assertIn("dummy", config["flags"])
                self.assertNotIn("--json-model-override-args", config["flags"])
                probes.assert_called_once()
                self.assertIsNone(result["layer_override"])
                self.assertNotIn("fallback_reason", result)

    def test_model_sanity_startup_budget_comes_from_policy(self):
        for model, nodes, width, board, budget in (
            ("fixture-server", 1, 4, "ZW-M890P", None),
            ("fixture-server-810e-w8a8", 1, 4, "OAM-810E", 7200),
            ("fixture-multinode", 2, 8, "ZW-M890P", 8100),
        ):
            with self.subTest(model=model), tempfile.TemporaryDirectory() as temp:
                policy = _load_yaml(DEFAULT_POLICY_ROOT / f"models/{model}.yaml")
                if budget is not None:
                    policy["tiers"]["model_sanity"]["ready_timeout_s"] = budget
                path = Path(temp) / "policy.yaml"
                path.write_text(yaml.safe_dump(policy), encoding="utf-8")
                env = {
                    "PPU_CI_BOARD": board,
                    "RECIPE_PPU_COUNT": str(width),
                    "PPU_CI_NNODES": str(nodes),
                    "PPU_CI_RANKS_DIR": temp,
                    "PPU_CI_DIST_INIT_ADDR": "127.0.0.1:2040",
                }
                if nodes > 1 or policy.get("variant"):
                    env["PPU_CI_HF_CACHE_ROOT"] = temp
                else:
                    env["PPU_RECIPE_CONTAINER_MODEL"] = temp
                with (
                    patch.dict(os.environ, env, clear=True),
                    patch("recipe_runner.RESULTS", Path(temp) / "results"),
                    patch(
                        "recipe_runner._resolve_gang_snapshot",
                        return_value=(temp, "a" * 40),
                    ) as snapshot,
                    patch("recipe_runner.warm_pp_stage_shards", return_value=0),
                    patch(
                        "recipe_runner.server",
                        side_effect=RuntimeError("stop at launch"),
                    ) as launch,
                    self.assertRaisesRegex(RuntimeError, "stop at launch"),
                ):
                    run(path, "model_sanity", 0)
                expected = 2400 if budget is None else budget
                if "PPU_CI_HF_CACHE_ROOT" in env:
                    self.assertEqual(snapshot.call_args.kwargs["timeout_s"], expected)
                else:
                    snapshot.assert_not_called()
                config, tier, _, timeout = launch.call_args.args
                self.assertEqual((tier, timeout), ("model_sanity", expected))
                self.assertNotIn("dummy", config["flags"])

    def test_model_sanity_ready_timeout_must_be_a_positive_integer(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/fixture-server.yaml")
        for value in (0, -1, True, 1.5, None, "600"):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValidationError, "ready_timeout_s"),
            ):
                policy["tiers"]["model_sanity"]["ready_timeout_s"] = value
                validate_policy_structure(policy, context="test", tier="model_sanity")

    def test_worker_rejects_recipe_with_wrong_allocation(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                os.environ,
                {"PPU_RECIPE_CONTAINER_MODEL": "unused", "RECIPE_PPU_COUNT": "8"},
            ),
            patch("recipe_runner.RESULTS", Path(temp) / "results"),
            patch("recipe_runner.server") as server,
        ):
            with self.assertRaisesRegex(
                ValueError, "incorrect recipe identity or device width"
            ):
                run(
                    DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml", "fast_sanity", 0
                )
            server.assert_not_called()

    def test_cached_model_requires_the_exact_snapshot_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            snapshot = root / ("a" * 40)
            snapshot.symlink_to(checkpoint, target_is_directory=True)
            for name in ("config.json", "tokenizer.json"):
                (checkpoint / name).write_text("{}")
            (checkpoint / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            shard = checkpoint / "weight.safetensors"
            shard.write_bytes(b"fixture")
            repo_id = "example/quantized-model"
            revision = "a" * 40
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=download)},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                    cached_model_path(repo_id, "main")
                download.assert_not_called()
                self.assertEqual(
                    cached_model_path(repo_id, revision),
                    (str(checkpoint.resolve()), revision),
                )
                download.assert_called_once_with(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir=root,
                    local_files_only=True,
                )
                shard.unlink()
                with self.assertRaisesRegex(ValueError, "missing shards"):
                    cached_model_path(repo_id, revision)
                (checkpoint / "model.safetensors.index.json").unlink()
                self.assertEqual(
                    cached_model_path(repo_id, revision, require_weights=False),
                    (str(checkpoint.resolve()), revision),
                )
                with self.assertRaisesRegex(ValueError, "missing shards"):
                    cached_model_path(repo_id, revision)
                (checkpoint / "model.safetensors").write_bytes(b"single weight file")
                self.assertEqual(
                    cached_model_path(repo_id, revision),
                    (str(checkpoint.resolve()), revision),
                )

    def test_kimi_snapshot_accepts_only_complete_tiktoken_metadata(self):
        repo_id = "moonshotai/Kimi-K3"
        revision = "d" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            snapshot = root / revision
            snapshot.mkdir()
            config = snapshot / "config.json"
            config.write_text(json.dumps({"model_type": "kimi_k25"}))
            for name in (
                "tokenizer_config.json",
                "tokenization_kimi.py",
                "tool_declaration_ts.py",
            ):
                (snapshot / name).write_text("fixture")
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            (snapshot / "weight.safetensors").write_bytes(b"fixture")
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {"huggingface_hub": SimpleNamespace(snapshot_download=download)},
                ),
            ):
                with self.assertRaisesRegex(ValueError, "lacks tokenizer metadata"):
                    cached_model_path(repo_id, revision)
                (snapshot / "tiktoken.model").write_bytes(b"fixture")
                self.assertEqual(
                    cached_model_path(repo_id, revision),
                    (str(snapshot.resolve()), revision),
                )
                config.write_text(json.dumps({"model_type": "qwen3"}))
                with self.assertRaisesRegex(ValueError, "lacks tokenizer metadata"):
                    cached_model_path(repo_id, revision)

    def test_new_model_ref_is_resolved_to_a_concrete_revision(self):
        repo_id = "example/quantized-model"
        revision = "b" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = root / "models--example--quantized-model"
            ref = repo / "refs/main"
            ref.parent.mkdir(parents=True)
            ref.write_text(revision)
            snapshot = repo / "snapshots" / revision
            snapshot.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json"):
                (snapshot / name).write_text("{}")
            (snapshot / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "weight.safetensors"}})
            )
            (snapshot / "weight.safetensors").write_bytes(b"fixture")
            download = Mock(return_value=str(snapshot))
            with (
                patch.dict(os.environ, {"HF_HUB_CACHE": str(root)}),
                patch.dict(
                    sys.modules,
                    {
                        "huggingface_hub": SimpleNamespace(snapshot_download=download),
                        "huggingface_hub.file_download": SimpleNamespace(
                            repo_folder_name=Mock(return_value=repo.name)
                        ),
                        "huggingface_hub.utils": SimpleNamespace(
                            validate_repo_id=Mock()
                        ),
                    },
                ),
            ):
                self.assertEqual(
                    cached_model_path(repo_id, None),
                    (str(snapshot.resolve()), revision),
                )
                download.assert_called_once_with(
                    repo_id=repo_id,
                    revision=revision,
                    cache_dir=root,
                    local_files_only=True,
                )
                ref.write_text("not-a-revision")
                with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                    cached_model_path(repo_id, None)
                self.assertEqual(download.call_count, 1)

    @contextlib.contextmanager
    def _local_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            hub = root / "hf_cache/hub"
            ref = hub / "models--fixture--model/refs/main"
            ref.parent.mkdir(parents=True)
            raw = root / "checkpoints/LLM/fixture/v3.8/model"
            raw.mkdir(parents=True)
            for name in ("config.json", "tokenizer.json"):
                (raw / name).write_text("{}")
            (raw / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"weight": "part.safetensors"}})
            )
            (raw / "part.safetensors").write_bytes(b"fixture")
            download = Mock()
            modules = {
                "huggingface_hub": SimpleNamespace(snapshot_download=download),
                "huggingface_hub.file_download": SimpleNamespace(
                    repo_folder_name=Mock(return_value=ref.parent.parent.name)
                ),
                "huggingface_hub.utils": SimpleNamespace(validate_repo_id=Mock()),
            }
            env = {"HF_HUB_CACHE": str(hub), "PPU_CI_HF_CACHE_ROOT": str(hub.parent)}
            with (
                patch.dict(os.environ, env, clear=True),
                patch.dict(sys.modules, modules),
            ):
                yield "fixture/model", raw, ref, download

    def test_local_checkpoint_mapping_and_pin(self):
        with self._local_checkpoint() as (repo, raw, ref, download):
            revision = "b" * 40
            ref.write_text(revision)
            snapshot = ref.parent.parent / "snapshots" / revision
            shutil.copytree(raw, snapshot)
            download.return_value = str(snapshot)
            os.environ.update(
                PPU_CI_CHECKPOINT_REPO=repo, PPU_CI_CHECKPOINT_PATH=str(raw)
            )
            path, version = cached_model_path(repo, None)
            self.assertEqual(path, str(raw))
            self.assertRegex(version, r"^local:[0-9a-f]{64}$")
            download.assert_not_called()
            self.assertEqual(
                cached_model_path(repo, revision), (str(snapshot), revision)
            )
            (raw / "part.safetensors").unlink()
            with self.assertRaises(ValueError):
                cached_model_path(repo, None)
            self.assertEqual(
                cached_model_path(repo, None, require_weights=False)[0], path
            )
            (raw / "tokenizer.json").unlink()
            with self.assertRaises(ValueError):
                cached_model_path(repo, None, require_weights=False)
            os.environ["PPU_CI_CHECKPOINT_REPO"] = "fixture/other"
            self.assertEqual(cached_model_path(repo, None), (str(snapshot), revision))

    def test_malformed_offline_ref_uses_validated_local_checkpoint(self):
        with self._local_checkpoint() as (repo, raw, ref, download):
            for value in (b"main", b"", b"a" * 39, b"\xff"):
                with self.subTest(value=value):
                    ref.write_bytes(value)
                    path, revision = cached_model_path(repo, None)
                    self.assertEqual(path, str(raw))
                    self.assertRegex(revision, r"^local:[0-9a-f]{64}$")
            ref.write_text("main")
            (raw / "part.safetensors").unlink()
            with self.assertRaisesRegex(ValueError, "missing shards"):
                cached_model_path(repo, None)
            download.assert_not_called()

    def test_local_checkpoint_does_not_override_pinned_or_valid_revision(self):
        with self._local_checkpoint() as (repo, _, ref, download):
            with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                cached_model_path(repo, "main")
            download.assert_not_called()
            ref.write_text("b" * 40)
            download.side_effect = FileNotFoundError("missing HF snapshot")
            with self.assertRaisesRegex(FileNotFoundError, "missing HF snapshot"):
                cached_model_path(repo, None)
            download.assert_called_once()

    def test_local_checkpoint_discovery(self):
        with self._local_checkpoint() as (repo, raw, ref, download):
            self.assertEqual(cached_model_path(repo, None)[0], str(raw))
            other = raw.parent.parent / raw.name
            shutil.copytree(raw, other)
            with self.assertRaises(ValueError):
                cached_model_path(repo, None)
            raw.rename(raw.with_name("other"))
            self.assertEqual(cached_model_path(repo, None)[0], str(other))
            other.rename(other.with_name("other"))
            with self.assertRaises(FileNotFoundError):
                cached_model_path(repo, None)
            download.assert_not_called()

    def test_long_checkpoint_name_uses_only_local_weights(self):
        with self._local_checkpoint() as (_, raw, ref, download):
            name = "a" * 97
            repo = f"fixture/{name}"
            raw = raw.rename(raw.with_name(name))
            ref.write_text("b" * 40)
            with patch("recipe_runner._offline_hf_revision") as lookup:
                path, version = cached_model_path(repo, None)
                self.assertEqual(path, str(raw))
                self.assertRegex(version, r"^local:[0-9a-f]{64}$")
                with self.assertRaisesRegex(ValueError, "pinned HF revision"):
                    cached_model_path(repo, "b" * 40)
                with self.assertRaises(FileNotFoundError):
                    cached_model_path(repo + "x", None)
                (raw / "part.safetensors").unlink()
                with self.assertRaisesRegex(ValueError, "missing shards"):
                    cached_model_path(repo, None)
                lookup.assert_not_called()
            download.assert_not_called()

    def test_checkpoint_name_boundaries(self):
        with self._local_checkpoint() as (_, _, ref, download):
            ref.write_text("invalid")
            with self.assertRaisesRegex(ValueError, "pinned model snapshot"):
                cached_model_path("fixture/" + "a" * 96, None)
            for name in ("a" * 256, "../" + "a" * 97, "a" * 97 + ".git"):
                with self.subTest(name=name), self.assertRaises(ValidationError):
                    cached_model_path("fixture/" + name, None)
            download.assert_not_called()

    def test_local_checkpoint_gang_revision(self):
        from recipe_runner import _resolve_gang_snapshot

        with self._local_checkpoint() as (repo, raw, ref, download):
            kwargs = dict(nnodes=2, barrier_dir=ref.parent / "barrier", timeout_s=1)
            leader = _resolve_gang_snapshot(repo, None, node_rank=0, **kwargs)
            peer = _resolve_gang_snapshot(repo, None, node_rank=1, **kwargs)
            self.assertEqual(leader, peer)
            (raw / "config.json").write_text('{"version": 2}')
            with self.assertRaises(ValueError):
                _resolve_gang_snapshot(repo, None, node_rank=1, **kwargs)
            download.assert_not_called()

    def test_serving_features_follow_the_selected_preset(self):
        recipe = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        prefill = resolve_recipe(recipe, preset="prefill")
        decode = resolve_recipe(recipe, preset="decode_ep")
        self.assertNotIn("--speculative-algorithm", prefill["flags"])
        self.assertIn("--speculative-algorithm", decode["flags"])
        self.assertEqual(decode["tp_size"], decode["attn_dp_size"])
        self.assertIn("--enable-dp-lm-head", decode["flags"])
        self.assertNotIn("--enable-dp-lm-head", prefill["flags"])

    def test_required_parser_fails_if_runtime_unavailable(self):
        with patch("ppu_recipe._build_sglang_serve_parser", side_effect=ImportError):
            with self.assertRaises(ValidationError):
                validate_paths(
                    [FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"],
                    sglang_parser_mode="required",
                )

    def test_resolve_recipe_reports_enabled_features(self):
        dsv4_recipe = (
            FIXTURE_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        dsv4_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        glm_recipe = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"

        self.assertEqual(
            resolve_recipe(dsv4_recipe, policy_path=dsv4_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            [],
        )
        self.assertEqual(
            resolve_recipe(glm_recipe, policy_path=glm_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            ["tool_calling", "reasoning", "spec_decoding"],
        )

    def test_generated_matrix_includes_each_selected_policy(self):
        actual = render_ci_matrix_markdown()
        self.assertEqual(_scan_text(actual, context="PPU-Recipe-CI-Matrix.md"), [])
        self.assertIn("## CI Coverage Summary", actual)
        self.assertIn("## PR CI (`fast_sanity`)", actual)
        self.assertIn("## Nightly CI (`model_sanity`)", actual)
        self.assertIn("`default` (none)", actual)
        self.assertIn("| Features |", actual)

        fast_section, nightly_section = actual.split(
            "## Nightly CI (`model_sanity`)", 1
        )
        for entry in select("fast_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", fast_section)
        for entry in select("model_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", nightly_section)

    def test_coverage_summary_deduplicates_hard_gates_and_tracks_pending_goldens(self):
        catalog = {
            ("a.yaml", "default", "zhenwu_m890", None): {
                "fast_sanity",
                "PR core",
                "model_sanity",
                "nightly_golden",
            },
            ("a.yaml", "default", "zhenwu_m890", "decode"): {
                "model_sanity",
                "nightly_golden",
            },
            ("b.yaml", "default", "zhenwu_810e", None): {
                "fast_sanity",
                "PR core",
                "model_sanity",
            },
            ("b.yaml", "default", "zhenwu_810e", "decode"): {
                "fast_sanity",
                "PR on-change",
                "model_sanity",
            },
            ("c.yaml", "default", "zhenwu_810e", None): set(),
        }
        self.assertEqual(
            _render_ci_coverage_summary(catalog)[2:],
            [
                "| Zhenwu 810E | 3 | 1 | 1 | 0 | 2 | 1 (33.3%) | 1 |",
                "| Zhenwu M890 | 2 | 1 | 0 | 2 | 0 | 2 (100.0%) | 0 |",
                "| Total | 5 | 2 | 1 | 2 | 2 | 3 (60.0%) | 1 |",
                "",
                "For Zhenwu M890, **1 PR core + 2 Nightly with golden − 1 in both = 2 hard-gated** out of 2 (100.0%).",
            ],
        )

    def test_render_matrix_uses_enforced_accuracy_band(self):
        expected = render_ci_matrix_markdown()
        glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"

        def load_policy_with_different_band(path):
            doc = _load_yaml(path)
            if path == glm_policy:
                doc["accuracy_gate"]["golden_band_abs"] = 0.03
            return doc

        with patch(
            "ppu_recipe._load_yaml", side_effect=load_policy_with_different_band
        ):
            actual = render_ci_matrix_markdown()

        self.assertEqual(actual, expected)

    def test_render_matrix_cli_check_passes_and_detects_drift(self):
        self.assertEqual(ppu_recipe_main(["render-matrix", "--check"]), 0)

        with tempfile.TemporaryDirectory() as root:
            tmp_dir = Path(root)
            missing = tmp_dir / "missing.md"
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(
                    ppu_recipe_main(
                        ["render-matrix", "--output", str(missing), "--check"]
                    ),
                    1,
                )
            self.assertIn("matrix doc missing", stderr.getvalue())

            target = tmp_dir / "README.md"
            target.write_text("# stale\n", encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                self.assertEqual(
                    ppu_recipe_main(
                        ["render-matrix", "--output", str(target), "--check"]
                    ),
                    1,
                )
            self.assertIn("matrix doc out of date", stderr.getvalue())

            self.assertEqual(
                ppu_recipe_main(["render-matrix", "--output", str(target)]), 0
            )
            self.assertEqual(
                ppu_recipe_main(["render-matrix", "--output", str(target), "--check"]),
                0,
            )
            self.assertEqual(
                target.read_text(encoding="utf-8"), render_ci_matrix_markdown()
            )

    def test_bundle_rejects_modified_wheel_and_source(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            source = "a" * 40
            files = (
                "source-sha.txt",
                "sglang-0.5-py3-none-any.whl",
                "sglang_kernel-0.1-cp312-cp312-linux_x86_64.whl",
            )
            for name in files:
                (directory / name).write_bytes(b"fixture")
            (directory / files[0]).write_text(source + "\n")
            (directory / "SHA256SUMS").write_text(
                "".join(f"{sha256(directory / name)}  {name}\n" for name in files)
            )
            wheel_inventory(directory, source)
            with self.assertRaises(ValueError):
                wheel_inventory(directory, "b" * 40)
            (directory / files[1]).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                wheel_inventory(directory, source)


class RunEvidenceTest(unittest.TestCase):
    pd_policy = FIXTURE_ROOT / "test/ppu/policy/models/pd-fixture.yaml"
    pd_recipe = FIXTURE_ROOT / "test/ppu/recipes/fixture/PD.yaml"
    pd_golden = FIXTURE_ROOT / "test/ppu/golden/performance_pd_fixture_890p.json"

    def performance_result(self):
        result = fast_result()
        result.pop("layer_override")
        result.pop("sse_verified")
        golden = json.loads(self.pd_golden.read_text())
        stage_id, reference = next(iter(golden["performance"].items()))
        result.update(
            model=self.pd_policy.stem,
            tier="e2e_perf",
            collection="e2e_perf",
            ppu_count=32,
            bench_s=15,
            deployment=_load_yaml(self.pd_policy)["tiers"]["e2e_perf"]["deployment"],
            performance=[
                {
                    "id": stage_id,
                    "concurrency": 128,
                    "requests": 1280,
                    "repeat": 1,
                    "workload": copy.deepcopy(reference["workload"]),
                    "metrics": {
                        key: rule["value"] for key, rule in reference["metrics"].items()
                    },
                    "golden_passed": True,
                }
            ],
        )
        return result

    def validate_performance_policy(
        self, result, policy_text=None, golden=None, *, recipe_text=None
    ):
        read = Path.read_text

        def patched(path, *args, **kwargs):
            if path == self.pd_policy and policy_text is not None:
                return policy_text
            if path == self.pd_recipe and recipe_text is not None:
                return recipe_text
            if path == self.pd_golden and golden is not None:
                return json.dumps(golden)
            return read(path, *args, **kwargs)

        with patch.object(Path, "read_text", patched):
            validate(result)

    def test_publication_cli_preserves_tier_specific_size_limits(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            for record, limit in (
                (self.performance_result(), 65536),
                (fast_result(), 8192),
                (
                    {
                        "schema": "ppu-sanity/v1",
                        "model": "ppu-unit-0",
                        "tier": "unit_test",
                        "source_sha": "a" * 40,
                        "route": "native-build + sglang-release-runtime",
                        "outcome": "fail",
                        "private_retention": False,
                    },
                    MAX_UNIT_TEST_SUMMARY_BYTES,
                ),
            ):
                encoded = json.dumps(record)
                for size in (limit, limit + 1):
                    for verify_only in (True, False):
                        with self.subTest(
                            tier=record["tier"], size=size, verify=verify_only
                        ):
                            source.write_text(encoded + " " * (size - len(encoded)))
                            argv = ["recipe_publish.py", str(source)]
                            if verify_only:
                                argv.append("--verify-only")
                            else:
                                artifact = (
                                    Path(directory) / f"{record['tier']}-{size}.json"
                                )
                                argv.extend(
                                    [str(artifact), str(Path(directory) / "summary")]
                                )
                            stderr = io.StringIO()
                            with (
                                patch.object(sys, "argv", argv),
                                patch.dict(
                                    os.environ,
                                    PPU_CI_SOURCE_SHA=record["source_sha"],
                                    MODEL_KEY=record["model"],
                                    TIER=record["tier"],
                                    PPU_CI_BOARD="ZW-M890P",
                                ),
                                contextlib.redirect_stdout(io.StringIO()),
                                contextlib.redirect_stderr(stderr),
                            ):
                                status = publish_recipe()
                            self.assertEqual(
                                status, 0 if size == limit else 1, stderr.getvalue()
                            )

    def test_report_preserves_union_size_limits_and_rejects_non_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = root / "results/summary.json"
            summary.parent.mkdir()
            public = root / "public.json"
            env = {
                "PPU_CI_ARTIFACT_DIR": directory,
                "RECIPE_OUTCOME": "success",
                "MODEL_KEY": "glm-5.3",
                "PPU_CI_SOURCE_SHA": "a" * 40,
            }
            for tier, limit in (
                ("e2e_perf", 65536),
                ("unit_test", MAX_UNIT_TEST_SUMMARY_BYTES),
                ("light_perf", 8192),
                ("fast_sanity", 8192),
            ):
                for size in (limit, limit + 1):
                    encoded = json.dumps({"outcome": "pass"})
                    summary.write_text(encoded + " " * (size - len(encoded)))
                    with (
                        self.subTest(tier=tier, size=size),
                        patch.dict(os.environ, {**env, "TIER": tier}),
                        patch.object(sys, "argv", ["recipe_report", str(public)]),
                        patch("recipe_report.retain"),
                    ):
                        if size == limit:
                            self.assertEqual(report_recipe(), 0)
                        else:
                            with self.assertRaisesRegex(ValueError, "result size"):
                                report_recipe()
            for record in ([], None, 42, "invalid"):
                summary.write_text(json.dumps(record))
                with (
                    self.subTest(record=record),
                    patch.dict(os.environ, {**env, "TIER": "e2e_perf"}),
                    patch.object(sys, "argv", ["recipe_report", str(public)]),
                    patch("recipe_report.retain"),
                    self.assertRaisesRegex(ValueError, "result object"),
                ):
                    report_recipe()

    def test_publication_cli_rejects_non_object_json(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            for record in ([], None, 42, "invalid"):
                with self.subTest(record=record):
                    source.write_text(json.dumps(record))
                    stderr = io.StringIO()
                    with (
                        patch.object(
                            sys,
                            "argv",
                            ["recipe_publish.py", str(source), "--verify-only"],
                        ),
                        contextlib.redirect_stderr(stderr),
                    ):
                        self.assertEqual(publish_recipe(), 1)
                    self.assertEqual(
                        stderr.getvalue(),
                        "PPU result rejected by the public evidence gate\n",
                    )

    def test_performance_publication_rechecks_workload_and_golden(self):
        result = self.performance_result()
        validate(result)
        for field, value in (
            ("requests", 128),
            ("concurrency", 1),
            ("repeat", 2),
            ("golden_passed", False),
            ("id", "unconfigured"),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(result)
                changed["performance"][0][field] = value
                with self.assertRaises(ValueError):
                    validate(changed)
        for metric in result["performance"][0]["metrics"]:
            for value in (float("nan"), 0, -1):
                with self.subTest(metric=metric, value=value):
                    changed = copy.deepcopy(result)
                    changed["performance"][0]["metrics"][metric] = value
                    with self.assertRaises(ValueError):
                        validate(changed)
        for field, value in (
            ("ppu_count", 16),
            ("performance", []),
            ("collection", "model_sanity"),
            ("sse_verified", True),
            ("private_retention", False),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate({**result, field: value})
        changed = copy.deepcopy(result)
        changed["performance"][0]["metrics"]["ttft_mean_ms"] *= 1.2
        with self.assertRaisesRegex(ValueError, "golden gate failed"):
            validate(changed)
        with (
            patch(
                "recipe_publish._performance_contract",
                side_effect=ValueError("missing golden"),
            ),
            self.assertRaises(ValueError),
        ):
            validate(result)
        validate(
            {
                **result,
                "outcome": "fail",
                "performance": [],
                "failure_phase": "readiness_timeout",
            }
        )

    def test_performance_sample_workload_tampering(self):
        result = self.performance_result()
        for path, value in (
            (("input", "input_length"), 102401),
            (("input", "output_length"), 1025),
            (("input", "prefix_length"), 99327),
            (("input", "range_ratio"), 0.5),
            (("input", "range_ratio"), True),
            (("input", "range_ratio"), float("nan")),
            (("input", "prefix_length"), 0),
            (("input", "prefix_length"), 102401),
            (("input", "input_length"), True),
            (("concurrencies",), [128, 128]),
            (("request_count",), 1281),
            (("warmup_count",), 33),
            (("seed",), 43),
            (("seed",), True),
            (("ignore_eos",), "true"),
            (("cache",), "disabled"),
            (("timeout_s",), 1800),
        ):
            changed = copy.deepcopy(result)
            workload = changed["performance"][0]["workload"]
            for key in path[:-1]:
                workload = workload[key]
            workload[path[-1]] = value
            for outcome in ("pass", "fail"):
                changed["outcome"] = outcome
                if outcome == "fail":
                    changed["performance"][0]["golden_passed"] = False
                with (
                    self.subTest(path=path, value=value, outcome=outcome),
                    self.assertRaises(ValueError),
                ):
                    validate(changed)
        changed = copy.deepcopy(result)
        changed["performance"][0].pop("workload")
        with self.assertRaises(ValueError):
            validate(changed)

    def test_performance_budget_and_repeat_coverage(self):
        original = self.pd_policy.read_text()
        result = self.performance_result()
        self.validate_performance_policy(
            result, original.replace("timeout_s: 1800", "timeout_s: 1801")
        )
        self.validate_performance_policy(
            result,
            original.replace("concurrencies: [128]", "concurrencies:\n          - 128"),
        )
        policy = original.replace("repeats: 1", "repeats: 2")
        with self.assertRaisesRegex(ValueError, "lacks configured samples"):
            self.validate_performance_policy(result, policy)
        result["performance"].append(
            {**copy.deepcopy(result["performance"][0]), "repeat": 2}
        )
        self.validate_performance_policy(result, policy)
        result["performance"][1]["repeat"] = 1
        with self.assertRaisesRegex(ValueError, "duplicate or unconfigured"):
            self.validate_performance_policy(result, policy)

    def test_performance_policy_changes_require_matching_golden_and_samples(self):
        original = self.pd_policy.read_text()
        for path, before, after, value in (
            (("request_count",), "request_count: 1280", "request_count: 1281", 1281),
            (("seed",), "seed: 42", "seed: 43", 43),
            (
                ("input", "input_length"),
                "input_length: 102400",
                "input_length: 102401",
                102401,
            ),
            (
                ("input", "prefix_length"),
                "prefix_length: 99328",
                "prefix_length: 99327",
                99327,
            ),
        ):
            result = self.performance_result()
            policy = original.replace(before, after)
            golden = json.loads(self.pd_golden.read_text())
            sample = result["performance"][0]
            for workload in (
                sample["workload"],
                golden["performance"][sample["id"]]["workload"],
            ):
                for key in path[:-1]:
                    workload = workload[key]
                workload[path[-1]] = value
            if path == ("request_count",):
                sample["requests"] = value
            with self.subTest(path=path):
                with self.assertRaisesRegex(
                    ValueError, "Golden workload does not match policy"
                ):
                    self.validate_performance_policy(result, policy)
                self.validate_performance_policy(result, policy, golden)
                with self.assertRaises(ValueError):
                    self.validate_performance_policy(
                        self.performance_result(), policy, golden
                    )

    def test_performance_total_sample_limit_and_concurrency_coverage(self):
        original = self.pd_policy.read_text()
        golden = json.loads(self.pd_golden.read_text())
        result = self.performance_result()
        sample = result["performance"][0]
        concurrencies = [1, 2, 4, 128]
        sample["workload"]["concurrencies"] = concurrencies
        golden["performance"][sample["id"]]["workload"]["concurrencies"] = concurrencies
        policy = original.replace(
            "concurrencies: [128]", "concurrencies: [1, 2, 4, 128]"
        ).replace("repeats: 1", "repeats: 8")
        result["performance"] = [
            {**copy.deepcopy(sample), "concurrency": concurrency, "repeat": repeat}
            for concurrency in concurrencies
            for repeat in range(1, 9)
        ]
        self.validate_performance_policy(result, policy, golden)
        with self.assertRaisesRegex(ValueError, "invalid performance sample count"):
            self.validate_performance_policy(
                result, policy.replace("repeats: 8", "repeats: 9"), golden
            )
        result["performance"].pop()
        with self.assertRaisesRegex(ValueError, "lacks configured samples"):
            self.validate_performance_policy(result, policy, golden)

    def test_performance_publication_absolute_latency_and_throughput_gates(self):
        result = self.performance_result()
        metrics = result["performance"][0]["metrics"]
        metrics.update(ttft_mean_ms=3000.0, tpot_mean_ms=30.0)
        validate(result)
        for metric in ("ttft_mean_ms", "tpot_mean_ms"):
            changed = copy.deepcopy(result)
            changed["performance"][0]["metrics"][metric] += 0.01
            with (
                self.subTest(metric=metric),
                self.assertRaisesRegex(ValueError, "golden gate failed"),
            ):
                validate(changed)
        changed = copy.deepcopy(result)
        metrics = changed["performance"][0]["metrics"]
        metrics["output_throughput"] *= 0.86
        metrics["output_throughput_per_ppu"] = (
            metrics["output_throughput"] / changed["ppu_count"]
        )
        validate(changed)
        metrics["output_throughput"] = (
            result["performance"][0]["metrics"]["output_throughput"] * 0.84
        )
        metrics["output_throughput_per_ppu"] = (
            metrics["output_throughput"] / changed["ppu_count"]
        )
        with self.assertRaisesRegex(ValueError, "golden gate failed"):
            validate(changed)

        golden = json.loads(self.pd_golden.read_text())
        reference = golden["performance"][result["performance"][0]["id"]]
        del reference["metrics"]["ttft_mean_ms"]["tolerance_pct"]
        with self.assertRaisesRegex(ValueError, "invalid performance Golden metric"):
            self.validate_performance_policy(result, golden=golden)

    def test_chat_performance_publication_for_policy_selected_two_hosts(self):
        result = self.performance_result()
        sample = result["performance"][0]
        golden = json.loads(self.pd_golden.read_text())
        reference = golden["performance"][sample["id"]]
        policy = self.pd_policy.read_text().replace(
            "engine: sglang_bench", "engine: sglang_chat_bench"
        )
        recipe = self.pd_recipe.read_text().replace("    hardware: zhenwu_m890\n", "")
        recipe += '  "1p2d":\n    nodes:\n      host: {rank: 0, devices: 8}\n      peer: {rank: 1, devices: 8}\n'
        policy = policy.replace(result["deployment"], "1p2d")
        result["deployment"] = "1p2d"
        result["ppu_count"] = 16
        sample["workload"]["engine"] = reference["workload"]["engine"] = (
            "sglang_chat_bench"
        )
        metrics = sample["metrics"]
        metrics["output_throughput_per_ppu"] = metrics["output_throughput"] / 16
        reference["metrics"]["output_throughput_per_ppu"]["value"] = metrics[
            "output_throughput_per_ppu"
        ]
        for latency in ("ttft_mean_ms", "tpot_mean_ms"):
            del reference["metrics"][latency]["tolerance_pct"]
            metrics[latency] *= 10
        self.validate_performance_policy(result, policy, golden, recipe_text=recipe)

        for updates, error in (
            ({"ttft_mean_ms": float("inf")}, "invalid performance metrics"),
            ({"tpot_mean_ms": 0}, "invalid performance metrics"),
            ({"output_throughput_per_ppu": 400.0}, "incorrect total PPU normalization"),
            (
                {"output_throughput": 10240.0, "output_throughput_per_ppu": 640.0},
                "performance golden gate failed",
            ),
        ):
            with (
                self.subTest(updates=updates),
                patch.dict(metrics, updates),
                self.assertRaisesRegex(ValueError, error),
            ):
                self.validate_performance_policy(
                    result, policy, golden, recipe_text=recipe
                )

    def test_performance_allocation_uses_node_fields_not_yaml_layout(self):
        result = self.performance_result()
        recipe = self.pd_recipe.read_text()
        for node in (
            "prefill-0: { devices: 8, rank: 0 }",
            '"prefill-0": {"devices":8, "rank":0}  # one host',
            "prefill-0:\n        devices: 8\n        rank: 0",
            "'prefill-0':\n        'rank': 0  # first\n        'devices': 8",
        ):
            with self.subTest(node=node):
                changed = recipe.replace("prefill-0: {rank: 0, devices: 8}", node)
                self.assertNotEqual(changed, recipe)
                self.assertEqual(yaml.safe_load(recipe), yaml.safe_load(changed))
                self.validate_performance_policy(result, recipe_text=changed)

    def test_performance_allocation_rejects_invalid_node_maps(self):
        result = self.performance_result()
        recipe = self.pd_recipe.read_text()
        for node in (
            "prefill-0: {devices: 8}",
            "prefill-0: {devices: 8, rank: 0, extra: 1}",
            "prefill-0: {devices: 8, rank: 1, 'rank': 0}",
            'prefill-0:\n        rank: 0\n        devices: 4\n        "devices": 8',
            "prefill-0: {rank: false, devices: 8}",
            "prefill-0: {rank: 0, devices: 4}",
            "prefill-0: {rank: 0, devices: *count}",
            "prefill-0: &alias {rank: 0, devices: 8}",
            "prefill-0: {rank: 0, devices: 8}\n      'prefill-0': {rank: 0, devices: 8}",
        ):
            with (
                self.subTest(node=node),
                self.assertRaisesRegex(ValueError, "allocation"),
            ):
                changed = recipe.replace("prefill-0: {rank: 0, devices: 8}", node)
                self.validate_performance_policy(result, recipe_text=changed)

    def test_performance_policy_rejects_ambiguous_allocation_and_stages(self):
        result = self.performance_result()
        recipe = self.pd_recipe.read_text()
        policy = self.pd_policy.read_text()

        validate(result)
        with self.assertRaisesRegex(ValueError, "deployment does not match policy"):
            validate({**result, "deployment": "another"})
        with self.assertRaisesRegex(ValueError, "allocation does not match policy"):
            validate({**result, "ppu_count": 16})
        changed = recipe.replace("ready_timeout_s: 3600", "ready_timeout_s: 3601")
        self.assertNotEqual(changed, recipe)
        self.validate_performance_policy(result, recipe_text=changed)

        for before, after in (
            ("prefill-0: {rank: 0, devices: 8}", 'prefill-0: {rank: 0, devices: "8"}'),
            ("prefill-0: {rank: 0, devices: 8}", "prefill-0: {rank: 0, devices: 8.5}"),
            ("prefill-1: {rank: 1, devices: 8}", "prefill-0: {rank: 1, devices: 8}"),
            ("prefill-1: {rank: 1, devices: 8}", "prefill-1: {rank: 0, devices: 8}"),
            ("decode-1: {rank: 3, devices: 8}", "decode-1: {rank: 4, devices: 8}"),
        ):
            changed = recipe.replace(before, after)
            with self.subTest(after=after):
                self.assertNotEqual(changed, recipe)
                with self.assertRaisesRegex(ValueError, "allocation"):
                    self.validate_performance_policy(result, recipe_text=changed)

        for before, after in (
            (
                "- id: bench-100k-1k-c128-prefix97",
                "- kind: bench\n        id: bench-100k-1k-c128-prefix97",
            ),
            (
                "concurrencies: [128]",
                "concurrencies:\n          - 128\n          - invalid",
            ),
            ("request_count: 1280", "request_count: 1280\n        request_count: 1"),
            ("input_length: 102400", "input_length: 102400\n          input_length: 1"),
            (
                "input_length: 102400",
                'input_length: 102400\n          "input_length": 1',
            ),
            ("        input:\n", "        input: {}\n        input:\n"),
            ("  e2e_perf:\n", "  e2e_perf: {}\n  e2e_perf:\n"),
            ("  e2e_perf:\n", "  e2e_perf:\n    deployment: other\n"),
            ("request_count: 1280", "request_count: 1280\n          seed: 43"),
            ("ignore_eos: true", "ignore_eos: true\n        cache_mode: extra"),
            ("engine: sglang_bench", 'engine: "sglang_bench"garbage'),
            (
                "- id: bench-100k-1k-c128-prefix97",
                '- id: "bench-100k-1k-c128-prefix97"garbage',
            ),
        ):
            with self.subTest(after=after):
                changed = policy.replace(before, after)
                self.assertNotEqual(changed, policy)
                with self.assertRaises(ValueError):
                    self.validate_performance_policy(result, changed)

    def test_performance_policy_rejects_malformed_workload_values(self):
        original = self.pd_policy.read_text()
        result = self.performance_result()
        for key, current, values in (
            ("input_length", "102400", ("0", "1048577", "true", '"102400"')),
            ("output_length", "1024", ("0", "1024.0", "NaN")),
            ("prefix_length", "99328", ("0", "102401", "true")),
            ("range_ratio", "1.0", ("0.5", "NaN", "true", '"1.0"')),
            (
                "concurrencies",
                "[128]",
                ("[]", "[128, 128]", "[true]", "[128.0]", "[0]", "[4097]"),
            ),
            ("request_count", "1280", ("127", "100001", "true", '"1280"', "1280.0")),
            ("warmup_count", "32", ("0", "100001", "true")),
            ("seed", "42", ("-1", "4294967296", "true", "42.0")),
            ("ignore_eos", "true", ("false", '"true"', "yes", "1")),
            ("timeout_s", "1800", ("0", "true", "1800.0", '"1800"')),
            ("repeats", "1", ("0", "11", "true", "1.0")),
        ):
            for value in values:
                policy = original.replace(f"{key}: {current}", f"{key}: {value}")
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.validate_performance_policy(result, policy)

    def test_performance_golden_requires_exact_workload_structure(self):
        original = self.pd_policy.read_text()
        baseline = json.loads(self.pd_golden.read_text())
        result = self.performance_result()
        stage_id = result["performance"][0]["id"]
        for field in ("workload", "metrics"):
            golden = copy.deepcopy(baseline)
            golden["performance"][stage_id].pop(field)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate_performance_policy(result, original, golden)
        for field in ("id", "kind", "timeout_s", "repeats", "cache_mode"):
            golden = copy.deepcopy(baseline)
            golden["performance"][stage_id]["workload"][field] = 1
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.validate_performance_policy(result, original, golden)
        golden = copy.deepcopy(baseline)
        golden["performance"][stage_id]["workload"]["input"]["range_ratio"] = True
        with self.assertRaises(ValueError):
            self.validate_performance_policy(result, original, golden)

    def test_failed_performance_report_cannot_claim_unverified_samples(self):
        result = {**self.performance_result(), "outcome": "fail"}
        validate(result)
        for field, value in (
            ("id", "unconfigured"),
            ("requests", 128),
            ("concurrency", 1),
        ):
            with self.subTest(field=field):
                changed = copy.deepcopy(result)
                changed["performance"][0][field] = value
                with self.assertRaises(ValueError):
                    validate(changed)
        with self.assertRaises(ValueError):
            validate({**result, "ppu_count": 24})
        result["performance"][0]["metrics"]["ttft_mean_ms"] *= 1.2
        with self.assertRaisesRegex(ValueError, "golden gate failed"):
            validate(result)
        result["performance"][0]["golden_passed"] = False
        validate(result)

    def test_performance_report_preserves_failure_without_runner_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "public.json"
            with (
                patch.dict(
                    os.environ,
                    {
                        "PPU_CI_ARTIFACT_DIR": temp,
                        "RECIPE_OUTCOME": "failure",
                        "TIER": "e2e_perf",
                        "MODEL_KEY": self.pd_policy.stem,
                        "PPU_CI_SOURCE_SHA": "a" * 40,
                    },
                ),
                patch.object(sys, "argv", ["recipe_report", str(destination)]),
                patch("recipe_report.retain", side_effect=PermissionError),
            ):
                self.assertEqual(report_recipe(), 1)
            result = json.loads(destination.read_text())
            self.assertEqual(result["collection"], "e2e_perf")
            self.assertFalse(result["private_retention"])
            validate(result)

    def test_performance_retains_private_bench_and_rank_logs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            archive, source = root / "archive", root / "source"
            archive.mkdir(mode=0o700)
            files = (
                "launcher.log",
                "provenance.json",
                "results/summary.json",
                "results/bench-stage-c128-r1.jsonl",
                "results/bench-stage-c128-r1.log",
                "results/sglang_serve_router.log",
                "results/sglang_serve_prefill-0.log",
                "results/router-validation.log",
                "results/pd-launched.json",
                "ranks/rank-2/results/sglang_serve_decode.log",
                "ranks/barrier/exit-rank-2.json",
            )
            for name in files:
                path = source / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n")
            (source / "results/bench-symlink.log").symlink_to(source / "launcher.log")
            retain(
                {
                    "TIER": "e2e_perf",
                    "MODEL_KEY": self.pd_policy.stem,
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "GITHUB_RUN_ID": "1",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                    "RUNNER_TEMP": str(root / "runner"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "PPU_CI_ARTIFACT_DIR": str(source),
                    "RECIPE_OUTCOME": "success",
                }
            )
            destination = (
                archive
                / "sglang/logs/sglang-for-sail/1-1"
                / ("a" * 12)
                / "e2e_perf"
                / self.pd_policy.stem
            )
            index = json.loads((destination / "index.json").read_text())
            self.assertEqual(
                set(index["files"]),
                {
                    name if name.startswith("ranks/") else Path(name).name
                    for name in files
                },
            )
            self.assertEqual(stat.S_IMODE(destination.stat().st_mode), 0o700)
            self.assertTrue(
                all(
                    stat.S_IMODE((destination / name).stat().st_mode) == 0o600
                    for name in index["files"]
                )
            )

    def test_metrics_require_present_and_zero_for_all_series(self):
        names = ("sglang:num_running_reqs", "sglang:num_queue_reqs")
        first, second = names
        idle = f'{first}{{rank="0"}} 0.0\n{first}{{rank="1"}} 0.0\n{second} 0\n'
        self.assertTrue(metrics_zero(idle, names))
        self.assertFalse(metrics_zero(f"{first} 0.0", names))
        self.assertFalse(metrics_zero(idle + f'{first}{{rank="2"}} 1.0', names))
        self.assertFalse(
            metrics_zero(idle.replace(f"{second} 0", f"{second} NaN"), names)
        )

    def test_eval_rows_count_score_and_uniqueness(self):
        with tempfile.TemporaryDirectory() as root:
            summary = Path(root) / "reviews/model/gsm8k_main.jsonl"
            summary.parent.mkdir(parents=True)
            rows = [
                {
                    "sample_score": {
                        "sample_id": number,
                        "score": {"status": "success", "value": int(number < 1278)},
                    }
                }
                for number in range(1319)
            ]
            summary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.assertEqual(read_eval_reviews(Path(root), 1319, 0.9689, 1319)[1], 1278)
            with self.assertRaises(ValueError):
                read_eval_reviews(Path(root), 1319, 0.96, 1319)
            rows[-1] = rows[0]
            summary.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_eval_reviews(Path(root), 1319, 0.9689, 1319)

    def test_report_publishes_failure_when_worker_outputs_are_unreadable(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "public.json"
            for outcome in ("failure", "success"):
                with (
                    self.subTest(outcome=outcome),
                    patch.dict(
                        os.environ,
                        {
                            "PPU_CI_ARTIFACT_DIR": temp,
                            "RECIPE_OUTCOME": outcome,
                            "TIER": "fast_sanity",
                            "MODEL_KEY": "glm-5.3",
                            "PPU_CI_SOURCE_SHA": "a" * 40,
                        },
                    ),
                    patch.object(sys, "argv", ["recipe_report", str(destination)]),
                    patch("recipe_report.retain", side_effect=PermissionError),
                    patch.object(Path, "is_file", side_effect=PermissionError),
                ):
                    self.assertEqual(report_recipe(), 1)
                    result = json.loads(destination.read_text())
                    self.assertEqual(result["outcome"], "fail")
                    self.assertEqual(result["failure_phase"], "private_retention")
                    self.assertFalse(result["private_retention"])
                validate(result)

    def test_cache_evidence_is_bound_to_the_trusted_prepare_invocation(self):
        invocation = "a" * 32
        stale = "b" * 32
        record = fast_result()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                PPU_CI_SOURCE_SHA=record["source_sha"],
                MODEL_KEY=record["model"],
                TIER=record["tier"],
                PPU_CI_BOARD="ZW-M890P",
                PPU_CI_CACHE_INVOCATION=invocation,
            ),
        ):
            root = Path(tmp)
            artifact = root / "recipe.json"
            summary = root / "summary"
            console = io.StringIO()
            for worker_id in (invocation, stale):
                with self.assertRaises(ValueError):
                    publish(
                        dict(record, cache_invocation=worker_id),
                        artifact,
                        summary,
                        console,
                    )
            self.assertFalse(artifact.exists())
            publish(record, artifact, summary, console)
            evidence = json.loads(artifact.read_text())
            self.assertEqual(evidence, dict(record, cache_invocation=invocation))
            for bad in ("", "a" * 31, "a" * 33, "../bad", None):
                with self.assertRaises(ValueError):
                    validate(dict(record, cache_invocation=bad))
            with (
                patch.object(
                    sys, "argv", ["recipe_publish.py", "--verify-only", str(artifact)]
                ),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(publish_recipe(), 0)
                os.environ["PPU_CI_CACHE_INVOCATION"] = stale
                self.assertEqual(publish_recipe(), 1)
                artifact.write_text(json.dumps(record))
                self.assertEqual(publish_recipe(), 1)
                # Historical read-only workflows have no cache invocation.
                del os.environ["PPU_CI_CACHE_INVOCATION"]
                self.assertEqual(publish_recipe(), 0)

    def test_fast_evidence_accepts_direct_full_and_previous_fallback(self):
        result = fast_result()
        validate(result)
        validate({**result, "fallback_reason": "server_exit"})
        validate({**result, "layer_override": 2})
        with self.assertRaisesRegex(ValueError, "retained a layer override"):
            validate({**result, "layer_override": 2, "fallback_reason": "server_exit"})

    def test_pass_requires_complete_nightly_evidence(self):
        result = fast_result()
        result["tier"] = "model_sanity"
        result.pop("layer_override")
        result.update(
            eval_s=16,
            bench_s=1,
            gsm8k_count=1319,
            gsm8k_correct=1278,
            gsm8k_score=0.9689,
            golden_score=0.9689,
            accuracy_within_band=True,
            baseline_established=True,
            kv_gauge_zero_verified=True,
            c1_passed=True,
            c16_passed=True,
            cache_mode="sanity_throughput_guard",
        )
        validate(result)
        for key in ("baseline_established", "kv_gauge_zero_verified", "c16_passed"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    validate({**result, key: False})

    def test_public_positive_control(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            artifact = root / "artifact.json"
            summary = root / "summary"
            console = io.StringIO()
            publish(fast_result(), artifact, summary, console)
            self.assertEqual(json.loads(console.getvalue()), fast_result())
            self.assertEqual(artifact.read_text(), console.getvalue())
            self.assertIn(console.getvalue(), summary.read_text())

    def test_three_channels_fail_closed_on_injected_path_and_ip(self):
        simulated = (
            "/" + "nas" + "_aisw/example-secret " + ".".join(("10", "1", "2", "3"))
        )
        for key in (
            "diagnostic",
            "failure_phase",
            "runtime_image",
            "model",
            "source_sha",
        ):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as root:
                root = Path(root)
                candidate, artifact, summary = (
                    root / name
                    for name in ("candidate.json", "artifact.json", "summary")
                )
                candidate.write_text(
                    json.dumps({**fast_result(), "outcome": "fail", key: simulated})
                )
                process = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py"),
                        str(candidate),
                        str(artifact),
                        str(summary),
                    ],
                    capture_output=True,
                    text=True,
                    env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                )
                self.assertEqual(process.returncode, 1)
                self.assertEqual(process.stdout, "")
                for secret in simulated.split():
                    self.assertNotIn(secret, process.stderr)
                self.assertFalse(artifact.exists())
                self.assertFalse(summary.exists())

    def test_single_device_evidence_excludes_private_diagnostics(self):
        injected = (
            "/" + "nas" + "_aisw/example-secret " + ".".join(("10", "1", "2", "3"))
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metrics = root / "suite-metrics.jsonl"
            metrics.write_text(
                json.dumps(
                    {
                        "kind": "file",
                        "test_file": "test_basic_sanity_dflash.py",
                        "status": "fail",
                        "duration": 230.2,
                        "error": injected,
                    }
                )
                + "\n"
            )
            result = legacy_result(
                {
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "PPU_CI_BOARD": "ZW-M890P",
                    "PPU_LEGACY_RETAINED": "true",
                    "RECIPE_OUTCOME": "failure",
                },
                root,
            )
            self.assertEqual(
                result["cases"],
                {
                    "dflash": {"status": "fail", "duration_s": 230.2},
                    "eagle3": {"status": "not_run", "duration_s": None},
                },
            )
            with self.assertRaises(ValueError):
                validate({**result, "outcome": "pass"})
            console = io.StringIO()
            artifact, summary = root / "artifact.json", root / "summary"
            publish(result, artifact, summary, console)
            self.assertEqual(artifact.read_text(), console.getvalue())
            self.assertIn(console.getvalue(), summary.read_text())
            for output in (
                artifact.read_text(),
                summary.read_text(),
                console.getvalue(),
            ):
                for secret in injected.split():
                    self.assertNotIn(secret, output)
            with self.assertRaises(ValueError):
                publish(
                    {**result, "board": injected},
                    root / "rejected.json",
                    summary,
                    console,
                )
            self.assertFalse((root / "rejected.json").exists())
            self.assertEqual(artifact.read_text(), console.getvalue())


class ClusterConfigBootstrapTest(unittest.TestCase):
    def test_private_checkpoint_is_scoped_to_selected_variant(self):
        from recipe_cluster_config import _checkpoint_env

        key = "fixture-loader-810e-bf16"
        repo = "fixture/fixture-loader-bf16"
        env = {"GITHUB_WORKSPACE": str(FIXTURE_ROOT), "MODEL_KEY": key}
        paths = {repo: "/weights/selected", "fixture/other": "/weights/other"}
        for tier in ("model_sanity", "fast_sanity", "light_perf"):
            env["TIER"] = tier
            self.assertEqual(
                _checkpoint_env(paths, env),
                {
                    "PPU_CI_CHECKPOINT_REPO": repo,
                    "PPU_CI_CHECKPOINT_PATH": paths[repo],
                },
            )
        env["MODEL_KEY"] = "fixture-loader"
        self.assertEqual(_checkpoint_env(paths, env), {})
        self.assertEqual(_checkpoint_env(paths, {"TIER": "unit_test"}), {})
        self.assertEqual(_checkpoint_env(paths, {"TIER": "model_sanity"}), {})
        for invalid in ("relative", "/base/../other", "/one,two", "/one\ntwo"):
            with self.assertRaises(ValueError):
                _checkpoint_env({repo: invalid}, env)

    def test_active_runs_keep_their_pinned_private_config(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            key = "PPU_CI_GLM53_MODEL_PATH"
            old_settings = {key: "/old-fixture"}
            new_settings = {key: "/new-fixture"}
            original = root / "config.json"
            original.write_text(json.dumps({"settings": old_settings}))
            original.chmod(0o600)
            old_digest = sha256(original)

            staged = root / "staged.json"
            staged.write_text(json.dumps({"settings": new_settings}))
            staged.chmod(0o600)
            new_digest = sha256(staged)
            versioned = staged.rename(root / f"config.{new_digest}.json")

            self.assertEqual(load_settings(root, old_digest), old_settings)
            self.assertEqual(load_settings(root, new_digest), new_settings)
            versioned.write_text(original.read_text())
            with self.assertRaisesRegex(ValueError, "configuration digest mismatch"):
                load_settings(root, new_digest)
            self.assertEqual(load_settings(root, old_digest), old_settings)

    def test_prior_cluster_diagnostics_produce_fixed_codes(self):
        value = "ImagePullBackOff Permission denied " + "/" + "nas" + "_aisw/example"
        self.assertEqual(diagnostic_codes(value), ["image_pull", "permission_denied"])

    def test_pinned_config_bootstrap_takes_precedence_over_inherited_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            launcher = scripts / "run_recipe_cluster.sh"
            launcher.write_bytes(
                (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_bytes()
            )
            launcher.chmod(0o755)
            (scripts / "recipe_cluster_config.py").write_text("raise SystemExit(29)\n")
            process = subprocess.run(
                ["bash", str(launcher), "--prepare"],
                cwd=root,
                env={
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "GITHUB_OUTPUT": str(root / "output"),
                    "TIER": "fast_sanity",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(root / "inherited"),
                    "PPU_CI_K8S_CONFIG_SHA256": "a" * 64,
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                },
                capture_output=True,
                timeout=10,
            )
            self.assertEqual(process.returncode, 29)

    def test_cluster_config_resolves_retention_root_and_decouples_scratch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            workspace = root / "workspace"
            runner_temp = root / "runner-temp"
            staging_mount = root / "stage-mount"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run"
            scripts = workspace / "scripts/ci/ppu"
            config_dir = staging_mount / CONFIG_NAME
            retained = config_dir / "output/retained"
            env_archive = root / "env-archive"
            cfg_archive = root / "cfg-archive"
            for folder in (
                workspace,
                runner_temp,
                backend,
                tools,
                config_dir,
                retained,
                env_archive,
                cfg_archive,
            ):
                folder.mkdir(parents=True, exist_ok=True)
            config_dir.chmod(0o700)
            retained.chmod(0o700)
            env_archive.chmod(0o755)
            cfg_archive.chmod(0o755)
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            _copy_policy_inputs(workspace)
            (backend / "scripts").mkdir(parents=True, exist_ok=True)
            (backend / "scripts/stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging_mount}/${{GITHUB_RUN_ID}}-bundle.tar.gz"\n',
                encoding="utf-8",
            )
            (tools / "git").write_text(
                f"#!/bin/bash\necho {CI_INFRA_PIN}\n", encoding="utf-8"
            )
            (tools / "git").chmod(0o700)
            self.assertEqual(BACKEND_SHA, CI_INFRA_PIN)
            captured_path = root / "captured-env.json"
            (scripts / "run_recipe_cluster.sh").write_text(
                "#!/usr/bin/env bash\n"
                f"{sys.executable} -c 'import json, os, sys; "
                'open(sys.argv[1], "w").write(json.dumps({k: os.environ.get(k) for k in '
                '("PPU_CI_K8S_HOST_SCRATCH_ROOT", "PPU_CI_PRIVATE_RESULTS_ROOT", '
                '"PPU_CI_K8S_PRIVATE_WORKER_ROOT", "PPU_CI_K8S_LOADED_CONFIG_SHA256")}))\' '
                f'"{captured_path}"\n',
                encoding="utf-8",
            )
            (scripts / "run_recipe_cluster.sh").chmod(0o700)

            def write_config(settings):
                cfg = config_dir / "config.json"
                cfg.write_text(json.dumps({"settings": settings}), encoding="utf-8")
                cfg.chmod(0o600)
                return sha256(cfg)

            base_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_RUN_ID": "777",
            }
            base_env.pop("PPU_CI_PRIVATE_RESULTS_ROOT", None)

            # 1. External env overrides config.json and keeps scratch on output/retained.
            digest_with_cfg = write_config(
                {
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": "/worker/retained",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(cfg_archive),
                }
            )
            env_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_with_cfg,
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(env_archive),
            }
            check_env = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=env_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_env.returncode, 0, check_env.stdout + check_env.stderr
            )
            self.assertIn(
                "PPU cluster private configuration verified", check_env.stdout
            )
            status_line = [
                json.loads(line)["private_retention_check"]
                for line in check_env.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(
                status_line,
                {
                    "external_retention_root": True,
                    "retention_root_valid": True,
                    "retention_source": "env",
                    "retention_writable": True,
                },
            )
            for secret in (str(env_archive), str(cfg_archive), str(staging_mount)):
                self.assertNotIn(secret, check_env.stdout + check_env.stderr)
            probe_dir = env_archive / "sglang/logs/sglang-for-sail"
            self.assertTrue(probe_dir.is_dir())
            self.assertEqual(list(probe_dir.glob(".probe-*")), [])

            exec_env = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--prepare",
                ],
                cwd=workspace,
                env=env_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(exec_env.returncode, 0, exec_env.stdout + exec_env.stderr)
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(env_archive))
            self.assertEqual(
                captured["PPU_CI_K8S_PRIVATE_WORKER_ROOT"], "/worker/retained"
            )

            # 2. Config value is used when env is unset or empty.
            cfg_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_with_cfg,
                "PPU_CI_PRIVATE_RESULTS_ROOT": "",
            }
            check_cfg = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=cfg_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_cfg.returncode, 0, check_cfg.stdout + check_cfg.stderr
            )
            cfg_status = [
                json.loads(line)["private_retention_check"]
                for line in check_cfg.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(cfg_status["retention_source"], "config")
            self.assertTrue(cfg_status["external_retention_root"])
            self.assertNotIn(str(cfg_archive), check_cfg.stdout + check_cfg.stderr)

            exec_cfg = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--prepare",
                ],
                cwd=workspace,
                env=cfg_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(exec_cfg.returncode, 0, exec_cfg.stdout + exec_cfg.stderr)
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(cfg_archive))

            # 3. Fallback to output/retained when neither env nor config sets it.
            digest_fallback = write_config(
                {"PPU_CI_K8S_PRIVATE_WORKER_ROOT": "/worker/retained"}
            )
            fallback_case = {
                **base_env,
                "PPU_CI_K8S_CONFIG_SHA256": digest_fallback,
            }
            check_fallback = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env=fallback_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                check_fallback.returncode,
                0,
                check_fallback.stdout + check_fallback.stderr,
            )
            fb_status = [
                json.loads(line)["private_retention_check"]
                for line in check_fallback.stdout.splitlines()
                if line.startswith("{")
            ][0]
            self.assertEqual(
                fb_status,
                {
                    "external_retention_root": False,
                    "retention_root_valid": True,
                    "retention_source": "fallback",
                    "retention_writable": True,
                },
            )
            self.assertNotIn(
                str(retained), check_fallback.stdout + check_fallback.stderr
            )

            exec_fallback = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--prepare",
                ],
                cwd=workspace,
                env=fallback_case,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                exec_fallback.returncode, 0, exec_fallback.stdout + exec_fallback.stderr
            )
            captured = json.loads(captured_path.read_text(encoding="utf-8"))
            self.assertEqual(captured["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained))
            self.assertEqual(captured["PPU_CI_PRIVATE_RESULTS_ROOT"], str(retained))

            # 4. Invalid external roots fail closed without leaking paths.
            bad_symlink = root / "bad-link"
            bad_symlink.symlink_to(env_archive)
            bad_mode = root / "bad-mode"
            bad_mode.mkdir()
            bad_mode.chmod(0o777)
            bad_ephemeral = runner_temp / "nested"
            bad_ephemeral.mkdir(mode=0o700)
            for bad_root in (bad_symlink, bad_mode, bad_ephemeral):
                with self.subTest(bad_root=bad_root.name):
                    bad_proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            str(scripts / "recipe_cluster_config.py"),
                            "--check",
                        ],
                        cwd=workspace,
                        env={
                            **fallback_case,
                            "PPU_CI_PRIVATE_RESULTS_ROOT": str(bad_root),
                        },
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(bad_proc.returncode, 2)
                    self.assertNotIn(str(bad_root), bad_proc.stdout + bad_proc.stderr)
                    self.assertNotIn(str(root), bad_proc.stdout + bad_proc.stderr)
                    bad_status = [
                        json.loads(line)["private_retention_check"]
                        for line in bad_proc.stdout.splitlines()
                        if line.startswith("{")
                    ][0]
                    self.assertTrue(bad_status["external_retention_root"])
                    self.assertFalse(bad_status["retention_root_valid"])
                    self.assertFalse(bad_status["retention_writable"])

            # 5. Normal Recipe exec path fails fast on unwritable external archive,
            #    while legacy tier bypasses archive probing.
            ro_archive = root / "ro-archive"
            ro_base = ro_archive / "sglang/logs/sglang-for-sail"
            ro_base.mkdir(parents=True)
            ro_archive.chmod(0o755)
            (ro_archive / "sglang").chmod(0o755)
            (ro_archive / "sglang/logs").chmod(0o755)
            ro_base.chmod(0o500)
            try:
                for tier in ("fast_sanity", "model_sanity"):
                    with self.subTest(fail_fast_tier=tier):
                        if captured_path.exists():
                            captured_path.unlink()
                        blocked = subprocess.run(
                            [
                                sys.executable,
                                "-B",
                                str(scripts / "recipe_cluster_config.py"),
                            ],
                            cwd=workspace,
                            env={
                                **fallback_case,
                                "TIER": tier,
                                "PPU_CI_PRIVATE_RESULTS_ROOT": str(ro_archive),
                            },
                            capture_output=True,
                            text=True,
                            timeout=10,
                        )
                        self.assertEqual(blocked.returncode, 2)
                        self.assertFalse(captured_path.exists())
                        self.assertNotIn(
                            str(ro_archive), blocked.stdout + blocked.stderr
                        )
                        blocked_status = [
                            json.loads(line)["private_retention_check"]
                            for line in blocked.stdout.splitlines()
                            if line.startswith("{")
                        ][0]
                        self.assertTrue(blocked_status["external_retention_root"])
                        self.assertFalse(blocked_status["retention_writable"])

                if captured_path.exists():
                    captured_path.unlink()
                legacy_exec = subprocess.run(
                    [sys.executable, "-B", str(scripts / "recipe_cluster_config.py")],
                    cwd=workspace,
                    env={
                        **fallback_case,
                        "TIER": "legacy",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(ro_archive),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(
                    legacy_exec.returncode, 0, legacy_exec.stdout + legacy_exec.stderr
                )
                self.assertTrue(captured_path.exists())
            finally:
                ro_base.chmod(0o700)

            # 6. Pre-migration diagnostics under retained/sglang-for-sail remain
            #    visible via --check when switching to a fresh external archive root.
            fresh_archive = root / "fresh-archive"
            fresh_archive.mkdir(mode=0o755)
            fresh_archive.chmod(0o755)
            (fresh_archive / "sglang/logs/sglang-for-sail/99999-1/results").mkdir(
                parents=True
            )
            old_run = retained / "sglang-for-sail/770-1/fast_sanity/fixture-loader"
            old_run.mkdir(parents=True)
            (old_run / "index.json").write_text("{}", encoding="utf-8")
            (old_run / "launcher.log").write_text(
                "ImagePullBackOff failed to pull image\n", encoding="utf-8"
            )
            migrated_check = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(scripts / "recipe_cluster_config.py"),
                    "--check",
                ],
                cwd=workspace,
                env={
                    **fallback_case,
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(fresh_archive),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                migrated_check.returncode,
                0,
                migrated_check.stdout + migrated_check.stderr,
            )
            diag_lines = [
                json.loads(line)["prior_cluster_diagnostics"]
                for line in migrated_check.stdout.splitlines()
                if line.startswith('{"prior_cluster_diagnostics"')
            ]
            self.assertEqual(
                diag_lines,
                [
                    [
                        {
                            "codes": ["image_pull"],
                            "model": "fixture-loader",
                            "run_id": 770,
                            "tier": "fast_sanity",
                        }
                    ]
                ],
            )
            self.assertNotIn(
                str(fresh_archive), migrated_check.stdout + migrated_check.stderr
            )
            self.assertNotIn(
                str(retained), migrated_check.stdout + migrated_check.stderr
            )

    def test_same_parent_run_retains_both_source_versions(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            archive = root / "archive"
            archive.mkdir(mode=0o700)
            source = root / "scratch"
            (source / "results").mkdir(parents=True)
            (source / "results/summary.json").write_text('{"outcome": "pass"}')
            (source / "launcher.log").write_text("ok\n")
            (source / "provenance.json").write_text(
                json.dumps(
                    {
                        "runtime_image": fast_result()["runtime_image"],
                        "recipe_tree_sha256": "c" * 64,
                    }
                )
            )
            env = {
                "TIER": "model_sanity",
                "MODEL_KEY": "glm-5.3-flash",
                "GITHUB_RUN_ID": "12345",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_WORKSPACE": str(root / "workspace"),
                "PPU_CI_ARTIFACT_DIR": str(source),
                "RECIPE_OUTCOME": "success",
            }
            for attempt, use_report in (("1", False), ("2", True)):
                run = archive / "sglang/logs/sglang-for-sail" / f"12345-{attempt}"
                env["GITHUB_RUN_ATTEMPT"] = attempt
                for checkout_sha in ("a" * 40, "b" * 40):
                    env["PPU_CI_SOURCE_SHA"] = checkout_sha
                    with self.subTest(attempt=attempt, sha=checkout_sha):
                        if use_report:
                            report = root / f"report-{checkout_sha[:12]}.json"
                            with (
                                patch.dict(os.environ, env),
                                patch.object(
                                    sys, "argv", ["recipe_report", str(report)]
                                ),
                            ):
                                self.assertEqual(report_recipe(), 0)
                            result = json.loads(report.read_text())
                            self.assertEqual(result["outcome"], "pass")
                            self.assertIs(result["private_retention"], True)
                            self.assertEqual(result["source_sha"], checkout_sha)
                        else:
                            retain(env)
                        scope = run / checkout_sha[:12]
                        tier = scope / env["TIER"]
                        dest = tier / env["MODEL_KEY"]
                        index_path = dest / "index.json"
                        self.assertEqual(
                            json.loads(index_path.read_text()),
                            {
                                "checkout_sha": checkout_sha,
                                "run_id": env["GITHUB_RUN_ID"],
                                "attempt": attempt,
                                "tier": env["TIER"],
                                "model_key": env["MODEL_KEY"],
                                "files": {
                                    name: sha256(dest / name)
                                    for name in (
                                        "launcher.log",
                                        "summary.json",
                                        "provenance.json",
                                    )
                                },
                            },
                        )
                        for directory in (run, scope, tier, dest):
                            self.assertEqual(
                                stat.S_IMODE(directory.lstat().st_mode), 0o700
                            )
                        self.assertEqual(
                            stat.S_IMODE(index_path.lstat().st_mode), 0o600
                        )
                        with self.assertRaisesRegex(
                            FileExistsError, "retention destination already exists"
                        ):
                            retain(env)

    def test_recent_failures_combines_source_scopes_and_legacy_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / "sglang/logs/sglang-for-sail/12345-2"
            for scope, log in (
                ("a" * 12, "ImagePullBackOff"),
                ("b" * 12, "ImagePullBackOff\nInsufficient cpu"),
                ("", "permission denied"),
            ):
                model = run / scope / "model_sanity/glm-5.3-flash"
                model.mkdir(parents=True)
                (model / "index.json").write_text("{}")
                (model / "launcher.log").write_text(log)

            self.assertEqual(
                recent_failures(root, 12346),
                [
                    {
                        "run_id": 12345,
                        "tier": "model_sanity",
                        "model": "glm-5.3-flash",
                        "codes": ["capacity_cpu", "image_pull", "permission_denied"],
                    }
                ],
            )

    def test_retain_accepts_0755_prefix_dirs_and_rejects_bad_run_dir_or_symlink(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            archive = root / "archive"
            workspace = root / "workspace"
            runner_temp = root / "runner-temp"
            source_dir = root / "scratch"
            for folder in (archive, workspace, runner_temp, source_dir / "results"):
                folder.mkdir(parents=True, exist_ok=True)
            archive.chmod(0o755)
            (archive / "sglang").mkdir(mode=0o755)
            (archive / "sglang").chmod(0o755)
            (archive / "sglang/logs").mkdir(mode=0o755)
            (archive / "sglang/logs").chmod(0o755)
            (source_dir / "launcher.log").write_text("ok\n", encoding="utf-8")
            (source_dir / "results/summary.json").write_text("{}", encoding="utf-8")
            (source_dir / "provenance.json").write_text("{}", encoding="utf-8")

            env = {
                "PPU_CI_SOURCE_SHA": "a" * 40,
                "TIER": "fast_sanity",
                "MODEL_KEY": "fixture-loader",
                "GITHUB_RUN_ID": "12345",
                "GITHUB_RUN_ATTEMPT": "2",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_WORKSPACE": str(workspace),
                "PPU_CI_ARTIFACT_DIR": str(source_dir),
                "RECIPE_OUTCOME": "success",
            }
            retain(env)

            dest = (
                archive
                / "sglang/logs/sglang-for-sail/12345-2/aaaaaaaaaaaa/fast_sanity/fixture-loader"
            )
            self.assertTrue((dest / "index.json").is_file())
            self.assertTrue((dest / "launcher.log").is_file())
            self.assertEqual(
                stat.S_IMODE((archive / "sglang/logs").lstat().st_mode), 0o755
            )
            self.assertEqual(
                stat.S_IMODE(
                    (archive / "sglang/logs/sglang-for-sail/12345-2").lstat().st_mode
                ),
                0o700,
            )
            self.assertEqual(
                stat.S_IMODE(
                    (
                        archive
                        / "sglang/logs/sglang-for-sail/12345-2/aaaaaaaaaaaa/fast_sanity"
                    )
                    .lstat()
                    .st_mode
                ),
                0o700,
            )

            # Single-run directory must remain strict 0o700.
            bad_run = archive / "sglang/logs/sglang-for-sail/12346-1"
            bad_run.mkdir(mode=0o755)
            bad_run.chmod(0o755)
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain({**env, "GITHUB_RUN_ID": "12346", "GITHUB_RUN_ATTEMPT": "1"})

            bad_scope = archive / "sglang/logs/sglang-for-sail/12345-2" / ("b" * 12)
            bad_scope.mkdir(mode=0o755)
            bad_scope.chmod(0o755)
            bad_scope_env = {**env, "PPU_CI_SOURCE_SHA": "b" * 40}
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain(bad_scope_env)
            bad_scope.rmdir()
            bad_scope.symlink_to(bad_scope.with_name("a" * 12))
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain(bad_scope_env)

            # Symlink prefix component must be rejected.
            sym_archive = root / "sym-archive"
            sym_archive.mkdir(mode=0o755)
            sym_archive.chmod(0o755)
            (sym_archive / "sglang").symlink_to(archive / "sglang")
            with self.assertRaisesRegex(
                ValueError, "unexpected retention directory type or mode"
            ):
                retain({**env, "PPU_CI_PRIVATE_RESULTS_ROOT": str(sym_archive)})

            # Effective archive base overlapping workspace must be rejected, and
            # missing RUNNER_TEMP must raise ValueError instead of KeyError.
            overlap_ws = archive / "sglang"
            with self.assertRaisesRegex(ValueError, "must not be job-local"):
                retain({**env, "GITHUB_WORKSPACE": str(overlap_ws)})
            missing_temp_env = {k: v for k, v in env.items() if k != "RUNNER_TEMP"}
            with self.assertRaisesRegex(ValueError, "missing runner workspace path"):
                retain(missing_temp_env)


@unittest.skipUnless(
    all(shutil.which(tool) for tool in ("jq", "sha256sum")),
    "runner tools are required",
)
class ClusterTransportTest(unittest.TestCase):
    def test_scheduler_streams_stay_private(self):
        from recipe_cluster_config import PINNED_MODEL_REVISION_SPECS

        injected = "/" + "nas" + "_aisw/fixture " + ".".join(("10", "4", "5", "6"))
        jobs = select("fast_sanity")["include"]
        units = [
            {"model": "ppu-unit-2", "ppu_count": 1},
            {"model": "ppu-unit-810e-3", "ppu_count": 1, "board": "OAM-810E"},
        ]
        for job in [*jobs, *units, {**jobs[0], "tampered": True}]:
            model = job["model"]
            width = job["ppu_count"]
            board = job.get("board", "ZW-M890P")
            tampered = job.get("tampered", False)
            with (
                self.subTest(model=model, tampered=tampered),
                tempfile.TemporaryDirectory() as temp,
            ):
                tier = "unit_test" if model.startswith("ppu-unit-") else "fast_sanity"
                result = dict(fast_result(), model=model, tier=tier)
                if board == "OAM-810E":
                    result["board"] = board
                root = Path(temp).resolve()
                workspace = root / "checkout"
                staging = root / "staging"
                retained = root / "retained"
                tools = root / "bin"
                backend = workspace / ".ppu-infra/cluster-run/scripts"
                payloads = workspace / "wheels"
                for folder in (staging, retained, tools, backend, payloads):
                    folder.mkdir(parents=True)
                scripts = workspace / "scripts/ci/ppu"
                shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
                _copy_policy_inputs(workspace)
                (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
                (payloads / "recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
                )
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 3.0,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": result["config_digest"],
                }
                if tier == "unit_test":
                    (workspace / "unit-test-deps").mkdir()
                    for key in set(summary) - {"outcome"}:
                        del summary[key]
                        result.pop(key, None)
                if tampered:
                    summary["diagnostic"] = injected
                (workspace / "fixture.json").write_text(json.dumps(summary))
                (tools / "git").write_text(
                    f'#!/bin/bash\ncase "$1" in -C) echo {CI_INFRA_PIN};; '
                    f"*) echo {result['source_sha']};; esac\n"
                )
                kube_content = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://registry.internal/team/sglang"
                                    + result["runtime_image"],
                                }
                            ]
                        }
                    }
                )
                (tools / "kubectl").write_text(
                    f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
                )
                (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
                for tool in tools.iterdir():
                    tool.chmod(0o700)
                (backend / "stage-source.sh").write_text(
                    f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
                )
                export_env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (
                            str(tools),
                            str(Path(sys.executable).parent),
                            os.environ["PATH"],
                        )
                    ),
                    "TIER": tier,
                    "MODEL_KEY": model,
                    "PPU_CI_BOARD": board,
                    "RECIPE_PPU_COUNT": str(width),
                    "GITHUB_WORKSPACE": str(workspace),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_RUN_ID": "12",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_K8S_CONFIG_SHA256": "",
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                    "PPU_CI_K8S_STAGE_ROOT": str(staging),
                    "PPU_CI_SOURCE_SHA": result["source_sha"],
                    "PPU_CI_JIT_ROOT": str(root / "jit"),
                    "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    "PPU_CI_TARGET_MODEL_PATH": str(root / "target"),
                    "PPU_CI_EAGLE3_MODEL_PATH": str(root / "eagle3"),
                    "PPU_CI_DFLASH_MODEL_PATH": str(root / "dflash"),
                    "PPU_CI_MLA_MODEL_PATH": str(root / "mla"),
                    "PPU_CI_EVAL_CACHE": str(root / "eval"),
                    "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                    "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                    "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                    + result["runtime_image"],
                }

                pinned = PINNED_MODEL_REVISION_SPECS.get(model)
                expected_rev = export_env[pinned[0]] if pinned else ""

                def simulate(outputs, worker_env, job_log_dir):
                    self.assertEqual(outputs["nnodes"], "0")
                    self.assertEqual(outputs["nproc_per_node"], str(width))
                    self.assertEqual(outputs["node_selector"], f"board-type={board}")
                    self.assertEqual(
                        "PPU_CI_TARGET_MODEL_PATH" in worker_env, tier == "unit_test"
                    )
                    self.assertNotIn("PPU_CI_MLA_MODEL_PATH", worker_env)
                    self.assertEqual(
                        worker_env["PPU_CI_HF_CACHE_ROOT"], str(root / "cache")
                    )
                    self.assertEqual(worker_env["MODEL_KEY"], model)
                    self.assertEqual(worker_env["RECIPE_PPU_COUNT"], str(width))
                    self.assertEqual(
                        worker_env.get("PPU_CI_HF_MODEL_REVISION", ""), expected_rev
                    )
                    worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                    (worker_art / "results").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(
                        workspace / "fixture.json", worker_art / "results/summary.json"
                    )
                    (job_log_dir / "submit.log").write_text(
                        injected + "\n", encoding="utf-8"
                    )
                    (job_log_dir / "monitor.log").write_text(
                        "monitor ok\n", encoding="utf-8"
                    )
                    (job_log_dir / "pod-status-worker-0.json").write_text(
                        kube_content, encoding="utf-8"
                    )
                    (job_log_dir / "pod-status.json").write_text(
                        kube_content, encoding="utf-8"
                    )
                    return "success", "succeeded"

                prep_proc, outputs, fin_proc, job_summary = _run_prepare_then_finalize(
                    scripts,
                    workspace,
                    export_env,
                    simulate_cluster=simulate,
                    queue_seconds="7",
                )
                self.assertEqual(
                    prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
                )
                self.assertFalse((workspace / ".ppu-infra").exists())
                self.assertIn(f"::add-mask::{retained}", prep_proc.stdout)
                self.assertIn(
                    "::add-mask::registry.internal/team/sglang", prep_proc.stdout
                )
                artifact = workspace / "ppu-public/recipe.json"
                self.assertEqual(
                    fin_proc.returncode,
                    int(tampered),
                    fin_proc.stdout + fin_proc.stderr,
                )
                combined_console = (
                    _strip_mask_commands(prep_proc.stdout)
                    + prep_proc.stderr
                    + fin_proc.stdout
                    + fin_proc.stderr
                )
                self.assertNotIn(injected, combined_console)
                self.assertEqual(list(staging.iterdir()), [])
                if tampered:
                    self.assertFalse(artifact.exists())
                    self.assertFalse(job_summary.exists())
                else:
                    public_record = json.loads(artifact.read_text())
                    self.assertEqual(public_record, {**result, "queue_s": 7})
                    self.assertIn(artifact.read_text(), job_summary.read_text())
                    self.assertIn(artifact.read_text(), fin_proc.stdout)
                    self.assertNotIn(
                        injected, artifact.read_text() + job_summary.read_text()
                    )
                    self.assertNotIn(
                        "registry.internal",
                        artifact.read_text()
                        + job_summary.read_text()
                        + combined_console,
                    )
                (original_log,) = retained.glob("cluster.*/launcher.log")
                self.assertIn(injected, original_log.read_text())
                if not tampered:
                    archived_index = (
                        retained
                        / "sglang/logs/sglang-for-sail/12-1"
                        / result["source_sha"][:12]
                        / tier
                        / model
                        / "index.json"
                    )
                    self.assertTrue(archived_index.is_file())

    def test_cluster_transport_separates_scratch_from_external_archive_root(self):
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="fixture-loader")
            root = Path(temp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            scratch = root / "scratch"
            archive = root / "external-archive"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, scratch, archive, tools, backend, payloads):
                folder.mkdir(parents=True)
            scratch.chmod(0o700)
            archive.chmod(0o755)
            (archive / "sglang").mkdir(mode=0o755)
            (archive / "sglang").chmod(0o755)
            (archive / "sglang/logs").mkdir(mode=0o755)
            (archive / "sglang/logs").chmod(0o755)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            _copy_policy_inputs(workspace)
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": result["config_digest"],
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {BACKEND_SHA};; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "fixture-loader",
                "RECIPE_PPU_COUNT": "2",
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "42",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_K8S_HOST_SCRATCH_ROOT": str(scratch),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(scratch),
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result["runtime_image"],
            }

            def simulate(outputs, worker_env, job_log_dir):
                worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                (worker_art / "results").mkdir(parents=True, exist_ok=True)
                shutil.copy2(
                    workspace / "fixture.json", worker_art / "results/summary.json"
                )
                (job_log_dir / "monitor.log").write_text(
                    "monitor ok\n", encoding="utf-8"
                )
                (job_log_dir / "pod-status-worker-0.json").write_text(
                    kube_content, encoding="utf-8"
                )
                return "success", "succeeded"

            prep_proc, _, fin_proc, job_summary = _run_prepare_then_finalize(
                scripts,
                workspace,
                export_env,
                simulate_cluster=simulate,
            )
            self.assertEqual(
                prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
            )
            self.assertEqual(fin_proc.returncode, 0, fin_proc.stdout + fin_proc.stderr)
            self.assertEqual(len(list(scratch.glob("cluster.*/launcher.log"))), 1)
            self.assertEqual(list(archive.glob("cluster.*")), [])
            archived_dir = (
                archive
                / "sglang/logs/sglang-for-sail/42-1/aaaaaaaaaaaa/fast_sanity/fixture-loader"
            )
            self.assertTrue((archived_dir / "index.json").is_file())
            self.assertTrue((archived_dir / "launcher.log").is_file())
            public_text = (
                (workspace / "ppu-public/recipe.json").read_text()
                + job_summary.read_text()
                + _strip_mask_commands(prep_proc.stdout)
                + prep_proc.stderr
                + fin_proc.stdout
                + fin_proc.stderr
            )
            self.assertNotIn(str(archive), public_text)
            self.assertNotIn(str(scratch), public_text)

    def test_cluster_diagnostics_classifies_server_logs_and_startup_phases(self):
        import recipe_cluster_diagnostics
        import recipe_diagnostics
        import recipe_runner

        self.assertEqual(recipe_runner.bench_module_name(), "sglang.benchmark.serving")
        for phase in ("server_exit", "readiness_timeout"):
            self.assertIn(phase, recipe_diagnostics.PHASES)
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            fast_dir = (
                root
                / "sglang/logs/sglang-for-sail/45014946019-1/fast_sanity/fixture-loader"
            )
            fast_dir.mkdir(parents=True)
            (fast_dir / "index.json").write_text("{}")
            (fast_dir / "sglang_serve_fast_full.log").write_text(
                "ModuleNotFoundError: No module named 'blake3'\n"
            )
            nightly_dir = (
                root / "sglang/logs/sglang-for-sail/45055310116-1/model_sanity/glm-5.3"
            )
            nightly_dir.mkdir(parents=True)
            (nightly_dir / "index.json").write_text("{}")
            (nightly_dir / "bench-warmup-1.log").write_text(
                "/usr/bin/python3: No module named sglang.bench_serving\n"
            )
            (nightly_dir / "sglang_serve_model_sanity.log").write_text(
                "server_args={'moe_a2a_backend': 'deepep', 'watchdog_timeout': 3600.0}\n"
                "ModuleNotFoundError: No module named 'triton_kernels'\n"
            )
            records = recipe_cluster_diagnostics.recent_failures(root, 45055310117)
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 45055310116,
                        "tier": "model_sanity",
                        "model": "glm-5.3",
                        "codes": ["missing_triton_kernels", "python_import"],
                    }
                ],
            )

        with tempfile.TemporaryDirectory() as legacy_root:
            root = Path(legacy_root)
            (root / "sglang/logs/sglang-for-sail").mkdir(parents=True)
            legacy_dir = (
                root / "sglang-for-sail/45014946019-1/fast_sanity/fixture-loader"
            )
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "index.json").write_text("{}")
            (legacy_dir / "launcher.log").write_text(
                "ImagePullBackOff failed to pull image\n"
            )
            records = recipe_cluster_diagnostics.recent_failures(root, 45055310117)
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 45014946019,
                        "tier": "fast_sanity",
                        "model": "fixture-loader",
                        "codes": ["image_pull"],
                    }
                ],
            )

        for layout in ("sglang/logs/sglang-for-sail", "sglang-for-sail"):
            for link_level in ("tier", "model", "index", "log"):
                with (
                    self.subTest(layout=layout, link_level=link_level),
                    tempfile.TemporaryDirectory() as outer_tmp,
                ):
                    outer = Path(outer_tmp)
                    root = outer / "archive"
                    outside = outer / "outside"
                    outside_model = outside / "fixture-loader"
                    outside_model.mkdir(parents=True)
                    (outside_model / "index.json").write_text("{}")
                    (outside_model / "launcher.log").write_text(
                        "ImagePullBackOff failed to pull image\n"
                    )
                    run_dir = root / layout / "775-1"
                    if link_level == "tier":
                        run_dir.mkdir(parents=True)
                        (run_dir / "fast_sanity").symlink_to(outside)
                    elif link_level == "model":
                        (run_dir / "fast_sanity").mkdir(parents=True)
                        (run_dir / "fast_sanity/fixture-loader").symlink_to(
                            outside_model
                        )
                    elif link_level == "index":
                        model_dir = run_dir / "fast_sanity/fixture-loader"
                        model_dir.mkdir(parents=True)
                        (model_dir / "index.json").symlink_to(
                            outside_model / "index.json"
                        )
                        (model_dir / "launcher.log").write_text(
                            "ImagePullBackOff failed to pull image\n"
                        )
                    else:
                        model_dir = run_dir / "fast_sanity/fixture-loader"
                        model_dir.mkdir(parents=True)
                        (model_dir / "index.json").write_text("{}")
                        (model_dir / "launcher.log").symlink_to(
                            outside_model / "launcher.log"
                        )
                    self.assertEqual(
                        recipe_cluster_diagnostics.recent_failures(root, 776), []
                    )

        for layout in ("sglang/logs/sglang-for-sail", "sglang-for-sail"):
            for non_regular in ("dir", "fifo"):
                if non_regular == "fifo" and not hasattr(os, "mkfifo"):
                    continue
                with (
                    self.subTest(layout=layout, non_regular=non_regular),
                    tempfile.TemporaryDirectory() as outer_tmp,
                ):
                    root = Path(outer_tmp) / "archive"
                    model_dir = root / layout / "775-1/fast_sanity/fixture-loader"
                    model_dir.mkdir(parents=True)
                    (model_dir / "index.json").write_text("{}")
                    log_path = model_dir / "launcher.log"
                    if non_regular == "dir":
                        log_path.mkdir()
                    else:
                        os.mkfifo(log_path)
                    self.assertEqual(
                        recipe_cluster_diagnostics.recent_failures(root, 776), []
                    )

        # Transient OSError while listing a candidate parent falls back cleanly.
        with tempfile.TemporaryDirectory() as outer_tmp:
            outer = Path(outer_tmp)
            primary = outer / "external"
            fallback = outer / "retained"
            blocked_parent = primary / "sglang/logs/sglang-for-sail"
            blocked_parent.mkdir(parents=True)
            legacy_dir = fallback / "sglang-for-sail/774-1/fast_sanity/fixture-loader"
            legacy_dir.mkdir(parents=True)
            (legacy_dir / "index.json").write_text("{}")
            (legacy_dir / "launcher.log").write_text("ImagePullBackOff failed\n")
            real_iterdir = Path.iterdir

            def flaky_iterdir(self_path):
                if self_path == blocked_parent:
                    raise PermissionError("transient nfs error")
                return real_iterdir(self_path)

            with patch.object(
                Path, "iterdir", autospec=True, side_effect=flaky_iterdir
            ):
                records = recipe_cluster_diagnostics.recent_failures(
                    primary, 776, fallback_root=fallback
                )
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 774,
                        "tier": "fast_sanity",
                        "model": "fixture-loader",
                        "codes": ["image_pull"],
                    }
                ],
            )


class RuntimeImageAndPrebuiltModeTest(unittest.TestCase):
    def test_rejects_illegal_tags_digests_and_cross_repo_injection(self):
        import recipe_image

        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        for bad_tag in (
            "evil.example/sglang:nightly",
            "team/sglang:nightly",
            "nightly@sha256:" + "a" * 64,
            "../escape",
            "-flag",
            ".hidden",
            "has space",
            "t" * 129,
        ):
            with self.subTest(bad_tag=bad_tag):
                with self.assertRaises(ValueError):
                    recipe_image.resolve_target(env, image_tag=bad_tag)
        for bad_digest in (
            "sha256:short",
            "sha256:" + "A" * 64,
            "evil.example/sglang@sha256:" + "a" * 64,
        ):
            with self.subTest(bad_digest=bad_digest):
                with self.assertRaises(ValueError):
                    recipe_image.resolve_target(env, image_digest=bad_digest)
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(
                {**env, "PPU_CI_RECIPE_IMAGE_REPO": "evil.example/sglang"},
                image_tag="nightly-20261122",
            )
        with self.assertRaises(ValueError):
            recipe_image.verify_pullable_image_id(
                "docker-pullable://evil.example/sglang@sha256:" + "b" * 64,
                env,
                expected_repo="registry.internal/team/sglang",
            )
        with self.assertRaises(ValueError):
            recipe_image.verify_pullable_image_id(
                "docker-pullable://registry.internal/team/sglang@sha256:" + "b" * 64,
                env,
                expected_repo="registry.internal/team/sglang",
                expected_digest="sha256:" + "c" * 64,
            )

    def test_resolves_tag_and_digest_and_verifies_docker_pull(self):
        import recipe_image

        digest = "sha256:" + "e" * 64
        image_id = "sha256:" + "f" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_IMAGE_REPO": "registry.internal/team/sglang-nightly",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        tag_res = recipe_image.resolve_target(env, image_tag="nightly-20261122")
        self.assertEqual(
            tag_res["pull_ref"],
            "registry.internal/team/sglang-nightly:nightly-20261122",
        )
        self.assertEqual(
            tag_res["expected_repo"], "registry.internal/team/sglang-nightly"
        )
        self.assertEqual(tag_res["expected_digest"], "")
        self.assertEqual(len(tag_res["image_key"]), 64)

        dig_res = recipe_image.resolve_target(
            env, image_tag="nightly-20261122", image_digest=digest
        )
        self.assertEqual(
            dig_res["pull_ref"],
            f"registry.internal/team/sglang-nightly@{digest}",
        )
        self.assertEqual(dig_res["expected_digest"], digest)

        pub = recipe_image.verify_pullable_image_id(
            f"docker-pullable://registry.internal/team/sglang-nightly@{digest}",
            env,
            expected_repo="registry.internal/team/sglang-nightly",
            expected_digest=digest,
        )
        self.assertEqual(pub, f"@{digest}")
        self.assertNotIn("registry.internal", pub)

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            calls_log = root / "docker-calls.log"
            docker = bin_dir / "docker"
            docker.write_text(
                f"""#!/bin/bash
echo "$*" >> "{calls_log}"
if [[ "$1" == "pull" ]]; then
  echo "Digest: {digest}"
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  if [[ "$*" == *"{{.Id}}"* ]]; then
    echo "{image_id}"
    exit 0
  fi
  if [[ "$*" == *"RepoDigests"* ]]; then
    echo "registry.internal/team/sglang-nightly@{digest}"
    exit 0
  fi
fi
exit 1
""",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            old_path = os.environ["PATH"]
            try:
                os.environ["PATH"] = f"{bin_dir}:{old_path}"
                pulled = recipe_image.docker_pull_and_verify(
                    env,
                    root / "pull.log",
                    image_tag="nightly-20261122",
                    image_digest=digest,
                )
            finally:
                os.environ["PATH"] = old_path
            self.assertEqual(pulled["image_id"], image_id)
            self.assertEqual(pulled["public_digest"], f"@{digest}")
            self.assertIn(
                f"pull registry.internal/team/sglang-nightly@{digest}",
                calls_log.read_text(),
            )

    def test_prebuilt_image_evidence_requires_redacted_digest_and_sglang_version(self):
        base = {
            **fast_result(),
            "route": "prebuilt-image",
            "runtime_versions": {
                "sglang": "0.5.23+sail",
                "sgl_kernel": "0.3.1",
                "torch": "2.13.0",
            },
        }
        validate(base)
        with self.assertRaises(ValueError):
            validate(
                {
                    **base,
                    "runtime_image": "private.internal/team/sglang@sha256:" + "d" * 64,
                }
            )
        without_versions = {k: v for k, v in base.items() if k != "runtime_versions"}
        with self.assertRaises(ValueError):
            validate(without_versions)
        with self.assertRaises(ValueError):
            validate({**base, "runtime_versions": {"torch": "2.13.0"}})
        with self.assertRaises(ValueError):
            validate({**base, "runtime_versions": {"sglang": "/private/path"}})
        # PEP 440 local suffixes containing domains or IPv4 addresses must fail closed.
        for bad_ver in (
            "0.5.23+registry.internal",
            "0.5.23+10.1.2.3",
            "0.5.23+corp.example.com",
        ):
            with self.subTest(bad_ver=bad_ver):
                with self.assertRaises(ValueError):
                    validate({**base, "runtime_versions": {"sglang": bad_ver}})

    def test_recipe_image_does_not_fallback_to_legacy_runtime_image(self):
        import recipe_image

        legacy_only = {
            "PPU_CI_RUNTIME_IMAGE": "registry.internal/legacy/single-card:v1",
        }
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(legacy_only)
        with self.assertRaises(ValueError):
            recipe_image.resolve_target(legacy_only, image_tag="nightly-20261122")

    def test_docker_pull_handles_multiple_repo_digests(self):
        import recipe_image

        older_digest = "sha256:" + "3" * 64
        pulled_digest = "sha256:" + "2" * 64
        image_id = "sha256:" + "f" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
            + "a" * 64,
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            docker = bin_dir / "docker"
            docker.write_text(
                f"""#!/bin/bash
if [[ "$1" == "pull" ]]; then
  if [[ "${{OMIT_PULL_DIGEST:-0}}" != "1" ]]; then
    echo "Digest: {pulled_digest}"
  fi
  exit 0
fi
if [[ "$1" == "image" && "$2" == "inspect" ]]; then
  if [[ "$*" == *"{{.Id}}"* ]]; then
    echo "{image_id}"
    exit 0
  fi
  if [[ "$*" == *"RepoDigests"* ]]; then
    printf '%s\\n%s\\n' \\
      "registry.internal/team/sglang@{older_digest}" \\
      "registry.internal/team/sglang@{pulled_digest}"
    exit 0
  fi
fi
exit 1
""",
                encoding="utf-8",
            )
            docker.chmod(0o755)
            old_path = os.environ["PATH"]
            try:
                os.environ["PATH"] = f"{bin_dir}:{old_path}"
                # Tag override must pick freshly pulled digest, not stale first entry.
                pulled_tag = recipe_image.docker_pull_and_verify(
                    env, root / "pull-tag.log", image_tag="nightly-20261122"
                )
                self.assertEqual(pulled_tag["public_digest"], f"@{pulled_digest}")
                # Explicit digest matching second RepoDigests entry must succeed.
                pulled_pin = recipe_image.docker_pull_and_verify(
                    env,
                    root / "pull-pin.log",
                    image_tag="nightly-20261122",
                    image_digest=pulled_digest,
                )
                self.assertEqual(pulled_pin["public_digest"], f"@{pulled_digest}")
                # Ambiguous multi-RepoDigests without pull Digest line must fail closed.
                os.environ["OMIT_PULL_DIGEST"] = "1"
                with self.assertRaises(ValueError):
                    recipe_image.docker_pull_and_verify(
                        env, root / "pull-ambig.log", image_tag="nightly-20261122"
                    )
            finally:
                os.environ.pop("OMIT_PULL_DIGEST", None)
                os.environ["PATH"] = old_path

    def test_checkout_digest_rejects_mutated_or_untracked_recipe_files(self):
        with tempfile.TemporaryDirectory() as raw_root:
            repo = Path(raw_root) / "repo"
            repo.mkdir()
            policy = repo / "test/ppu/policy/models/demo.yaml"
            policy.parent.mkdir(parents=True)
            policy.write_text("max_tokens: 16\n", encoding="utf-8")
            git_env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "Test",
                "GIT_AUTHOR_EMAIL": "test@example.com",
                "GIT_COMMITTER_NAME": "Test",
                "GIT_COMMITTER_EMAIL": "test@example.com",
            }
            subprocess.run(["git", "init", "-q"], cwd=repo, env=git_env, check=True)
            subprocess.run(["git", "add", "."], cwd=repo, env=git_env, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "init"], cwd=repo, env=git_env, check=True
            )
            sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=repo, text=True
            ).strip()
            bundle = REPO_ROOT / "scripts/ci/ppu/recipe_bundle.py"

            # Clean checkout matches committed git blobs.
            clean = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertEqual(clean.returncode, 0, clean.stderr)
            self.assertEqual(len(clean.stdout.strip()), 64)

            # Mutating a tracked policy file on disk must fail closed.
            policy.write_text("max_tokens: 32\n", encoding="utf-8")
            mutated = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(mutated.returncode, 0)

            # Restoring tracked file but adding an untracked file under test/ppu/ must fail closed.
            policy.write_text("max_tokens: 16\n", encoding="utf-8")
            (repo / "test/ppu/extra.yaml").write_text("x: 1\n", encoding="utf-8")
            untracked = subprocess.run(
                [sys.executable, "-B", str(bundle), "checkout-digest", sha],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(untracked.returncode, 0)

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_cluster_transport_prebuilt_image_mode_skips_wheels_and_exports_fingerprint(
        self,
    ):
        digest = "sha256:" + "e" * 64
        tree_sha = "1" * 64
        source_sha = "a" * 40
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            for folder in (staging, retained, tools, backend):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            _copy_policy_inputs(workspace)
            (scripts / "recipe_bundle.py").write_text(
                f"import sys\nif sys.argv[1] == 'checkout-digest': print('{tree_sha}')\n"
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": "c" * 64,
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (workspace / "versions.json").write_text(
                json.dumps({"sglang": "0.5.23+sail", "torch": "2.13.0"})
            )
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {CI_INFRA_PIN};; '
                f"*) echo {source_sha};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "fixture-loader",
                "RECIPE_PPU_COUNT": "2",
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": source_sha,
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang@sha256:"
                + "a" * 64,
                "PPU_CI_RUNTIME_IMAGE_TAG": "nightly-20261122",
                "PPU_CI_RUNTIME_IMAGE_DIGEST": digest,
                "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            }

            def simulate(outputs, worker_env, job_log_dir):
                self.assertEqual(
                    outputs["image"], f"registry.internal/team/sglang@{digest}"
                )
                self.assertEqual(worker_env["PPU_CI_SKIP_WHEEL_INSTALL"], "true")
                self.assertEqual(worker_env["PPU_CI_RECIPE_TREE_SHA256"], tree_sha)
                worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                (worker_art / "results").mkdir(parents=True, exist_ok=True)
                shutil.copy2(
                    workspace / "fixture.json", worker_art / "results/summary.json"
                )
                shutil.copy2(
                    workspace / "versions.json",
                    worker_art / "runtime-versions.json",
                )
                (job_log_dir / "monitor.log").write_text("ok\n", encoding="utf-8")
                (job_log_dir / "pod-status-worker-0.json").write_text(
                    kube_content, encoding="utf-8"
                )
                return "success", "succeeded"

            prep_proc, outputs, fin_proc, job_summary = _run_prepare_then_finalize(
                scripts,
                workspace,
                export_env,
                simulate_cluster=simulate,
                queue_seconds="5",
            )
            self.assertEqual(
                prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
            )
            self.assertEqual(fin_proc.returncode, 0, fin_proc.stdout + fin_proc.stderr)
            public_record = json.loads(
                (workspace / "ppu-public/recipe.json").read_text()
            )
            self.assertEqual(public_record["route"], "prebuilt-image")
            self.assertEqual(public_record["runtime_image"], f"@{digest}")
            self.assertEqual(
                public_record["runtime_versions"],
                {"sglang": "0.5.23+sail", "torch": "2.13.0"},
            )
            self.assertNotIn(
                "registry.internal",
                (workspace / "ppu-public/recipe.json").read_text()
                + job_summary.read_text()
                + _strip_mask_commands(prep_proc.stdout)
                + prep_proc.stderr
                + fin_proc.stdout
                + fin_proc.stderr,
            )

    def test_nightly_workflow_has_no_plaintext_runtime_image_and_exposes_safe_inputs(
        self,
    ):
        import yaml

        path = REPO_ROOT / ".github/workflows/nightly-test-ppu.yml"
        raw = path.read_text(encoding="utf-8")
        self.assertNotIn("docker_" + "test/sglang", raw)
        self.assertNotIn("runtime_image:", raw)
        workflow = yaml.load(raw, Loader=yaml.BaseLoader)
        dispatch_inputs = workflow["on"]["workflow_dispatch"]["inputs"]
        for key in (
            "target_ref",
            "model_filter",
            "image_tag",
            "image_digest",
            "skip_wheel_build",
            "hardware_filter",
        ):
            self.assertIn(key, dispatch_inputs)
            default = str(dispatch_inputs[key].get("default", ""))
            self.assertNotIn(":", default)
            self.assertNotIn("docker_", default)
        call_inputs = workflow["on"]["workflow_call"]["inputs"]
        for key in (
            "ref",
            "target_ref",
            "model_filter",
            "image_tag",
            "image_digest",
            "skip_wheel_build",
            "hardware_filter",
        ):
            self.assertIn(key, call_inputs)
            default = str(call_inputs[key].get("default", ""))
            self.assertNotIn(":", default)
            self.assertNotIn("docker_", default)
        expected_secrets = (
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        )
        call_secrets = workflow["on"]["workflow_call"]["secrets"]
        pr_workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        pr_fast_secrets = pr_workflow["jobs"]["ppu-fast-sanity"]["secrets"]
        for secret_key in expected_secrets:
            self.assertEqual(
                str(call_secrets[secret_key].get("required", "")).lower(), "false"
            )
            self.assertEqual(
                pr_fast_secrets[secret_key], f"${{{{ secrets.{secret_key} }}}}"
            )
        for job_name in (
            "recipe-sanity",
            "recipe-sanity-810e",
            "recipe-sanity-multinode",
        ):
            job_obj = workflow["jobs"][job_name]
            job_env = job_obj["env"]
            steps_by_id = {s["id"]: s for s in job_obj["steps"] if "id" in s}
            prep_env = steps_by_id["prepare"]["env"]
            fin_env = steps_by_id["finalize"]["env"]
            for secret_key in expected_secrets:
                # Secrets must stay off job-level env so cluster-run USER_ENV_JSON never injects them into Pods.
                self.assertNotIn(secret_key, job_env, f"{job_name}.env.{secret_key}")
                expected_expr = f"${{{{ secrets.{secret_key} }}}}"
                self.assertEqual(prep_env[secret_key], expected_expr)
                self.assertEqual(fin_env[secret_key], expected_expr)
            for tag_key in ("PPU_CI_RUNTIME_IMAGE_TAG", "PPU_CI_RUNTIME_IMAGE_DIGEST"):
                self.assertNotIn(tag_key, job_env, f"{job_name}.env.{tag_key}")
                self.assertIn(tag_key, prep_env)

    def test_nightly_model_sanity_throttles_concurrency(self):
        import yaml

        workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        strategy = workflow["jobs"]["recipe-sanity"]["strategy"]
        self.assertEqual(
            strategy["max-parallel"],
            "${{ (inputs.tier == 'fast_sanity' || inputs.tier == 'light_perf') && 8 || 4 }}",
        )
        self.assertIn(
            "(inputs.tier == 'light_perf' || inputs.tier == 'fast_sanity') && 180",
            workflow["jobs"]["recipe-sanity"]["timeout-minutes"],
        )
        strategy_810e = workflow["jobs"]["recipe-sanity-810e"]["strategy"]
        self.assertEqual(
            strategy_810e["max-parallel"],
            "${{ (inputs.tier == 'fast_sanity' || inputs.tier == 'light_perf' || inputs.tier == 'ppu_unit_test') && 4 || 2 }}",
        )
        self.assertIn(
            "(inputs.tier == 'light_perf' || inputs.tier == 'fast_sanity') && 180",
            workflow["jobs"]["recipe-sanity-810e"]["timeout-minutes"],
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity-multinode"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 195 || 360 }}",
        )
        conc_group = workflow["concurrency"]["group"]
        self.assertIn("sglang-ppu-nightly-m890", conc_group)
        self.assertIn("sglang-ppu-nightly-810e", conc_group)
        self.assertIn("sglang-ppu-nightly-invalid-", conc_group)
        self.assertNotIn(
            "recipe-sanity-810e", workflow["jobs"]["recipe-sanity-multinode"]["needs"]
        )

    def test_ppu_workflows_declare_minimal_secrets_and_fork_checkout_policy(self):
        import yaml

        expected_secrets = {
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        }
        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        call_secrets = pr_wf["on"]["workflow_call"]["secrets"]
        self.assertEqual(set(call_secrets.keys()), expected_secrets)
        for key, cfg in call_secrets.items():
            self.assertEqual(str(cfg.get("required", "")).lower(), "false", key)
            self.assertFalse(key.startswith("PPU_CI_NOTIFY_"))

        expected_counts = {"pr-test-ppu.yml": 3, "nightly-test-ppu.yml": 5}
        for filename, expected_candidate_count in expected_counts.items():
            wf = yaml.load(
                (REPO_ROOT / ".github/workflows" / filename).read_text(
                    encoding="utf-8"
                ),
                Loader=yaml.BaseLoader,
            )
            candidate_count = 0
            for job_id, job in wf["jobs"].items():
                for step in job.get("steps", []):
                    if not str(step.get("uses", "")).startswith("actions/checkout"):
                        continue
                    with_cfg = step.get("with") or {}
                    repo_expr = str(with_cfg.get("repository", ""))
                    if "github.event.pull_request.head.repo.full_name" in repo_expr:
                        candidate_count += 1
                        self.assertEqual(
                            str(with_cfg.get("persist-credentials", "")).lower(),
                            "false",
                            f"{filename}:{job_id}",
                        )
                        self.assertEqual(
                            with_cfg.get("allow-unsafe-pr-checkout"),
                            "${{ github.event_name == 'pull_request_target' }}",
                            f"{filename}:{job_id}",
                        )
                    else:
                        self.assertNotIn(
                            "allow-unsafe-pr-checkout",
                            with_cfg,
                            f"{filename}:{job_id}",
                        )
            self.assertEqual(candidate_count, expected_candidate_count, filename)


def _sample_sglang_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sglang", allow_abbrev=False)
    for flag in (
        "--model-path",
        "--tokenizer-path",
        "--served-model-name",
        "--host",
        "--port",
        "--tp-size",
        "--tensor-parallel-size",
        "--dp-size",
        "--data-parallel-size",
        "--pp-size",
        "--pipeline-parallel-size",
        "--ep-size",
        "--expert-parallel-size",
        "--ep",
        "--attn-dp-size",
        "--attention-data-parallel-size",
        "--attn-cp-size",
        "--attention-context-parallel-size",
        "--moe-dense-tp-size",
        "--page-size",
        "--mem-fraction-static",
        "--chunked-prefill-size",
        "--max-prefill-tokens",
        "--max-running-requests",
        "--context-length",
        "--cuda-graph-max-bs-decode",
        "--dtype",
        "--kv-cache-dtype",
        "--attention-backend",
        "--prefill-attention-backend",
        "--decode-attention-backend",
        "--dsa-prefill-backend",
        "--dsa-decode-backend",
        "--dsv4-prefill-backend",
        "--moe-a2a-backend",
        "--deepep-mode",
        "--moe-runner-backend",
        "--tool-call-parser",
        "--reasoning-parser",
        "--speculative-algorithm",
        "--speculative-num-steps",
        "--speculative-eagle-topk",
        "--speculative-num-draft-tokens",
        "--speculative-draft-model-quantization",
        "--linear-attn-prefill-backend",
        "--linear-attn-decode-backend",
        "--linear-attn-verify-backend",
        "--mamba-ssm-dtype",
        "--mamba-radix-cache-strategy",
        "--nnodes",
        "--node-rank",
        "--dist-init-addr",
        "--nccl-init-addr",
        "--dist-timeout",
        "--watchdog-timeout",
        "--disaggregation-mode",
        "--disaggregation-transfer-backend",
        "--disaggregation-ib-device",
        "--disaggregation-bootstrap-port",
        "--disaggregation-decode-allocation-policy",
        "--disaggregation-decode-host-receive-threshold",
        "--base-gpu-id",
        "--gpu-id-step",
        "--moe-dp-size",
        "--moe-data-parallel-size",
        "--dcp-size",
        "--decode-context-parallel-size",
        "--shared-experts-tp-size",
        "--decoupled-spec-role",
        "--scheduler-recv-interval",
        "--hicache-write-policy",
        "--hicache-storage-backend",
        "--api-key",
        "--admin-api-key",
        "--ssl-keyfile",
        "--ssl-certfile",
        "--ssl-ca-certs",
        "--ssl-keyfile-password",
        "--load-format",
        "--json-model-override-args",
        "--engram-config",
        "--cp-strategy",
        "--schedule-policy",
        "--load-balance-method",
        "--quantization",
        "--speculative-attention-mode",
        "--num-continuous-decode-steps",
        "--cuda-graph-backend-prefill",
        "--fp8-gemm-backend",
        "--soft-watchdog-timeout",
        "--speculative-dspark-block-size",
        "--stream-interval",
        "--decode-log-interval",
        "--log-level",
        "--tokenizer-worker-num",
        "--linear-attn-backend",
        "--pp-async-batch-depth",
        "--max-total-tokens",
        "--weight-loader-prefetch-num-threads",
        "--dcp-comm-backend",
        "--disaggregation-decode-extra-slots",
        "--dsv4-attn-backend",
        "--max-mamba-cache-size",
        "--mm-feature-transport",
        "--model-loader-extra-config",
        "--speculative-draft-attention-backend",
        "--speculative-draft-model-path",
        "--swa-full-tokens-ratio",
    ):
        parser.add_argument(flag)
    for bflag in (
        "--trust-remote-code",
        "--no-trust-remote-code",
        "--disable-custom-all-reduce",
        "--disable-shared-experts-fusion",
        "--disable-prefill-cuda-graph",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--enable-metrics",
        "--enable-dp-lm-head",
        "--ple-offload-embedding",
        "--enable-prefill-cp",
        "--enable-deepseek-v4-fp4-indexer",
        "--enable-kv-cache-sharding",
        "--enable-overlap-schedule",
        "--enable-multi-layer-eagle",
        "--min-free-slots-delay",
        "--enable-pd-role-switch",
        "--enable-pdmux",
        "--enable-hisparse",
        "--disaggregation-decode-enable-radix-cache",
        "--enable-hierarchical-cache",
        "--enforce-disable-flashinfer-allreduce-fusion",
        "--speculative-use-block-verification",
        "--weight-loader-prefetch-checkpoints",
        "--enable-linear-replayssm-spec",
        "--disable-decode-cuda-graph",
        "--enable-cache-report",
        "--enable-decoder-swa-bounded-replay",
        "--enable-request-time-stats-logging",
        "--enable-shared-experts-attn-tp",
        "--enable-w4a4-mxfp4-megamoe",
    ):
        parser.add_argument(bflag, action="store_true")
    return parser


class PresetCatalogContractTest(unittest.TestCase):
    def test_pd_only_excludes_baseline_and_standalone_multi_node(self):
        doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        doc["variants"] = {"default": {**doc["variants"]["default"], "pd_only": True}}
        doc["presets"] = {k: doc["presets"][k] for k in ("pd_prefill", "pd_decode")}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "roles.yaml"
            path.write_text(yaml.safe_dump(doc))
            self.assertCountEqual(
                [e["preset"] for e in iter_recipe_catalog_entries(path)],
                ["pd_prefill", "pd_decode"],
            )
            with self.assertRaisesRegex(ValidationError, "select pd_prefill"):
                resolve_recipe(path)

            standalone = _load_yaml(
                FIXTURE_ROOT / "test/ppu/recipes/fixture/legacy.yaml"
            )
            variant = standalone["variants"]["w8a8_810e"]
            variant["topology"].update(kind="multi_node", nodes=2)
            variant["extra_args"] = [
                "--tp-size",
                "32",
                "--attn-dp-size",
                "2",
            ]
            path.write_text(yaml.safe_dump(standalone))
            prefill = resolve_recipe(path, variant="w8a8_810e")
            self.assertEqual((prefill["nodes"], prefill["devices_per_node"]), (2, 16))
            self.assertEqual((prefill["tp_size"], prefill["attn_dp_size"]), (32, 2))
            self.assertNotIn("--disaggregation-mode", prefill["flags"])

    def test_required_local_assets_for_default_and_quantized_variants(self):
        doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/legacy.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "local.yaml"
            mapping = Path(tmp) / "assets.yaml"
            for name, variant in doc["variants"].items():
                with self.subTest(variant=name):
                    variant["requires_assets_map"] = True
                    path.write_text(yaml.safe_dump(doc))
                    with self.assertRaisesRegex(
                        ValidationError, "requires local asset mapping"
                    ):
                        resolve_recipe(path, variant=name)
                    asset = variant.get("assets", doc["ppu"]["assets"])["model"]
                    mapping.write_text(yaml.safe_dump({asset: "/models/local"}))
                    plan = resolve_recipe(path, variant=name, assets_map_path=mapping)
                    self.assertEqual(plan["resolved_model"], "/models/local")

    def test_authoring_guide_and_catalog_render_stay_in_sync(self):
        self.assertTrue(DEFAULT_AUTHORING_DOC.is_file())
        authoring = DEFAULT_AUTHORING_DOC.read_text(encoding="utf-8")
        self.assertEqual(_scan_text(authoring, context="test/ppu/AUTHORING.md"), [])
        for required_token in (
            "[README.md](README.md)",
            "`zhenwu_m890`",
            "`zhenwu_810e`",
            "`prefill`",
            "`decode`",
            "`decode_ep`",
            "`pd_prefill` + `pd_decode`",
            "`{master_addr}`",
            "`{master_port}`",
            "`{node_rank}`",
            "`{kv_ip}`",
            "`{kv_port}`",
            "`{ib_devices}`",
            "`SGLANG_HOST_IP`",
        ):
            self.assertIn(required_token, authoring)

        matrix = render_ci_matrix_markdown()
        self.assertIn("[AUTHORING.md](AUTHORING.md)", matrix)
        self.assertIn(
            "## Registered Serving Presets (Benchmark & Disagg Catalog)", matrix
        )
        _, catalog_section = matrix.split(
            "## Registered Serving Presets (Benchmark & Disagg Catalog)", 1
        )
        for path in (FIXTURE_ROOT / "test/ppu/recipes").rglob("*.yaml"):
            self.assertIn(f"`{path.name}`", catalog_section)
        self.assertIn("`multi_node_ep` (4x8)", catalog_section)
        self.assertIn("`pd_disagg` (prefill)", catalog_section)
        self.assertIn("`pd_disagg` (decode)", catalog_section)
        self.assertIn("| — (baseline) |", catalog_section)
        self.assertNotIn("`default` (baseline)", catalog_section)
        self.assertNotIn("| `fast_sanity` |", catalog_section)
        self.assertNotIn("| `model_sanity` |", catalog_section)

    def test_rejects_ci_tier_names_as_preset_slots(self):
        self.assertTrue(
            {"fast_sanity", "model_sanity"}.isdisjoint(ALLOWED_PRESET_SLOTS)
        )
        base = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml")
        for bad_slot in ("fast_sanity", "model_sanity"):
            doc = copy.deepcopy(base)
            doc["presets"] = {bad_slot: {"args": ["--mem-fraction-static", "0.85"]}}
            with self.assertRaisesRegex(
                ValidationError, rf"unknown preset slot '{bad_slot}'"
            ):
                validate_serving_recipe_structure(doc, context="bad_preset_slot")

    def test_resolved_diff_reads_legacy_base_preset_slots_while_rejecting_head(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            head_dir = root / "head"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(FIXTURE_ROOT / "test/ppu", head_dir / "test/ppu")

            base_rec_path = base_dir / "test/ppu/recipes/fixture/legacy.yaml"
            base_rec = _load_yaml(base_rec_path)
            w8a8_args = list(base_rec["variants"]["w8a8_810e"]["extra_args"])
            self.assertEqual(w8a8_args[-1], "--cuda-graph-backend-prefill=disabled")
            base_rec["presets"] = {
                tier: {
                    "hardware": "zhenwu_810e",
                    "variants": ["w8a8_810e"],
                    "args": ["--cuda-graph-backend-prefill=disabled"],
                }
                for tier in ("fast_sanity", "model_sanity")
            }
            base_rec_path.write_text(
                yaml.safe_dump(base_rec, sort_keys=False), encoding="utf-8"
            )

            base_pol_path = (
                base_dir / "test/ppu/policy/models/fixture-legacy-810e-w8a8.yaml"
            )
            base_pol = _load_yaml(base_pol_path)
            base_pol["tiers"]["fast_sanity"]["preset"] = "fast_sanity"
            for stage in base_pol["tiers"]["model_sanity"]["stages"]:
                stage["preset"] = "model_sanity"
            base_pol_path.write_text(
                yaml.safe_dump(base_pol, sort_keys=False), encoding="utf-8"
            )

            diff_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=head_dir,
                only_when_changed=True,
            )
            self.assertNotIn("<unresolved:", diff_md)
            self.assertNotIn("`invalid`", diff_md)
            self.assertNotIn("legacy.yaml (default, zhenwu_m890, baseline)", diff_md)
            self.assertNotIn("policy:fixture-legacy-810e-w8a8", diff_md)
            self.assertIn("legacy.yaml (w8a8_810e, zhenwu_810e, fast_sanity)", diff_md)
            self.assertIn("legacy.yaml (w8a8_810e, zhenwu_810e, model_sanity)", diff_md)
            self.assertIn("legacy.yaml (w8a8_810e, zhenwu_810e, baseline)", diff_md)

            bad_head = root / "bad_head"
            shutil.copytree(base_dir / "test/ppu", bad_head / "test/ppu")
            with self.assertRaisesRegex(
                ValidationError, r"unknown preset slot '(fast_sanity|model_sanity)'"
            ):
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=bad_head,
                    only_when_changed=False,
                )

    def test_preset_flags_and_environment_do_not_leak_to_siblings(self):
        doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        simulated = {
            "SGLANG_SIMULATE_ACC_LEN": "2.76",
            "SGLANG_SIMULATE_ACC_METHOD": "match-expected",
            "SGLANG_SIMULATE_ACC_TOKEN_MODE": "real-draft-token",
        }
        doc["presets"]["decode_ep"]["env"] = simulated
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "presets.yaml"
            path.write_text(yaml.safe_dump(doc))
            for entry in iter_recipe_catalog_entries(path):
                plan = entry["resolved"]
                if entry["preset"] == "decode_ep":
                    self.assertLessEqual(simulated.items(), plan["server_env"].items())
                else:
                    self.assertTrue(simulated.keys().isdisjoint(plan["server_env"]))
                flags = plan["flags"]
                self.assertEqual(flags.count("--watchdog-timeout"), 1)
                self.assertEqual(
                    flags[flags.index("--watchdog-timeout") + 1],
                    "24000" if entry["preset"] == "prefill" else "3600",
                )

    def test_catalog_expands_only_compatible_variants_and_presets(self):
        glm_path = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        doc = _load_yaml(glm_path)
        entries = iter_recipe_catalog_entries(glm_path)
        expected = []
        for name, variant in doc["variants"].items():
            expected.append((name, None, variant["hardware"]))
            for preset, definition in doc["presets"].items():
                if name in definition["variants"]:
                    expected.append((name, preset, variant["hardware"]))
        self.assertEqual(
            [(e["variant"], e["preset"], e["hardware"]) for e in entries], expected
        )
        report = validate_paths(
            [glm_path],
            sglang_parser_mode="required",
            parser=_sample_sglang_parser(),
        )
        self.assertTrue(report["parser_checked"])
        self.assertEqual(report["checked_combinations"], len(entries))

        for name, variant in doc["variants"].items():
            with self.subTest(variant=name):
                resolved = resolve_recipe(glm_path, variant=name)
                expected_identity = {**doc["ppu"], **variant}
                for key in (
                    "hf_model_id",
                    "served_name",
                    "topology",
                ):
                    self.assertEqual(resolved[key], expected_identity[key])
                self.assertEqual(
                    resolved["enabled_features"], doc["ppu"]["default_features"]
                )

        # Missing or empty variants on sglang recipes must fail closed.
        glm_doc = _load_yaml(glm_path)
        for bad_variants in ({}, None):
            bad = copy.deepcopy(glm_doc)
            bad["presets"] = {}
            if bad_variants is None:
                bad.pop("variants", None)
            else:
                bad["variants"] = bad_variants
            with self.assertRaisesRegex(
                ValidationError, "variants must be a non-empty mapping"
            ):
                validate_serving_recipe_structure(bad, context="bad_variants")

    def test_hardware_precision_binding_and_portable_bf16(self):
        qwen_path = FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml"
        qwen_doc = _load_yaml(qwen_path)
        qwen_entries = iter_recipe_catalog_entries(qwen_path, qwen_doc)
        self.assertEqual(
            [(e["variant"], e["preset"], e["hardware"]) for e in qwen_entries],
            [
                ("default", None, "zhenwu_m890"),
                ("bf16_810e", None, "zhenwu_810e"),
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            (root / "test/ppu/policy/models/fixture-loader-810e-bf16.yaml").unlink(
                missing_ok=True
            )
            small_bf16 = copy.deepcopy(qwen_doc)
            small_bf16["variants"] = {"default": {"precision": "bf16"}}
            small_bf16["model"]["base_args"] = list(
                qwen_doc["variants"]["default"]["extra_args"]
            )
            tp_idx = small_bf16["model"]["base_args"].index("--tp-size")
            small_bf16["model"]["base_args"][tp_idx + 1] = "2"
            small_bf16["hardware_overrides"] = {
                "zhenwu_810e": {"extra_args": ["--max-running-requests", "64"]}
            }
            small_bf16["presets"] = {
                "prefill": {
                    "hardware": "zhenwu_m890",
                    "args": ["--chunked-prefill-size", "8192"],
                },
                "decode": {
                    "hardware": "zhenwu_810e",
                    "args": ["--chunked-prefill-size", "2048"],
                },
            }
            rec_path = root / "test/ppu/recipes/fixture/loader.yaml"
            rec_path.write_text(yaml.safe_dump(small_bf16, sort_keys=False))

            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                report = validate_paths(
                    [rec_path],
                    sglang_parser_mode="required",
                    parser=_sample_sglang_parser(),
                )
                self.assertEqual(report["checked_combinations"], 4)
                decode_810e = resolve_recipe(rec_path, preset="decode")
                self.assertEqual(decode_810e["hardware"], "zhenwu_810e")
                self.assertIn("--max-running-requests", decode_810e["flags"])

                pol_path = root / "test/ppu/policy/models/fixture-loader.yaml"
                pol_810e = _load_yaml(pol_path)
                pol_810e["tiers"].pop("light_perf", None)
                pol_path.write_text(yaml.safe_dump(pol_810e, sort_keys=False))
                pol_810e["hardware"] = "zhenwu_810e"
                pol_810e["tiers"]["fast_sanity"]["preset"] = "decode"
                pol_810e["tiers"]["fast_sanity"]["pr_default"] = False
                (root / "test/ppu/policy/models/fixture-loader-810e.yaml").write_text(
                    yaml.safe_dump(pol_810e, sort_keys=False)
                )
                validate_policy_structure(pol_810e, context="pol_810e", base_dir=root)
                selected = {
                    m["model"]
                    for m in select("fast_sanity", "", hardware="zhenwu_m890")[
                        "include"
                    ]
                }
                self.assertIn("fixture-loader", selected)
                self.assertNotIn("fixture-loader-810e", selected)
                with self.assertRaisesRegex(
                    ValueError, "targets hardware 'zhenwu_810e'"
                ):
                    select("fast_sanity", "fixture-loader-810e", hardware="zhenwu_m890")

            # Cross-binding M890 with int8 or 810E with mxfp4/fp8 must fail closed.
            for hw, bad_prec in (
                ("zhenwu_m890", "w8a8_int8"),
                ("zhenwu_810e", "mxfp4"),
                ("zhenwu_810e", "fp8"),
            ):
                bad_var = copy.deepcopy(qwen_doc)
                bad_var["variants"]["default"] = {
                    "precision": bad_prec,
                    "hardware": hw,
                }
                with self.assertRaisesRegex(ValidationError, "only allows bf16 or"):
                    validate_serving_recipe_structure(bad_var, context="cross_bind")

            # Explicitly pinned BF16 variant rejects conflicting preset/policy hardware.
            pinned_m890 = copy.deepcopy(small_bf16)
            pinned_m890["variants"]["default"]["hardware"] = "zhenwu_m890"
            with self.assertRaisesRegex(
                ValidationError, "matches no compatible variant"
            ):
                validate_serving_recipe_structure(pinned_m890, context="orphan_810e")

    def test_policy_model_id_spoofing_variant_selection_and_shared_stage_presets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                spoof = _load_yaml(root / "test/ppu/policy/models/fixture-loader.yaml")
                spoof["model_id"] = "zai-org/GLM-5.3"
                spoof_path = root / "test/ppu/policy/models/spoof-qwen.yaml"
                spoof_path.write_text(yaml.safe_dump(spoof, sort_keys=False))
                with self.assertRaisesRegex(
                    ValidationError, "policy model_id 'zai-org/GLM-5.3' does not match"
                ):
                    validate_policy_structure(spoof, context="spoof", base_dir=root)
                with self.assertRaisesRegex(
                    ValidationError, "policy model_id 'zai-org/GLM-5.3' does not match"
                ):
                    select("fast_sanity", "")
                spoof_path.unlink()

                # Positive control: policy selecting fp8 variant on GLM-5.3.yaml.
                fp8_pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                fp8_pol["variant"] = "fp8"
                fp8_pol["tiers"] = {"fast_sanity": fp8_pol["tiers"]["fast_sanity"]}
                fp8_pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                fp8_pol_path.write_text(yaml.safe_dump(fp8_pol, sort_keys=False))
                validate_policy_structure(fp8_pol, context="fp8_pol", base_dir=root)
                fp8_res = resolve_recipe(
                    root / "test/ppu/recipes/zai-org/GLM-5.3.yaml",
                    policy_path=fp8_pol_path,
                    tier="fast_sanity",
                )
                self.assertEqual(fp8_res["model_id"], "zai-org/GLM-5.3")
                self.assertEqual(
                    fp8_res["hf_model_id"],
                    "T-HEAD/GLM-5.3-Quant-W-FP8-PerChannel-A-FP8-PerToken",
                )

                # Shared-server model_sanity stages must agree on preset.
                bad_ms = _load_yaml(
                    root / "test/ppu/policy/models/fixture-server-810e-w8a8.yaml"
                )
                shared = bad_ms["tiers"]["model_sanity"]
                self.assertEqual(shared["preset"], "dp_ep_low_latency")
                shared["stages"][1]["preset"] = "prefill"
                with self.assertRaisesRegex(
                    ValidationError, "all shared-server stages must agree on preset"
                ):
                    validate_policy_structure(bad_ms, context="bad_ms", base_dir=root)

    def test_recipe_boundary_and_redaction_counterexamples(self):
        base = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml")

        for bad_args, pattern in (
            (["--disable-radix-cache"], "framework runner owns --disable-radix-cache"),
            (["--enable-metrics"], "framework runner owns --enable-metrics"),
            (["--load-format", "dummy"], "framework runner owns --load-format"),
            (
                ["--model-path", "Qwen/Qwen3.8-27B"],
                "framework runner owns --model-path",
            ),
            (["--tp_size", "2"], "canonical hyphenated spelling"),
            (["--enable-dp-attention"], "deprecated flag --enable-dp-attention"),
            (["--mem-fraction-static", "0"], "--mem-fraction-static must be in"),
            (["--mem-fraction-static", "1.2"], "--mem-fraction-static must be in"),
            (["--mem-fraction-static", "nan"], "--mem-fraction-static must be in"),
            (
                ["--json-model-override-args", '{"num_hidden_layers": 2}'],
                "layer override must come from the test policy",
            ),
            (
                ["--disaggregation-ib-device", "mlx5_" + "bond_0"],
                "matched nic_device",
            ),
        ):
            with self.subTest(bad_args=bad_args):
                doc = copy.deepcopy(base)
                doc["model"]["base_args"] = [*doc["model"]["base_args"], *bad_args]
                with self.assertRaisesRegex(ValidationError, pattern):
                    validate_serving_recipe_structure(doc, context="bad_flag")

        for bad_env, pattern in (
            ({"SGLANG_USE_MODELSCOPE": "1"}, "must not be set in recipe"),
            ({"SGLANG_WARMUP_TIMEOUT": "3600"}, "must not be set in recipe"),
            ({"DG_USE_MOE_DYNAMIC_TILE": "1"}, "must be listed in ppu.external_env"),
            ({"DEEPEP_NUM_MAX_ICN_PEERS": "16"}, "must be listed in ppu.external_env"),
            ({"DEEPEP_UNKNOWN": "1"}, "does not match allowed prefixes"),
            ({"SGLANG_MODEL_DIR": "/" + "cpfs/models/demo"}, "matched local_path"),
        ):
            with self.subTest(bad_env=bad_env):
                doc = copy.deepcopy(base)
                doc["model"]["base_env"] = bad_env
                with self.assertRaisesRegex(ValidationError, pattern):
                    validate_serving_recipe_structure(doc, context="bad_env")

    def test_sglang_multinode_ep_and_parallelism_invariants(self):
        glm_path = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        test_ip_a = ".".join(("198", "51", "100", "10"))
        ep_res = resolve_recipe(glm_path, preset="decode_ep")
        self.assertEqual(ep_res["ppu_count"], 32)
        sub_flags, _ = substitute_validation_placeholders(
            ep_res["flags"],
            ep_res["server_env"],
            values={"master_addr": test_ip_a, "master_port": 29600, "node_rank": 3},
        )
        self.assertEqual(
            sub_flags[sub_flags.index("--dist-init-addr") + 1], f"{test_ip_a}:29600"
        )
        self.assertEqual(sub_flags[sub_flags.index("--node-rank") + 1], "3")
        validate_flags_with_parser(
            _sample_sglang_parser(), sub_flags, context="decode_ep_nondefault"
        )

        ipv6_doc = copy.deepcopy(glm_doc)
        ep_args = ipv6_doc["presets"]["decode_ep"]["args"]
        ep_args[ep_args.index("--dist-init-addr") + 1] = "[{master_addr}]:{master_port}"
        validate_serving_recipe_structure(ipv6_doc, context="ipv6_dist_init")

        # Counterexample 1: single_node smuggling multi-node or disagg flags.
        for bad_single_args, pat in (
            (["--nnodes", "4", "--node-rank", "0"], "must not set multi-node flag"),
            (["--disaggregation-mode", "prefill"], "must not set disaggregation flag"),
            (["--kv-transfer-config", "{}"], "must not set disaggregation flag"),
        ):
            bad = copy.deepcopy(glm_doc)
            bad["presets"]["prefill"]["args"] = bad_single_args
            with self.assertRaisesRegex(ValidationError, pat):
                validate_serving_recipe_structure(bad, context="bad_single")

        # Counterexample 2: omitting --tp-size 32 on 4x8 decode_ep yields tp=8 != 32.
        no_tp32 = copy.deepcopy(glm_doc)
        no_tp32["presets"]["decode_ep"].pop("tp", None)
        with self.assertRaisesRegex(ValidationError, "must be divisible|must match"):
            validate_serving_recipe_structure(no_tp32, context="no_tp32")

        # Counterexample 3: multi_node_ep without expert parallelism fails closed.
        no_ep = copy.deepcopy(glm_doc)
        ep_a = no_ep["presets"]["decode_ep"]["args"]
        idx_a2a = ep_a.index("--moe-a2a-backend")
        ep_a[idx_a2a + 1] = "none"
        with self.assertRaisesRegex(
            ValidationError, "requires effective expert parallelism"
        ):
            validate_serving_recipe_structure(no_ep, context="no_ep")

        # Counterexample 4: malformed --dist-init-addr (bare host, scheme, path).
        for bad_addr in (
            "{master_addr}",
            "http://{master_addr}:{master_port}",
            "{master_addr}:{master_port}/init",
        ):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--dist-init-addr") + 1] = bad_addr
            with self.assertRaisesRegex(
                ValidationError, "missing required placeholder|--dist-init-addr"
            ):
                validate_serving_recipe_structure(bad, context="bad_dist_addr")

        # Counterexample 5: dp_size > 1 with attn_dp_size > 1 or multi-node.
        bad_dp = copy.deepcopy(glm_doc)
        bad_dp["presets"]["prefill"]["args"] = [
            "--dp-size",
            "2",
            "--attn-dp-size",
            "2",
        ]
        bad_dp["presets"]["prefill"]["topology"]["devices_per_node"] = 16
        with self.assertRaisesRegex(
            ValidationError, "--dp-size .* and --attn-dp-size .* cannot both"
        ):
            validate_serving_recipe_structure(bad_dp, context="bad_dp_attn_dp")

    def test_sglang_mooncake_pd_disagg_and_pr397_1p1d_shape(self):
        glm_path = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Non-default Mooncake endpoint substitution on GLM-5.3 pd_prefill / pd_decode.
        kv_ip_a = ".".join(("198", "51", "100", "10"))
        kv_ip_b = ".".join(("198", "51", "100", "20"))
        prefill = resolve_recipe(glm_path, preset="pd_prefill")
        p_flags, p_env = substitute_validation_placeholders(
            prefill["flags"],
            prefill["server_env"],
            values={
                "kv_ip": kv_ip_a,
                "kv_port": 18998,
                "ib_devices": "rdma0,rdma1,rdma2,rdma3",
            },
        )
        self.assertEqual(p_env["SGLANG_HOST_IP"], kv_ip_a)
        self.assertEqual(p_flags[p_flags.index("--disaggregation-mode") + 1], "prefill")
        self.assertEqual(
            p_flags[p_flags.index("--disaggregation-ib-device") + 1],
            "rdma0,rdma1,rdma2,rdma3",
        )
        self.assertEqual(
            int(p_flags[p_flags.index("--disaggregation-bootstrap-port") + 1]), 18998
        )

        decode = resolve_recipe(glm_path, preset="pd_decode")
        d_flags, d_env = substitute_validation_placeholders(
            decode["flags"],
            decode["server_env"],
            values={"kv_ip": kv_ip_b, "ib_devices": "rdma4,rdma5"},
        )
        self.assertEqual(d_env["SGLANG_HOST_IP"], kv_ip_b)
        self.assertEqual(d_flags[d_flags.index("--disaggregation-mode") + 1], "decode")
        self.assertNotIn("--disaggregation-bootstrap-port", d_flags)

        # 2. Positive control for PR #397 migration shape: MiniMax-M3 4P + 4D 1P1D.
        dsv41_doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/legacy.yaml")
        dsv41_1p1d = copy.deepcopy(dsv41_doc)
        dsv41_1p1d["variants"] = {"default": dsv41_1p1d["variants"]["default"]}
        dsv41_1p1d["presets"] = {
            "pd_prefill": {
                "hardware": "zhenwu_m890",
                "topology": {
                    "kind": "pd_disagg",
                    "nodes": 1,
                    "devices_per_node": 4,
                    "role": "prefill",
                },
                "tp": 4,
                "args": [
                    "--enable-prefill-cp",
                    "--cp-strategy",
                    "interleave",
                    "--attn-cp-size",
                    "4",
                    "--moe-a2a-backend",
                    "megamoe",
                    "--moe-dense-tp-size",
                    "1",
                    "--disaggregation-mode",
                    "prefill",
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-ib-device",
                    "{ib_devices}",
                    "--disaggregation-bootstrap-port",
                    "{kv_port}",
                    "--json-model-override-args",
                    '{"vision_n_layers":0}',
                ],
                "env": {
                    "MC_NUM_QP_PER_EP": "4",
                    "MOONCAKE_PROTOCOL": "rdma",
                    "SGLANG_HOST_IP": "{kv_ip}",
                },
            },
            "pd_decode": {
                "hardware": "zhenwu_m890",
                "topology": {
                    "kind": "pd_disagg",
                    "nodes": 1,
                    "devices_per_node": 4,
                    "role": "decode",
                },
                "tp": 4,
                "args": [
                    "--attn-dp-size",
                    "4",
                    "--enable-dp-lm-head",
                    "--moe-a2a-backend",
                    "megamoe",
                    "--moe-dense-tp-size",
                    "1",
                    "--disaggregation-mode",
                    "decode",
                    "--disaggregation-transfer-backend",
                    "mooncake",
                    "--disaggregation-ib-device",
                    "{ib_devices}",
                    "--json-model-override-args",
                    '{"vision_n_layers":0}',
                ],
                "env": {
                    "MC_NUM_QP_PER_EP": "4",
                    "MOONCAKE_PROTOCOL": "rdma",
                    "SGLANG_HOST_IP": "{kv_ip}",
                },
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            rec_file = Path(tmp) / "DeepSeek-V4.1-Flash-1P1D.yaml"
            rec_file.write_text(yaml.safe_dump(dsv41_1p1d, sort_keys=False))
            rep = validate_paths(
                [rec_file],
                sglang_parser_mode="required",
                parser=_sample_sglang_parser(),
            )
            self.assertEqual(rep["checked_combinations"], 3)
            self.assertEqual(
                resolve_recipe(rec_file, preset="pd_prefill")["ppu_count"], 4
            )
            self.assertEqual(
                resolve_recipe(rec_file, preset="pd_decode")["ppu_count"], 4
            )

        # 3. PD counterexamples: unpaired slot, vLLM dead wiring, decode bootstrap port, role mismatch.
        unpaired = copy.deepcopy(glm_doc)
        unpaired["presets"].pop("pd_decode")
        with self.assertRaisesRegex(ValidationError, "must be declared as a pair"):
            validate_serving_recipe_structure(unpaired, context="unpaired")

        vllm_env = copy.deepcopy(glm_doc)
        vllm_env["presets"]["pd_decode"]["env"]["VLLM_HOST_IP"] = "{kv_ip}"
        with self.assertRaisesRegex(ValidationError, "does not read VLLM_HOST_IP"):
            validate_serving_recipe_structure(vllm_env, context="vllm_env")

        decode_port = copy.deepcopy(glm_doc)
        decode_port["presets"]["pd_decode"]["args"].extend(
            ["--disaggregation-bootstrap-port", "{kv_port}"]
        )
        with self.assertRaisesRegex(
            ValidationError, "pd_decode must not set --disaggregation-bootstrap-port"
        ):
            validate_serving_recipe_structure(decode_port, context="decode_port")

        wrong_role = copy.deepcopy(glm_doc)
        d_args = wrong_role["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--disaggregation-mode") + 1] = "prefill"
        with self.assertRaisesRegex(
            ValidationError, "requires --disaggregation-mode='decode'"
        ):
            validate_serving_recipe_structure(wrong_role, context="wrong_role")

    def test_single_node_selector_skips_multinode_pd_810e_and_oversized_policies(self):
        original = select("fast_sanity", "", hardware="zhenwu_m890")["include"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            base_pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
            base_pol["tiers"] = {"fast_sanity": base_pol["tiers"]["fast_sanity"]}

            # Add 16-card M890 preset, TP1 M890 preset, TP3 M890 preset, and 810E w8a8_int8 variant for selector testing.
            glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            glm_doc = _load_yaml(glm_rec_path)
            glm_doc["variants"]["w8a8_int8"] = {
                "precision": "w8a8_int8",
                "hardware": "zhenwu_810e",
                "topology": {
                    "kind": "single_node",
                    "nodes": 1,
                    "devices_per_node": 16,
                },
                "assets": {
                    "model": "glm-5.3-w8a8-int8",
                    "tokenizer": "glm-5.3-w8a8-int8",
                },
                "hf_model_id": "T-HEAD/GLM-5.3-W8A8-INT8",
                "served_name": "glm-5.3-w8a8-int8",
                "extra_args": ["--tp-size", "16"],
            }
            glm_doc["presets"]["tp8"] = {
                "hardware": "zhenwu_m890",
                "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 16},
                "tp": 16,
            }
            glm_doc["presets"]["eval_longctx"] = {
                "hardware": "zhenwu_m890",
                "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 1},
                "tp": 1,
            }
            glm_doc["presets"]["prefill_long"] = {
                "hardware": "zhenwu_m890",
                "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": 3},
                "tp": 3,
            }
            glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

            extra_policies = {
                "glm-5.3-decode-ep": {"preset": "decode_ep"},
                "glm-5.3-pd-prefill": {"preset": "pd_prefill"},
                "glm-5.3-810e": {
                    "hardware": "zhenwu_810e",
                    "variant": "w8a8_int8",
                    "preset": None,
                },
                "glm-5.3-tp16": {"preset": "tp8"},
                "glm-5.3-tp1": {"preset": "eval_longctx"},
                "glm-5.3-tp3": {"preset": "prefill_long"},
            }
            for slug, overrides in extra_policies.items():
                pol = copy.deepcopy(base_pol)
                if "hardware" in overrides:
                    pol["hardware"] = overrides["hardware"]
                if "variant" in overrides:
                    pol["variant"] = overrides["variant"]
                if overrides.get("hardware") == "zhenwu_810e":
                    pol["tiers"]["fast_sanity"]["pr_default"] = False
                if overrides["preset"] is None:
                    pol["tiers"]["fast_sanity"].pop("preset", None)
                else:
                    pol["tiers"]["fast_sanity"]["preset"] = overrides["preset"]
                (root / f"test/ppu/policy/models/{slug}.yaml").write_text(
                    yaml.safe_dump(pol, sort_keys=False)
                )

            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                auto_selected = select("fast_sanity", "", hardware="zhenwu_m890")[
                    "include"
                ]
                self.assertEqual(len(auto_selected), len(original) + 1)
                auto_keys = {item["model"] for item in auto_selected}
                self.assertIn("glm-5.3-tp1", auto_keys)
                for slug in extra_policies:
                    if slug != "glm-5.3-tp1":
                        self.assertNotIn(slug, auto_keys)

                with self.assertRaisesRegex(
                    ValueError, "requires topology 'multi_node_ep'"
                ):
                    select("fast_sanity", "glm-5.3-decode-ep", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "requires topology 'pd_disagg'"
                ):
                    select("fast_sanity", "glm-5.3-pd-prefill", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "targets hardware 'zhenwu_810e'"
                ):
                    select("fast_sanity", "glm-5.3-810e", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "requires 16 devices, exceeding single-node"
                ):
                    select("fast_sanity", "glm-5.3-tp16", hardware="zhenwu_m890")
                self.assertEqual(
                    select("fast_sanity", "glm-5.3-tp1", hardware="zhenwu_m890")[
                        "include"
                    ],
                    [{"model": "glm-5.3-tp1", "ppu_count": 1}],
                )
                self.assertEqual(
                    cluster_width(
                        root / "test/ppu/policy/models/glm-5.3-tp1.yaml",
                        "fast_sanity",
                        max_devices=8,
                    ),
                    1,
                )
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp3"
                ):
                    select("fast_sanity", "glm-5.3-tp3", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp3"
                ):
                    cluster_width(
                        root / "test/ppu/policy/models/glm-5.3-tp3.yaml",
                        "fast_sanity",
                        max_devices=8,
                    )

                admitted = select("fast_sanity", "glm-5.3-tp16", max_devices=16)[
                    "include"
                ]
                self.assertEqual(admitted, [{"model": "glm-5.3-tp16", "ppu_count": 16}])

    def test_runner_binds_effective_variant_checkpoint_assets_and_revision(self):
        rev_mxfp4 = "a" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        mxfp4_asset = base_glm["ppu"]["assets"]["model"]
        fp8_asset = base_glm["variants"]["fp8"]["assets"]["model"]
        fp8_golden = "fixture_custom_fp8"

        def _make_snapshot(cache_root: Path, repo_id: str, revision: str) -> Path:
            folder = f"models--{repo_id.replace('/', '--')}"
            repo_dir = cache_root / folder
            (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
            (repo_dir / "refs/main").write_text(revision)
            snap = repo_dir / "snapshots" / revision
            snap.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json"):
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "weight.safetensors"}})
            )
            (snap / "weight.safetensors").write_bytes(b"fixture")
            return snap.resolve()

        for inherit_assets in (False, True):
            with (
                self.subTest(inherit_assets=inherit_assets),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
                cache_root = root / "hf_cache"
                snap_mxfp4 = _make_snapshot(cache_root, mxfp4_id, rev_mxfp4)
                snap_fp8 = _make_snapshot(cache_root, fp8_id, rev_fp8)
                snapshots = {
                    (mxfp4_id, rev_mxfp4): str(snap_mxfp4),
                    (fp8_id, rev_fp8): str(snap_fp8),
                }

                glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                if inherit_assets:
                    glm_doc = _load_yaml(glm_rec_path)
                    glm_doc["variants"]["fp8"].pop("assets", None)
                    glm_doc["variants"]["fp8"]["allow_shared_fields"] = ["assets"]
                    glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

                pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                pol["variant"] = "fp8"
                pol["golden_model_key"] = fp8_golden
                pol["tiers"] = {"fast_sanity": pol["tiers"]["fast_sanity"]}
                pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))

                results_dir = root / "artifacts/results"
                results_dir.mkdir(parents=True)
                captured_configs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_configs.append((config, label, timeout))
                    result_dict["cold_start_s"] = 0.5
                    yield

                def fake_download(*, repo_id, revision, cache_dir, local_files_only):
                    self.assertTrue(local_files_only)
                    self.assertEqual(Path(cache_dir), cache_root)
                    return snapshots[(repo_id, revision)]

                fake_hf_modules = {
                    "huggingface_hub": SimpleNamespace(snapshot_download=fake_download),
                    "huggingface_hub.file_download": SimpleNamespace(
                        repo_folder_name=lambda *, repo_id, repo_type: (
                            f"models--{repo_id.replace('/', '--')}"
                        )
                    ),
                    "huggingface_hub.utils": SimpleNamespace(
                        validate_repo_id=lambda repo_id: None
                    ),
                }
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in {
                        "PPU_CI_HF_MODEL_REVISION",
                        "PPU_RECIPE_CONTAINER_MODEL",
                    }
                }
                clean_env.update(
                    {
                        "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                        "HF_HUB_CACHE": str(cache_root),
                        "RECIPE_PPU_COUNT": "8",
                    }
                )
                with (
                    patch.dict(os.environ, clean_env, clear=True),
                    patch.dict(sys.modules, fake_hf_modules),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    admitted = select("fast_sanity", "glm-5.3-fp8")["include"]
                    self.assertEqual(
                        admitted, [{"model": "glm-5.3-fp8", "ppu_count": 8}]
                    )
                    summary = run(pol_path, "fast_sanity", 1.0)
                    mock_probes.assert_called_once()
                    self.assertEqual(len(captured_configs), 1)
                    cfg, _, _ = captured_configs[0]
                    self.assertEqual(cfg["variant"], "fp8")
                    self.assertEqual(cfg["hf_model_id"], fp8_id)
                    self.assertEqual(cfg["golden_model_key"], fp8_golden)
                    self.assertEqual(cfg["resolved_model"], str(snap_fp8))
                    self.assertEqual(cfg["resolved_tokenizer"], str(snap_fp8))
                    self.assertNotEqual(cfg["resolved_model"], str(snap_mxfp4))
                    argv = cfg["argv"]
                    self.assertEqual(
                        argv[argv.index("--model-path") + 1], str(snap_fp8)
                    )
                    self.assertEqual(
                        argv[argv.index("--tokenizer-path") + 1], str(snap_fp8)
                    )
                    assets_written = json.loads(
                        (results_dir.parent / "assets.json").read_text()
                    )
                    expected_asset_key = mxfp4_asset if inherit_assets else fp8_asset
                    self.assertEqual(
                        assets_written, {expected_asset_key: str(snap_fp8)}
                    )
                    expected_fp8_digest = resolve_recipe(
                        glm_rec_path,
                        policy_path=pol_path,
                        tier="fast_sanity",
                        assets_map_path=results_dir.parent / "assets.json",
                        served_model_name="recipe-model",
                        cache_revision=rev_fp8,
                    )["config_digest"]
                    wrong_mxfp4_digest = resolve_recipe(
                        glm_rec_path,
                        policy_path=pol_path,
                        tier="fast_sanity",
                        assets_map_path=results_dir.parent / "assets.json",
                        served_model_name="recipe-model",
                        cache_revision=rev_mxfp4,
                    )["config_digest"]
                    self.assertEqual(summary["config_digest"], expected_fp8_digest)
                    self.assertNotEqual(summary["config_digest"], wrong_mxfp4_digest)

                    # Legacy single-host PPU_RECIPE_CONTAINER_MODEL mount rejects variant overrides.
                    with patch.dict(
                        os.environ,
                        {
                            "PPU_RECIPE_CONTAINER_MODEL": str(snap_mxfp4),
                            "RECIPE_PPU_COUNT": "8",
                        },
                        clear=True,
                    ):
                        with self.assertRaisesRegex(
                            ValueError,
                            "container model mount only supports the default recipe checkpoint",
                        ):
                            run(pol_path, "fast_sanity", 1.0)

    def test_exact_topology_placeholder_identity_and_per_gpu_ib_map(self):
        glm_doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")

        # 1. --node-rank "{node_rank}0" or prefixed rank must fail closed.
        for bad_rank in ("{node_rank}0", "0{node_rank}", "rank-{node_rank}"):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--node-rank") + 1] = bad_rank
            with self.assertRaisesRegex(
                ValidationError,
                "numeric topology placeholder|--node-rank to be exact",
            ):
                validate_serving_recipe_structure(bad, context="bad_rank")

        # 2. Multi-node rank substitution preserves exact identity for all ranks 0..3.
        ep_resolved = resolve_recipe(
            FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml", preset="decode_ep"
        )
        for expected_rank in range(4):
            sub_flags, _ = substitute_validation_placeholders(
                ep_resolved["flags"],
                ep_resolved["server_env"],
                values={"node_rank": expected_rank},
            )
            self.assertEqual(
                sub_flags[sub_flags.index("--node-rank") + 1], str(expected_rank)
            )

        # 3. --dist-init-addr digit concatenation or prefix must fail; IPv6 bracket form passes.
        for bad_addr in (
            "{master_addr}:{master_port}0",
            "prefix-{master_addr}:{master_port}",
        ):
            bad = copy.deepcopy(glm_doc)
            args = bad["presets"]["decode_ep"]["args"]
            args[args.index("--dist-init-addr") + 1] = bad_addr
            with self.assertRaisesRegex(
                ValidationError,
                "numeric topology placeholder|--dist-init-addr to be exact",
            ):
                validate_serving_recipe_structure(bad, context="bad_dist")

        ipv6_ok = copy.deepcopy(glm_doc)
        ep_args = ipv6_ok["presets"]["decode_ep"]["args"]
        ep_args[ep_args.index("--dist-init-addr") + 1] = "[{master_addr}]:{master_port}"
        validate_serving_recipe_structure(ipv6_ok, context="ipv6_dist")

        # 4. PD placeholder exactness: SGLANG_HOST_IP, bootstrap port, and IB device map.
        bad_ip = copy.deepcopy(glm_doc)
        bad_ip["presets"]["pd_prefill"]["env"]["SGLANG_HOST_IP"] = "host-{kv_ip}"
        with self.assertRaisesRegex(
            ValidationError, "SGLANG_HOST_IP to be exact '\\{kv_ip\\}'"
        ):
            validate_serving_recipe_structure(bad_ip, context="bad_kv_ip")

        bad_port = copy.deepcopy(glm_doc)
        p_args = bad_port["presets"]["pd_prefill"]["args"]
        p_args[p_args.index("--disaggregation-bootstrap-port") + 1] = "{kv_port}0"
        with self.assertRaisesRegex(
            ValidationError,
            "numeric topology placeholder|--disaggregation-bootstrap-port to be exact",
        ):
            validate_serving_recipe_structure(bad_port, context="bad_kv_port")

        for bad_ib in (
            "nic_{ib_devices}",
            '{"0":"rdma0","1":"{ib_devices}"}',
            '{"0":"{ib_devices}","1":"{ib_devices}"}',
            '{"gpu0":"{ib_devices}"}',
        ):
            bad_ib_doc = copy.deepcopy(glm_doc)
            ib_args = bad_ib_doc["presets"]["pd_prefill"]["args"]
            ib_args[ib_args.index("--disaggregation-ib-device") + 1] = bad_ib
            with self.assertRaisesRegex(
                ValidationError,
                "--disaggregation-ib-device|missing required placeholder",
            ):
                validate_serving_recipe_structure(bad_ib_doc, context="bad_ib")

        per_gpu_ib = copy.deepcopy(glm_doc)
        ib_args = per_gpu_ib["presets"]["pd_prefill"]["args"]
        ib_args[ib_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(gpu_id): "{ib_devices}" for gpu_id in range(8)},
            separators=(",", ":"),
        )
        validate_serving_recipe_structure(per_gpu_ib, context="per_gpu_ib")

    def test_cluster_revision_pin_applies_only_to_default_mxfp4_variant(self):
        from recipe_cluster_config import PINNED_MODEL_REVISION_SPECS

        rev_mxfp4 = "c" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        base_dsv4 = _load_yaml(
            FIXTURE_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        self.assertEqual(
            PINNED_MODEL_REVISION_SPECS["glm-5.3"],
            ("PPU_CI_GLM53_MODEL_REVISION", mxfp4_id),
        )
        self.assertEqual(
            PINNED_MODEL_REVISION_SPECS["deepseek-v4-flash"],
            ("PPU_CI_DSV4_FLASH_MODEL_REVISION", base_dsv4["ppu"]["hf_model_id"]),
        )

        if not all(shutil.which(tool) for tool in ("jq", "sha256sum")):
            return

        # End-to-end launcher (stdlib-only python3 without PyYAML) -> USER_ENV_JSON -> worker run()
        # across all YAML representations (quoted key, flow JSON recipe, dual-level HF ID replacement,
        # plus default MXFP4 positive control).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            cache_root = root / "cache"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, cache_root, backend, payloads):
                folder.mkdir(parents=True)
            retained.chmod(0o700)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", workspace / "test/ppu")

            for repo_id, rev in ((mxfp4_id, rev_mxfp4), (fp8_id, rev_fp8)):
                repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
                (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
                (repo_dir / "refs/main").write_text(rev)
                snap = repo_dir / "snapshots" / rev
                snap.mkdir(parents=True, exist_ok=True)
                for name in ("config.json", "tokenizer.json"):
                    (snap / name).write_text("{}")
                (snap / "model.safetensors.index.json").write_text(
                    json.dumps({"weight_map": {"w": "weight.safetensors"}})
                )
                (snap / "weight.safetensors").write_bytes(b"fixture")

            expected_mxfp4_snap = str(
                (
                    cache_root
                    / f"models--{mxfp4_id.replace('/', '--')}"
                    / "snapshots"
                    / rev_mxfp4
                ).resolve()
            )
            expected_fp8_snap = str(
                (
                    cache_root
                    / f"models--{fp8_id.replace('/', '--')}"
                    / "snapshots"
                    / rev_fp8
                ).resolve()
            )

            result_fixture = dict(fast_result(), model="glm-5.3")
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result_fixture["recipe_tree_sha256"]})
            )
            (workspace / "fixture.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result_fixture["config_digest"],
                    }
                )
            )
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {BACKEND_SHA};; '
                f"*) echo {result_fixture['source_sha']};; esac\n"
            )
            # Wrap python3 with -S to prove run_recipe_cluster.sh requires zero third-party site-packages.
            (tools / "python3").write_text(
                f'#!/bin/bash\nexec "{sys.executable}" -S "$@"\n'
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result_fixture["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
            )
            out_file = root / "gha-output"
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join((str(tools), os.environ["PATH"])),
                "TIER": "fast_sanity",
                "MODEL_KEY": "glm-5.3",
                "RECIPE_PPU_COUNT": "8",
                "GITHUB_OUTPUT": str(out_file),
                "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "88",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result_fixture["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                "PPU_CI_GLM53_MODEL_REVISION": rev_mxfp4,
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result_fixture["runtime_image"],
            }

            proc = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh"), "--prepare"],
                cwd=workspace,
                env=export_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            user_env = _parse_extra_env(_parse_github_output(out_file)["extra_env"])
            self.assertEqual(user_env["PPU_CI_HF_MODEL_REVISION"], rev_mxfp4)
            self.assertEqual(user_env["PPU_CI_HF_MODEL_REVISION_REPO"], mxfp4_id)

            fake_hf = {
                "huggingface_hub": SimpleNamespace(
                    snapshot_download=lambda *, repo_id, revision, cache_dir, local_files_only: (
                        str(
                            (
                                Path(cache_dir)
                                / f"models--{repo_id.replace('/', '--')}"
                                / "snapshots"
                                / revision
                            ).resolve(strict=True)
                        )
                    )
                ),
                "huggingface_hub.file_download": SimpleNamespace(
                    repo_folder_name=lambda *, repo_id, repo_type: (
                        f"models--{repo_id.replace('/', '--')}"
                    )
                ),
                "huggingface_hub.utils": SimpleNamespace(
                    validate_repo_id=lambda repo_id: None
                ),
            }

            pol_path = workspace / "test/ppu/policy/models/glm-5.3.yaml"
            rec_path = workspace / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            orig_pol = _load_yaml(pol_path)
            orig_pol["tiers"] = {"fast_sanity": orig_pol["tiers"]["fast_sanity"]}
            orig_rec = _load_yaml(rec_path)

            def _run_worker(case_name: str):
                worker_results = root / f"worker-{case_name}/results"
                worker_results.mkdir(parents=True, exist_ok=True)
                captured_cfgs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_cfgs.append(config)
                    result_dict["cold_start_s"] = 0.25
                    yield

                worker_env = {**user_env, "HF_HUB_CACHE": str(cache_root)}
                with (
                    patch.dict(os.environ, worker_env, clear=True),
                    patch.dict(sys.modules, fake_hf),
                    patch("ppu_recipe.REPO_ROOT", workspace),
                    patch("recipe_runner.REPO_ROOT", workspace),
                    patch("recipe_runner.RESULTS", worker_results),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes"),
                ):
                    summary = run(pol_path, "fast_sanity", 0.0)
                self.assertEqual(summary["outcome"], "pass")
                self.assertEqual(len(captured_cfgs), 1)
                return captured_cfgs[0], summary

            # Case 0: Default MXFP4 policy keeps pinned MXFP4 snapshot.
            pol_path.write_text(yaml.safe_dump(orig_pol, sort_keys=False))
            rec_path.write_text(yaml.safe_dump(orig_rec, sort_keys=False))
            cfg0, _ = _run_worker("default")
            self.assertEqual(cfg0["hf_model_id"], mxfp4_id)
            self.assertEqual(cfg0["resolved_model"], expected_mxfp4_snap)

            # Case 1: Quoted "variant": fp8 key in block YAML.
            pol_path.write_text(
                '"variant": fp8\n' + yaml.safe_dump(orig_pol, sort_keys=False)
            )
            cfg1, _ = _run_worker("quoted_key")
            self.assertEqual(cfg1["hf_model_id"], fp8_id)
            self.assertEqual(cfg1["resolved_model"], expected_fp8_snap)

            # Case 2: Full JSON/flow recipe overriding variants.default.hf_model_id.
            pol_path.write_text(yaml.safe_dump(orig_pol, sort_keys=False))
            flow_rec = copy.deepcopy(orig_rec)
            flow_rec["variants"]["default"]["hf_model_id"] = fp8_id
            flow_rec["variants"]["fp8"]["allow_shared_fields"] = ["hf_model_id"]
            rec_path.write_text(json.dumps(flow_rec))
            cfg2, _ = _run_worker("json_recipe")
            self.assertEqual(cfg2["hf_model_id"], fp8_id)
            self.assertEqual(cfg2["resolved_model"], expected_fp8_snap)

            # Case 3: Both ppu.hf_model_id and variants.default.hf_model_id replaced with FP8.
            dual_rec = copy.deepcopy(orig_rec)
            dual_rec["ppu"]["hf_model_id"] = fp8_id
            dual_rec["variants"]["default"]["hf_model_id"] = fp8_id
            dual_rec["variants"]["fp8"]["allow_shared_fields"] = ["hf_model_id"]
            rec_path.write_text(yaml.safe_dump(dual_rec, sort_keys=False))
            cfg3, _ = _run_worker("dual_hf_id")
            self.assertEqual(cfg3["hf_model_id"], fp8_id)
            self.assertEqual(cfg3["resolved_model"], expected_fp8_snap)

    def test_review_regressions_canonical_topology_pd_pairs_rank_ranges_and_digests(
        self,
    ):
        glm_path = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Canonical preset -> topology mapping (decode_ep must not inherit single_node).
        bad_decode_ep = copy.deepcopy(glm_doc)
        bad_decode_ep["presets"]["decode_ep"] = {"hardware": "zhenwu_m890", "tp": 8}
        with self.assertRaisesRegex(
            ValidationError, "preset 'decode_ep' requires topology.kind='multi_node_ep'"
        ):
            validate_serving_recipe_structure(bad_decode_ep, context="bad_decode_ep")

        for single_slot in ("prefill", "decode"):
            bad_single_slot = copy.deepcopy(glm_doc)
            bad_single_slot["presets"][single_slot] = copy.deepcopy(
                glm_doc["presets"]["decode_ep"]
            )
            with self.assertRaisesRegex(ValidationError, "single_node"):
                validate_serving_recipe_structure(
                    bad_single_slot, context=f"bad_{single_slot}"
                )

        # 2. Paired PD disagg: disjoint variants, wire mismatches, and fake prefill backend.
        disjoint_pd = copy.deepcopy(glm_doc)
        disjoint_pd["presets"]["pd_prefill"]["variants"] = ["default"]
        disjoint_pd["presets"]["pd_decode"]["variants"] = ["fp8"]
        with self.assertRaisesRegex(
            ValidationError,
            "pd_prefill and pd_decode must resolve to identical \\(variant, hardware\\) targets",
        ):
            validate_serving_recipe_structure(disjoint_pd, context="disjoint_pd")

        # DSA model normalization: omitted, 64, and 128 all normalize to 64 * index_kpool on SAIL.
        dsa_omitted_page = copy.deepcopy(glm_doc)
        omitted_dsa_args = dsa_omitted_page["presets"]["pd_decode"]["args"]
        page_idx = omitted_dsa_args.index("--page-size")
        del omitted_dsa_args[page_idx : page_idx + 2]
        validate_serving_recipe_structure(dsa_omitted_page, context="dsa_omitted_page")

        dsa_128_page = copy.deepcopy(glm_doc)
        dsa_128_page["presets"]["pd_decode"]["args"] = [
            *dsa_128_page["presets"]["pd_decode"]["args"],
            "--page-size",
            "128",
        ]
        validate_serving_recipe_structure(dsa_128_page, context="dsa_128_page")

        bad_dsa_kpool = copy.deepcopy(glm_doc)
        bad_dsa_kpool["presets"]["pd_decode"]["json_args"] = {
            "--json-model-override-args": {"index_kpool": 2}
        }
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(bad_dsa_kpool, context="bad_dsa_kpool")

        # Non-DSA models still reject raw or omitted page-size mismatches.
        dsv4_doc = _load_yaml(
            FIXTURE_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        non_dsa_pd = copy.deepcopy(dsv4_doc)
        non_dsa_pd["variants"] = {"default": non_dsa_pd["variants"]["default"]}
        non_dsa_pd["presets"] = {
            "pd_prefill": copy.deepcopy(glm_doc["presets"]["pd_prefill"]),
            "pd_decode": copy.deepcopy(glm_doc["presets"]["pd_decode"]),
        }
        non_dsa_pd["presets"]["pd_prefill"]["select"] = {"features": {}}
        non_dsa_pd["presets"]["pd_decode"]["select"] = {"features": {}}
        bad_non_dsa_page = copy.deepcopy(non_dsa_pd)
        bad_non_dsa_page["presets"]["pd_decode"]["args"] = [
            *bad_non_dsa_page["presets"]["pd_decode"]["args"],
            "--page-size",
            "128",
        ]
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(
                bad_non_dsa_page, context="bad_non_dsa_page"
            )
        omitted_non_dsa_page = copy.deepcopy(non_dsa_pd)
        omitted_non_dsa_args = omitted_non_dsa_page["presets"]["pd_decode"]["args"]
        non_dsa_idx = omitted_non_dsa_args.index("--page-size")
        del omitted_non_dsa_args[non_dsa_idx : non_dsa_idx + 2]
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(
                omitted_non_dsa_page, context="omitted_non_dsa_page"
            )

        bad_kv_dtype = copy.deepcopy(glm_doc)
        bad_kv_dtype["presets"]["pd_prefill"]["args"] = [
            *bad_kv_dtype["presets"]["pd_prefill"]["args"],
            "--kv-cache-dtype",
            "bf16",
        ]
        bad_kv_dtype["presets"]["pd_decode"]["args"] = [
            *bad_kv_dtype["presets"]["pd_decode"]["args"],
            "--kv-cache-dtype",
            "fp8_e5m2",
        ]
        with self.assertRaisesRegex(ValidationError, "--kv-cache-dtype mismatch"):
            validate_serving_recipe_structure(bad_kv_dtype, context="bad_pd_kv_dtype")

        bad_backend = copy.deepcopy(glm_doc)
        d_args = bad_backend["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--disaggregation-transfer-backend") + 1] = "nixl"
        with self.assertRaisesRegex(
            ValidationError, "must use the same --disaggregation-transfer-backend"
        ):
            validate_serving_recipe_structure(bad_backend, context="bad_pd_backend")

        fake_prefill = copy.deepcopy(glm_doc)
        for role in ("pd_prefill", "pd_decode"):
            r_args = fake_prefill["presets"][role]["args"]
            r_args[r_args.index("--disaggregation-transfer-backend") + 1] = "fake"
        with self.assertRaisesRegex(
            ValidationError, "pd_prefill does not support .* 'fake'"
        ):
            validate_serving_recipe_structure(fake_prefill, context="fake_prefill")

        # 3. Multi-node per-node TP/PP rank range validation (3x8 TP12xPP2 rejected; TP8xPP3 passes).
        bad_tp12_pp2 = copy.deepcopy(glm_doc)
        bad_tp12_pp2["presets"]["decode_ep"] = {
            "hardware": "zhenwu_m890",
            "topology": {"kind": "multi_node_ep", "nodes": 3, "devices_per_node": 8},
            "tp": 12,
            "select": {"features": {"spec_decoding": False}},
            "args": [
                "--pp-size",
                "2",
                "--ep-size",
                "12",
                "--nnodes",
                "3",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ],
        }
        with self.assertRaisesRegex(
            ValidationError, "assigns 12 workers per node|rank assignment incompatible"
        ):
            validate_serving_recipe_structure(bad_tp12_pp2, context="bad_tp12_pp2")

        ok_tp8_pp3 = copy.deepcopy(bad_tp12_pp2)
        ok_tp8_pp3["presets"]["decode_ep"]["tp"] = 8
        ok_tp8_pp3["presets"]["decode_ep"]["args"] = [
            "--pp-size",
            "3",
            "--ep-size",
            "8",
            "--nnodes",
            "3",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        validate_serving_recipe_structure(ok_tp8_pp3, context="ok_tp8_pp3")

        # 4. layer_override: 'auto' rejected in policy and resolve_recipe.
        bad_auto_pol = _load_yaml(DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml")
        bad_auto_pol["tiers"]["fast_sanity"]["layer_override"] = "auto"
        with self.assertRaisesRegex(
            ValidationError, "invalid fast sanity weight or layer policy"
        ):
            validate_policy_structure(bad_auto_pol, context="bad_auto_pol")
        with self.assertRaisesRegex(
            ValidationError, "layer_override must be a positive int or None"
        ):
            resolve_recipe(glm_path, layer_override="auto")

        # 5. config_digest tracks variant assets and distinct resolved tokenizer paths.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rec_a = copy.deepcopy(glm_doc)
            rec_b = copy.deepcopy(glm_doc)
            rec_b["variants"]["fp8"]["assets"]["tokenizer"] = "glm-5.3-custom-tok"
            rec_a_path = tmp_dir / "rec_a.yaml"
            rec_b_path = tmp_dir / "rec_b.yaml"
            rec_a_path.write_text(yaml.safe_dump(rec_a, sort_keys=False))
            rec_b_path.write_text(yaml.safe_dump(rec_b, sort_keys=False))
            assets_map = tmp_dir / "assets.yaml"
            assets_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-fp8": "/models/glm-fp8",
                        "glm-5.3-custom-tok": "/models/glm-tok",
                    }
                )
            )
            res_a = resolve_recipe(
                rec_a_path, variant="fp8", assets_map_path=assets_map
            )
            res_b = resolve_recipe(
                rec_b_path, variant="fp8", assets_map_path=assets_map
            )
            self.assertNotEqual(
                res_a["resolved_tokenizer"], res_b["resolved_tokenizer"]
            )
            self.assertNotEqual(res_a["config_digest"], res_b["config_digest"])

        # 6. substitute_validation_placeholders wraps malformed JSON as ValidationError.
        with self.assertRaisesRegex(ValidationError, "invalid JSON"):
            substitute_validation_placeholders(
                ["--json-model-override-args", "{not-json"], {}
            )

    def test_audit_regressions_gpu_placement_pd_geometry_pp_spec_moe_dp_and_credentials(
        self,
    ):
        glm_path = FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Co-located 4P+4D GPU placement: GPUs 4..7 IB map passes; 0..3 IB map fails;
        #    offset single-node TP8 (--base-gpu-id 1) fails validation and Fast Sanity admission.
        colocated_4p4d = copy.deepcopy(glm_doc)
        colocated_4p4d["presets"]["pd_prefill"]["topology"]["devices_per_node"] = 4
        colocated_4p4d["presets"]["pd_prefill"]["tp"] = 4
        p_args = colocated_4p4d["presets"]["pd_prefill"]["args"]
        for flag in (
            "--enable-prefill-cp",
            "--cp-strategy",
            "--attn-cp-size",
            "--ep-size",
        ):
            if flag in p_args:
                p_idx = p_args.index(flag)
                del p_args[p_idx : p_idx + (1 if flag == "--enable-prefill-cp" else 2)]
        colocated_4p4d["presets"]["pd_prefill"]["args"] = p_args
        colocated_4p4d["presets"]["pd_prefill"]["args"][
            colocated_4p4d["presets"]["pd_prefill"]["args"].index(
                "--disaggregation-ib-device"
            )
            + 1
        ] = json.dumps({str(i): "{ib_devices}" for i in range(0, 4)})
        colocated_4p4d["presets"]["pd_decode"]["topology"]["devices_per_node"] = 4
        colocated_4p4d["presets"]["pd_decode"]["tp"] = 4
        d_args = colocated_4p4d["presets"]["pd_decode"]["args"]
        d_args[d_args.index("--attn-dp-size") + 1] = "4"
        d_args[d_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(i): "{ib_devices}" for i in range(4, 8)}
        )
        d_args.extend(["--base-gpu-id", "4"])
        validate_serving_recipe_structure(colocated_4p4d, context="colocated_4p4d_ok")

        bad_colocated_ib = copy.deepcopy(colocated_4p4d)
        bad_d_args = bad_colocated_ib["presets"]["pd_decode"]["args"]
        bad_d_args[bad_d_args.index("--disaggregation-ib-device") + 1] = json.dumps(
            {str(i): "{ib_devices}" for i in range(0, 4)}
        )
        with self.assertRaisesRegex(
            ValidationError, "must cover launched local GPUs \\[4, 5, 6, 7\\]"
        ):
            validate_serving_recipe_structure(
                bad_colocated_ib, context="bad_colocated_ib"
            )

        bad_offset_tp8 = copy.deepcopy(glm_doc)
        bad_offset_tp8["presets"]["prefill"]["args"] = ["--base-gpu-id", "1"]
        with self.assertRaisesRegex(
            ValidationError,
            "launched local GPU IDs .* exceed topology.devices_per_node",
        ):
            validate_serving_recipe_structure(bad_offset_tp8, context="bad_offset_tp8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            pol_file = root / "test/ppu/policy/models/glm-5.3.yaml"
            rec_doc = _load_yaml(rec_file)
            rec_doc["presets"]["prefill"]["args"] = ["--base-gpu-id", "1"]
            rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
            pol_doc = _load_yaml(pol_file)
            pol_doc["tiers"]["fast_sanity"]["preset"] = "prefill"
            pol_file.write_text(yaml.safe_dump(pol_doc, sort_keys=False))
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                with self.assertRaisesRegex(
                    ValidationError,
                    "launched local GPU IDs .* exceed topology.devices_per_node",
                ):
                    select("fast_sanity", "glm-5.3")

        # 2. PD decode allocation policy parity & prefill_complete role eligibility.
        mismatch_alloc = copy.deepcopy(glm_doc)
        mismatch_alloc["presets"]["pd_decode"]["args"].extend(
            ["--disaggregation-decode-allocation-policy", "prefill_complete"]
        )
        with self.assertRaisesRegex(
            ValidationError, "--disaggregation-decode-allocation-policy mismatch"
        ):
            validate_serving_recipe_structure(mismatch_alloc, context="mismatch_alloc")

        bad_prefill_complete = copy.deepcopy(mismatch_alloc)
        prefill_complete_args = bad_prefill_complete["presets"]["pd_prefill"]["args"]
        for flag in ("--enable-prefill-cp", "--cp-strategy", "--attn-cp-size"):
            if flag in prefill_complete_args:
                pc_idx = prefill_complete_args.index(flag)
                del prefill_complete_args[
                    pc_idx : pc_idx + (1 if flag == "--enable-prefill-cp" else 2)
                ]
        bad_prefill_complete["presets"]["pd_prefill"]["args"] = prefill_complete_args
        bad_prefill_complete["presets"]["pd_prefill"]["args"].extend(
            ["--disaggregation-decode-allocation-policy", "prefill_complete"]
        )
        with self.assertRaisesRegex(
            ValidationError, "requires --tp-size \\(8\\) == effective attention DP"
        ):
            validate_serving_recipe_structure(
                bad_prefill_complete, context="bad_prefill_complete"
            )

        ok_prefill_complete = copy.deepcopy(bad_prefill_complete)
        ok_prefill_complete["presets"]["pd_prefill"]["args"].extend(
            [
                "--attn-dp-size",
                "8",
                "--enable-dp-lm-head",
                "--moe-a2a-backend",
                "deepep",
                "--deepep-mode",
                "auto",
                "--moe-dense-tp-size",
                "1",
            ]
        )
        validate_serving_recipe_structure(
            ok_prefill_complete, context="ok_prefill_complete"
        )

        # 3. PD peer parallel geometry: PP1/PP2, Decode CP2, and KV sharding TP8 vs TP1.
        bad_pd_pp = copy.deepcopy(glm_doc)
        bad_pd_pp["presets"]["pd_decode"]["select"]["features"]["spec_decoding"] = False
        bad_pd_pp["presets"]["pd_decode"]["topology"] = {
            "kind": "pd_disagg",
            "nodes": 2,
            "devices_per_node": 8,
            "role": "decode",
        }
        bad_pd_pp["presets"]["pd_decode"]["args"].extend(
            [
                "--pp-size",
                "2",
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
        )
        with self.assertRaisesRegex(ValidationError, "--pp-size incompatible"):
            validate_serving_recipe_structure(bad_pd_pp, context="bad_pd_pp")

        ok_pd_pp = copy.deepcopy(glm_doc)
        ok_pd_pp["presets"]["pd_prefill"]["topology"] = {
            "kind": "pd_disagg",
            "nodes": 2,
            "devices_per_node": 8,
            "role": "prefill",
        }
        ok_pd_pp["presets"]["pd_prefill"]["args"].extend(
            [
                "--pp-size",
                "2",
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
        )
        validate_serving_recipe_structure(ok_pd_pp, context="ok_pd_pp")

        bad_decode_cp = copy.deepcopy(glm_doc)
        dec_cp_args = bad_decode_cp["presets"]["pd_decode"]["args"]
        dec_cp_args[dec_cp_args.index("--attn-dp-size") + 1] = "4"
        dec_cp_args.extend(["--attn-cp-size", "2"])
        with self.assertRaisesRegex(
            ValidationError, "pd_decode requires effective --attn-cp-size 1"
        ):
            validate_serving_recipe_structure(bad_decode_cp, context="bad_decode_cp")

        ok_prefill_cp = copy.deepcopy(glm_doc)
        ok_prefill_cp["presets"]["pd_prefill"]["args"].extend(["--attn-cp-size", "2"])
        validate_serving_recipe_structure(ok_prefill_cp, context="ok_prefill_cp")

        bad_kv_shard = copy.deepcopy(glm_doc)
        kv_shard_prefill_args = bad_kv_shard["presets"]["pd_prefill"]["args"]
        for flag in ("--enable-prefill-cp", "--cp-strategy", "--attn-cp-size"):
            if flag in kv_shard_prefill_args:
                kv_idx = kv_shard_prefill_args.index(flag)
                del kv_shard_prefill_args[
                    kv_idx : kv_idx + (1 if flag == "--enable-prefill-cp" else 2)
                ]
        bad_kv_shard["presets"]["pd_prefill"]["args"] = kv_shard_prefill_args
        bad_kv_shard["presets"]["pd_prefill"]["args"].append(
            "--enable-kv-cache-sharding"
        )
        with self.assertRaisesRegex(
            ValidationError,
            "--enable-kv-cache-sharding without prefill CP requires matching attention TP sizes",
        ):
            validate_serving_recipe_structure(bad_kv_shard, context="bad_kv_shard")

        ok_kv_shard = copy.deepcopy(bad_kv_shard)
        ok_kv_shard["presets"]["pd_decode"]["args"] = [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-ib-device",
            "{ib_devices}",
        ]
        validate_serving_recipe_structure(ok_kv_shard, context="ok_kv_shard")

        # 4. Multi-node EP option combinations: TP16xPP2 + NEXTN and TP32 + EP32xMoE-DP2.
        bad_pp_spec = copy.deepcopy(glm_doc)
        bad_pp_spec["presets"]["decode_ep"]["tp"] = 16
        bad_pp_spec["presets"]["decode_ep"]["args"] = [
            "--pp-size",
            "2",
            "--attn-dp-size",
            "16",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "low_latency",
            "--moe-dense-tp-size",
            "1",
            "--nnodes",
            "4",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        with self.assertRaisesRegex(
            ValidationError,
            "--pp-size > 1 .* with --speculative-algorithm 'EAGLE' requires --disaggregation-mode prefill",
        ):
            validate_serving_recipe_structure(bad_pp_spec, context="bad_pp_spec")

        ok_pp_nospec = copy.deepcopy(bad_pp_spec)
        ok_pp_nospec["presets"]["decode_ep"]["select"]["features"]["spec_decoding"] = (
            False
        )
        validate_serving_recipe_structure(ok_pp_nospec, context="ok_pp_nospec")

        bad_moe_dp = copy.deepcopy(glm_doc)
        bad_moe_dp["presets"]["decode_ep"]["args"] = [
            "--attn-dp-size",
            "16",
            "--attn-cp-size",
            "2",
            "--moe-dp-size",
            "2",
            "--ep-size",
            "32",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "deepep",
            "--deepep-mode",
            "low_latency",
            "--nnodes",
            "4",
            "--node-rank",
            "{node_rank}",
            "--dist-init-addr",
            "{master_addr}:{master_port}",
        ]
        with self.assertRaisesRegex(
            ValidationError,
            "--ep-size \\* --moe-dp-size \\(32 \\* 2\\) must not exceed",
        ):
            validate_serving_recipe_structure(bad_moe_dp, context="bad_moe_dp")

        ok_moe_dp = copy.deepcopy(bad_moe_dp)
        ok_ep_args = ok_moe_dp["presets"]["decode_ep"]["args"]
        ok_ep_args[ok_ep_args.index("--ep-size") + 1] = "16"
        validate_serving_recipe_structure(ok_moe_dp, context="ok_moe_dp")

        # 5. Credential-bearing CLI flags (including HiCache & external-linker storage configs and
        #    all runtime argparse abbreviations) blocked consistently across validation & catalog render.
        sentinel = "AUDIT_SYNTHETIC_DO_NOT_USE"
        json_sentinel = json.dumps({"endpoint_credential": sentinel})
        sensitive_flag_cases = (
            ["--api-key", sentinel],
            [f"--api-key={sentinel}"],
            ["--ap", sentinel],
            [f"--ap={sentinel}"],
            ["--api", sentinel],
            ["--api-ke", sentinel],
            [f"--api-ke={sentinel}"],
            ["--admin-api-key", sentinel],
            [f"--admin-api-key={sentinel}"],
            ["--ad", sentinel],
            [f"--ad={sentinel}"],
            ["--adm", sentinel],
            ["--ssl-keyfile", sentinel],
            ["--ssl-certfile", sentinel],
            ["--ssl-ce", sentinel],
            ["--ssl-ca-certs", sentinel],
            ["--ssl-ca", sentinel],
            ["--ssl-keyfile-password", sentinel],
            [f"--ssl-keyfile-={sentinel}"],
            ["--hicache-storage-backend-extra-config", json_sentinel],
            [f"--hicache-storage-backend-extra-config={json_sentinel}"],
            ["--hicache-storage-backend-", json_sentinel],
            [f"--hicache-storage-backend-e={json_sentinel}"],
            ["--hicache-storage-extra-config", json_sentinel],
            ["--unified-cache-external-linker-config", json_sentinel],
            [f"--unified-cache-external-linker-config={json_sentinel}"],
            ["--unified-cache-external-linker-c", json_sentinel],
            [f"--unified-cache-external-linker-c={json_sentinel}"],
            ["--external-linker-config", json_sentinel],
            ["--watermark-config", json_sentinel],
            [f"--wate={json_sentinel}"],
            ["--decrypted-config-file", sentinel],
            ["--decrypted-c", sentinel],
            ["--decrypted-draft-config-file", sentinel],
            ["--decrypted-d", sentinel],
            ["--router-token", sentinel],
            ["--hf-token", sentinel],
            ["--auth-token", sentinel],
            ["--bearer-token", sentinel],
            ["--token", sentinel],
        )
        for cred_flag in sensitive_flag_cases:
            bad_cred = copy.deepcopy(glm_doc)
            bad_cred["variants"]["fp8"]["extra_args"].extend(cred_flag)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag .* is forbidden"
            ) as ctx:
                validate_serving_recipe_structure(bad_cred, context="bad_cred")
            self.assertNotIn(sentinel, str(ctx.exception))
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag .* is forbidden"
            ) as render_ctx:
                _format_flags_and_env(list(cred_flag), {})
            self.assertNotIn(sentinel, str(render_ctx.exception))

        # Positive controls for legitimate non-sensitive ServerArgs options.
        benign_flags = [
            "--bucket-time-to-first-token",
            "0.1",
            "--kt-max-deferred-experts-per-token",
            "4",
            "--max-prefill-tokens",
            "8192",
            "--speculative-num-draft-tokens",
            "4",
            "--hicache-storage-backend",
            "mooncake",
            "--unified-cache-external-linker-backend",
            "mooncake",
            "--watchdog-timeout",
            "300",
        ]
        for tok in benign_flags:
            if tok.startswith("--"):
                self.assertFalse(_is_credential_flag(tok), tok)
        _validate_flag_list(benign_flags, context="benign_flags_ok")
        rendered_benign = _format_flags_and_env(benign_flags, {})
        self.assertIn("--bucket-time-to-first-token 0.1", rendered_benign)
        self.assertIn("--hicache-storage-backend mooncake", rendered_benign)
        self.assertIn(
            "--unified-cache-external-linker-backend mooncake", rendered_benign
        )

        # Real ServerArgs registry parity & drift detection (plus synthetic drift negative probes).
        drift_probe_parser = argparse.ArgumentParser(prog="sglang", allow_abbrev=True)
        drift_probe_parser.add_argument("--api-key", dest="api_key")
        drift_probe_parser.add_argument("--new-secret-opt", dest="new_secret_opt")
        with self.assertRaisesRegex(ValidationError, "secret field drift"):
            verify_secret_flag_registry_parity(
                drift_probe_parser,
                secret_field_names=frozenset({"api_key", "new_secret_opt"}),
            )
        untracked_storage_parser = argparse.ArgumentParser(
            prog="sglang", allow_abbrev=True
        )
        untracked_storage_parser.add_argument("--api-key", dest="api_key")
        untracked_storage_parser.add_argument(
            "--hicache-storage-auth-token", dest="hicache_storage_auth_token"
        )
        with self.assertRaisesRegex(ValidationError, "sensitive option drift"):
            verify_secret_flag_registry_parity(
                untracked_storage_parser,
                secret_field_names=frozenset({"api_key"}),
            )
        try:
            import sglang.srt.server_args as real_sa
        except ImportError:
            real_sa = None
        if real_sa is not None:
            parity_report = verify_secret_flag_registry_parity()
            self.assertTrue(
                set(real_sa.SERVER_ARGS_SECRET_FIELD_NAMES).issubset(
                    SGLANG_SENSITIVE_DEST_NAMES
                )
            )
            self.assertGreater(parity_report["checked_long_options"], 500)
            self.assertGreater(parity_report["checked_unambiguous_prefixes"], 40)

        for env_key in ("SGLANG_ADMIN_API_KEY", "MC_TOKEN", "SGLANG_TOKEN"):
            bad_cred_env = copy.deepcopy(glm_doc)
            bad_cred_env["variants"]["fp8"]["extra_env"][env_key] = sentinel
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env .* is forbidden"
            ) as env_ctx:
                validate_serving_recipe_structure(bad_cred_env, context="bad_cred_env")
            self.assertNotIn(sentinel, str(env_ctx.exception))

        for end_to_end_flag in (
            ["--ap", sentinel],
            [f"--hicache-storage-backend-e={json_sentinel}"],
            [f"--unified-cache-external-linker-c={json_sentinel}"],
        ):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
                rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                rec_doc = _load_yaml(rec_file)
                rec_doc["variants"]["fp8"]["extra_args"].extend(end_to_end_flag)
                rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
                with (
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                ):
                    with self.assertRaisesRegex(
                        ValidationError, "credential/secret CLI flag .* is forbidden"
                    ) as val_ctx:
                        validate_paths([rec_file], sglang_parser_mode="skip")
                    self.assertNotIn(sentinel, str(val_ctx.exception))
                    with self.assertRaisesRegex(
                        ValidationError, "credential/secret CLI flag .* is forbidden"
                    ) as mat_ctx:
                        render_ci_matrix_markdown()
                    self.assertNotIn(sentinel, str(mat_ctx.exception))

        # 6. Consumer-edge closures: MoE-DP long alias, EAGLE3/PP_SPEC=on, PD DCP checkpoint KV arch,
        #    and single-node PP GPU selection across selector + worker.
        bad_moe_dp_long = copy.deepcopy(bad_moe_dp)
        long_args = bad_moe_dp_long["presets"]["decode_ep"]["args"]
        long_args[long_args.index("--moe-dp-size")] = "--moe-data-parallel-size"
        with self.assertRaisesRegex(
            ValidationError,
            "--ep-size \\* --moe-dp-size \\(32 \\* 2\\) must not exceed",
        ):
            validate_serving_recipe_structure(
                bad_moe_dp_long, context="bad_moe_dp_long"
            )
        ok_moe_dp_long = copy.deepcopy(bad_moe_dp_long)
        ok_long_args = ok_moe_dp_long["presets"]["decode_ep"]["args"]
        ok_long_args[ok_long_args.index("--ep-size") + 1] = "16"
        validate_serving_recipe_structure(ok_moe_dp_long, context="ok_moe_dp_long")

        bad_eagle3_pp = copy.deepcopy(ok_pp_nospec)
        bad_eagle3_pp["presets"]["decode_ep"]["args"].extend(
            ["--speculative-algorithm", "EAGLE3"]
        )
        with self.assertRaisesRegex(
            ValidationError, "does not support --speculative-algorithm 'EAGLE3'"
        ):
            validate_serving_recipe_structure(bad_eagle3_pp, context="bad_eagle3_pp")

        bad_pp_spec_on = copy.deepcopy(bad_pp_spec)
        bad_pp_spec_on["presets"]["decode_ep"]["args"][
            bad_pp_spec_on["presets"]["decode_ep"]["args"].index("--attn-dp-size") + 1
        ] = "1"
        bad_pp_spec_on["presets"]["decode_ep"]["args"].remove("--enable-dp-lm-head")
        bad_pp_spec_on["presets"]["decode_ep"].setdefault("env", {})[
            "SGLANG_ENABLE_PP_SPEC"
        ] = "on"
        with self.assertRaisesRegex(
            ValidationError, "SGLANG_ENABLE_PP_SPEC must be a valid SGLang boolean"
        ):
            validate_serving_recipe_structure(bad_pp_spec_on, context="bad_pp_spec_on")
        ok_pp_spec_one = copy.deepcopy(bad_pp_spec_on)
        ok_pp_spec_one["presets"]["decode_ep"]["env"]["SGLANG_ENABLE_PP_SPEC"] = "1"
        validate_serving_recipe_structure(ok_pp_spec_one, context="ok_pp_spec_one")

        # 6a. PD Decode DCP architecture classification strictly from bound variant checkpoint.
        dsv4_doc = _load_yaml(
            FIXTURE_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        dsv_dcp = copy.deepcopy(dsv4_doc)
        dsv_dcp["variants"] = {"default": dsv_dcp["variants"]["default"]}
        dsv_dcp["presets"] = {
            "pd_prefill": copy.deepcopy(glm_doc["presets"]["pd_prefill"]),
            "pd_decode": copy.deepcopy(glm_doc["presets"]["pd_decode"]),
        }
        dsv_dcp["presets"]["pd_prefill"]["select"] = {"features": {}}
        dsv_dcp["presets"]["pd_decode"]["select"] = {"features": {}}
        dsv_dcp["presets"]["pd_decode"]["args"] = [
            "--disaggregation-mode",
            "decode",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--disaggregation-ib-device",
            "{ib_devices}",
            "--page-size",
            "64",
        ]
        dcp_prefill_args = dsv_dcp["presets"]["pd_prefill"]["args"]
        for flag in ("--enable-prefill-cp", "--cp-strategy", "--attn-cp-size"):
            if flag in dcp_prefill_args:
                dcp_idx = dcp_prefill_args.index(flag)
                del dcp_prefill_args[
                    dcp_idx : dcp_idx + (1 if flag == "--enable-prefill-cp" else 2)
                ]
        dsv_dcp["presets"]["pd_prefill"]["args"] = dcp_prefill_args
        bad_dcp_2_to_1 = copy.deepcopy(dsv_dcp)
        bad_dcp_2_to_1["presets"]["pd_prefill"]["args"].extend(["--dcp-size", "2"])
        with self.assertRaisesRegex(
            ValidationError, "unsupported PD DCP topology \\(2 -> 1\\)"
        ):
            validate_serving_recipe_structure(bad_dcp_2_to_1, context="bad_dcp_2_to_1")

        ok_dcp_1_to_2 = copy.deepcopy(dsv_dcp)
        ok_dcp_1_to_2["presets"]["pd_decode"]["args"].extend(["--dcp-size", "2"])
        validate_serving_recipe_structure(ok_dcp_1_to_2, context="ok_dcp_1_to_2")

        ok_dcp_2_to_2 = copy.deepcopy(bad_dcp_2_to_1)
        ok_dcp_2_to_2["presets"]["pd_decode"]["args"].extend(["--dcp-size", "2"])
        validate_serving_recipe_structure(ok_dcp_2_to_2, context="ok_dcp_2_to_2")

        # Same Qwen/Qwen3.8-27B checkpoint under BOTH original logical name AND logical MLA alias
        # (even with --attention-backend flashmla): DCP2 rejected, DCP1 accepted.
        qwen_doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml")
        self.assertFalse(
            _is_mla_model(
                "moonshotai/Kimi-K3",
                "Qwen/Qwen3.8-27B",
                [("--attention-backend", "flashmla", False)],
            )
        )
        for logical_model_id in (
            "Qwen/Qwen3.8-27B",
            "moonshotai/Kimi-K3",
            "deepseek-ai/DeepSeek-V4.1-Flash",
        ):
            qwen_pd_base = copy.deepcopy(qwen_doc)
            qwen_pd_base["model"]["model_id"] = logical_model_id
            qwen_pd_base["variants"]["default"]["hardware"] = "zhenwu_m890"
            qwen_pd_base["presets"] = {
                "pd_prefill": {
                    "hardware": "zhenwu_m890",
                    "topology": {
                        "kind": "pd_disagg",
                        "nodes": 1,
                        "devices_per_node": 2,
                        "role": "prefill",
                    },
                    "tp": 2,
                    "args": [
                        "--attention-backend",
                        "flashmla",
                        "--disaggregation-mode",
                        "prefill",
                        "--disaggregation-transfer-backend",
                        "mooncake",
                        "--disaggregation-ib-device",
                        "{ib_devices}",
                        "--disaggregation-bootstrap-port",
                        "{kv_port}",
                    ],
                    "env": {
                        "MOONCAKE_PROTOCOL": "rdma",
                        "SGLANG_HOST_IP": "{kv_ip}",
                    },
                },
                "pd_decode": {
                    "hardware": "zhenwu_m890",
                    "topology": {
                        "kind": "pd_disagg",
                        "nodes": 1,
                        "devices_per_node": 2,
                        "role": "decode",
                    },
                    "tp": 2,
                    "args": [
                        "--attention-backend",
                        "flashmla",
                        "--dcp-size",
                        "1",
                        "--disaggregation-mode",
                        "decode",
                        "--disaggregation-transfer-backend",
                        "mooncake",
                        "--disaggregation-ib-device",
                        "{ib_devices}",
                    ],
                    "env": {
                        "MOONCAKE_PROTOCOL": "rdma",
                        "SGLANG_HOST_IP": "{kv_ip}",
                    },
                },
            }
            validate_serving_recipe_structure(
                qwen_pd_base, context=f"qwen_dcp1_ok:{logical_model_id}"
            )
            qwen_pd_dcp2 = copy.deepcopy(qwen_pd_base)
            d_list = qwen_pd_dcp2["presets"]["pd_decode"]["args"]
            d_list[d_list.index("--dcp-size") + 1] = "2"
            with self.assertRaisesRegex(
                ValidationError,
                "checkpoint 'Qwen/Qwen3.8-27B-FP8' uses non-MLA KV architecture; "
                "pd_decode --dcp-size > 1 \\(2\\) requires an MLA or hybrid-MLA checkpoint",
            ):
                validate_serving_recipe_structure(
                    qwen_pd_dcp2, context=f"qwen_dcp2_bad:{logical_model_id}"
                )

        # Effective variant hf_model_id overrides ppu.hf_model_id and decides DCP2 admission.
        variant_override_qwen = copy.deepcopy(qwen_pd_base)
        variant_override_qwen["model"]["model_id"] = "moonshotai/Kimi-K3"
        variant_override_qwen["ppu"]["hf_model_id"] = "T-HEAD/Kimi-K3-MXFP4-FP8"
        variant_override_qwen["variants"]["default"]["hf_model_id"] = (
            "Qwen/Qwen3.8-27B-FP8"
        )
        validate_serving_recipe_structure(
            variant_override_qwen, context="variant_override_qwen_dcp1_ok"
        )
        variant_override_qwen_dcp2 = copy.deepcopy(variant_override_qwen)
        vo_args = variant_override_qwen_dcp2["presets"]["pd_decode"]["args"]
        vo_args[vo_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "checkpoint 'Qwen/Qwen3.8-27B-FP8' uses non-MLA KV architecture",
        ):
            validate_serving_recipe_structure(
                variant_override_qwen_dcp2, context="variant_override_qwen_dcp2_bad"
            )

        # Insufficient KV architecture evidence: unverified bound checkpoint OR missing hf_model_id binding.
        unknown_ckpt_dcp1 = copy.deepcopy(qwen_pd_base)
        unknown_ckpt_dcp1["model"]["model_id"] = "deepseek-ai/DeepSeek-V4.1-Flash"
        unknown_ckpt_dcp1["ppu"]["hf_model_id"] = "acme/Unverified-Custom-70B"
        validate_serving_recipe_structure(
            unknown_ckpt_dcp1, context="unknown_ckpt_dcp1_ok"
        )
        unknown_ckpt_dcp2 = copy.deepcopy(unknown_ckpt_dcp1)
        uk_args = unknown_ckpt_dcp2["presets"]["pd_decode"]["args"]
        uk_args[uk_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "insufficient KV architecture evidence for checkpoint 'acme/Unverified-Custom-70B'",
        ):
            validate_serving_recipe_structure(
                unknown_ckpt_dcp2, context="unknown_ckpt_dcp2_bad"
            )

        unbound_ckpt_dcp1 = copy.deepcopy(qwen_pd_base)
        unbound_ckpt_dcp1["model"]["model_id"] = "deepseek-ai/DeepSeek-V4.1-Flash"
        unbound_ckpt_dcp1["ppu"].pop("hf_model_id", None)
        unbound_ckpt_dcp1["variants"]["default"].pop("hf_model_id", None)
        validate_serving_recipe_structure(
            unbound_ckpt_dcp1, context="unbound_ckpt_dcp1_ok"
        )
        unbound_ckpt_dcp2 = copy.deepcopy(unbound_ckpt_dcp1)
        ub_args = unbound_ckpt_dcp2["presets"]["pd_decode"]["args"]
        ub_args[ub_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "insufficient KV architecture evidence .* binds no explicit hf_model_id checkpoint",
        ):
            validate_serving_recipe_structure(
                unbound_ckpt_dcp2, context="unbound_ckpt_dcp2_bad"
            )

        # Direct resolve_recipe with --assets-map + local MLA config.json must NOT bypass
        # missing or unverified hf_model_id binding across all DCP flag spellings and roles.
        with tempfile.TemporaryDirectory() as tmp_dcp:
            dcp_root = Path(tmp_dcp)
            local_mla_dir = dcp_root / "mounted_dsv41"
            local_mla_dir.mkdir()
            (local_mla_dir / "config.json").write_text(
                json.dumps({"architectures": ["DeepseekV4ForCausalLM"]}),
                encoding="utf-8",
            )
            local_qwen_dir = dcp_root / "mounted_qwen"
            local_qwen_dir.mkdir()
            (local_qwen_dir / "config.json").write_text(
                json.dumps({"architectures": ["Qwen3ForCausalLM"]}),
                encoding="utf-8",
            )
            asset_key = dsv_dcp["ppu"]["assets"]["model"]
            tok_key = dsv_dcp["ppu"]["assets"]["tokenizer"]
            mla_assets_file = dcp_root / "assets_mla.yaml"
            mla_assets_file.write_text(
                yaml.safe_dump(
                    {asset_key: str(local_mla_dir), tok_key: str(local_mla_dir)}
                ),
                encoding="utf-8",
            )
            qwen_assets_file = dcp_root / "assets_qwen.yaml"
            qwen_assets_file.write_text(
                yaml.safe_dump(
                    {asset_key: str(local_qwen_dir), tok_key: str(local_qwen_dir)}
                ),
                encoding="utf-8",
            )

            bound_dsv_file = dcp_root / "bound_dsv.yaml"
            bound_dsv_file.write_text(
                yaml.safe_dump(ok_dcp_1_to_2, sort_keys=False), encoding="utf-8"
            )
            # Positive control: bound MLA hf_model_id + local MLA config.json passes both roles.
            for role_preset in ("pd_decode", "pd_prefill"):
                res_ok = resolve_recipe(
                    bound_dsv_file,
                    preset=role_preset,
                    assets_map_path=mla_assets_file,
                )
                self.assertEqual(res_ok["resolved_model"], str(local_mla_dir))

            # Contradictory local non-MLA config.json fails closed even with MLA hf_model_id.
            with self.assertRaisesRegex(
                ValidationError, "uses non-MLA KV architecture"
            ):
                resolve_recipe(
                    bound_dsv_file,
                    preset="pd_decode",
                    assets_map_path=qwen_assets_file,
                )

            # Unbound hf_model_id + local MLA config.json rejected across all DCP2 spellings & roles.
            for dcp_tokens in (
                ["--dcp-size", "2"],
                ["--dcp-size=2"],
                ["--decode-context-parallel-size=2"],
            ):
                unbound_dsv = copy.deepcopy(dsv_dcp)
                unbound_dsv["ppu"].pop("hf_model_id", None)
                unbound_dsv["variants"] = {
                    "default": unbound_dsv["variants"]["default"]
                }
                for v_cfg in unbound_dsv["variants"].values():
                    v_cfg.pop("hf_model_id", None)
                unbound_dsv["presets"]["pd_decode"]["args"].extend(dcp_tokens)
                unbound_dsv_file = dcp_root / "unbound_dsv.yaml"
                unbound_dsv_file.write_text(
                    yaml.safe_dump(unbound_dsv, sort_keys=False), encoding="utf-8"
                )
                for role_preset in ("pd_decode", "pd_prefill"):
                    with self.assertRaisesRegex(
                        ValidationError,
                        "insufficient KV architecture evidence .* binds no explicit hf_model_id checkpoint",
                    ):
                        resolve_recipe(
                            unbound_dsv_file,
                            preset=role_preset,
                            assets_map_path=mla_assets_file,
                        )

            # Unverified bound hf_model_id + local MLA config.json also rejected.
            unverified_dsv = copy.deepcopy(ok_dcp_1_to_2)
            unverified_dsv["ppu"]["hf_model_id"] = "acme/Unverified-Custom-70B"
            unverified_dsv_file = dcp_root / "unverified_dsv.yaml"
            unverified_dsv_file.write_text(
                yaml.safe_dump(unverified_dsv, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValidationError,
                "insufficient KV architecture evidence for checkpoint 'acme/Unverified-Custom-70B'",
            ):
                resolve_recipe(
                    unverified_dsv_file,
                    preset="pd_decode",
                    assets_map_path=mla_assets_file,
                )

        # 6b. Single-node PP GPU selection: TP1xPP2 with gpu-id-step=2 -> GPUs [0, 1] admitted
        #     across auto-select, explicit select, cluster_width, and recipe_runner.run;
        #     step=1 positive control and out-of-bounds/duplicate/strided/width/PD/multi-node rejections.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            results_dir = root / "artifacts/results"
            results_dir.mkdir(parents=True)
            model_mount = root / "mounted-model"
            model_mount.mkdir(parents=True)

            qwen_rec_file = root / "test/ppu/recipes/fixture/loader.yaml"
            qwen_pol_file = root / "test/ppu/policy/models/fixture-loader.yaml"
            orig_qwen_rec = _load_yaml(qwen_rec_file)

            @contextlib.contextmanager
            def _fake_server(_cfg, _stage, res, _timeout):
                res["cold_start_s"] = 1.0
                yield

            for step_val in ("2", "1"):
                pp_rec = copy.deepcopy(orig_qwen_rec)
                pp_rec["ppu"]["topology"] = {
                    "kind": "single_node",
                    "nodes": 1,
                    "devices_per_node": 2,
                }
                pp_rec["variants"]["default"]["topology"] = {
                    "kind": "single_node",
                    "nodes": 1,
                    "devices_per_node": 2,
                }
                pp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
                pp_rec["variants"]["default"]["extra_args"] = [
                    "--tp-size",
                    "1",
                    "--pp-size",
                    "2",
                    "--gpu-id-step",
                    step_val,
                    "--disable-overlap-schedule",
                ]
                pp_rec["model"]["base_args"] = []
                qwen_rec_file.write_text(yaml.safe_dump(pp_rec, sort_keys=False))

                with (
                    patch.dict(
                        os.environ,
                        {
                            "RECIPE_PPU_COUNT": "2",
                            "PPU_RECIPE_CONTAINER_MODEL": str(model_mount),
                        },
                        clear=False,
                    ),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.server", side_effect=_fake_server) as mock_srv,
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    resolved_pp = resolve_recipe(
                        qwen_rec_file, policy_path=qwen_pol_file, tier="fast_sanity"
                    )
                    self.assertEqual(resolved_pp["tp_size"], 1)
                    self.assertEqual(resolved_pp["pp_size"], 2)
                    self.assertEqual(resolved_pp["dp_size"], 1)
                    self.assertEqual(resolved_pp["launched_gpu_ids"], [0, 1])
                    try:
                        from sglang.srt.weight_cache.protocol import (
                            compute_local_gpu_id,
                        )
                    except ImportError:
                        compute_local_gpu_id = None
                    if compute_local_gpu_id is not None:
                        runtime_gpus = [
                            compute_local_gpu_id(
                                pp_rank=pp_r,
                                tp_rank=0,
                                pp_size_per_node=2,
                                tp_size_per_node=1,
                                base_gpu_id=0,
                                gpu_id_step=int(step_val),
                            )
                            for pp_r in range(2)
                        ]
                        self.assertEqual(resolved_pp["launched_gpu_ids"], runtime_gpus)
                    self.assertEqual(
                        resolve_launched_gpu_ids(resolved_pp, context="fixture-loader"),
                        [0, 1],
                    )
                    self.assertEqual(cluster_width(qwen_pol_file, "fast_sanity"), 2)
                    self.assertEqual(
                        select("fast_sanity", "fixture-loader"),
                        {"include": [{"model": "fixture-loader", "ppu_count": 2}]},
                    )
                    self.assertIn(
                        {"model": "fixture-loader", "ppu_count": 2},
                        select("fast_sanity", "")["include"],
                    )
                    run_out = run(qwen_pol_file, "fast_sanity", 0.0)
                    self.assertEqual(run_out["outcome"], "pass")
                    mock_srv.assert_called_once()
                    mock_probes.assert_called_once()

                    # Device-width mismatch rejected in single-node worker.
                    with patch.dict(os.environ, {"RECIPE_PPU_COUNT": "4"}, clear=False):
                        with self.assertRaisesRegex(
                            ValueError, "incorrect recipe identity or device width"
                        ):
                            run(qwen_pol_file, "fast_sanity", 0.0)

            # Duplicate GPU slots (TP2 x PP2 with gpu-id-step=2 -> [0, 2, 2, 4]) rejected.
            dup_pp_rec = copy.deepcopy(orig_qwen_rec)
            dup_pp_rec["ppu"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 8,
            }
            dup_pp_rec["variants"]["default"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 8,
            }
            dup_pp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            dup_extra = dup_pp_rec["variants"]["default"]["extra_args"]
            dup_extra[dup_extra.index("--tp-size") + 1] = "2"
            dup_extra.extend(
                [
                    "--pp-size",
                    "2",
                    "--gpu-id-step",
                    "2",
                    "--disable-overlap-schedule",
                ]
            )
            dup_pp_rec["model"]["base_args"] = []
            with self.assertRaisesRegex(ValidationError, "duplicate local GPU IDs"):
                validate_serving_recipe_structure(dup_pp_rec, context="dup_pp_rec")

            # Strided TP2 x PP1 with gpu-id-step=2 on 4-device node -> [0, 2]:
            # skipped by auto-select, rejected by explicit select, cluster_width, and worker.
            strided_tp_rec = copy.deepcopy(orig_qwen_rec)
            strided_tp_rec["ppu"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 4,
            }
            strided_tp_rec["variants"]["default"]["topology"] = {
                "kind": "single_node",
                "nodes": 1,
                "devices_per_node": 4,
            }
            strided_tp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            strided_extra = strided_tp_rec["variants"]["default"]["extra_args"]
            strided_extra[strided_extra.index("--tp-size") + 1] = "2"
            strided_extra.extend(["--gpu-id-step", "2"])
            strided_tp_rec["model"]["base_args"] = []
            qwen_rec_file.write_text(yaml.safe_dump(strided_tp_rec, sort_keys=False))
            with (
                patch.dict(
                    os.environ,
                    {
                        "RECIPE_PPU_COUNT": "2",
                        "PPU_RECIPE_CONTAINER_MODEL": str(model_mount),
                    },
                    clear=False,
                ),
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
                patch("recipe_runner.REPO_ROOT", root),
                patch("recipe_runner.RESULTS", results_dir),
            ):
                auto_models = [
                    item["model"] for item in select("fast_sanity", "")["include"]
                ]
                self.assertNotIn("fixture-loader", auto_models)
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    select("fast_sanity", "fixture-loader")
                with self.assertRaisesRegex(
                    ValueError, "incorrect recipe identity or device width"
                ):
                    run(qwen_pol_file, "fast_sanity", 0.0)

            # Restore Qwen recipe and verify PD & multi-node policies rejected in single-node worker.
            qwen_rec_file.write_text(yaml.safe_dump(orig_qwen_rec, sort_keys=False))
            glm_rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            rec_doc = _load_yaml(glm_rec_file)
            rec_doc["presets"]["decode_ep"]["topology"] = {
                "kind": "multi_node_ep",
                "nodes": 2,
                "devices_per_node": 4,
            }
            rec_doc["presets"]["decode_ep"]["tp"] = 8
            ep_a = rec_doc["presets"]["decode_ep"]["args"]
            ep_a[ep_a.index("--attn-dp-size") + 1] = "8"
            ep_a[ep_a.index("--nnodes") + 1] = "2"
            glm_rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
            pol_file = root / "test/ppu/policy/models/glm-5.3.yaml"
            for bad_preset in ("pd_decode", "decode_ep"):
                pol_doc = _load_yaml(pol_file)
                pol_doc["tiers"] = {"fast_sanity": pol_doc["tiers"]["fast_sanity"]}
                pol_doc["tiers"]["fast_sanity"]["preset"] = bad_preset
                pol_file.write_text(yaml.safe_dump(pol_doc, sort_keys=False))
                with (
                    patch.dict(os.environ, {"RECIPE_PPU_COUNT": "8"}, clear=False),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.cached_model_path") as mock_cache,
                    patch("recipe_runner.server") as mock_srv,
                ):
                    with self.assertRaisesRegex(
                        ValueError, "unsupported single-node worker topology"
                    ):
                        run(pol_file, "fast_sanity", 0.0)
                    mock_cache.assert_not_called()
                    mock_srv.assert_not_called()

    def test_multivariant_isolation_guard_and_allow_shared_fields(self):
        glm_doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        validate_serving_recipe_structure(glm_doc, context="glm_control")

        # 1. Silent inheritance (omitting any isolated field on a non-default variant) fails closed.
        for missing_field in (
            "assets",
            "hf_model_id",
            "served_name",
        ):
            bad = copy.deepcopy(glm_doc)
            bad["variants"]["fp8"].pop(missing_field)
            with self.assertRaisesRegex(
                ValidationError,
                rf"requires explicit '{missing_field}' on non-default variant 'fp8'",
            ):
                validate_serving_recipe_structure(bad, context="missing_field")

        # 2. Explicit duplication of default/top-level values without allow_shared_fields fails closed.
        dup_assets = copy.deepcopy(glm_doc)
        dup_assets["variants"]["fp8"]["assets"] = copy.deepcopy(
            glm_doc["ppu"]["assets"]
        )
        with self.assertRaisesRegex(ValidationError, r"assets\.model.*duplicates"):
            validate_serving_recipe_structure(dup_assets, context="dup_assets")

        for field, dup_val in (
            ("hf_model_id", glm_doc["ppu"]["hf_model_id"]),
            ("served_name", glm_doc["ppu"]["served_name"]),
        ):
            dup = copy.deepcopy(glm_doc)
            dup["variants"]["fp8"][field] = dup_val
            with self.assertRaisesRegex(
                ValidationError, rf"{field}.*duplicates default/top-level"
            ):
                validate_serving_recipe_structure(dup, context=f"dup_{field}")

        # 3. Colliding values between two non-default variants fail closed.
        sibling_dup = copy.deepcopy(glm_doc)
        sibling_dup["variants"]["w8a8_810e"]["served_name"] = sibling_dup["variants"][
            "fp8"
        ]["served_name"]
        with self.assertRaisesRegex(
            ValidationError,
            r"served_name.*duplicates variant '(?:fp8|w8a8_810e)'",
        ):
            validate_serving_recipe_structure(sibling_dup, context="sibling_dup")

        # 4. Unsupported or duplicate allow_shared_fields fail closed.
        bad_exempt = copy.deepcopy(glm_doc)
        bad_exempt["variants"]["fp8"]["allow_shared_fields"] = ["precision"]
        with self.assertRaisesRegex(
            ValidationError, "allow_shared_fields has unsupported field"
        ):
            validate_serving_recipe_structure(bad_exempt, context="bad_exempt")

        dup_exempt = copy.deepcopy(glm_doc)
        dup_exempt["variants"]["fp8"]["allow_shared_fields"] = [
            "served_name",
            "served_name",
        ]
        with self.assertRaisesRegex(
            ValidationError, "allow_shared_fields must not contain duplicates"
        ):
            validate_serving_recipe_structure(dup_exempt, context="dup_exempt")

        # 5. Positive control: explicit allow_shared_fields permits intentional sharing only for listed fields.
        shared_ok = copy.deepcopy(glm_doc)
        shared_ok["variants"]["fp8"].pop("served_name")
        shared_ok["variants"]["fp8"]["allow_shared_fields"] = ["served_name"]
        validate_serving_recipe_structure(shared_ok, context="shared_ok")

        shared_ok["variants"]["fp8"].pop("hf_model_id")
        with self.assertRaisesRegex(ValidationError, "requires explicit 'hf_model_id'"):
            validate_serving_recipe_structure(shared_ok, context="partial_exempt")

        # 6. Fallback identity equivalence & exempted-sibling collision fail closed.
        fallback_dup = copy.deepcopy(glm_doc)
        for blk in (fallback_dup["ppu"], fallback_dup["variants"]["default"]):
            blk.pop("served_name", None)
            blk.pop("hf_model_id", None)
        fallback_dup["variants"]["fp8"]["served_name"] = fallback_dup["ppu"]["assets"][
            "model"
        ]
        with self.assertRaisesRegex(
            ValidationError, r"served_name.*duplicates default/top-level value"
        ):
            validate_serving_recipe_structure(
                fallback_dup, context="fallback_dup_served_name"
            )

        fallback_hf = copy.deepcopy(glm_doc)
        for blk in (fallback_hf["ppu"], fallback_hf["variants"]["default"]):
            blk.pop("hf_model_id", None)
        fallback_hf["variants"]["fp8"]["hf_model_id"] = fallback_hf["model"]["model_id"]
        with self.assertRaisesRegex(
            ValidationError, r"hf_model_id.*duplicates default/top-level value"
        ):
            validate_serving_recipe_structure(fallback_hf, context="fallback_dup_hf")

        exempt_collision = copy.deepcopy(glm_doc)
        exempt_collision["variants"]["fp8"]["allow_shared_fields"] = [
            "served_name",
            "assets",
        ]
        exempt_collision["variants"]["w8a8_810e"]["served_name"] = exempt_collision[
            "variants"
        ]["fp8"]["served_name"]
        with self.assertRaisesRegex(
            ValidationError, r"w8a8_810e\.served_name.*duplicates variant 'fp8'"
        ):
            validate_serving_recipe_structure(
                exempt_collision, context="exempt_collision"
            )

    def test_multivariant_assets_map_runtime_collision_isolation(self):
        glm_doc = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rec_path = tmp_dir / "GLM-5.3.yaml"
            rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))

            # 1. Colliding assets_map fails closed across resolve entrypoints (including trailing slash/dot).
            colliding_map = tmp_dir / "colliding_assets.yaml"
            colliding_map.write_text(
                yaml.safe_dump(
                    {
                        "models": {
                            "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                            "glm-5.3-fp8": "/models/glm-5.3-fp8",
                            "glm-5.3-810e-w8a8": "/models/./glm-5.3-fp8/",
                        }
                    },
                    sort_keys=False,
                )
            )
            for vname in ("default", "fp8", "w8a8_810e"):
                with self.assertRaisesRegex(
                    ValidationError, r"assets_map resolves model asset.*colliding with"
                ):
                    resolve_recipe(
                        rec_path, variant=vname, assets_map_path=colliding_map
                    )

            # Symlink aliases on disk also collide.
            real_fp8 = tmp_dir / "real_fp8"
            real_fp8.mkdir()
            sym_w8a8 = tmp_dir / "sym_w8a8"
            sym_w8a8.symlink_to(real_fp8)
            sym_map = tmp_dir / "symlink_assets.yaml"
            sym_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": str(real_fp8),
                        "glm-5.3-810e-w8a8": str(sym_w8a8),
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError, r"assets_map resolves model asset.*colliding with"
            ):
                resolve_recipe(rec_path, variant="w8a8_810e", assets_map_path=sym_map)

            # 2. Distinct paths pass as positive control.
            distinct_map = tmp_dir / "distinct_assets.yaml"
            distinct_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": "/models/glm-5.3-fp8",
                        "glm-5.3-810e-w8a8": "/models/glm-5.3-810e-w8a8",
                    },
                    sort_keys=False,
                )
            )
            res_w8a8 = resolve_recipe(
                rec_path, variant="w8a8_810e", assets_map_path=distinct_map
            )
            self.assertEqual(
                res_w8a8["argv"][res_w8a8["argv"].index("--model-path") + 1],
                "/models/glm-5.3-810e-w8a8",
            )

            # 3. Exempted variant may share checkpoint via assets_map, while unexempted sibling colliding with it fails.
            exempt_rec = copy.deepcopy(glm_doc)
            exempt_rec["variants"]["fp8"]["allow_shared_fields"] = ["assets"]
            exempt_path = tmp_dir / "GLM-5.3-exempt.yaml"
            exempt_path.write_text(yaml.safe_dump(exempt_rec, sort_keys=False))

            shared_ok_map = tmp_dir / "shared_ok.yaml"
            shared_ok_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/shared",
                        "glm-5.3-fp8": "/models/shared/",
                        "glm-5.3-810e-w8a8": "/models/w8a8",
                    },
                    sort_keys=False,
                )
            )
            res_shared = resolve_recipe(
                exempt_path, variant="fp8", assets_map_path=shared_ok_map
            )
            self.assertEqual(
                res_shared["argv"][res_shared["argv"].index("--model-path") + 1],
                "/models/shared/",
            )

            shared_collide_map = tmp_dir / "shared_collide.yaml"
            shared_collide_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/mxfp4",
                        "glm-5.3-fp8": "/models/shared",
                        "glm-5.3-810e-w8a8": "/models/shared/",
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError,
                r"w8a8_810e: assets_map resolves.*colliding with variant 'fp8'",
            ):
                resolve_recipe(
                    exempt_path, variant="w8a8_810e", assets_map_path=shared_collide_map
                )

    def test_stray_serving_recipe_scan_blocks_wild_copies_and_allows_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            (root / "configs").mkdir()
            (root / "configs/other.yaml").write_text(
                "schema_version: custom/v1\nfoo: bar\n", encoding="utf-8"
            )
            valid_recipe = (root / "test/ppu/recipes/fixture/loader.yaml").read_text(
                encoding="utf-8"
            )
            escaped_recipe = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                'schema_version: "ppu-serving\\u002fv1"',
                1,
            )
            quoted_unescaped = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                '"schema_version": ppu-serving/v1',
                1,
            )
            quoted_escaped = valid_recipe.replace(
                "schema_version: ppu-serving/v1",
                '"schema_version": "ppu-serving\\u002fv1"',
                1,
            )
            flow_escaped = json.dumps(
                yaml.safe_load(valid_recipe), ensure_ascii=True
            ).replace('"ppu-serving/v1"', '"ppu-serving\\u002fv1"', 1)

            with patch("ppu_recipe.REPO_ROOT", root):
                self.assertEqual(scan_stray_serving_recipes(root), [])
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(
                        ppu_recipe_main(
                            ["validate", "--all", "--sglang-parser", "skip"]
                        ),
                        0,
                    )

                stray = root / "test/ppu/candidate_case/light_perf/loader.yaml"
                stray.parent.mkdir(parents=True)
                stray.write_text(valid_recipe, encoding="utf-8")
                err_all = io.StringIO()
                with contextlib.redirect_stderr(err_all):
                    rc_all = ppu_recipe_main(
                        ["validate", "--all", "--sglang-parser", "skip"]
                    )
                self.assertEqual(rc_all, 1)
                self.assertIn("stray 'ppu-serving/v1'", err_all.getvalue())
                with self.assertRaisesRegex(ValidationError, "must reside under"):
                    validate_paths([stray], sglang_parser_mode="skip")
                stray.unlink()

                for rel, body in (
                    ("configs/multi.yml", "---\nfoo: 1\n---\n" + valid_recipe),
                    ("test/ppu/recipes/fixture/Stray.yml", valid_recipe),
                    ("test/ppu/recipes/fixture/.hidden.yaml", escaped_recipe),
                    (
                        "configs/tag_unescaped.yml",
                        "---\nref: !Ref CommonSetting\n---\n" + quoted_unescaped,
                    ),
                    (
                        "configs/tag_escaped.yaml",
                        "---\nref: !Ref CommonSetting\n---\n" + quoted_escaped,
                    ),
                    (
                        "configs/jinja_broken.yml",
                        "---\nfoo: {{ broken }\n---\n" + quoted_escaped,
                    ),
                    (
                        "configs/jinja_broken_inline_flow.yml",
                        "---\nfoo: {{ broken }\n--- " + flow_escaped + "\n",
                    ),
                ):
                    target = root / rel
                    target.write_text(body, encoding="utf-8")
                    with self.assertRaisesRegex(ValidationError, re.escape(rel)):
                        scan_stray_serving_recipes(root)
                    for cli_args in (
                        ["validate", "--sglang-parser", "skip"],
                        ["validate", "--all", "--sglang-parser", "skip"],
                    ):
                        err_cli = io.StringIO()
                        with contextlib.redirect_stderr(err_cli):
                            rc_cli = ppu_recipe_main(cli_args)
                        self.assertEqual(rc_cli, 1)
                        self.assertIn(rel, err_cli.getvalue())
                    target.unlink()

                benign_tag = root / "configs/tag_benign.yaml"
                benign_tag.write_text(
                    '---\nref: !Ref CommonSetting\n---\n"schema_version": custom/v1\n',
                    encoding="utf-8",
                )
                self.assertEqual(scan_stray_serving_recipes(root), [])
                benign_tag.unlink()

    def test_resolved_command_diff_and_pr_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base_dir = root / "base"
            head_dir = root / "head"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(FIXTURE_ROOT / "test/ppu", head_dir / "test/ppu")

            self.assertEqual(
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=head_dir,
                    only_when_changed=True,
                    include_signoff_hint=True,
                ),
                "",
            )

            qwen_head = head_dir / "test/ppu/recipes/fixture/loader.yaml"
            qwen_doc = _load_yaml(qwen_head)
            qwen_doc["ppu"]["topology"]["devices_per_node"] = 4
            qwen_doc["ppu"]["external_env"] = [
                "HGGC_EMBEDDED_COPY_THRESHOLD",
                "SGLANG_NSA_DUAL_STREAM",
            ]
            qwen_doc["variants"]["default"]["topology"]["devices_per_node"] = 4
            qwen_doc["variants"]["default"]["extra_env"] = {}
            qwen_doc["variants"]["default"]["extra_args"] = [
                "--tp-size",
                "4",
                "--dtype",
                "bfloat16",
                "--context-length",
                "16384",
                "--disable-custom-all-reduce",
                "--trust-remote-code",
            ]
            qwen_doc["model"]["base_env"] = {"SGLANG_NSA_DUAL_STREAM": "1"}
            qwen_head.write_text(yaml.safe_dump(qwen_doc, sort_keys=False))

            qwen_pol_head = head_dir / "test/ppu/policy/models/fixture-loader.yaml"
            qwen_pol_doc = _load_yaml(qwen_pol_head)
            glm_pol_doc = _load_yaml(head_dir / "test/ppu/policy/models/glm-5.3.yaml")
            qwen_pol_doc["accuracy_gate"] = copy.deepcopy(glm_pol_doc["accuracy_gate"])
            qwen_pol_doc["tiers"]["model_sanity"] = copy.deepcopy(
                glm_pol_doc["tiers"]["model_sanity"]
            )
            qwen_pol_head.write_text(yaml.safe_dump(qwen_pol_doc, sort_keys=False))

            diff_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=head_dir,
                only_when_changed=True,
                include_signoff_hint=True,
            )
            self.assertIn("## Resolved Command Diff (base -> head)", diff_md)
            self.assertIn("test/ppu/recipes/fixture/loader.yaml", diff_md)
            self.assertIn("--tp-size 1", diff_md)
            self.assertIn("--tp-size 4", diff_md)
            self.assertIn("+ SGLANG_NSA_DUAL_STREAM=1", diff_md)
            self.assertIn("`—` -> `model_sanity`", diff_md)
            self.assertIn("### Model Recipe Sign-off Checklist", diff_md)

            meta_head = root / "meta_head"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", meta_head / "test/ppu")
            glm_meta = meta_head / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            glm_doc = _load_yaml(glm_meta)
            raw_notes = glm_doc.get("notes", "")
            if isinstance(raw_notes, list):
                raw_notes = "\n".join(str(item) for item in raw_notes)
            glm_doc["notes"] = (raw_notes + " Updated note.").strip()
            glm_meta.write_text(yaml.safe_dump(glm_doc, sort_keys=False))
            meta_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=meta_head,
                only_when_changed=True,
            )
            self.assertIn("_No resolved argv, env, or tier changes", meta_md)

            git_repo = root / "git_repo"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", git_repo / "test/ppu")
            subprocess.run(["git", "init", "-q"], cwd=git_repo, check=True)
            subprocess.run(
                ["git", "config", "user.name", "Test"], cwd=git_repo, check=True
            )
            subprocess.run(
                ["git", "config", "user.email", "test@example.com"],
                cwd=git_repo,
                check=True,
            )
            subprocess.run(["git", "add", "."], cwd=git_repo, check=True)
            subprocess.run(
                ["git", "commit", "-q", "--no-verify", "-m", "base"],
                cwd=git_repo,
                check=True,
            )
            base_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=git_repo, text=True
            ).strip()
            shutil.copy2(qwen_head, git_repo / "test/ppu/recipes/fixture/loader.yaml")
            cli_md = render_resolved_diff_markdown(
                base_ref=base_sha,
                repo_root=git_repo,
                only_when_changed=True,
            )
            self.assertIn("--tp-size 4", cli_md)

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = ppu_recipe_main(
                    [
                        "diff",
                        "--base-root",
                        str(base_dir),
                        "--head-root",
                        str(head_dir),
                        "--only-when-changed",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Resolved Command Diff", out_buf.getvalue())

            tpl = (REPO_ROOT / ".github/pull_request_template.md").read_text(
                encoding="utf-8"
            )
            for required in (
                "Model Recipe Sign-off",
                "Resolved Command Diff",
                "HTTP 200",
                "replaces_legacy_cases",
            ):
                self.assertIn(required, tpl)

            self.assertEqual(_md_code("a``b"), "``` a``b ```")

            leak_base = root / "leak_base"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", leak_base / "test/ppu")
            qwen_leak = leak_base / "test/ppu/recipes/fixture/10.24.3.8.yaml"
            qwen_leak.write_text(
                (leak_base / "test/ppu/recipes/fixture/loader.yaml").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValidationError, "ipv4_literal") as ctx:
                render_resolved_diff_markdown(
                    base_root=leak_base,
                    head_root=base_dir,
                    only_when_changed=True,
                )
            self.assertNotIn("10.24.3.8", str(ctx.exception))

            fake_cred = "ghp_REVIEW_ONLY_12345678"
            cred_rec = _load_yaml(
                FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            )
            cred_rec["ppu"]["served_name"] = fake_cred
            cred_rec["variants"]["default"]["served_name"] = fake_cred
            cred_rec["variants"]["fp8"]["served_name"] = fake_cred
            with self.assertRaisesRegex(ValidationError, "redacted") as cred_ctx:
                validate_serving_recipe_structure(cred_rec, context="cred_leak")
            self.assertNotIn(fake_cred, str(cred_ctx.exception))

            cred_cli = root / "cred_cli"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", cred_cli / "test/ppu")
            cred_rec_path = cred_cli / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            cred_rec_path.write_text(yaml.safe_dump(cred_rec, sort_keys=False))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/ci/ppu/ppu_recipe.py"),
                    "validate",
                    str(cred_rec_path),
                    "--sglang-parser",
                    "skip",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertNotIn(fake_cred, proc.stdout)
            self.assertNotIn(fake_cred, proc.stderr)

            # Single-quoted Unicode escapes and block scalars in valid non-serving YAML
            # must not trigger OverflowError or false-positive stray detection.
            with tempfile.TemporaryDirectory() as stray_tmp:
                stray_root = Path(stray_tmp).resolve()
                (stray_root / "test/ppu/recipes/fixture").mkdir(parents=True)
                (stray_root / "test/ppu/recipes/fixture/loader.yaml").write_text(
                    (FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml").read_text(
                        encoding="utf-8"
                    ),
                    encoding="utf-8",
                )
                (stray_root / "docs").mkdir()
                (stray_root / "docs/safe_literal.yaml").write_text(
                    "custom: '\\UFFFFFFFF'\nliteral: 'ppu-serving\\u002fv1'\nnotes: |\n  schema_version: ppu-serving/v1\n",
                    encoding="utf-8",
                )
                (stray_root / "docs/single_quote_schema.yaml").write_text(
                    "schema_version: 'ppu-serving\\u002fv1'\n",
                    encoding="utf-8",
                )
                self.assertEqual(scan_stray_serving_recipes(stray_root), [])

            # Long github_pat_ suffixes and sibling variant names with credentials must
            # be completely redacted (zero leaked suffix), and plaintext auth flags/tokens
            # must be rejected before diff/validation output.
            long_pat = "github_pat_" + ("11ABCDEF_" * 9 + "XYZ9")
            sib_rec = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
            sib_rec["variants"][long_pat] = copy.deepcopy(sib_rec["variants"]["fp8"])
            sib_rec["variants"][long_pat]["served_name"] = sib_rec["variants"]["fp8"][
                "served_name"
            ]
            with self.assertRaises(ValidationError) as sib_ctx:
                validate_serving_recipe_structure(sib_rec, context="sib_cred")
            self.assertNotIn("11ABCDEF", str(sib_ctx.exception))
            self.assertNotIn(long_pat, _redact_error_text(str(sib_ctx.exception)))

            sk_token = "sk-test-" + "x" * 16
            for flag_pair in (["--api-key", sk_token], [f"--api-key={sk_token}"]):
                auth_rec = _load_yaml(
                    FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml"
                )
                auth_rec["model"]["base_args"] = [
                    *auth_rec["model"]["base_args"],
                    *flag_pair,
                ]
                with self.assertRaisesRegex(
                    ValidationError, "credential/secret CLI flag|auth credential"
                ):
                    validate_serving_recipe_structure(auth_rec, context="auth_flag")

            # Even if a historical base snapshot contains an auth flag/key, diff must
            # either reject via the redaction gate or emit a sanitized <unresolved> row,
            # never leaking the credential or env secret. Direct diff redaction gate also
            # blocks plaintext --api-key / sk- / Bearer strings.
            auth_base = root / "auth_base"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", auth_base / "test/ppu")
            qwen_auth = auth_base / "test/ppu/recipes/fixture/loader.yaml"
            auth_doc = _load_yaml(qwen_auth)
            auth_doc["model"]["base_args"].extend(["--api-key", sk_token])
            qwen_auth.write_text(
                yaml.safe_dump(auth_doc, sort_keys=False), encoding="utf-8"
            )
            diff_out = render_resolved_diff_markdown(
                base_root=auth_base,
                head_root=base_dir,
                only_when_changed=True,
            )
            self.assertIn("<unresolved:", diff_out)
            self.assertNotIn(sk_token, diff_out)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag|auth credential"
            ) as head_auth_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=auth_base,
                    only_when_changed=True,
                )
            self.assertNotIn(sk_token, _redact_error_text(str(head_auth_ctx.exception)))
            self.assertTrue(_scan_text(f"+ --api-key {sk_token}", context="diff_line"))
            self.assertTrue(
                _scan_text("Bearer secret_token_12345678", context="diff_line")
            )

            # Cover all SGLang SERVER_ARGS_SECRET_FIELD_NAMES, WATERMARK_SECRET_FIELD_NAMES,
            # argparse unambiguous prefixes, env vars, and generic auth suffixes without
            # false-positives on non-secret server/tokenizer/cache flags.
            admin_cred = "R2_REVIEW_ONLY_ADMIN_CREDENTIAL_123456789"
            for secret_flags in (
                ["--admin-api-key", admin_cred],
                [f"--admin-api-key={admin_cred}"],
                ["--admin-api", admin_cred],
                ["--ssl-keyfile-password", admin_cred],
                ["--hicache-storage-backend-extra-config", f'{{"ak":"{admin_cred}"}}'],
                ["--unified-cache-external-linker-config", f'{{"sk":"{admin_cred}"}}'],
                ["--watermark-key", admin_cred],
                ["--watermark-key-b", admin_cred],
                ["--watermark-config", f'{{"key":"{admin_cred}"}}'],
                ["--watermark-c", admin_cred],
                [f"--watermark-c={admin_cred}"],
                ["--watermark", admin_cred],
                [f"--watermark={admin_cred}"],
                ["--service-token", admin_cred],
                [f"--service-token={admin_cred}"],
            ):
                sec_rec = _load_yaml(
                    FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml"
                )
                sec_rec["model"]["base_args"] = [
                    *sec_rec["model"]["base_args"],
                    *secret_flags,
                ]
                with self.assertRaisesRegex(
                    ValidationError, "credential/secret CLI flag|auth credential"
                ):
                    validate_serving_recipe_structure(
                        sec_rec, context="sgl_secret_flag"
                    )
                joined = " ".join(secret_flags)
                self.assertTrue(_scan_text(joined, context="secret_scan"), secret_flags)
                self.assertNotIn(admin_cred, _redact_error_text(joined))

            env_rec = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml")
            env_rec["model"]["base_env"] = {"SGLANG_ADMIN_API_KEY": admin_cred}
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env|credential env var"
            ) as e_ctx:
                validate_serving_recipe_structure(env_rec, context="sgl_secret_env")
            self.assertNotIn(admin_cred, str(e_ctx.exception))
            self.assertNotIn(
                admin_cred, _redact_error_text(f"SGLANG_ADMIN_API_KEY={admin_cred}")
            )

            admin_base = root / "admin_base"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", admin_base / "test/ppu")
            qwen_admin = admin_base / "test/ppu/recipes/fixture/loader.yaml"
            admin_doc = _load_yaml(qwen_admin)
            admin_doc["model"]["base_args"].extend(["--admin-api-key", admin_cred])
            qwen_admin.write_text(
                yaml.safe_dump(admin_doc, sort_keys=False), encoding="utf-8"
            )
            admin_diff_out = render_resolved_diff_markdown(
                base_root=admin_base,
                head_root=base_dir,
                only_when_changed=True,
            )
            self.assertIn("<unresolved:", admin_diff_out)
            self.assertNotIn(admin_cred, admin_diff_out)
            with self.assertRaisesRegex(
                ValidationError, "credential/secret CLI flag|auth credential"
            ) as head_admin_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=admin_base,
                    only_when_changed=True,
                )
            self.assertNotIn(
                admin_cred, _redact_error_text(str(head_admin_ctx.exception))
            )

            # Unclosed-quote YAML parse errors containing SGLANG_ADMIN_API_KEY must be
            # scrubbed cleanly across both Python API (_load_yaml) and validate CLI stderr,
            # and historical SGLANG_TOKEN / MC_ACCESS_TOKEN in base snapshots must not leak.
            bad_yaml_path = admin_base / "test/ppu/recipes/fixture/BrokenSecret.yaml"
            bad_yaml_path.write_text(
                f'model:\n  base_env:\n    SGLANG_ADMIN_API_KEY: "{admin_cred}\n',
                encoding="utf-8",
            )
            with self.assertRaises(ValidationError) as yaml_err_ctx:
                _load_yaml(bad_yaml_path)
            self.assertNotIn(admin_cred, str(yaml_err_ctx.exception))
            broken_cli = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts/ci/ppu/ppu_recipe.py"),
                    "validate",
                    str(bad_yaml_path),
                    "--sglang-parser",
                    "skip",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(broken_cli.returncode, 1)
            self.assertNotIn(admin_cred, broken_cli.stdout + broken_cli.stderr)

            token_base = root / "token_base"
            shutil.copytree(FIXTURE_ROOT / "test/ppu", token_base / "test/ppu")
            qwen_tok = token_base / "test/ppu/recipes/fixture/loader.yaml"
            tok_doc = _load_yaml(qwen_tok)
            tok_doc["model"]["base_env"] = {"SGLANG_TOKEN": admin_cred}
            qwen_tok.write_text(
                yaml.safe_dump(tok_doc, sort_keys=False), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ValidationError, "redaction gate blocked diff output"
            ) as tok_diff_ctx:
                render_resolved_diff_markdown(
                    base_root=token_base,
                    head_root=base_dir,
                    only_when_changed=True,
                )
            self.assertNotIn(admin_cred, str(tok_diff_ctx.exception))
            with self.assertRaisesRegex(
                ValidationError, "credential/secret env|credential env var"
            ) as head_tok_ctx:
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=token_base,
                    only_when_changed=True,
                )
            self.assertNotIn(
                admin_cred, _redact_error_text(str(head_tok_ctx.exception))
            )
            self.assertTrue(
                _scan_text(f"- SGLANG_TOKEN={admin_cred}", context="diff_line")
            )

            # Non-secret server/cache/watermark/tokenizer flags must not be misclassified.
            for safe_flags in (
                ["--hicache-storage-backend", "mooncake"],
                ["--unified-cache-external-linker-backend", "local"],
                ["--watermark-context-window", "4"],
                ["--watermark-mixing-probability", "0.5"],
                ["--watermark-max-probability", "0.9"],
                ["--watermark-default-enabled"],
                ["--watermark-enforce-all"],
                ["--bucket-time-to-first-token", "1.0"],
                ["--kt-max-deferred-experts-per-token", "2"],
                ["--speculative-num-draft-tokens", "3"],
            ):
                safe_rec = _load_yaml(
                    FIXTURE_ROOT / "test/ppu/recipes/fixture/loader.yaml"
                )
                safe_rec["model"]["base_args"] = [
                    *safe_rec["model"]["base_args"],
                    *safe_flags,
                ]
                validate_serving_recipe_structure(safe_rec, context="safe_non_secret")
                self.assertEqual(
                    _scan_text(" ".join(safe_flags), context="safe_scan"), []
                )

    def test_runner_allows_variant_with_shared_tokenizer_asset(self):
        rev_mxfp4 = "a" * 40
        rev_fp8 = "b" * 40
        base_glm = _load_yaml(FIXTURE_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        mxfp4_asset = base_glm["ppu"]["assets"]["model"]
        fp8_asset = base_glm["variants"]["fp8"]["assets"]["model"]
        self.assertNotEqual(mxfp4_asset, fp8_asset)

        def _make_snapshot(cache_root: Path, repo_id: str, revision: str) -> Path:
            folder = f"models--{repo_id.replace('/', '--')}"
            repo_dir = cache_root / folder
            (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
            (repo_dir / "refs/main").write_text(revision)
            snap = repo_dir / "snapshots" / revision
            snap.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "tokenizer.json"):
                (snap / name).write_text("{}")
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"w": "weight.safetensors"}})
            )
            (snap / "weight.safetensors").write_bytes(b"fixture")
            return snap.resolve()

        for shared_tokenizer in (True, False):
            with (
                self.subTest(shared_tokenizer=shared_tokenizer),
                tempfile.TemporaryDirectory() as tmp,
            ):
                root = Path(tmp)
                shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
                cache_root = root / "hf_cache"
                snap_mxfp4 = _make_snapshot(cache_root, mxfp4_id, rev_mxfp4)
                snap_fp8 = _make_snapshot(cache_root, fp8_id, rev_fp8)
                snapshots = {
                    (mxfp4_id, rev_mxfp4): str(snap_mxfp4),
                    (fp8_id, rev_fp8): str(snap_fp8),
                }

                glm_rec_path = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
                if shared_tokenizer:
                    glm_doc = _load_yaml(glm_rec_path)
                    glm_doc["variants"]["fp8"]["assets"]["tokenizer"] = mxfp4_asset
                    glm_rec_path.write_text(yaml.safe_dump(glm_doc, sort_keys=False))
                    validate_serving_recipe_structure(
                        glm_doc, context="glm_shared_tokenizer"
                    )

                pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
                pol["variant"] = "fp8"
                pol["tiers"] = {"fast_sanity": pol["tiers"]["fast_sanity"]}
                pol_path = root / "test/ppu/policy/models/glm-5.3-fp8.yaml"
                pol_path.write_text(yaml.safe_dump(pol, sort_keys=False))

                results_dir = root / "artifacts/results"
                results_dir.mkdir(parents=True)
                captured_configs = []

                @contextlib.contextmanager
                def fake_server(config, label, result_dict, timeout):
                    captured_configs.append((config, label, timeout))
                    result_dict["cold_start_s"] = 0.5
                    yield

                def fake_download(*, repo_id, revision, cache_dir, local_files_only):
                    self.assertTrue(local_files_only)
                    self.assertEqual(Path(cache_dir), cache_root)
                    return snapshots[(repo_id, revision)]

                fake_hf_modules = {
                    "huggingface_hub": SimpleNamespace(snapshot_download=fake_download),
                    "huggingface_hub.file_download": SimpleNamespace(
                        repo_folder_name=lambda *, repo_id, repo_type: (
                            f"models--{repo_id.replace('/', '--')}"
                        )
                    ),
                    "huggingface_hub.utils": SimpleNamespace(
                        validate_repo_id=lambda repo_id: None
                    ),
                }
                clean_env = {
                    k: v
                    for k, v in os.environ.items()
                    if k
                    not in {
                        "PPU_CI_HF_MODEL_REVISION",
                        "PPU_RECIPE_CONTAINER_MODEL",
                    }
                }
                clean_env.update(
                    {
                        "PPU_CI_HF_CACHE_ROOT": str(cache_root),
                        "HF_HUB_CACHE": str(cache_root),
                        "RECIPE_PPU_COUNT": "8",
                    }
                )
                with (
                    patch.dict(os.environ, clean_env, clear=True),
                    patch.dict(sys.modules, fake_hf_modules),
                    patch("ppu_recipe.REPO_ROOT", root),
                    patch("recipe_select.REPO_ROOT", root),
                    patch("recipe_runner.REPO_ROOT", root),
                    patch("recipe_runner.RESULTS", results_dir),
                    patch("recipe_runner.phase"),
                    patch("recipe_runner.server", side_effect=fake_server),
                    patch("recipe_runner.probes") as mock_probes,
                ):
                    run(pol_path, "fast_sanity", 1.0)
                    mock_probes.assert_called_once()
                    self.assertEqual(len(captured_configs), 1)
                    cfg, _, _ = captured_configs[0]
                    self.assertEqual(cfg["resolved_model"], str(snap_fp8))
                    self.assertEqual(cfg["resolved_tokenizer"], str(snap_fp8))
                    assets_written = json.loads(
                        (results_dir.parent / "assets.json").read_text()
                    )
                    self.assertEqual(assets_written, {fp8_asset: str(snap_fp8)})

                    if shared_tokenizer:
                        explicit_tok_map = root / "artifacts/explicit-tok-assets.json"
                        explicit_tok_map.write_text(
                            json.dumps(
                                {fp8_asset: str(snap_fp8), mxfp4_asset: str(snap_mxfp4)}
                            )
                        )
                        explicit_cfg = resolve_recipe(
                            glm_rec_path,
                            policy_path=pol_path,
                            tier="fast_sanity",
                            assets_map_path=explicit_tok_map,
                            served_model_name="recipe-model",
                        )
                        self.assertEqual(explicit_cfg["resolved_model"], str(snap_fp8))
                        self.assertEqual(
                            explicit_cfg["resolved_tokenizer"], str(snap_mxfp4)
                        )

                        colliding_map = root / "artifacts/colliding-assets.json"
                        colliding_map.write_text(
                            json.dumps(
                                {fp8_asset: str(snap_fp8), mxfp4_asset: str(snap_fp8)}
                            )
                        )
                        with self.assertRaisesRegex(
                            ValidationError,
                            "colliding with default/top-level checkpoint",
                        ):
                            resolve_recipe(
                                glm_rec_path,
                                policy_path=pol_path,
                                tier="fast_sanity",
                                assets_map_path=colliding_map,
                                served_model_name="recipe-model",
                            )

    def test_oam_810e_anti_contention_and_changed_files_expansion(self):
        # Touching a recipe expands its on-change 810E policy.
        by_recipe = select(
            "fast_sanity",
            "",
            changed_files=["test/ppu/recipes/zai-org/GLM-5.3-Flash.yaml"],
        )["include"]
        self.assertIn(
            {"model": "glm-5.3-flash-810e-w8a8", "ppu_count": 16, "board": "OAM-810E"},
            by_recipe,
        )

        # Touching a policy or golden expands the corresponding 810E policy.
        by_policy = select(
            "fast_sanity",
            "",
            changed_files=["test/ppu/policy/models/fixture-legacy-810e-w8a8.yaml"],
        )["include"]
        self.assertIn(
            {"model": "fixture-legacy-810e-w8a8", "ppu_count": 16, "board": "OAM-810E"},
            by_policy,
        )
        by_golden = select(
            "fast_sanity",
            "",
            changed_files=["test/ppu/golden/accuracy_shared_int8_810e.json"],
        )["include"]
        self.assertIn(
            {
                "model": "fixture-server-810e-w8a8",
                "ppu_count": 4,
                "board": "OAM-810E",
            },
            by_golden,
        )

        # Explicit selection includes the on-change 810E policies.
        self.assertEqual(
            select("fast_sanity", "glm-5.3-flash-810e-w8a8"),
            {
                "include": [
                    {
                        "model": "glm-5.3-flash-810e-w8a8",
                        "ppu_count": 16,
                        "board": "OAM-810E",
                    }
                ]
            },
        )

        with self.assertRaisesRegex(ValueError, "missing golden_model_key"):
            golden_path_for({"hardware": "zhenwu_810e"})

    def test_default_810e_pool_limit(self):
        # Exercise the capacity limit without relying on the current PR roster.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models = root / "test/ppu/policy/models"
            models.mkdir(parents=True)
            policy = _load_yaml(
                DEFAULT_POLICY_ROOT / "models/fixture-legacy-810e-w8a8.yaml"
            )
            policy["tiers"] = {"fast_sanity": policy["tiers"]["fast_sanity"]}
            policy["tiers"]["fast_sanity"]["pr_default"] = True
            recipe = root / policy["recipe"]
            recipe.parent.mkdir(parents=True)
            shutil.copyfile(FIXTURE_ROOT / policy["recipe"], recipe)
            for i in range(MAX_DEFAULT_810E_FAST_SANITY + 1):
                (models / f"pool-{i}.yaml").write_text(yaml.safe_dump(policy))
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                with self.assertRaisesRegex(
                    ValidationError,
                    rf"at most {MAX_DEFAULT_810E_FAST_SANITY} single-node zhenwu_810e fast_sanity policies",
                ):
                    validate_paths(
                        sorted((root / "test/ppu/policy").rglob("*.yaml")),
                        sglang_parser_mode="skip",
                    )

            bad_bool = copy.deepcopy(policy)
            bad_bool["tiers"]["fast_sanity"]["pr_default"] = "yes"
            with self.assertRaisesRegex(
                ValidationError, r"tiers\.fast_sanity\.pr_default must be a bool"
            ):
                validate_policy_structure(bad_bool, context="bad_pr_default")

    def test_oam_810e_baseline_collection_publish_and_workflow_contract(self):
        base = fast_result()
        base.pop("layer_override")
        base.update(
            {
                "model": "fixture-loader-810e-bf16",
                "tier": "model_sanity",
                "route": "prebuilt-image",
                "runtime_versions": {"sglang": "0.5.23", "torch": "2.13.0"},
                "board": "OAM-810E",
                "eval_s": 60,
                "bench_s": 15,
                "gsm8k_count": 1319,
                "gsm8k_correct": 1200,
                "gsm8k_score": round(1200 / 1319, 4),
                "baseline_established": False,
                "kv_gauge_zero_verified": True,
                "c1_passed": True,
                "c16_passed": True,
                "cache_mode": "sanity_throughput_guard",
            }
        )
        # Exercise baseline collection independently of checked-in accuracy files.
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {"PPU_CI_POLICY_ROOT": str(Path(tmp) / "test/ppu/policy/models")},
            ),
        ):
            _copy_policy_inputs(Path(tmp))
            validate(base)

            # A policy without a golden cannot claim a comparison.
            with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
                validate({**base, "golden_score": 0.91})
            with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
                validate(
                    {
                        **base,
                        "baseline_established": True,
                        "golden_score": round(1200 / 1319, 4),
                        "accuracy_within_band": True,
                    }
                )
            with self.assertRaisesRegex(ValueError, "claim a golden comparison"):
                validate({**base, "baseline_established": True})

        # Reject baseline_established: False or spoofed golden_score on ZW-M890P with checked-in golden.
        with self.assertRaisesRegex(ValueError, "unexpected Recipe board"):
            validate(
                {
                    **base,
                    "model": "glm-5.3",
                    "board": "ZW-M890P",
                }
            )
        m890_record = {k: v for k, v in base.items() if k != "board"}
        m890_record["model"] = "glm-5.3"
        with self.assertRaisesRegex(ValueError, "passing result lacks evidence"):
            validate(m890_record)
        with self.assertRaisesRegex(ValueError, "did not meet golden gate"):
            validate(
                {
                    **m890_record,
                    "golden_score": 0.9689,
                    "accuracy_within_band": True,
                }
            )
        # Passing M890 with exact checked-in golden passes; spoofed golden_score fails.
        m890_pass = {
            **m890_record,
            "gsm8k_correct": 1278,
            "gsm8k_score": 0.9689,
            "golden_score": 0.9689,
            "accuracy_within_band": True,
            "baseline_established": True,
        }
        validate(m890_pass)
        with self.assertRaisesRegex(ValueError, "did not meet golden gate"):
            validate({**m890_pass, "golden_score": 0.95})

        # Verify the accuracy contract for all sanity policies and handle quoted YAML keys.
        import recipe_publish as rp_mod
        from recipe_publish import _policy_contract

        for pol_path in sorted(
            (FIXTURE_ROOT / "test/ppu/policy/models").glob("*.yaml")
        ):
            pol_doc = _load_yaml(pol_path)
            sanity_tier = next(
                (
                    tier
                    for tier in pol_doc["tiers"]
                    if tier in {"fast_sanity", "model_sanity"}
                ),
                None,
            )
            if sanity_tier is None:
                continue
            resolved = resolve_recipe(
                FIXTURE_ROOT / pol_doc["recipe"],
                policy_path=pol_path,
                tier=sanity_tier,
            )
            contract = _policy_contract(pol_path)
            exp_board = (
                "OAM-810E" if resolved["hardware"] == "zhenwu_810e" else "ZW-M890P"
            )
            self.assertEqual(contract["expected_board"], exp_board, pol_path.name)
            self.assertEqual(
                contract["golden_model_key"],
                resolved.get("golden_model_key"),
                pol_path.name,
            )
            if contract["golden_model_key"]:
                g_rel, g_chip = golden_path_for(resolved)
                g_file = FIXTURE_ROOT / g_rel
                self.assertEqual(contract["chip"], g_chip, pol_path.name)
                if g_file.is_file():
                    self.assertEqual(
                        contract["expected_golden_score"],
                        float(json.loads(g_file.read_text())["score"]),
                        pol_path.name,
                    )
                else:
                    self.assertIsNone(contract["expected_golden_score"], pol_path.name)

        with tempfile.TemporaryDirectory() as tmp:
            qroot = Path(tmp)
            qpol_dir = qroot / "test/ppu/policy/models"
            qrec_dir = qroot / "test/ppu/recipes/fixture"
            qpol_dir.mkdir(parents=True)
            qrec_dir.mkdir(parents=True)
            qpol_path = qpol_dir / "quoted.yaml"
            qrec_path = qrec_dir / "Quoted.yaml"
            qrec_path.write_text("variants:\n  bf16_810e:\n    precision: bf16\n")
            qpol_path.write_text(
                "'hardware': \"zhenwu_810e\"\nrecipe: test/ppu/recipes/fixture/Quoted.yaml\ngolden_model_key: 'qwen3.8_27b_bf16'\nvariant: \"bf16_810e\"\n"
            )
            with patch.object(rp_mod, "MODEL_POLICY_ROOT", qpol_dir):
                qcontract = rp_mod._policy_contract(qpol_path)
            self.assertEqual(qcontract["expected_board"], "OAM-810E")
            self.assertEqual(qcontract["golden_model_key"], "qwen3.8_27b_bf16")

        # P1-1 direct launcher & runner board mismatch rejections.
        script = str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py")
        for args, ok in (
            (["--check-board", "deepseek-v4-flash-810e-w8a8", "OAM-810E"], True),
            (["--check-board", "deepseek-v4-flash-810e-w8a8", "ZW-M890P"], False),
            (["--check-board", "glm-5.3", "OAM-810E"], False),
        ):
            proc = subprocess.run(
                [sys.executable, "-B", script, *args],
                check=False,
                env={
                    **os.environ,
                    "PPU_CI_POLICY_ROOT": str(DEFAULT_POLICY_ROOT / "models"),
                },
            )
            self.assertEqual(proc.returncode == 0, ok, args)

        with patch.dict(
            os.environ,
            {"RECIPE_PPU_COUNT": "8", "PPU_CI_BOARD": "ZW-M890P"},
            clear=False,
        ):
            with self.assertRaisesRegex(
                ValueError, "incorrect recipe board for policy hardware"
            ):
                run(
                    FIXTURE_ROOT
                    / "test/ppu/policy/models/deepseek-v4-flash-810e-w8a8.yaml",
                    "model_sanity",
                    0,
                )

        cluster_sh = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        self.assertIn('--check-board "$MODEL_KEY" "$PPU_CI_BOARD"', cluster_sh)
        self.assertIn('"PPU_CI_BOARD"', cluster_sh)

        # Verify nightly workflow wires --changed-files-file and PPU_CI_BOARD.
        workflow_text = (
            REPO_ROOT / ".github/workflows/nightly-test-ppu.yml"
        ).read_text(encoding="utf-8")
        self.assertIn("--changed-files-file", workflow_text)
        self.assertIn("PPU_CI_BOARD: ${{ matrix.board || 'ZW-M890P' }}", workflow_text)

    def test_nightly_only_variant_and_probe_isolation(self):
        dsv4_recipe = (
            FIXTURE_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        )
        dsv4_810e_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-810e-w8a8.yaml"
        dsv4_890p_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        qwen_810e_pol = DEFAULT_POLICY_ROOT / "models/fixture-loader-810e-bf16.yaml"

        dsv4_810e_doc = _load_yaml(dsv4_810e_pol)
        self.assertEqual(sorted(dsv4_810e_doc["tiers"]), ["model_sanity"])
        self.assertNotIn("fast_sanity", dsv4_810e_doc["tiers"])

        all_fast_keys = [
            item["model"]
            for item in select("fast_sanity", "", include_all_810e=True)["include"]
        ]
        self.assertNotIn("deepseek-v4-flash-810e-w8a8", all_fast_keys)
        changed_fast_keys = [
            item["model"]
            for item in select(
                "fast_sanity",
                "",
                changed_files=[
                    "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml",
                    "test/ppu/policy/models/deepseek-v4-flash-810e-w8a8.yaml",
                ],
            )["include"]
        ]
        self.assertNotIn("deepseek-v4-flash-810e-w8a8", changed_fast_keys)
        self.assertIn("deepseek-v4-flash", changed_fast_keys)
        nightly_keys = [item["model"] for item in select("model_sanity", "")["include"]]
        self.assertIn("deepseek-v4-flash-810e-w8a8", nightly_keys)

        nightly_810e = resolve_recipe(
            dsv4_recipe, policy_path=dsv4_810e_pol, tier="model_sanity"
        )
        fast_890p = resolve_recipe(
            dsv4_recipe, policy_path=dsv4_890p_pol, tier="fast_sanity"
        )
        self.assertNotIn("SGLANG_JIT_DEEPGEMM_PRECOMPILE", nightly_810e["server_env"])
        self.assertNotIn("SGLANG_JIT_DEEPGEMM_PRECOMPILE", fast_890p["server_env"])

        # Changing a probe on one hardware target cannot mutate the shared server
        # or the other target's policy.
        other = DEFAULT_POLICY_ROOT / "models/fixture-loader.yaml"
        before = load_policy(other, tier="fast_sanity")
        raw = _load_yaml(qwen_810e_pol)
        raw["tiers"]["fast_sanity"]["probe"]["temperature"] = 0.5
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom.yaml"
            path.write_text(yaml.safe_dump(raw))
            custom = load_policy(path, tier="fast_sanity")
            self.assertEqual(
                custom["tiers"]["fast_sanity"]["probe"]["temperature"], 0.5
            )
            self.assertEqual(
                resolve_test(path, tier="fast_sanity")["argv"],
                resolve_test(qwen_810e_pol, tier="fast_sanity")["argv"],
            )
            self.assertEqual(load_policy(other, tier="fast_sanity"), before)

    def test_oam_810e_whole_node_caps_memory_at_1600gi(self):
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="glm-5.3")
            root = Path(temp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, payloads):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            _copy_policy_inputs(workspace)
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {CI_INFRA_PIN};; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            cases = [
                (
                    "glm-5.3-flash-810e-w8a8",
                    "OAM-810E",
                    "16",
                    'shm_size: "128Gi"\nmemory: "1600Gi"',
                ),
                ("glm-5.3", "ZW-M890P", "8", 'shm_size: "128Gi"'),
            ]
            for idx, (model_key, board, ppu_count, expected_opts) in enumerate(
                cases, 1
            ):
                with self.subTest(model=model_key, board=board, ppu_count=ppu_count):
                    backend = workspace / ".ppu-infra/cluster-run/scripts"
                    backend.mkdir(parents=True, exist_ok=True)
                    (backend / "stage-source.sh").write_text(
                        f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
                    )
                    out_file = root / f"gha-output-{idx}"
                    out_file.write_text("", encoding="utf-8")
                    export_env = {
                        "PATH": os.pathsep.join(
                            (
                                str(tools),
                                str(Path(sys.executable).parent),
                                os.environ["PATH"],
                            )
                        ),
                        "TIER": "fast_sanity",
                        "MODEL_KEY": model_key,
                        "PPU_CI_BOARD": board,
                        "RECIPE_PPU_COUNT": ppu_count,
                        "GITHUB_OUTPUT": str(out_file),
                        "PPU_PUBLIC_SUMMARY": str(root / "gha-summary"),
                        "GITHUB_WORKSPACE": str(workspace),
                        "RUNNER_TEMP": str(root / "runner-temp"),
                        "GITHUB_RUN_ID": str(200 + idx),
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_K8S_CONFIG_SHA256": "",
                        "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                        "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                        "PPU_CI_K8S_STAGE_ROOT": str(staging),
                        "PPU_CI_SOURCE_SHA": result["source_sha"],
                        "PPU_CI_JIT_ROOT": str(root / "jit"),
                        "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                        "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                        "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                        "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                        + result["runtime_image"],
                    }
                    process = subprocess.run(
                        ["bash", str(scripts / "run_recipe_cluster.sh"), "--prepare"],
                        cwd=workspace,
                        env=export_env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                    self.assertEqual(
                        process.returncode, 0, process.stdout + process.stderr
                    )
                    outputs = _parse_github_output(out_file)
                    self.assertEqual(outputs["container_options"], expected_opts)

    def test_cluster_keepalive_emits_safe_heartbeat_and_cleans_up_sleep(self):
        # Keepalive moved from custom run_backend() in run_recipe_cluster.sh into ci-infra/cluster-run via log_dir.
        injected = "/" + "nas" + "_aisw/fixture " + ".".join(("10", "4", "5", "6"))
        cluster_sh = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        self.assertNotIn("run_backend(", cluster_sh)
        self.assertNotIn("stop_keepalive(", cluster_sh)

        for wf_name in ("pr-test-ppu.yml", "nightly-test-ppu.yml"):
            wf = yaml.load(
                (REPO_ROOT / ".github/workflows" / wf_name).read_text(encoding="utf-8"),
                Loader=yaml.BaseLoader,
            )
            for job_id, job in wf["jobs"].items():
                cluster_steps = [
                    s for s in job.get("steps", []) if s.get("id") == "cluster"
                ]
                if not cluster_steps:
                    continue
                self.assertEqual(
                    cluster_steps[0]["uses"], CI_INFRA_ACTION, f"{wf_name}:{job_id}"
                )
                self.assertEqual(
                    cluster_steps[0]["with"]["log_dir"],
                    "${{ steps.prepare.outputs.log_dir }}",
                    f"{wf_name}:{job_id}",
                )

        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="glm-5.3")
            root = Path(temp).resolve()
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            payloads = workspace / "wheels"
            for folder in (staging, retained, tools, backend, payloads):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            _copy_policy_inputs(workspace)
            (scripts / "recipe_bundle.py").write_text("# Verified separately\n")
            (payloads / "recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]})
            )
            summary = {
                "outcome": "pass",
                "parser_checked": True,
                "sse_verified": True,
                "cold_start_s": 3.0,
                "queue_s": 0,
                "layer_override": None,
                "config_digest": result["config_digest"],
            }
            (workspace / "fixture.json").write_text(json.dumps(summary))
            (tools / "git").write_text(
                f'#!/bin/bash\ncase "$1" in -C) echo {CI_INFRA_PIN};; '
                f"*) echo {result['source_sha']};; esac\n"
            )
            kube_content = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://registry.internal/team/sglang"
                                + result["runtime_image"],
                            }
                        ]
                    }
                }
            )
            (tools / "kubectl").write_text(
                f"#!/bin/bash\nif [[ \"$*\" == *'get pod '* ]]; then echo '{kube_content}'; fi\n"
            )
            (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
            for tool in tools.iterdir():
                tool.chmod(0o700)
            (backend / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
            )
            export_env = {
                **os.environ,
                "PATH": os.pathsep.join(
                    (
                        str(tools),
                        str(Path(sys.executable).parent),
                        os.environ["PATH"],
                    )
                ),
                "TIER": "fast_sanity",
                "MODEL_KEY": "glm-5.3",
                "RECIPE_PPU_COUNT": "8",
                "GITHUB_WORKSPACE": str(workspace),
                "RUNNER_TEMP": str(root / "runner-temp"),
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
                "PPU_CI_K8S_CONFIG_SHA256": "",
                "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                "PPU_CI_K8S_STAGE_ROOT": str(staging),
                "PPU_CI_SOURCE_SHA": result["source_sha"],
                "PPU_CI_JIT_ROOT": str(root / "jit"),
                "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                + result["runtime_image"],
            }

            captured_log_dir = []

            def simulate(outputs, worker_env, job_log_dir):
                log_dir_path = Path(outputs["log_dir"])
                captured_log_dir.append(log_dir_path)
                self.assertFalse(log_dir_path.is_symlink())
                self.assertNotEqual(log_dir_path.resolve(), workspace.resolve())
                self.assertNotIn(workspace.resolve(), log_dir_path.resolve().parents)
                worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                (worker_art / "results").mkdir(parents=True, exist_ok=True)
                shutil.copy2(
                    workspace / "fixture.json", worker_art / "results/summary.json"
                )
                (job_log_dir / "monitor.log").write_text(
                    injected + "\nmonitor ok\n", encoding="utf-8"
                )
                (job_log_dir / "pod-status-worker-0.json").write_text(
                    kube_content, encoding="utf-8"
                )
                return "success", "succeeded"

            prep_proc, outputs, fin_proc, job_summary = _run_prepare_then_finalize(
                scripts,
                workspace,
                export_env,
                simulate_cluster=simulate,
            )
            self.assertEqual(
                prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
            )
            self.assertEqual(fin_proc.returncode, 0, fin_proc.stdout + fin_proc.stderr)
            self.assertIn(f"::add-mask::{outputs['log_dir']}", prep_proc.stdout)
            self.assertFalse(captured_log_dir[0].exists())
            combined_public = (
                _strip_mask_commands(prep_proc.stdout)
                + prep_proc.stderr
                + fin_proc.stdout
                + fin_proc.stderr
                + job_summary.read_text()
            )
            self.assertNotIn(injected, combined_public)
            self.assertNotIn("registry.internal", combined_public)
            self.assertNotIn(str(retained), combined_public)

    def test_evidence_gate_fails_closed_when_cluster_exits_zero_without_passing_evidence(
        self,
    ):
        import yaml

        nightly_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        recipe_job = nightly_wf["jobs"]["recipe-sanity"]
        self.assertIn(
            "steps.finalize.outcome == 'success'", recipe_job["outputs"]["result"]
        )
        self.assertIn(
            "steps.evidence.outputs.approved == 'true'", recipe_job["outputs"]["result"]
        )
        nightly_step = next(
            step for step in recipe_job["steps"] if step.get("id") == "evidence"
        )
        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        legacy_step = next(
            step
            for step in pr_wf["jobs"]["ppu-legacy-sanity"]["steps"]
            if step.get("id") == "evidence"
        )

        pass_recipe = dict(fast_result(), model="glm-5.3")
        fail_recipe = {
            **pass_recipe,
            "outcome": "fail",
            "failure_phase": "cluster_submit",
        }
        pass_legacy = {
            "schema": "ppu-legacy-sanity/v1",
            "source_sha": "a" * 40,
            "board": "ZW-M890P",
            "outcome": "pass",
            "private_retention": True,
            "cases": {
                "dflash": {"status": "pass", "duration_s": 1.0},
                "eagle3": {"status": "pass", "duration_s": 2.0},
            },
        }
        fail_legacy = {
            **pass_legacy,
            "outcome": "fail",
            "cases": {
                "dflash": {"status": "fail", "duration_s": 1.0},
                "eagle3": {"status": "not_run", "duration_s": None},
            },
        }
        legacy_publisher_stub = (
            "import argparse, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('source')\n"
            "p.add_argument('--verify-only', action='store_true')\n"
            "p.parse_args()\n"
            "sys.exit(0)\n"
        )

        # Direct CLI --cluster-outcome must fail closed if MODEL_KEY or TIER is missing.
        with tempfile.TemporaryDirectory() as cli_tmp:
            cli_ev = Path(cli_tmp) / "recipe.json"
            cli_ev.write_text(json.dumps(pass_recipe), encoding="utf-8")
            for omitted_key in ("MODEL_KEY", "TIER"):
                cli_env = {
                    "PATH": os.environ["PATH"],
                    "PPU_CI_SOURCE_SHA": pass_recipe["source_sha"],
                    "PPU_CI_POLICY_ROOT": str(DEFAULT_POLICY_ROOT / "models"),
                    "MODEL_KEY": "glm-5.3",
                    "TIER": "fast_sanity",
                }
                del cli_env[omitted_key]
                cli_proc = subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu/recipe_publish.py"),
                        "--verify-only",
                        str(cli_ev),
                        "--cluster-outcome",
                        "success",
                    ],
                    env=cli_env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(cli_proc.returncode, 1, omitted_key)

        cases = (
            (
                "nightly_missing_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                None,
                "success",
                "glm-5.3",
                False,
                1,
                False,
                False,
            ),
            (
                "nightly_fail_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "success",
                "glm-5.3",
                False,
                1,
                False,
                False,
            ),
            (
                "nightly_wrong_model_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "minimax-m3",
                False,
                1,
                False,
                False,
            ),
            (
                "nightly_pass_on_success",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "glm-5.3",
                False,
                0,
                True,
                True,
            ),
            (
                "nightly_pass_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
                False,
            ),
            (
                "nightly_fail_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "failure",
                "glm-5.3",
                False,
                0,
                True,
                False,
            ),
            (
                "nightly_wrong_sha_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                {**fail_recipe, "source_sha": "b" * 40},
                "failure",
                "glm-5.3",
                False,
                0,
                False,
                False,
            ),
            (
                "nightly_missing_on_failure",
                nightly_step["run"],
                "ppu-public/recipe.json",
                None,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
                False,
            ),
            (
                "nightly_old_candidate_pass",
                nightly_step["run"],
                "ppu-public/recipe.json",
                pass_recipe,
                "success",
                "glm-5.3",
                True,
                0,
                True,
                True,
            ),
            (
                "nightly_old_candidate_fail_upload",
                nightly_step["run"],
                "ppu-public/recipe.json",
                fail_recipe,
                "failure",
                "glm-5.3",
                True,
                0,
                True,
                False,
            ),
            (
                "legacy_missing_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                None,
                "success",
                "glm-5.3",
                False,
                1,
                False,
                False,
            ),
            (
                "legacy_fail_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "success",
                "glm-5.3",
                False,
                1,
                False,
                False,
            ),
            (
                "legacy_pass_on_success",
                legacy_step["run"],
                "ppu-public/legacy.json",
                pass_legacy,
                "success",
                "glm-5.3",
                False,
                0,
                True,
                True,
            ),
            (
                "legacy_pass_on_failure",
                legacy_step["run"],
                "ppu-public/legacy.json",
                pass_legacy,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
                False,
            ),
            (
                "legacy_fail_on_failure",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "failure",
                "glm-5.3",
                False,
                0,
                True,
                False,
            ),
            (
                "legacy_missing_on_failure",
                legacy_step["run"],
                "ppu-public/legacy.json",
                None,
                "failure",
                "glm-5.3",
                False,
                0,
                False,
                False,
            ),
            (
                "legacy_old_candidate_pass",
                legacy_step["run"],
                "ppu-public/legacy.json",
                pass_legacy,
                "success",
                "glm-5.3",
                True,
                0,
                True,
                True,
            ),
            (
                "legacy_old_candidate_fail_upload",
                legacy_step["run"],
                "ppu-public/legacy.json",
                fail_legacy,
                "failure",
                "glm-5.3",
                True,
                0,
                True,
                False,
            ),
        )
        for (
            label,
            script_body,
            rel_path,
            payload,
            cluster_outcome,
            model_key,
            use_old_stub,
            expect_rc,
            expect_approved,
            expect_passed,
        ) in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temp:
                ws = Path(temp)
                runner_temp = ws / "runner-temp"
                _copy_policy_inputs(ws)
                for scripts_dir in (
                    ws / "scripts/ci/ppu",
                    runner_temp / "ppu-trusted-ci/scripts/ci/ppu",
                ):
                    scripts_dir.mkdir(parents=True)
                    for mod in (
                        "recipe_publish.py",
                        "recipe_diagnostics.py",
                        "recipe_performance.py",
                        "unit_test_summary.py",
                    ):
                        (scripts_dir / mod).write_text(
                            (REPO_ROOT / "scripts/ci/ppu" / mod).read_text(
                                encoding="utf-8"
                            ),
                            encoding="utf-8",
                        )
                    if use_old_stub:
                        (scripts_dir / "recipe_publish.py").write_text(
                            legacy_publisher_stub, encoding="utf-8"
                        )
                if payload is not None:
                    ev = ws / rel_path
                    ev.parent.mkdir(parents=True, exist_ok=True)
                    ev.write_text(json.dumps(payload), encoding="utf-8")
                gh_out = ws / "gh-output"
                gh_out.write_text("", encoding="utf-8")
                proc_env = {
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "CLUSTER_OUTCOME": cluster_outcome,
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "PPU_CI_BOARD": "ZW-M890P",
                    "MODEL_KEY": model_key,
                    "TIER": "fast_sanity",
                    "GITHUB_OUTPUT": str(gh_out),
                    "GITHUB_WORKSPACE": str(ws),
                    "RUNNER_TEMP": str(runner_temp),
                }
                if label in ("nightly_fail_on_success", "legacy_fail_on_success"):
                    proc_env["PYTHONOPTIMIZE"] = "1"
                proc = subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", script_body],
                    cwd=ws,
                    env=proc_env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(proc.returncode, expect_rc, proc.stdout + proc.stderr)
                out_text = gh_out.read_text(encoding="utf-8")
                if expect_approved:
                    self.assertIn("approved=true", out_text)
                else:
                    self.assertNotIn("approved=true", out_text)
                if expect_passed:
                    self.assertIn("passed=true", out_text)
                else:
                    self.assertNotIn("passed=true", out_text)

        for job_name in (
            "recipe-sanity",
            "recipe-sanity-810e",
            "recipe-sanity-multinode",
        ):
            self.assertIn(
                "steps.evidence.outputs.passed == 'true'",
                nightly_wf["jobs"][job_name]["outputs"]["result"],
                job_name,
            )


class MultiNodeRecipeTest(unittest.TestCase):
    def test_multinode_recipe_is_isolated_from_default_fast(self):
        from ppu_recipe import resolve_server
        from recipe_select import cluster_topology

        model = "fixture-multinode"
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = FIXTURE_ROOT / _load_yaml(policy)["recipe"]
        server = resolve_server(recipe)
        fast = resolve_test(policy, tier="fast_sanity")
        nightly = resolve_test(policy, tier="model_sanity")
        for cfg in (fast, nightly):
            self.assertEqual((cfg["nodes"], cfg["devices_per_node"]), (2, 8))
            self.assertEqual(cfg["ppu_count"], 16)
            for key in ("model_id", "hf_model_id", "tp_size", "topology"):
                self.assertEqual(cfg[key], server[key])
        self.assertEqual(cluster_topology(policy, "fast_sanity"), (2, 8))
        self.assertTrue(fast["dummy_weights"])
        self.assertIsNone(fast["layer_override"])
        self.assertFalse(nightly["dummy_weights"])
        self.assertEqual(nightly["flags"], [*server["flags"], "--enable-metrics"])
        self.assertEqual(fast["flags"], [*nightly["flags"], "--load-format", "dummy"])

        # Capacity isolation: absent from default fast_sanity, selectable explicitly.
        default_fast = select("fast_sanity", "")
        self.assertNotIn(model, [item["model"] for item in default_fast["include"]])
        self.assertEqual(
            select("fast_sanity", "", topology="multi_node"), {"include": []}
        )
        self.assertEqual(
            select("fast_sanity", model, topology="single_node"), {"include": []}
        )
        self.assertEqual(
            select("fast_sanity", model, topology="multi_node"),
            {"include": [{"model": model, "ppu_count": 8, "nnodes": 2}]},
        )
        # Model sanity capacity isolation: excluded from single_node slot, selected in multi_node slot.
        self.assertNotIn(
            model,
            [
                item["model"]
                for item in select("model_sanity", "", topology="single_node")[
                    "include"
                ]
            ],
        )
        self.assertEqual(
            select("model_sanity", model, topology="multi_node"),
            {"include": [{"model": model, "ppu_count": 8, "nnodes": 2}]},
        )

        # Multi-node runner-owned flags must be rejected in public recipe YAML.
        bad_recipe = _load_yaml(recipe)
        bad_recipe["model"]["base_args"] = [
            *bad_recipe["model"]["base_args"],
            "--nnodes",
            "2",
        ]
        from ppu_recipe import validate_serving_recipe_structure

        with self.assertRaisesRegex(ValidationError, "framework runner owns"):
            validate_serving_recipe_structure(bad_recipe, context="bad")

    def test_model_sanity_selects_multinode_ep_and_binds_each_rank(self):
        import recipe_runner

        model = "fixture-multinode"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(FIXTURE_ROOT / "test/ppu", root / "test/ppu")
            policy = root / f"test/ppu/policy/models/{model}.yaml"
            recipe = root / _load_yaml(policy)["recipe"]
            doc = _load_yaml(recipe)
            doc["ppu"]["topology"]["kind"] = "multi_node_ep"
            doc["variants"]["default"]["extra_args"] = [
                "--ep-size",
                "16",
                "--nnodes",
                "2",
                "--node-rank",
                "{node_rank}",
                "--dist-init-addr",
                "{master_addr}:{master_port}",
            ]
            recipe.write_text(yaml.safe_dump(doc, sort_keys=False))
            with use_catalog(root):
                entry = {"model": model, "ppu_count": 8, "nnodes": 2}
                for hardware in (None, "zhenwu_m890"):
                    for key in ("", model):
                        with self.subTest(hardware=hardware, key=key):
                            self.assertIn(
                                entry,
                                select("model_sanity", key, hardware=hardware)[
                                    "include"
                                ],
                            )
                self.assertEqual(
                    select("model_sanity", model, topology="single_node")["include"],
                    [],
                )
                with self.assertRaisesRegex(ValueError, "targets hardware"):
                    select("model_sanity", model, hardware="zhenwu_810e")
                self.assertNotIn(entry, select("fast_sanity")["include"])
                with self.assertRaisesRegex(ValueError, "requires topology"):
                    select("fast_sanity", model, hardware="zhenwu_m890")
                config = resolve_test(policy, tier="model_sanity")
            for rank in range(2):
                argv, _ = recipe_runner._multinode_launch(
                    config, nnodes=2, node_rank=rank, dist_init_addr="192.0.2.1:29500"
                )
                for flag, expected in (
                    ("--nnodes", "2"),
                    ("--node-rank", str(rank)),
                    ("--dist-init-addr", "192.0.2.1:29500"),
                ):
                    self.assertEqual(argv.count(flag), 1)
                    self.assertEqual(argv[argv.index(flag) + 1], expected)

    def test_810e_multinode_is_limited_to_model_sanity(self):
        from recipe_select import cluster_topology

        policy = DEFAULT_POLICY_ROOT / "models/fixture-multinode.yaml"
        config = resolve_test(policy, tier="model_sanity")
        config.update(
            hardware="zhenwu_810e",
            topology={"kind": "multi_node", "nodes": 2, "devices_per_node": 16},
            ppu_count=32,
        )
        self.assertEqual(
            cluster_topology(policy, "model_sanity", resolved=config), (2, 16)
        )
        with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
            cluster_topology(policy, "fast_sanity", resolved=config)
        with (
            patch.dict(
                os.environ,
                PPU_CI_BOARD="OAM-810E",
                RECIPE_PPU_COUNT="16",
                PPU_CI_NNODES="2",
                PPU_CI_RANKS_DIR="",
            ),
            patch("recipe_runner.resolve_test", return_value=config),
        ):
            with self.assertRaisesRegex(ValueError, "requires ranks dir"):
                run(policy, "model_sanity", 0)
            with self.assertRaisesRegex(ValueError, "incorrect multi-node"):
                run(policy, "fast_sanity", 0)

    def test_multinode_rendezvous_publishes_joins_and_aborts_on_peer_failure(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_rendezvous.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            ranks = Path(raw_root) / "ranks"
            rank0 = subprocess.run(
                ["bash", str(script), str(ranks)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "0",
                    "SGLANG_HOST_IP": "198.51.100.10",
                    "MASTER_PORT": "29511",
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(rank0.returncode, 0, rank0.stderr)
            self.assertEqual(rank0.stdout.strip(), "198.51.100.10:29511")

            rank1 = subprocess.run(
                ["bash", str(script), str(ranks)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "1",
                    "RECIPE_RENDEZVOUS_TIMEOUT_S": "5",
                    "RECIPE_RENDEZVOUS_POLL_S": "1",
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(rank1.returncode, 0, rank1.stderr)
            self.assertEqual(rank1.stdout.strip(), "198.51.100.10:29511")

            # Peer abort barrier short-circuits waiting workers immediately.
            ranks_abort = Path(raw_root) / "ranks-abort"
            barrier = ranks_abort / "barrier"
            barrier.mkdir(parents=True)
            (barrier / "rank0.done").write_text('{"status":"error"}\n')
            aborted = subprocess.run(
                ["bash", str(script), str(ranks_abort)],
                env={
                    **os.environ,
                    "PPU_CI_NODE_RANK": "1",
                    "RECIPE_RENDEZVOUS_TIMEOUT_S": "30",
                    "RECIPE_RENDEZVOUS_POLL_S": "1",
                },
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(aborted.returncode, 0)
            self.assertIn("aborted", aborted.stderr)

    def test_multinode_gid_index_picks_highest_routable_and_rejects_mismatch(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            sysfs = Path(raw_root) / "infiniband"
            for dev in ("roce0", "roce1"):
                gids = sysfs / dev / "ports/1/gids"
                gids.mkdir(parents=True)
                (gids / "0").write_text("fe80:0000:0000:0000:0211:22ff:fe33:4455\n")
                (gids / "1").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")
                (gids / "2").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "3").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "4").write_text("fe80:45c2:0001:0001:0000:0000:0000:0001\n")
                (gids / "10").write_text("0000:0000:0000:0000:0000:0000:0000:0000\n")
            ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(ok.stdout.strip(), "3")

            # An extra routable entry on one device still resolves the highest common index.
            (sysfs / "roce1/ports/1/gids/11").write_text(
                "fd03:45c2:0001:0001:0000:0000:0000:0002\n"
            )
            common = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(common.returncode, 0, common.stderr)
            self.assertEqual(common.stdout.strip(), "3")

            # Truly disjoint devices (no common routable index) must fail closed.
            (sysfs / "roce1/ports/1/gids/2").unlink()
            (sysfs / "roce1/ports/1/gids/3").unlink()
            mismatch = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(mismatch.returncode, 0)

            # Inactive (DOWN) ports, non-bond NICs, link-local-only bonds, and IPv4-mapped
            # management bonds must not block active global-IPv6 RoCE fabric bonds.
            sysfs_bond = Path(raw_root) / "infiniband-bond"
            for dev, state, idx, addr in (
                (
                    "mlx5_bond_1",
                    "4: ACTIVE",
                    "3",
                    "fd03:45c2:0001:0001:0000:0000:0000:0001",
                ),
                (
                    "mlx5_bond_2",
                    "4: ACTIVE",
                    "3",
                    "fd03:45c2:0001:0001:0000:0000:0000:0002",
                ),
                (
                    "mlx5_bond_0",
                    "4: ACTIVE",
                    "1",
                    "0000:0000:0000:0000:0000:ffff:0b00:0001",
                ),
                (
                    "mlx5_bond_ll",
                    "4: ACTIVE",
                    "0",
                    "fe80:0000:0000:0000:0211:22ff:fe33:4455",
                ),
                (
                    "mlx5_bond_down",
                    "1: DOWN",
                    "1",
                    "fd03:45c2:0001:0001:0000:0000:0000:0009",
                ),
                ("mlx5_0", "4: ACTIVE", "1", "fd03:45c2:0001:0001:0000:0000:0000:0008"),
            ):
                gids = sysfs_bond / dev / "ports/1/gids"
                types = sysfs_bond / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs_bond / dev / "ports/1/state").write_text(state + "\n")
                (gids / idx).write_text(addr + "\n")
                (types / idx).write_text("RoCE v2\n")
            bond_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_bond)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(bond_ok.returncode, 0, bond_ok.stderr)
            self.assertEqual(bond_ok.stdout.strip(), "3")

            # Non-ULA global IPv6 management bond must not block ULA fabric bonds,
            # and a single shifted rail among >=3 fabric bonds falls back to strict majority.
            sysfs_ula = Path(raw_root) / "infiniband-ula"
            for dev, idx, addr in (
                ("mlx5_bond_0", "5", "2408:4001:0001:0001:0000:0000:0000:0001"),
                ("mlx5_bond_1", "3", "fd03:45c2:0001:0001:0000:0000:0000:0001"),
                ("mlx5_bond_2", "3", "fd03:45c2:0001:0001:0000:0000:0000:0002"),
                ("mlx5_bond_3", "5", "fd03:45c2:0001:0001:0000:0000:0000:0003"),
            ):
                gids = sysfs_ula / dev / "ports/1/gids"
                types = sysfs_ula / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs_ula / dev / "ports/1/state").write_text("4: ACTIVE\n")
                (gids / idx).write_text(addr + "\n")
                (types / idx).write_text("RoCE v2\n")
            ula_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_ula)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ula_ok.returncode, 0, ula_ok.stderr)
            self.assertEqual(ula_ok.stdout.strip(), "3")

            # Link-local-only table must fail closed.
            sysfs_ll = Path(raw_root) / "infiniband-ll"
            gids = sysfs_ll / "roce0/ports/1/gids"
            gids.mkdir(parents=True)
            (gids / "0").write_text("fe80:0000:0000:0000:0211:22ff:fe33:4455\n")
            ll_res = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_ll)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(ll_res.returncode, 0)

            # Mixed gid_attrs/types table: index 3 is RoCE v2 and index 4 is IB/RoCE v1;
            # must select index 3 (RoCE v2) rather than higher-indexed RoCE v1.
            sysfs_typed = Path(raw_root) / "infiniband-typed"
            for dev in ("roce0", "roce1"):
                gids = sysfs_typed / dev / "ports/1/gids"
                types = sysfs_typed / dev / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (gids / "2").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (types / "2").write_text("IB/RoCE v1\n")
                (gids / "3").write_text("fd03:45c2:0001:0001:0000:0000:0000:0001\n")
                (types / "3").write_text("RoCE v2\n")
                (gids / "4").write_text("fd03:45c2:0001:0001:0000:0000:0000:0002\n")
                (types / "4").write_text("IB/RoCE v1\n")
            typed_ok = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_typed)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(typed_ok.returncode, 0, typed_ok.stderr)
            self.assertEqual(typed_ok.stdout.strip(), "3")

            # Typed table with only RoCE v1 must fail closed.
            for dev in ("roce0", "roce1"):
                (sysfs_typed / dev / "ports/1/gid_attrs/types/3").write_text(
                    "IB/RoCE v1\n"
                )
            v1_only = subprocess.run(
                ["bash", str(script)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs_typed)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(v1_only.returncode, 0)

    def test_verify_pod_statuses_requires_matching_digests_across_workers(self):
        import recipe_image

        digest_a = "sha256:" + "a" * 64
        digest_b = "sha256:" + "b" * 64
        env = {
            "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_a}",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
        }
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            pod0 = root / "pod-status-worker-0.json"
            pod1 = root / "pod-status-worker-1.json"
            for pod, digest in ((pod0, digest_a), (pod1, digest_a)):
                pod.write_text(
                    json.dumps(
                        {
                            "status": {
                                "containerStatuses": [
                                    {
                                        "name": "worker",
                                        "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                                    }
                                ]
                            }
                        }
                    )
                )
            self.assertEqual(
                recipe_image.verify_pod_statuses(
                    [pod0, pod1],
                    env,
                    expected_repo="registry.internal/team/sglang",
                ),
                f"@{digest_a}",
            )
            pod1.write_text(
                json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{digest_b}",
                                }
                            ]
                        }
                    }
                )
            )
            with self.assertRaisesRegex(ValueError, "inconsistent runtime image"):
                recipe_image.verify_pod_statuses(
                    [pod0, pod1],
                    env,
                    expected_repo="registry.internal/team/sglang",
                )

    def test_multinode_runner_bidirectional_exit_barrier(self):
        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            ranks_dir = root / "ranks"
            barrier_dir = ranks_dir / "barrier"
            barrier_dir.mkdir(parents=True)
            worker_results = ranks_dir / "rank-1/results"
            worker_results.mkdir(parents=True)

            # Case 1: Rank 0 writes rank0.done -> worker stops process and exits 0.
            sleep_cfg = {
                "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                "server_env": {},
            }

            def _finish_soon():
                import time

                time.sleep(0.3)
                recipe_runner._barrier_write(
                    barrier_dir, "rank0.done", {"status": "ok"}
                )

            import threading

            t = threading.Thread(target=_finish_soon, daemon=True)
            t.start()
            with patch.object(recipe_runner, "RESULTS", worker_results):
                out = recipe_runner.run_worker_node(
                    sleep_cfg,
                    "fast_full",
                    nnodes=2,
                    node_rank=1,
                    dist_init_addr="198.51.100.10:29500",
                    barrier_dir=barrier_dir,
                    poll_s=0.1,
                )
            t.join(timeout=5)
            self.assertEqual(out["outcome"], "pass")
            exit_rec = json.loads((barrier_dir / "exit-rank-1.json").read_text())
            self.assertEqual(exit_rec["exit_code"], 0)
            self.assertEqual(exit_rec["reason"], "rank0_done")

            # Case 2: Worker crashes before rank0.done -> writes fail-rank-1.json,
            # and rank 0's server() immediately aborts with StartupError("worker_exit").
            barrier2 = root / "ranks2/barrier"
            barrier2.mkdir(parents=True)
            worker_results2 = root / "ranks2/rank-1/results"
            worker_results2.mkdir(parents=True)
            crash_cfg = {
                "argv": [sys.executable, "-c", "raise SystemExit(7)"],
                "server_env": {},
            }
            with patch.object(recipe_runner, "RESULTS", worker_results2):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier2,
                        poll_s=0.05,
                    )
            self.assertTrue((barrier2 / "fail-rank-1.json").is_file())

            rank0_results = root / "ranks2/rank0/results"
            rank0_results.mkdir(parents=True)
            timings = {}
            with patch.object(recipe_runner, "RESULTS", rank0_results):
                with self.assertRaisesRegex(recipe_runner.StartupError, "worker_exit"):
                    with recipe_runner.server(
                        sleep_cfg,
                        "fast_full",
                        timings,
                        30,
                        nnodes=2,
                        node_rank=0,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier2,
                        signal_done_on_exit=True,
                    ):
                        pass
            self.assertTrue((barrier2 / "rank0.done").is_file())
            done_rec = json.loads((barrier2 / "rank0.done").read_text())
            self.assertEqual(done_rec["status"], "error")

            # Case 3: Worker exits 7 BEFORE rank0.done appears, then rank0.done
            # arrives in the same poll window -> must preserve exit_code 7 and
            # never rewrite the crash into exit 0.
            barrier3 = root / "ranks3/barrier"
            barrier3.mkdir(parents=True)
            worker_results3 = root / "ranks3/rank-1/results"
            worker_results3.mkdir(parents=True)
            recipe_runner._barrier_write(barrier3, "rank0.done", {"status": "ok"})
            fast_crash_cfg = {
                "argv": [sys.executable, "-c", "raise SystemExit(7)"],
                "server_env": {},
            }
            # Allow the subprocess to exit before the first poll by sleeping
            # inside a wrapper that runs the worker with a tiny initial race.
            orig_popen = recipe_runner.subprocess.Popen

            def _popen_then_wait(*args, **kwargs):
                proc = orig_popen(*args, **kwargs)
                proc.wait(timeout=5)
                return proc

            with (
                patch.object(recipe_runner, "RESULTS", worker_results3),
                patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=_popen_then_wait
                ),
            ):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        fast_crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier3,
                        poll_s=0.05,
                    )
            fail_rec = json.loads((barrier3 / "fail-rank-1.json").read_text())
            exit_rec3 = json.loads((barrier3 / "exit-rank-1.json").read_text())
            self.assertEqual(fail_rec["exit_code"], 7)
            self.assertEqual(exit_rec3["exit_code"], 7)
            with (
                patch.object(recipe_runner, "RESULTS", rank0_results),
                self.assertRaisesRegex(RuntimeError, "multi-node worker exited"),
            ):
                recipe_runner._wait_workers_exit(barrier3, 2, timeout=2.0, poll_s=0.05)

            # Case 4: Exact mid-window race: first poll() returns None, then worker
            # exits 7 AND rank0.done appears before _stop_process_group() runs ->
            # must still preserve exit_code 7 and fail rank 0 wait.
            barrier4 = root / "ranks4/barrier"
            barrier4.mkdir(parents=True)
            worker_results4 = root / "ranks4/rank-1/results"
            worker_results4.mkdir(parents=True)
            proc_holder = {}

            def _capture_popen(*args, **kwargs):
                proc = orig_popen(*args, **kwargs)
                proc_holder["proc"] = proc
                return proc

            def _race_barrier_names(bdir):
                # Simulate the exact window between poll()==None and barrier read:
                # wait for subprocess to exit with code 7, then publish rank0.done.
                proc_holder["proc"].wait(timeout=5)
                recipe_runner._barrier_write(barrier4, "rank0.done", {"status": "ok"})
                return {"rank0.done"}

            delayed_crash_cfg = {
                "argv": [
                    sys.executable,
                    "-c",
                    "import time; time.sleep(0.15); raise SystemExit(7)",
                ],
                "server_env": {},
            }
            with (
                patch.object(recipe_runner, "RESULTS", worker_results4),
                patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=_capture_popen
                ),
                patch.object(
                    recipe_runner, "_barrier_names", side_effect=_race_barrier_names
                ),
            ):
                with self.assertRaisesRegex(recipe_runner.StartupError, "server_exit"):
                    recipe_runner.run_worker_node(
                        delayed_crash_cfg,
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="198.51.100.10:29500",
                        barrier_dir=barrier4,
                        poll_s=0.05,
                    )
            fail_rec4 = json.loads((barrier4 / "fail-rank-1.json").read_text())
            exit_rec4 = json.loads((barrier4 / "exit-rank-1.json").read_text())
            self.assertEqual(fail_rec4["exit_code"], 7)
            self.assertEqual(exit_rec4["exit_code"], 7)
            with (
                patch.object(recipe_runner, "RESULTS", rank0_results),
                self.assertRaisesRegex(RuntimeError, "multi-node worker exited"),
            ):
                recipe_runner._wait_workers_exit(barrier4, 2, timeout=2.0, poll_s=0.05)

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_multinode_cluster_transport_sets_gang_mode_verifies_all_workers_and_cleanup(
        self,
    ):
        digest_ok = "sha256:" + "d" * 64
        digest_bad = "sha256:" + "e" * 64
        source_sha = "a" * 40
        for scenario in (
            "ok",
            "host_access_denied",
            "digest_mismatch",
            "cleanup_leftover",
        ):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as temp:
                root = Path(temp).resolve()
                workspace = root / "checkout"
                staging = root / "staging"
                retained = root / "retained"
                tools = root / "bin"
                backend = workspace / ".ppu-infra/cluster-run/scripts"
                for folder in (staging, retained, tools, backend):
                    folder.mkdir(parents=True)
                scripts = workspace / "scripts/ci/ppu"
                shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
                _copy_policy_inputs(workspace)
                payloads = workspace / "wheels"
                payloads.mkdir()
                (scripts / "recipe_bundle.py").write_text("# verified separately\n")
                (payloads / "recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": "0" * 64})
                )
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 12.5,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": "c" * 64,
                }
                (workspace / "fixture.json").write_text(json.dumps(summary))
                (tools / "git").write_text(
                    f'#!/bin/bash\ncase "$1" in -C) echo {CI_INFRA_PIN};; '
                    f"*) echo {source_sha};; esac\n"
                )
                pod0_json = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{digest_ok}",
                                }
                            ]
                        }
                    }
                )
                pod1_digest = digest_bad if scenario == "digest_mismatch" else digest_ok
                pod1_json = json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": f"docker-pullable://registry.internal/team/sglang@{pod1_digest}",
                                }
                            ]
                        }
                    }
                )
                leftover_line = (
                    'if [[ "$*" == *"get pods "* ]]; then echo "pod/stray-worker-1"; exit 0; fi\n'
                    if scenario == "cleanup_leftover"
                    else ""
                )
                (tools / "kubectl").write_text(f"#!/bin/bash\n{leftover_line}")
                (tools / "timeout").write_text('#!/bin/bash\nshift\nexec "$@"\n')
                for tool in tools.iterdir():
                    tool.chmod(0o700)
                (backend / "stage-source.sh").write_text(
                    f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n'
                )
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (
                            str(tools),
                            str(Path(sys.executable).parent),
                            os.environ["PATH"],
                        )
                    ),
                    "TIER": "fast_sanity",
                    "MODEL_KEY": "fixture-multinode",
                    "RECIPE_PPU_COUNT": "8",
                    "RECIPE_NNODES": "2",
                    "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": (
                        "false" if scenario == "host_access_denied" else "true"
                    ),
                    "GITHUB_WORKSPACE": str(workspace),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_RUN_ID": "77",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_K8S_CONFIG_SHA256": "",
                    "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                    "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                    "PPU_CI_K8S_STAGE_ROOT": str(staging),
                    "PPU_CI_SOURCE_SHA": source_sha,
                    "PPU_CI_JIT_ROOT": str(root / "jit"),
                    "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_ok}",
                }

                def simulate(outputs, worker_env, job_log_dir):
                    self.assertEqual(outputs["nnodes"], "2")
                    self.assertEqual(outputs["nproc_per_node"], "8")
                    self.assertEqual(outputs["node_selector"], "board-type=ZW-M890P")
                    self.assertIn("privileged: true", outputs["container_options"])
                    self.assertIn("host_ipc: true", outputs["container_options"])
                    self.assertIn("host_network: true", outputs["container_options"])
                    self.assertEqual(worker_env["RECIPE_NNODES"], "2")
                    self.assertEqual(worker_env["RECIPE_PPU_COUNT"], "8")
                    worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                    (worker_art / "results").mkdir(parents=True, exist_ok=True)
                    (worker_art / "ranks/rank-1").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(
                        workspace / "fixture.json", worker_art / "results/summary.json"
                    )
                    (worker_art / "ranks/rank-1/runtime.log").write_text(
                        "worker1 ok\n", encoding="utf-8"
                    )
                    (job_log_dir / "monitor.log").write_text(
                        "monitor ok\n", encoding="utf-8"
                    )
                    (job_log_dir / "pod-status-worker-0.json").write_text(
                        pod0_json, encoding="utf-8"
                    )
                    (job_log_dir / "pod-status-worker-1.json").write_text(
                        pod1_json, encoding="utf-8"
                    )
                    (job_log_dir / "pod-status.json").write_text(
                        pod0_json, encoding="utf-8"
                    )
                    return "success", "succeeded"

                prep_proc, outputs, fin_proc, _ = _run_prepare_then_finalize(
                    scripts,
                    workspace,
                    env,
                    simulate_cluster=simulate,
                    queue_seconds="120",
                )
                pub = json.loads((workspace / "ppu-public/recipe.json").read_text())
                if scenario == "ok":
                    self.assertEqual(
                        prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
                    )
                    self.assertEqual(
                        fin_proc.returncode, 0, fin_proc.stdout + fin_proc.stderr
                    )
                    self.assertEqual(pub["outcome"], "pass")
                    self.assertEqual(pub["runtime_image"], f"@{digest_ok}")
                    self.assertEqual(pub["queue_s"], 120)
                    retained_dir = (
                        retained
                        / "sglang/logs/sglang-for-sail/77-1"
                        / source_sha[:12]
                        / "fast_sanity/fixture-multinode"
                    )
                    self.assertTrue(
                        (retained_dir / "ranks/rank-1/runtime.log").is_file()
                    )
                elif scenario == "host_access_denied":
                    self.assertNotEqual(prep_proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "runner_preflight")
                elif scenario == "digest_mismatch":
                    self.assertNotEqual(fin_proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "image_resolution")
                else:
                    self.assertNotEqual(fin_proc.returncode, 0)
                    self.assertEqual(pub["outcome"], "fail")
                    self.assertEqual(pub["failure_phase"], "cleanup")

    def test_nightly_workflow_declares_serial_multinode_slot_and_finish_gate(self):
        import yaml
        from test_recipe_pd_workflow import caller_context, rendered

        workflow = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        gate_multi = workflow["jobs"]["pr-gate-multinode"]
        self.assertEqual(gate_multi["uses"], "./.github/workflows/ppu-approval.yml")
        nightly = caller_context("run-ci-ppu-nightly", tier="model_sanity")
        self.assertEqual(
            rendered(gate_multi["with"]["label"], nightly), "run-ci-ppu-multinode"
        )
        single = workflow["jobs"]["recipe-sanity"]
        single_810e = workflow["jobs"]["recipe-sanity-810e"]
        self.assertEqual(single["env"]["RECIPE_NNODES"], "1")
        self.assertEqual(single["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false")
        self.assertEqual(single_810e["env"]["RECIPE_NNODES"], "1")
        self.assertEqual(
            single_810e["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false"
        )
        plan_job = workflow["jobs"]["plan"]
        self.assertIn("pr-gate-multinode", plan_job["needs"])
        plan_run = next(s["run"] for s in plan_job["steps"] if s.get("id") == "plan")
        self.assertNotIn("--topology", plan_run)
        self.assertIn("run-ci-ppu-multinode", plan_run)
        self.assertIn("prior_single_run", plan_run)
        multi = workflow["jobs"]["recipe-sanity-multinode"]
        for job_obj in (single, single_810e, multi):
            trusted_checkout = next(
                s
                for s in job_obj["steps"]
                if s.get("with", {}).get("path") == ".ppu-trusted-ci"
            )
            self.assertEqual(
                trusted_checkout["with"]["repository"], "${{ job.workflow_repository }}"
            )
            self.assertEqual(trusted_checkout["with"]["ref"], "${{ job.workflow_sha }}")
            cluster_step = next(s for s in job_obj["steps"] if s.get("id") == "cluster")
            self.assertEqual(cluster_step["uses"], CI_INFRA_ACTION)
            inputs = cluster_step["with"]
            if job_obj is multi:
                self.assertEqual(
                    inputs["rack_policy"],
                    "${{ env.PPU_CI_BOARD == 'ZW-M890P' && 'same' || '' }}",
                )
                self.assertEqual(
                    inputs["segment_policy"],
                    "${{ env.PPU_CI_BOARD == 'OAM-810E' && 'same' || '' }}",
                )
                self.assertNotIn("rack_count", inputs)
            else:
                self.assertNotIn("rack_policy", inputs)
                self.assertNotIn("segment_policy", inputs)
            self.assertEqual(inputs["log_dir"], "${{ steps.prepare.outputs.log_dir }}")
            prepare_run = next(
                s["run"] for s in job_obj["steps"] if s.get("id") == "prepare"
            )
            self.assertIn(
                'exec bash "$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --prepare',
                prepare_run,
            )
            finalize_run = next(
                s["run"] for s in job_obj["steps"] if s.get("id") == "finalize"
            )
            self.assertIn(
                'exec bash "$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --finalize',
                finalize_run,
            )
            cleanup_run = next(
                s["run"]
                for s in job_obj["steps"]
                if "cleanup_recipe_cluster.sh" in s.get("run", "")
            )
            self.assertIn(
                '"$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/cleanup_recipe_cluster.sh"',
                cleanup_run,
            )
        self.assertEqual(multi["runs-on"], "k8s-runner-group-cpu-thead")
        self.assertEqual(str(multi["strategy"]["max-parallel"]), "1")
        self.assertIn("pr-gate-multinode", multi["needs"])
        self.assertIn("always() && !cancelled()", multi["if"])
        self.assertIn("needs.pr-gate-multinode.outputs.approved == 'true'", multi["if"])
        self.assertIn("needs.recipe-sanity.result != 'cancelled'", multi["if"])
        self.assertNotIn("needs.recipe-sanity.result == 'success'", multi["if"])
        self.assertEqual(multi["env"]["RECIPE_NNODES"], "${{ matrix.nnodes }}")
        self.assertEqual(multi["env"]["RECIPE_PPU_COUNT"], "${{ matrix.ppu_count }}")
        self.assertEqual(multi["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "true")
        multi_steps = {s["id"]: s for s in multi["steps"] if "id" in s}
        for secret_key in (
            "PPU_CI_K8S_RUNTIME_DIGEST",
            "PPU_CI_RECIPE_IMAGE_REPO",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS",
        ):
            self.assertNotIn(secret_key, multi["env"])
            self.assertEqual(
                multi_steps["prepare"]["env"][secret_key],
                f"${{{{ secrets.{secret_key} }}}}",
            )
            self.assertEqual(
                multi_steps["finalize"]["env"][secret_key],
                f"${{{{ secrets.{secret_key} }}}}",
            )
        self.assertIn("recipe-sanity-finish", workflow["jobs"])
        self.assertIn(
            "jobs.recipe-sanity-finish.outputs.result",
            workflow["on"]["workflow_call"]["outputs"]["sanity-result"]["value"],
        )

    def test_multinode_pod_exports_roce_overrides_and_diagnostics_classify_nccl_causes(
        self,
    ):
        pod_script = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        for expected in (
            'export MASTER_ADDR="${PPU_CI_DIST_INIT_ADDR%:*}"',
            'export MASTER_PORT="${PPU_CI_DIST_INIT_ADDR##*:}"',
            'export NCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"',
            'export PCCL_SOCKET_IFNAME="=${GLOO_SOCKET_IFNAME}"',
            'export NCCL_IB_HCA="$effective_hcas"',
            'export PCCL_IB_HCA="$effective_hcas"',
            'export PCCL_IB_GID_INDEX="$NCCL_IB_GID_INDEX"',
            "export PCCL_MNNVL_ENABLE=0",
            "export NCCL_MNNVL_ENABLE=0",
            "export PCCL_CUMEM_ENABLE=0",
            "export NCCL_CUMEM_ENABLE=0",
            "export PCCL_NET_GDR_LEVEL=LOC",
            "export NCCL_NET_GDR_LEVEL=LOC",
            "export PCCL_DEBUG=WARN",
            "export NCCL_DEBUG=WARN",
        ):
            self.assertIn(expected, pod_script)
        self.assertEqual(
            diagnostic_codes(
                "multinode: rank=0/2 dist_init_addr=10.0.0.1:29500 gid=3 iface=bond0\n"
                "DistBackendError: ncclCommInitRank unhandled system error cuMem"
            ),
            [
                "nccl_error",
                "nccl_comm_init",
                "nccl_system_error",
                "nccl_cumem",
                "gid_idx_3",
            ],
        )

    def test_failsafe_cleanup_verifies_zero_leftover_resources_after_cancel(self):
        script = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            ws = root / "ws"
            ws.mkdir(parents=True)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            stage_file = root / "stage/source.tar.gz"
            stage_file.parent.mkdir()
            stage_file.write_text("tarball", encoding="utf-8")
            log_dir = root / "log-dir"
            (log_dir / "_setup").mkdir(parents=True)

            # Case 1a: neither state file nor verified marker -> fail-closed missing_state.
            missing = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(missing.returncode, 0)
            missing_payload = json.loads(missing.stdout.splitlines()[0])
            self.assertFalse(missing_payload["cleanup_verified"])
            self.assertEqual(missing_payload["source"], "missing_state")

            # Case 1b: no state file, but orchestrator wrote verified marker -> pass.
            marker = runner_temp / "ppu-cleanup-verified.json"
            marker.write_text(
                '{"cleanup_verified": true, "schema": "ppu-cleanup/v1", "source": "orchestrator_trap"}\n',
                encoding="utf-8",
            )
            noop = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(noop.returncode, 0, noop.stderr)
            self.assertTrue(json.loads(noop.stdout)["cleanup_verified"])
            self.assertEqual(json.loads(noop.stdout)["source"], "orchestrator_trap")
            marker.unlink()

            # Case 2: state file present (orchestrator killed mid-cancel) -> failsafe deletes K8s & staging & log_dir.
            kubectl_calls = root / "kubectl-calls.log"
            kubectl = fake_bin / "kubectl"
            kubectl.write_text(
                "#!/usr/bin/env bash\n"
                f'printf "%s\\n" "$*" >> "{kubectl_calls}"\n'
                'if [[ "$1" == "delete" ]]; then\n'
                f'  rm -f -- "{stage_file}"\n'
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            kubectl.chmod(0o755)
            state = runner_temp / "ppu-cleanup-state.json"
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(stage_file),
                        "log_dir": str(log_dir),
                    }
                ),
                encoding="utf-8",
            )
            cleaned = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(cleaned.returncode, 0, cleaned.stderr)
            payload = json.loads(cleaned.stdout)
            self.assertTrue(payload["cleanup_verified"])
            self.assertEqual(payload["source"], "always_failsafe")
            self.assertEqual(payload["leftover_pods"], 0)
            self.assertEqual(payload["leftover_services"], 0)
            self.assertEqual(payload["leftover_podgroups"], 0)
            self.assertEqual(payload["leftover_staging"], 0)
            self.assertFalse(state.exists())
            self.assertFalse(log_dir.exists())
            self.assertIn("delete pod", kubectl_calls.read_text(encoding="utf-8"))
            self.assertIn("delete podgroups", kubectl_calls.read_text(encoding="utf-8"))

            # Case 3: leftover pod remains -> failsafe exits non-zero and preserves state file.
            kubectl.write_text(
                '#!/usr/bin/env bash\nif [[ "$*" == *"get pods"* ]]; then echo "pod/stray-worker-0"; fi\nexit 0\n',
                encoding="utf-8",
            )
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(stage_file),
                    }
                ),
                encoding="utf-8",
            )
            leaked = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.environ['PATH']}",
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(leaked.returncode, 0)
            payload_leaked = json.loads(leaked.stdout.splitlines()[0])
            self.assertFalse(payload_leaked["cleanup_verified"])
            self.assertEqual(payload_leaked["leftover_pods"], 1)
            self.assertTrue(state.exists())

    def test_pp_stage_shard_selection_and_synchronized_warm(self):
        import concurrent.futures
        from unittest import mock

        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            snap = root / "snapshot"
            snap.mkdir()
            (snap / "config.json").write_text(
                json.dumps({"num_hidden_layers": 92}), encoding="utf-8"
            )
            weight_map = {
                "model.embed_tokens.weight": "shard-0.safetensors",
                "model.layers.0.mlp.weight": "shard-0.safetensors",
                "model.layers.45.mlp.weight": "shard-1.safetensors",
                "model.layers.46.mlp.weight": "shard-2.safetensors",
                "model.layers.91.mlp.weight": "shard-3.safetensors",
                "model.norm.weight": "shard-3.safetensors",
                "lm_head.weight": "shard-3.safetensors",
                "mtp.layers.0.weight": "shard-mtp.safetensors",
            }
            for fname in set(weight_map.values()):
                (snap / fname).write_bytes(b"x" * 1024)
            (snap / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map}), encoding="utf-8"
            )

            r0_shards, r0_layers, total = recipe_runner.select_pp_stage_shards(
                snap, pp_size=2, pp_rank=0
            )
            r1_shards, r1_layers, _ = recipe_runner.select_pp_stage_shards(
                snap, pp_size=2, pp_rank=1
            )
            self.assertEqual(total, 5)
            self.assertEqual(r0_layers, (0, 46))
            self.assertEqual(r1_layers, (46, 92))
            self.assertEqual(
                [p.name for p in r0_shards],
                ["shard-0.safetensors", "shard-1.safetensors"],
            )
            self.assertEqual(
                [p.name for p in r1_shards],
                ["shard-2.safetensors", "shard-3.safetensors"],
            )

            # Two ranks warm disjoint halves and synchronize via barrier_dir.
            barrier = root / "barrier"
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            flags = ["--tp-size", "8", "--pp-size", "2"]
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    f0 = pool.submit(
                        recipe_runner.warm_pp_stage_shards,
                        snap,
                        flags=flags,
                        nnodes=2,
                        node_rank=0,
                        barrier_dir=barrier,
                        max_workers=2,
                        poll_s=0.05,
                    )
                    f1 = pool.submit(
                        recipe_runner.warm_pp_stage_shards,
                        snap,
                        flags=flags,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        max_workers=2,
                        poll_s=0.05,
                    )
                    t0 = f0.result(timeout=10)
                    t1 = f1.result(timeout=10)
            self.assertGreater(t0, 0.0)
            self.assertGreater(t1, 0.0)
            self.assertTrue((barrier / "warm-rank-0.json").is_file())
            self.assertTrue((barrier / "warm-rank-1.json").is_file())
            self.assertIn(
                "pp_warm_done", (results_dir / "page-cache-warm.log").read_text()
            )

    def test_probes_respects_always_thinking_override_and_chat_template_kwargs(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("recipe_runner.RESULTS", Path(temp) / "results") as results,
        ):
            results.mkdir()
            for probe in (
                {"max_tokens": 128},
                {
                    "max_tokens": 1024,
                    "thinking": None,
                    "chat_template_kwargs": {"reasoning_effort": "low"},
                },
            ):
                responses = [_chat_response(ans) for _, ans in MODEL_SANITY_QUESTIONS]
                responses.append(_chat_stream())
                with (
                    self.subTest(probe=probe),
                    patch("recipe_runner.request", side_effect=responses) as request,
                ):
                    probes(probe, fast=False)
                    for call in request.call_args_list:
                        payload = json.loads(call.args[1])
                        self.assertEqual(payload["max_tokens"], probe["max_tokens"])
                        if "thinking" in probe:
                            self.assertNotIn("thinking", payload)
                            self.assertEqual(
                                payload["chat_template_kwargs"],
                                {"reasoning_effort": "low"},
                            )
                        else:
                            self.assertEqual(payload["thinking"], {"type": "disabled"})
                            self.assertNotIn("chat_template_kwargs", payload)

    def test_orchestrator_aborts_before_submit_on_cleanup_state_write_failure(self):
        script = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        # Durable cleanup_state write in --prepare must happen BEFORE emitting
        # ready=true and MUST NOT use a single `&&` chain that suppresses write failures.
        self.assertLess(
            script.index('> "${cleanup_state}.tmp"'),
            script.index("ready=true"),
        )
        self.assertNotIn('> "${cleanup_state}.tmp" &&', script)

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            workspace = root / "ws"
            scripts_dir = workspace / "scripts/ci/ppu"
            scripts_dir.mkdir(parents=True)
            for name in (
                "run_recipe_cluster.sh",
                "recipe_cluster_config.py",
                "recipe_image.py",
                "recipe_bundle.py",
                "recipe_report.py",
                "recipe_publish.py",
                "recipe_performance.py",
                "recipe_retention.py",
                "recipe_diagnostics.py",
                "unit_test_summary.py",
                "ppu_recipe.py",
                "recipe_policy.py",
                "recipe_commands.py",
            ):
                src = REPO_ROOT / "scripts/ci/ppu" / name
                dst = scripts_dir / name
                dst.write_bytes(src.read_bytes())
                if src.stat().st_mode & 0o111:
                    dst.chmod(0o755)
            _copy_policy_inputs(workspace)
            subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"],
                cwd=workspace,
                check=True,
            )
            subprocess.run(
                ["git", "config", "user.name", "CI"], cwd=workspace, check=True
            )
            subprocess.run(["git", "add", "."], cwd=workspace, check=True)
            subprocess.run(
                ["git", "commit", "-q", "-m", "init"], cwd=workspace, check=True
            )
            source_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=workspace, text=True
            ).strip()

            infra = workspace / ".ppu-infra/cluster-run/scripts"
            infra.mkdir(parents=True)
            (infra / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{root / "staging"}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            fake_bin = root / "bin"
            fake_bin.mkdir()
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            (fake_bin / "git").write_text(
                "#!/usr/bin/env bash\n"
                f'if [[ "$1" == "-C" && "$3" == "rev-parse" ]]; then echo {CI_INFRA_PIN}; exit 0; fi\n'
                'exec /usr/bin/git "$@"\n'
            )
            (fake_bin / "git").chmod(0o755)

            retained = root / "retained"
            retained.mkdir(mode=0o700)
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ro_temp = root / "ro-temp"
            ro_temp.mkdir(mode=0o500)
            digest_ok = "sha256:" + "a" * 64
            gh_out = root / "gha-output"
            try:
                proc = subprocess.run(
                    ["bash", str(scripts_dir / "run_recipe_cluster.sh"), "--prepare"],
                    cwd=workspace,
                    env={
                        **os.environ,
                        "PATH": f"{fake_bin}:{os.environ['PATH']}",
                        "TIER": "fast_sanity",
                        "MODEL_KEY": "fixture-multinode",
                        "RECIPE_PPU_COUNT": "8",
                        "RECIPE_NNODES": "2",
                        "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                        "PPU_CI_SKIP_WHEEL_INSTALL": "true",
                        "PPU_CI_RUNTIME_IMAGE_DIGEST": digest_ok,
                        "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_ok}",
                        "PPU_CI_RECIPE_IMAGE_REPO": "registry.internal/team/sglang",
                        "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
                        "PPU_PUBLIC_SUMMARY": str(root / "summary.md"),
                        "GITHUB_OUTPUT": str(gh_out),
                        "GITHUB_WORKSPACE": str(workspace),
                        "RUNNER_TEMP": str(ro_temp),
                        "GITHUB_RUN_ID": "99",
                        "GITHUB_RUN_ATTEMPT": "1",
                        "PPU_CI_K8S_CONFIG_SHA256": "",
                        "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
                        "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
                        "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
                        "PPU_CI_K8S_STAGE_ROOT": str(staging),
                        "PPU_CI_SOURCE_SHA": source_sha,
                        "PPU_CI_JIT_ROOT": str(root / "jit"),
                        "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            finally:
                ro_temp.chmod(0o700)
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn(
                "ready=true", _parse_github_output(gh_out).get("ready", "")
            )
            self.assertEqual(list(staging.glob("**/source.tar.gz")), [])

    def test_retain_rejects_intermediate_rank_symlinks_and_archives_warmup_logs(self):
        import recipe_retention

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            outside = root / "outside"
            outside.mkdir()
            secret = outside / "runtime.log"
            secret.write_text("SECRET_OUTSIDE_JOB\n", encoding="utf-8")

            src = root / "scratch"
            (src / "results").mkdir(parents=True)
            (src / "launcher.log").write_text("launcher\n", encoding="utf-8")
            (src / "provenance.json").write_text("{}\n", encoding="utf-8")
            (src / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            (src / "results/page-cache-warm.log").write_text(
                "pp_warm_done rank=0/2 shards=106/213\n", encoding="utf-8"
            )
            # Legitimate rank-1 warm log + symlinked rank-2 directory pointing outside.
            (src / "ranks/rank-1/results").mkdir(parents=True)
            (src / "ranks/rank-1/results/page-cache-warm.log").write_text(
                "pp_warm_done rank=1/2 shards=107/213\n", encoding="utf-8"
            )
            (src / "ranks/rank-2").symlink_to(outside)

            archive_root = root / "archive"
            archive_root.mkdir(mode=0o700)
            sha = "a" * 40
            recipe_retention.retain(
                {
                    "PPU_CI_SOURCE_SHA": sha,
                    "TIER": "model_sanity",
                    "MODEL_KEY": "fixture-multinode",
                    "GITHUB_RUN_ID": "88",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive_root),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "RECIPE_OUTCOME": "success",
                }
            )
            dest = (
                archive_root
                / "sglang/logs/sglang-for-sail/88-1"
                / sha[:12]
                / "model_sanity/fixture-multinode"
            )
            index = json.loads((dest / "index.json").read_text(encoding="utf-8"))
            self.assertIn("page-cache-warm.log", index["files"])
            self.assertIn("ranks/rank-1/results/page-cache-warm.log", index["files"])
            self.assertNotIn("ranks/rank-2/runtime.log", index["files"])
            self.assertFalse((dest / "ranks/rank-2/runtime.log").exists())

    def test_gang_snapshot_resolution_locks_single_revision_across_ranks(self):
        import concurrent.futures
        from unittest import mock

        import recipe_runner

        rev_a = "a" * 40
        rev_b = "b" * 40
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            barrier = root / "barrier"
            state = {"current": rev_a}

            def fake_cached(repo_id, revision):
                resolved = state["current"] if revision is None else revision
                return f"/cache/snapshots/{resolved}", resolved

            with mock.patch.object(
                recipe_runner, "cached_model_path", side_effect=fake_cached
            ):
                p0, r0 = recipe_runner._resolve_gang_snapshot(
                    "fixture/Multinode",
                    None,
                    nnodes=2,
                    node_rank=0,
                    barrier_dir=barrier,
                    poll_s=0.02,
                )
                # Mutate refs/main between rank 0 and rank 1 resolution.
                state["current"] = rev_b
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                    p1, r1 = pool.submit(
                        recipe_runner._resolve_gang_snapshot,
                        "fixture/Multinode",
                        None,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        poll_s=0.02,
                    ).result(timeout=5)
            self.assertEqual((p0, r0), (p1, r1))
            self.assertEqual(r1, rev_a)

    def test_stop_process_group_reaps_surviving_children_after_leader_sigkill(self):
        import signal
        import time

        import recipe_runner

        with tempfile.TemporaryDirectory() as raw_root:
            pid_file = Path(raw_root) / "child.pid"
            # Leader spawns a child in the same process group and waits.
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    (
                        "import os, subprocess, sys, time; "
                        f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                        f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
                        "time.sleep(60)"
                    ),
                ],
                start_new_session=True,
            )
            deadline = time.monotonic() + 5.0
            while not pid_file.exists() or not pid_file.read_text().strip():
                if time.monotonic() > deadline:
                    proc.kill()
                    self.fail("child pid file not created")
                time.sleep(0.05)
            child_pid = int(pid_file.read_text().strip())
            # Kill ONLY the group leader, leaving its child alive in the group.
            os.kill(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
            os.kill(child_pid, 0)  # Child is still alive before cleanup.

            sent, rc = recipe_runner._stop_process_group(proc)
            self.assertFalse(sent)
            self.assertEqual(rc, -signal.SIGKILL)
            # Child must be dead after _stop_process_group.
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child_pid, signal.SIGKILL)
                self.fail("child process survived after _stop_process_group")

    def test_pp_layer_indices_match_sglang_runtime_remainder_and_partition_override(
        self,
    ):
        import recipe_runner

        # 5 layers across PP2 -> runtime puts remainder on later stages: [0, 2) and [2, 5).
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=0), (0, 2)
        )
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=1), (2, 5)
        )
        # Custom SGLANG_PP_LAYER_PARTITION override is honored.
        env = {"SGLANG_PP_LAYER_PARTITION": "1,4"}
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=0, server_env=env),
            (0, 1),
        )
        self.assertEqual(
            recipe_runner._pp_layer_indices(5, pp_size=2, pp_rank=1, server_env=env),
            (1, 5),
        )

    def test_recent_failures_ignores_healthy_multinode_run_and_surfaces_prior_oom(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            model = "multinode-test"
            (root / f"{model}.yaml").touch()
            base = root / "sglang/logs/sglang-for-sail"
            # Run 100: failed with OOM.
            r100 = base / "100-1" / ("a" * 12) / "model_sanity" / model
            r100.mkdir(parents=True)
            (r100 / "index.json").write_text("{}")
            (r100 / "runtime.log").write_text("CUDA out of memory\n", encoding="utf-8")
            # Run 101: later healthy run with outcome=pass and rank-1.status=0.
            r101 = base / "101-1" / ("b" * 12) / "model_sanity" / model
            (r101 / "ranks").mkdir(parents=True)
            (r101 / "index.json").write_text("{}")
            (r101 / "summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            (r101 / "ranks/rank-1.status").write_text("0\n", encoding="utf-8")

            with patch("recipe_cluster_diagnostics.MODEL_POLICY_ROOT", root):
                records = recent_failures(root, 102, model_filter=model)
            self.assertEqual(
                records,
                [
                    {
                        "run_id": 100,
                        "tier": "model_sanity",
                        "model": model,
                        "codes": ["cuda_oom", "worker_oom"],
                    }
                ],
            )

    def test_recent_failures_reports_cleanup_failed_run_even_when_worker_summary_passed(
        self,
    ):
        import recipe_retention

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            model = "multinode-test"
            (root / f"{model}.yaml").touch()
            archive_root = root / "archive"
            archive_root.mkdir(mode=0o700)
            base = archive_root / "sglang/logs/sglang-for-sail"
            # Run 100: older OOM.
            r100 = base / "100-1" / ("a" * 12) / "model_sanity" / model
            r100.mkdir(parents=True)
            (r100 / "index.json").write_text(
                json.dumps({"job_outcome": "fail"}), encoding="utf-8"
            )
            (r100 / "runtime.log").write_text("CUDA out of memory\n", encoding="utf-8")

            # Run 102: worker summary passed, but later cluster cleanup failed
            # (RECIPE_OUTCOME=failure) so index.json records job_outcome=fail.
            src = root / "scratch-102"
            (src / "results").mkdir(parents=True)
            (src / "launcher.log").write_text(
                "Command failed during cleanup\n", encoding="utf-8"
            )
            (src / "recipe-phase.txt").write_text("cleanup\n", encoding="utf-8")
            (src / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            recipe_retention.retain(
                {
                    "PPU_CI_SOURCE_SHA": "c" * 40,
                    "TIER": "model_sanity",
                    "MODEL_KEY": model,
                    "GITHUB_RUN_ID": "102",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(archive_root),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "runner-temp"),
                    "GITHUB_WORKSPACE": str(root / "workspace"),
                    "RECIPE_OUTCOME": "failure",
                }
            )
            with patch("recipe_cluster_diagnostics.MODEL_POLICY_ROOT", root):
                records = recent_failures(archive_root, 103, model_filter=model)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["run_id"], 102)
            self.assertIn("worker_exit", records[0]["codes"])

    def test_failsafe_cleanup_cleans_empty_stage_dir_and_is_idempotent_on_retry(self):
        script = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            ws = root / "ws"
            ws.mkdir(parents=True)
            fake_bin = root / "bin"
            fake_bin.mkdir()
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)

            job_name = "sglang-recipe-deadbeef01234567"
            empty_stage_dir = root / f"{job_name}.abcdef12"
            empty_stage_dir.mkdir()
            log_dir = root / "log-dir"
            (log_dir / "_setup").mkdir(parents=True)
            state = runner_temp / "ppu-cleanup-state.json"
            state.write_text(
                json.dumps(
                    {
                        "job_name": job_name,
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(empty_stage_dir / "source.tar.gz"),
                    }
                ),
                encoding="utf-8",
            )
            env = {
                **os.environ,
                "PATH": f"{fake_bin}:{os.environ['PATH']}",
                "RUNNER_TEMP": str(runner_temp),
                "GITHUB_WORKSPACE": str(ws),
            }
            first = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertTrue(json.loads(first.stdout)["cleanup_verified"])
            self.assertFalse(empty_stage_dir.exists())
            self.assertFalse(state.exists())

            # Immediate retry must succeed via the persisted verified marker.
            second = subprocess.run(
                ["bash", str(script)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertTrue(json.loads(second.stdout)["cleanup_verified"])

    def test_select_explicit_filter_ignores_unrelated_unsupported_topology(self):
        from unittest import mock

        import recipe_select

        with tempfile.TemporaryDirectory() as raw_root:
            policy_root = Path(raw_root) / "policy"
            models_dir = policy_root / "models"
            models_dir.mkdir(parents=True)
            supported = select(
                "model_sanity", hardware="zhenwu_m890", topology="single_node"
            )["include"][0]
            model = supported["model"]
            policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
            shutil.copyfile(policy, models_dir / policy.name)
            shutil.copyfile(policy, models_dir / "disagg-demo.yaml")
            orig_topo = recipe_select.cluster_topology

            def fake_topo(path, tier, **kwargs):
                if path.stem == "disagg-demo":
                    raise ValueError(
                        "unsupported cluster topology for policy disagg-demo"
                    )
                return orig_topo(path, tier, **kwargs)

            with (
                mock.patch.object(recipe_select, "DEFAULT_POLICY_ROOT", policy_root),
                mock.patch.object(recipe_select, "validate_paths"),
                mock.patch.object(
                    recipe_select, "cluster_topology", side_effect=fake_topo
                ),
            ):
                selected = recipe_select.select("model_sanity", model)
                self.assertEqual(selected, {"include": [supported]})
                with self.assertRaises(ValueError):
                    recipe_select.select("model_sanity", "disagg-demo")

    def test_run_worker_node_reaps_child_on_early_exit_and_propagates_rank0_error(self):
        import signal
        import time
        from unittest import mock

        import recipe_runner

        # 1) Leader SIGKILLed early -> run_worker_node must still reap child.
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()
            pid_file = root / "child.pid"
            launcher_cmd = [
                sys.executable,
                "-c",
                (
                    "import os, signal, subprocess, sys, time; "
                    "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
                    f"open({str(pid_file)!r}, 'w').write(str(c.pid)); "
                    "os.kill(os.getpid(), signal.SIGKILL)"
                ),
            ]
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                with self.assertRaises(recipe_runner.StartupError):
                    recipe_runner.run_worker_node(
                        {"argv": launcher_cmd, "server_env": {}},
                        "fast_full",
                        nnodes=2,
                        node_rank=1,
                        dist_init_addr="127.0.0.1:29500",
                        barrier_dir=barrier,
                        poll_s=0.05,
                    )
            child_pid = int(pid_file.read_text().strip())
            exit_doc = json.loads((barrier / "exit-rank-1.json").read_text())
            self.assertEqual(exit_doc["exit_code"], -signal.SIGKILL)
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                os.kill(child_pid, signal.SIGKILL)
                self.fail("rank-1 child survived run_worker_node early exit")

        # 2) rank0.done with status=error -> live rank-1 returns fail (not pass).
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()
            (barrier / "rank0.done").write_text(
                json.dumps({"status": "error"}), encoding="utf-8"
            )
            with mock.patch.object(recipe_runner, "RESULTS", results_dir):
                outcome = recipe_runner.run_worker_node(
                    {
                        "argv": [sys.executable, "-c", "import time; time.sleep(60)"],
                        "server_env": {},
                    },
                    "fast_full",
                    nnodes=2,
                    node_rank=1,
                    dist_init_addr="127.0.0.1:29500",
                    barrier_dir=barrier,
                    poll_s=0.05,
                )
            self.assertEqual(outcome["outcome"], "fail")
            exit_doc = json.loads((barrier / "exit-rank-1.json").read_text())
            self.assertEqual(exit_doc["exit_code"], 1)
            self.assertEqual(exit_doc["reason"], "rank0_error")

    def test_server_tears_down_local_process_when_rank0_barrier_write_fails(self):
        import errno
        import time
        from unittest import mock

        import recipe_runner

        spawned = {}
        real_popen = subprocess.Popen

        def tracking_popen(*args, **kwargs):
            proc = real_popen(*args, **kwargs)
            spawned["proc"] = proc
            return proc

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            results_dir = root / "art/results"
            results_dir.mkdir(parents=True)
            barrier = root / "barrier"
            barrier.mkdir()

            class FakeResp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            with (
                mock.patch.object(recipe_runner, "RESULTS", results_dir),
                mock.patch.object(recipe_runner, "request", return_value=FakeResp()),
                mock.patch.object(
                    recipe_runner.subprocess, "Popen", side_effect=tracking_popen
                ),
                mock.patch.object(
                    recipe_runner,
                    "_barrier_write",
                    side_effect=OSError(errno.ENOSPC, "No space left on device"),
                ),
            ):
                with self.assertRaises(OSError):
                    with recipe_runner.server(
                        {
                            "argv": [
                                sys.executable,
                                "-c",
                                "import time; time.sleep(60)",
                            ],
                            "server_env": {},
                        },
                        "fast_full",
                        {},
                        10,
                        nnodes=2,
                        node_rank=0,
                        dist_init_addr="127.0.0.1:29500",
                        barrier_dir=barrier,
                        signal_done_on_exit=True,
                    ):
                        pass
            proc = spawned["proc"]
            deadline = time.monotonic() + 3.0
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIsNotNone(proc.poll())

    def test_failure_reason_attributes_failed_peer_rank_over_rank0_startup(self):
        import recipe_diagnostics

        with tempfile.TemporaryDirectory() as raw_root:
            src = Path(raw_root)
            (src / "worker-phase.txt").write_text("server_startup\n", encoding="utf-8")
            (src / "ranks/barrier").mkdir(parents=True)
            (src / "ranks/rank-1").mkdir(parents=True)
            (src / "ranks/rank-1.status").write_text("1\n", encoding="utf-8")
            (src / "ranks/barrier/fail-rank-1.json").write_text(
                json.dumps({"rank": 1, "exit_code": 1}), encoding="utf-8"
            )
            (src / "ranks/rank-1/worker-phase.txt").write_text(
                "multinode_network\n", encoding="utf-8"
            )
            self.assertEqual(
                recipe_diagnostics.failure_reason(src), "multinode_network"
            )
            # Cleanup precedence remains highest.
            (src / "recipe-phase.txt").write_text("cleanup\n", encoding="utf-8")
            self.assertEqual(recipe_diagnostics.failure_reason(src), "cleanup")

    def test_gid_selector_emits_matched_hca_list_when_majority_excludes_outlier(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            sysfs = root / "infiniband"
            for name, slot in (
                ("mlx5_bond_0", 3),
                ("mlx5_bond_1", 3),
                ("mlx5_bond_2", 5),
            ):
                gids = sysfs / name / "ports/1/gids"
                types = sysfs / name / "ports/1/gid_attrs/types"
                gids.mkdir(parents=True)
                types.mkdir(parents=True)
                (sysfs / name / "ports/1/state").write_text("4: ACTIVE\n")
                (gids / str(slot)).write_text(
                    "fd03:0000:0000:0000:0000:0000:0000:0001\n"
                )
                (types / str(slot)).write_text("RoCE v2\n")
            hca_out = root / "hca.txt"
            proc = subprocess.run(
                ["bash", str(script), "--hca-list-file", str(hca_out)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), "3")
            self.assertEqual(hca_out.read_text().strip(), "=mlx5_bond_0,mlx5_bond_1")

            # Verify run_recipe_pod.sh HCA list intersection against NCCL global
            # prefix & per-entry port semantics.
            pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
                encoding="utf-8"
            )
            hca_block = pod_text[
                pod_text.index('if [[ -s "$hca_list_file"') : pod_text.index(
                    "    GLOO_SOCKET_IFNAME="
                )
            ]

            def nccl_accepted(value: str) -> list[str]:
                invert = value.startswith("^")
                value = value.removeprefix("^")
                exact = value.startswith("=")
                value = value.removeprefix("=")
                tokens = [entry.partition(":") for entry in value.split(",") if entry]

                def selected(dev_name: str, port_num: int) -> bool:
                    return any(
                        (dev_name == dev if exact else dev_name.startswith(dev))
                        and (not suffix or int(suffix) == port_num)
                        for dev, _, suffix in tokens
                    )

                return [
                    f"{dev_name}:{port_num}"
                    for dev_name in ("mlx5_bond_0", "mlx5_bond_1", "mlx5_bond_2")
                    for port_num in (1, 2)
                    if selected(dev_name, port_num) != invert
                ]

            for existing, expected_export, expected_matches in (
                (
                    "",
                    "=mlx5_bond_0,mlx5_bond_1",
                    [
                        "mlx5_bond_0:1",
                        "mlx5_bond_0:2",
                        "mlx5_bond_1:1",
                        "mlx5_bond_1:2",
                    ],
                ),
                ("=mlx5_bond_0:1", "=mlx5_bond_0:1", ["mlx5_bond_0:1"]),
                (
                    "mlx5_bond_:1",
                    "=mlx5_bond_0:1,mlx5_bond_1:1",
                    ["mlx5_bond_0:1", "mlx5_bond_1:1"],
                ),
                (
                    "^mlx5_bond_1",
                    "=mlx5_bond_0",
                    ["mlx5_bond_0:1", "mlx5_bond_0:2"],
                ),
            ):
                res = subprocess.run(
                    [
                        "bash",
                        "-c",
                        hca_block + '\nprintf "%s" "$NCCL_IB_HCA"',
                    ],
                    env={
                        **os.environ,
                        "hca_list_file": str(hca_out),
                        "RECIPE_GID_SYSFS_ROOT": str(sysfs),
                        "NCCL_IB_HCA": existing,
                        "PCCL_IB_HCA": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertEqual(res.stdout, expected_export)
                self.assertEqual(nccl_accepted(res.stdout), expected_matches)

    def test_trusted_cluster_entrypoints_and_isolated_python_helpers(self):
        import re

        import recipe_image
        import yaml

        pr_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/pr-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        nightly_wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        # Ordinary PR cluster preflight must check out the trusted workflow SHA, never candidate SHA.
        pr_cfg = pr_wf["jobs"]["ppu-cluster-config"]
        self.assertEqual(
            pr_cfg["steps"][0]["with"]["repository"], "${{ job.workflow_repository }}"
        )
        self.assertEqual(pr_cfg["steps"][0]["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertIn("python3 -I -B", pr_cfg["steps"][-1]["run"])

        pr_legacy = pr_wf["jobs"]["ppu-legacy-sanity"]
        self.assertEqual(
            pr_legacy["env"]["PPU_CI_ALLOW_MULTINODE_HOST_ACCESS"], "false"
        )
        legacy_trusted = next(
            s
            for s in pr_legacy["steps"]
            if s.get("with", {}).get("path") == ".ppu-trusted-ci"
        )
        self.assertEqual(
            legacy_trusted["with"]["repository"], "${{ job.workflow_repository }}"
        )
        self.assertEqual(legacy_trusted["with"]["ref"], "${{ job.workflow_sha }}")
        self.assertIn(
            '"$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --prepare',
            next(s["run"] for s in pr_legacy["steps"] if s.get("id") == "prepare"),
        )
        self.assertIn(
            '"$RUNNER_TEMP/ppu-trusted-ci/scripts/ci/ppu/run_recipe_cluster.sh" --finalize',
            next(s["run"] for s in pr_legacy["steps"] if s.get("id") == "finalize"),
        )
        self.assertEqual(
            next(s["uses"] for s in pr_legacy["steps"] if s.get("id") == "cluster"),
            CI_INFRA_ACTION,
        )
        self.assertIn(
            "python3 -I -B",
            nightly_wf["jobs"]["cluster-preflight"]["steps"][-1]["run"],
        )

        # Every python3 invocation in host-side shell scripts must run isolated (-I -B).
        for script_name in ("run_recipe_cluster.sh", "cleanup_recipe_cluster.sh"):
            text = (REPO_ROOT / "scripts/ci/ppu" / script_name).read_text(
                encoding="utf-8"
            )
            self.assertEqual(re.findall(r"\bpython3\s+(?!-I\s+-B\b)", text), [])

        # Host-side Python helpers must not import poisoned modules from candidate CWD.
        with tempfile.TemporaryDirectory() as raw_root:
            poison_cwd = Path(raw_root)
            (poison_cwd / "sitecustomize.py").write_text(
                "raise RuntimeError('poisoned sitecustomize')\n", encoding="utf-8"
            )
            for module in ("recipe_diagnostics.py", "recipe_performance.py"):
                (poison_cwd / module).write_text(
                    "raise RuntimeError('poisoned sibling')\n", encoding="utf-8"
                )
            for helper in ("recipe_publish.py", "recipe_image.py", "recipe_bundle.py"):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-I",
                        "-B",
                        str(REPO_ROOT / "scripts/ci/ppu" / helper),
                        "--help",
                    ],
                    cwd=poison_cwd,
                    env={**os.environ, "PYTHONPATH": str(poison_cwd)},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            # Ordinary worker pod verification rejects host namespaces and privileged mode.
            digest = "sha256:" + "a" * 64
            env = {
                "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest}",
                "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
                "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "false",
            }
            pod_file = poison_cwd / "pod.json"
            base_status = {
                "containerStatuses": [
                    {
                        "name": "worker",
                        "imageID": f"docker-pullable://registry.internal/team/sglang@{digest}",
                    }
                ]
            }
            pod_file.write_text(
                json.dumps(
                    {
                        "spec": {
                            "hostNetwork": False,
                            "containers": [
                                {
                                    "name": "worker",
                                    "securityContext": {"privileged": False},
                                }
                            ],
                        },
                        "status": base_status,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                recipe_image.verify_pod_status(pod_file, env), f"@{digest}"
            )
            for bad_spec in (
                {"hostNetwork": True},
                {"hostIPC": True},
                {
                    "containers": [
                        {"name": "worker", "securityContext": {"privileged": True}}
                    ]
                },
            ):
                pod_file.write_text(
                    json.dumps({"spec": bad_spec, "status": base_status}),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "ordinary worker pod"):
                    recipe_image.verify_pod_status(pod_file, env)
                self.assertEqual(
                    recipe_image.verify_pod_status(
                        pod_file,
                        {**env, "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true"},
                    ),
                    f"@{digest}",
                )

    @unittest.skipUnless(shutil.which("jq"), "jq is required")
    def test_plan_incremental_multinode_label_dedupes_only_when_single_node_scheduled(
        self,
    ):
        from collections import Counter

        wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        plan_step = next(
            s["run"] for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "plan"
        )
        git_dir, sha = subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir", "HEAD"], cwd=REPO_ROOT, text=True
        ).splitlines()

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            # Exercise the real planner against a stable selector fixture. Catalog
            # coverage is tested separately from approval and deduplication.
            scripts = root / "scripts/ci/ppu"
            scripts.mkdir(parents=True)
            shutil.copyfile(
                REPO_ROOT / "scripts/ci/ppu/recipe_image.py",
                scripts / "recipe_image.py",
            )
            matrix = {
                "include": [
                    {"model": "single-m890", "ppu_count": 8},
                    {"model": "single-810e", "ppu_count": 8, "board": "OAM-810E"},
                    {"model": "multi-m890", "ppu_count": 8, "nnodes": 2},
                ]
            }
            (scripts / "recipe_select.py").write_text(
                "import sys\n"
                "assert sys.argv[1] == 'model_sanity'\n"
                f"print({json.dumps(matrix)!r})\n",
                encoding="utf-8",
            )
            single_node = Counter(
                [("models", "single-m890"), ("models_810e", "single-810e")]
            )
            multi_node = Counter([("multinode_models", "multi-m890")])
            all_tasks = single_node + multi_node

            fake_bin = root / "bin"
            fake_bin.mkdir()
            runs_json = root / "runs.json"
            jobs_json = root / "jobs.json"
            # Mock gh CLI enforcing real gh 2.92.0 positional-arg check (`--jq --arg` fails).
            (fake_bin / "gh").write_text(
                "#!/usr/bin/env bash\n"
                "set -euo pipefail\n"
                'if [[ "${1:-}" != "api" ]]; then exit 2; fi\n'
                "shift\n"
                "endpoint=''\n"
                "slurp=0\n"
                "while (( $# > 0 )); do\n"
                '  case "$1" in\n'
                "    --paginate) shift ;;\n"
                "    --slurp) slurp=1; shift ;;\n"
                "    --jq) shift 2 ;;\n"
                "    --*) echo 'unknown or unsupported flag' >&2; exit 1 ;;\n"
                '    *) if [[ -n "$endpoint" ]]; then echo "accepts 1 arg(s), received extra" >&2; exit 1; fi; endpoint="$1"; shift ;;\n'
                "  esac\n"
                "done\n"
                'if [[ "$endpoint" == *"/workflows/nightly-test-ppu.yml/runs"* ]]; then cat "'
                + str(runs_json)
                + '"; exit 0; fi\n'
                'if [[ "$endpoint" == *"/actions/runs/100/jobs"* ]]; then\n'
                '  if (( slurp == 1 )); then printf "[%s]\\n" "$(cat "'
                + str(jobs_json)
                + '")"; else cat "'
                + str(jobs_json)
                + '"; fi\n'
                "  exit 0\n"
                "fi\n"
                "echo '{}' \n",
                encoding="utf-8",
            )
            (fake_bin / "gh").chmod(0o755)

            last_plan_outputs: dict[str, str] = {}

            def run_plan(label: str, multinode_approved: bool) -> Counter:
                out = root / f"out-{label}-{multinode_approved}"
                out.write_text("", encoding="utf-8")
                env = {
                    **os.environ,
                    "PATH": f"{fake_bin}:{os.pathsep.join((str(Path(sys.executable).parent), os.environ['PATH']))}",
                    "GIT_DIR": git_dir,
                    "TIER": "model_sanity",
                    "HARDWARE_FILTER": "",
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": "",
                    "IMAGE_TAG": "",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": sha,
                    "PR_HEAD": sha,
                    "EVENT_NAME": "pull_request_target",
                    "EVENT_ACTION": "labeled",
                    "TRIGGER_LABEL": label,
                    "MULTINODE_APPROVED": str(multinode_approved).lower(),
                    "MULTINODE_APPROVED_SHA": sha if multinode_approved else "",
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": "111",
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(
                    ["bash", "-c", plan_step],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                parsed = dict(
                    line.split("=", 1) for line in out.read_text().splitlines()
                )
                last_plan_outputs.clear()
                last_plan_outputs.update(parsed)
                return Counter(
                    (key, item["model"])
                    for key in ("models", "models_810e", "multinode_models")
                    for item in json.loads(parsed[key])["include"]
                )

            # 1) Nightly approval alone schedules only single-node jobs on both boards.
            runs_json.write_text('{"workflow_runs":[]}\n', encoding="utf-8")
            jobs_json.write_text('{"jobs":[]}\n', encoding="utf-8")
            self.assertEqual(run_plan("run-ci-ppu-nightly", False), single_node)

            # 2) Prior non-cancelled run whose single-node jobs were skipped must NOT suppress single-node.
            runs_json.write_text(
                json.dumps({"workflow_runs": [{"id": 100, "conclusion": "success"}]}),
                encoding="utf-8",
            )
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "name": "Model Sanity (single-m890)",
                                "conclusion": "skipped",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), all_tasks)

            # 3) Prior run with active/completed single-node jobs suppresses duplicate single-node jobs.
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {"name": "Model Sanity (single-m890)", "conclusion": None},
                            {
                                "name": "Model Sanity (multi-m890, 2x8)",
                                "conclusion": "skipped",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), multi_node)

            # 4) Overlapping earlier in-progress run (id 100 < 123) that passed pr-gate or plan
            #    before named single-node matrix jobs materialize also suppresses duplicate single-node jobs.
            runs_json.write_text(
                json.dumps(
                    {
                        "workflow_runs": [
                            {"id": 100, "status": "in_progress", "conclusion": None}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            for inflight_jobs in (
                [
                    {
                        "name": "pr-gate / approval",
                        "status": "completed",
                        "conclusion": "success",
                    },
                    {"name": "plan", "status": "in_progress", "conclusion": None},
                ],
                [
                    {"name": "plan", "status": "completed", "conclusion": "success"},
                    {"name": "ppu-build", "status": "in_progress", "conclusion": None},
                    {
                        "name": "evalscope-wheels",
                        "status": "in_progress",
                        "conclusion": None,
                    },
                ],
            ):
                jobs_json.write_text(
                    json.dumps({"jobs": inflight_jobs}), encoding="utf-8"
                )
                self.assertEqual(run_plan("run-ci-ppu-multinode", True), multi_node)

            # 5) Prior run that only has gang job (no single-node ownership) must NOT suppress single-node.
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "name": "Model Sanity (multi-m890, 2x8)",
                                "status": "in_progress",
                                "conclusion": None,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), all_tasks)

            # 6) Delegated sail_ci_cd runs prefix child job names with `sail-v101 / `.
            runs_json.write_text(
                json.dumps(
                    {
                        "workflow_runs": [
                            {"id": 100, "conclusion": None, "status": "in_progress"}
                        ]
                    }
                ),
                encoding="utf-8",
            )
            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "name": "sail-v101 / pr-gate / approval",
                                "status": "completed",
                                "conclusion": "success",
                            },
                            {
                                "name": "sail-v101 / plan",
                                "status": "completed",
                                "conclusion": "success",
                            },
                            {
                                "name": "sail-v101 / Model Sanity (single-m890)",
                                "status": "in_progress",
                                "conclusion": None,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), multi_node)

            jobs_json.write_text(
                json.dumps(
                    {
                        "jobs": [
                            {
                                "name": "sail-v101 / pr-gate / approval",
                                "status": "completed",
                                "conclusion": "success",
                            },
                            {
                                "name": "sail-v101 / plan",
                                "status": "in_progress",
                                "conclusion": None,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(run_plan("run-ci-ppu-multinode", True), multi_node)

            # 7a) Planner deduplicates active (queued) and succeeded gang jobs, but retries
            #     failed or timed-out gang jobs instead of emitting deduped_noop=true.
            for (
                run_status,
                run_conclusion,
                gang_status,
                gang_concl,
                exp_multi,
                exp_nightly,
                exp_noop,
            ) in (
                ("in_progress", None, "queued", None, Counter(), single_node, "true"),
                (
                    "completed",
                    "failure",
                    "completed",
                    "success",
                    Counter(),
                    single_node,
                    "true",
                ),
                (
                    "completed",
                    "failure",
                    "completed",
                    "failure",
                    multi_node,
                    all_tasks,
                    "false",
                ),
                (
                    "completed",
                    "failure",
                    "completed",
                    "timed_out",
                    multi_node,
                    all_tasks,
                    "false",
                ),
            ):
                with self.subTest(gang_status=gang_status, gang_concl=gang_concl):
                    runs_json.write_text(
                        json.dumps(
                            {
                                "workflow_runs": [
                                    {
                                        "id": 100,
                                        "status": run_status,
                                        "conclusion": run_conclusion,
                                    }
                                ]
                            }
                        ),
                        encoding="utf-8",
                    )
                    jobs_json.write_text(
                        json.dumps(
                            {
                                "jobs": [
                                    {
                                        "name": "sail-v101 / Model Sanity (single-m890)",
                                        "status": "completed",
                                        "conclusion": "success",
                                    },
                                    {
                                        "name": "sail-v101 / Model Sanity (multi-m890, 2x8)",
                                        "status": gang_status,
                                        "conclusion": gang_concl,
                                    },
                                ]
                            }
                        ),
                        encoding="utf-8",
                    )
                    self.assertEqual(run_plan("run-ci-ppu-multinode", True), exp_multi)
                    self.assertEqual(last_plan_outputs["deduped_noop"], exp_noop)
                    self.assertEqual(run_plan("run-ci-ppu-nightly", True), exp_nightly)
                    self.assertEqual(last_plan_outputs["deduped_noop"], "false")

            # 7b) End-to-end two-event replay with ppu_approval.cjs across both arrival orders
            #     and both label timings: each task is scheduled exactly once.
            if shutil.which("node"):
                gate_js = """
const fs = require('node:fs');
const path = require('node:path');
const [root, rawCfg] = process.argv.slice(1);
const cfg = JSON.parse(rawCfg);
const fpath = path.join(root, 'scripts/ci/ppu/test_ppu_approval.cjs');
const req = require('node:module').createRequire(fpath);
const fixture = new Function(
  'require', '__dirname',
  fs.readFileSync(fpath, 'utf8').split(/^test\\(/m)[0] + '\\nreturn fixture;'
)(req, path.dirname(fpath));
const f = fixture('run-ci-ppu-nightly');
f.pr.head.sha = f.context.payload.pull_request.head.sha = f.change.after = cfg.head;
f.pr.base.ref = f.context.payload.pull_request.base.ref = 'sail/v1.0.1';
f.context.payload.action = 'labeled';
f.context.payload.label = {name: cfg.event};
f.context.payload.pull_request.labels = cfg.snapshot.map(name => ({name}));
f.pr.labels = cfg.live.map(name => ({name}));
f.timeline.splice(0, f.timeline.length, ...cfg.live.map((name, i) => ({
  event: 'labeled', label: {name}, actor: {login: 'maintainer'},
  created_at: `2026-11-20T10:0${i + 1}:00Z`,
})));
const policy = req('./ppu_approval.cjs');
(async () => {
  const res = {};
  for (const label of ['run-ci-ppu-nightly', 'run-ci-ppu-multinode']) {
    res[label] = await policy.resolve({...f, label, ref: cfg.head});
  }
  console.log(JSON.stringify(res));
})().catch(err => { console.error(err); process.exitCode = 1; });
"""

                def run_gate(event_label: str, snapshot: list[str], live: list[str]):
                    cfg = {
                        "head": sha,
                        "event": event_label,
                        "snapshot": snapshot,
                        "live": live,
                    }
                    out = subprocess.check_output(
                        ["node", "-e", gate_js, str(REPO_ROOT), json.dumps(cfg)],
                        text=True,
                    )
                    return json.loads(out)

                for first_lbl, second_lbl in (
                    ("run-ci-ppu-nightly", "run-ci-ppu-multinode"),
                    ("run-ci-ppu-multinode", "run-ci-ppu-nightly"),
                ):
                    for live_at_first in ([first_lbl], [first_lbl, second_lbl]):
                        with self.subTest(
                            order=(first_lbl, second_lbl), live=live_at_first
                        ):
                            runs_json.write_text(
                                '{"workflow_runs":[]}\n', encoding="utf-8"
                            )
                            jobs_json.write_text('{"jobs":[]}\n', encoding="utf-8")
                            g1 = run_gate(first_lbl, [first_lbl], live_at_first)
                            if (
                                first_lbl == "run-ci-ppu-nightly"
                                and g1["run-ci-ppu-nightly"]["approved"]
                            ):
                                c1 = run_plan(
                                    first_lbl, g1["run-ci-ppu-multinode"]["approved"]
                                )
                                prior_jobs = []
                                for key, model in c1.elements():
                                    suffix = (
                                        ", 2x8" if key == "multinode_models" else ""
                                    )
                                    prior_jobs.append(
                                        {
                                            "name": f"sail-v101 / Model Sanity ({model}{suffix})",
                                            "status": "queued",
                                            "conclusion": None,
                                        }
                                    )
                                runs_json.write_text(
                                    json.dumps(
                                        {
                                            "workflow_runs": [
                                                {
                                                    "id": 100,
                                                    "status": "in_progress",
                                                    "conclusion": None,
                                                }
                                            ]
                                        }
                                    ),
                                    encoding="utf-8",
                                )
                                jobs_json.write_text(
                                    json.dumps({"jobs": prior_jobs}), encoding="utf-8"
                                )
                            else:
                                self.assertFalse(g1["run-ci-ppu-nightly"]["approved"])
                                c1 = Counter()

                            g2 = run_gate(
                                second_lbl,
                                [first_lbl, second_lbl],
                                [first_lbl, second_lbl],
                            )
                            self.assertTrue(g2["run-ci-ppu-nightly"]["approved"])
                            self.assertTrue(g2["run-ci-ppu-multinode"]["approved"])
                            c2 = run_plan(
                                second_lbl, g2["run-ci-ppu-multinode"]["approved"]
                            )
                            self.assertEqual(c1 + c2, all_tasks)

    def test_recent_failures_ignores_passing_image_resolution_archive_and_catches_real_failures(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            store = root / "store"
            store.mkdir(mode=0o700)
            model = "glm-5.3"
            for run_id, worker, overall, phase, msg, has_prov in (
                (100, "fail", "failure", "cluster_worker", "CUDA out of memory", True),
                (101, "pass", "success", "cluster_worker", "normal", True),
                (102, "pass", "success", "image_resolution", "normal", True),
                (103, "pass", "failure", "cleanup", "Permission denied", True),
            ):
                src = root / f"src-{run_id}"
                (src / "results").mkdir(parents=True)
                (src / "ranks").mkdir(parents=True)
                (src / "launcher.log").write_text(msg + "\n", encoding="utf-8")
                (src / "recipe-phase.txt").write_text(phase + "\n", encoding="utf-8")
                (src / "results/summary.json").write_text(
                    json.dumps({"outcome": worker}), encoding="utf-8"
                )
                (src / "ranks/rank-1.status").write_text("0\n", encoding="utf-8")
                if has_prov:
                    (src / "provenance.json").write_text(
                        json.dumps(
                            {
                                "runtime_image": fast_result()["runtime_image"],
                                "recipe_tree_sha256": "a" * 64,
                            }
                        ),
                        encoding="utf-8",
                    )
                pub = root / f"pub-{run_id}.json"
                env = {
                    "PPU_CI_SOURCE_SHA": "a" * 40,
                    "TIER": "model_sanity",
                    "MODEL_KEY": model,
                    "GITHUB_RUN_ID": str(run_id),
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(store),
                    "PPU_CI_ARTIFACT_DIR": str(src),
                    "RUNNER_TEMP": str(root / "tmp"),
                    "GITHUB_WORKSPACE": str(root / "ws"),
                    "RECIPE_OUTCOME": overall,
                }
                with (
                    patch.dict(os.environ, env),
                    patch.object(sys, "argv", ["recipe_report", str(pub)]),
                ):
                    report_recipe()
                records = recent_failures(store, run_id + 1, model_filter=model)
                if run_id in (100, 101, 102):
                    # Passing run 102 at phase=image_resolution must NOT shadow run 100's OOM.
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["run_id"], 100)
                    self.assertIn("cuda_oom", records[0]["codes"])
                else:
                    self.assertEqual(len(records), 1)
                    self.assertEqual(records[0]["run_id"], 103)
                    self.assertIn("permission_denied", records[0]["codes"])

    def test_failure_reason_preserves_rank0_initiating_failure_over_propagated_peer_exit(
        self,
    ):
        import recipe_diagnostics
        import recipe_runner

        pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        fallback = pod_text[
            pod_text.index("write_barrier_fallback()") : pod_text.index(
                "# The runtime image"
            )
        ]

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            barrier = root / "ranks/barrier"
            rank1 = root / "ranks/rank-1"
            barrier.mkdir(parents=True)
            (rank1 / "results").mkdir(parents=True)
            (root / "recipe-phase.txt").write_text("cluster_worker\n", encoding="utf-8")
            # Rank 0 fails first at eval_environment and its pod trap records rank0.done=error.
            (root / "worker-phase.txt").write_text(
                "eval_environment\n", encoding="utf-8"
            )
            r0 = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "0",
                    "barrier_dir": str(barrier),
                    "ranks_dir": str(barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r0.returncode, 0, r0.stderr)

            # Rank 1 waiting for snapshot at model_cache_check observes rank 0's error and exits 1.
            with patch.object(recipe_runner, "RESULTS", rank1 / "results"):
                recipe_runner.phase("model_cache_check")
                with self.assertRaisesRegex(
                    RuntimeError, "rank 0 failed before publishing model snapshot"
                ):
                    recipe_runner._resolve_gang_snapshot(
                        "fixture/model",
                        None,
                        nnodes=2,
                        node_rank=1,
                        barrier_dir=barrier,
                        timeout_s=1,
                    )
            r1 = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "1",
                    "barrier_dir": str(barrier),
                    "ranks_dir": str(barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertFalse((barrier / "fail-rank-1.json").exists())
            self.assertEqual(
                recipe_diagnostics.failure_reason(root), "eval_environment"
            )

            # Reverse ordering: Rank 1 fails FIRST at multinode_network while Rank 0
            # is still progressing through eval_environment -> must attribute multinode_network
            # both before Rank 0 stops and after Rank 0 receives SIGTERM (143).
            rev_root = Path(raw_root) / "peer-first"
            rev_barrier = rev_root / "ranks/barrier"
            (rev_root / "ranks/rank-1").mkdir(parents=True)
            rev_barrier.mkdir(parents=True)
            (rev_root / "recipe-phase.txt").write_text(
                "cluster_worker\n", encoding="utf-8"
            )
            (rev_root / "worker-phase.txt").write_text(
                "eval_environment\n", encoding="utf-8"
            )
            (rev_root / "ranks/rank-1/worker-phase.txt").write_text(
                "multinode_network\n", encoding="utf-8"
            )
            r1_first = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "1"'],
                env={
                    **os.environ,
                    "node_rank": "1",
                    "barrier_dir": str(rev_barrier),
                    "ranks_dir": str(rev_barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r1_first.returncode, 0, r1_first.stderr)
            self.assertTrue((rev_barrier / "fail-rank-1.json").is_file())
            self.assertEqual(
                recipe_diagnostics.failure_reason(rev_root), "multinode_network"
            )
            r0_term = subprocess.run(
                ["bash", "-c", fallback + '\nwrite_barrier_fallback "143"'],
                env={
                    **os.environ,
                    "node_rank": "0",
                    "barrier_dir": str(rev_barrier),
                    "ranks_dir": str(rev_barrier.parent),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(r0_term.returncode, 0, r0_term.stderr)
            self.assertEqual(
                recipe_diagnostics.failure_reason(rev_root), "multinode_network"
            )

    def test_gid_selector_and_pod_filter_enforce_per_port_gid_eligibility(self):
        script = REPO_ROOT / "scripts/ci/ppu/recipe_multinode_gid_index.sh"
        pod_text = (REPO_ROOT / "scripts/ci/ppu/run_recipe_pod.sh").read_text(
            encoding="utf-8"
        )
        hca_block = pod_text[
            pod_text.index('if [[ -s "$hca_list_file"') : pod_text.index(
                "    GLOO_SOCKET_IFNAME="
            )
        ]
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root)
            sysfs = root / "sysfs"
            for dev, port, slot in ((0, 1, 3), (0, 2, 5), (1, 1, 3), (2, 1, 5)):
                pdir = sysfs / f"mlx5_bond_{dev}/ports/{port}"
                (pdir / "gids").mkdir(parents=True)
                (pdir / "gid_attrs/types").mkdir(parents=True)
                (pdir / "state").write_text("4: ACTIVE\n", encoding="utf-8")
                (pdir / f"gids/{slot}").write_text(
                    "fd03:0000:0000:0000:0000:0000:0000:0001\n", encoding="utf-8"
                )
                (pdir / f"gid_attrs/types/{slot}").write_text(
                    "RoCE v2\n", encoding="utf-8"
                )
            hca_out = root / "rails.txt"
            det = subprocess.run(
                ["bash", str(script), "--hca-list-file", str(hca_out)],
                env={**os.environ, "RECIPE_GID_SYSFS_ROOT": str(sysfs)},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(det.returncode, 0, det.stderr)
            self.assertEqual(det.stdout.strip(), "3")
            self.assertEqual(hca_out.read_text().strip(), "=mlx5_bond_0:1,mlx5_bond_1")

            def eval_filter(existing: str) -> subprocess.CompletedProcess:
                return subprocess.run(
                    [
                        "bash",
                        "-c",
                        "set -e\n" + hca_block + '\nprintf "%s" "$NCCL_IB_HCA"',
                    ],
                    env={
                        **os.environ,
                        "RECIPE_GID_SYSFS_ROOT": str(sysfs),
                        "NCCL_IB_GID_INDEX": "3",
                        "hca_list_file": str(hca_out),
                        "NCCL_IB_HCA": existing,
                        "PCCL_IB_HCA": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )

            no_ov = eval_filter("")
            self.assertEqual(no_ov.returncode, 0, no_ov.stderr)
            self.assertEqual(no_ov.stdout, "=mlx5_bond_0:1,mlx5_bond_1")

            p1 = eval_filter("=mlx5_bond_0:1")
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(p1.stdout, "=mlx5_bond_0:1")

            # Port 2 only exposes GID 5, not the selected GID 3 -> must fail closed!
            p2 = eval_filter("=mlx5_bond_0:2")
            self.assertNotEqual(p2.returncode, 0)

            # Excluding port 1 must NOT activate ineligible port 2 on mlx5_bond_0.
            neg_p1 = eval_filter("^=mlx5_bond_0:1")
            self.assertEqual(neg_p1.returncode, 0, neg_p1.stderr)
            self.assertEqual(neg_p1.stdout, "=mlx5_bond_1")

    @unittest.skipUnless(
        all(shutil.which(tool) for tool in ("jq", "sha256sum")),
        "runner tools are required",
    )
    def test_cleanup_state_persisted_before_stage_dir_and_retained_on_marker_write_failure(
        self,
    ):
        import signal
        import time

        cluster = (REPO_ROOT / "scripts/ci/ppu/run_recipe_cluster.sh").read_text(
            encoding="utf-8"
        )
        failsafe = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        # State rename MUST precede ready=true in --prepare.
        self.assertLess(
            cluster.index('mv -- "${cleanup_state}.tmp" "$cleanup_state"'),
            cluster.index("ready=true"),
        )

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            stages = root / "stage"
            runtemp = root / "runner"
            bins = root / "bin"
            for folder in (stages, runtemp, bins):
                folder.mkdir(parents=True)
            (bins / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (bins / "kubectl").chmod(0o700)

            state = runtemp / "ppu-cleanup-state.json"
            marker = runtemp / "ppu-cleanup-verified.json"
            probe = root / "entered"
            env = {
                **os.environ,
                "PATH": f"{bins}:{os.environ['PATH']}",
                "log_dir": str(root / "logs"),
                "stage_root": str(stages),
                "cleanup_state": str(state),
                "cleanup_verified_marker": str(marker),
                "INPUT_NAMESPACE": "ppu-sched",
                "INPUT_NNODES": "2",
                "GITHUB_RUN_ID": "99",
                "GITHUB_RUN_ATTEMPT": "1",
                "RUNNER_TEMP": str(runtemp),
                "GITHUB_WORKSPACE": str(root),
                "PROBE": str(probe),
            }

            # 1) Hard kill while jq is building state -> no state file written.
            state_snippet = cluster[
                cluster.index(
                    'mkdir -p -- "$(dirname -- "$cleanup_state")"'
                ) : cluster.index('mv -- "${cleanup_state}.tmp" "$cleanup_state"')
            ]
            (bins / "jq").write_text(
                '#!/usr/bin/env bash\ntouch "$PROBE"\nexec sleep 12\n'
            )
            (bins / "jq").chmod(0o700)
            proc = subprocess.Popen(
                ["bash", "-c", "set -euo pipefail\n" + state_snippet],
                env=env,
                start_new_session=True,
            )
            try:
                for _ in range(200):
                    if probe.exists():
                        break
                    time.sleep(0.01)
                self.assertTrue(probe.exists())
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            self.assertFalse(state.exists())
            (bins / "jq").unlink()
            Path(str(state) + ".tmp").unlink(missing_ok=True)

            # 2) Interrupt before cluster step (empty job_name) -> failsafe cleans empty log_dir & exits 0.
            empty_log_dir = root / "logs"
            (empty_log_dir / "_setup").mkdir(parents=True)
            state.write_text(
                json.dumps(
                    {
                        "job_name": "",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "log_dir": str(empty_log_dir),
                        "stage_root": str(stages),
                    }
                ),
                encoding="utf-8",
            )
            clean1 = subprocess.run(
                ["bash", str(failsafe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(clean1.returncode, 0, clean1.stdout + clean1.stderr)
            self.assertTrue(json.loads(clean1.stdout)["cleanup_verified"])
            self.assertFalse(empty_log_dir.exists())
            marker.unlink()

            # 3) Simulated marker rename failure in --finalize retains cleanup_state and sets rc=1.
            state.write_text(
                json.dumps(
                    {
                        "job_name": "sglang-recipe-deadbeef01234567",
                        "namespace": "ppu-sched",
                        "nnodes": 2,
                        "source_stage_dir": str(
                            stages
                            / "sglang-recipe-deadbeef01234567.01234567/source.tar.gz"
                        ),
                    }
                ),
                encoding="utf-8",
            )
            verify_fn = cluster[
                cluster.index("write_cleanup_verified_marker()") : cluster.index(
                    "patch_candidate_cleanup_failure()"
                )
            ]
            finalize_fn = cluster[
                cluster.index("finalize_local_cleanup()") : cluster.index(
                    "record_runtime_image()"
                )
            ]
            (bins / "mv").write_text("#!/usr/bin/env bash\nexit 1\n")
            (bins / "mv").chmod(0o700)
            trap_res = subprocess.run(
                [
                    "bash",
                    "-c",
                    "set +e\n"
                    + verify_fn
                    + "\n"
                    + finalize_fn
                    + "\nfinalize_local_cleanup orchestrator_trap; rc=$?"
                    + '\nprintf "%s" "$rc"',
                ],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            (bins / "mv").unlink()
            self.assertEqual(trap_res.returncode, 0, trap_res.stderr)
            self.assertEqual(trap_res.stdout, "1")
            self.assertTrue(state.is_file())
            self.assertFalse(marker.exists())

            # Subsequent failsafe recovers cleanly from the retained state.
            clean2 = subprocess.run(
                ["bash", str(failsafe)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(clean2.returncode, 0, clean2.stdout + clean2.stderr)
            self.assertTrue(json.loads(clean2.stdout)["cleanup_verified"])
            self.assertFalse(state.exists())
            self.assertTrue(marker.is_file())

    def test_ppu_ci_shell_scripts_pass_bash_syntax_check(self):
        scripts = sorted((REPO_ROOT / "scripts/ci/ppu").glob("*.sh"))
        self.assertIn("run_recipe_pod.sh", [script.name for script in scripts])
        for script in scripts:
            res = subprocess.run(
                ["bash", "-n", str(script)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                res.returncode,
                0,
                f"{script.name}: {res.stdout}{res.stderr}",
            )

    def test_multinode_allocation_checks_match_in_launcher_and_pod(self):
        for script in ("run_recipe_cluster.sh", "run_recipe_pod.sh"):
            source = (REPO_ROOT / "scripts/ci/ppu" / script).read_text(encoding="utf-8")
            guard = re.search(
                r'case "[^"\n]*PPU_CI_BOARD[^"\n]*RECIPE_PPU_COUNT[^"\n]*" in\n.*?esac',
                source,
                re.DOTALL,
            )
            self.assertIsNotNone(guard, script)
            for board, width, tier, nodes, ok in (
                ("ZW-M890P", 8, "model_sanity", 2, True),
                ("ZW-M890P", 8, "e2e_perf", 3, True),
                ("ZW-M890P", 8, "e2e_perf", 4, True),
                ("OAM-810E", 16, "model_sanity", 2, True),
                ("OAM-810E", 8, "model_sanity", 2, False),
                ("OAM-810E", 16, "model_sanity", 4, False),
                ("OAM-810E", 16, "fast_sanity", 2, False),
                ("OAM-810E", 16, "e2e_perf", 4, False),
                ("ZW-M890P", 16, "model_sanity", 2, False),
            ):
                with self.subTest(
                    script=script, board=board, width=width, tier=tier, nodes=nodes
                ):
                    result = subprocess.run(
                        ["bash", "-eu", "-c", guard.group()],
                        env=dict(
                            os.environ,
                            PPU_CI_BOARD=board,
                            RECIPE_PPU_COUNT=str(width),
                            TIER=tier,
                            mode=tier,
                            RECIPE_NNODES=str(nodes),
                            nnodes=str(nodes),
                        ),
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 0 if ok else 2)

    @unittest.skipUnless(shutil.which("jq"), "jq is required")
    def test_hardware_filter_selector_plan_and_finish_isolation(self):
        import yaml

        # Both the selector CLI and the workflow locate policies via __file__.
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        workspace = Path(temp.name)
        shutil.copytree(FIXTURE_ROOT / "test/ppu", workspace / "test/ppu")
        shutil.copytree(
            REPO_ROOT / "scripts/ci/ppu",
            workspace / "scripts/ci/ppu",
            ignore=shutil.ignore_patterns("fixtures", "test_*.py", "__pycache__"),
        )

        # 1) recipe_select CLI --hardware positive & negative contracts
        def run_select(*extra_args: str) -> dict:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(workspace / "scripts/ci/ppu/recipe_select.py"),
                    *extra_args,
                ],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return json.loads(proc.stdout)

        all_items = run_select("model_sanity")["include"]
        m890_items = run_select("model_sanity", "--hardware", "zhenwu_m890")["include"]
        e810_items = run_select("model_sanity", "--hardware", "zhenwu_810e")["include"]
        self.assertEqual(
            run_select("model_sanity", "--hardware", "all")["include"], all_items
        )
        self.assertTrue(m890_items)
        self.assertTrue(e810_items)
        self.assertTrue(all(item.get("board") != "OAM-810E" for item in m890_items))
        self.assertTrue(all(item.get("board") == "OAM-810E" for item in e810_items))
        self.assertIn("fixture-multinode", [item["model"] for item in m890_items])
        self.assertCountEqual(m890_items + e810_items, all_items)
        self.assertEqual(
            run_select(
                "model_sanity",
                "--model-filter",
                "fixture-multinode",
                "--hardware",
                "zhenwu_m890",
            )["include"],
            [{"model": "fixture-multinode", "ppu_count": 8, "nnodes": 2}],
        )
        with self.assertRaisesRegex(ValueError, "unsupported hardware filter"):
            select("model_sanity", "", hardware="invalid")
        with self.assertRaisesRegex(ValueError, "targets hardware 'zhenwu_m890'"):
            select("model_sanity", "fixture-multinode", hardware="zhenwu_810e")

        # 2) Workflow plan step: invalid hardware_filter fails closed, valid filters split matrices,
        #    and blank hardware_filter omits --hardware for un-rebased PR compatibility.
        wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        plan_step = next(
            s["run"] for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "plan"
        )
        finish_step = next(
            s["run"]
            for s in wf["jobs"]["recipe-sanity-finish"]["steps"]
            if s.get("id") == "summary"
        )
        git_dir, sha = subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir", "HEAD"], cwd=REPO_ROOT, text=True
        ).splitlines()

        def exec_plan(
            hw_filter: str,
            *,
            event_name: str = "workflow_dispatch",
            tier: str = "model_sanity",
            model_filter: str = "",
            pr_head: str = "",
            wheel_id: str = "",
            workflow_ref: str = "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/test",
        ) -> tuple[subprocess.CompletedProcess, dict]:
            with tempfile.TemporaryDirectory() as raw_root:
                out = Path(raw_root) / "out"
                out.write_text("", encoding="utf-8")
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TIER": tier,
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": model_filter,
                    "HARDWARE_FILTER": hw_filter,
                    "IMAGE_TAG": "v1.0.0-test",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": sha,
                    "PR_HEAD": pr_head,
                    "PR_NUMBER": "",
                    "EVENT_NAME": event_name,
                    "WORKFLOW_REF": workflow_ref,
                    "EVENT_ACTION": "",
                    "TRIGGER_LABEL": "",
                    "MULTINODE_APPROVED": "true",
                    "MULTINODE_APPROVED_SHA": sha,
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": wheel_id,
                    "GITHUB_RUN_ID": "123",
                    "GIT_DIR": git_dir,
                    "GITHUB_SHA": sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(
                    ["bash", "-c", plan_step],
                    cwd=workspace,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                parsed = (
                    dict(line.split("=", 1) for line in out.read_text().splitlines())
                    if out.read_text().strip()
                    else {}
                )
                return proc, parsed

        bad_proc, _ = exec_plan("810e")
        self.assertNotEqual(bad_proc.returncode, 0)
        self.assertIn("require hardware_filter", bad_proc.stderr)

        for hardware, expected_boards in (
            ("", ["ZW-M890P", "OAM-810E"]),
            ("zhenwu_m890", ["ZW-M890P"]),
            ("zhenwu_810e", ["OAM-810E"]),
        ):
            with self.subTest(unit_test_hardware=hardware):
                proc, output = exec_plan(hardware, tier="unit_test")
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                unit_jobs = json.loads(output["all_models"])["include"]
                self.assertEqual(output["ppu_unit_shard_count"], "4")
                prefixes = {"ZW-M890P": "ppu-unit", "OAM-810E": "ppu-unit-810e"}
                self.assertCountEqual(
                    [
                        (job["board"], job["model"], job["ppu_count"])
                        for job in unit_jobs
                    ],
                    [
                        (board, f"{prefixes[board]}-{shard}", 1)
                        for board in expected_boards
                        for shard in range(4)
                    ],
                )

        # Nightly dispatches reject "all" and invalid pools; blank defaults to zhenwu_m890.
        nightly_refs = (
            "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/test",
            "t-head/sglang-for-sail/.github/workflows/nightly-dispatch-ppu.yml@refs/heads/sail_ci_cd",
        )
        for bad_hw in ("all", "810e"):
            for ev in ("workflow_dispatch", "schedule"):
                for mf in ("", " , ", e810_items[0]["model"]):
                    for wref in nightly_refs:
                        with self.subTest(bad_hw=bad_hw, ev=ev, mf=mf, wref=wref):
                            bad_nightly, _ = exec_plan(
                                bad_hw,
                                event_name=ev,
                                model_filter=mf,
                                workflow_ref=wref,
                            )
                            self.assertNotEqual(bad_nightly.returncode, 0)
                            self.assertIn("require hardware_filter", bad_nightly.stderr)

        e810_proc, e810_out = exec_plan("zhenwu_810e")
        self.assertEqual(e810_proc.returncode, 0, e810_proc.stdout + e810_proc.stderr)
        self.assertEqual(e810_out["hardware"], "zhenwu_810e")
        self.assertEqual(e810_out["has_single_node"], "false")
        self.assertEqual(e810_out["has_810e"], "true")
        self.assertEqual(e810_out["has_multi_node"], "false")
        self.assertEqual(json.loads(e810_out["models"])["include"], [])
        self.assertEqual(
            json.loads(e810_out["models_810e"])["include"],
            json.loads(e810_out["all_models"])["include"],
        )

        m890_proc, m890_out = exec_plan("zhenwu_m890")
        self.assertEqual(m890_proc.returncode, 0, m890_proc.stdout + m890_proc.stderr)
        self.assertEqual(m890_out["hardware"], "zhenwu_m890")
        self.assertEqual(m890_out["has_single_node"], "true")
        self.assertEqual(m890_out["has_810e"], "false")
        self.assertEqual(m890_out["has_multi_node"], "true")
        self.assertEqual(json.loads(m890_out["models_810e"])["include"], [])

        # Blank hardware_filter on Nightly defaults to zhenwu_m890 (matches concurrency group)
        # and rejects an 810E-only model_filter rather than crossing pools.
        for ev in ("workflow_dispatch", "schedule"):
            for wref in nightly_refs:
                with self.subTest(ev=ev, wref=wref):
                    blank_proc, blank_out = exec_plan(
                        "", event_name=ev, workflow_ref=wref
                    )
                    self.assertEqual(
                        blank_proc.returncode,
                        0,
                        blank_proc.stdout + blank_proc.stderr,
                    )
                    self.assertEqual(blank_out["hardware"], "zhenwu_m890")
                    self.assertEqual(blank_out["has_810e"], "false")
                    self.assertEqual(blank_out["all_models"], m890_out["all_models"])
        cross_pool_proc, _ = exec_plan(
            "",
            event_name="workflow_dispatch",
            model_filter=e810_items[0]["model"],
        )
        self.assertNotEqual(cross_pool_proc.returncode, 0)

        # pr-test-ppu.yml workflow_dispatch and PR runs (with numeric wheel_id) keep both pools.
        pr_disp_proc, pr_disp_out = exec_plan(
            "",
            event_name="workflow_dispatch",
            workflow_ref="t-head/sglang-for-sail/.github/workflows/pr-test-ppu.yml@refs/heads/test",
        )
        self.assertEqual(
            pr_disp_proc.returncode, 0, pr_disp_proc.stdout + pr_disp_proc.stderr
        )
        self.assertEqual(pr_disp_out["hardware"], "")
        self.assertEqual(pr_disp_out["has_single_node"], "true")
        self.assertEqual(pr_disp_out["has_810e"], "true")

        pr_proc, pr_out = exec_plan(
            "", event_name="pull_request_target", pr_head=sha, wheel_id="111"
        )
        self.assertEqual(pr_proc.returncode, 0, pr_proc.stdout + pr_proc.stderr)
        self.assertEqual(pr_out["artifact"], "111")
        self.assertEqual(pr_out["skip_wheel_install"], "false")
        self.assertEqual(pr_out["hardware"], "")
        self.assertEqual(pr_out["has_single_node"], "true")
        self.assertEqual(pr_out["has_810e"], "true")
        self.assertEqual(pr_out["has_multi_node"], "true")
        for event_name, pr_head in (
            ("pull_request_target", sha),
            ("workflow_dispatch", ""),
        ):
            with self.subTest(light_perf_event=event_name):
                proc, output = exec_plan(
                    "",
                    event_name=event_name,
                    tier="light_perf",
                    pr_head=pr_head,
                    wheel_id="111",
                    workflow_ref="t-head/sglang-for-sail/.github/workflows/pr-test-ppu.yml@refs/heads/test",
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                self.assertEqual(output["artifact"], "111")
                self.assertEqual(output["run_id"], "123")
                self.assertEqual(output["skip_wheel_install"], "false")
                self.assertEqual(output["has_single_node"], "true")
                self.assertEqual(output["has_810e"], "true")
                self.assertEqual(json.loads(output["all_models"]), select("light_perf"))
        m890_models = {
            m["model"] for m in json.loads(m890_out["all_models"])["include"]
        }
        e810_models = {
            m["model"] for m in json.loads(e810_out["all_models"])["include"]
        }
        self.assertTrue(m890_models)
        self.assertTrue(e810_models)
        self.assertTrue(m890_models.isdisjoint(e810_models))

        # Legacy un-rebased PR compat: blank hardware_filter must NOT pass --hardware.
        with tempfile.TemporaryDirectory() as raw_root:
            ws = Path(raw_root) / "ws"
            (ws / "scripts/ci/ppu").mkdir(parents=True)
            (ws / "scripts/ci/ppu/recipe_image.py").write_text(
                (REPO_ROOT / "scripts/ci/ppu/recipe_image.py").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
            (ws / "scripts/ci/ppu/recipe_select.py").write_text(
                "import sys\n"
                "assert '--hardware' not in sys.argv, f'unexpected --hardware: {sys.argv}'\n"
                'print(\'{"include":[{"model":"glm-5.3","ppu_count":8}]}\')\n',
                encoding="utf-8",
            )
            subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
            subprocess.run(
                ["git", "config", "user.email", "ci@example.com"], cwd=ws, check=True
            )
            subprocess.run(["git", "config", "user.name", "CI"], cwd=ws, check=True)
            subprocess.run(["git", "add", "."], cwd=ws, check=True)
            subprocess.run(
                ["git", "commit", "--no-gpg-sign", "-q", "-m", "stub"],
                cwd=ws,
                check=True,
            )
            stub_sha = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ws, text=True
            ).strip()
            out = Path(raw_root) / "out"
            out.write_text("", encoding="utf-8")
            proc = subprocess.run(
                ["bash", "-c", plan_step],
                cwd=ws,
                env={
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TIER": "fast_sanity",
                    "INPUT_REF": "",
                    "INPUT_TARGET_REF": "",
                    "MODEL_FILTER": "",
                    "HARDWARE_FILTER": "",
                    "IMAGE_TAG": "",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": stub_sha,
                    "PR_HEAD": "",
                    "PR_NUMBER": "",
                    "EVENT_NAME": "workflow_dispatch",
                    "EVENT_ACTION": "",
                    "TRIGGER_LABEL": "",
                    "MULTINODE_APPROVED": "false",
                    "MULTINODE_APPROVED_SHA": "",
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": "111",
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": stub_sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                },
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

        # 3) recipe-sanity-finish truth table across M890P, 810E, and multi-node lanes
        for s_res, e_res, m_res, h_s, h_e, h_m, exp in (
            ("success", "skipped", "skipped", "true", "false", "false", "success"),
            ("skipped", "success", "skipped", "false", "true", "false", "success"),
            ("success", "success", "success", "true", "true", "true", "success"),
            ("success", "failure", "skipped", "true", "true", "false", "failure"),
            ("success", "cancelled", "skipped", "true", "true", "false", "cancelled"),
            ("skipped", "skipped", "skipped", "false", "false", "false", "failure"),
        ):
            with (
                self.subTest(s=s_res, e=e_res, m=m_res),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                out = Path(raw_root) / "out"
                out.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    ["bash", "-c", finish_step],
                    env={
                        **os.environ,
                        "SINGLE_RESULT": s_res,
                        "E810_RESULT": e_res,
                        "MULTI_RESULT": m_res,
                        "HAS_SINGLE": h_s,
                        "HAS_810E": h_e,
                        "HAS_MULTI": h_m,
                        "GITHUB_OUTPUT": str(out),
                    },
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(proc.returncode, 0 if exp == "success" else 1)
                self.assertIn(f"result={exp}", out.read_text(encoding="utf-8"))

    def test_recipe_container_uses_local_hf_home_and_cleans_up(self):
        container_script = REPO_ROOT / "scripts/ci/ppu/recipe_container.sh"
        for should_fail in (False, True):
            with (
                self.subTest(should_fail=should_fail),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                root = Path(raw_root)
                source = root / "source"
                scripts = source / "scripts/ci/ppu"
                scripts.mkdir(parents=True)
                shutil.copy2(container_script, scripts / "recipe_container.sh")
                (scripts / "check_dependencies.py").write_text(
                    "import pathlib, sys\n"
                    "if sys.argv[1] == 'snapshot':\n"
                    "    pathlib.Path(sys.argv[2]).write_text('{}', encoding='utf-8')\n",
                    encoding="utf-8",
                )
                (scripts / "ppu_recipe.py").write_text(
                    "import json, os, pathlib, sys\n"
                    "hf_home = pathlib.Path(os.environ['HF_HOME'])\n"
                    "hf_home.mkdir(parents=True, exist_ok=True)\n"
                    "(hf_home / 'marker.txt').write_text('ok', encoding='utf-8')\n"
                    "record = {\n"
                    "    'HF_HOME': os.environ.get('HF_HOME'),\n"
                    "    'HF_MODULES_CACHE': os.environ.get('HF_MODULES_CACHE'),\n"
                    "    'HF_HUB_CACHE': os.environ.get('HF_HUB_CACHE'),\n"
                    "    'HUGGINGFACE_HUB_CACHE': os.environ.get('HUGGINGFACE_HUB_CACHE'),\n"
                    "}\n"
                    "pathlib.Path(os.environ['PPU_CI_ARTIFACT_DIR'], 'hf-env.json').write_text(\n"
                    "    json.dumps(record), encoding='utf-8'\n"
                    ")\n"
                    "if os.environ.get('TEST_FAIL_VALIDATE') == '1':\n"
                    "    raise SystemExit(7)\n",
                    encoding="utf-8",
                )
                artifacts = root / "artifacts"
                artifacts.mkdir()
                jit = root / "jit"
                jit.mkdir()
                tmpdir = root / "local-tmp"
                tmpdir.mkdir()
                hf_cache_root = root / "shared-hf-cache"
                (hf_cache_root / "hub").mkdir(parents=True)
                env = {
                    **os.environ,
                    "PATH": os.pathsep.join(
                        (str(Path(sys.executable).parent), os.environ["PATH"])
                    ),
                    "TMPDIR": str(tmpdir),
                    "PPU_CI_ARTIFACT_DIR": str(artifacts),
                    "PPU_CI_RECIPE_SOURCE_DIR": str(source),
                    "PPU_CI_RECIPE_JIT_DIR": str(jit),
                    "PPU_CI_HF_CACHE_ROOT": str(hf_cache_root),
                    "PPU_CI_SKIP_WHEEL_INSTALL": "true",
                    "TEST_FAIL_VALIDATE": "1" if should_fail else "0",
                }
                proc = subprocess.run(
                    ["bash", str(scripts / "recipe_container.sh"), "validate"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(
                    proc.returncode,
                    7 if should_fail else 0,
                    proc.stdout + proc.stderr,
                )
                recorded = json.loads(
                    (artifacts / "hf-env.json").read_text(encoding="utf-8")
                )
                hf_home = Path(recorded["HF_HOME"])
                self.assertEqual(hf_home.parent.resolve(), tmpdir.resolve())
                self.assertEqual(
                    Path(recorded["HF_MODULES_CACHE"]), hf_home / "modules"
                )
                self.assertEqual(recorded["HF_HUB_CACHE"], str(hf_cache_root / "hub"))
                self.assertEqual(
                    recorded["HUGGINGFACE_HUB_CACHE"], str(hf_cache_root / "hub")
                )
                self.assertFalse((artifacts / "hf-cache").exists())
                self.assertFalse(hf_home.exists())


class ClusterRunR1RegressionTest(unittest.TestCase):
    def _setup_cluster_test_env(self, root: Path, staging: Path):
        ws = root / "ws"
        ws.mkdir(parents=True)
        shutil.copytree(FIXTURE_ROOT / "test/ppu", ws / "test/ppu")
        (ws / "scripts/ci/ppu").mkdir(parents=True)
        for fn in (REPO_ROOT / "scripts/ci/ppu").glob("*"):
            if fn.is_file():
                shutil.copy2(fn, ws / "scripts/ci/ppu" / fn.name)
        infra = ws / ".ppu-infra/cluster-run/scripts"
        infra.mkdir(parents=True)
        (infra / "stage-source.sh").write_text(
            f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
            encoding="utf-8",
        )
        subprocess.run(["git", "init", "-q"], cwd=ws, check=True)
        subprocess.run(
            ["git", "config", "user.email", "ci@example.com"], cwd=ws, check=True
        )
        subprocess.run(["git", "config", "user.name", "CI"], cwd=ws, check=True)
        subprocess.run(["git", "add", "test", "scripts"], cwd=ws, check=True)
        subprocess.run(["git", "commit", "-q", "-m", "base"], cwd=ws, check=True)
        source_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ws, text=True
        ).strip()
        fake_bin = root / "bin"
        fake_bin.mkdir()
        (fake_bin / "git").write_text(
            "#!/usr/bin/env bash\n"
            f'if [[ "$1" == "-C" && "$3" == "rev-parse" ]]; then echo {CI_INFRA_PIN}; exit 0; fi\n'
            'exec /usr/bin/git "$@"\n',
            encoding="utf-8",
        )
        (fake_bin / "git").chmod(0o755)
        retained = root / "retained"
        retained.mkdir(mode=0o700)
        scratch = root / "scratch"
        scratch.mkdir(mode=0o700)
        runner_temp = root / "runner-temp"
        runner_temp.mkdir()
        summary = root / "summary.md"
        gh_out = root / "gha-output"
        run_id = str(9900000 + (os.getpid() % 100000))
        digest_ok = "sha256:" + "a" * 64
        env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TIER": "fast_sanity",
            "MODEL_KEY": "glm-5.3",
            "RECIPE_PPU_COUNT": "8",
            "RECIPE_NNODES": "1",
            "PPU_CI_BOARD": "ZW-M890P",
            "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "false",
            "PPU_CI_SKIP_WHEEL_INSTALL": "true",
            "PPU_CI_RUNTIME_IMAGE_DIGEST": digest_ok,
            "PPU_CI_K8S_RUNTIME_DIGEST": f"registry.internal/team/sglang@{digest_ok}",
            "PPU_CI_RECIPE_IMAGE_REPO": "registry.internal/team/sglang",
            "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "registry.internal/team/",
            "PPU_PUBLIC_SUMMARY": str(summary),
            "GITHUB_OUTPUT": str(gh_out),
            "GITHUB_WORKSPACE": str(ws),
            "RUNNER_TEMP": str(runner_temp),
            "GITHUB_RUN_ID": run_id,
            "GITHUB_RUN_ATTEMPT": "1",
            "PPU_CI_K8S_CONFIG_SHA256": "",
            "PPU_CI_K8S_LOADED_CONFIG_SHA256": "",
            "PPU_CI_PRIVATE_RESULTS_ROOT": str(retained),
            "PPU_CI_K8S_PRIVATE_WORKER_ROOT": str(retained),
            "PPU_CI_K8S_HOST_SCRATCH_ROOT": str(root / "scratch"),
            "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
            "PPU_CI_SOURCE_SHA": source_sha,
            "PPU_CI_JIT_ROOT": str(root / "jit"),
            "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
        }
        return ws, runner_temp, fake_bin, gh_out, env, run_id

    def _assert_worker_artifact_mount(self, env, raw_dir):
        outputs = _parse_github_output(Path(env["GITHUB_OUTPUT"]))
        worker_env = _parse_extra_env(outputs["extra_env"])
        worker_dir = Path(env["PPU_CI_K8S_PRIVATE_WORKER_ROOT"]) / raw_dir.name
        self.assertEqual(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"], str(worker_dir))
        expected = [f"{raw_dir}:{worker_dir}:rw"]
        if env["TIER"] != "legacy":
            expected.append(f"{env['PPU_CI_JIT_ROOT']}:/recipe-jit")
        self.assertCountEqual(outputs["host_volumes"].split(","), expected)

    def test_unpinned_maintenance_uses_only_pod_local_jit(self):
        for default in ("", "registry.internal/team/sglang:latest"):
            with self.subTest(default=default), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                staging = root / "staging"
                staging.mkdir()
                ws, _, _, output, env, _ = self._setup_cluster_test_env(root, staging)
                scripts = ws / "scripts/ci/ppu"
                (scripts / "recipe_bundle.py").write_text('print("a"*64)\n')
                (scripts / "deepgemm").mkdir()
                (scripts / "deepgemm/runner.sh").write_text("exit 99\n")
                env.update(
                    GITHUB_EVENT_NAME="workflow_dispatch",
                    PPU_CI_OPERATOR_CACHE_ROOT=str(root / "unmounted"),
                    PPU_CI_DEEPGEMM_PODS="true",
                    PPU_CI_K8S_RUNTIME_DIGEST=default,
                )
                # An explicit test digest must not qualify the maintenance image.
                result = subprocess.run(
                    ["bash", str(scripts / "run_recipe_cluster.sh"), "--prepare"],
                    cwd=ws,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("Pod-local JIT only", result.stdout)
                fields = _parse_github_output(output)
                self.assertEqual(fields["ready"], "true")
                self.assertIn(env["PPU_CI_RUNTIME_IMAGE_DIGEST"], fields["image"])
                self.assertIn("mkdir -p /recipe-jit && ", fields["command"])
                worker = _parse_extra_env(fields["extra_env"])
                self.assertNotIn("PPU_CI_DEEPGEMM_SEED_MODE", worker)
                (evidence,) = fields["host_volumes"].split(",")
                self.assertTrue(
                    evidence.endswith(
                        ":" + worker["PPU_CI_WORKER_ARTIFACT_DIR"] + ":rw"
                    )
                )
                self.assertFalse((ws / ".ppu-deepgemm-seed").exists())
                self.assertFalse((ws / ".ppu-deepgemm-runtime").exists())

    def test_snapshot_backend_mounts_worker_scratch_without_a_runner_mount(self):
        source = os.environ.get("PPU_CI_TEST_DEEPGEMM_COMPONENT")
        if not source or not (Path(source) / "snapshot_pod.py").is_file():
            self.skipTest("Snapshot Pod component checkout is unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            staging = root / "staging"
            staging.mkdir()
            ws, _, _, output, env, run_id = self._setup_cluster_test_env(root, staging)
            scripts = ws / "scripts/ci/ppu"
            shutil.copytree(source, scripts / "deepgemm")
            (scripts / "recipe_bundle.py").write_text('print("a"*64)\n')
            cache_root = root / "unmounted"
            env.update(
                GITHUB_EVENT_NAME="workflow_dispatch",
                PPU_CI_OPERATOR_CACHE_ROOT=str(cache_root),
                PPU_CI_OPERATOR_CACHES="deepgemm,rtc,triton,flashinfer,tilelang",
                PPU_CI_DEEPGEMM_PODS="true",
                PPU_CI_DEEPGEMM_PROTECTED_SHA=env["PPU_CI_SOURCE_SHA"],
            )
            result = subprocess.run(
                ["bash", str(scripts / "run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            fields = _parse_github_output(output)
            worker = _parse_extra_env(fields["extra_env"])
            self.assertEqual(worker["PPU_CI_DEEPGEMM_SEED_MODE"], "shared_update")
            invocation = fields["cache_invocation"]
            self.assertRegex(invocation, r"^[0-9a-f]{32}$")
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/INVOCATION").read_text().strip(), invocation
            )
            context = Path(env["RUNNER_TEMP"]) / "ppu-cluster-context.json"
            self.assertEqual(
                json.loads(context.read_text())["cache_invocation"], invocation
            )
            *scratch, evidence = fields["host_volumes"].split(",")
            names = env["PPU_CI_OPERATOR_CACHES"].split(",")
            # The shared component can also bind a child of this case's
            # FlashInfer workspace at the offline compiler's original path.
            # Neither layout may expose any extra host directory to the worker.
            case = f"{run_id}-1/fast_sanity/ZW-M890P/glm-5.3"
            expected = [
                f"{cache_root}/{name}/.ci-runs/{case}:/recipe-jit/{name}:rw"
                for name in names
            ]
            if len(scratch) == len(names) + 1:
                expected.append(
                    f"{cache_root}/flashinfer/.ci-runs/{case}/offline:/tmp/axmerged:rw"
                )
            self.assertCountEqual(scratch, expected)
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/POD").read_text().strip(), "operator-mounts"
            )
            self.assertTrue(
                evidence.endswith(":" + worker["PPU_CI_WORKER_ARTIFACT_DIR"] + ":rw")
            )
            self.assertFalse(cache_root.exists())
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/OPERATORS").read_text().strip(),
                "deepgemm,rtc,triton,flashinfer,tilelang",
            )
            self.assertEqual(
                (ws / ".ppu-deepgemm-seed/ROOT").read_text().strip(), str(cache_root)
            )
            self.assertTrue((ws / ".ppu-deepgemm-runtime/operator_cache.py").is_file())
            self.assertFalse(
                (ws / ".ppu-deepgemm-runtime/publish_operator_snapshot.py").exists()
            )
            self.assertTrue((ws / ".ppu-deepgemm-runtime/native_cache.py").is_file())
            for name in names:
                self.assertNotIn(str(cache_root / name / "v1"), fields["host_volumes"])

    def test_deepgemm_branch_fallback_and_cross_trigger_reuse(self):
        source = os.environ.get("PPU_CI_TEST_DEEPGEMM_COMPONENT")
        if not source or not (Path(source) / "runner.sh").is_file():
            self.skipTest("DeepGEMM component checkout is unavailable")
        component = Path(source)
        sys.path.insert(0, str(component))
        self.addCleanup(sys.path.remove, str(component))
        from recipe_deepgemm_cache import keys, snapshot
        from recipe_deepgemm_dispatch import branch_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            scratch = root / "scratch"
            scratch.mkdir(mode=0o700)
            seeds = scratch / ".deepgemm-seeds-v2"
            case = Path("a" * 64) / "ZW-M890P/8/glm-5.3"
            release = "release/cache-test-a"
            other_release = "release/cache-test-b"
            formal = seeds / "protected/branches"
            shared = branch_dir(formal, "refs/heads/" + release) / case
            other_shared = branch_dir(formal, "refs/heads/" + other_release) / case
            legacy = seeds / "protected" / case
            legacy.mkdir(parents=True)
            (legacy / "CURRENT").write_text("kernel.legacy\n")
            topic = "topic/fix"
            target = branch_dir(seeds / "dispatch", "refs/heads/" + topic) / case
            sequence = itertools.count(1)

            def run(
                event,
                mode,
                restored,
                used,
                *,
                branch=topic,
                base_branch=release,
                target_branch=None,
                valid=True,
                fork=False,
                protected=False,
                stale=False,
                mismatched=False,
            ):
                job = root / str(next(sequence))
                staging = job / "staging"
                staging.mkdir(mode=0o700, parents=True)
                ws, _, tools, _, env, run_id = self._setup_cluster_test_env(
                    job, staging
                )
                env.pop("PPU_CI_OPERATOR_CACHE_ROOT", None)
                scripts = job / "trusted/scripts/ci/ppu"
                shutil.copytree(ws / "scripts/ci/ppu", scripts)
                shutil.copytree(component, scripts / "deepgemm")
                # Each run tests a distinct commit, including the PR fix.
                subprocess.run(
                    ["git", "commit", "-q", "--allow-empty", "-m", job.name],
                    cwd=ws,
                    check=True,
                )
                sha = subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ws, text=True
                ).strip()
                (scripts / "recipe_bundle.py").write_text("# verified separately\n")
                (ws / "wheels").mkdir()
                (ws / "wheels/recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": "0" * 64})
                )
                (tools / "kubectl").write_text("#!/bin/sh\nexit 0\n")
                (tools / "kubectl").chmod(0o755)
                is_pr = event == "pull_request_target"
                head = {
                    "ref": branch,
                    "sha": "f" * 40 if mismatched else sha,
                    "repo": {"id": 22 if fork else 11},
                }
                event_path = job / "github-event.json"
                event_path.write_text(
                    json.dumps({"pull_request": {"head": head}} if is_pr else {})
                )
                env.update(
                    PPU_CI_SKIP_WHEEL_INSTALL="false",
                    PPU_CI_SOURCE_SHA=sha,
                    PPU_CI_K8S_HOST_SCRATCH_ROOT=str(scratch),
                    PPU_CI_REF_TOKEN="test-read-only-token",
                    GITHUB_RUN_ID=run_id + job.name,
                    GITHUB_EVENT_NAME=event,
                    GITHUB_REPOSITORY_ID="11",
                    GITHUB_EVENT_PATH=str(event_path),
                    GITHUB_BASE_REF=base_branch if is_pr else "",
                    GITHUB_REF="refs/heads/" + (base_branch if is_pr else branch),
                    GITHUB_REF_PROTECTED=str(protected or is_pr).lower(),
                    GITHUB_SHA="f" * 40 if is_pr or mismatched else sha,
                )
                if target_branch is not None:
                    env["PPU_CI_PR_TARGET_BRANCH"] = target_branch
                # Stub only the remote ref lookup. A PR lookup must use the
                # source branch and the tested SHA, independently of the base.
                with (scripts / "deepgemm/recipe_deepgemm_dispatch.py").open(
                    "a"
                ) as stream:
                    stream.write(
                        f"\ndef branch_head(ref):\n"
                        f"    assert ref == {'refs/heads/' + branch!r}\n"
                        "    assert os.environ['PPU_CI_REF_TOKEN'] == 'test-read-only-token'\n"
                        f"    return {('0' * 40 if stale else sha)!r}\n"
                    )

                def simulate(outputs, worker, logs):
                    self.assertEqual(worker["PPU_CI_DEEPGEMM_SEED_MODE"], mode)
                    self.assertNotIn("PPU_CI_REF_TOKEN", worker)
                    staged_component = ws / ".ppu-deepgemm-runtime"
                    for file in (
                        "worker.sh",
                        "worker.py",
                        "recipe_deepgemm_cache.py",
                        "recipe_deepgemm_dispatch.py",
                        "recipe_deepgemm_usage.py",
                    ):
                        self.assertEqual(
                            (staged_component / file).read_bytes(),
                            (scripts / "deepgemm" / file).read_bytes(),
                        )
                    self.assertFalse((staged_component / "runner.sh").exists())
                    stage = ws / ".ppu-deepgemm-seed"
                    self.assertEqual(keys(stage) if stage.exists() else set(), restored)
                    raw = next(scratch.glob(f"cluster.{env['GITHUB_RUN_ID']}.1.*"))
                    export = raw / "deepgemm-cache-export"
                    export.mkdir()
                    for key in used - restored:
                        entry = export / "cache" / key
                        entry.mkdir(parents=True)
                        (entry / "kernel.cu").write_text(key)
                        (entry / "kernel.cubin").write_bytes(b"binary")
                    (export / "USED").write_text(json.dumps(sorted(used)))
                    (raw / "results").mkdir()
                    summary = dict(
                        outcome="pass",
                        parser_checked=True,
                        sse_verified=True,
                        cold_start_s=3.0,
                        queue_s=0,
                        layer_override=None,
                        config_digest="c" * 64,
                    )
                    if not valid:
                        summary["unexpected"] = "reject this evidence"
                    (raw / "results/summary.json").write_text(json.dumps(summary))
                    status = dict(
                        name="worker",
                        imageID="docker-pullable://" + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                    )
                    (logs / "pod-status-worker-0.json").write_text(
                        json.dumps(
                            {"kind": "Pod", "status": {"containerStatuses": [status]}}
                        )
                    )
                    return "success", "succeeded"

                prep, _, fin, _ = _run_prepare_then_finalize(
                    scripts, ws, env, simulate_cluster=simulate
                )
                self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
                self.assertEqual(
                    fin.returncode, int(not valid), fin.stdout + fin.stderr
                )

            base = {"kernel.common", "kernel.base"}
            first = {"kernel.common", "kernel.pr"}
            fixed = {"kernel.common", "kernel.fix"}
            pr = "pull_request_target"
            manual = "workflow_dispatch"

            run(manual, "record", set(), first, branch="topic/cold")
            self.assertFalse(shared.exists())
            run("push", "record", set(), base, branch=release, protected=True)
            self.assertEqual(snapshot(shared), base)
            run(pr, "refresh", base, first, valid=False)
            self.assertFalse(target.exists())
            # A lock left by an interrupted first publication isn't a snapshot.
            target.mkdir(parents=True)
            (target / ".publish.lock").touch()
            run(
                pr,
                "refresh",
                base,
                first,
                base_branch="topic/parent",
                target_branch=release,
            )
            self.assertEqual(keys(target), first)
            run(pr, "refresh", first, fixed)
            run(manual, "refresh", fixed, first)
            run(pr, "refresh", first, first)
            run(pr, "refresh", first, fixed, stale=True)
            run(manual, "record", set(), fixed, branch="topic/other")
            run(pr, "refresh", fixed, set(), branch="topic/other")
            run(manual, "refresh", set(), set(), branch="topic/other")
            run(
                pr,
                "restore",
                base,
                fixed,
                fork=True,
                base_branch="topic/parent",
                target_branch=release,
            )
            run(pr, "restore", base, fixed, mismatched=True)
            run("push", "restore", base, fixed, branch=release)
            run(
                "push",
                "restore",
                base,
                fixed,
                branch=release,
                protected=True,
                mismatched=True,
            )
            self.assertEqual(snapshot(target), first)
            self.assertEqual(keys(shared), base)
            run(
                "push",
                "refresh",
                base,
                fixed,
                branch=release,
                protected=True,
                valid=False,
            )
            self.assertEqual(snapshot(shared), base)
            run("push", "refresh", base, fixed, branch=release, protected=True)
            self.assertEqual(snapshot(shared), fixed)
            next_base = {"kernel.common", "kernel.next"}
            run(
                "push", "record", set(), next_base, branch=other_release, protected=True
            )
            self.assertEqual(snapshot(shared), fixed)
            run(pr, "restore", next_base, fixed, base_branch=other_release, fork=True)
            run(
                pr,
                "refresh",
                next_base,
                first,
                base_branch=other_release,
                branch="topic/next",
            )
            run(
                "push",
                "refresh",
                next_base,
                first,
                branch=other_release,
                protected=True,
            )
            self.assertEqual(snapshot(other_shared), first)
            self.assertEqual(snapshot(shared), fixed)
            self.assertEqual(snapshot(legacy), {"kernel.legacy"})

    def test_finalize_failure_preserves_log_dir_and_recovered_job_name_for_failsafe_cleanup(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, run_id = (
                self._setup_cluster_test_env(root, staging)
            )
            local_tarball = Path(f"/tmp/source-{run_id}-1.tar.gz")
            leftover_flag = root / "pod-still-alive"
            leftover_flag.write_text("1", encoding="utf-8")
            (fake_bin / "kubectl").write_text(
                "#!/usr/bin/env bash\n"
                f'if [[ "$1" == "-n" && "$3" == "get" && "$4" == "pods" && -f "{leftover_flag}" ]]; then\n'
                '  echo "pod/worker-0"\n'
                "fi\n"
                "exit 0\n",
                encoding="utf-8",
            )
            (fake_bin / "kubectl").chmod(0o755)
            try:
                prep = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--prepare",
                    ],
                    cwd=ws,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
                outputs = _parse_github_output(gh_out)
                log_dir = Path(outputs["log_dir"])
                job_name = "sglang-recipe-cafebabe12345678"
                (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
                (log_dir / job_name).mkdir(parents=True, exist_ok=True)
                staged_job = staging / f"{run_id}-1" / job_name / "source.tar.gz"
                staged_job.parent.mkdir(parents=True, exist_ok=True)
                staged_job.write_text("tar", encoding="utf-8")
                local_tarball.write_text("local-tar", encoding="utf-8")

                fin = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--finalize",
                    ],
                    cwd=ws,
                    env={
                        **env,
                        "PREPARE_OUTCOME": "success",
                        "CLUSTER_OUTCOME": "cancelled",
                        "CLUSTER_JOB_NAME": "",
                        "CLUSTER_JOB_STATUS": "",
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertNotEqual(fin.returncode, 0)
                self.assertTrue(log_dir.is_dir())
                state_file = runner_temp / "ppu-cleanup-state.json"
                self.assertTrue(state_file.is_file())
                state_doc = json.loads(state_file.read_text(encoding="utf-8"))
                self.assertEqual(state_doc["job_name"], job_name)
                self.assertEqual(state_doc["source_stage_dir"], str(staged_job))

                clean_fail = subprocess.run(
                    ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                    cwd=ws,
                    env={**env, "CLUSTER_JOB_NAME": ""},
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertNotEqual(clean_fail.returncode, 0)
                self.assertFalse(
                    json.loads(clean_fail.stdout.splitlines()[0])["cleanup_verified"]
                )
                self.assertTrue(log_dir.is_dir())
                self.assertTrue(state_file.is_file())

                leftover_flag.unlink()
                clean_ok = subprocess.run(
                    ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                    cwd=ws,
                    env={**env, "CLUSTER_JOB_NAME": ""},
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(
                    clean_ok.returncode, 0, clean_ok.stdout + clean_ok.stderr
                )
                payload = json.loads(clean_ok.stdout.splitlines()[0])
                self.assertTrue(payload["cleanup_verified"])
                self.assertEqual(payload["leftover_staging"], 0)
                self.assertFalse(staged_job.exists())
                self.assertFalse(staged_job.parent.exists())
                self.assertFalse(local_tarball.exists())
                self.assertFalse(log_dir.exists())
                self.assertFalse(state_file.exists())
                self.assertFalse((runner_temp / "ppu-cluster-context.json").exists())
            finally:
                local_tarball.unlink(missing_ok=True)

    def test_prepare_derives_stage_root_ignoring_legacy_env_and_clears_stale_ppu_public(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            stale = ws / "ppu-public/recipe.json"
            stale.parent.mkdir(parents=True)
            stale.write_text('{"stale": true}', encoding="utf-8")
            legacy_stage = str(root / "other-stage")

            good = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws,
                env={**env, "PPU_CI_K8S_STAGE_ROOT": legacy_stage},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(good.returncode, 0, good.stdout + good.stderr)
            self.assertFalse(stale.exists())
            self.assertIn(f"::add-mask::{legacy_stage}", good.stdout)
            ctx = json.loads(
                (runner_temp / "ppu-cluster-context.json").read_text(encoding="utf-8")
            )
            self.assertEqual(ctx["stage_root"], str(staging))
            self._assert_worker_artifact_mount(env, Path(ctx["raw"]))
            state = json.loads(
                (runner_temp / "ppu-cleanup-state.json").read_text(encoding="utf-8")
            )
            self.assertEqual(state["stage_root"], str(staging))

            fin_bad = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "failure",
                    "CLUSTER_OUTCOME": "skipped",
                    "CLUSTER_JOB_NAME": "",
                    "CLUSTER_JOB_STATUS": "",
                    "GITHUB_OUTPUT": str(root / "bad-fin-out"),
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(fin_bad.returncode, 0)
            clean_ok = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": ""},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean_ok.returncode, 0, clean_ok.stdout + clean_ok.stderr)
            self.assertTrue(
                json.loads(clean_ok.stdout.splitlines()[0])["cleanup_verified"]
            )
            self.assertEqual(list(runner_temp.glob("ppu-cluster-logs.*")), [])

    def test_fast_sanity_decouples_queue_timeout_from_exec_deadline(self):
        result = dict(fast_result(), model="glm-5.3")
        for (
            label,
            extra_env,
            fin_status,
            cluster_out,
            expected_rc,
            exp_queue_min,
            exp_cmd_prefix,
        ) in (
            (
                "single_fast",
                {},
                "succeeded",
                "success",
                0,
                "165",
                "timeout --signal=TERM --kill-after=30s 4500s ",
            ),
            (
                "single_fast_exec_timeout",
                {},
                "failed",
                "failure",
                1,
                "165",
                "timeout --signal=TERM --kill-after=30s 4500s ",
            ),
            (
                "multi_fast",
                {
                    "RECIPE_NNODES": "2",
                    "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                },
                "succeeded",
                "success",
                0,
                "180",
                "timeout --signal=TERM --kill-after=30s 3600s ",
            ),
            (
                "model_sanity",
                {"TIER": "model_sanity"},
                "succeeded",
                "success",
                0,
                "330",
                "timeout --signal=TERM --kill-after=30s 7200s ",
            ),
            (
                "multi_model_sanity",
                {
                    "TIER": "model_sanity",
                    "RECIPE_NNODES": "2",
                    "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                },
                "succeeded",
                "success",
                0,
                "330",
                "timeout --signal=TERM --kill-after=30s 7200s ",
            ),
            (
                "bad_queue_timeout",
                {"PPU_CI_FAST_SANITY_QUEUE_TIMEOUT_MINUTES": "0"},
                "",
                "skipped",
                1,
                None,
                None,
            ),
            (
                "bad_exec_timeout",
                {"PPU_CI_FAST_SANITY_EXEC_TIMEOUT_MINUTES": "abc"},
                "",
                "skipped",
                1,
                None,
                None,
            ),
            (
                "bad_model_sanity_queue_timeout",
                {
                    "TIER": "model_sanity",
                    "PPU_CI_MODEL_SANITY_QUEUE_TIMEOUT_MINUTES": "0",
                },
                "",
                "skipped",
                1,
                None,
                None,
            ),
            (
                "bad_model_sanity_exec_timeout",
                {
                    "TIER": "model_sanity",
                    "PPU_CI_MODEL_SANITY_EXEC_TIMEOUT_MINUTES": "abc",
                },
                "",
                "skipped",
                1,
                None,
                None,
            ),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as raw_root:
                root = Path(raw_root).resolve()
                staging = root / "staging"
                staging.mkdir(mode=0o700)
                ws, runner_temp, fake_bin, gh_out, env, _ = (
                    self._setup_cluster_test_env(root, staging)
                )
                (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                    "# stub\n", encoding="utf-8"
                )
                (ws / "wheels").mkdir(parents=True, exist_ok=True)
                (ws / "wheels/recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                    encoding="utf-8",
                )
                env = {
                    **env,
                    "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                    "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                }
                nnodes = int(extra_env.get("RECIPE_NNODES", "1"))
                tier = extra_env.get("TIER", "fast_sanity")
                if tier == "model_sanity":
                    import hashlib

                    ew = ws / "evalscope-wheels"
                    ew.mkdir(parents=True, exist_ok=True)
                    (ew / "dummy.whl").write_text("wheel\n", encoding="utf-8")
                    whl_sum = hashlib.sha256(b"wheel\n").hexdigest()
                    (ew / "SHA256SUMS").write_text(
                        f"{whl_sum}  dummy.whl\n", encoding="utf-8"
                    )
                (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
                (fake_bin / "kubectl").chmod(0o755)
                prep = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--prepare",
                    ],
                    cwd=ws,
                    env={**env, **extra_env},
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                outputs = _parse_github_output(gh_out)
                if exp_queue_min is None:
                    self.assertNotEqual(prep.returncode, 0)
                    self.assertNotIn("ready", outputs)
                    continue
                self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
                self.assertEqual(outputs["timeout_minutes"], exp_queue_min)
                self.assertEqual(outputs["execution_timeout_minutes"], "")
                self.assertTrue(outputs["command"].startswith(exp_cmd_prefix))
                expected_label = (
                    "Model sanity" if tier == "model_sanity" else "Fast sanity"
                )
                self.assertIn(
                    f"{expected_label} queue time exceeded ", outputs["command"]
                )

                raw_dir = sorted(
                    Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
                )[0]
                log_dir = Path(outputs["log_dir"])
                job_name = "sglang-recipe-timeouttest1234"
                (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
                (log_dir / job_name).mkdir(parents=True, exist_ok=True)
                for idx in range(nnodes):
                    (log_dir / job_name / f"pod-status-worker-{idx}.json").write_text(
                        json.dumps(
                            {
                                "status": {
                                    "containerStatuses": [
                                        {
                                            "name": "worker",
                                            "imageID": "docker-pullable://"
                                            + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                                        }
                                    ]
                                }
                            }
                        ),
                        encoding="utf-8",
                    )
                summary = {
                    "outcome": "pass",
                    "parser_checked": True,
                    "sse_verified": True,
                    "cold_start_s": 3.0,
                    "queue_s": 0,
                    "layer_override": None,
                    "config_digest": result["config_digest"],
                }
                if tier == "model_sanity":
                    policy = DEFAULT_POLICY_ROOT / f"models/{env['MODEL_KEY']}.yaml"
                    rel, _ = golden_path_for(resolve_test(policy, tier=tier))
                    golden = json.loads((ws / rel).read_text(encoding="utf-8"))
                    summary.pop("layer_override", None)
                    summary.update(
                        {
                            "eval_s": 16,
                            "bench_s": 1,
                            "gsm8k_count": golden["dataset"]["num_expected"],
                            "gsm8k_correct": golden["score_num"],
                            "gsm8k_score": golden["score"],
                            "golden_score": golden["score"],
                            "accuracy_within_band": True,
                            "baseline_established": True,
                            "kv_gauge_zero_verified": True,
                            "c1_passed": True,
                            "c16_passed": True,
                            "cache_mode": "sanity_throughput_guard",
                        }
                    )
                (raw_dir / "results").mkdir(parents=True, exist_ok=True)
                (raw_dir / "results/summary.json").write_text(
                    json.dumps(summary), encoding="utf-8"
                )
                if nnodes > 1:
                    (raw_dir / "ranks/barrier").mkdir(parents=True, exist_ok=True)
                    (raw_dir / "ranks/rank-1/results").mkdir(
                        parents=True, exist_ok=True
                    )
                    (raw_dir / "ranks/barrier/rank0.done").write_text(
                        json.dumps({"status": "ok", "exit_code": 0}) + "\n",
                        encoding="utf-8",
                    )
                    (raw_dir / "ranks/rank-0.status").write_text(
                        "0\n", encoding="utf-8"
                    )
                    (raw_dir / "ranks/rank-1.status").write_text(
                        "0\n", encoding="utf-8"
                    )
                    (raw_dir / "ranks/barrier/exit-rank-1.json").write_text(
                        json.dumps({"rank": 1, "exit_code": 0}) + "\n",
                        encoding="utf-8",
                    )
                fin = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--finalize",
                    ],
                    cwd=ws,
                    env={
                        **env,
                        **extra_env,
                        "PREPARE_OUTCOME": "success",
                        "CLUSTER_OUTCOME": cluster_out,
                        "CLUSTER_JOB_NAME": job_name,
                        "CLUSTER_JOB_STATUS": fin_status,
                        "CLUSTER_QUEUE_SECONDS": "3598",
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(fin.returncode, expected_rc, fin.stdout + fin.stderr)
                pub = json.loads(
                    (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
                )
                if expected_rc == 0:
                    self.assertEqual(pub["outcome"], "pass")
                    self.assertEqual(pub["queue_s"], 3598)
                else:
                    self.assertEqual(pub["outcome"], "fail")

    def test_finalize_cancel_mid_cluster_captures_live_pod_waits_sigterm_before_retain_and_preserves_phase(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, run_id = (
                self._setup_cluster_test_env(root, staging)
            )
            prep = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            outputs = _parse_github_output(gh_out)
            log_dir = Path(outputs["log_dir"])
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            retained = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"])
            job_name = "sglang-recipe-canceltest1234"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "monitor.log").write_text(
                "streaming pod logs\n", encoding="utf-8"
            )
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps({"status": {"phase": "Pending"}}), encoding="utf-8"
            )
            staged_job = staging / f"{run_id}-1" / job_name / "source.tar.gz"
            staged_job.parent.mkdir(parents=True, exist_ok=True)
            staged_job.write_text("tar", encoding="utf-8")
            live_flag = root / "pod-alive"
            live_flag.write_text("1", encoding="utf-8")
            ctx_path = runner_temp / "ppu-cluster-context.json"
            digest = "registry.internal/team/sglang@sha256:" + "a" * 64
            live_pod_json = json.dumps(
                {
                    "kind": "Pod",
                    "status": {
                        "phase": "Running",
                        "containerStatuses": [
                            {"name": "worker", "imageID": f"docker-pullable://{digest}"}
                        ],
                    },
                }
            )
            from recipe_retention import RETENTION_SUBPATH

            archive_parent = retained.joinpath(*RETENTION_SUBPATH, f"{run_id}-1")
            kubectl_script = f"""#!/usr/bin/env bash
set -euo pipefail
if [[ "$*" == *"get pod "* && "$*" == *"-o json"* && -f "{live_flag}" ]]; then
  printf '%s\n' '{live_pod_json}'
  exit 0
fi
if [[ "$*" == *"get pods "* && "$*" == *"-o name"* ]]; then
  if [[ -f "{live_flag}" ]]; then
    echo "pod/{job_name}-worker-0"
  fi
  exit 0
fi
if [[ "$*" == *"delete pod "* && "$*" == *"--wait=true"* ]]; then
  # Pod SIGTERM handler runs BEFORE retain() and BEFORE log_dir/context_file are deleted.
  test -d "{log_dir}"
  test -f "{ctx_path}"
  test ! -d "{archive_parent}"
  printf 'server_startup\n' > "{raw_dir}/worker-phase.txt"
  printf 'partial stderr from worker\n' > "{raw_dir}/runtime.log"
  rm -f "{live_flag}"
  exit 0
fi
exit 0
"""
            (fake_bin / "kubectl").write_text(kubectl_script, encoding="utf-8")
            (fake_bin / "kubectl").chmod(0o755)
            # Ensure real coreutils-style timeout shim isn't needed if macOS lacks timeout; run_kubectl_timed handles it.
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "failure",
                    "WORKFLOW_CANCELLED": "true",
                    "CLUSTER_JOB_NAME": "",
                    "CLUSTER_JOB_STATUS": "",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(fin.returncode, 1, fin.stdout + fin.stderr)
            archived_dirs = list((archive_parent).glob("*/fast_sanity/glm-5.3"))
            self.assertEqual(len(archived_dirs), 1, list(archive_parent.rglob("*")))
            arc = archived_dirs[0]
            self.assertEqual(
                json.loads(
                    (arc / "pod-status-worker-0.json").read_text(encoding="utf-8")
                )["status"]["phase"],
                "Running",
            )
            self.assertEqual(
                json.loads((arc / "pod-status.json").read_text(encoding="utf-8"))[
                    "status"
                ]["phase"],
                "Running",
            )
            self.assertTrue((arc / "provenance.json").is_file())
            self.assertEqual(
                (arc / "worker-phase.txt").read_text(encoding="utf-8").strip(),
                "server_startup",
            )
            self.assertEqual(
                (arc / "runtime.log").read_text(encoding="utf-8").strip(),
                "partial stderr from worker",
            )
            self.assertEqual(
                (arc / "recipe-phase.txt").read_text(encoding="utf-8").strip(),
                "cluster_worker",
            )
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertTrue(pub["private_retention"])
            self.assertEqual(pub["failure_phase"], "server_startup")
            self.assertFalse(log_dir.exists())
            self.assertFalse(ctx_path.exists())
            self.assertFalse(staged_job.exists())
            self.assertFalse(staged_job.parent.exists())

            # Subcase (P1-2): Pod already deleted by action cleanup and no pod-status snapshot exists.
            run_id_2 = str(int(run_id) + 1)
            env2 = {**env, "GITHUB_RUN_ID": run_id_2}
            ws2 = ws
            infra2 = ws2 / ".ppu-infra/cluster-run/scripts"
            infra2.mkdir(parents=True, exist_ok=True)
            (infra2 / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            prep2 = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env2,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep2.returncode, 0, prep2.stdout + prep2.stderr)
            out2 = _parse_github_output(Path(env2["GITHUB_OUTPUT"]))
            log_dir2 = Path(out2["log_dir"])
            (log_dir2 / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir2 / "sglang-recipe-nosnap1234").mkdir(parents=True, exist_ok=True)
            (log_dir2 / "sglang-recipe-nosnap1234" / "monitor.log").write_text(
                "started\n", encoding="utf-8"
            )
            (fake_bin / "kubectl").write_text(
                "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
            )
            (fake_bin / "kubectl").chmod(0o755)
            fin2 = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env2,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "failure",
                    "WORKFLOW_CANCELLED": "true",
                    "CLUSTER_JOB_NAME": "",
                    "CLUSTER_JOB_STATUS": "",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(fin2.returncode, 1, fin2.stdout + fin2.stderr)
            arc2_list = list(
                retained.joinpath(*RETENTION_SUBPATH, f"{run_id_2}-1").glob(
                    "*/fast_sanity/glm-5.3"
                )
            )
            self.assertEqual(len(arc2_list), 1)
            arc2 = arc2_list[0]
            pod_stub = json.loads(
                (arc2 / "pod-status.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pod_stub["status"]["reason"], "PodSnapshotUnavailable")
            self.assertIn(
                "pod-status snapshot unavailable",
                (arc2 / "launcher.log").read_text(encoding="utf-8"),
            )
            clean_ok = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": ""},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean_ok.returncode, 0, clean_ok.stdout + clean_ok.stderr)
            self.assertTrue(
                json.loads(clean_ok.stdout.splitlines()[0])["cleanup_verified"]
            )

    def test_failsafe_cleanup_fails_closed_when_job_name_empty_and_log_dir_missing(
        self,
    ):
        script = REPO_ROOT / "scripts/ci/ppu/cleanup_recipe_cluster.sh"
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            runner_temp = root / "runner-temp"
            runner_temp.mkdir()
            ws = root / "ws"
            ws.mkdir()
            state = runner_temp / "ppu-cleanup-state.json"
            state.write_text(
                json.dumps(
                    {
                        "job_name": "",
                        "namespace": "ppu-sched",
                        "nnodes": 1,
                        "log_dir": str(root / "missing-log-dir"),
                        "stage_root": str(root / "stage"),
                    }
                ),
                encoding="utf-8",
            )
            res = subprocess.run(
                ["bash", str(script)],
                env={
                    **os.environ,
                    "RUNNER_TEMP": str(runner_temp),
                    "GITHUB_WORKSPACE": str(ws),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertFalse(json.loads(res.stdout.splitlines()[0])["cleanup_verified"])

    def test_finalize_fails_closed_when_log_dir_removal_fails(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            prep = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            outputs = _parse_github_output(gh_out)
            log_dir = Path(outputs["log_dir"])
            job_name = "sglang-recipe-1234567890abcdef"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "registry.internal/team/sglang@sha256:"
                                    + "a" * 64,
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps({"outcome": "pass"}), encoding="utf-8"
            )
            runner_temp.chmod(0o500)
            try:
                fin = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--finalize",
                    ],
                    cwd=ws,
                    env={
                        **env,
                        "PREPARE_OUTCOME": "success",
                        "CLUSTER_OUTCOME": "success",
                        "CLUSTER_JOB_NAME": job_name,
                        "CLUSTER_JOB_STATUS": "succeeded",
                        "CLUSTER_QUEUE_SECONDS": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            finally:
                runner_temp.chmod(0o700)
            self.assertNotEqual(fin.returncode, 0)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertEqual(pub["failure_phase"], "cleanup")
            from recipe_retention import RETENTION_SUBPATH

            retained = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"])
            arc_list = list(
                retained.joinpath(*RETENTION_SUBPATH, f"{env['GITHUB_RUN_ID']}-1").glob(
                    "*/fast_sanity/glm-5.3"
                )
            )
            self.assertEqual(len(arc_list), 1)
            self.assertEqual(_archive_outcome(arc_list[0]), "fail")
            self.assertEqual(
                (arc_list[0] / "recipe-phase.txt").read_text(encoding="utf-8").strip(),
                "cleanup",
            )

    def test_legacy_local_cleanup_failure_preserves_valid_legacy_schema_without_failure_phase(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, _, env_base, _ = self._setup_cluster_test_env(
                root, staging
            )
            (fake_bin / "kubectl").write_text(
                "#!/usr/bin/env bash\nexit 0\n", encoding="utf-8"
            )
            (fake_bin / "kubectl").chmod(0o755)
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            legacy_env = {
                **env_base,
                "TIER": "legacy",
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_RUNTIME_IMAGE": "registry.internal/team/sglang:legacy",
                "PPU_CI_TARGET_MODEL_PATH": "/models/target",
                "PPU_CI_EAGLE3_MODEL_PATH": "/models/eagle3",
                "PPU_CI_DFLASH_MODEL_PATH": "/models/dflash",
                "PPU_CI_EVAL_CACHE": "/cache/eval",
            }
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=legacy_env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            raw_dir = sorted(
                Path(legacy_env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            self._assert_worker_artifact_mount(legacy_env, raw_dir)
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "schema": "ppu-legacy-sanity/v1",
                        "source_sha": legacy_env["PPU_CI_SOURCE_SHA"],
                        "board": "ZW-M890P",
                        "outcome": "pass",
                        "private_retention": True,
                        "cases": {
                            "dflash": {"status": "pass", "duration_s": 1.0},
                            "eagle3": {"status": "pass", "duration_s": 1.0},
                        },
                    }
                ),
                encoding="utf-8",
            )
            runner_temp.chmod(0o500)
            try:
                fin = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--finalize",
                    ],
                    cwd=ws,
                    env={
                        **legacy_env,
                        "PREPARE_OUTCOME": "success",
                        "CLUSTER_OUTCOME": "success",
                        "CLUSTER_JOB_NAME": "sglang-recipe-legacytest1234",
                        "CLUSTER_JOB_STATUS": "succeeded",
                        "CLUSTER_QUEUE_SECONDS": "1",
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
            finally:
                runner_temp.chmod(0o700)
            self.assertNotEqual(fin.returncode, 0)
            pub_path = ws / "ppu-public/legacy.json"
            pub = json.loads(pub_path.read_text(encoding="utf-8"))
            self.assertEqual(pub["outcome"], "fail")
            self.assertNotIn("failure_phase", pub)
            validate_legacy(pub)
            verify = subprocess.run(
                [
                    sys.executable,
                    str(ws / "scripts/ci/ppu/recipe_publish.py"),
                    "--verify-only",
                    str(pub_path),
                ],
                cwd=ws,
                env=legacy_env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(verify.returncode, 0, verify.stdout + verify.stderr)
            self.assertEqual(
                (raw_dir / "recipe-phase.txt").read_text(encoding="utf-8").strip(),
                "cleanup",
            )
            import hashlib

            sums_lines = (
                (raw_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
            )
            sums_map = {}
            for line in sums_lines:
                digest_hex, rel_path = line.split("  ", 1)
                rel_clean = rel_path.removeprefix("./")
                sums_map[rel_clean] = digest_hex
                self.assertEqual(
                    hashlib.sha256((raw_dir / rel_clean).read_bytes()).hexdigest(),
                    digest_hex,
                )
            self.assertIn("recipe-phase.txt", sums_map)

    def test_fast_sanity_pod_guard_and_finalize_reject_queue_overrun(self):
        import time

        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, _, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            (fake_bin / "timeout").write_text(
                '#!/usr/bin/env bash\nwhile [[ "${1:-}" == -* ]]; do shift; done\nshift\nexec "$@"\n',
                encoding="utf-8",
            )
            (fake_bin / "timeout").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            outputs = _parse_github_output(gh_out)
            stub_pod = root / "stub_pod.sh"
            pod_marker = root / "pod_ran"
            stub_pod.write_text(
                f'#!/usr/bin/env bash\ntouch "{pod_marker}"\nexit 0\n',
                encoding="utf-8",
            )
            stub_pod.chmod(0o755)
            pod_cmd = outputs["command"].replace(
                "/workspace/source/scripts/ci/ppu/run_recipe_pod.sh",
                str(stub_pod),
            )
            pod_art = root / "pod-art"
            pod_art.mkdir()
            now_s = int(time.time())
            # Less than the requested execution budget remains after queueing.
            late_proc = subprocess.run(
                ["bash", "-c", pod_cmd],
                cwd=ws,
                env={
                    **env,
                    "PPU_DEADLINE": str(now_s + 600),
                    "PPU_CI_WORKER_ARTIFACT_DIR": str(pod_art),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(
                late_proc.returncode, 124, late_proc.stdout + late_proc.stderr
            )
            self.assertFalse(pod_marker.exists())
            self.assertEqual(
                (pod_art / "worker-phase.txt").read_text(encoding="utf-8").strip(),
                "cluster_submit",
            )
            # Enough time remains to run the full execution budget.
            ok_proc = subprocess.run(
                ["bash", "-c", pod_cmd],
                cwd=ws,
                env={
                    **env,
                    "PPU_DEADLINE": str(now_s + 5100),
                    "PPU_CI_WORKER_ARTIFACT_DIR": str(pod_art),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stdout + ok_proc.stderr)
            self.assertTrue(pod_marker.exists())

            # Finalize must also reject queue_s > QUEUE_TIMEOUT_MINUTES * 60 even if pod reported pass.
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            log_dir = Path(outputs["log_dir"])
            job_name = "sglang-recipe-queueoverrun1"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://"
                                    + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                                }
                            ]
                        }
                    }
                ),
                encoding="utf-8",
            )
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_name,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "6600",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(fin.returncode, 0)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertEqual(pub["failure_phase"], "cluster_submit")

    def test_finalize_rejects_untrusted_preexisting_raw_pod_status_when_snapshots_missing(
        self,
    ):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, _, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            outputs = _parse_github_output(gh_out)
            log_dir = Path(outputs["log_dir"])
            job_name = "sglang-recipe-untrustedpod1"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            spoofed_pod = json.dumps(
                {
                    "status": {
                        "containerStatuses": [
                            {
                                "name": "worker",
                                "imageID": "docker-pullable://"
                                + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                            }
                        ]
                    }
                }
            )
            (raw_dir / "pod-status-worker-0.json").write_text(
                spoofed_pod, encoding="utf-8"
            )
            (raw_dir / "pod-status.json").write_text(spoofed_pod, encoding="utf-8")
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_name,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "2",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(fin.returncode, 0)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertEqual(pub["failure_phase"], "image_resolution")

    def test_prepare_emits_execution_timeout_and_autodetects_queue_budget(self):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            action_yml = ws / ".ppu-infra/cluster-run/action.yml"
            action_yml.write_text(
                "inputs:\n  timeout_minutes:\n    default: '60'\n", encoding="utf-8"
            )
            gh_out.write_text("", encoding="utf-8")
            p1 = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(p1.returncode, 0, p1.stdout + p1.stderr)
            out1 = _parse_github_output(gh_out)
            self.assertEqual(out1["timeout_minutes"], "165")
            self.assertEqual(out1["execution_timeout_minutes"], "")

            # Opting into execution_timeout_minutes against a pin without support must fail closed.
            gh_out.write_text("", encoding="utf-8")
            p1_bad = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env={**env, "PPU_CI_FORWARD_EXECUTION_TIMEOUT": "true"},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(p1_bad.returncode, 2, p1_bad.stdout + p1_bad.stderr)

            # Re-populate .ppu-infra with execution_timeout_minutes support
            (ws / ".ppu-infra/cluster-run/scripts").mkdir(parents=True, exist_ok=True)
            (ws / ".ppu-infra/cluster-run/scripts/stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            action_yml.write_text(
                "inputs:\n  timeout_minutes:\n    default: '60'\n  execution_timeout_minutes:\n    default: ''\n",
                encoding="utf-8",
            )
            # Without explicit opt-in, caller keeps shared 165m budget and empty execution_timeout_minutes.
            gh_out.write_text("", encoding="utf-8")
            p2 = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            out2 = _parse_github_output(gh_out)
            self.assertEqual(out2["timeout_minutes"], "165")
            self.assertEqual(out2["execution_timeout_minutes"], "")

            # With explicit opt-in, prepare splits into 90m queue and 75m execution outputs.
            (ws / ".ppu-infra/cluster-run/scripts").mkdir(parents=True, exist_ok=True)
            (ws / ".ppu-infra/cluster-run/scripts/stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            action_yml.write_text(
                "inputs:\n  timeout_minutes:\n    default: '60'\n  execution_timeout_minutes:\n    default: ''\n",
                encoding="utf-8",
            )
            gh_out.write_text("", encoding="utf-8")
            p3 = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env={**env, "PPU_CI_FORWARD_EXECUTION_TIMEOUT": "true"},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(p3.returncode, 0, p3.stdout + p3.stderr)
            out3 = _parse_github_output(gh_out)
            self.assertEqual(out3["timeout_minutes"], "90")
            self.assertEqual(out3["execution_timeout_minutes"], "75")

            # model_sanity reuses the same split forwarding contract with single/multi-node budgets.
            import hashlib

            ew = ws / "evalscope-wheels"
            ew.mkdir(parents=True, exist_ok=True)
            (ew / "dummy.whl").write_text("wheel\n", encoding="utf-8")
            whl_sum = hashlib.sha256(b"wheel\n").hexdigest()
            (ew / "SHA256SUMS").write_text(f"{whl_sum}  dummy.whl\n", encoding="utf-8")
            for extra_env, exp_queue, exp_exec in (
                ({}, "210", "120"),
                (
                    {
                        "PPU_CI_MODEL_SANITY_QUEUE_TIMEOUT_MINUTES": "200",
                        "PPU_CI_MODEL_SANITY_EXEC_TIMEOUT_MINUTES": "130",
                    },
                    "200",
                    "130",
                ),
                (
                    {
                        "RECIPE_NNODES": "2",
                        "PPU_CI_ALLOW_MULTINODE_HOST_ACCESS": "true",
                        "PPU_CI_MULTINODE_MODEL_SANITY_QUEUE_TIMEOUT_MINUTES": "180",
                        "PPU_CI_MULTINODE_MODEL_SANITY_EXEC_TIMEOUT_MINUTES": "150",
                    },
                    "180",
                    "150",
                ),
            ):
                (ws / ".ppu-infra/cluster-run/scripts").mkdir(
                    parents=True, exist_ok=True
                )
                (ws / ".ppu-infra/cluster-run/scripts/stage-source.sh").write_text(
                    f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                    encoding="utf-8",
                )
                action_yml.write_text(
                    "inputs:\n  timeout_minutes:\n    default: '60'\n  execution_timeout_minutes:\n    default: ''\n",
                    encoding="utf-8",
                )
                gh_out.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--prepare",
                    ],
                    cwd=ws,
                    env={
                        **env,
                        "TIER": "model_sanity",
                        "PPU_CI_FORWARD_EXECUTION_TIMEOUT": "true",
                        **extra_env,
                    },
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                out = _parse_github_output(gh_out)
                self.assertEqual(out["timeout_minutes"], exp_queue)
                self.assertEqual(out["execution_timeout_minutes"], exp_exec)
                self.assertTrue(
                    out["command"].startswith(
                        f"timeout --signal=TERM --kill-after=30s {int(exp_exec) * 60}s "
                    )
                )
                self.assertIn(
                    f"Model sanity queue time exceeded {exp_queue}m budget",
                    out["command"],
                )
                ctx = json.loads(
                    (runner_temp / "ppu-cluster-context.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(ctx["queue_timeout_minutes"], exp_queue)
                self.assertEqual(ctx["exec_timeout_minutes"], exp_exec)

    def test_interrupted_finalize_cleanup_preserves_logs_and_context_for_retry(self):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, run_id = (
                self._setup_cluster_test_env(root, staging)
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            log_dir = Path(_parse_github_output(gh_out)["log_dir"])
            job_name = "sglang-recipe-interrupt01"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "monitor.log").write_text(
                "diagnostic marker 42\n", encoding="utf-8"
            )
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "kind": "Pod",
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://"
                                    + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            staged = staging / f"{run_id}-1" / job_name / "source.tar.gz"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text("tar", encoding="utf-8")
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            # Run failsafe cleanup BEFORE archive commits -> cluster/staging released, logs preserved
            clean = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": job_name},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            self.assertTrue(json.loads(clean.stdout)["cleanup_verified"])
            self.assertFalse(staged.exists())
            self.assertFalse((runner_temp / "ppu-cleanup-state.json").exists())
            self.assertTrue(log_dir.is_dir())
            self.assertTrue((runner_temp / "ppu-cluster-context.json").is_file())
            from recipe_retention import RETENTION_SUBPATH

            fb_launcher = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"]).joinpath(
                *RETENTION_SUBPATH, f"{run_id}-1", "_fallback", job_name, "launcher.log"
            )
            self.assertTrue(fb_launcher.is_file())
            self.assertIn(
                "diagnostic marker 42", fb_launcher.read_text(encoding="utf-8")
            )

            # Retry --finalize now archives monitor.log and cleans up local logs/context
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_name,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "2",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(fin.returncode, 0, fin.stdout + fin.stderr)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "pass")

            arc_list = list(
                Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"])
                .joinpath(*RETENTION_SUBPATH, f"{run_id}-1")
                .glob("*/fast_sanity/glm-5.3")
            )
            self.assertEqual(len(arc_list), 1)
            self.assertIn(
                "diagnostic marker 42",
                (arc_list[0] / "launcher.log").read_text(encoding="utf-8"),
            )
            self.assertFalse(fb_launcher.exists())
            self.assertFalse(log_dir.exists())
            self.assertFalse((runner_temp / "ppu-cluster-context.json").exists())
            self.assertTrue((runner_temp / "ppu-archive-committed.json").is_file())

    def test_cleanup_archives_fallback_without_context_and_never_deletes_unarchived(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, run_id = (
                self._setup_cluster_test_env(root, staging)
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env={
                    **env,
                    "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                    "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            log_dir = Path(_parse_github_output(gh_out)["log_dir"])
            job_name = "sglang-recipe-nocontext01"
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "monitor.log").write_text(
                "no-ctx diagnostic\n", encoding="utf-8"
            )
            (runner_temp / "ppu-cluster-context.json").unlink()
            clean = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": job_name},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            self.assertTrue(json.loads(clean.stdout)["cleanup_verified"])
            from recipe_retention import RETENTION_SUBPATH

            fb_launcher = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"]).joinpath(
                *RETENTION_SUBPATH, f"{run_id}-1", "_fallback", job_name, "launcher.log"
            )
            self.assertTrue(fb_launcher.is_file())
            self.assertIn("no-ctx diagnostic", fb_launcher.read_text(encoding="utf-8"))
            self.assertFalse(log_dir.exists())

            # When results_root is unavailable, missing context_file must NOT delete log_dir.
        with tempfile.TemporaryDirectory() as raw_root2:
            root2 = Path(raw_root2).resolve()
            staging2 = root2 / "staging"
            staging2.mkdir(mode=0o700)
            ws2, runner_temp2, fake_bin2, gh_out2, env2, _ = (
                self._setup_cluster_test_env(root2, staging2)
            )
            (ws2 / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws2 / "wheels").mkdir(parents=True, exist_ok=True)
            (ws2 / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin2 / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin2 / "kubectl").chmod(0o755)
            bad_results = root2 / "retained_bad"
            bad_results.mkdir(mode=0o700)
            env2 = {
                **env2,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                "PPU_CI_PRIVATE_RESULTS_ROOT": str(bad_results),
            }
            prep2 = subprocess.run(
                [
                    "bash",
                    str(ws2 / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--prepare",
                ],
                cwd=ws2,
                env=env2,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep2.returncode, 0, prep2.stdout + prep2.stderr)
            shutil.rmtree(bad_results)
            log_dir2 = Path(_parse_github_output(gh_out2)["log_dir"])
            (log_dir2 / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir2 / job_name / "monitor.log").write_text(
                "keep-unarchived\n", encoding="utf-8"
            )
            (runner_temp2 / "ppu-cluster-context.json").unlink()
            clean2 = subprocess.run(
                ["bash", str(ws2 / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws2,
                env={**env2, "CLUSTER_JOB_NAME": job_name},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean2.returncode, 0, clean2.stdout + clean2.stderr)
            self.assertTrue(log_dir2.is_dir())
            self.assertTrue((log_dir2 / job_name / "monitor.log").is_file())

    def test_cleanup_fallback_retains_pod_snapshots_and_isolates_unscheduled_matrix_jobs(
        self,
    ):
        from recipe_retention import RETENTION_SUBPATH

        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, run_id = (
                self._setup_cluster_test_env(root, staging)
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env={
                    **env,
                    "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                    "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            log_dir = Path(_parse_github_output(gh_out)["log_dir"])
            job_name = "sglang-recipe-snaps01"
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "monitor.log").write_text(
                "worker terminated\n", encoding="utf-8"
            )
            snap0 = {
                "kind": "Pod",
                "metadata": {"name": f"{job_name}-worker-0"},
                "status": {"phase": "Failed", "reason": "OOMKilled"},
            }
            snap1 = {
                "kind": "Pod",
                "metadata": {"name": f"{job_name}-worker-1"},
                "status": {"phase": "Failed", "reason": "Error"},
            }
            (log_dir / job_name / "pod-status.json").write_text(
                json.dumps(snap0), encoding="utf-8"
            )
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(snap0), encoding="utf-8"
            )
            (log_dir / job_name / "pod-status-worker-1.json").write_text(
                json.dumps(snap1), encoding="utf-8"
            )
            (runner_temp / "ppu-cluster-context.json").unlink()
            clean = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": job_name},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            self.assertFalse(log_dir.exists())
            fb_dir = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"]).joinpath(
                *RETENTION_SUBPATH, f"{run_id}-1", "_fallback", job_name
            )
            self.assertEqual(
                json.loads((fb_dir / "pod-status.json").read_text(encoding="utf-8")),
                snap0,
            )
            self.assertEqual(
                json.loads(
                    (fb_dir / "pod-status-worker-0.json").read_text(encoding="utf-8")
                ),
                snap0,
            )
            self.assertEqual(
                json.loads(
                    (fb_dir / "pod-status-worker-1.json").read_text(encoding="utf-8")
                ),
                snap1,
            )
            self.assertIn(
                "worker terminated",
                (fb_dir / "launcher.log").read_text(encoding="utf-8"),
            )

            # Retrying cleanup after state_file and log_dir are already gone preserves snapshots.
            retry = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": job_name},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(retry.returncode, 0, retry.stdout + retry.stderr)
            self.assertTrue((fb_dir / "pod-status.json").is_file())
            self.assertTrue((fb_dir / "pod-status-worker-0.json").is_file())
            self.assertTrue((fb_dir / "pod-status-worker-1.json").is_file())
            self.assertTrue((fb_dir / "launcher.log").is_file())

        # Unnamed matrix jobs in same run_id/attempt must isolate _fallback keys and survive retry.
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            shared_results = root / "shared-results"
            shared_results.mkdir(mode=0o700)
            jobs = []
            for idx in (1, 2):
                sub_root = root / f"job-{idx}"
                staging = sub_root / "staging"
                staging.mkdir(mode=0o700, parents=True)
                ws, runner_temp, fake_bin, gh_out, env, run_id = (
                    self._setup_cluster_test_env(sub_root, staging)
                )
                (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                    "# stub\n", encoding="utf-8"
                )
                (ws / "wheels").mkdir(parents=True, exist_ok=True)
                (ws / "wheels/recipe-manifest.json").write_text(
                    json.dumps(
                        {"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}
                    ),
                    encoding="utf-8",
                )
                (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
                (fake_bin / "kubectl").chmod(0o755)
                job_env = {
                    **env,
                    "GITHUB_RUN_ID": "888001",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "PPU_CI_PRIVATE_RESULTS_ROOT": str(shared_results),
                    "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                    "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                }
                prep = subprocess.run(
                    [
                        "bash",
                        str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                        "--prepare",
                    ],
                    cwd=ws,
                    env=job_env,
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
                log_dir = Path(_parse_github_output(gh_out)["log_dir"])
                (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
                (log_dir / "_setup" / "setup-888001-1.log").write_text(
                    f"matrix-setup-marker-{idx}\n", encoding="utf-8"
                )
                (runner_temp / "ppu-cluster-context.json").unlink()
                jobs.append((ws, runner_temp, log_dir, job_env))

            # Simulate job 1 first cleanup with missing results root, job 2 with results root,
            # then job 1 retry after results root recovers -> both isolated archives exist.
            ws1, rt1, log1, env1 = jobs[0]
            ws2, rt2, log2, env2 = jobs[1]
            c1_miss = subprocess.run(
                ["bash", str(ws1 / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws1,
                env={**env1, "PPU_CI_PRIVATE_RESULTS_ROOT": str(root / "missing")},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(c1_miss.returncode, 0, c1_miss.stdout + c1_miss.stderr)
            self.assertTrue(log1.is_dir())
            c2 = subprocess.run(
                ["bash", str(ws2 / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws2,
                env=env2,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(c2.returncode, 0, c2.stdout + c2.stderr)
            self.assertFalse(log2.exists())
            c1_retry = subprocess.run(
                ["bash", str(ws1 / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws1,
                env=env1,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(c1_retry.returncode, 0, c1_retry.stdout + c1_retry.stderr)
            self.assertFalse(log1.exists())

            fb_base = shared_results.joinpath(
                *RETENTION_SUBPATH, "888001-1", "_fallback"
            )
            archived_logs = sorted(fb_base.glob("unscheduled-*/launcher.log"))
            self.assertEqual(len(archived_logs), 2)
            combined = [p.read_text(encoding="utf-8") for p in archived_logs]
            self.assertTrue(any("matrix-setup-marker-1" in txt for txt in combined))
            self.assertTrue(any("matrix-setup-marker-2" in txt for txt in combined))
            fk1 = json.loads(
                (rt1 / "ppu-fallback-meta.json").read_text(encoding="utf-8")
            )["fallback_key"]
            fk2 = json.loads(
                (rt2 / "ppu-fallback-meta.json").read_text(encoding="utf-8")
            )["fallback_key"]
            self.assertNotEqual(fk1, fk2)

    def test_prepare_failure_before_log_dir_retains_launcher_and_publishes_failure(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, _, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            real_mktemp = shutil.which("mktemp")
            (fake_bin / "mktemp").write_text(
                "#!/usr/bin/env bash\n"
                'if [[ "$*" == *"ppu-cluster-logs."* ]]; then exit 1; fi\n'
                f'exec "{real_mktemp}" "$@"\n',
                encoding="utf-8",
            )
            (fake_bin / "mktemp").chmod(0o755)
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 2)
            ctx_path = runner_temp / "ppu-cluster-context.json"
            self.assertTrue(ctx_path.is_file())
            self.assertFalse(json.loads(ctx_path.read_text())["prepare_completed"])

            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "failure",
                    "CLUSTER_OUTCOME": "skipped",
                    "CLUSTER_JOB_NAME": "",
                    "CLUSTER_JOB_STATUS": "",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(fin.returncode, 0)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertTrue(pub["private_retention"])
            from recipe_retention import RETENTION_SUBPATH

            arc_list = list(
                Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"])
                .joinpath(*RETENTION_SUBPATH, f"{run_id}-1")
                .glob("*/fast_sanity/glm-5.3")
            )
            self.assertEqual(len(arc_list), 1)
            self.assertTrue((arc_list[0] / "launcher.log").is_file())
            clean = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/cleanup_recipe_cluster.sh")],
                cwd=ws,
                env={**env, "CLUSTER_JOB_NAME": ""},
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(clean.returncode, 0, clean.stdout + clean.stderr)
            self.assertTrue(json.loads(clean.stdout)["cleanup_verified"])

    def test_finalize_restores_prepare_image_allowlist_over_incoming_secrets(self):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, _, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            log_dir = Path(_parse_github_output(gh_out)["log_dir"])
            job_name = "sglang-recipe-allowlist01"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "kind": "Pod",
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://"
                                    + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PPU_CI_RECIPE_ALLOWED_IMAGE_REPOS": "other.registry/only/",
                    "PPU_CI_RECIPE_IMAGE_REPO": "other.registry/wrong",
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_name,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "2",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(fin.returncode, 0, fin.stdout + fin.stderr)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "pass")

    def test_collect_pod_statuses_fails_closed_on_purge_failure_and_ignores_forged_raw(
        self,
    ):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, _, fake_bin, gh_out, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
            log_dir = Path(_parse_github_output(gh_out)["log_dir"])
            job_name = "sglang-recipe-purgefail1"
            (log_dir / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir / job_name).mkdir(parents=True, exist_ok=True)
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "kind": "Pod",
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://"
                                    + env["PPU_CI_K8S_RUNTIME_DIGEST"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            raw_dir = sorted(
                Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
            )[0]
            # Unremovable directory matching pod-status-worker-0.json causes rm -f to fail closed.
            (raw_dir / "pod-status-worker-0.json").mkdir()
            (raw_dir / "results").mkdir(parents=True, exist_ok=True)
            (raw_dir / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            fin = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_name,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "2",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertNotEqual(fin.returncode, 0)
            pub = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub["outcome"], "fail")
            self.assertEqual(pub["failure_phase"], "image_resolution")

            # Subcase B: forged raw/pod-status-worker-0.json with wrong digest is purged
            # and ignored in favor of verified runner-owned snapshot.
            run_id_b = str(int(run_id) + 1)
            env_b = {**env, "GITHUB_RUN_ID": run_id_b}
            (ws / ".ppu-infra/cluster-run/scripts").mkdir(parents=True, exist_ok=True)
            (ws / ".ppu-infra/cluster-run/scripts/stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            prep_b = subprocess.run(
                ["bash", str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env_b,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep_b.returncode, 0, prep_b.stdout + prep_b.stderr)
            log_dir_b = Path(_parse_github_output(gh_out)["log_dir"])
            job_b = "sglang-recipe-forgedraw1"
            (log_dir_b / "_setup").mkdir(parents=True, exist_ok=True)
            (log_dir_b / job_b).mkdir(parents=True, exist_ok=True)
            (log_dir_b / job_b / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "kind": "Pod",
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://"
                                    + env_b["PPU_CI_K8S_RUNTIME_DIGEST"],
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            raw_b = sorted(
                Path(env_b["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob(
                    f"cluster.{run_id_b}.*"
                )
            )[0]
            (raw_b / "pod-status-worker-0.json").write_text(
                json.dumps(
                    {
                        "kind": "Pod",
                        "status": {
                            "containerStatuses": [
                                {
                                    "name": "worker",
                                    "imageID": "docker-pullable://other.registry/evil@sha256:"
                                    + "f" * 64,
                                }
                            ]
                        },
                    }
                ),
                encoding="utf-8",
            )
            (raw_b / "results").mkdir(parents=True, exist_ok=True)
            (raw_b / "results/summary.json").write_text(
                json.dumps(
                    {
                        "outcome": "pass",
                        "parser_checked": True,
                        "sse_verified": True,
                        "cold_start_s": 3.0,
                        "queue_s": 0,
                        "layer_override": None,
                        "config_digest": result["config_digest"],
                    }
                ),
                encoding="utf-8",
            )
            fin_b = subprocess.run(
                [
                    "bash",
                    str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                    "--finalize",
                ],
                cwd=ws,
                env={
                    **env_b,
                    "PREPARE_OUTCOME": "success",
                    "CLUSTER_OUTCOME": "success",
                    "CLUSTER_JOB_NAME": job_b,
                    "CLUSTER_JOB_STATUS": "succeeded",
                    "CLUSTER_QUEUE_SECONDS": "2",
                },
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(fin_b.returncode, 0, fin_b.stdout + fin_b.stderr)
            pub_b = json.loads(
                (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
            )
            self.assertEqual(pub_b["outcome"], "pass")

    def test_trusted_orchestrator_runs_against_historical_workspace_checkout(self):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            trusted_dir = runner_temp / "ppu-trusted-ci/scripts/ci/ppu"
            trusted_dir.mkdir(parents=True)
            for fn in (ws / "scripts/ci/ppu").glob("*"):
                if fn.is_file():
                    shutil.copy2(fn, trusted_dir / fn.name)
            (ws / "scripts/ci/ppu/recipe_cluster_config.py").write_text(
                'BACKEND_SHA = "0" * 40\nraise SystemExit("Cluster Run revision mismatch")\n',
                encoding="utf-8",
            )
            (trusted_dir / "recipe_bundle.py").write_text("# stub\n", encoding="utf-8")
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
            (fake_bin / "kubectl").chmod(0o755)
            env = {
                **env,
                "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
            }
            prep = subprocess.run(
                ["bash", str(trusted_dir / "run_recipe_cluster.sh"), "--prepare"],
                cwd=ws,
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)

    def test_truncated_candidate_download_retries_the_same_artifact(self):
        workflow = yaml.safe_load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text()
        )
        for job in ("recipe-sanity", "recipe-sanity-810e", "recipe-sanity-multinode"):
            steps = workflow["jobs"][job]["steps"]
            index = next(
                i for i, s in enumerate(steps) if s.get("id") == "fetch-candidate"
            )
            fetch, verify, retry = steps[index : index + 3]
            self.assertEqual(fetch["with"], retry["with"])
            self.assertNotIn("continue-on-error", retry)
            self.assertIn("steps.verify-candidate.outputs.ok != 'true'", retry["if"])
            with self.subTest(job=job), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                wheels = root / "wheels"
                wheels.mkdir()
                (wheels / "SHA256SUMS").write_text("partial")
                output = root / "output"
                command = verify["run"].replace(
                    "${{ steps.fetch-candidate.outcome }}", "success"
                )
                subprocess.run(
                    ["bash", "-eo", "pipefail", "-c", command],
                    cwd=root,
                    env={
                        **os.environ,
                        "GITHUB_OUTPUT": str(output),
                        "PPU_CI_SOURCE_SHA": "a" * 40,
                    },
                    check=True,
                )
                self.assertEqual(output.read_text().strip(), "ok=false")
                self.assertFalse(wheels.exists())

    def test_evalscope_wheels_verification_emits_clear_diagnostics_on_truncation(self):
        import hashlib

        result = dict(fast_result(), model="glm-5.3")
        truncated_line = hashlib.sha256(b"full\n").hexdigest() + "  dummy.whl\n"
        for (
            case,
            setup_fn,
            expected_err,
            expected_log_lines,
            forbidden_log_lines,
            forbidden_stdout_tokens,
        ) in (
            (
                "missing_sha256sums",
                lambda ew: (ew / "dummy.whl").write_text("wheel\n", encoding="utf-8"),
                "evalscope-wheels SHA256SUMS is missing or empty",
                (),
                (),
                (),
            ),
            (
                "truncated_wheel",
                lambda ew: (
                    (ew / "dummy.whl").write_text("partial\n", encoding="utf-8"),
                    (ew / "SHA256SUMS").write_text(truncated_line, encoding="utf-8"),
                ),
                "expected 1 entries, found 1 wheel file(s)",
                ("- checksum mismatch: dummy.whl",),
                ("missing wheel: dummy.whl",),
                (),
            ),
            (
                "missing_and_unexpected_wheel",
                lambda ew: (
                    (ew / "extra.whl").write_text("extra\n", encoding="utf-8"),
                    (ew / "SHA256SUMS").write_text(truncated_line, encoding="utf-8"),
                ),
                "expected 1 entries, found 1 wheel file(s)",
                ("- missing wheel: dummy.whl", "- unexpected wheel: extra.whl"),
                (),
                (),
            ),
            (
                "non_wheel_manifest_entry_not_opened",
                lambda ew: (
                    (ew / "dummy.whl").write_text("full\n", encoding="utf-8"),
                    (ew / "non_wheel_probe.txt").write_text(
                        "secret\n", encoding="utf-8"
                    ),
                    (ew / "non_wheel_probe.txt").chmod(0o000),
                    (ew / "SHA256SUMS").write_text(
                        truncated_line + "0" * 64 + "  non_wheel_probe.txt\n",
                        encoding="utf-8",
                    ),
                ),
                "expected 2 entries, found 1 wheel file(s)",
                ("non-wheel or invalid manifest entry",),
                ("open or read", "Permission denied", "missing wheel: dummy.whl"),
                ("non_wheel_probe.txt",),
            ),
        ):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as raw_root:
                root = Path(raw_root).resolve()
                staging = root / "staging"
                staging.mkdir(mode=0o700)
                ws, _, fake_bin, gh_out, env, _ = self._setup_cluster_test_env(
                    root, staging
                )
                (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                    "# stub\n", encoding="utf-8"
                )
                (ws / "wheels").mkdir(parents=True, exist_ok=True)
                (ws / "wheels/recipe-manifest.json").write_text(
                    json.dumps({"recipe_tree_sha256": result["recipe_tree_sha256"]}),
                    encoding="utf-8",
                )
                ew = ws / "evalscope-wheels"
                ew.mkdir(parents=True, exist_ok=True)
                setup_fn(ew)
                (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
                (fake_bin / "kubectl").chmod(0o755)
                try:
                    prep = subprocess.run(
                        [
                            "bash",
                            str(ws / "scripts/ci/ppu/run_recipe_cluster.sh"),
                            "--prepare",
                        ],
                        cwd=ws,
                        env={
                            **env,
                            "TIER": "model_sanity",
                            "PPU_CI_SKIP_WHEEL_INSTALL": "false",
                            "PPU_CI_GSM8K_PATH": "/datasets/gsm8k",
                        },
                        capture_output=True,
                        text=True,
                        timeout=20,
                    )
                finally:
                    probe = ew / "non_wheel_probe.txt"
                    if probe.exists():
                        probe.chmod(0o600)
                self.assertNotEqual(prep.returncode, 0)
                self.assertIn(expected_err, prep.stdout)
                for token in forbidden_stdout_tokens:
                    self.assertNotIn(token, prep.stdout)
                if expected_log_lines or forbidden_log_lines:
                    launcher_logs = list((root / "scratch").glob("**/launcher.log"))
                    self.assertTrue(launcher_logs)
                    log_text = launcher_logs[0].read_text(encoding="utf-8")
                    for line in expected_log_lines:
                        self.assertIn(line, log_text)
                    for line in forbidden_log_lines:
                        self.assertNotIn(line, log_text)
                self.assertNotIn("ready", _parse_github_output(gh_out))

        wf = yaml.load(
            (REPO_ROOT / ".github/workflows/nightly-test-ppu.yml").read_text(
                encoding="utf-8"
            ),
            Loader=yaml.BaseLoader,
        )
        checked_jobs = 0
        verify_scripts = set()
        for job_name in (
            "recipe-sanity",
            "recipe-sanity-810e",
            "recipe-sanity-multinode",
        ):
            steps = wf["jobs"][job_name]["steps"]
            names = [s.get("name") for s in steps]
            idx = names.index("Fetch the isolated evaluator wheelhouse")
            self.assertEqual(names[idx - 1], "Clean stale evaluator wheelhouse target")
            self.assertEqual(steps[idx - 1].get("if"), "env.TIER == 'model_sanity'")
            self.assertEqual(steps[idx].get("id"), "fetch-evalscope-wheels")
            self.assertEqual(steps[idx].get("if"), "env.TIER == 'model_sanity'")
            self.assertIn(steps[idx].get("continue-on-error"), (True, "true"))
            self.assertEqual(names[idx + 1], "Verify evaluator wheelhouse download")
            self.assertEqual(steps[idx + 1].get("id"), "verify-evalscope-wheels")
            self.assertEqual(steps[idx + 1].get("if"), "env.TIER == 'model_sanity'")
            verify_run = steps[idx + 1].get("run", "")
            self.assertIn("steps.fetch-evalscope-wheels.outcome", verify_run)
            verify_scripts.add(verify_run)
            self.assertEqual(
                names[idx + 2], "Retry fetching the isolated evaluator wheelhouse"
            )
            self.assertNotIn(steps[idx + 2].get("continue-on-error"), (True, "true"))
            self.assertEqual(
                steps[idx + 2].get("if"),
                "env.TIER == 'model_sanity' && steps.verify-evalscope-wheels.outputs.ok != 'true'",
            )
            checked_jobs += 1
        self.assertEqual(checked_jobs, 3)
        self.assertEqual(len(verify_scripts), 1)
        verify_tpl = next(iter(verify_scripts))
        for outcome, expect_ok, expect_exists in (
            ("failure", "false", False),
            ("success", "true", True),
        ):
            with (
                self.subTest(verify_outcome=outcome),
                tempfile.TemporaryDirectory() as td,
            ):
                td_path = Path(td)
                ew = td_path / "evalscope-wheels"
                ew.mkdir()
                (ew / "dummy.whl").write_text("full\n", encoding="utf-8")
                (ew / "SHA256SUMS").write_text(truncated_line, encoding="utf-8")
                gh_out = td_path / "gh_out.txt"
                gh_out.write_text("", encoding="utf-8")
                script = verify_tpl.replace(
                    "${{ steps.fetch-evalscope-wheels.outcome }}", outcome
                )
                res = subprocess.run(
                    ["bash", "-e", "-c", script],
                    cwd=td_path,
                    env={**os.environ, "GITHUB_OUTPUT": str(gh_out)},
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
                self.assertEqual(_parse_github_output(gh_out).get("ok"), expect_ok)
                self.assertEqual(ew.exists(), expect_exists)


if __name__ == "__main__":
    unittest.main()

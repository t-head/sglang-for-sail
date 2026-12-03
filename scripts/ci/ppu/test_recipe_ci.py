# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import copy
import io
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
    DEFAULT_MATRIX_DOC,
    DEFAULT_POLICY_ROOT,
    REPO_ROOT,
    SGLANG_SENSITIVE_DEST_NAMES,
    ValidationError,
    _format_flags_and_env,
    _is_credential_flag,
    _is_mla_model,
    _load_yaml,
    _md_code,
    _redact_error_text,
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
    validate_policy_structure,
    validate_serving_recipe_structure,
    verify_secret_flag_registry_parity,
)
from recipe_bundle import sha256, wheel_inventory
from recipe_cluster_config import BACKEND_SHA, CONFIG_NAME, load_settings
from recipe_cluster_diagnostics import diagnostic_codes, recent_failures
from recipe_publish import publish, validate, validate_legacy
from recipe_report import legacy_result
from recipe_report import main as report_recipe
from recipe_retention import retain
from recipe_runner import (
    cached_model_path,
    metrics_zero,
    probes,
    read_eval_reviews,
    run,
)
from recipe_select import cluster_width, select

CI_INFRA_PIN = "12efc34a3d8faacaf0da1039f76532aadd58d9fe"
CI_INFRA_ACTION = f"t-head/ci-infra/cluster-run@{CI_INFRA_PIN}"


def _parse_github_output(path: Path) -> dict[str, str]:
    outputs: dict[str, str] = {}
    if not path.exists():
        return outputs
    lines = path.read_text(encoding="utf-8").splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        idx += 1
        if "<<" in line:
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
                for fast, choice in (
                    (True, dict(answer, finish_reason=None)),
                    (True, dict(answer, message={"content": " "})),
                    (False, answer),
                ):
                    with self.subTest(fast=fast, choice=choice):
                        response = io.BytesIO(
                            json.dumps({"choices": [choice]}).encode()
                        )
                        with patch("recipe_runner.request", return_value=response):
                            with self.assertRaisesRegex(
                                ValueError, "non-streaming response"
                            ):
                                probes(settings, fast=fast)

    def test_default_fast_selects_all_models(self):
        self.assertEqual(
            select("fast_sanity", ""),
            {
                "include": [
                    {"model": "deepseek-v4-flash-tp8", "ppu_count": 8},
                    {"model": "deepseek-v4-flash", "ppu_count": 8},
                    {"model": "deepseek-v4-pro", "ppu_count": 8},
                    {"model": "deepseek-v4.1-flash", "ppu_count": 8},
                    {"model": "glm-5.3-flash", "ppu_count": 2},
                    {"model": "glm-5.3-tp4", "ppu_count": 4},
                    {"model": "glm-5.3", "ppu_count": 8},
                    {
                        "model": "kimi-k2.6-810e-w4a8",
                        "ppu_count": 8,
                        "board": "OAM-810E",
                    },
                    {"model": "kimi-k2.6", "ppu_count": 8},
                    {"model": "minimax-m3-fp8", "ppu_count": 8},
                    {"model": "minimax-m3.1-flash", "ppu_count": 8},
                    {"model": "minimax-m3", "ppu_count": 8},
                    {
                        "model": "qwen3.8-27b-810e-bf16",
                        "ppu_count": 1,
                        "board": "OAM-810E",
                    },
                    {"model": "qwen3.8-27b", "ppu_count": 2},
                    {"model": "qwen3.8-flash-next-tp4", "ppu_count": 4},
                    {"model": "qwen3.8-flash-next", "ppu_count": 8},
                ]
            },
        )

    def test_nightly_exact_filter(self):
        self.assertEqual(
            select("model_sanity", "glm-5.3"),
            {"include": [{"model": "glm-5.3", "ppu_count": 8}]},
        )
        self.assertEqual(
            select("model_sanity", "deepseek-v4-flash-tp8"),
            {"include": [{"model": "deepseek-v4-flash-tp8", "ppu_count": 8}]},
        )
        with self.assertRaises(ValueError):
            select("model_sanity", "glm")
        with self.assertRaises(ValueError):
            select("model_sanity", "glm-5.3,glm-5.3")
        with self.assertRaises(ValueError):
            select("model_sanity", "qwen3.8-27b")

    def test_plan_rejects_width_mismatch_and_multiple_nodes(self):
        policy = DEFAULT_POLICY_ROOT / "models/qwen3.8-27b.yaml"
        for topology in (
            {"kind": "single_node", "nodes": 1, "devices_per_node": 8},
            {"kind": "multi_node_ep", "nodes": 2, "devices_per_node": 2},
        ):
            with (
                self.subTest(topology=topology),
                patch(
                    "recipe_select._load_yaml",
                    side_effect=[_load_yaml(policy), {"ppu": {"topology": topology}}],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    cluster_width(policy, "fast_sanity")

    def test_glm_tp4_preserves_the_pinned_model_identity(self):
        recipes = REPO_ROOT / "test/ppu/recipes/zai-org"
        tp8 = resolve_recipe(recipes / "GLM-5.3.yaml")
        tp4 = resolve_recipe(recipes / "GLM-5.3-TP4.yaml")
        self.assertEqual(tp4["model_id"], tp8["model_id"])
        self.assertEqual(tp4["hf_model_id"], tp8["hf_model_id"])
        self.assertEqual(tp4["server_env"], tp8["server_env"])
        self.assertEqual((tp4["ppu_count"], tp8["ppu_count"]), (4, 8))

    def test_deepseek_v41_fast_uses_pure_tp8(self):
        model = "deepseek-v4.1-flash"
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        flags = resolved["flags"]
        self.assertEqual(resolved["ppu_count"], 8)
        self.assertEqual(flags[flags.index("--tp-size") + 1], "8")
        self.assertIsNone(resolved["layer_override"])
        for flag in (
            "--attn-dp-size",
            "--dp-size",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "--deepep-mode",
        ):
            self.assertNotIn(flag, flags)
        with self.assertRaises(ValueError):
            select("model_sanity", model)

    def test_minimax_fp8_selects_the_fp8_checkpoint(self):
        model = "minimax-m3-fp8"
        policy_path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy_path)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy_path, tier="fast_sanity")
        self.assertEqual(
            config["hf_model_id"],
            "T-HEAD/MiniMax-M3-Quant-W-FP8-PerChannel-A-FP8-PerToken",
        )
        self.assertEqual(config["ppu_count"], 8)
        self.assertTrue(config["dummy_weights"])
        self.assertIsNone(config["layer_override"])

    def test_minimax_nightly_uses_published_quantized_reference(self):
        self.assert_nightly_reference("minimax-m3", width=8, correct=1284)
        self.assert_nightly_reference("minimax-m3-fp8", width=8, correct=1284)

    def test_deepseek_pro_can_run_full_gsm8k_against_published_reference(self):
        self.assert_nightly_reference("deepseek-v4-pro", width=8, correct=1285)

    def test_kimi_nightly_uses_published_tp8_reference(self):
        self.assert_nightly_reference("kimi-k2.6", width=8, correct=1291)

    def test_glm_flash_nightly_uses_tp2_and_full_gsm8k_reference(self):
        self.assert_nightly_reference("glm-5.3-flash", width=2, correct=1279)

    def test_glm_nightly_has_separate_tp4_reference(self):
        self.assert_nightly_reference("glm-5.3-tp4", width=4, correct=1282)

    def test_fast_sanity_policy_rejects_an_unknown_cache_value(self):
        policy = _load_yaml(DEFAULT_POLICY_ROOT / "models/qwen3.8-flash-next.yaml")
        policy["tiers"]["fast_sanity"]["cache"] = "auto"
        with self.assertRaisesRegex(ValidationError, r"fast_sanity\.cache"):
            validate_policy_structure(policy, context="test")

    def test_qwen_flash_next_fast_uses_the_eight_device_deepep_profile(self):
        policy = DEFAULT_POLICY_ROOT / "models/qwen3.8-flash-next.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        resolved = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        self.assertEqual(resolved["ppu_count"], 8)
        self.assertIsNone(resolved["layer_override"])
        flags = resolved["flags"]
        for name, value in (
            ("--tp-size", "8"),
            ("--attn-dp-size", "8"),
            ("--attention-backend", "triton"),
            ("--moe-a2a-backend", "deepep"),
            ("--speculative-algorithm", "NEXTN"),
            ("--load-format", "dummy"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        self.assertEqual(resolved["server_env"], {})
        self.assertIn("--disable-radix-cache", flags)
        self.assertIn("--ple-offload-embedding", flags)
        self.assertNotIn("--dp-size", flags)
        self.assertNotIn("--page-size", flags)
        self.assertNotIn("--mamba-radix-cache-strategy", flags)

    def test_qwen_flash_next_dp8_nightly_keeps_nextn_and_enables_paged_cache(self):
        model = "qwen3.8-flash-next"
        self.assertEqual(
            select("model_sanity", model),
            {"include": [{"model": model, "ppu_count": 8}]},
        )
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        config = resolve_recipe(
            REPO_ROOT / _load_yaml(policy)["recipe"],
            policy_path=policy,
            tier="model_sanity",
        )
        self.assertEqual(config["golden_model_key"], "qwen3.8-flash-next-dp8-ep")
        self.assertFalse(config["dummy_weights"])
        flags = config["flags"]
        for name, value in (
            ("--tp-size", "8"),
            ("--attn-dp-size", "8"),
            ("--moe-a2a-backend", "deepep"),
            ("--attention-backend", "triton"),
            ("--linear-attn-prefill-backend", "triton"),
            ("--linear-attn-decode-backend", "triton"),
            ("--linear-attn-verify-backend", "triton"),
            ("--speculative-algorithm", "NEXTN"),
            ("--speculative-num-steps", "2"),
            ("--speculative-eagle-topk", "1"),
            ("--speculative-draft-model-quantization", "unquant"),
            ("--page-size", "64"),
            ("--mamba-radix-cache-strategy", "extra_buffer"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        self.assertEqual(config["server_env"], {})
        self.assertIn("--enable-dp-lm-head", flags)
        for name in (
            "--disable-radix-cache",
            "--load-format",
            "--disable-overlap-schedule",
        ):
            self.assertNotIn(name, flags)
        stages = _load_yaml(policy)["tiers"]["model_sanity"]["stages"]
        stage = next(stage for stage in stages if stage["kind"] == "evalscope")
        self.assertIsNone(stage["limit"])
        self.assertEqual(stage["seed"], 42)
        self.assertEqual(stage["eval_batch_size"], 128)
        golden_path = (
            REPO_ROOT
            / f"test/ppu/golden/accuracy_{config['golden_model_key']}_890p.json"
        )
        golden = json.loads(golden_path.read_text())
        self.assertEqual(golden["model"], config["golden_model_key"])
        self.assertEqual(golden["checkpoint"], config["hf_model_id"])
        self.assertEqual(golden["serving"]["ppu_count"], config["ppu_count"])
        self.assertEqual(golden["serving"]["data_parallel_size"], 8)
        self.assertTrue(golden["serving"]["enable_expert_parallel"])
        self.assertEqual(golden["generation"], stage["generation"])
        self.assertEqual(golden["dataset"]["dataset_id"], stage["dataset"])
        self.assertEqual(golden["dataset"]["num_expected"], 1319)
        self.assertEqual(golden["score_num"], 1287)
        self.assertEqual(golden["score"], 0.9757)

    def test_qwen_flash_next_tp4_uses_pure_tensor_parallelism(self):
        model = "qwen3.8-flash-next-tp4"
        self.assertEqual(
            select("fast_sanity", model),
            {"include": [{"model": model, "ppu_count": 4}]},
        )
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy, tier="fast_sanity")
        dp8 = resolve_recipe(recipe.with_name("Qwen3.8-Flash-Next.yaml"))
        self.assertEqual(config["hf_model_id"], dp8["hf_model_id"])
        self.assertEqual(config["resolved_tokenizer"], dp8["resolved_tokenizer"])
        self.assertIsNone(config["layer_override"])
        flags = config["flags"]
        for name, value in (
            ("--tp-size", "4"),
            ("--context-length", "16384"),
            ("--attention-backend", "triton"),
            ("--speculative-algorithm", "NEXTN"),
            ("--load-format", "dummy"),
        ):
            self.assertEqual(flags[flags.index(name) + 1], value)
        for name in (
            "--dp-size",
            "--attn-dp-size",
            "--enable-dp-lm-head",
            "--moe-a2a-backend",
            "--moe-dense-tp-size",
        ):
            self.assertNotIn(name, flags)
        self.assertIn("--disable-radix-cache", flags)

    def test_qwen_flash_next_tp4_nightly_uses_real_weights_and_paged_mamba_cache(self):
        model = "qwen3.8-flash-next-tp4"
        self.assert_nightly_reference(model, width=4, correct=1285)
        policy = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        config = resolve_recipe(recipe, policy_path=policy, tier="model_sanity")
        flags = config["flags"]
        self.assertEqual(flags[flags.index("--attention-backend") + 1], "triton")
        self.assertEqual(flags[flags.index("--page-size") + 1], "64")
        self.assertEqual(
            flags[flags.index("--mamba-radix-cache-strategy") + 1], "extra_buffer"
        )
        for flag in (
            "--disable-radix-cache",
            "--speculative-algorithm",
            "--load-format",
        ):
            self.assertNotIn(flag, flags)

    def assert_nightly_reference(self, model, *, width, correct):
        self.assertEqual(
            select("model_sanity", model),
            {"include": [{"model": model, "ppu_count": width}]},
        )
        policy_path = DEFAULT_POLICY_ROOT / f"models/{model}.yaml"
        policy = _load_yaml(policy_path)
        config = resolve_recipe(
            REPO_ROOT / policy["recipe"], policy_path=policy_path, tier="model_sanity"
        )
        reference_path = (
            REPO_ROOT
            / "test/ppu/golden"
            / f"accuracy_{config['golden_model_key']}_890p.json"
        )
        reference = json.loads(reference_path.read_text())
        stage = next(
            stage
            for stage in policy["tiers"]["model_sanity"]["stages"]
            if stage["kind"] == "evalscope"
        )
        self.assertEqual(config["hf_model_id"], reference["checkpoint"])
        self.assertEqual(config["ppu_count"], reference["serving"]["ppu_count"])
        self.assertEqual(stage["dataset"], reference["dataset"]["dataset_id"])
        self.assertEqual(stage["generation"], reference["generation"])
        self.assertEqual(reference["tolerance"], {"mode": "band", "abs": 0.02})
        self.assertEqual(reference["dataset"]["num_expected"], 1319)
        self.assertEqual(reference["score_num"], correct)
        self.assertIsNone(stage["limit"])
        self.assertFalse(config["dummy_weights"])

    def test_policy_switches(self):
        policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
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

        for model, ready_timeout, width in (
            ("glm-5.3", 1350, 8),
            ("glm-5.3-tp4", 1350, 4),
            ("glm-5.3-flash", 1000, 2),
            ("deepseek-v4-flash", 1000, 8),
            ("deepseek-v4-flash-tp8", 1000, 8),
            ("deepseek-v4-pro", 1000, 8),
            ("kimi-k2.6", 1000, 8),
            ("minimax-m3", 1000, 8),
            ("minimax-m3-fp8", 1000, 8),
            ("qwen3.8-27b", 1000, 2),
            ("qwen3.8-flash-next", 1350, 8),
            ("qwen3.8-flash-next-tp4", 1350, 4),
        ):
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
                self.assertEqual((label, timeout), ("fast_full", ready_timeout))
                self.assertEqual(config["ppu_count"], width)
                self.assertIn("dummy", config["flags"])
                self.assertNotIn("--json-model-override-args", config["flags"])
                probes.assert_called_once()
                self.assertIsNone(result["layer_override"])
                self.assertNotIn("fallback_reason", result)

    def test_model_sanity_startup_budget_accounts_for_slow_weight_loads(self):
        for model, width, expected_timeout, board in (
            ("glm-5.3-flash", 2, 6600, "ZW-M890P"),
            ("minimax-m3", 8, 6600, "ZW-M890P"),
            ("minimax-m3-fp8", 8, 6600, "ZW-M890P"),
            ("deepseek-v4-pro", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash-tp8", 8, 6000, "ZW-M890P"),
            ("deepseek-v4-flash-810e-w8a8", 8, 6000, "OAM-810E"),
            ("kimi-k2.6", 8, 6000, "ZW-M890P"),
            ("glm-5.3", 8, 6600, "ZW-M890P"),
            ("glm-5.3-tp4", 4, 6600, "ZW-M890P"),
            ("qwen3.8-flash-next", 8, 5100, "ZW-M890P"),
            ("qwen3.8-flash-next-tp4", 4, 5100, "ZW-M890P"),
            ("qwen3.8-27b-810e-bf16", 1, 2400, "OAM-810E"),
        ):
            env = {
                "PPU_CI_BOARD": board,
                "RECIPE_PPU_COUNT": str(width),
            }
            if board == "OAM-810E":
                # Non-default 810E variants resolve weights through PPU_CI_HF_CACHE_ROOT.
                use_cache_ref = True
            else:
                use_cache_ref = False
            with (
                self.subTest(model=model),
                tempfile.TemporaryDirectory() as temp,
            ):
                run_env = dict(env)
                if use_cache_ref:
                    run_env["PPU_CI_HF_CACHE_ROOT"] = temp
                else:
                    run_env["PPU_RECIPE_CONTAINER_MODEL"] = temp
                with (
                    patch.dict(os.environ, run_env, clear=False),
                    patch("recipe_runner.RESULTS", Path(temp) / "results"),
                    patch(
                        "recipe_runner.cached_model_path",
                        return_value=(temp, "a" * 40),
                    ) as mock_cache,
                    patch(
                        "recipe_runner.server",
                        side_effect=RuntimeError("stop at launch"),
                    ) as launch,
                ):
                    with self.assertRaisesRegex(RuntimeError, "stop at launch"):
                        run(
                            DEFAULT_POLICY_ROOT / f"models/{model}.yaml",
                            "model_sanity",
                            0,
                        )
                    if use_cache_ref:
                        mock_cache.assert_called_once()
                    else:
                        mock_cache.assert_not_called()
                    config, tier, _, timeout = launch.call_args.args
                    self.assertEqual(
                        (tier, timeout), ("model_sanity", expected_timeout)
                    )
                    self.assertNotIn("dummy", config["flags"])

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
                run(DEFAULT_POLICY_ROOT / "models/qwen3.8-27b.yaml", "fast_sanity", 0)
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

    def test_kimi_snapshot_accepts_only_complete_tiktoken_metadata(self):
        repo_id = "T-HEAD/Kimi-K2.6-MXFP4-FP8"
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

    def test_deepseek_attention_parallelism_uses_eight_devices(self):
        policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                resolved = resolve_recipe(recipe, policy_path=policy, tier=tier)
                self.assertEqual(resolved["ppu_count"], 8)
                flags = resolved["flags"]
                for name, value in (
                    ("--attn-dp-size", "8"),
                    ("--moe-a2a-backend", "deepep"),
                    ("--deepep-mode", "auto"),
                ):
                    self.assertEqual(flags[flags.index(name) + 1], value)
                self.assertEqual(
                    resolved["server_env"],
                    {
                        "DG_USE_MOE_DYNAMIC_TILE": "1",
                        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
                    },
                )
                page_size = int(flags[flags.index("--page-size") + 1])
                chunk_size = int(flags[flags.index("--chunked-prefill-size") + 1])
                self.assertEqual(chunk_size % (8 * page_size), 0)

    def test_deepseek_tp8_uses_same_checkpoint_and_paged_short_prefill(self):
        policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-tp8.yaml"
        recipe = REPO_ROOT / _load_yaml(policy)["recipe"]
        default_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        for tier in ("fast_sanity", "model_sanity"):
            with self.subTest(tier=tier):
                resolved = resolve_recipe(recipe, policy_path=policy, tier=tier)
                default = resolve_recipe(recipe, policy_path=default_policy, tier=tier)
                self.assertEqual(resolved["preset"], "tp8")
                self.assertEqual(resolved["ppu_count"], 8)
                self.assertEqual(resolved["hf_model_id"], default["hf_model_id"])
                self.assertNotEqual(resolved["config_digest"], default["config_digest"])
                sparse_prefill = "SGLANG_OPT_FLASHMLA_SPARSE_PREFILL"
                self.assertEqual(
                    resolved["server_env"],
                    {
                        "DG_USE_MOE_DYNAMIC_TILE": "1",
                        "HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000",
                        sparse_prefill: "0",
                    },
                )
                self.assertNotIn(sparse_prefill, default["server_env"])
                flags = resolved["flags"]
                self.assertEqual(flags[flags.index("--tp-size") + 1], "8")
                for flag in (
                    "--attn-dp-size",
                    "--enable-dp-lm-head",
                    "--moe-a2a-backend",
                    "--deepep-mode",
                    "--moe-dense-tp-size",
                    "--dist-timeout",
                    "--watchdog-timeout",
                ):
                    self.assertNotIn(flag, flags)

    def test_required_parser_fails_if_runtime_unavailable(self):
        with patch("ppu_recipe._build_sglang_serve_parser", side_effect=ImportError):
            with self.assertRaises(ValidationError):
                validate_paths(
                    [REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"],
                    sglang_parser_mode="required",
                )

    def test_resolve_recipe_reports_enabled_features(self):
        dsv4_recipe = REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        dsv4_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        dsv4_tp8_policy = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-tp8.yaml"
        glm_recipe = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_policy = DEFAULT_POLICY_ROOT / "models/glm-5.3.yaml"

        self.assertEqual(
            resolve_recipe(dsv4_recipe, policy_path=dsv4_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            ["deepep"],
        )
        self.assertEqual(
            resolve_recipe(
                dsv4_recipe, policy_path=dsv4_tp8_policy, tier="model_sanity"
            )["enabled_features"],
            [],
        )
        self.assertEqual(
            resolve_recipe(glm_recipe, policy_path=glm_policy, tier="fast_sanity")[
                "enabled_features"
            ],
            [],
        )

    def test_checked_in_recipe_matrix_doc_is_up_to_date(self):
        expected = render_ci_matrix_markdown()
        self.assertTrue(DEFAULT_MATRIX_DOC.is_file())
        actual = DEFAULT_MATRIX_DOC.read_text(encoding="utf-8")
        self.assertEqual(
            actual,
            expected,
            "test/ppu/README.md is out of date; regenerate with: "
            "python3 -B scripts/ci/ppu/ppu_recipe.py render-matrix --output test/ppu/README.md",
        )
        self.assertEqual(_scan_text(actual, context="test/ppu/README.md"), [])
        self.assertIn("## PR CI (`fast_sanity`)", actual)
        self.assertIn("## Nightly CI (`model_sanity`)", actual)
        self.assertIn("`default` (none)", actual)
        self.assertIn("`deepep`", actual)

        fast_section, nightly_section = actual.split(
            "## Nightly CI (`model_sanity`)", 1
        )
        for entry in select("fast_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", fast_section)
        for entry in select("model_sanity", "")["include"]:
            self.assertIn(f"[`{entry['model']}`]", nightly_section)

    def test_render_matrix_uses_enforced_accuracy_band(self):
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

        self.assertEqual(actual, DEFAULT_MATRIX_DOC.read_text(encoding="utf-8"))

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
                [
                    "bash",
                    str(launcher),
                    "--prepare",
                ],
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
            backend = workspace / ".ppu-infra/cluster-run/scripts"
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
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
            (backend / "stage-source.sh").write_text(
                f'STAGE_TARBALL="{staging_mount}/${{GITHUB_RUN_ID}}-${{GITHUB_RUN_ATTEMPT}}/${{JOB_NAME}}/source.tar.gz"\n',
                encoding="utf-8",
            )
            (tools / "git").write_text(
                f"#!/bin/bash\necho {CI_INFRA_PIN}\n", encoding="utf-8"
            )
            (tools / "git").chmod(0o700)
            captured_path = root / "captured-env.json"
            (scripts / "run_recipe_cluster.sh").write_text(
                "#!/usr/bin/env bash\n"
                f"{sys.executable} -c 'import json, os, sys; "
                'open(sys.argv[1], "w").write(json.dumps({"argv": sys.argv[2:], "env": {k: os.environ.get(k) for k in '
                '("PPU_CI_K8S_HOST_SCRATCH_ROOT", "PPU_CI_PRIVATE_RESULTS_ROOT", '
                '"PPU_CI_K8S_PRIVATE_WORKER_ROOT", "PPU_CI_K8S_LOADED_CONFIG_SHA256")}}))\' '
                f'"{captured_path}" "$@"\n',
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
            self.assertEqual(captured["argv"], ["--prepare"])
            self.assertEqual(
                captured["env"]["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained)
            )
            self.assertEqual(
                captured["env"]["PPU_CI_PRIVATE_RESULTS_ROOT"], str(env_archive)
            )
            self.assertEqual(
                captured["env"]["PPU_CI_K8S_PRIVATE_WORKER_ROOT"], "/worker/retained"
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
            self.assertEqual(captured["argv"], ["--prepare"])
            self.assertEqual(
                captured["env"]["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained)
            )
            self.assertEqual(
                captured["env"]["PPU_CI_PRIVATE_RESULTS_ROOT"], str(cfg_archive)
            )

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
            self.assertEqual(captured["argv"], ["--prepare"])
            self.assertEqual(
                captured["env"]["PPU_CI_K8S_HOST_SCRATCH_ROOT"], str(retained)
            )
            self.assertEqual(
                captured["env"]["PPU_CI_PRIVATE_RESULTS_ROOT"], str(retained)
            )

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
            old_run = retained / "sglang-for-sail/770-1/fast_sanity/qwen3.8-27b"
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
                            "model": "qwen3.8-27b",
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
                "MODEL_KEY": "qwen3.8-27b",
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
                / "sglang/logs/sglang-for-sail/12345-2/aaaaaaaaaaaa/fast_sanity/qwen3.8-27b"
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
        injected = "/" + "nas" + "_aisw/fixture " + ".".join(("10", "4", "5", "6"))
        for model, width, tampered in (
            ("glm-5.3", 8, False),
            ("glm-5.3-tp4", 4, False),
            ("deepseek-v4-flash", 8, False),
            ("deepseek-v4-flash-tp8", 8, False),
            ("deepseek-v4.1-flash", 8, False),
            ("qwen3.8-27b", 2, False),
            ("qwen3.8-flash-next-tp4", 4, False),
            ("glm-5.3", 8, True),
        ):
            with (
                self.subTest(model=model, tampered=tampered),
                tempfile.TemporaryDirectory() as temp,
            ):
                result = dict(fast_result(), model=model)
                root = Path(temp)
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
                shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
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
                    "TIER": "fast_sanity",
                    "MODEL_KEY": model,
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
                    "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
                    "PPU_CI_DSV4_FLASH_MODEL_REVISION": "d" * 40,
                    "EXPECTED_REVISION": {
                        "glm-5.3": "c" * 40,
                        "glm-5.3-tp4": "c" * 40,
                        "deepseek-v4-flash": "d" * 40,
                        "deepseek-v4-flash-tp8": "d" * 40,
                    }.get(model, ""),
                    "PPU_CI_K8S_RUNTIME_DIGEST": "registry.internal/team/sglang"
                    + result["runtime_image"],
                    "INJECTED_FIXTURE": injected,
                }

                def simulate(outputs, worker_env, job_log_dir):
                    self.assertEqual(
                        f"{outputs['nnodes']}/{outputs['nproc_per_node']}/{outputs['node_selector']}",
                        f"0/{width}/board-type=ZW-M890P",
                    )
                    self.assertEqual(
                        worker_env["PPU_CI_HF_CACHE_ROOT"], str(root / "cache")
                    )
                    self.assertEqual(worker_env["MODEL_KEY"], model)
                    self.assertEqual(worker_env["RECIPE_PPU_COUNT"], str(width))
                    self.assertEqual(
                        worker_env.get("PPU_CI_HF_MODEL_REVISION", ""),
                        export_env["EXPECTED_REVISION"],
                    )
                    worker_art = Path(worker_env["PPU_CI_WORKER_ARTIFACT_DIR"])
                    (worker_art / "results").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(
                        workspace / "fixture.json", worker_art / "results/summary.json"
                    )
                    (job_log_dir / "pod-status.json").write_text(
                        kube_content, encoding="utf-8"
                    )
                    (job_log_dir / "submit.log").write_text(
                        injected + "\n", encoding="utf-8"
                    )
                    (job_log_dir / "monitor.log").write_text(
                        injected + "\n", encoding="utf-8"
                    )
                    return "success", "succeeded"

                prep_proc, outputs, fin_proc, job_summary = _run_prepare_then_finalize(
                    scripts,
                    workspace,
                    export_env,
                    simulate_cluster=simulate,
                    queue_seconds="7",
                )
                artifact = workspace / "ppu-public/recipe.json"
                self.assertEqual(
                    prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
                )
                self.assertFalse((workspace / ".ppu-infra").exists())
                self.assertIn(f"::add-mask::{retained}", prep_proc.stdout)
                self.assertIn(
                    "::add-mask::registry.internal/team/sglang", prep_proc.stdout
                )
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
                        / "sglang/logs/sglang-for-sail/12-1/aaaaaaaaaaaa/fast_sanity"
                        / model
                        / "index.json"
                    )
                    self.assertTrue(archived_index.is_file())

    def test_cluster_transport_separates_scratch_from_external_archive_root(self):
        with tempfile.TemporaryDirectory() as temp:
            result = dict(fast_result(), model="qwen3.8-27b")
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
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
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
                "MODEL_KEY": "qwen3.8-27b",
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
                (job_log_dir / "pod-status.json").write_text(
                    kube_content, encoding="utf-8"
                )
                return "success", "succeeded"

            prep_proc, outputs, fin_proc, job_summary = _run_prepare_then_finalize(
                scripts,
                workspace,
                export_env,
                simulate_cluster=simulate,
                queue_seconds="3",
            )
            self.assertEqual(
                prep_proc.returncode, 0, prep_proc.stdout + prep_proc.stderr
            )
            self.assertEqual(fin_proc.returncode, 0, fin_proc.stdout + fin_proc.stderr)
            self.assertEqual(len(list(scratch.glob("cluster.*/launcher.log"))), 1)
            self.assertEqual(list(archive.glob("cluster.*")), [])
            archived_dir = (
                archive
                / "sglang/logs/sglang-for-sail/42-1/aaaaaaaaaaaa/fast_sanity/qwen3.8-27b"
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
                / "sglang/logs/sglang-for-sail/45014946019-1/fast_sanity/qwen3.8-27b"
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
            legacy_dir = root / "sglang-for-sail/45014946019-1/fast_sanity/qwen3.8-27b"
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
                        "model": "qwen3.8-27b",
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
                    outside_model = outside / "qwen3.8-27b"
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
                        (run_dir / "fast_sanity/qwen3.8-27b").symlink_to(outside_model)
                    elif link_level == "index":
                        model_dir = run_dir / "fast_sanity/qwen3.8-27b"
                        model_dir.mkdir(parents=True)
                        (model_dir / "index.json").symlink_to(
                            outside_model / "index.json"
                        )
                        (model_dir / "launcher.log").write_text(
                            "ImagePullBackOff failed to pull image\n"
                        )
                    else:
                        model_dir = run_dir / "fast_sanity/qwen3.8-27b"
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
                    model_dir = root / layout / "775-1/fast_sanity/qwen3.8-27b"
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
            legacy_dir = fallback / "sglang-for-sail/774-1/fast_sanity/qwen3.8-27b"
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
                        "model": "qwen3.8-27b",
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
        # PEP 440 versions like 0.5.23.post1 and 2.13.0 must remain accepted, while
        # bare IPv4 dotted quads and local suffixes containing domains/IPv4s must fail closed.
        for ok_ver in ("0.5.23+sail", "0.5.23.post1", "2.13.0"):
            with self.subTest(ok_ver=ok_ver):
                validate({**base, "runtime_versions": {"sglang": ok_ver}})
        for bad_ver in (
            "0.5.23+registry.internal",
            "0.5.23+10.1.2.3",
            "0.5.23+corp.example.com",
            "10.20.30.40",
            "192.168.1.1",
            "10.20.30.40+sail",
        ):
            with self.subTest(bad_ver=bad_ver):
                with self.assertRaises(ValueError):
                    validate({**base, "runtime_versions": {"sglang": bad_ver}})
        container_src = (REPO_ROOT / "scripts/ci/ppu/recipe_container.sh").read_text(
            encoding="utf-8"
        )
        safe_re = re.search(
            r"SAFE_VERSION_RE\s*=\s*re\.compile\(\s*r\"([^\"]+)\"\s*\)",
            container_src,
        )
        base_re = re.search(
            r"BASE_VERSION_RE\s*=\s*re\.compile\(\s*r\"([^\"]+)\"\s*\)",
            container_src,
        )
        self.assertIsNotNone(safe_re)
        self.assertIsNotNone(base_re)
        safe_pat = re.compile(safe_re.group(1))
        base_pat = re.compile(base_re.group(1))
        self.assertIsNotNone(safe_pat.fullmatch("0.5.23+sail"))
        self.assertIsNotNone(base_pat.fullmatch("2.13.0"))
        for bad_ip_ver in ("10.20.30.40", "10.20.30.40+sail"):
            self.assertIsNone(safe_pat.fullmatch(bad_ip_ver))
            self.assertIsNone(base_pat.fullmatch(bad_ip_ver.split("+", 1)[0]))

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
            root = Path(temp)
            workspace = root / "checkout"
            staging = root / "staging"
            retained = root / "retained"
            tools = root / "bin"
            backend = workspace / ".ppu-infra/cluster-run/scripts"
            for folder in (staging, retained, tools, backend):
                folder.mkdir(parents=True)
            scripts = workspace / "scripts/ci/ppu"
            shutil.copytree(REPO_ROOT / "scripts/ci/ppu", scripts)
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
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
                "MODEL_KEY": "qwen3.8-27b",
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
                    workspace / "versions.json", worker_art / "runtime-versions.json"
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
        for job_name in ("recipe-sanity", "recipe-sanity-810e"):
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
        for secret_key in expected_secrets:
            self.assertEqual(
                str(call_secrets[secret_key].get("required", "")).lower(), "false"
            )
            self.assertEqual(
                pr_fast_secrets[secret_key], f"${{{{ secrets.{secret_key} }}}}"
            )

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
            "${{ inputs.tier == 'fast_sanity' && 8 || 4 }}",
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 135 || 360 }}",
        )
        strategy_810e = workflow["jobs"]["recipe-sanity-810e"]["strategy"]
        self.assertEqual(
            strategy_810e["max-parallel"],
            "${{ inputs.tier == 'fast_sanity' && 4 || 2 }}",
        )
        self.assertEqual(
            workflow["jobs"]["recipe-sanity-810e"]["timeout-minutes"],
            "${{ inputs.tier == 'fast_sanity' && 135 || 360 }}",
        )
        conc_group = workflow["concurrency"]["group"]
        self.assertIn("sglang-ppu-nightly-m890", conc_group)
        self.assertIn("sglang-ppu-nightly-810e", conc_group)
        self.assertIn("sglang-ppu-nightly-invalid-", conc_group)
        self.assertIn("recipe-sanity-finish", workflow["jobs"])
        self.assertIn(
            "jobs.recipe-sanity-finish.outputs.result",
            workflow["on"]["workflow_call"]["outputs"]["sanity-result"]["value"],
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

        expected_counts = {"pr-test-ppu.yml": 3, "nightly-test-ppu.yml": 4}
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
    ):
        parser.add_argument(bflag, action="store_true")
    return parser


class PresetCatalogContractTest(unittest.TestCase):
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
        self.assertIn("`Qwen3.8-27B.yaml`", catalog_section)
        self.assertIn("`zhenwu_810e` / 1 / `single_node`", catalog_section)
        self.assertIn("`fp8` (`fp8`)", catalog_section)
        self.assertIn("`bf16_810e` (`bf16`)", catalog_section)
        self.assertIn("`multi_node_ep` (4x8)", catalog_section)
        self.assertIn("`pd_disagg` (prefill)", catalog_section)
        self.assertIn("`pd_disagg` (decode)", catalog_section)
        self.assertIn("| — (baseline) |", catalog_section)
        self.assertNotIn("`default` (baseline)", catalog_section)
        self.assertNotIn("| `fast_sanity` |", catalog_section)
        self.assertNotIn("| `model_sanity` |", catalog_section)
        self.assertEqual(ppu_recipe_main(["render-matrix", "--check"]), 0)

    def test_rejects_ci_tier_names_as_preset_slots(self):
        self.assertTrue(
            {"fast_sanity", "model_sanity"}.isdisjoint(ALLOWED_PRESET_SLOTS)
        )
        base = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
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
            shutil.copytree(REPO_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(REPO_ROOT / "test/ppu", head_dir / "test/ppu")

            base_rec_path = base_dir / "test/ppu/recipes/MiniMaxAI/MiniMax-M3.yaml"
            base_rec = _load_yaml(base_rec_path)
            w8a8_args = list(base_rec["variants"]["w8a8_810e"]["extra_args"])
            self.assertEqual(w8a8_args[-2:], ["--mem-fraction-static", "0.9"])
            base_rec["variants"]["w8a8_810e"]["extra_args"] = w8a8_args[:-2]
            dp_ep_preset = copy.deepcopy(base_rec["presets"]["dp_ep_low_latency"])
            base_rec["presets"] = {
                "fast_sanity": {
                    "hardware": "zhenwu_810e",
                    "variants": ["w8a8_810e"],
                    "args": ["--mem-fraction-static", "0.9"],
                },
                "model_sanity": dp_ep_preset,
            }
            base_rec_path.write_text(
                yaml.safe_dump(base_rec, sort_keys=False), encoding="utf-8"
            )

            base_pol_path = (
                base_dir / "test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"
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
            self.assertNotIn(
                "MiniMax-M3.yaml (default, zhenwu_m890, baseline)", diff_md
            )
            self.assertNotIn("policy:minimax-m3-810e-w8a8", diff_md)
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, fast_sanity)", diff_md
            )
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, model_sanity)", diff_md
            )
            self.assertIn(
                "MiniMax-M3.yaml (w8a8_810e, zhenwu_810e, dp_ep_low_latency)", diff_md
            )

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

    def test_glm53_reference_exemplar_expands_all_variants_and_four_scenarios(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        entries = iter_recipe_catalog_entries(glm_path)
        self.assertEqual(
            [(e["variant"], e["preset"], e["hardware"]) for e in entries],
            [
                ("default", None, "zhenwu_m890"),
                ("default", "prefill", "zhenwu_m890"),
                ("default", "decode", "zhenwu_m890"),
                ("default", "decode_ep", "zhenwu_m890"),
                ("default", "pd_prefill", "zhenwu_m890"),
                ("default", "pd_decode", "zhenwu_m890"),
                ("fp8", None, "zhenwu_m890"),
                ("fp8", "prefill", "zhenwu_m890"),
                ("fp8", "decode", "zhenwu_m890"),
                ("fp8", "decode_ep", "zhenwu_m890"),
                ("fp8", "pd_prefill", "zhenwu_m890"),
                ("fp8", "pd_decode", "zhenwu_m890"),
                ("bf16_810e", None, "zhenwu_810e"),
                ("w8a8_810e", None, "zhenwu_810e"),
            ],
        )
        report = validate_paths(
            [glm_path],
            sglang_parser_mode="required",
            parser=_sample_sglang_parser(),
        )
        self.assertTrue(report["parser_checked"])
        self.assertEqual(report["checked_combinations"], 14)

        fp8 = resolve_recipe(glm_path, variant="fp8", preset="decode")
        self.assertEqual(fp8["hardware"], "zhenwu_m890")
        self.assertEqual(fp8["ppu_count"], 8)
        self.assertEqual(
            fp8["hf_model_id"],
            "zai-org/GLM-5.3",
        )
        self.assertEqual(fp8["golden_model_key"], "glm_5_3_fp8")
        self.assertEqual(fp8["served_name"], "glm-5.3-fp8")
        self.assertEqual(
            fp8["enabled_features"], ["tool_calling", "reasoning", "spec_decoding"]
        )

        bf16_810e = resolve_recipe(glm_path, variant="bf16_810e")
        self.assertEqual(bf16_810e["hardware"], "zhenwu_810e")
        self.assertEqual(bf16_810e["ppu_count"], 32)
        self.assertEqual(
            bf16_810e["topology"],
            {"kind": "multi_node_ep", "nodes": 2, "devices_per_node": 16},
        )
        self.assertEqual(
            bf16_810e["hf_model_id"],
            "zai-org/GLM-5.3-BF16",
        )
        self.assertEqual(bf16_810e["golden_model_key"], "glm_5_3_bf16_810e")
        mem_frac = float(
            bf16_810e["flags"][bf16_810e["flags"].index("--mem-fraction-static") + 1]
        )
        self.assertEqual(mem_frac, 0.90)
        # Published GLM-5.3-BF16 checkpoint totals 1,506,664,539,392 bytes (~1.51 TB);
        # 2x16 810E cards leave >=472 GB (64 GiB/card) to >=1,462 GB (96 GiB/card) for KV cache.
        glm53_bf16_total_bytes = 1_506_664_539_392
        static_budget_64gib = bf16_810e["ppu_count"] * 64 * (1024**3) * mem_frac
        self.assertGreater(static_budget_64gib - glm53_bf16_total_bytes, 400 * (10**9))
        self.assertNotIn("--speculative-algorithm", bf16_810e["flags"])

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
        qwen_path = REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            (root / "test/ppu/policy/models/qwen3.8-27b-810e-bf16.yaml").unlink(
                missing_ok=True
            )
            small_bf16 = copy.deepcopy(qwen_doc)
            small_bf16["variants"] = {"default": {"precision": "bf16"}}
            small_bf16["model"]["base_args"] = list(
                qwen_doc["variants"]["default"]["extra_args"]
            )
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
            rec_path = root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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

                pol_810e = _load_yaml(root / "test/ppu/policy/models/qwen3.8-27b.yaml")
                pol_810e["hardware"] = "zhenwu_810e"
                pol_810e["tiers"]["fast_sanity"]["preset"] = "decode"
                pol_810e["tiers"]["fast_sanity"]["pr_default"] = False
                (root / "test/ppu/policy/models/qwen3.8-27b-810e.yaml").write_text(
                    yaml.safe_dump(pol_810e, sort_keys=False)
                )
                validate_policy_structure(pol_810e, context="pol_810e", base_dir=root)
                selected = {
                    m["model"]
                    for m in select("fast_sanity", "", hardware="zhenwu_m890")[
                        "include"
                    ]
                }
                self.assertIn("qwen3.8-27b", selected)
                self.assertNotIn("qwen3.8-27b-810e", selected)
                with self.assertRaisesRegex(
                    ValueError, "targets hardware 'zhenwu_810e'"
                ):
                    select("fast_sanity", "qwen3.8-27b-810e", hardware="zhenwu_m890")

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
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                spoof = _load_yaml(root / "test/ppu/policy/models/qwen3.8-27b.yaml")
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
                    "zai-org/GLM-5.3",
                )

                # Shared-server model_sanity stages must agree on preset.
                bad_ms = _load_yaml(
                    root / "test/ppu/policy/models/deepseek-v4-flash-tp8.yaml"
                )
                bad_ms["tiers"]["model_sanity"]["stages"][1].pop("preset", None)
                with self.assertRaisesRegex(
                    ValidationError, "all shared-server stages must agree on preset"
                ):
                    validate_policy_structure(bad_ms, context="bad_ms", base_dir=root)

    def test_recipe_boundary_and_redaction_counterexamples(self):
        base = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")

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
            ({"SGLANG_MODEL_DIR": "/" + "cpfs/models/demo"}, "matched local_path"),
        ):
            with self.subTest(bad_env=bad_env):
                doc = copy.deepcopy(base)
                doc["model"]["base_env"] = bad_env
                with self.assertRaisesRegex(ValidationError, pattern):
                    validate_serving_recipe_structure(doc, context="bad_env")

    def test_sglang_multinode_ep_and_parallelism_invariants(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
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
            bad["presets"]["decode"]["args"] = bad_single_args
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
        bad_dp["presets"]["decode"]["args"] = [
            "--dp-size",
            "2",
            "--attn-dp-size",
            "2",
        ]
        bad_dp["presets"]["decode"]["topology"]["devices_per_node"] = 16
        with self.assertRaisesRegex(
            ValidationError, "--dp-size .* and --attn-dp-size .* cannot both"
        ):
            validate_serving_recipe_structure(bad_dp, context="bad_dp_attn_dp")

    def test_sglang_mooncake_pd_disagg_and_pr397_1p1d_shape(self):
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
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

        # 2. Positive control for PR #397 migration shape: DeepSeek-V4.1-Flash 4P + 4D 1P1D.
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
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
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            base_pol = _load_yaml(root / "test/ppu/policy/models/glm-5.3.yaml")
            base_pol["tiers"] = {"fast_sanity": base_pol["tiers"]["fast_sanity"]}

            # Add 16-card M890 preset, TP1 M890 preset, and 810E w8a8_int8 variant for selector testing.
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
                "golden_model_key": "glm_5_3_w8a8_int8",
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
                self.assertEqual(len(auto_selected), 14)
                auto_keys = {item["model"] for item in auto_selected}
                for slug in extra_policies:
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
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp1"
                ):
                    select("fast_sanity", "glm-5.3-tp1", hardware="zhenwu_m890")
                with self.assertRaisesRegex(
                    ValueError, "unsupported cluster topology for policy glm-5.3-tp1"
                ):
                    cluster_width(
                        root / "test/ppu/policy/models/glm-5.3-tp1.yaml",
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
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        mxfp4_id = base_glm["ppu"]["hf_model_id"]
        fp8_id = base_glm["variants"]["fp8"]["hf_model_id"]
        mxfp4_asset = base_glm["ppu"]["assets"]["model"]
        fp8_asset = base_glm["variants"]["fp8"]["assets"]["model"]
        fp8_golden = base_glm["variants"]["fp8"]["golden_model_key"]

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
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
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
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")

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
            REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml", preset="decode_ep"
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
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        base_dsv4 = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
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
            shutil.copytree(REPO_ROOT / "test/ppu", workspace / "test/ppu")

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
            out_file.write_text("", encoding="utf-8")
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
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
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
        dsa_omitted_page["presets"]["pd_decode"]["remove_args"] = ["--page-size"]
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
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
        non_dsa_pd = copy.deepcopy(dsv41_doc)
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
        omitted_non_dsa_page["presets"]["pd_decode"]["remove_args"] = ["--page-size"]
        with self.assertRaisesRegex(ValidationError, "--page-size mismatch"):
            validate_serving_recipe_structure(
                omitted_non_dsa_page, context="omitted_non_dsa_page"
            )

        bad_kv_dtype = copy.deepcopy(glm_doc)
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
        glm_path = REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
        glm_doc = _load_yaml(glm_path)

        # 1. Co-located 4P+4D GPU placement: GPUs 4..7 IB map passes; 0..3 IB map fails;
        #    offset single-node TP8 (--base-gpu-id 1) fails validation and Fast Sanity admission.
        colocated_4p4d = copy.deepcopy(glm_doc)
        colocated_4p4d["presets"]["pd_prefill"]["topology"]["devices_per_node"] = 4
        colocated_4p4d["presets"]["pd_prefill"]["tp"] = 4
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
        bad_offset_tp8["presets"]["decode"]["args"] = ["--base-gpu-id", "1"]
        with self.assertRaisesRegex(
            ValidationError,
            "launched local GPU IDs .* exceed topology.devices_per_node",
        ):
            validate_serving_recipe_structure(bad_offset_tp8, context="bad_offset_tp8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            rec_file = root / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            pol_file = root / "test/ppu/policy/models/glm-5.3.yaml"
            rec_doc = _load_yaml(rec_file)
            rec_doc["presets"]["decode"]["args"] = ["--base-gpu-id", "1"]
            rec_file.write_text(yaml.safe_dump(rec_doc, sort_keys=False))
            pol_doc = _load_yaml(pol_file)
            pol_doc["tiers"]["fast_sanity"]["preset"] = "decode"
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
        with patch(
            "ppu_recipe._runtime_prefill_complete_uses_legacy_dp_attention",
            return_value=False,
        ):
            mismatch_alloc = copy.deepcopy(glm_doc)
            mismatch_alloc["presets"]["pd_decode"]["args"].extend(
                ["--disaggregation-decode-allocation-policy", "prefill_complete"]
            )
            with self.assertRaisesRegex(
                ValidationError, "--disaggregation-decode-allocation-policy mismatch"
            ):
                validate_serving_recipe_structure(
                    mismatch_alloc, context="mismatch_alloc"
                )

            bad_prefill_complete = copy.deepcopy(mismatch_alloc)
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
            "--pp-size > 1 .* with --speculative-algorithm 'NEXTN' requires --disaggregation-mode prefill",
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
        # Legacy release/v0.5.23 branch compatibility: ServerArgs without
        # SERVER_ARGS_SECRET_FIELD_NAMES must still build parser and enforce drift checks.
        legacy_sa_mod = SimpleNamespace(
            ServerArgs=SimpleNamespace(
                add_cli_args=lambda p: (
                    p.add_argument("--model-path", dest="model_path"),
                    p.add_argument("--served-model-name", dest="served_model_name"),
                    p.add_argument("--attention-backend", dest="attention_backend"),
                    p.add_argument("--api-key", dest="api_key"),
                    p.add_argument("--admin-api-key", dest="admin_api_key"),
                    p.add_argument("--ssl-ca-certs", dest="ssl_ca_certs"),
                    p.add_argument(
                        "--ssl-keyfile-password", dest="ssl_keyfile_password"
                    ),
                    p.add_argument("--watermark-config", dest="watermark_config"),
                    p.add_argument(
                        "--watermark-default-enabled",
                        dest="watermark_default_enabled",
                    ),
                )
            )
        )
        with patch("ppu_recipe.importlib.import_module", return_value=legacy_sa_mod):
            from ppu_recipe import _build_sglang_serve_parser

            built_parser = _build_sglang_serve_parser()
            self.assertIn("--api-key", built_parser._option_string_actions)
            legacy_report = verify_secret_flag_registry_parity()
            self.assertIn("api_key", legacy_report["secret_dests"])

        legacy_drift_mod = SimpleNamespace(
            ServerArgs=SimpleNamespace(
                add_cli_args=lambda p: (
                    p.add_argument("--api-key", dest="api_key"),
                    p.add_argument(
                        "--hicache-storage-auth-token",
                        dest="hicache_storage_auth_token",
                    ),
                )
            )
        )
        with patch("ppu_recipe.importlib.import_module", return_value=legacy_drift_mod):
            with self.assertRaisesRegex(ValidationError, "sensitive option drift"):
                verify_secret_flag_registry_parity()

        try:
            import sglang.srt.server_args as real_sa
        except ImportError:
            real_sa = None
        if real_sa is not None:
            parity_report = verify_secret_flag_registry_parity()
            self.assertTrue(
                set(getattr(real_sa, "SERVER_ARGS_SECRET_FIELD_NAMES", ())).issubset(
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
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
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
        bad_pp_spec_on["presets"]["decode_ep"]["env"]["SGLANG_ENABLE_PP_SPEC"] = "on"
        with self.assertRaisesRegex(
            ValidationError, "SGLANG_ENABLE_PP_SPEC must be a valid SGLang boolean"
        ):
            validate_serving_recipe_structure(bad_pp_spec_on, context="bad_pp_spec_on")
        ok_pp_spec_one = copy.deepcopy(bad_pp_spec_on)
        ok_pp_spec_one["presets"]["decode_ep"]["env"]["SGLANG_ENABLE_PP_SPEC"] = "1"
        validate_serving_recipe_structure(ok_pp_spec_one, context="ok_pp_spec_one")

        # 6a. PD Decode DCP architecture classification strictly from bound variant checkpoint.
        dsv41_doc = _load_yaml(
            REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4.1-Flash.yaml"
        )
        dsv_dcp = copy.deepcopy(dsv41_doc)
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
        ]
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
        qwen_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
        self.assertFalse(
            _is_mla_model(
                "moonshotai/Kimi-K2.6",
                "Qwen/Qwen3.8-27B",
                [("--attention-backend", "flashmla", False)],
            )
        )
        for logical_model_id in (
            "Qwen/Qwen3.8-27B",
            "moonshotai/Kimi-K2.6",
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
                "checkpoint 'Qwen/Qwen3.8-27B' uses non-MLA KV architecture; "
                "pd_decode --dcp-size > 1 \\(2\\) requires an MLA or hybrid-MLA checkpoint",
            ):
                validate_serving_recipe_structure(
                    qwen_pd_dcp2, context=f"qwen_dcp2_bad:{logical_model_id}"
                )

        # Effective variant hf_model_id overrides ppu.hf_model_id and decides DCP2 admission.
        variant_override_qwen = copy.deepcopy(qwen_pd_base)
        variant_override_qwen["model"]["model_id"] = "moonshotai/Kimi-K2.6"
        variant_override_qwen["ppu"]["hf_model_id"] = "T-HEAD/Kimi-K2.6-MXFP4-FP8"
        variant_override_qwen["variants"]["default"]["hf_model_id"] = "Qwen/Qwen3.8-27B"
        validate_serving_recipe_structure(
            variant_override_qwen, context="variant_override_qwen_dcp1_ok"
        )
        variant_override_qwen_dcp2 = copy.deepcopy(variant_override_qwen)
        vo_args = variant_override_qwen_dcp2["presets"]["pd_decode"]["args"]
        vo_args[vo_args.index("--dcp-size") + 1] = "2"
        with self.assertRaisesRegex(
            ValidationError,
            "checkpoint 'Qwen/Qwen3.8-27B' uses non-MLA KV architecture",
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
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            results_dir = root / "artifacts/results"
            results_dir.mkdir(parents=True)
            model_mount = root / "mounted-model"
            model_mount.mkdir(parents=True)

            qwen_rec_file = root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            qwen_pol_file = root / "test/ppu/policy/models/qwen3.8-27b.yaml"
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
                        resolve_launched_gpu_ids(resolved_pp, context="qwen3.8-27b"),
                        [0, 1],
                    )
                    self.assertEqual(cluster_width(qwen_pol_file, "fast_sanity"), 2)
                    self.assertEqual(
                        select("fast_sanity", "qwen3.8-27b"),
                        {"include": [{"model": "qwen3.8-27b", "ppu_count": 2}]},
                    )
                    self.assertIn(
                        {"model": "qwen3.8-27b", "ppu_count": 2},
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
            dup_pp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            dup_pp_rec["model"]["base_args"] = [
                "--tp-size",
                "2",
                "--pp-size",
                "2",
                "--gpu-id-step",
                "2",
                "--disable-overlap-schedule",
            ]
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
            strided_tp_rec["variants"]["default"]["hardware"] = "zhenwu_m890"
            strided_tp_rec["model"]["base_args"] = [
                "--tp-size",
                "2",
                "--gpu-id-step",
                "2",
            ]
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
                self.assertNotIn("qwen3.8-27b", auto_models)
                with self.assertRaisesRegex(ValueError, "unsupported cluster topology"):
                    select("fast_sanity", "qwen3.8-27b")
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
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
        validate_serving_recipe_structure(glm_doc, context="glm_control")

        # 1. Silent inheritance (omitting any isolated field on a non-default variant) fails closed.
        for missing_field in (
            "assets",
            "hf_model_id",
            "golden_model_key",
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
            ("golden_model_key", glm_doc["ppu"]["golden_model_key"]),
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
        sibling_dup["variants"]["bf16_810e"]["served_name"] = sibling_dup["variants"][
            "fp8"
        ]["served_name"]
        with self.assertRaisesRegex(
            ValidationError,
            r"served_name.*duplicates variant '(?:fp8|bf16_810e)'",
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
            blk.pop("golden_model_key", None)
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
        with self.assertRaisesRegex(
            ValidationError, r"hf_model_id.*duplicates default/top-level value"
        ):
            validate_serving_recipe_structure(fallback_hf, context="fallback_dup_hf")

        exempt_collision = copy.deepcopy(glm_doc)
        exempt_collision["variants"]["fp8"]["allow_shared_fields"] = [
            "served_name",
            "assets",
        ]
        exempt_collision["variants"]["bf16_810e"]["served_name"] = exempt_collision[
            "variants"
        ]["fp8"]["served_name"]
        with self.assertRaisesRegex(
            ValidationError, r"bf16_810e\.served_name.*duplicates variant 'fp8'"
        ):
            validate_serving_recipe_structure(
                exempt_collision, context="exempt_collision"
            )

    def test_multivariant_assets_map_runtime_collision_isolation(self):
        glm_doc = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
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
                            "glm-5.3-bf16": "/models/./glm-5.3-fp8/",
                        }
                    },
                    sort_keys=False,
                )
            )
            for vname in ("default", "fp8", "bf16_810e"):
                with self.assertRaisesRegex(
                    ValidationError, r"assets_map resolves model asset.*colliding with"
                ):
                    resolve_recipe(
                        rec_path, variant=vname, assets_map_path=colliding_map
                    )

            # Symlink aliases on disk also collide.
            real_fp8 = tmp_dir / "real_fp8"
            real_fp8.mkdir()
            sym_bf16 = tmp_dir / "sym_bf16"
            sym_bf16.symlink_to(real_fp8)
            sym_map = tmp_dir / "symlink_assets.yaml"
            sym_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": str(real_fp8),
                        "glm-5.3-bf16": str(sym_bf16),
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError, r"assets_map resolves model asset.*colliding with"
            ):
                resolve_recipe(rec_path, variant="bf16_810e", assets_map_path=sym_map)

            # 2. Distinct paths pass as positive control.
            distinct_map = tmp_dir / "distinct_assets.yaml"
            distinct_map.write_text(
                yaml.safe_dump(
                    {
                        "glm-5.3-mxfp4": "/models/glm-5.3-mxfp4",
                        "glm-5.3-fp8": "/models/glm-5.3-fp8",
                        "glm-5.3-bf16": "/models/glm-5.3-bf16",
                    },
                    sort_keys=False,
                )
            )
            res_bf16 = resolve_recipe(
                rec_path, variant="bf16_810e", assets_map_path=distinct_map
            )
            self.assertEqual(
                res_bf16["argv"][res_bf16["argv"].index("--model-path") + 1],
                "/models/glm-5.3-bf16",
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
                        "glm-5.3-bf16": "/models/bf16",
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
                        "glm-5.3-bf16": "/models/shared/",
                    },
                    sort_keys=False,
                )
            )
            with self.assertRaisesRegex(
                ValidationError,
                r"bf16_810e: assets_map resolves.*colliding with variant 'fp8'",
            ):
                resolve_recipe(
                    exempt_path, variant="bf16_810e", assets_map_path=shared_collide_map
                )

    def test_stray_serving_recipe_scan_blocks_wild_copies_and_allows_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            (root / "configs").mkdir()
            (root / "configs/other.yaml").write_text(
                "schema_version: custom/v1\nfoo: bar\n", encoding="utf-8"
            )
            valid_recipe = (root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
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

                stray = root / "test/ppu/candidate_case/light_perf/Qwen3.8-27B.yaml"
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
                    ("test/ppu/recipes/Qwen/Stray.yml", valid_recipe),
                    ("test/ppu/recipes/Qwen/.hidden.yaml", escaped_recipe),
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
            shutil.copytree(REPO_ROOT / "test/ppu", base_dir / "test/ppu")
            shutil.copytree(REPO_ROOT / "test/ppu", head_dir / "test/ppu")

            self.assertEqual(
                render_resolved_diff_markdown(
                    base_root=base_dir,
                    head_root=head_dir,
                    only_when_changed=True,
                    include_signoff_hint=True,
                ),
                "",
            )

            qwen_head = head_dir / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
            qwen_doc = _load_yaml(qwen_head)
            qwen_doc["ppu"]["topology"]["devices_per_node"] = 4
            qwen_doc["ppu"]["external_env"] = ["SGLANG_NSA_DUAL_STREAM"]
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

            qwen_pol_head = head_dir / "test/ppu/policy/models/qwen3.8-27b.yaml"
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
            self.assertIn("test/ppu/recipes/Qwen/Qwen3.8-27B.yaml", diff_md)
            self.assertIn("--tp-size 2", diff_md)
            self.assertIn("--tp-size 4", diff_md)
            self.assertIn("+ SGLANG_NSA_DUAL_STREAM=1", diff_md)
            self.assertIn("`—` -> `model_sanity`", diff_md)
            self.assertIn("### Model Recipe Sign-off Checklist", diff_md)

            meta_head = root / "meta_head"
            shutil.copytree(REPO_ROOT / "test/ppu", meta_head / "test/ppu")
            glm_meta = meta_head / "test/ppu/recipes/zai-org/GLM-5.3.yaml"
            glm_doc = _load_yaml(glm_meta)
            glm_doc["notes"] = (glm_doc.get("notes", "") + " Updated note.").strip()
            glm_meta.write_text(yaml.safe_dump(glm_doc, sort_keys=False))
            meta_md = render_resolved_diff_markdown(
                base_root=base_dir,
                head_root=meta_head,
                only_when_changed=True,
            )
            self.assertIn("_No resolved argv, env, or tier changes", meta_md)

            git_repo = root / "git_repo"
            shutil.copytree(REPO_ROOT / "test/ppu", git_repo / "test/ppu")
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
            shutil.copy2(qwen_head, git_repo / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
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
            shutil.copytree(REPO_ROOT / "test/ppu", leak_base / "test/ppu")
            qwen_leak = leak_base / "test/ppu/recipes/Qwen/10.24.3.8.yaml"
            qwen_leak.write_text(
                (leak_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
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
            cred_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
            cred_rec["ppu"]["served_name"] = fake_cred
            cred_rec["variants"]["default"]["served_name"] = fake_cred
            cred_rec["variants"]["fp8"]["served_name"] = fake_cred
            with self.assertRaisesRegex(ValidationError, "redacted") as cred_ctx:
                validate_serving_recipe_structure(cred_rec, context="cred_leak")
            self.assertNotIn(fake_cred, str(cred_ctx.exception))

            cred_cli = root / "cred_cli"
            shutil.copytree(REPO_ROOT / "test/ppu", cred_cli / "test/ppu")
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
                (stray_root / "test/ppu/recipes/Qwen").mkdir(parents=True)
                (stray_root / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").write_text(
                    (REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml").read_text(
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
            sib_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
            sib_rec["variants"][long_pat] = copy.deepcopy(sib_rec["variants"]["fp8"])
            sib_rec["variants"][long_pat]["served_name"] = sib_rec["variants"]["fp8"][
                "served_name"
            ]
            with self.assertRaises(ValidationError) as sib_ctx:
                validate_serving_recipe_structure(sib_rec, context="sib_cred")
            self.assertNotIn("11ABCDEF", str(sib_ctx.exception))
            self.assertNotIn(long_pat, _redact_error_text(str(sib_ctx.exception)))

            sk_token = "sk-proj-REVIEW_ONLY_12345678901234567890"
            for flag_pair in (["--api-key", sk_token], [f"--api-key={sk_token}"]):
                auth_rec = _load_yaml(
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
            shutil.copytree(REPO_ROOT / "test/ppu", auth_base / "test/ppu")
            qwen_auth = auth_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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

            env_rec = _load_yaml(REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml")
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
            shutil.copytree(REPO_ROOT / "test/ppu", admin_base / "test/ppu")
            qwen_admin = admin_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
            bad_yaml_path = admin_base / "test/ppu/recipes/Qwen/BrokenSecret.yaml"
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
            shutil.copytree(REPO_ROOT / "test/ppu", token_base / "test/ppu")
            qwen_tok = token_base / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
                    REPO_ROOT / "test/ppu/recipes/Qwen/Qwen3.8-27B.yaml"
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
        base_glm = _load_yaml(REPO_ROOT / "test/ppu/recipes/zai-org/GLM-5.3.yaml")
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
                shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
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
        default_fast = select("fast_sanity", "")["include"]
        core_810e = [item for item in default_fast if item.get("board") == "OAM-810E"]
        self.assertEqual(
            core_810e,
            [
                {
                    "model": "kimi-k2.6-810e-w4a8",
                    "ppu_count": 8,
                    "board": "OAM-810E",
                },
                {
                    "model": "qwen3.8-27b-810e-bf16",
                    "ppu_count": 1,
                    "board": "OAM-810E",
                },
            ],
        )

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
            changed_files=["test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"],
        )["include"]
        self.assertIn(
            {"model": "minimax-m3-810e-w8a8", "ppu_count": 16, "board": "OAM-810E"},
            by_policy,
        )
        by_golden = select(
            "fast_sanity",
            "",
            changed_files=[
                "test/ppu/golden/accuracy_qwen3.8_flash_next_bf16_810e.json"
            ],
        )["include"]
        self.assertIn(
            {
                "model": "qwen3.8-flash-next-810e-bf16",
                "ppu_count": 4,
                "board": "OAM-810E",
            },
            by_golden,
        )

        # Explicit model_filter or include_all_810e=True exposes all 7 fast_sanity 810E policies.
        all_fast_810e = [
            item
            for item in select("fast_sanity", "", include_all_810e=True)["include"]
            if item.get("board") == "OAM-810E"
        ]
        self.assertEqual(len(all_fast_810e), 7)
        self.assertEqual(
            select("fast_sanity", "deepseek-v4.1-flash-810e-w8a8"),
            {
                "include": [
                    {
                        "model": "deepseek-v4.1-flash-810e-w8a8",
                        "ppu_count": 16,
                        "board": "OAM-810E",
                    }
                ]
            },
        )

        # Nightly/model_sanity runs all 19 single-node policies (11 M890 + 8 810E).
        all_nightly = select("model_sanity", "")["include"]
        self.assertEqual(len(all_nightly), 19)
        self.assertEqual(
            sum(1 for item in all_nightly if item.get("board") == "OAM-810E"), 8
        )
        self.assertEqual(sum(1 for item in all_nightly if "board" not in item), 11)

        with self.assertRaisesRegex(ValueError, "missing golden_model_key"):
            golden_path_for({"hardware": "zhenwu_810e"})

        # validate_paths rejects >3 pr_default:true 810E policies and non-bool pr_default.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shutil.copytree(REPO_ROOT / "test/ppu", root / "test/ppu")
            fourth = root / "test/ppu/policy/models/minimax-m3-810e-w8a8.yaml"
            fourth_doc = _load_yaml(fourth)
            fourth_doc["tiers"]["fast_sanity"]["pr_default"] = True
            fourth.write_text(yaml.safe_dump(fourth_doc, sort_keys=False))
            extra = root / "test/ppu/policy/models/glm-5.3-flash-810e-w8a8.yaml"
            extra_doc = _load_yaml(extra)
            extra_doc["tiers"]["fast_sanity"]["pr_default"] = True
            extra.write_text(yaml.safe_dump(extra_doc, sort_keys=False))
            with (
                patch("ppu_recipe.REPO_ROOT", root),
                patch("recipe_select.REPO_ROOT", root),
            ):
                with self.assertRaisesRegex(
                    ValidationError,
                    r"at most 3 single-node zhenwu_810e fast_sanity policies",
                ):
                    validate_paths(
                        sorted((root / "test/ppu/policy").rglob("*.yaml")),
                        sglang_parser_mode="skip",
                    )

            bad_bool = copy.deepcopy(fourth_doc)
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
                "model": "qwen3.8-27b-810e-bf16",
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
        validate(base)

        # Reject claiming golden comparison or baseline_established=True while checked-in golden is absent.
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

        # Verify _policy_contract matches resolve_recipe across all registered policies and handles quoted YAML keys.
        import recipe_publish as rp_mod
        from recipe_publish import _policy_contract

        for pol_path in sorted((REPO_ROOT / "test/ppu/policy/models").glob("*.yaml")):
            pol_doc = _load_yaml(pol_path)
            resolved = resolve_recipe(
                REPO_ROOT / pol_doc["recipe"],
                policy_path=pol_path,
                tier=next(iter(pol_doc["tiers"])),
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
                g_file = REPO_ROOT / g_rel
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
            qrec_dir = qroot / "test/ppu/recipes/Qwen"
            qpol_dir.mkdir(parents=True)
            qrec_dir.mkdir(parents=True)
            qpol_path = qpol_dir / "quoted.yaml"
            qrec_path = qrec_dir / "Quoted.yaml"
            qrec_path.write_text(
                "ppu:\n  'golden_model_key': 'qwen3.8_27b_bf16'\nvariants:\n  bf16_810e:\n    precision: bf16\n"
            )
            qpol_path.write_text(
                '\'hardware\': "zhenwu_810e"\nrecipe: test/ppu/recipes/Qwen/Quoted.yaml\nvariant: "bf16_810e"\n'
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
            proc = subprocess.run([sys.executable, "-B", script, *args], check=False)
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
                    REPO_ROOT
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

    def test_810e_dsv4_nightly_only_and_qwen_probe_isolation(self):
        dsv4_recipe = REPO_ROOT / "test/ppu/recipes/deepseek-ai/DeepSeek-V4-Flash.yaml"
        dsv4_810e_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash-810e-w8a8.yaml"
        dsv4_890p_pol = DEFAULT_POLICY_ROOT / "models/deepseek-v4-flash.yaml"
        qwen_810e_pol = DEFAULT_POLICY_ROOT / "models/qwen3.8-27b-810e-bf16.yaml"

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

        qwen_doc = _load_yaml(qwen_810e_pol)
        self.assertEqual(
            qwen_doc["tiers"]["fast_sanity"]["probe"],
            {
                "prompt": "Compute 6 * 7 and reply with the integer only.",
                "max_tokens": 16,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "seed": 42,
            },
        )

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
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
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
                ("kimi-k2.6-810e-w4a8", "OAM-810E", "8", 'shm_size: "128Gi"'),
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
        # Keepalive moved from custom run_backend() in run_recipe_cluster.sh into ci-infra/cluster-run@12efc34a via log_dir.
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
            shutil.copytree(DEFAULT_POLICY_ROOT, workspace / "test/ppu/policy")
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
                (job_log_dir / "pod-status.json").write_text(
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
                "kimi-k2.6",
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
                shutil.copytree(REPO_ROOT / "test/ppu/policy", ws / "test/ppu/policy")
                for scripts_dir in (
                    ws / "scripts/ci/ppu",
                    runner_temp / "ppu-trusted-ci/scripts/ci/ppu",
                ):
                    scripts_dir.mkdir(parents=True)
                    for mod in ("recipe_publish.py", "recipe_diagnostics.py"):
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

        for job_name in ("recipe-sanity", "recipe-sanity-810e"):
            self.assertIn(
                "steps.evidence.outputs.passed == 'true'",
                nightly_wf["jobs"][job_name]["outputs"]["result"],
                job_name,
            )

    @unittest.skipUnless(shutil.which("jq"), "jq is required")
    def test_hardware_filter_selector_plan_and_finish_isolation(self):
        import yaml

        def run_select(*extra_args: str) -> dict:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(REPO_ROOT / "scripts/ci/ppu/recipe_select.py"),
                    *extra_args,
                ],
                cwd=REPO_ROOT,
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
        self.assertEqual(len(m890_items) + len(e810_items), len(all_items))
        with self.assertRaisesRegex(ValueError, "unsupported hardware filter"):
            select("model_sanity", "", hardware="invalid")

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
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()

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
                    "IMAGE_TAG": "v0.5.23-test",
                    "IMAGE_DIGEST": "",
                    "APPROVED_SHA": sha,
                    "PR_HEAD": pr_head,
                    "PR_NUMBER": "",
                    "EVENT_NAME": event_name,
                    "WORKFLOW_REF": workflow_ref,
                    "SKIP_BUILD": "true",
                    "WHEEL_RUN": "",
                    "WHEEL_ID": wheel_id,
                    "GITHUB_RUN_ID": "123",
                    "GITHUB_SHA": sha,
                    "GITHUB_REPOSITORY": "t-head/sglang-for-sail",
                    "GITHUB_OUTPUT": str(out),
                }
                proc = subprocess.run(
                    ["bash", "-c", plan_step],
                    cwd=REPO_ROOT,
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

        # Nightly dispatches reject "all" and invalid pools; blank defaults to zhenwu_m890.
        nightly_refs = (
            "t-head/sglang-for-sail/.github/workflows/nightly-test-ppu.yml@refs/heads/test",
            "t-head/sglang-for-sail/.github/workflows/nightly-dispatch-ppu.yml@refs/heads/sail_ci_cd",
        )
        for bad_hw in ("all", "810e"):
            for ev in ("workflow_dispatch", "schedule"):
                for mf in ("", " , ", "deepseek-v4-flash-810e-w8a8"):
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
        self.assertEqual(e810_out["has_m890"], "false")
        self.assertEqual(e810_out["has_810e"], "true")
        self.assertEqual(json.loads(e810_out["models"])["include"], [])
        self.assertEqual(
            json.loads(e810_out["models_810e"])["include"],
            json.loads(e810_out["all_models"])["include"],
        )

        m890_proc, m890_out = exec_plan("zhenwu_m890")
        self.assertEqual(m890_proc.returncode, 0, m890_proc.stdout + m890_proc.stderr)
        self.assertEqual(m890_out["hardware"], "zhenwu_m890")
        self.assertEqual(m890_out["has_m890"], "true")
        self.assertEqual(m890_out["has_810e"], "false")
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
            model_filter="deepseek-v4-flash-810e-w8a8",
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
        self.assertEqual(pr_disp_out["has_m890"], "true")
        self.assertEqual(pr_disp_out["has_810e"], "true")

        pr_proc, pr_out = exec_plan(
            "", event_name="pull_request_target", pr_head=sha, wheel_id="111"
        )
        self.assertEqual(pr_proc.returncode, 0, pr_proc.stdout + pr_proc.stderr)
        self.assertEqual(pr_out["artifact"], "111")
        self.assertEqual(pr_out["skip_wheel_install"], "false")
        self.assertEqual(pr_out["hardware"], "")
        self.assertEqual(pr_out["has_m890"], "true")
        self.assertEqual(pr_out["has_810e"], "true")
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

        for m_res, e_res, h_m, h_e, exp in (
            ("success", "skipped", "true", "false", "success"),
            ("skipped", "success", "false", "true", "success"),
            ("success", "success", "true", "true", "success"),
            ("success", "failure", "true", "true", "failure"),
            ("success", "cancelled", "true", "true", "cancelled"),
            ("skipped", "skipped", "false", "false", "failure"),
        ):
            with (
                self.subTest(m=m_res, e=e_res),
                tempfile.TemporaryDirectory() as raw_root,
            ):
                out = Path(raw_root) / "out"
                out.write_text("", encoding="utf-8")
                proc = subprocess.run(
                    ["bash", "-c", finish_step],
                    env={
                        **os.environ,
                        "M890_RESULT": m_res,
                        "E810_RESULT": e_res,
                        "HAS_M890": h_m,
                        "HAS_810E": h_e,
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
        shutil.copytree(DEFAULT_POLICY_ROOT, ws / "test/ppu/policy")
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
        (fake_bin / "kubectl").write_text("#!/usr/bin/env bash\nexit 0\n")
        (fake_bin / "kubectl").chmod(0o755)
        retained = root / "retained"
        retained.mkdir(mode=0o700)
        scratch = root / "scratch"
        scratch.mkdir(mode=0o700)
        runner_temp = root / "runner-temp"
        runner_temp.mkdir()
        summary = root / "summary.md"
        gh_out = root / "gha-output"
        run_id = str(9800000 + (os.getpid() % 100000))
        digest_ok = "sha256:" + "a" * 64
        env = {
            **os.environ,
            "PATH": f"{fake_bin}:{os.environ['PATH']}",
            "TIER": "fast_sanity",
            "MODEL_KEY": "glm-5.3",
            "RECIPE_PPU_COUNT": "8",
            "PPU_CI_BOARD": "ZW-M890P",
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
            "PPU_CI_K8S_HOST_SCRATCH_ROOT": str(scratch),
            "PPU_CI_GLM53_MODEL_REVISION": "c" * 40,
            "PPU_CI_SOURCE_SHA": source_sha,
            "PPU_CI_JIT_ROOT": str(root / "jit"),
            "PPU_CI_HF_CACHE_ROOT": str(root / "cache"),
        }
        return ws, runner_temp, gh_out, env, run_id

    def test_finalize_fails_closed_on_log_dir_or_context_removal_failure_and_cleans_local_tarball(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, gh_out, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            local_tarball = Path(f"/tmp/source-{run_id}-1.tar.gz")
            try:
                # 1) Normal run cleans log_dir, context_file, and /tmp/source-*.tar.gz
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
                (log_dir / job_name / "pod-status.json").write_text(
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
                local_tarball.write_text("leftover-local-tar", encoding="utf-8")

                # Make runner_temp read-only so rm -rf "$log_dir" & rm -f "$context_file" fail.
                runner_temp.chmod(0o500)
                try:
                    fin_fail = subprocess.run(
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
                self.assertNotEqual(fin_fail.returncode, 0)
                pub = json.loads(
                    (ws / "ppu-public/recipe.json").read_text(encoding="utf-8")
                )
                self.assertEqual(pub["outcome"], "fail")
                self.assertEqual(pub["failure_phase"], "cleanup")
                self.assertFalse(local_tarball.exists())
                from recipe_diagnostics import failure_reason
                from recipe_retention import RETENTION_SUBPATH

                retained = Path(env["PPU_CI_PRIVATE_RESULTS_ROOT"])
                arc_list = list(
                    retained.joinpath(*RETENTION_SUBPATH, f"{run_id}-1").glob(
                        "*/fast_sanity/glm-5.3"
                    )
                )
                self.assertEqual(len(arc_list), 1)
                self.assertEqual(failure_reason(arc_list[0]), "cleanup")
                self.assertEqual(
                    (arc_list[0] / "recipe-phase.txt")
                    .read_text(encoding="utf-8")
                    .strip(),
                    "cleanup",
                )
            finally:
                local_tarball.unlink(missing_ok=True)

    def test_prepare_derives_stage_root_ignoring_legacy_env_and_clears_stale_ppu_public(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, _, _, env, _ = self._setup_cluster_test_env(root, staging)
            runner_temp = Path(env["RUNNER_TEMP"])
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
                "120",
                "timeout --signal=TERM --kill-after=30s 1800s ",
            ),
            (
                "single_fast_exec_timeout",
                {},
                "failed",
                "failure",
                1,
                "120",
                "timeout --signal=TERM --kill-after=30s 1800s ",
            ),
            (
                "model_sanity",
                {"TIER": "model_sanity"},
                "succeeded",
                "success",
                0,
                "330",
                "exec bash /workspace/source/scripts/ci/ppu/run_recipe_pod.sh",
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
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as raw_root:
                root = Path(raw_root).resolve()
                staging = root / "staging"
                staging.mkdir(mode=0o700)
                ws, runner_temp, _, env, _ = self._setup_cluster_test_env(root, staging)
                fake_bin = root / "bin"
                shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
                shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
                outputs = _parse_github_output(Path(env["GITHUB_OUTPUT"]))
                if exp_queue_min is None:
                    self.assertNotEqual(prep.returncode, 0)
                    self.assertNotIn("ready", outputs)
                    continue
                self.assertEqual(prep.returncode, 0, prep.stdout + prep.stderr)
                self.assertEqual(outputs["timeout_minutes"], exp_queue_min)
                self.assertTrue(outputs["command"].startswith(exp_cmd_prefix))

                raw_dir = sorted(
                    Path(env["PPU_CI_K8S_HOST_SCRATCH_ROOT"]).glob("cluster.*")
                )[0]
                log_dir = Path(outputs["log_dir"])
                job_name = "sglang-recipe-timeouttest1234"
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
                    summary.pop("layer_override", None)
                    summary.update(
                        {
                            "eval_s": 16,
                            "bench_s": 1,
                            "gsm8k_count": 1319,
                            "gsm8k_correct": 1278,
                            "gsm8k_score": 0.9689,
                            "golden_score": 0.9689,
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
            ws, runner_temp, _, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            fake_bin = root / "bin"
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
            outputs = _parse_github_output(Path(env["GITHUB_OUTPUT"]))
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
            self.assertIn('"cleanup_verified": true', fin.stdout)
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

    def test_legacy_local_cleanup_failure_preserves_valid_legacy_schema_without_failure_phase(
        self,
    ):
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, _, env_base, _ = self._setup_cluster_test_env(
                root, staging
            )
            fake_bin = root / "bin"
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
            ws, _, gh_out, env, run_id = self._setup_cluster_test_env(root, staging)
            fake_bin = root / "bin"
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ok_proc = subprocess.run(
                ["bash", "-c", pod_cmd],
                cwd=ws,
                env={
                    **env,
                    "PPU_DEADLINE": str(now_s + 2400),
                    "PPU_CI_WORKER_ARTIFACT_DIR": str(pod_art),
                },
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(ok_proc.returncode, 0, ok_proc.stdout + ok_proc.stderr)
            self.assertTrue(pod_marker.exists())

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
            ws, _, gh_out, env, run_id = self._setup_cluster_test_env(root, staging)
            fake_bin = root / "bin"
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, _, gh_out, env, run_id = self._setup_cluster_test_env(root, staging)
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            self.assertEqual(out1["timeout_minutes"], "120")
            self.assertEqual(out1["execution_timeout_minutes"], "")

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
            self.assertEqual(out2["timeout_minutes"], "120")
            self.assertEqual(out2["execution_timeout_minutes"], "")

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
            self.assertEqual(out3["execution_timeout_minutes"], "30")

    def test_interrupted_finalize_cleanup_preserves_logs_and_context_for_retry(self):
        result = dict(fast_result(), model="glm-5.3")
        with tempfile.TemporaryDirectory() as raw_root:
            root = Path(raw_root).resolve()
            staging = root / "staging"
            staging.mkdir(mode=0o700)
            ws, runner_temp, gh_out, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, runner_temp, gh_out, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
            (ws / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws / "wheels").mkdir(parents=True, exist_ok=True)
            (ws / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            fake_bin = root / "bin"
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

        with tempfile.TemporaryDirectory() as raw_root2:
            root2 = Path(raw_root2).resolve()
            staging2 = root2 / "staging"
            staging2.mkdir(mode=0o700)
            ws2, runner_temp2, gh_out2, env2, _ = self._setup_cluster_test_env(
                root2, staging2
            )
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws2 / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws2 / "test/ppu/golden")
            (ws2 / "scripts/ci/ppu/recipe_bundle.py").write_text(
                "# stub\n", encoding="utf-8"
            )
            (ws2 / "wheels").mkdir(parents=True, exist_ok=True)
            (ws2 / "wheels/recipe-manifest.json").write_text(
                json.dumps({"recipe_tree_sha256": fast_result()["recipe_tree_sha256"]}),
                encoding="utf-8",
            )
            fake_bin2 = root2 / "bin"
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
            ws, runner_temp, gh_out, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            fake_bin = root / "bin"
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            (log_dir / job_name / "pod-status.json").write_text(
                json.dumps(snap0), encoding="utf-8"
            )
            (log_dir / job_name / "pod-status-worker-0.json").write_text(
                json.dumps(snap0), encoding="utf-8"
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
                ws, runner_temp, gh_out, env, run_id = self._setup_cluster_test_env(
                    sub_root, staging
                )
                fake_bin = sub_root / "bin"
                shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
                shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, runner_temp, _, env, run_id = self._setup_cluster_test_env(
                root, staging
            )
            fake_bin = root / "bin"
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, _, gh_out, env, run_id = self._setup_cluster_test_env(root, staging)
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, _, gh_out, env, run_id = self._setup_cluster_test_env(root, staging)
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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
            ws, runner_temp, gh_out, env, _ = self._setup_cluster_test_env(
                root, staging
            )
            fake_bin = root / "bin"
            trusted_dir = runner_temp / "ppu-trusted-ci/scripts/ci/ppu"
            trusted_dir.mkdir(parents=True)
            for fn in (ws / "scripts/ci/ppu").glob("*"):
                if fn.is_file():
                    shutil.copy2(fn, trusted_dir / fn.name)
            shutil.copytree(REPO_ROOT / "test/ppu/recipes", ws / "test/ppu/recipes")
            shutil.copytree(REPO_ROOT / "test/ppu/golden", ws / "test/ppu/golden")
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


if __name__ == "__main__":
    unittest.main()

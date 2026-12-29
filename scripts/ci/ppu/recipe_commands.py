# SPDX-License-Identifier: Apache-2.0
"""Build PPU test requests and commands without loading policies or starting workers."""

from __future__ import annotations

import sys
from pathlib import Path


def probe_payload(cfg: dict, *, model: str, fast: bool) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": cfg["prompt"]}],
        "temperature": 0.0,
        "seed": cfg.get("seed", 42),
        "max_tokens": cfg["max_tokens"],
    }
    if fast:
        payload.update(
            (key, cfg[key]) for key in ("temperature", "top_p", "top_k") if key in cfg
        )
    else:
        if "thinking" in cfg:
            if cfg["thinking"] is not None:
                payload["thinking"] = cfg["thinking"]
        else:
            payload["thinking"] = {"type": "disabled"}
        if "chat_template_kwargs" in cfg:
            payload["chat_template_kwargs"] = cfg["chat_template_kwargs"]
    return payload


def eval_task_options(
    stage: dict,
    *,
    model: str,
    api_url: str,
    dataset_options: dict,
    filters: dict,
    dataset_path: str,
    work_dir: Path,
) -> dict:
    """Build the EvalScope options after the runner checks the dataset and golden."""
    return {
        "model": model,
        "api_url": api_url,
        "api_key": "EMPTY",
        "eval_type": "openai_api",
        "datasets": ["gsm8k"],
        "dataset_args": {
            "gsm8k": {
                **dataset_options,
                "filters": filters,
                "dataset_id": dataset_path,
            }
        },
        "generation_config": stage["generation"],
        "eval_batch_size": stage["eval_batch_size"],
        "seed": stage["seed"],
        "limit": stage["limit"],
        "work_dir": str(work_dir),
    }


def bench_argv(
    stage: dict,
    *,
    module_name: str,
    model_path: str,
    tokenizer_path: str,
    served_name: str,
    concurrency: int,
    requests: int,
    output: Path,
    base_url: str | None = None,
    gsp: bool = False,
) -> list[str]:
    """Target the local server or a disaggregated deployment's router."""
    spec = stage["input"]
    shared_prefix = gsp and spec["prefix_length"] > 0
    # The native random reference sends ShareGPT text, including one client
    # warmup request on each invocation. GSP sends pre-tokenized inputs.
    random_text = gsp and not shared_prefix
    endpoint = (
        ["--base-url", base_url]
        if base_url is not None
        else ["--host", "127.0.0.1", "--port", "9985"]
    )
    args = [
        "python3",
        "-I",
        "-B",
        "-m",
        module_name,
        "--backend",
        "sglang",
        *endpoint,
        "--model",
        model_path,
        "--served-model-name",
        served_name,
        "--tokenizer",
        tokenizer_path,
        "--dataset-name",
        "generated-shared-prefix"
        if shared_prefix
        else ("random" if gsp else "random-ids"),
        "--random-input-len",
        str(spec["input_length"]),
        "--random-output-len",
        str(spec["output_length"]),
        "--random-range-ratio",
        str(spec["range_ratio"]),
        "--num-prompts",
        str(requests),
        "--max-concurrency",
        str(concurrency),
        "--warmup-requests",
        "1" if random_text else "0",
        "--seed",
        str(stage["seed"]) if gsp else "42",
        "--ready-check-timeout-sec",
        "0",
        "--output-file",
        str(output),
    ]
    if gsp:
        args += ["--output-details", "--cache-report"]
    # With no shared prefix, use the documented ShareGPT random benchmark.
    # The worker sets HF_HUB_CACHE to its shared offline dataset cache.
    if shared_prefix:
        args += [
            "--tokenize-prompt",
            "--gsp-num-groups",
            "1",
            "--gsp-prompts-per-group",
            str(requests),
            "--gsp-system-prompt-len",
            str(spec["prefix_length"]),
            "--gsp-question-len",
            str(spec["input_length"] - spec["prefix_length"]),
            "--gsp-output-len",
            str(spec["output_length"]),
            "--gsp-range-ratio",
            "1",
            "--gsp-num-turns",
            "1",
            "--gsp-ordered",
        ]
    return args


def chat_bench_argv(
    stage: dict,
    spec: dict,
    *,
    scripts_dir: Path,
    base_url: str,
    tokenizer_path: str,
    shared_path: Path,
    output: Path,
    concurrency: int,
    requests: int,
    suffix_words: int,
) -> list[str]:
    # Make only the CI scripts importable. The benchmark must come from the
    # same installed candidate wheel as the server, not the source checkout.
    return [
        sys.executable,
        "-I",
        "-B",
        "-c",
        "import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
        "runpy.run_module('recipe_runner', run_name='__main__')",
        str(scripts_dir),
        "--chat-bench-worker",
        base_url,
        tokenizer_path,
        str(shared_path),
        str(output),
        str(stage["seed"]),
        str(requests),
        str(concurrency),
        str(spec["input_length"]),
        str(spec["output_length"]),
        str(suffix_words),
    ]


def light_perf_samples(case: dict) -> int:
    threshold = case["threshold"]
    if (
        threshold["metric"] == "steady_state_output_throughput"
        and threshold.get("baseline_established") is False
    ):
        return 3
    return case.get("samples_per_shape", 1)


def light_perf_argv(
    worker_args: list[str], case: dict, *, engine: str, output: Path
) -> list[str]:
    """Append the workload to the selected recipe's benchmark invocation."""
    shape = case["input"]
    samples = light_perf_samples(case)
    # Both benchmarks iterate over the Cartesian product. Keep the measured
    # prefill samples next to their warmup, before moving to the next length.
    prefill = shape["output_len"] == 1
    argv = [
        *worker_args,
        "--batch-size",
        *([str(shape["batch_size"])] * (1 if prefill else samples)),
        "--input-len",
        *(
            str(length)
            for length in shape["input_len"]
            for _ in range(samples if prefill else 1)
        ),
        "--output-len",
        str(shape["output_len"]),
        "--run-name",
        case["id"],
        "--result-filename",
        str(output),
    ]
    if engine == "one_batch_server":
        argv.extend(["--dataset-name", "random-ids"])
    return argv

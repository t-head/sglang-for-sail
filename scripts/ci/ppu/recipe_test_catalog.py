# SPDX-License-Identifier: Apache-2.0
"""Build a small offline catalog for PPU infrastructure tests.

These are test inputs, never templates for production. A few model IDs and policy
keys exercise architecture detection, revision pinning or per-model timeouts.
No sample is read from the checkout's deployment catalog.
"""

import copy
from pathlib import Path

import yaml


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def _variant(width, precision="mxfp4", board="zhenwu_m890", *, name=None):
    variant = {
        "precision": precision,
        "hardware": board,
        "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": width},
        "extra_args": ["--tp-size", str(width), "--mem-fraction-static", "0.8"],
        "extra_env": {},
    }
    if name:
        variant.update(
            assets={"model": name, "tokenizer": name},
            hf_model_id=f"fixture/{name}",
            served_name=name,
        )
    if precision == "w8a8_int8":
        variant["extra_args"] += ["--quantization", "w8a8_int8"]
    return variant


def _recipe(name, width, *, precision="mxfp4", model_id=None, checkpoint=None):
    return {
        "schema_version": "ppu-serving/v1",
        "ppu": {
            "framework": "sglang",
            "visibility": "public",
            "assets": {"model": name, "tokenizer": name},
            "hf_model_id": checkpoint or f"fixture/{name}",
            "served_name": name,
            "topology": {"kind": "single_node", "nodes": 1, "devices_per_node": width},
        },
        "model": {
            "model_id": model_id or f"fixture/{name}",
            "base_args": [],
            "base_env": {},
        },
        "variants": {"default": _variant(width, precision)},
    }


def _light_perf(key, *, server=False, budget=False):
    light = {
        "engine": "one_batch",
        "dummy_weights": True,
        "cases": [
            {
                "id": f"{key}_prefill",
                "input": {
                    "batch_size": 1,
                    "input_len": [4096, 102400],
                    "output_len": 1,
                },
                "threshold": {
                    "metric": "prefill_throughput",
                    "min_tokens_per_s": {4096: 1000, 102400: 500},
                    "allowed_drop_ratio": 0.10,
                },
            },
            {
                "id": f"{key}_decode",
                "input": {
                    "batch_size": 64 if server else 16,
                    "input_len": [4096],
                    "output_len": 1536,
                },
                "threshold": {
                    "metric": "output_throughput"
                    if server
                    else "median_decode_throughput",
                    "min_tokens_per_s": 200,
                    "allowed_drop_ratio": 0.10,
                },
            },
        ],
    }
    if server:
        light["cases"][0]["warmup_per_shape"] = True
        light["cases"][1]["engine"] = "one_batch_server"
    if budget:
        light["kv_cache_tokens"] = 262144
        light["cases"][1]["cache"] = "disabled"
    return light


def populate(root: Path):
    ppu = root / "test/ppu"
    recipes = ppu / "recipes"
    models = ppu / "policy/models"
    base = yaml.safe_load(
        (Path(__file__).with_name("fixtures") / "sanity-policy.yaml.in").read_text(
            encoding="utf-8"
        )
    )

    def policy(
        key,
        file,
        *,
        variant="default",
        golden_model_key=None,
        fast=True,
        nightly=True,
        on_change=False,
        light=None,
        preset=None,
    ):
        doc = copy.deepcopy(base)
        doc["recipe"] = f"test/ppu/recipes/{file}.yaml"
        if golden_model_key:
            doc["golden_model_key"] = golden_model_key
        if variant != "default":
            doc["variant"] = variant
        tiers = doc["tiers"]
        if not fast:
            del tiers["fast_sanity"]
        elif on_change:
            tiers["fast_sanity"]["pr_default"] = False
        if not nightly:
            del tiers["model_sanity"]
            del doc["accuracy_gate"]
        elif preset:
            tiers["model_sanity"]["preset"] = preset
        if light:
            tiers["light_perf"] = light
        _write(models / f"{key}.yaml", doc)

    # Multi-variant serving, disaggregated roles, local assets and revision pins.
    light = _light_perf("tp")
    light["cases"][0]["preset"] = "prefill"
    policy("glm-5.3", "zai-org/GLM-5.3", golden_model_key="glm_5_3_mxfp4", light=light)
    flash = _recipe("glm-5.3-flash-mxfp4", 8)
    flash["variants"]["w8a8_810e"] = _variant(
        16, "w8a8_int8", "zhenwu_810e", name="flash-int8"
    )
    _write(recipes / "zai-org/GLM-5.3-Flash.yaml", flash)
    policy("glm-5.3-flash", "zai-org/GLM-5.3-Flash", light=_light_perf("flash"))
    policy(
        "glm-5.3-flash-810e-w8a8",
        "zai-org/GLM-5.3-Flash",
        variant="w8a8_810e",
        on_change=True,
    )
    _write(recipes / "fixture/small.yaml", _recipe("small", 4))
    policy("glm-5.3-tp4", "fixture/small")
    non_dsa = _recipe(
        "deepseek-v4-flash-mxfp4",
        4,
        model_id="deepseek-ai/DeepSeek-V4-Flash",
        checkpoint="T-HEAD/DeepSeek-V4-Flash-0731-MoE-Quant-W-MXFP4-A-MXFP4-Dense-Quant-W-FP8-PerChannel-A-FP8-PerToken",
    )
    non_dsa["variants"]["w8a8_810e"] = _variant(
        8, "w8a8_int8", "zhenwu_810e", name="non-dsa-int8"
    )
    _write(recipes / "deepseek-ai/DeepSeek-V4-Flash.yaml", non_dsa)
    policy("deepseek-v4-flash", "deepseek-ai/DeepSeek-V4-Flash")
    policy(
        "deepseek-v4-flash-810e-w8a8",
        "deepseek-ai/DeepSeek-V4-Flash",
        variant="w8a8_810e",
        fast=False,
    )

    # Checkpoint loader arguments must survive real launches, but not dummy runs.
    loader = _recipe(
        "fixture-loader-fp8",
        2,
        precision="fp8",
        model_id="Qwen/Qwen3.8-27B",
        checkpoint="Qwen/Qwen3.8-27B-FP8",
    )
    loader["ppu"]["external_env"] = [
        "HGGC_EMBEDDED_COPY_THRESHOLD",
        "TRITON_PRINT_AUTOTUNING",
    ]
    loader["model"]["base_env"] = {"TRITON_PRINT_AUTOTUNING": "1"}
    loader["variants"]["default"] = _variant(1, "fp8")
    loader["variants"]["bf16_810e"] = _variant(
        2, "bf16", "zhenwu_810e", name="fixture-loader-bf16"
    )
    for item in loader["variants"].values():
        item["extra_args"] += [
            "--max-running-requests",
            "64",
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--model-loader-extra-config",
            '{"num_threads": 2}',
        ]
        item["extra_env"] = {"HGGC_EMBEDDED_COPY_THRESHOLD": "0x10000"}
    _write(recipes / "fixture/loader.yaml", loader)
    policy(
        "fixture-loader",
        "fixture/loader",
        nightly=False,
        light=_light_perf("loader_tp1", budget=True),
    )
    policy(
        "fixture-loader-810e-bf16",
        "fixture/loader",
        variant="bf16_810e",
        light=_light_perf("loader", budget=True),
    )

    # Server-side benchmarking, shared-server presets and on-change selection.
    shared = _recipe("shared", 4)
    shared["variants"]["w8a8_810e"] = _variant(
        4, "w8a8_int8", "zhenwu_810e", name="shared-int8"
    )
    shared["presets"] = {
        "dp_ep_low_latency": {"variants": ["w8a8_810e"], "args": ["--page-size", "64"]}
    }
    _write(recipes / "fixture/shared.yaml", shared)
    policy("fixture-server", "fixture/shared", light=_light_perf("shared", server=True))
    policy(
        "fixture-server-810e-w8a8",
        "fixture/shared",
        golden_model_key="shared_int8",
        variant="w8a8_810e",
        on_change=True,
        preset="dp_ep_low_latency",
    )
    legacy = _recipe("legacy", 8)
    legacy["variants"]["w8a8_810e"] = _variant(
        16, "w8a8_int8", "zhenwu_810e", name="legacy-int8"
    )
    legacy["variants"]["w8a8_810e"]["extra_args"].append(
        "--cuda-graph-backend-prefill=disabled"
    )
    _write(recipes / "fixture/legacy.yaml", legacy)
    policy(
        "fixture-legacy-810e-w8a8",
        "fixture/legacy",
        variant="w8a8_810e",
        on_change=True,
    )

# SPDX-License-Identifier: Apache-2.0

import json
import math
import re

CHAT_BENCH_ENGINE = "sglang_chat_bench"
MAX_PD_NODES = 64
BENCH_WORKLOAD_FIELDS = {
    "engine",
    "input",
    "concurrencies",
    "request_count",
    "warmup_count",
    "seed",
    "ignore_eos",
    "cache",
}
BENCH_METRICS = {
    "output_throughput": ("higher", "tok/s"),
    "output_throughput_per_ppu": ("higher", "tok/s/PPU"),
    "ttft_mean_ms": ("lower", "ms"),
    "tpot_mean_ms": ("lower", "ms"),
}


def validate_deployment_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError("invalid performance deployment name")


def pd_allocation(nodes, hardware):
    """Reserve full hosts for PD. Role-local device masks may be narrower."""
    width = {"zhenwu_m890": 8, "zhenwu_810e": 16}[hardware]
    if (
        not 1 <= len(nodes) <= MAX_PD_NODES
        or (hardware == "zhenwu_810e" and len(nodes) not in (2, 4))
        or {node["rank"] for node in nodes.values()} != set(range(len(nodes)))
        or any(not 1 <= node["devices"] <= width for node in nodes.values())
    ):
        raise ValueError("invalid performance allocation")
    return len(nodes), width


def load_performance_golden(path, *, model, chip, collect=False):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate performance Golden field")
        return result

    if collect:
        if path.is_symlink() or path.exists():
            raise ValueError("cannot collect over a checked-in performance Golden")
        return None
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("missing checked-in performance Golden")
    golden = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique)
    if (
        type(golden) is not dict
        or set(golden) != {"schema_version", "model", "chip", "performance"}
        or type(golden["schema_version"]) is not int
        or golden["schema_version"] != 2
        or golden["model"] != model
        or golden["chip"] != chip
        or type(golden["performance"]) is not dict
    ):
        raise ValueError("invalid checked-in performance Golden identity")
    return golden


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def validate_performance_golden_metrics(metrics, engine):
    if type(metrics) is not dict or set(metrics) != set(BENCH_METRICS):
        raise ValueError("missing performance Golden metrics")
    common = {"value", "direction", "unit"}
    for name, (direction, unit) in BENCH_METRICS.items():
        rule = metrics[name]
        fields = (common | {"tolerance_pct"},)
        if engine == CHAT_BENCH_ENGINE and direction == "lower":
            fields += (common,)
        if (
            type(rule) is not dict
            or set(rule) not in fields
            or rule["direction"] != direction
            or rule["unit"] != unit
            or not _finite_number(rule["value"])
            or rule["value"] <= 0
        ):
            raise ValueError(f"invalid performance Golden metric: {name}")
        if "tolerance_pct" in rule:
            pct = rule["tolerance_pct"]
            if not _finite_number(pct) or not 0 <= pct < 100:
                raise ValueError(f"invalid performance Golden limit: {name}")


def performance_meets_golden(metrics, rules):
    for name, rule in rules.items():
        if "tolerance_pct" not in rule:
            continue
        tolerance = rule["tolerance_pct"] / 100
        if rule["direction"] == "higher":
            if metrics[name] < rule["value"] * (1 - tolerance):
                return False
        elif metrics[name] > rule["value"] * (1 + tolerance):
            return False
    return True


def validate_performance_workload(workload):
    if type(workload) is not dict or set(workload) != BENCH_WORKLOAD_FIELDS:
        raise ValueError("invalid performance workload fields")
    if workload["engine"] not in ("sglang_bench", CHAT_BENCH_ENGINE):
        raise ValueError("unsupported performance engine")
    inp = workload["input"]
    if type(inp) is not dict or set(inp) != {
        "input_length",
        "output_length",
        "range_ratio",
        "prefix_length",
    }:
        raise ValueError("invalid performance input fields")
    if (
        any(
            type(inp[key]) is not int
            or not (0 if key == "prefix_length" else 1) <= inp[key] <= 1048576
            for key in ("input_length", "output_length", "prefix_length")
        )
        or inp["prefix_length"] > inp["input_length"]
        or workload["cache"] != ("enabled" if inp["prefix_length"] else "disabled")
        or type(inp["range_ratio"]) not in (int, float)
        or inp["range_ratio"] != 1.0
        or workload["ignore_eos"] is not True
    ):
        raise ValueError("invalid performance lengths, prefix or generation mode")
    if workload["engine"] == CHAT_BENCH_ENGINE and not (
        0 < inp["prefix_length"] < inp["input_length"] - 32
    ):
        raise ValueError(
            "Chat performance requires cache and prefix_length + 32 < input_length"
        )
    concurrencies = workload["concurrencies"]
    if (
        type(concurrencies) is not list
        or not concurrencies
        or any(type(c) is not int or not 1 <= c <= 4096 for c in concurrencies)
        or len(set(concurrencies)) != len(concurrencies)
    ):
        raise ValueError("invalid performance concurrency list")
    for key, lower, upper in (
        ("request_count", 1, 100000),
        ("warmup_count", 1, 100000),
        ("seed", 0, 4294967295),
    ):
        if type(workload[key]) is not int or not lower <= workload[key] <= upper:
            raise ValueError(f"invalid performance {key}")
    if workload["request_count"] < max(concurrencies):
        raise ValueError("performance requests must cover maximum concurrency")


# Standalone Nightly runs the native random serving client. The public
# verifier reads the same flat scalars from the trusted checkout without YAML.
ONLINE_SHAPE = (
    "input_length",
    "output_length",
    "concurrency",
    "request_count",
    "warmup_count",
    "seed",
)
ONLINE_REFERENCE = ("golden_tps_per_ppu", "tolerance_pct", "result_id")


def online_workload(cfg):
    role = cfg.get("benchmark")
    if role not in ("prefill", "decode"):
        raise ValueError("invalid online benchmark role")
    if not set(ONLINE_SHAPE) <= cfg.keys():
        raise ValueError("missing online benchmark shape")
    workload = {
        "engine": "sglang_bench",
        "input": {
            "input_length": cfg["input_length"],
            "output_length": cfg["output_length"],
            "prefix_length": 0,
            "range_ratio": 1.0,
        },
        "concurrencies": [cfg["concurrency"]],
        "request_count": cfg["request_count"],
        "warmup_count": cfg["warmup_count"],
        "cache": "disabled",
        "seed": cfg["seed"],
        "ignore_eos": True,
    }
    validate_performance_workload(workload)
    if (cfg["output_length"] == 1) != (role == "prefill"):
        raise ValueError("online benchmark output length does not match role")
    if "performance_baseline_established" in cfg:
        if (
            cfg["performance_baseline_established"] is not False
            or set(ONLINE_REFERENCE) & cfg.keys()
        ):
            raise ValueError("performance collection cannot override a reference")
    elif (
        not set(ONLINE_REFERENCE) <= cfg.keys()
        or not _finite_number(cfg["golden_tps_per_ppu"])
        or cfg["golden_tps_per_ppu"] <= 0
        or not _finite_number(cfg["tolerance_pct"])
        or not 0 <= cfg["tolerance_pct"] < 100
        or type(cfg["result_id"]) is not int
        or cfg["result_id"] <= 0
    ):
        raise ValueError("invalid online benchmark reference")
    return workload


def online_result(cfg, *, devices, duration, total_input_tokens):
    """Recompute normalized throughput from the fixed, completed workload."""
    online_workload(cfg)
    if (
        type(devices) is not int
        or not 1 <= devices <= 1024
        or not _finite_number(duration)
        or duration <= 0
    ):
        raise ValueError("invalid online benchmark measurement")
    prefill = cfg["benchmark"] == "prefill"
    count = cfg["request_count"]
    # The random text client trims tokenizer special tokens from each prompt.
    if (
        type(total_input_tokens) is not int
        or total_input_tokens % count
        or not max(1, cfg["input_length"] - 8)
        <= total_input_tokens // count
        <= cfg["input_length"]
    ):
        raise ValueError("invalid online prompt token total")
    tokens = count * cfg["output_length"] + (total_input_tokens if prefill else 0)
    value = tokens / duration / devices
    if not math.isfinite(value) or value <= 0:
        raise ValueError("invalid online benchmark throughput")
    result = {
        **{key: cfg[key] for key in ONLINE_SHAPE},
        "benchmark": cfg["benchmark"],
        "metric": "total_throughput_per_ppu"
        if prefill
        else "output_throughput_per_ppu",
        "ppu_count": devices,
        "duration_s": duration,
        "total_input_tokens": total_input_tokens,
        "tokens_per_s_per_ppu": value,
        "baseline_established": "golden_tps_per_ppu" in cfg,
    }
    if result["baseline_established"]:
        result.update({key: cfg[key] for key in ONLINE_REFERENCE})
        result["passed"] = value >= cfg["golden_tps_per_ppu"] * (
            1 - cfg["tolerance_pct"] / 100
        )
    return result

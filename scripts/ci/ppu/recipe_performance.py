# SPDX-License-Identifier: Apache-2.0

import math

CHAT_BENCH_ENGINE = "sglang_chat_bench"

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


def performance_workload_fields(engine):
    if engine in ("sglang_bench", CHAT_BENCH_ENGINE):
        return BENCH_WORKLOAD_FIELDS
    raise ValueError("unsupported performance engine")


def performance_metric_specs(engine):
    performance_workload_fields(engine)
    return BENCH_METRICS


def validate_performance_golden_metrics(metrics, engine):
    specs = performance_metric_specs(engine)
    if type(metrics) is not dict or set(metrics) != set(specs):
        raise ValueError("missing performance Golden metrics")
    common = {"value", "direction", "unit"}
    for name, (direction, unit) in specs.items():
        rule = metrics[name]
        fields = (common | {"tolerance_pct"},)
        if direction == "lower":
            fields += (common, common | {"max_value"})
        if (
            type(rule) is not dict
            or set(rule) not in fields
            or rule["direction"] != direction
            or rule["unit"] != unit
            or not _finite_number(rule["value"])
            or rule["value"] <= 0
        ):
            raise ValueError(f"invalid performance Golden metric: {name}")
        if "max_value" in rule:
            limit = rule["max_value"]
            valid = _finite_number(limit) and limit > 0
        elif "tolerance_pct" in rule:
            pct = rule["tolerance_pct"]
            valid = _finite_number(pct) and 0 <= pct < 100
        else:
            continue
        if not valid:
            raise ValueError(f"invalid performance Golden limit: {name}")


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def performance_meets_golden(metrics, rules):
    for name, rule in rules.items():
        higher = rule["direction"] == "higher"
        if "max_value" in rule:
            boundary = rule["max_value"]
        elif "tolerance_pct" in rule:
            boundary = rule["value"] * (
                1 + (-1 if higher else 1) * rule["tolerance_pct"] / 100
            )
        else:
            continue
        value = metrics[name]
        if value < boundary if higher else value > boundary:
            return False
    return True


def validate_performance_workload(workload):
    if type(workload) is not dict or set(workload) != performance_workload_fields(
        workload.get("engine")
    ):
        raise ValueError("invalid performance workload fields")
    if workload["cache"] != "enabled":
        raise ValueError("performance requires enabled cache")
    concurrencies = workload["concurrencies"]
    if (
        type(concurrencies) is not list
        or not concurrencies
        or any(type(c) is not int or not 1 <= c <= 4096 for c in concurrencies)
        or len(set(concurrencies)) != len(concurrencies)
    ):
        raise ValueError("invalid performance concurrency list")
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
            type(inp[k]) is not int or not 1 <= inp[k] <= 1048576
            for k in ("input_length", "output_length", "prefix_length")
        )
        or inp["prefix_length"] > inp["input_length"]
        or type(inp["range_ratio"]) not in (int, float)
        or inp["range_ratio"] != 1.0
        or workload["ignore_eos"] is not True
    ):
        raise ValueError("invalid performance lengths, prefix or generation mode")
    if workload["engine"] == CHAT_BENCH_ENGINE:
        if inp["prefix_length"] + 32 >= inp["input_length"]:
            raise ValueError(
                "Chat performance requires prefix_length + 32 < input_length"
            )
    for key, lower, upper in (
        ("request_count", 1, 100000),
        ("warmup_count", 1, 100000),
        ("seed", 0, 4294967295),
    ):
        if type(workload[key]) is not int or not lower <= workload[key] <= upper:
            raise ValueError(f"invalid performance {key}")
    if workload["request_count"] < max(concurrencies):
        raise ValueError("performance requests must cover maximum concurrency")

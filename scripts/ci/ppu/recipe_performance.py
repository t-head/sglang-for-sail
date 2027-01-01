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


def load_performance_golden(path, *, model, chip):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate performance Golden field")
        return result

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


def performance_limits(rules):
    limits = {}
    for name, rule in rules.items():
        if "tolerance_pct" in rule:
            delta = rule["tolerance_pct"] / 100
            factor = 1 - delta if rule["direction"] == "higher" else 1 + delta
            limits[name] = rule["value"] * factor
    return limits


def within_limits(metrics, limits):
    return all(
        metrics[name] >= bound
        if BENCH_METRICS[name][0] == "higher"
        else metrics[name] <= bound
        for name, bound in limits.items()
    )


def performance_meets_golden(metrics, rules):
    return within_limits(metrics, performance_limits(rules))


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

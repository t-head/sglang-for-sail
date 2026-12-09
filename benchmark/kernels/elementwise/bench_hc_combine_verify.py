"""Bitwise and CUDA Graph A/C/B comparison for four-row HC on M890P and M890P2."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch

from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split
from sglang.kernels.ops.elementwise.hc_combine_verify import _jit_module
from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import grouped_gemma_rmsnorm
from sglang.srt.utils import is_sail_m890p_family

TENSORS = ("block_output", "residual", "normed", "inject_weight", "norm_weight")


def synthetic():
    torch.manual_seed(1147)
    shapes = ((4, 2560), (4, 10240), (4, 10240), (4, 10240), (10240,))
    tensors = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda") for shape in shapes
    ]
    return (*tensors, 1e-6)


def read_fixture(path):
    data = torch.load(path, map_location="cpu", weights_only=True)
    tensors = [data[key].to(device="cuda") for key in TENSORS]
    return (*tensors, float(data["eps"]))


def compare(reference, actual):
    integer_dtype = torch.int16 if reference.dtype == torch.bfloat16 else torch.int32
    mismatch = reference.view(integer_dtype) != actual.view(integer_dtype)
    return {
        "mismatches": int(mismatch.sum().item()),
        "elements": reference.numel(),
        "max_abs": float((reference.float() - actual.float()).abs().max().item()),
        "finite": bool(torch.isfinite(actual).all().item()),
    }


def prepare(case, module):
    block, residual, normed, inject, weight, eps = case
    partials = {
        key: torch.empty((4, 8, 4), device=residual.device, dtype=torch.float32)
        for key in ("A", "C")
    }
    outputs = {
        key: (torch.empty_like(residual), torch.empty_like(residual))
        for key in ("A", "C", "B")
    }

    def gate128():
        module.gate128(normed, inject, partials["A"])

    def gate16():
        module.gate16(normed, inject, partials["C"])

    def arm_a():
        gate128()
        module.apply_norm(block, residual, partials["A"], weight, *outputs["A"], eps)

    def arm_c():
        gate16()
        module.apply_norm(block, residual, partials["C"], weight, *outputs["C"], eps)

    def arm_b():
        module.fused(block, residual, normed, inject, weight, *outputs["B"], eps)

    calls = {"gate128": gate128, "gate16": gate16, "A": arm_a, "C": arm_c, "B": arm_b}
    stock_residual = hc_combine_split(block, residual, normed, inject, 4, 2560)
    stock_norm = grouped_gemma_rmsnorm(stock_residual, weight, 2560, eps)
    for name in ("A", "C", "B"):
        calls[name]()

    def check_precision():
        precision = {"gate16_vs_gate128": compare(partials["A"], partials["C"])}
        for name, (combined, normalized) in outputs.items():
            precision[f"{name}_residual_vs_stock"] = compare(stock_residual, combined)
            precision[f"{name}_normalized_vs_stock"] = compare(stock_norm, normalized)
        return precision

    return calls, check_precision


def measure(sites, warmup, samples, unroll):
    graphs = {}
    for arm in sites[0]:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(unroll):
                for site in sites:
                    site[arm]()
        graphs[arm] = graph

    for _ in range(warmup):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()

    rng = random.Random(17)
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    order = list(graphs)
    measurements = {arm: [] for arm in graphs}
    for _ in range(samples):
        rng.shuffle(order)
        for arm in order:
            events[0].record()
            graphs[arm].replay()
            events[1].record()
            events[1].synchronize()
            us = events[0].elapsed_time(events[1]) * 1000 / (len(sites) * unroll)
            measurements[arm].append(us)

    summary = {}
    for arm, timing in measurements.items():
        summary[arm] = {
            "p50_us": statistics.median(timing),
            "p95_us": sorted(timing)[round(0.95 * (len(timing) - 1))],
            "samples_us": timing,
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("--samples", type=int, default=60)
    parser.add_argument("--unroll", type=int, default=32)
    args = parser.parse_args()
    if min(args.warmup, args.samples, args.unroll) < 1:
        parser.error("warmup, samples, and unroll must be positive")
    if not is_sail_m890p_family():
        raise RuntimeError("Four-row HC verify requires a ZW-M890P or ZW-M890P2")
    device = torch.cuda.get_device_properties(torch.cuda.current_device())

    module = _jit_module()
    cases = [(str(path), read_fixture(path)) for path in args.fixture]
    if not cases:
        cases.append(("synthetic_seed_1147", synthetic()))
    sites = {}
    checks = {}
    for label, case in cases:
        sites[label], checks[label] = prepare(case, module)
    eager_precision = {label: check() for label, check in checks.items()}
    result = {
        "device": str(device),
        "source": str(Path(__file__).resolve()),
        "fixture_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in args.fixture
        },
        "precision_passed": False,
        "precision": eager_precision,
        "cohorts": {},
    }
    def bitwise(precision):
        return all(
            result["finite"] and result["mismatches"] == 0
            for items in precision.values()
            for result in items.values()
        )

    if bitwise(eager_precision):
        for label, calls in sites.items():
            result["cohorts"][label] = measure([calls], args.warmup, args.samples, args.unroll)
        if len(sites) > 1:
            result["cohorts"]["rotating_sites"] = measure(
                list(sites.values()), args.warmup, args.samples, args.unroll
            )
        replay_precision = {label: check() for label, check in checks.items()}
        result["replay_precision"] = replay_precision
        result["precision_passed"] = bitwise(replay_precision)
    body = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(body)
    else:
        print(body, end="")
    if not result["precision_passed"]:
        raise SystemExit("HC combine precision check failed")


if __name__ == "__main__":
    main()

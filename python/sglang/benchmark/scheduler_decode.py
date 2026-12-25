"""Run one or more fixed Decode batches on one offline engine."""

from __future__ import annotations

import argparse
import json
import os
import stat
import statistics
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from sglang.srt.managers.scheduler_components.decode_benchmark import (
    DecodeBenchmarkConfig,
    write_json,
)


def wait_for_files(directory, names, *, seconds):
    deadline = time.monotonic() + seconds
    paths = [directory / name for name in names]
    while not all(path.is_file() for path in paths):
        if time.monotonic() >= deadline:
            missing = [path.name for path in paths if not path.is_file()]
            raise TimeoutError(f"Benchmark timed out waiting for {missing}")
        time.sleep(0.2)
    return paths


def read_ranks(config, phase, *, seconds):
    paths = wait_for_files(
        config.directory,
        [f"{phase}-{rank}.json" for rank in range(config.ranks)],
        seconds=seconds,
    )
    return [json.loads(path.read_text()) for path in paths]


def summarize(config, rows, fill_s, gate_s, tau):
    if [row["rank"] for row in rows] != list(range(config.ranks)):
        raise ValueError("Unexpected rank set in the Decode measurement")
    samples = [row["samples"] for row in rows]
    if any(len(rank) != config.measure_steps for rank in samples):
        raise ValueError("Incomplete fixed-batch Decode measurement")
    step_s = statistics.mean(statistics.mean(dt for dt, _ in rank) for rank in samples)
    durations = [dt for rank in samples for dt, _ in rank]
    slow_cutoff = 1.5 * statistics.median(durations)
    return dict(
        full_batch_s=fill_s,
        measurement_gate_s=gate_s,
        step_ms=step_s * 1e3,
        max_rank_step_ms=max(durations) * 1e3,
        slow_rank_steps=sum(dt > slow_cutoff for dt in durations),
        slow_cutoff_ms=slow_cutoff * 1e3,
        slow_steps_with_local_gc=sum(
            dt > slow_cutoff and gc_s >= 0.005 for rank in samples for dt, gc_s in rank
        ),
        max_local_gc_overlap_ms=1e3 * max(gc_s for rank in samples for _, gc_s in rank),
        ranks=config.ranks,
        batch_per_rank=config.batch_size,
        steps_per_rank=config.measure_steps,
        tok_s_per_gpu_at_tau=None if tau is None else config.batch_size * tau / step_s,
        throughput_tau=tau,
    )


def run_coordinator(config, wait_seconds, tau):
    root = config.directory
    read_ranks(config, "ready", seconds=wait_seconds)
    for round_no in (1, 2):
        (root / f"warm-{round_no}").touch(exist_ok=False)
        rows = read_ranks(config, f"prefix-{round_no}", seconds=wait_seconds)
    if min(row["cached_tokens"] for row in rows) < config.prefix_tokens:
        raise RuntimeError("The shared prefix did not stay cached on all ranks")
    submitted = time.monotonic()
    (root / "submit").touch(exist_ok=False)
    full = read_ranks(config, "full", seconds=wait_seconds)
    fill_s = time.monotonic() - submitted
    read_ranks(config, "settled", seconds=wait_seconds)
    gate_s = time.monotonic() - submitted
    (root / "measure").touch(exist_ok=False)
    timing = read_ranks(config, "timing", seconds=wait_seconds)
    result = summarize(config, timing, fill_s, gate_s, tau)
    result["prefix_cached_min"] = min(row["cached_tokens"] for row in full)
    write_json(root / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_stages(config, wait_seconds, tau):
    results = []
    stages = config.stages()
    try:
        for index, stage in enumerate(stages):
            try:
                results.append(run_coordinator(stage, wait_seconds, tau))
            finally:
                (stage.directory / "abort").touch(exist_ok=False)
                read_ranks(stage, "drained", seconds=wait_seconds)
            # Never advance on a failed measurement or a partial drain.
            if index + 1 < len(stages):
                (stage.directory / "advance").touch(exist_ok=False)
        if len(stages) > 1:
            write_json(config.directory / "result.json", {"batches": results})
    finally:
        (config.directory / "shutdown").touch(exist_ok=False)
        read_ranks(config, "exited", seconds=wait_seconds)


def check_private_directory(path: Path):
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise ValueError(
            "The benchmark run directory must be owned by the caller and private"
        )


def initialize_run(config, *, leader, wait_seconds):
    root = config.directory
    if leader:
        root.mkdir(mode=0o700, exist_ok=False)
        for stage in config.stages():
            if stage.directory != root:
                stage.directory.mkdir(mode=0o700, exist_ok=False)
        write_json(root / "config.json", asdict(config))
    else:
        deadline = time.monotonic() + wait_seconds
        while not root.exists():
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "The benchmark leader did not create the run directory"
                )
            time.sleep(0.2)
    check_private_directory(root)
    (manifest,) = wait_for_files(root, ["config.json"], seconds=wait_seconds)
    if asdict(config) != json.loads(manifest.read_text()):
        raise ValueError("All benchmark nodes must use the same workload options")


def validate_engine_args(args):
    if (
        args.dp_size != 1
        or args.pp_size != 1
        or args.attn_cp_size != 1
        or args.attn_dp_size <= 1
        or args.attn_dp_size != args.tp_size
    ):
        raise ValueError("Use Attention DP with attention TP=1, DP=1, CP=1 and PP=1")
    if (
        args.disaggregation_mode != "null"
        or args.disable_radix_cache
        or args.sleep_on_idle
        or args.grpc_port is not None
        or args.encoder_only
        or args.use_ray
        or args.tokenizer_worker_num != 1
        or args.preferred_sampling_params
    ):
        raise ValueError(
            "Use a dedicated colocated engine with radix cache and standard sampling defaults"
        )
    if args.decode_log_interval != 1:
        raise ValueError("Use --decode-log-interval 1 to measure individual steps")


def launch(config, server_args, wait_seconds, tau):
    from sglang.srt.entrypoints.engine import Engine
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import run_scheduler_process

    class BenchmarkEngine(Engine):
        run_scheduler_process_func = staticmethod(
            partial(run_scheduler_process, decode_benchmark_config=config)
        )

    leader = server_args.node_rank == 0
    initialize_run(config, leader=leader, wait_seconds=wait_seconds)
    with envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.override(False):
        with BenchmarkEngine(server_args=server_args):
            if leader:
                run_stages(config, wait_seconds, tau)
            else:
                # The leader can wait for seven barriers per stage, plus shutdown.
                read_ranks(
                    config,
                    "exited",
                    seconds=wait_seconds * (7 * len(config.batch_sizes) + 1),
                )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s [benchmark options] -- [engine options]"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--batch-per-rank",
        type=int,
        nargs="+",
        default=[128],
        metavar="BS",
        help="One or more distinct batch sizes per attention DP rank, in run order",
    )
    parser.add_argument("--prefix-tokens", type=int, default=126976)
    parser.add_argument("--suffix-tokens", type=int, default=4096)
    parser.add_argument("--warmup-steps", type=int, default=110)
    parser.add_argument("--measure-steps", type=int, default=60)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1024)
    parser.add_argument("--top-logprobs", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=131072)
    parser.add_argument("--token-id-low", type=int, default=1000)
    parser.add_argument("--token-id-high", type=int, default=100000)
    parser.add_argument("--tau", type=float, help="Optional acceptance normalization")
    parser.add_argument("--wait-seconds", type=float, default=900)
    try:
        separator = argv.index("--")
    except ValueError:
        parser.parse_args(argv)
        parser.error("Separate benchmark options from engine options with --")
    options = vars(parser.parse_args(argv[:separator]))
    first, *remaining = options.pop("batch_per_rank")
    run_dir = options.pop("run_dir")
    wait_seconds = options.pop("wait_seconds")
    tau = options.pop("tau")
    if wait_seconds <= 0 or (tau is not None and tau <= 0):
        parser.error("Wait time and optional tau must be positive")
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()
    server_args = prepare_server_args(argv[separator + 1 :])
    server_args.resolve_once()
    args = resolving_view(server_args)
    validate_engine_args(args)
    config = DecodeBenchmarkConfig(
        run_dir=str(run_dir.absolute()),
        ranks=args.attn_dp_size,
        batch_size=first,
        additional_batches=remaining,
        **options,
    )
    launch(config, server_args, wait_seconds, tau)


if __name__ == "__main__":
    main()

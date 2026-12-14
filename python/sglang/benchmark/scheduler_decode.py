"""Run one or more fixed Decode batches on one offline engine."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import stat
import statistics
import sys
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

from sglang.benchmark.decode_control import ControlClient, ControlServer
from sglang.srt.managers.scheduler_components.decode_benchmark import (
    PROTOCOL,
    DecodeBenchmarkConfig,
    resident_profile_stage,
    write_json,
)


def stage_key(config, control):
    return str(config.directory.relative_to(control.output_root))


def send_command(config, name, control, value=True):
    # These local files are audit output, never cross-node synchronization.
    marker = config.directory / name
    if value is True:
        marker.touch(exist_ok=False)
    else:
        write_json(marker, value)
    control.publish(stage_key(config, control), name, value)


def read_ranks(config, phase, *, seconds, control):
    rows = control.wait_events(stage_key(config, control), phase, seconds=seconds)
    for rank, row in enumerate(rows):
        path = config.directory / f"{phase}-{rank}.json"
        if path.is_file():
            if json.loads(path.read_text()) != row:
                raise RuntimeError("Local benchmark audit differs from the TCP event")
        else:
            write_json(path, row)
    return rows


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


def capture_trace(config, wait_seconds, input_hash, control):
    root = config.directory
    ready = read_ranks(config, "capture-ready", seconds=wait_seconds, control=control)
    if any(
        row["rank"] != rank or row["forward_ct"] < 0 for rank, row in enumerate(ready)
    ):
        raise RuntimeError("Invalid profiling readiness event")
    target = max(row["forward_ct"] for row in ready) + config.profile_lead_steps
    send_command(config, "profile-start", control, {"forward_ct": target})
    captured = read_ranks(config, "profiled", seconds=wait_seconds, control=control)
    if any(
        row["rank"] != i
        or row["start_forward"] != target
        or row["steps"] != config.trace_steps
        or row["bytes"] <= 0
        for i, row in enumerate(captured)
    ):
        raise RuntimeError("Incomplete synchronized Decode trace")
    manifest = [
        dict(row, input_protocol=PROTOCOL, input_sha256=input_hash) for row in captured
    ]
    write_json(root / "profile-target.json", {"forward_ct": target})
    write_json(root / "profile-manifest.json", manifest)
    print(
        f"B{config.batch_size} trace saved: {len(captured)} ranks × {config.trace_steps} steps",
        flush=True,
    )


def input_digest(rows, prefix_tokens):
    canonical = [
        dict(rank=i, cached_tokens=prefix_tokens, input=item)
        for i, item in enumerate(rows)
    ]
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()


def verify_inputs(config, full, expected):
    rows = [row["input"] for row in full]
    if len(rows) != config.ranks or any(
        row["rank"] != rank
        or row["cached_tokens"] != config.prefix_tokens
        or item["protocol"] != PROTOCOL
        or item["seed"] != config.seed + rank
        or item["base_seed"] != config.seed
        or item["token_count"] != config.prefix_tokens + config.suffix_tokens
        for rank, (row, item) in enumerate(zip(full, rows))
    ):
        raise RuntimeError("Input rank, seed, protocol or prefix mismatch")
    if (
        len({r["prompt_sha256"] for r in rows}) != config.ranks
        or len({(r["allowed_sha256"], r["vocab_size"]) for r in rows}) != 1
    ):
        raise RuntimeError("Duplicate rank inputs or inconsistent tokenizer")
    if expected is not None and expected != rows:
        raise RuntimeError("Timing/trace rank input mismatch")
    if (
        config.expected_input_sha256 is not None
        and input_digest(rows, config.prefix_tokens) != config.expected_input_sha256
    ):
        raise RuntimeError("Input stream differs from the expected input digest")
    return rows


def run_coordinator(config, wait_seconds, tau, manifest, control):
    root = config.directory
    read_ranks(config, "ready", seconds=wait_seconds, control=control)
    for round_no in (1, 2):
        send_command(config, f"warm-{round_no}", control)
        rows = read_ranks(
            config, f"prefix-{round_no}", seconds=wait_seconds, control=control
        )
    if min(row["cached_tokens"] for row in rows) < config.prefix_tokens:
        raise RuntimeError("The shared prefix did not stay cached on all ranks")
    submitted = time.monotonic()
    send_command(config, "submit", control)
    full = read_ranks(config, "full", seconds=wait_seconds, control=control)
    fill_s = time.monotonic() - submitted
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    rows = verify_inputs(config, full, previous)
    if previous is None:
        write_json(manifest, rows)
    if root != manifest.parent:
        write_json(root / "input-manifest.json", rows)
    read_ranks(config, "settled", seconds=wait_seconds, control=control)
    gate_s = time.monotonic() - submitted
    if config.profile_stage:
        capture_trace(
            config, wait_seconds, input_digest(rows, config.prefix_tokens), control
        )
        return None
    send_command(config, "measure", control)
    timing = read_ranks(config, "timing", seconds=wait_seconds, control=control)
    result = summarize(config, timing, fill_s, gate_s, tau)
    result.update(
        input_protocol=PROTOCOL, input_sha256=input_digest(rows, config.prefix_tokens)
    )
    result["prefix_cached_min"] = min(row["cached_tokens"] for row in full)
    write_json(root / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def run_stages(config, wait_seconds, tau, control):
    results = []
    stages = config.stages()
    try:
        for index, stage in enumerate(stages):
            try:
                if stage.profile_stage and results and index == len(config.batch_sizes):
                    write_json(config.directory / "result.json", {"batches": results})
                result = run_coordinator(
                    stage,
                    wait_seconds,
                    tau,
                    config.directory / "input-manifest.json",
                    control,
                )
                if result is not None:
                    results.append(result)
            finally:
                send_command(stage, "abort", control)
                read_ranks(stage, "drained", seconds=wait_seconds, control=control)
            # Never advance on a failed measurement or a partial drain.
            if index + 1 < len(stages):
                send_command(stage, "advance", control)
        if len(stages) > 1 and results:
            write_json(config.directory / "result.json", {"batches": results})
        if config.keep_engine:
            resident_loop(config, wait_seconds, tau, len(stages), control)
    finally:
        send_command(config, "shutdown", control)
        read_ranks(config, "exited", seconds=wait_seconds, control=control)


def resident_loop(config, wait_seconds, tau, index, control):
    root = config.directory
    requests = root / "resident-requests"
    requests.mkdir(mode=0o700)
    (root / "resident-ready").touch(exist_ok=False)
    print(
        "Resident engine idle; accepts trace requests until explicit release",
        flush=True,
    )
    while not (root / "release-engine").is_file():
        pending = sorted(requests.glob("*.json"))
        if not pending:
            time.sleep(0.2)
            continue
        request = pending[0]
        command = json.loads(request.read_bytes())
        stage = resident_profile_stage(config, index, command["batch"])
        stage.directory.mkdir(mode=0o700)
        write_json(
            root / "resident-next.json", {"index": index, "batch": stage.batch_size}
        )
        control.publish(
            ".", f"resident-next-{index}", {"index": index, "batch": stage.batch_size}
        )
        try:
            run_coordinator(
                stage, wait_seconds, tau, root / "input-manifest.json", control
            )
        finally:
            send_command(stage, "abort", control)
            read_ranks(stage, "drained", seconds=wait_seconds, control=control)
        request.rename(request.with_suffix(".done"))
        print(
            f"Resident trace complete: B{stage.batch_size}, {stage.directory.name}",
            flush=True,
        )
        index += 1


def check_private_directory(path: Path):
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise ValueError(
            "The benchmark run directory must be owned by the caller and private"
        )


def initialize_run(config):
    root = config.directory
    # Every node owns its output directory on a local disk. The TCP handshake
    # checks workload equality, so no shared config file is needed.
    root.mkdir(mode=0o700, exist_ok=False)
    for stage in config.stages():
        if stage.directory != root:
            stage.directory.mkdir(mode=0o700, exist_ok=False)
    write_json(root / "config.json", asdict(config))
    check_private_directory(root)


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
    if args.skip_tokenizer_init:
        raise ValueError(
            "The DeepInfer input protocol requires tokenizer initialization"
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
    server = (
        ControlServer(
            config.control_address,
            config.control_session,
            asdict(config),
            config.ranks,
            server_args.nnodes,
        )
        if leader
        else contextlib.nullcontext(None)
    )
    with server as control:
        if leader:
            control.output_root = config.directory
        node = ControlClient(
            config.control_address,
            config.control_session,
            asdict(config),
            "node",
            server_args.node_rank,
            seconds=wait_seconds,
        )
        try:
            initialize_run(config)
            node.emit(".", "initialized", {"node": server_args.node_rank})
            if leader:
                control.wait_events(
                    ".",
                    "initialized",
                    seconds=wait_seconds,
                    role="node",
                    count=server_args.nnodes,
                )
                control.publish(".", "start-engine")
            else:
                node.wait_command(".", "start-engine", seconds=wait_seconds)
            with envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.override(False):
                with BenchmarkEngine(server_args=server_args):
                    if leader:
                        run_stages(config, wait_seconds, tau, control)
                        control.publish(".", "complete")
                    elif config.keep_engine:
                        while node.command(".", "complete") is None:
                            time.sleep(0.2)
                    else:
                        node.wait_command(
                            ".",
                            "complete",
                            seconds=wait_seconds * (8 * len(config.stages()) + 1),
                        )
            node.emit(".", "complete-ack", {"node": server_args.node_rank})
            node.flush(seconds=wait_seconds)
            if leader:
                control.wait_events(
                    ".",
                    "complete-ack",
                    seconds=wait_seconds,
                    role="node",
                    count=server_args.nnodes,
                )
        except BaseException:
            if leader:
                control.fail("Benchmark coordinator failed; see the leader log")
            else:
                node.emit(".", "failed", {"node": server_args.node_rank})
                node.flush()
            raise
        finally:
            node.close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s [benchmark options] -- [engine options]"
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--control-address",
        required=True,
        help="Leader TCP host:port, separate from engine and trace ports",
    )
    parser.add_argument(
        "--control-session",
        required=True,
        help="One unique 32-hex-digit session shared by this run's nodes",
    )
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
    parser.add_argument(
        "--trace-batches",
        type=int,
        nargs="+",
        default=[],
        help="Capture these measured batches after all timing windows finish",
    )
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--keep-engine", action="store_true")
    parser.add_argument(
        "--trace-dir", type=str, help="Node-local absolute trace directory"
    )
    parser.add_argument("--trace-steps", type=int, default=3)
    parser.add_argument("--profile-lead-steps", type=int, default=192)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--expected-input-sha256",
        help="Reject a workload that differs from this recorded input digest",
    )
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

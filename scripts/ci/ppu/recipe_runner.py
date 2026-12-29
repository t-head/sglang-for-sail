# SPDX-License-Identifier: Apache-2.0
"""Run recipe sanity checks or the light performance pilot."""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import contextlib
import hashlib
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import random
import re
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError
from urllib.request import Request, urlopen

from ppu_recipe import (
    GSM8K_GOLDEN_BAND_ABS,
    REPO_ROOT,
    _build_sglang_serve_parser,
    _load_yaml,
    _validate_hf_model_id,
    golden_path_for,
    resolve_launched_gpu_ids,
    substitute_validation_placeholders,
    validate_flags_with_parser,
)
from recipe_commands import (
    bench_argv,
    chat_bench_argv,
    eval_task_options,
    light_perf_argv,
    light_perf_samples,
    probe_payload,
)
from recipe_pd_gid import candidates, gid_plans
from recipe_performance import (
    BENCH_WORKLOAD_FIELDS,
    CHAT_BENCH_ENGINE,
    online_result,
    online_workload,
    performance_meets_golden,
    validate_performance_golden_metrics,
    validate_performance_workload,
)
from recipe_policy import (
    STEADY_STATE_METRIC,
    checkpoint_lookup_id,
    default_checkpoint,
    load_policy,
    resolve_test,
    validate_policy_structure,
)
from recipe_select import BOARD_BY_HARDWARE, supports_multinode_allocation

HOST = "http://127.0.0.1:9985"
MODEL = "recipe-model"
RESULTS = Path(os.environ.get("PPU_CI_ARTIFACT_DIR", "/artifacts")) / "results"
MODEL_SANITY_MIN_CORRECT = 6
MODEL_SANITY_QUESTIONS = (
    ("What is the capital of France? Reply with the city name only.", "Paris"),
    ("Compute 6 * 7 and reply with the integer only.", "42"),
    ("What is the capital of Japan? Reply with the city name only.", "Tokyo"),
    ("Which planet is called the Red Planet? Reply with one word.", "Mars"),
    ("Which day comes immediately after Monday? Reply with one word.", "Tuesday"),
    ("What is the opposite of hot? Reply with one word.", "cold"),
    ("Which planet do we live on? Reply with one word.", "Earth"),
    (
        "What is the first month of the Gregorian calendar? Reply with one word.",
        "January",
    ),
    ("What is the first letter of the English alphabet? Reply with one letter.", "A"),
    ("What color is a clear daytime sky? Reply with one word.", "blue"),
)
# Full-model graph capture and cold DeepGEMM compilation can exceed 30 minutes.
SINGLE_NODE_READY_TIMEOUT = 3600
DEFAULT_MODEL_SANITY_READY_TIMEOUT = 2400
PD_GSM8K_TIMEOUT_S = 7200


def phase(name):
    (RESULTS.parent / "worker-phase.txt").write_text(name + "\n")


def request(path, data=None, timeout=15):
    headers = {"Content-Type": "application/json"} if data is not None else {}
    return urlopen(Request(HOST + path, data=data, headers=headers), timeout=timeout)


class StartupError(RuntimeError):
    pass


def _barrier_write(barrier_dir: Path, filename: str, payload: dict) -> None:
    barrier_dir.mkdir(parents=True, exist_ok=True)
    tmp = barrier_dir / f".{filename}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, barrier_dir / filename)


def _barrier_names(barrier_dir: Path | None) -> set[str]:
    if barrier_dir is None or not barrier_dir.is_dir():
        return set()
    # os.listdir issues readdir on NFS, avoiding stale negative dentry caches.
    return set(os.listdir(barrier_dir))


def _peer_failures(barrier_dir: Path | None, *, own_rank: int) -> list[str]:
    own_name = f"fail-rank-{own_rank}.json"
    return sorted(
        name
        for name in _barrier_names(barrier_dir)
        if name.startswith("fail-rank-") and name.endswith(".json") and name != own_name
    )


def _rank0_done_status(barrier_dir: Path | None) -> str | None:
    if barrier_dir is None or "rank0.done" not in _barrier_names(barrier_dir):
        return None
    try:
        done_doc = json.loads((barrier_dir / "rank0.done").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return "error"
    return "ok" if done_doc.get("status") == "ok" else "error"


def _pod_stop_grace_seconds() -> float | None:
    raw = os.environ.get("PPU_CI_POD_STOP_GRACE_SECONDS", "").strip()
    if not raw or not re.fullmatch(r"[0-9]+", raw):
        return None
    return float(int(raw))


def _kill_process_group_members(pgid: int, *, grace_s: float = 1.0) -> None:
    """Terminate any surviving members of a process group after leader exit."""
    if grace_s > 0:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except (ProcessLookupError, PermissionError):
                return
            time.sleep(0.05)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _stop_process_group(process: subprocess.Popen) -> tuple[bool, int | None]:
    """Terminate process group; return (signal_sent, returncode)."""
    grace = _pod_stop_grace_seconds()
    if grace is None:
        term_timeout, kill_timeout, reap_grace = 15.0, 5.0, 1.0
    elif grace >= 4.0:
        term_timeout = min(15.0, grace - 2.0)
        kill_timeout = min(5.0, max(0.5, grace - term_timeout))
        reap_grace = min(1.0, max(0.1, grace - term_timeout))
    else:
        term_timeout = grace * 0.7
        kill_timeout = max(0.2, grace * 0.25)
        reap_grace = max(0.0, grace * 0.2)
    if process.poll() is not None:
        orig_rc = process.returncode
        # Even if the leader already exited, reap any surviving child processes
        # that remain in its session/process group.
        _kill_process_group_members(process.pid, grace_s=reap_grace)
        return (False, orig_rc)
    signal_sent = True
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        signal_sent = False
    timed_out = False
    try:
        rc = process.wait(timeout=term_timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        rc = process.wait(timeout=kill_timeout)
    _kill_process_group_members(process.pid, grace_s=0.0 if timed_out else reap_grace)
    return (signal_sent, rc)


def _flag_value(flags: list[str], name: str) -> str | None:
    value = None
    prefix = f"{name}="
    for idx, token in enumerate(flags):
        if token == name and idx + 1 < len(flags):
            value = flags[idx + 1]
        elif token.startswith(prefix):
            value = token[len(prefix) :]
    return value


def _pp_layer_indices(
    num_layers: int,
    *,
    pp_size: int,
    pp_rank: int,
    server_env: dict[str, str] | None = None,
) -> tuple[int, int]:
    """Mirror sglang.srt.distributed.utils.get_pp_indices."""
    partition_str = (server_env or {}).get("SGLANG_PP_LAYER_PARTITION")
    if partition_str is None:
        partition_str = os.getenv("SGLANG_PP_LAYER_PARTITION")
    if pp_size == 1:
        partition_str = None
    if partition_str is not None:
        partitions = [int(layer) for layer in partition_str.split(",")]
        if len(partitions) != pp_size or sum(partitions) != num_layers:
            raise ValueError(
                f"invalid SGLANG_PP_LAYER_PARTITION={partition_str!r} for "
                f"pp_size={pp_size}, num_layers={num_layers}"
            )
        start = sum(partitions[:pp_rank])
        return start, start + partitions[pp_rank]
    base_layers = num_layers // pp_size
    remainder = num_layers % pp_size
    # SGLang assigns remainder layers to the last `remainder` stages.
    if pp_rank >= pp_size - remainder:
        partitions_without_extra = pp_size - remainder
        start = pp_rank * (base_layers + 1) - partitions_without_extra
        return start, start + base_layers + 1
    start = pp_rank * base_layers
    return start, start + base_layers


def select_pp_stage_shards(
    snapshot: Path,
    *,
    pp_size: int,
    pp_rank: int,
    server_env: dict[str, str] | None = None,
) -> tuple[list[Path], tuple[int, int], int]:
    """Return the safetensors shards needed by this pipeline-parallel stage."""
    config_path = snapshot / "config.json"
    index_path = snapshot / "model.safetensors.index.json"
    if not config_path.is_file() or not index_path.is_file():
        return [], (0, 0), 0
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    num_layers = cfg.get("num_hidden_layers")
    if num_layers is None and isinstance(cfg.get("text_config"), dict):
        num_layers = cfg["text_config"].get("num_hidden_layers")
    if not isinstance(num_layers, int) or num_layers < pp_size:
        return [], (0, 0), 0
    start, end = _pp_layer_indices(
        num_layers, pp_size=pp_size, pp_rank=pp_rank, server_env=server_env
    )

    weight_map = json.loads(index_path.read_text(encoding="utf-8")).get(
        "weight_map", {}
    )
    all_files = set(weight_map.values())
    layer_re = re.compile(r"(?:^|\.)layers\.(\d+)\.")
    selected_names: set[str] = set()
    for tensor_name, rel_file in weight_map.items():
        if "mtp" in tensor_name:
            continue
        match = layer_re.search(tensor_name)
        if match is not None:
            layer_idx = int(match.group(1))
            if start <= layer_idx < end:
                selected_names.add(rel_file)
            continue
        if "embed_tokens" in tensor_name:
            if pp_rank == 0:
                selected_names.add(rel_file)
        elif "lm_head" in tensor_name or tensor_name.endswith("norm.weight"):
            if pp_rank == pp_size - 1:
                selected_names.add(rel_file)
        else:
            selected_names.add(rel_file)

    paths: list[Path] = []
    for rel_file in sorted(selected_names):
        rel = Path(rel_file)
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"invalid shard path in safetensors index: {rel_file}")
        candidate = snapshot / rel
        if candidate.is_file():
            paths.append(candidate)
    return paths, (start, end), len(all_files)


def warm_pp_stage_shards(
    snapshot: Path,
    *,
    flags: list[str],
    nnodes: int,
    node_rank: int,
    barrier_dir: Path | None,
    server_env: dict[str, str] | None = None,
    max_workers: int = 8,
    timeout_s: float = 10800.0,
    poll_s: float = 2.0,
) -> float:
    """Warm only this node's PP-stage shards into the Linux OS page cache.

    Under PP=nnodes, each node only loads 1/nnodes of the layers. Reading only
    those shards sequentially in 16 MiB blocks cuts shared-NFS traffic in half
    compared to full-checkpoint prefetch and avoids per-node load-time skew
    before distributed KV-cache sizing collectives run.
    """
    pp_raw = _flag_value(flags, "--pp-size")
    if nnodes <= 1 or pp_raw is None or not pp_raw.isdigit() or int(pp_raw) != nnodes:
        return 0.0
    shards, (start_layer, end_layer), total_shards = select_pp_stage_shards(
        snapshot, pp_size=nnodes, pp_rank=node_rank, server_env=server_env
    )
    if not shards:
        return 0.0

    phase("page_cache_warm")
    start = time.monotonic()
    cancel = threading.Event()

    def _on_signal(_signum, _frame):
        cancel.set()

    is_main = threading.current_thread() is threading.main_thread()
    prev_term = signal.signal(signal.SIGTERM, _on_signal) if is_main else None
    prev_int = signal.signal(signal.SIGINT, _on_signal) if is_main else None
    peer_aborted = False
    try:
        chunk_bytes = 16 * 1024 * 1024

        def _read_shard(path: Path) -> int:
            read_total = 0
            with path.open("rb") as stream:
                while not cancel.is_set():
                    if barrier_dir is not None and (
                        _peer_failures(barrier_dir, own_rank=node_rank)
                        or (
                            node_rank > 0
                            and _rank0_done_status(barrier_dir) is not None
                        )
                    ):
                        cancel.set()
                        break
                    block = stream.read(chunk_bytes)
                    if not block:
                        break
                    read_total += len(block)
            return read_total

        total_bytes = 0
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(max_workers, len(shards))
        ) as executor:
            futures = [executor.submit(_read_shard, path) for path in shards]
            for fut in concurrent.futures.as_completed(futures):
                total_bytes += fut.result()

        if cancel.is_set():
            if barrier_dir is not None and (
                _peer_failures(barrier_dir, own_rank=node_rank)
                or (node_rank > 0 and _rank0_done_status(barrier_dir) is not None)
            ):
                peer_aborted = True
                phase("worker_exit")
                raise StartupError("worker_exit")
            raise StartupError("page_cache_warm_cancelled")

        warm_only_s = time.monotonic() - start
        if barrier_dir is not None:
            _barrier_write(
                barrier_dir,
                f"warm-rank-{node_rank}.json",
                {
                    "rank": node_rank,
                    "shards": len(shards),
                    "total_shards": total_shards,
                    "elapsed_s": round(warm_only_s, 2),
                },
            )
            expected = {f"warm-rank-{r}.json" for r in range(nnodes)}
            deadline = start + timeout_s
            while time.monotonic() < deadline:
                if cancel.is_set():
                    raise StartupError("page_cache_warm_cancelled")
                if _peer_failures(barrier_dir, own_rank=node_rank) or (
                    node_rank > 0 and _rank0_done_status(barrier_dir) is not None
                ):
                    peer_aborted = True
                    phase("worker_exit")
                    raise StartupError("worker_exit")
                if expected.issubset(_barrier_names(barrier_dir)):
                    break
                time.sleep(poll_s)
            else:
                phase("readiness_timeout")
                raise StartupError("page_cache_warm_timeout")

        elapsed_s = time.monotonic() - start
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "page-cache-warm.log").write_text(
            f"pp_warm_done rank={node_rank}/{nnodes} layers={start_layer}..{end_layer - 1} "
            f"shards={len(shards)}/{total_shards} bytes={total_bytes} "
            f"warm_s={warm_only_s:.2f} total_s={elapsed_s:.2f}\n",
            encoding="utf-8",
        )
        return elapsed_s
    except Exception:
        if barrier_dir is not None:
            if peer_aborted and node_rank > 0:
                reason = (
                    "peer_failed"
                    if _peer_failures(barrier_dir, own_rank=node_rank)
                    else "rank0_error"
                )
                _barrier_write(
                    barrier_dir,
                    f"exit-rank-{node_rank}.json",
                    {
                        "rank": node_rank,
                        "exit_code": 1,
                        "reason": reason,
                        "propagated": True,
                    },
                )
            elif not peer_aborted:
                _barrier_write(
                    barrier_dir,
                    f"fail-rank-{node_rank}.json",
                    {"rank": node_rank, "exit_code": 1, "reason": "page_cache_warm"},
                )
        raise
    finally:
        if is_main:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)


def _multinode_launch(
    config: dict, *, nnodes: int, node_rank: int, dist_init_addr: str
) -> tuple[list[str], dict[str, str]]:
    argv, env = config["argv"], config["server_env"]
    if nnodes <= 1:
        return list(argv), env
    if not dist_init_addr or ":" not in dist_init_addr:
        raise ValueError("multi-node execution requires PPU_CI_DIST_INIT_ADDR")
    if config.get("topology", {}).get("kind") == "multi_node_ep":
        # EP recipes already provide the rendezvous flags. Bind them once per rank.
        host, port = dist_init_addr.rsplit(":", 1)
        flags, env = substitute_validation_placeholders(
            argv[5:],
            env,
            values={
                "node_rank": node_rank,
                "master_addr": host,
                "master_port": int(port),
            },
        )
        return [*argv[:5], *flags], env
    return [
        *argv,
        "--nnodes",
        str(nnodes),
        "--node-rank",
        str(node_rank),
        "--dist-init-addr",
        dist_init_addr,
    ], env


def _wait_workers_exit(
    barrier_dir: Path,
    nnodes: int,
    *,
    timeout: float = 60.0,
    poll_s: float = 1.0,
    check=None,
    read_record=None,
) -> None:
    expected = {f"exit-rank-{rank}.json" for rank in range(1, nnodes)}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check is not None:
            check()
        names = _barrier_names(barrier_dir)
        if _peer_failures(barrier_dir, own_rank=0):
            phase("worker_exit")
            raise RuntimeError("a multi-node worker exited with failure")
        if expected.issubset(names):
            for name in sorted(expected):
                record = (
                    read_record(name)
                    if read_record is not None
                    else json.loads((barrier_dir / name).read_text(encoding="utf-8"))
                )
                if record.get("exit_code") != 0:
                    phase("worker_exit")
                    raise RuntimeError(f"worker {name} exited non-zero")
            return
        time.sleep(poll_s)
    phase("worker_exit")
    raise TimeoutError("timed out waiting for multi-node workers to exit")


def run_worker_node(
    config: dict,
    label: str,
    *,
    nnodes: int,
    node_rank: int,
    dist_init_addr: str,
    barrier_dir: Path,
    poll_s: float = 2.0,
) -> dict:
    argv, server_env = _multinode_launch(
        config,
        nnodes=nnodes,
        node_rank=node_rank,
        dist_init_addr=dist_init_addr,
    )
    terminated_by_signal = {"signum": None}

    def _on_signal(signum, _frame):
        terminated_by_signal["signum"] = signum

    is_main = threading.current_thread() is threading.main_thread()
    prev_term = signal.signal(signal.SIGTERM, _on_signal) if is_main else None
    prev_int = signal.signal(signal.SIGINT, _on_signal) if is_main else None
    try:
        with (RESULTS / f"sglang_serve_{label}.log").open("wb") as log:
            phase("server_startup")
            process = subprocess.Popen(
                argv,
                env={**os.environ, **server_env},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                while True:
                    # Check process liveness FIRST so a real non-zero exit that
                    # happened before rank0.done is never rewritten to exit 0.
                    rc = process.poll()
                    if rc is not None:
                        names = _barrier_names(barrier_dir)
                        done_ok = False
                        if rc == 0 and "rank0.done" in names:
                            try:
                                done_doc = json.loads(
                                    (barrier_dir / "rank0.done").read_text(
                                        encoding="utf-8"
                                    )
                                )
                                done_ok = done_doc.get("status") == "ok"
                            except (OSError, json.JSONDecodeError):
                                done_ok = False
                        if done_ok:
                            _barrier_write(
                                barrier_dir,
                                f"exit-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": 0,
                                    "reason": "rank0_done",
                                },
                            )
                            return {"outcome": "pass", "node_rank": node_rank}
                        phase("server_exit")
                        exit_code = rc if rc != 0 else 1
                        _barrier_write(
                            barrier_dir,
                            f"fail-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": exit_code,
                                "reason": "server_exit",
                            },
                        )
                        _barrier_write(
                            barrier_dir,
                            f"exit-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": exit_code,
                                "reason": "server_exit",
                            },
                        )
                        raise StartupError("server_exit")
                    names = _barrier_names(barrier_dir)
                    if "rank0.done" in names:
                        done_status = _rank0_done_status(barrier_dir)
                        signal_sent, stop_rc = _stop_process_group(process)
                        if done_status != "ok":
                            phase("worker_exit")
                            _barrier_write(
                                barrier_dir,
                                f"exit-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": 1,
                                    "reason": "rank0_error",
                                },
                            )
                            return {"outcome": "fail", "node_rank": node_rank}
                        expected_signal_rcs = {
                            0,
                            -signal.SIGTERM,
                            -signal.SIGKILL,
                            128 + signal.SIGTERM,
                            128 + signal.SIGKILL,
                        }
                        if not signal_sent and stop_rc != 0:
                            phase("server_exit")
                            exit_code = stop_rc if stop_rc not in (None, 0) else 1
                            _barrier_write(
                                barrier_dir,
                                f"fail-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": exit_code,
                                    "reason": "server_exit",
                                },
                            )
                            _barrier_write(
                                barrier_dir,
                                f"exit-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": exit_code,
                                    "reason": "server_exit",
                                },
                            )
                            raise StartupError("server_exit")
                        if stop_rc not in expected_signal_rcs:
                            phase("server_exit")
                            exit_code = stop_rc if stop_rc not in (None, 0) else 1
                            _barrier_write(
                                barrier_dir,
                                f"fail-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": exit_code,
                                    "reason": "server_exit",
                                },
                            )
                            _barrier_write(
                                barrier_dir,
                                f"exit-rank-{node_rank}.json",
                                {
                                    "rank": node_rank,
                                    "exit_code": exit_code,
                                    "reason": "server_exit",
                                },
                            )
                            raise StartupError("server_exit")
                        _barrier_write(
                            barrier_dir,
                            f"exit-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": 0,
                                "reason": "rank0_done",
                            },
                        )
                        return {"outcome": "pass", "node_rank": node_rank}
                    if terminated_by_signal["signum"] is not None:
                        _stop_process_group(process)
                        code = 128 + terminated_by_signal["signum"]
                        _barrier_write(
                            barrier_dir,
                            f"fail-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": code,
                                "reason": "signal",
                            },
                        )
                        _barrier_write(
                            barrier_dir,
                            f"exit-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": code,
                                "reason": "signal",
                            },
                        )
                        return {"outcome": "fail", "node_rank": node_rank}
                    if _peer_failures(barrier_dir, own_rank=node_rank):
                        phase("worker_exit")
                        _stop_process_group(process)
                        _barrier_write(
                            barrier_dir,
                            f"exit-rank-{node_rank}.json",
                            {
                                "rank": node_rank,
                                "exit_code": 1,
                                "reason": "peer_failed",
                            },
                        )
                        return {"outcome": "fail", "node_rank": node_rank}
                    time.sleep(poll_s)
            finally:
                # Always reap any surviving members of the launcher's process
                # group even when the group leader already exited early.
                _stop_process_group(process)
    finally:
        if is_main:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)


@contextlib.contextmanager
def server(
    config,
    label,
    timings,
    ready_timeout,
    *,
    nnodes=1,
    node_rank=0,
    dist_init_addr="",
    barrier_dir=None,
    signal_done_on_exit=False,
    readiness_check=None,
    yield_process=False,
    manage_signals=True,
    cleanup_authorized=None,
):
    argv, server_env = _multinode_launch(
        config,
        nnodes=nnodes,
        node_rank=node_rank,
        dist_init_addr=dist_init_addr,
    )
    status = {"ok": False}
    is_main = manage_signals and threading.current_thread() is threading.main_thread()
    sig_state = {"defer": True, "received": None}

    def _on_signal(signum, _frame):
        if sig_state["defer"]:
            if sig_state["received"] is None:
                sig_state["received"] = signum
            return
        sig_state["defer"] = True
        if sig_state["received"] is None:
            sig_state["received"] = signum
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    if is_main:
        prev_term = signal.signal(signal.SIGTERM, _on_signal)
        prev_int = signal.signal(signal.SIGINT, _on_signal)
    else:
        prev_term = None
        prev_int = None
    wait_error = None
    try:
        with (RESULTS / f"sglang_serve_{label}.log").open("wb") as log:
            phase("server_startup")
            start = time.monotonic()
            process = subprocess.Popen(
                argv,
                env={**os.environ, **server_env},
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                sig_state["defer"] = False
                if sig_state["received"] is not None:
                    raise SystemExit(128 + sig_state["received"])
                while time.monotonic() - start < ready_timeout:
                    if barrier_dir is not None and _peer_failures(
                        barrier_dir, own_rank=node_rank
                    ):
                        phase("worker_exit")
                        raise StartupError("worker_exit")
                    if process.poll() is not None:
                        phase("server_exit")
                        raise StartupError("server_exit")
                    if readiness_check is not None:
                        if readiness_check(process):
                            break
                        time.sleep(1)
                        continue
                    try:
                        with request("/health", timeout=3) as health:
                            if health.status != 200:
                                continue
                        with request("/health_generate", timeout=10) as generated:
                            if generated.status == 200:
                                break
                    except (URLError, TimeoutError, http.client.HTTPException, OSError):
                        time.sleep(1)
                else:
                    phase("readiness_timeout")
                    raise StartupError("readiness_timeout")
                timings["cold_start_s"] = round(time.monotonic() - start, 3)
                yield process if yield_process else None
                sig_state["defer"] = True
                status["ok"] = True
            finally:
                try:
                    sig_state["defer"] = True
                except SystemExit as exc:
                    sig_state["defer"] = True
                    if (
                        sig_state["received"] is None
                        and isinstance(exc.code, int)
                        and exc.code > 128
                    ):
                        sig_state["received"] = exc.code - 128
                try:
                    if barrier_dir is not None and signal_done_on_exit:
                        # Publish rank0.done BEFORE stopping rank 0's server, and on the
                        # normal path wait for live workers to stop cleanly while rank 0
                        # is still up so workers never see a premature disconnect.
                        _barrier_write(
                            barrier_dir,
                            "rank0.done",
                            {"status": "ok" if status["ok"] else "error"},
                        )
                        if (
                            status["ok"]
                            and nnodes > 1
                            and sig_state["received"] is None
                        ):
                            try:
                                sig_state["defer"] = False
                                if sig_state["received"] is not None:
                                    raise SystemExit(128 + sig_state["received"])
                                _wait_workers_exit(barrier_dir, nnodes)
                            except Exception as exc:
                                wait_error = exc
                            finally:
                                try:
                                    sig_state["defer"] = True
                                except SystemExit as exc:
                                    sig_state["defer"] = True
                                    if (
                                        sig_state["received"] is None
                                        and isinstance(exc.code, int)
                                        and exc.code > 128
                                    ):
                                        sig_state["received"] = exc.code - 128
                finally:
                    try:
                        sig_state["defer"] = True
                    except SystemExit as exc:
                        sig_state["defer"] = True
                        if (
                            sig_state["received"] is None
                            and isinstance(exc.code, int)
                            and exc.code > 128
                        ):
                            sig_state["received"] = exc.code - 128
                    stopped = _stop_process_group(process)
                    if cleanup_authorized is not None and status["ok"]:
                        sent, rc = stopped
                        expected = {
                            0,
                            -signal.SIGTERM,
                            -signal.SIGKILL,
                            128 + signal.SIGTERM,
                            128 + signal.SIGKILL,
                        }
                        if rc not in expected or (
                            not sent and not (rc == 0 and cleanup_authorized())
                        ):
                            phase("server_exit")
                            raise StartupError("server_exit_during_cleanup")
    finally:
        if is_main:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
        if sig_state["received"] is not None:
            raise SystemExit(128 + sig_state["received"])
        if wait_error is not None:
            raise wait_error


def _chat_completion(payload):
    with request(
        "/v1/chat/completions", json.dumps(payload).encode(), timeout=180
    ) as response:
        return json.load(response)


def _score_model_sanity(payload):
    answers = []
    for prompt, expected in MODEL_SANITY_QUESTIONS:
        messages = [{"role": "user", "content": prompt}]
        answer = _chat_completion({**payload, "messages": messages})["choices"][0]
        finish = answer.get("finish_reason")
        if finish not in ("stop", "length"):
            raise ValueError(
                f"incomplete non-streaming response (finish_reason={finish!r})"
            )
        # Without a reasoning parser, GLM returns reasoning and the answer together.
        content = answer["message"].get("content")
        final = content.rsplit("</think>", 1)[-1] if isinstance(content, str) else ""
        # A truncated answer can look correct even when it is only a prefix.
        matched = finish == "stop" and (
            final.strip(" \t\r\n*_`'\".!").casefold() == expected.casefold()
        )
        answers.append(
            {
                "prompt": prompt,
                "expected": expected,
                "correct": matched,
                "response": answer,
            }
        )

    correct = sum(item["correct"] for item in answers)
    report = {
        "correct": correct,
        "total": len(answers),
        "required": MODEL_SANITY_MIN_CORRECT,
        "answers": answers,
    }
    (RESULTS / "chat-probe-response.json").write_text(json.dumps(report) + "\n")
    score = f"Model Sanity scored {correct}/{len(answers)} correct (need {MODEL_SANITY_MIN_CORRECT})"
    print(score, flush=True)
    if correct < MODEL_SANITY_MIN_CORRECT:
        raise ValueError(score)


def _check_fast_sanity(payload):
    completion = _chat_completion(payload)
    answer = completion["choices"][0]
    (RESULTS / "chat-probe-response.json").write_text(json.dumps(answer) + "\n")
    message = answer["message"]
    content = message.get("content")
    text_fields = (content, message.get("reasoning_content"))
    has_text = any(isinstance(field, str) and field.strip() for field in text_fields)
    if not has_text:
        # Fast Sanity requires dummy weights, which can emit only newlines.
        # Accept whitespace only when the server confirms the full token budget.
        usage = completion.get("usage")
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        has_text = (
            answer.get("finish_reason") == "length"
            and type(tokens) is int
            and tokens == payload["max_tokens"] > 0
            and any(isinstance(field, str) and field for field in text_fields)
        )
    if not has_text or not answer.get("finish_reason"):
        raise ValueError("incomplete non-streaming response")


def probes(cfg, *, fast):
    phase("chat_probe")
    if not fast:
        # Use the first question again for the independent streaming check.
        cfg = {**cfg, "prompt": MODEL_SANITY_QUESTIONS[0][0]}
    payload = probe_payload(cfg, model=MODEL, fast=fast)
    if fast:
        _check_fast_sanity(payload)
    else:
        _score_model_sanity(payload)

    payload["stream"] = True
    token_seen = False
    finish_seen = False
    done_seen = False
    with request(
        "/v1/chat/completions", json.dumps(payload).encode(), timeout=180
    ) as response:
        if response.headers.get_content_type() != "text/event-stream":
            raise ValueError("expected SSE")
        for raw_line in response:
            line = raw_line.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_seen = True
                break
            choice = json.loads(data)["choices"][0]
            token_seen |= any(
                bool(choice["delta"].get(field))
                for field in ("content", "reasoning_content")
            )
            finish_seen |= bool(choice.get("finish_reason"))
    if not (token_seen and finish_seen and done_seen):
        raise ValueError("incomplete SSE response")


def metrics_zero(text, names):
    values = {name: [] for name in names}
    for line in text.splitlines():
        match = re.fullmatch(r"([\w:]+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?", line)
        if match and match[1] in values:
            values[match[1]].append(float(match[2]))
    return all(
        samples and all(value == 0 for value in samples) for samples in values.values()
    )


def wait_zero(*names):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        with request("/metrics") as response:
            if metrics_zero(response.read().decode(), names):
                return
        time.sleep(1)
    raise TimeoutError("required metrics did not reach zero")


def flush():
    phase("cache_flush")
    wait_zero("sglang:num_running_reqs", "sglang:num_queue_reqs")
    with request("/flush_cache?timeout=10", b"") as response:
        if response.status != 200:
            raise ValueError("cache flush rejected")
    wait_zero("sglang:num_used_tokens")


def read_eval_reviews(directory, expected, score, count):
    # EvalScope's reviewed rows are the gate, together with the aggregate report.
    (source,) = directory.glob("**/reviews/*/gsm8k_main.jsonl")
    rows = {}
    with source.open() as contents:
        for line in contents:
            if not line.strip():
                continue
            row = json.loads(line)
            marking = row["sample_score"]
            question = marking.get("sample_id", row.get("index"))
            if type(question) not in (str, int) or not str(question).strip():
                raise ValueError("unstable question ID")
            question = str(question)
            if question in rows:
                raise ValueError("duplicate question ID")
            result = marking["score"]
            value = result["value"]
            if isinstance(value, dict):
                value = value.get("accuracy", value.get("acc"))
            if (
                result["status"] != "success"
                or result.get("main_score_name") not in (None, "accuracy", "acc")
                or type(value) not in (int, float)
                or value not in (0, 1)
            ):
                raise ValueError("missing binary question score")
            rows[question] = bool(value)
    correct = sum(rows.values())
    if not (
        len(rows) == expected == count
        and math.isfinite(score)
        and 0 <= score <= 1
        and correct == round(score * count)
        and abs(correct / count - score) <= 1 / count
    ):
        raise ValueError("question-level results did not reconcile")
    return rows, correct


def evaluate(stage, config, base_url=HOST):
    from evalscope import TaskConfig, run_task

    phase("gsm8k_eval")
    dataset = _load_yaml(REPO_ROOT / "test/ppu/policy/datasets/gsm8k.yaml")
    golden_path, chip = golden_path_for({**config, "tier": "model_sanity"})
    try:
        golden = json.loads((REPO_ROOT / golden_path).read_text())
    except FileNotFoundError as exc:
        if config.get("accuracy_baseline_established") is not False and (
            chip != "810e" or config.get("gsm8k")
        ):
            raise ValueError(f"missing measured GSM8K golden: {golden_path}") from exc
        golden = None
    else:
        if not isinstance(golden, dict):
            raise ValueError(f"invalid GSM8K golden: {golden_path}")
    if config.get("gsm8k"):
        # Use the checkpoint generation settings for both Decode and PD.
        # On the first run use the standard full-dataset generation budget.
        stage = {
            "dataset": "gsm8k@2026-11",
            "limit": None,
            "seed": 42,
            "eval_batch_size": 16,
            "generation": golden["generation"]
            if golden is not None
            else {
                "temperature": 1.0,
                "top_p": 1.0,
                "max_tokens": 10240,
            },
        }
    expected = dataset["num_expected"]
    dataset_id = f"{dataset['id']}@{dataset['version']}"
    dataset_options = {
        key: dataset[key] for key in ("subset_list", "few_shot_num", "few_shot_random")
    }
    if (
        dataset["scoring"] != "evalscope-default"
        or expected != 1319
        or stage["dataset"] != dataset_id
        or stage["limit"] is not None
    ):
        raise ValueError("GSM8K evaluation contract mismatch")
    if golden is not None and (
        golden["schema_version"] != 2
        or golden["benchmark"] != "gsm8k"
        or golden["chip"] != chip
        or golden["model"] != config["golden_model_key"]
        or golden["checkpoint"] != config["hf_model_id"]
        # An exact checkpoint on the same board can reuse an accuracy reference
        # measured at another TP. Its serving layout is measurement provenance.
        or type(golden["serving"]["ppu_count"]) is not int
        or golden["serving"]["ppu_count"] < 1
        or ("precision" in golden and golden["precision"] != config.get("precision"))
        or golden["generation"] != stage["generation"]
        or golden["dataset"]
        != {**dataset_options, "num_expected": expected, "dataset_id": dataset_id}
        or golden["tolerance"] != {"mode": "band", "abs": GSM8K_GOLDEN_BAND_ABS}
    ):
        raise ValueError("golden evaluation contract mismatch")
    directory = RESULTS / "evalscope"
    options = eval_task_options(
        stage,
        model=MODEL,
        api_url=base_url + "/v1",
        dataset_options=dataset_options,
        filters=dataset["filters"],
        dataset_path=os.environ.get("PPU_CI_GSM8K_PATH", "/assets/gsm8k"),
        work_dir=directory,
    )
    report = run_task(task_cfg=TaskConfig(**options))["gsm8k"]
    score = float(
        report.score
        if getattr(report, "score", None) is not None
        else report.metrics[0].score
    )
    count = (
        report.num
        if getattr(report, "num", None) is not None
        else report.metrics[0].num
    )
    rows, correct = read_eval_reviews(directory, expected, score, count)
    with (RESULTS / "gsm8k_per_question.jsonl").open("w") as stream:
        for question, answer in rows.items():
            stream.write(
                json.dumps({"question_id": question, "correct": answer}) + "\n"
            )
    result = {
        "gsm8k_score": score,
        "gsm8k_correct": correct,
        "gsm8k_count": count,
        "baseline_established": golden is not None,
    }
    if golden is not None:
        result.update(
            golden_score=golden["score"],
            accuracy_within_band=abs(score - golden["score"]) <= GSM8K_GOLDEN_BAND_ABS,
        )
    return result


def bench_module_name():
    if (REPO_ROOT / "python/sglang/benchmark/serving.py").is_file():
        return "sglang.benchmark.serving"
    return (
        "sglang.benchmark.serving"
        if importlib.util.find_spec("sglang") is not None
        and importlib.util.find_spec("sglang.benchmark.serving") is not None
        else "sglang.bench_serving"
    )


def _offline_random_dataset():
    """Permit a single local ShareGPT snapshot without a Hub refs/main file."""
    cache = os.environ.get("HF_HUB_CACHE")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not cache:
        return None
    root = Path(cache) / "datasets--anon8231489123--ShareGPT_Vicuna_unfiltered"
    if (root / "refs/main").is_file():
        return None  # Respect the Hub's explicit revision.
    name = "ShareGPT_V3_unfiltered_cleaned_split.json"
    files = [p for p in (root / "snapshots").glob(f"*/{name}") if p.is_file()]
    if len(files) != 1 or not files[0].resolve().is_relative_to(root.resolve()):
        raise ValueError(
            "Offline random benchmark needs ShareGPT_Vicuna_unfiltered "
            "with refs/main or one unambiguous cached snapshot"
        )
    return str(files[0])


def bench(
    stage,
    config,
    concurrency,
    requests,
    label,
    *,
    base_url=None,
    served_name=MODEL,
    timeout=900,
    check=None,
    gsp=False,
):
    phase("micro_e2e")
    output = RESULTS / f"bench-{label}-{concurrency}.jsonl"
    args = bench_argv(
        stage,
        module_name=bench_module_name(),
        model_path=config["resolved_model"],
        tokenizer_path=config["resolved_tokenizer"],
        served_name=served_name,
        concurrency=concurrency,
        requests=requests,
        output=output,
        base_url=base_url,
        gsp=gsp,
    )
    if gsp and stage["input"]["prefix_length"] == 0:
        dataset = _offline_random_dataset()
        if dataset is not None:
            args.extend(["--dataset-path", dataset])
    parsed = _run_bench_command(args, output, timeout, check, preserve_cache=gsp)
    if parsed["completed"] != requests or parsed["max_concurrency"] != concurrency:
        raise ValueError("native benchmark did not complete every request")
    if gsp:
        _pd_bench_metrics(
            parsed, stage["input"], concurrency, requests, config["ppu_count"]
        )
    return parsed


def _run_bench_command(
    args, output, timeout, check, *, preserve_cache=False, stdin=None
):
    # The client automatically flushes the server cache in CI. Preserve
    # the configured warmup semantics in both monitored and local runs.
    env = {**os.environ, "SGLANG_IS_IN_CI": "0"} if preserve_cache else None
    with output.with_suffix(".log").open("wb") as log:
        if check is None:
            subprocess.run(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=True,
                env=env,
            )
        else:
            check()
            process = subprocess.Popen(
                args,
                stdin=stdin,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=env,
            )
            try:
                deadline = time.monotonic() + timeout
                while True:
                    check()
                    rc = process.poll()
                    if rc is not None:
                        if rc != 0:
                            raise subprocess.CalledProcessError(rc, args)
                        break
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(args, timeout)
                    time.sleep(0.2)
                check()
            finally:
                _stop_process_group(process)
    (row,) = output.read_text().splitlines()
    return json.loads(row)


def run_evaluation(stage, config, *, base_url=HOST, check=None):
    eval_site = os.environ.get("PPU_CI_EVAL_SITE")
    if not eval_site:
        return evaluate(stage, config, base_url)
    args = [
        stage,
        {
            key: config[key]
            for key in (
                "golden_model_key",
                "hf_model_id",
                "ppu_count",
                "hardware",
                "precision",
                "gsm8k",
                "accuracy_baseline_established",
            )
            if key in config
        },
        base_url,
    ]
    launcher = (
        "import runpy, sys; sys.path[:0] = sys.argv[1:3]; del sys.argv[1:3]; "
        "runpy.run_module('recipe_runner', run_name='__main__')"
    )
    phase("gsm8k_eval")
    cmd = [
        sys.executable,
        "-I",
        "-S",
        "-B",
        "-c",
        launcher,
        eval_site,
        str(Path(__file__).resolve().parent),
        "--eval-worker",
    ]
    result = RESULTS / "gsm8k-result.json"
    if check is not None:
        # While EvalScope runs, keep observing server exits and peer failures.
        with tempfile.TemporaryFile() as request_data:
            request_data.write(json.dumps(args).encode())
            request_data.seek(0)
            return _run_bench_command(
                cmd, result, PD_GSM8K_TIMEOUT_S, check, stdin=request_data
            )
    with (RESULTS / "evalscope.log").open("wb") as log:
        subprocess.run(
            cmd,
            input=json.dumps(args).encode(),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return json.loads(result.read_text())


def _checkpoint_target(config):
    repo = checkpoint_lookup_id(config)
    revision = _model_revision(config["hf_model_id"])
    if config.get("requires_assets_map") and (
        revision is not None
        or os.environ.get("PPU_CI_CHECKPOINT_REPO") != repo
        or not os.environ.get("PPU_CI_CHECKPOINT_PATH")
    ):
        raise ValueError(f"variant requires local asset mapping for {repo}")
    return repo, revision


def _model_revision(repo_id):
    pinned_repo = os.environ.get("PPU_CI_HF_MODEL_REVISION_REPO")
    if pinned_repo is None or repo_id == pinned_repo:
        return os.environ.get("PPU_CI_HF_MODEL_REVISION")
    return None


def _dataset_checkpoint(repo_id):
    """Look only in the dataset's conventional owner[/version]/name layout."""
    cache_root = os.environ.get("PPU_CI_HF_CACHE_ROOT")
    if not cache_root or repo_id.count("/") != 1:
        return None
    owner, name = repo_id.split("/", 1)
    root = Path(cache_root).parent / "checkpoints" / "LLM"
    parent = root / owner
    if not parent.is_dir():
        return None
    if not parent.resolve().is_relative_to(root.resolve()):
        raise ValueError("out-of-tree dataset checkpoint owner")
    candidates = [parent / name]
    candidates.extend(
        version / name
        for version in parent.iterdir()
        if re.fullmatch(r"v[0-9]+(?:\.[0-9]+)*", version.name)
    )
    matches = [path for path in candidates if path.is_dir()]
    if not matches:
        return None
    if len(matches) != 1 or not matches[0].resolve().is_relative_to(root.resolve()):
        raise ValueError("ambiguous or out-of-tree dataset checkpoint")
    return matches[0]


def _local_checkpoint(path, *, require_weights):
    if not path.is_absolute() or ".." in path.parts or not path.is_dir():
        raise ValueError("local checkpoint directory is unavailable")
    path = path.resolve(strict=True)
    files = _validate_checkpoint(path, require_weights=require_weights)
    # Track the metadata and shard inventory without reading entire model weights.
    digest = hashlib.sha256()
    for name in sorted(files):
        file = path / name
        if not file.resolve(strict=True).is_relative_to(path):
            raise ValueError("local checkpoint file outside model directory")
        info = file.stat()
        digest.update(json.dumps([name, info.st_size, info.st_mtime_ns]).encode())
        if name in {"config.json", "model.safetensors.index.json", "tokenizer.json"}:
            digest.update(file.read_bytes())
    revision = "local:" + digest.hexdigest()
    print(f"Using local checkpoint {revision}", flush=True)
    return str(path), revision


def _offline_hf_revision(repo_id):
    from huggingface_hub.file_download import repo_folder_name
    from huggingface_hub.utils import validate_repo_id

    validate_repo_id(repo_id)
    cache = Path(os.environ["HF_HUB_CACHE"])
    repo_dir = cache / repo_folder_name(repo_id=repo_id, repo_type="model")
    try:
        ref = repo_dir / "refs/main"
        return ref.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None


def cached_model_path(repo_id, revision, *, require_weights=True):
    _validate_hf_model_id(repo_id, context="checkpoint")
    # The Hub limits the name component to 96 characters. Longer names
    # identify raw checkpoints only, even when the Hub cache is mounted.
    local_only = len(repo_id.split("/", 1)[1]) > 96
    # An explicit revision always wins, including a peer's locked snapshot.
    pinned = revision is not None
    if pinned and local_only:
        raise ValueError("a local-only checkpoint cannot use a pinned HF revision")
    if not pinned and os.environ.get("PPU_CI_CHECKPOINT_REPO") == repo_id:
        return _local_checkpoint(
            Path(os.environ["PPU_CI_CHECKPOINT_PATH"]), require_weights=require_weights
        )
    if not pinned and not local_only:
        revision = _offline_hf_revision(repo_id)

    if revision is None or not re.fullmatch(r"[0-9a-f]{40}", revision):
        local = None if pinned else _dataset_checkpoint(repo_id)
        if local is not None:
            if revision is not None:
                print("Invalid refs/main, trying dataset checkpoint", flush=True)
            return _local_checkpoint(local, require_weights=require_weights)
        if revision is not None:
            raise ValueError("expected a pinned model snapshot")
        source = (
            "dataset checkpoint"
            if local_only
            else "offline refs/main or dataset checkpoint"
        )
        raise FileNotFoundError(f"no {source} for {repo_id}")

    from huggingface_hub import snapshot_download

    cache = Path(os.environ["HF_HUB_CACHE"])
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache,
            local_files_only=True,
        )
    )
    if snapshot.name != revision:
        raise ValueError("expected a pinned model snapshot")
    _validate_checkpoint(snapshot, require_weights=require_weights)
    return str(snapshot.resolve(strict=True)), revision


def _validate_checkpoint(snapshot, *, require_weights):
    files = {"config.json", "tokenizer.json"}
    config_path = snapshot / "config.json"
    if not config_path.is_file() or not config_path.stat().st_size:
        raise ValueError("offline model snapshot lacks config metadata")
    tokenizer = snapshot / "tokenizer.json"
    if not tokenizer.is_file() or not tokenizer.stat().st_size:
        config = json.loads(config_path.read_text())
        kimi_tokenizer_files = (
            "tokenizer_config.json",
            "tiktoken.model",
            "tokenization_kimi.py",
            "tool_declaration_ts.py",
        )
        if config.get("model_type") != "kimi_k25" or any(
            not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0
            for name in kimi_tokenizer_files
        ):
            raise ValueError("offline model snapshot lacks tokenizer metadata")
        files.remove("tokenizer.json")
        files.update(kimi_tokenizer_files)
    if require_weights:
        try:
            index_text = (snapshot / "model.safetensors.index.json").read_text()
        except FileNotFoundError:
            shards = {"model.safetensors"}
        else:
            files.add("model.safetensors.index.json")
            shards = set(json.loads(index_text)["weight_map"].values())
        if not shards or any(
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or not (snapshot / name).is_file()
            or (snapshot / name).stat().st_size == 0
            for name in shards
        ):
            raise ValueError("offline model snapshot has missing shards")
        files.update(shards)
    return files


def _resolve_gang_snapshot(
    hf_model_id: str,
    revision: str | None,
    *,
    nnodes: int,
    node_rank: int,
    barrier_dir: Path | None,
    timeout_s: float = 1800.0,
    poll_s: float = 0.5,
    read_record=None,
) -> tuple[str, str]:
    """Ensure every node in a multi-node gang resolves the exact same snapshot."""
    if nnodes <= 1 or revision is not None or barrier_dir is None:
        return cached_model_path(hf_model_id, revision)
    manifest = "snapshot-revision.json"
    if node_rank == 0:
        try:
            model_path, snapshot_revision = cached_model_path(hf_model_id, None)
            _barrier_write(
                barrier_dir,
                manifest,
                {"hf_model_id": hf_model_id, "revision": snapshot_revision},
            )
            return model_path, snapshot_revision
        except Exception:
            _barrier_write(
                barrier_dir,
                "fail-rank-0.json",
                {"rank": 0, "exit_code": 1, "reason": "model_cache_check"},
            )
            raise
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        names = _barrier_names(barrier_dir)
        peers = _peer_failures(barrier_dir, own_rank=node_rank)
        if peers or (_rank0_done_status(barrier_dir) is not None):
            _barrier_write(
                barrier_dir,
                f"exit-rank-{node_rank}.json",
                {
                    "rank": node_rank,
                    "exit_code": 1,
                    "reason": "peer_failed" if peers else "rank0_error",
                    "propagated": True,
                },
            )
            raise RuntimeError("rank 0 failed before publishing model snapshot")
        if manifest in names:
            payload = (
                read_record(manifest)
                if read_record is not None
                else json.loads((barrier_dir / manifest).read_text(encoding="utf-8"))
            )
            locked_revision = payload.get("revision")
            if payload.get("hf_model_id") != hf_model_id or not isinstance(
                locked_revision, str
            ):
                raise ValueError("mismatched gang snapshot metadata")
            if locked_revision.startswith("local:"):
                local = cached_model_path(hf_model_id, None)
                if local[1] != locked_revision:
                    raise ValueError("mismatched gang checkpoint revision")
                return local
            return cached_model_path(hf_model_id, locked_revision)
        time.sleep(poll_s)
    raise TimeoutError("timed out waiting for rank 0 snapshot revision")


@contextlib.contextmanager
def _pd_no_proxy(addresses):
    """Bypass proxies only for the gang; preserve external download proxies."""
    original = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
    entries = [
        entry.strip()
        for value in original.values()
        for entry in (value or "").split(",")
        if entry.strip()
    ]
    merged = ",".join(
        dict.fromkeys([*entries, *addresses, "127.0.0.1", "localhost", "::1"])
    )
    try:
        os.environ.update(NO_PROXY=merged, no_proxy=merged)
        yield
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _pd_ipv4(host):
    address = ipaddress.IPv4Address(host)
    if (
        address.is_loopback
        or address.is_unspecified
        or address.is_multicast
        or address.is_link_local
        or address.is_reserved
    ):
        raise ValueError("PD requires a peer-facing IPv4 address")
    return str(address)


def _pd_host_address(rendezvous):
    keys = (
        ("SGLANG_HOST_IP", "POD_IP")
        if rendezvous
        else ("SGLANG_HOST_IP", "POD_IP", "HOST_IP")
    )
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        for key in keys:
            if os.environ.get(key):
                host = _pd_ipv4(os.environ[key])
                if not rendezvous:
                    sock.bind((host, 0))  # Reject addresses not assigned to this host.
                return host
        # UDP connect selects a source address without sending a packet. The
        # collocated job has no rendezvous peer; use the default IPv4 route.
        host, port = rendezvous.rsplit(":", 1) if rendezvous else ("192.0.2.1", "9")
        try:
            sock.connect((_pd_ipv4(host), int(port)))
            return _pd_ipv4(sock.getsockname()[0])
        except (OSError, ValueError):
            if rendezvous:
                raise
        host = _pd_ipv4(socket.gethostbyname(socket.gethostname()))
        sock.bind((host, 0))
        return host


def _pd_read(root, name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("invalid PD barrier record name")
    if name not in _barrier_names(root):
        return None
    fd = os.open(root / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_mode & 0o077
            or info.st_size > 65536
        ):
            raise ValueError("invalid private PD barrier record")
        payload = stream.read(65537)
    if len(payload) > 65536:
        raise ValueError("oversized PD barrier record")

    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate PD record key")
            result[key] = value
        return result

    record = json.loads(payload, object_pairs_hook=unique)
    if not isinstance(record, dict):
        raise ValueError("invalid PD barrier payload")
    return record


def _pd_mooncake_env(gid):
    return {"MC_GID_INDEX": str(gid["index"]), "MC_IB_PORT": str(gid["port"])}


def _pd_probe(gid, node_rank, barrier, digest, *, hosts, prefill, local_engines):
    def run_engine(rank):
        # Bound native RDMA initialization and synchronous writes in a short-lived
        # process. Never share its registered memory with a model server.
        payload = dict(
            rank=rank,
            node_rank=node_rank,
            hosts=hosts,
            prefill=prefill,
            devices=gid["devices"],
            family=gid["family"],
            barrier=str(barrier),
            config_digest=digest,
        )
        try:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).with_name("recipe_pd_probe.py")),
                ],
                input=json.dumps(payload),
                text=True,
                env={**os.environ, **_pd_mooncake_env(gid)},
                check=True,
                timeout=90,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(
                f"PD RoCE probe {rank} failed on node rank {node_rank}: {exc}",
                flush=True,
            )
            return False
        return True

    if len(local_engines) == 1:
        return run_engine(local_engines[0])
    # A mixed host needs independent engines with simultaneous lifetimes.
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(local_engines)) as pool:
        results = list(pool.map(run_engine, local_engines))
    return all(results)


def _pd_role_config(config, role, index, addresses, gid):
    pd = config["pd_config"]
    placements = role["placements"]
    placement = placements[index]
    rank = pd["nodes"][placement["node"]]["rank"]
    leader = pd["nodes"][placements[0]["node"]]["rank"]
    flags, role_env = substitute_validation_placeholders(
        role["resolved"]["argv"][5:],
        role["resolved"]["server_env"],
        values={
            "kv_ip": addresses[rank],
            "kv_port": role["bootstrap_port"],
            "ib_devices": ",".join(gid["devices"]),
            "node_rank": index,
            "master_addr": addresses[leader],
            "master_port": role.get("dist_port", role["nccl_port"]),
        },
    )
    # The allocator reserves a whole host even for a narrow prefill role.
    width = config["devices_per_node"]
    visible = [
        device.strip()
        for device in os.environ.get(
            "CUDA_VISIBLE_DEVICES", ",".join(map(str, range(width)))
        ).split(",")
    ]
    if len(visible) != width or len(set(visible)) != width or not all(visible):
        raise ValueError("PD assigned devices do not match the node allocation")
    role_env.update(
        CUDA_VISIBLE_DEVICES=",".join(visible[i] for i in placement["devices"]),
        NNODES=str(len(placements)),
        RANK=str(index),
        NODE_RANK=str(index),
        MASTER_ADDR=addresses[leader],
        MASTER_PORT=str(role.get("dist_port", role["nccl_port"])),
        SGLANG_HOST_IP=addresses[rank],
    )
    role_env.update(_pd_mooncake_env(gid))
    # Apply the scoped bypass AFTER role overrides, not before the final merge.
    role_env.update({key: os.environ[key] for key in ("NO_PROXY", "no_proxy")})
    return {
        "argv": [
            *role["resolved"]["argv"][:5],
            *flags,
            "--nccl-port",
            str(role["nccl_port"]),
        ],
        "server_env": role_env,
    }


def _pd_router_args(pd, endpoints, *, mini_lb=True):
    router = pd["router"]
    args = [
        "--pd-disaggregation",
        "--host",
        "0.0.0.0",
        "--port",
        str(router["port"]),
    ]
    policy = router["policy"]
    if policy == "random" and mini_lb:
        args += ["--mini-lb", "--policy", "random"]
    else:
        args += [
            "--prometheus-host",
            "127.0.0.1",
            "--prometheus-port",
            str(router["metrics_port"]),
            "--shutdown-grace-period-secs",
            "0",
            "--request-timeout-secs",
            str(pd["request_timeout_s"]),
        ]
        if policy == "cache_aware":
            args += ["--prefill-policy", policy]
        elif policy != "default":
            args += ["--policy", policy]
        if "worker_startup_timeout_s" in router:
            args += [
                "--worker-startup-timeout-secs",
                str(router["worker_startup_timeout_s"]),
            ]
    for name, role in pd["roles"].items():
        args += (
            ["--prefill", endpoints[name], str(role["bootstrap_port"])]
            if role["kind"] == "prefill"
            else ["--decode", endpoints[name]]
        )
    return args


def _pd_validate_router(pd, endpoints):
    """Use MiniLB for random routing if the installed launcher supports it."""
    preflight = (
        "import sys; from sglang_router.launch_router import parse_router_args; "
        "parse_router_args(sys.argv[1:])"
    )
    args = _pd_router_args(pd, endpoints)
    with (RESULTS / "router-validation.log").open("w+b") as log:

        def validate():
            subprocess.run(
                [sys.executable, "-I", "-B", "-c", preflight, *args],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=15,
                check=True,
            )

        try:
            validate()
        except subprocess.CalledProcessError as exc:
            log.seek(0)
            if (
                "--mini-lb" not in args
                or exc.returncode != 2
                or not re.search(rb"unrecognized arguments: --mini-lb\s*$", log.read())
            ):
                raise
            print(
                "PD router does not support --mini-lb, using Rust Router with --policy random",
                flush=True,
            )
            args = _pd_router_args(pd, endpoints, mini_lb=False)
            validate()
    return args


def _pd_health(url, workers=None):
    try:
        with urlopen(
            url + ("/health" if workers is None else "/readiness"), timeout=3
        ) as response:
            if response.status != 200:
                return False
            if (
                workers is not None
                and json.load(response).get("healthy_workers") != workers
            ):
                return False
        with urlopen(url + "/health_generate", timeout=10) as response:
            return response.status == 200
    except (URLError, TimeoutError, OSError, http.client.HTTPException, ValueError):
        return False


_CHAT_BACKEND = "sglang-oai-chat"
_CHAT_PATH = "/v1/chat/completions"
_CHAT_DATASET = "calibrated-shared-chat-v1"
_CHAT_TEMPLATE = {"thinking": False}
_CHAT_INTRO = (
    "Use the following reference material to answer the question at the end.\n\n"
)
_CHAT_WORDS = tuple(
    " " + word
    for word in (
        "data model test input output text token system result example "
        "total report request response step value"
    ).split()
)


def _pd_chat_messages(text):
    return [{"role": "user", "content": text}]


def _pd_chat_suffix(seed, index, count):
    rng = random.Random((seed << 32) + index)
    return (
        "\n\nQuestion context:"
        + "".join(rng.choices(_CHAT_WORDS, k=count))
        + "\nSummarize the material in detail."
    )


def _pd_chat_post(url, **payload):
    body = {"model": MODEL, "chat_template_kwargs": _CHAT_TEMPLATE, **payload}
    req = Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urlopen(req, timeout=90)


def _pd_chat_probe(base_url, text):
    usage = None
    done = content = False
    with _pd_chat_post(
        base_url + _CHAT_PATH,
        messages=_pd_chat_messages(text),
        max_completion_tokens=16,
        temperature=0,
        ignore_eos=True,
        stream=True,
        stream_options={"include_usage": True},
        return_cached_tokens_details=True,
    ) as response:
        for line in response:
            field, _, value = line.strip().partition(b":")
            if field != b"data":
                continue
            value = value.strip()
            if value == b"[DONE]":
                done = True
                break
            chunk = json.loads(value)
            if chunk.get("error"):
                raise ValueError("PD Chat probe returned a stream error")
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                content |= bool(delta.get("content") or delta.get("reasoning_content"))
            usage = chunk.get("usage") or usage
    if not done or not content or not usage or usage.get("completion_tokens") != 16:
        raise ValueError(
            "PD Chat probe missing content, final usage, or stream terminator"
        )
    return usage


def _pd_chat_prepare(stage, prefill_url, base_url, check):
    check()
    _pd_chat_probe(base_url, "Write a clear sentence about the ocean.")
    spec, seed = stage["input"], stage["seed"]
    prefix, length = spec["prefix_length"], spec["input_length"]
    warm_length = prefix + 32

    def tokens(text):
        check()
        with _pd_chat_post(
            prefill_url + "/tokenize", messages=_pd_chat_messages(text)
        ) as response:
            encoded = json.load(response)
        ids = encoded["tokens"]
        if not isinstance(ids, list) or len(ids) != encoded["count"]:
            raise ValueError("PD Chat tokenizer returned inconsistent length")
        return ids

    def calibrate(render, count, target, limit):
        for _ in range(12):
            if not 1 <= count <= limit:
                break
            text = render(count)
            ids = tokens(text)
            if len(ids) == target:
                return text, ids, count
            count += target - len(ids)
        raise ValueError("PD Chat could not calibrate the rendered prompt length")

    words = random.Random(seed).choices(_CHAT_WORDS, k=prefix * 2)
    shared, warm_ids, _ = calibrate(
        lambda n: _CHAT_INTRO + "".join(words[:n]), prefix, warm_length, len(words)
    )
    _, first, suffix_words = calibrate(
        lambda n: shared + _pd_chat_suffix(seed, 0, n),
        length - prefix,
        length,
        2 * (length - prefix),
    )
    for index in (0, 1, 2, 3, 4, 5, 6, 7, 1_000_000):
        ids = (
            first
            if index == 0
            else tokens(shared + _pd_chat_suffix(seed, index, suffix_words))
        )
        if len(ids) != length or ids[:prefix] != warm_ids[:prefix]:
            raise ValueError(
                "PD Chat template did not preserve the required token prefix"
            )
    shared_path = RESULTS / f"bench-{stage['id']}-chat-shared.txt"
    shared_path.write_text(shared)
    return shared, shared_path, warm_length, suffix_words


def _pd_chat_bench(
    config,
    base_url,
    shared_path,
    stage,
    spec,
    suffix_words,
    concurrency,
    count,
    label,
    check,
):
    output = RESULTS / f"bench-{label}-{concurrency}.jsonl"
    args = chat_bench_argv(
        stage,
        spec,
        scripts_dir=Path(__file__).resolve().parent,
        base_url=base_url,
        tokenizer_path=config["resolved_tokenizer"],
        shared_path=shared_path,
        output=output,
        concurrency=concurrency,
        requests=count,
        suffix_words=suffix_words,
    )
    return _run_bench_command(
        args, output, stage["timeout_s"], check, preserve_cache=True
    )


def _pd_check_chat_response(result, inp, out):
    if not result.success:
        return result
    usage = result.stream_usage
    if not result.stream_done or not result.generated_text:
        result.error = "PD Chat response missing content or stream terminator"
    elif (
        type(usage) is not dict
        or type(usage.get("prompt_tokens")) is not int
        or type(usage.get("completion_tokens")) is not int
        or (usage["prompt_tokens"], usage["completion_tokens"]) != (inp, out)
    ):
        result.error = (
            "PD Chat response did not report the expected actual token counts"
        )
    else:
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if type(details) is dict else None
        if type(cached) is int and 0 <= cached <= inp:
            result.cached_tokens = cached
            return result
        result.error = "PD Chat response missing valid cached-token usage"
    result.success = False
    return result


def _pd_chat_worker(
    base_url,
    tokenizer_path,
    shared_path,
    output,
    seed,
    count,
    concurrency,
    inp,
    out,
    suffix_words,
):
    from sglang.benchmark import serving
    from sglang.benchmark.datasets import DatasetRow

    seed, count, concurrency, inp, out, suffix_words = map(
        int, (seed, count, concurrency, inp, out, suffix_words)
    )
    shared = Path(shared_path).read_text()
    common = _pd_chat_messages(shared) if suffix_words == 0 else None
    rows = [
        DatasetRow(
            prompt=common
            or _pd_chat_messages(shared + _pd_chat_suffix(seed, i, suffix_words)),
            prompt_len=inp,
            output_len=out,
        )
        for i in range(count)
    ]
    serving.set_global_args(
        SimpleNamespace(
            backend=_CHAT_BACKEND,
            dataset_name=_CHAT_DATASET,
            num_prompts=count,
            disable_ignore_eos=False,
            disable_stream=False,
            cache_report=True,
            goodput=None,
            output_details=True,
            output_file=output,
            plot_throughput=False,
            random_input_len=inp,
            random_output_len=out,
            random_range_ratio=1.0,
            image_count=None,
            image_resolution=None,
            sharegpt_output_len=None,
            warmup_requests=0,
            mooncake_num_rounds=1,
            profile_steps=None,
        )
    )
    serving.random.seed(seed)
    serving.np.random.seed(seed)
    original_chat = serving.ASYNC_REQUEST_FUNCS[_CHAT_BACKEND]

    async def measured_chat(request_func_input, pbar=None):
        result = await original_chat(request_func_input, pbar)
        return _pd_check_chat_response(result, inp, out)

    serving.ASYNC_REQUEST_FUNCS[_CHAT_BACKEND] = measured_chat
    asyncio.run(
        serving.benchmark(
            backend=_CHAT_BACKEND,
            api_url=base_url + _CHAT_PATH,
            base_url=base_url,
            model_id=MODEL,
            tokenizer=serving.get_tokenizer(tokenizer_path),
            input_requests=rows,
            request_rate=float("inf"),
            max_concurrency=concurrency,
            disable_tqdm=False,
            lora_names=None,
            lora_request_distribution=None,
            lora_zipf_alpha=None,
            extra_request_body={
                "chat_template_kwargs": _CHAT_TEMPLATE,
                "stream_options": {"include_usage": True},
                "return_cached_tokens_details": True,
            },
            profile=False,
            warmup_requests=0,
        )
    )


def _pd_bench_metrics(
    row, spec, concurrency, count, ppu_count, *, chat=False, warmup=False
):
    def number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    backend, dataset = (
        (_CHAT_BACKEND, _CHAT_DATASET)
        if chat
        else (
            "sglang",
            "generated-shared-prefix" if spec["prefix_length"] else "random",
        )
    )
    if (
        row.get("backend") != backend
        or row.get("dataset_name") != dataset
        or type(row.get("completed")) is not int
        or row["completed"] != count
        or type(row.get("max_concurrency")) is not int
        or row["max_concurrency"] != concurrency
    ):
        raise ValueError("incomplete native PD benchmark")
    for key, expected in (
        ("random_input_len", spec["input_length"]),
        ("random_output_len", spec["output_length"]),
        ("random_range_ratio", 1),
    ):
        if not number(row.get(key)) or row[key] != expected:
            raise ValueError("PD benchmark fixed IO mismatch")
    # Native random requests are sent as text. The client counts the sampled
    # IDs (less tokenizer special tokens) for throughput, whereas cache usage
    # and input_lens count the server's re-tokenized prompts.
    target = spec["input_length"]
    text_input = dataset == "random"
    prompt_lengths = row.get("input_lens")
    if (
        not isinstance(prompt_lengths, list)
        or len(prompt_lengths) != count
        or any(type(n) is not int or n <= 0 for n in prompt_lengths)
    ):
        raise ValueError("PD benchmark request details mismatch")
    if text_input:
        # Bound both individual outliers and aggregate drift. Opposite errors
        # must not cancel each other out in an otherwise plausible total.
        drift = [abs(n - target) for n in prompt_lengths]
        if max(drift) > max(8, target // 10) or sum(drift) > count * max(
            8, target // 100
        ):
            raise ValueError("native text prompt lengths differ from workload")
    elif any(n != target for n in prompt_lengths):
        raise ValueError("PD benchmark request details mismatch")
    for key, expected in (
        ("output_lens", spec["output_length"]),
        ("errors", None),
    ):
        values = row.get(key)
        if (
            not isinstance(values, list)
            or len(values) != count
            or any(
                (
                    value not in (None, "")
                    if key == "errors"
                    else type(value) is not int or value != expected
                )
                for value in values
            )
        ):
            raise ValueError("PD benchmark request details mismatch")
    duration = row.get("duration")
    if not number(duration) or duration <= 0:
        raise ValueError("invalid PD benchmark duration")
    input_total = row.get("total_input_tokens")
    output_total = count * spec["output_length"]
    min_input = max(1, target - 8) if text_input else target
    if (
        type(input_total) is not int
        or input_total % count
        or not min_input * count <= input_total <= target * count
        or type(row.get("total_output_tokens")) is not int
        or row["total_output_tokens"] != output_total
    ):
        raise ValueError("PD benchmark token totals mismatch")
    for key, total in (
        ("request_throughput", count),
        ("input_throughput", input_total),
        ("output_throughput", output_total),
        ("total_throughput", input_total + output_total),
    ):
        if not number(row.get(key)) or not math.isclose(
            row[key] * duration, total, rel_tol=1e-5
        ):
            raise ValueError("invalid PD benchmark throughput")
    for family in ("ttft", "tpot", "itl", "e2e_latency"):
        for stat_name in ("mean", "median", "p95", "p99"):
            if not number(row.get(f"{stat_name}_{family}_ms")):
                raise ValueError("invalid PD benchmark latency")
    if "cache_report" not in row or "cached_tokens" not in row:
        raise ValueError("missing PD cache report")
    cached, report = row["cached_tokens"], row["cache_report"]
    if (
        not isinstance(cached, list)
        or len(cached) != count
        or any(
            type(v) is not int or not 0 <= v <= n
            for v, n in zip(cached, prompt_lengths)
        )
        or not isinstance(report, dict)
    ):
        raise ValueError("invalid PD cache report")
    server_total = sum(prompt_lengths)
    if (
        report.get("total_prompt_tokens") != server_total
        or report.get("total_cached_tokens") != sum(cached)
        or report.get("cache_hit_rate_pct")
        != round(sum(cached) / server_total * 100, 2)
        or (not chat and not spec["prefix_length"] and any(cached))
    ):
        raise ValueError("inconsistent PD cache report")
    if chat and not warmup and min(cached) < spec["prefix_length"]:
        raise ValueError("PD Chat request missed the required cached prefix")
    if (
        not chat
        and spec["output_length"] > 1
        and sum(cached) < count * spec["prefix_length"]
    ):
        raise ValueError("PD benchmark missed the required cached prefix")
    return {
        "output_throughput": row["output_throughput"],
        "output_throughput_per_ppu": row["output_throughput"] / ppu_count,
        "ttft_mean_ms": row["mean_ttft_ms"],
        "tpot_mean_ms": row["mean_tpot_ms"],
    }


def _pd_performance(config, endpoints, base_url, check):
    phase("micro_e2e")
    golden = config["golden"]
    collecting = config.get("baseline_established") is False
    if collecting:
        if golden is not None:
            raise ValueError("performance collection cannot override a Golden")
    elif (
        not isinstance(golden, dict)
        or golden.get("model") != config["golden_model_key"]
    ):
        raise ValueError("invalid performance Golden identity")
    samples = []
    for stage in config["stages"]:
        spec = stage["input"]
        workload = {key: stage[key] for key in sorted(BENCH_WORKLOAD_FIELDS)}
        validate_performance_workload(workload)
        if not collecting:
            baseline = golden.get("performance", {}).get(stage["id"], {})
            if baseline.get("workload") != workload:
                raise ValueError("performance Golden workload mismatch")
            rules = baseline.get("metrics")
            validate_performance_golden_metrics(rules, stage["engine"])
        chat = stage["engine"] == CHAT_BENCH_ENGINE
        # Shared-prefix workloads prime only the prefix. Native random uses
        # an independent full-shape pass with the same client concurrency.
        warm_length = spec["prefix_length"] or spec["input_length"]
        if chat:
            prefill_url = next(
                endpoints[name]
                for name, role in config["pd_config"]["roles"].items()
                if role["kind"] == "prefill"
            )
            shared, shared_path, warm_length, suffix_words = _pd_chat_prepare(
                stage, prefill_url, base_url, check
            )
        warm_spec = {**spec, "input_length": warm_length, "output_length": 1}
        requests, warmups = stage["request_count"], stage["warmup_count"]
        flush_urls = endpoints.values() if stage["cache"] == "enabled" else ()
        for concurrency in stage["concurrencies"]:
            for repeat in range(1, stage["repeats"] + 1):
                for url in flush_urls:
                    check()
                    with urlopen(
                        Request(url + "/flush_cache", method="POST"), timeout=30
                    ) as response:
                        if response.status != 200 or not response.read(
                            65536
                        ).startswith(b"Cache flushed."):
                            raise ValueError("PD cache flush rejected")
                    check()
                label = f"{stage['id']}-c{concurrency}-r{repeat}"
                if chat:
                    warm_row = _pd_chat_bench(
                        config,
                        base_url,
                        shared_path,
                        stage,
                        warm_spec,
                        0,
                        1,
                        warmups,
                        label + "-warm",
                        check,
                    )
                    _pd_bench_metrics(
                        warm_row,
                        warm_spec,
                        1,
                        warmups,
                        config["ppu_count"],
                        chat=True,
                        warmup=True,
                    )
                    probe = _pd_chat_probe(
                        base_url,
                        shared
                        + _pd_chat_suffix(stage["seed"], 1_000_000, suffix_words),
                    )
                    cached = (probe.get("prompt_tokens_details") or {}).get(
                        "cached_tokens"
                    )
                    if (
                        probe.get("prompt_tokens") != spec["input_length"]
                        or type(cached) is not int
                        or not spec["prefix_length"] <= cached <= spec["input_length"]
                    ):
                        raise ValueError(
                            "PD Chat probe missed the rendered length or cached prefix"
                        )
                    check()
                    row = _pd_chat_bench(
                        config,
                        base_url,
                        shared_path,
                        stage,
                        spec,
                        suffix_words,
                        concurrency,
                        requests,
                        label + "-measure",
                        check,
                    )
                else:
                    kwargs = dict(
                        base_url=base_url,
                        timeout=stage["timeout_s"],
                        check=check,
                        gsp=True,
                    )
                    bench(
                        {**stage, "input": warm_spec}
                        if spec["prefix_length"]
                        else stage,
                        config,
                        1 if spec["prefix_length"] else concurrency,
                        warmups,
                        label + "-warm",
                        **kwargs,
                    )
                    row = bench(
                        stage,
                        config,
                        concurrency,
                        requests,
                        label + "-measure",
                        **kwargs,
                    )
                metrics = _pd_bench_metrics(
                    row, spec, concurrency, requests, config["ppu_count"], chat=chat
                )
                if not collecting and not performance_meets_golden(metrics, rules):
                    raise ValueError("performance Golden gate failed")
                check()
                samples.append(
                    dict(
                        id=stage["id"],
                        concurrency=concurrency,
                        requests=requests,
                        repeat=repeat,
                        workload=workload,
                        metrics=metrics,
                        **(
                            {"baseline_established": False}
                            if collecting
                            else {"golden_passed": True}
                        ),
                    )
                )
    return samples


def _run_pd(config, queue_s, rank, barrier, rendezvous, *, poll_s=1.0):
    pd, digest = config["pd_config"], config["config_digest"]
    if (
        any(p.is_symlink() for p in (barrier, *barrier.parents))
        or not stat.S_ISDIR(barrier.lstat().st_mode)
        or stat.S_IMODE(barrier.lstat().st_mode) != 0o700
        or not re.fullmatch(r"[0-9a-f]{64}", digest)
    ):
        raise ValueError("PD requires a private 0700 barrier and config digest")
    nodes, roles = pd["nodes"], pd["roles"]
    nnodes = len(nodes)
    if type(rank) is not int or not 0 <= rank < nnodes:
        raise ValueError("invalid PD node rank")
    ranks = range(nnodes)
    workers = range(1, nnodes)
    worker_exits = {f"exit-rank-{peer}.json" for peer in workers}
    probing = True
    processes, interrupted, handlers = [], [], {}
    authorized = cleanup_ready = False
    start = time.monotonic()
    ready_deadline = start + pd["ready_timeout_s"]
    deadline = start + config.get(
        "execution_timeout_s",
        pd["ready_timeout_s"]
        + (PD_GSM8K_TIMEOUT_S if config.get("gsm8k") else 0)
        + sum(
            s["timeout_s"] * 2 * len(s["concurrencies"]) * s["repeats"]
            for s in config["stages"]
        )
        + 180,
    )
    result = dict(
        queue_s=queue_s,
        config_digest=digest,
        deployment=config["deployment"],
        parser_checked=True,
        collection="e2e_perf",
        ppu_count=config["ppu_count"],
    )

    def write(name, **payload):
        _barrier_write(barrier, name, dict(rank=rank, config_digest=digest, **payload))

    def read(name, peer):
        record = _pd_read(barrier, name)
        if record is not None and (
            type(record.get("rank")) is not int
            or record["rank"] != peer
            or record.get("config_digest") != digest
        ):
            raise ValueError("PD peer rank or config digest mismatch")
        return record

    def check():
        nonlocal authorized
        if interrupted:
            raise InterruptedError(f"PD interrupted by signal {interrupted[0]}")
        # Observe exits before reading the cleanup grant. Otherwise a peer
        # can receive the grant and exit between our two barrier reads.
        worker_exited = not authorized and not worker_exits.isdisjoint(
            _barrier_names(barrier)
        )
        return_codes = [process.poll() for process in processes]
        if cleanup_ready and not authorized:
            cleanup = read("pd-cleanup.json", 0)
            authorized = cleanup is not None and cleanup.get("status") == "ok"
        for rc in return_codes:
            if rc is not None and not (authorized and rc == 0):
                phase("server_exit")
                raise StartupError("server_exit")
        # A peer may reject the RoCE plan before this rank sees its offers.
        failed_phase = "multinode_network" if probing else "worker_exit"
        if _peer_failures(barrier, own_rank=rank) or (worker_exited and not authorized):
            phase(failed_phase)
            raise StartupError(failed_phase)
        if rank != 0:
            done = _pd_read(barrier, "rank0.done")
            if done is not None and (
                not authorized
                or done.get("status") != "ok"
                or type(done.get("rank")) is not int
                or done["rank"] != 0
                or done.get("config_digest") != digest
            ):
                phase(failed_phase)
                raise StartupError("rank0_error")
        if time.monotonic() >= deadline:
            raise TimeoutError("PD execution timeout")

    def wait(predicate, until):
        while time.monotonic() < until:
            check()
            value = predicate()
            check()
            if value:
                return value
            time.sleep(poll_s)
        phase("multinode_network" if probing else "readiness_timeout")
        raise TimeoutError("PD barrier or readiness timeout")

    def records(prefix, peers):
        docs = [read(f"{prefix}-{r}.json", r) for r in peers]
        return docs if all(doc is not None for doc in docs) else None

    def launch(stack, name, cfg):
        check()
        process = stack.enter_context(
            server(
                cfg,
                name,
                {},
                pd["ready_timeout_s"],
                readiness_check=lambda p: True,
                yield_process=True,
                manage_signals=False,
                cleanup_authorized=lambda: authorized,
            )
        )
        processes.append(process)
        check()

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                handlers[sig] = signal.signal(
                    sig, lambda signum, frame: interrupted.append(signum)
                )
        phase("multinode_network")
        placements = [
            (name, role, index)
            for name, role in roles.items()
            for index, placement in enumerate(role["placements"])
            if nodes[placement["node"]]["rank"] == rank
        ]
        if not placements:
            raise ValueError("PD rank has no role placements")
        root = Path(os.environ.get("RECIPE_GID_SYSFS_ROOT", "/sys/class/infiniband"))
        offers_by_role = [
            candidates(root, {**os.environ, **role["resolved"]["server_env"]})
            for _, role, _ in placements
        ]

        def gid_key(gid):
            return gid["family"], gid["port"], gid["index"]

        # Collocated engines share the NICs verified by the pair of probes.
        local_gids = offers_by_role[0]
        for other_offers in offers_by_role[1:]:
            rails = {gid_key(g): set(g["devices"]) for g in other_offers}
            local_gids = [
                {**g, "devices": shared}
                for g in local_gids
                if (
                    shared := [
                        d for d in g["devices"] if d in rails.get(gid_key(g), ())
                    ]
                )
            ]
        print(f"PD rank {rank} RoCE candidates: {local_gids}", flush=True)
        check()
        write(
            f"pd-node-{rank}.json",
            host=_pd_host_address(rendezvous if nnodes > 1 else ""),
            gids=local_gids,
        )
        docs = wait(lambda: records("pd-node", ranks), ready_deadline)
        addresses = {r: _pd_ipv4(doc["host"]) for r, doc in enumerate(docs)}
        if len(set(addresses.values())) != nnodes:
            raise ValueError("PD requires distinct node addresses")
        # Every rank derives the same dense engine IDs. Deduplicate placements
        # of the same kind on a host, but exercise both engines on mixed hosts.
        kinds_by_rank = [set() for _ in ranks]
        for role in roles.values():
            for placement in role["placements"]:
                kinds_by_rank[nodes[placement["node"]]["rank"]].add(role["kind"])
        engines = [
            (r, kind)
            for r in ranks
            for kind in ("prefill", "decode")
            if kind in kinds_by_rank[r]
        ]
        hosts = [addresses[r] for r, _ in engines]
        prefill = [i for i, (_, kind) in enumerate(engines) if kind == "prefill"]
        local_engines = [i for i, (r, _) in enumerate(engines) if r == rank]
        offers = [doc["gids"] for doc in docs]
        # All ranks compute the same plan. Do not launch any servers until
        # the actual prefill-to-decode transfers have been verified.
        for plan in gid_plans(offers):
            check()
            gid = plan[rank]
            if gid not in local_gids:
                raise ValueError("PD GID plan does not match assigned devices")
            family = gid["family"]
            print(f"PD rank {rank} probing RoCE: {gid}", flush=True)
            ok = _pd_probe(
                gid,
                rank,
                barrier,
                digest,
                hosts=hosts,
                prefill=prefill,
                local_engines=local_engines,
            )
            check()
            prefix = f"pd-probed-{family}"
            write(f"{prefix}-{rank}.json", ok=ok)
            reports = wait(
                lambda: records(prefix, ranks),
                min(ready_deadline, time.monotonic() + 120),
            )
            if all(report.get("ok") is True for report in reports):
                print(f"PD rank {rank} verified RoCE: {gid}", flush=True)
                break
        else:
            raise RuntimeError(
                "PD RDMA preflight failed on every common address family"
            )
        probing = False
        with _pd_no_proxy(addresses.values()), contextlib.ExitStack() as stack:
            endpoints = {
                name: f"http://{addresses[nodes[role['placements'][0]['node']]['rank']]}:{role['port']}"
                for name, role in roles.items()
            }
            phase("recipe_validation")
            parser = _build_sglang_serve_parser()
            launch_configs = []
            for name, role, index in placements:
                cfg = _pd_role_config(config, role, index, addresses, gid)
                validate_flags_with_parser(
                    parser, cfg["argv"][5:], context=f"PD {name}"
                )
                launch_configs.append((name, cfg))
            for name, cfg in launch_configs:
                launch(stack, name, cfg)
            if rank == 0:
                router_args = _pd_validate_router(pd, endpoints)
            write(f"pd-launched-{rank}.json", parser_checked=True)
            if rank == 0:
                launched = wait(lambda: records("pd-launched", ranks), ready_deadline)
                if any(doc.get("parser_checked") is not True for doc in launched):
                    raise ValueError("PD native parser validation missing")
                for url in endpoints.values():
                    wait(lambda url=url: _pd_health(url), ready_deadline)
                launch(
                    stack,
                    "router",
                    {
                        "argv": [
                            sys.executable,
                            "-I",
                            "-B",
                            "-m",
                            "sglang_router.launch_router",
                            *router_args,
                        ],
                        "server_env": {},
                    },
                )
                base_url = f"http://{addresses[0]}:{pd['router']['port']}"
                # MiniLB serves /health and /health_generate only. The Rust
                # router also reports registration of each role via /readiness.
                router_workers = None if "--mini-lb" in router_args else len(endpoints)
                wait(lambda: _pd_health(base_url, router_workers), ready_deadline)
                for url in endpoints.values():
                    wait(lambda url=url: _pd_health(url), ready_deadline)
                result["cold_start_s"] = round(time.monotonic() - start, 3)
                if config.get("gsm8k"):
                    # Evaluate through the active PD router, never a role-local URL.
                    eval_start = time.monotonic()
                    result.update(
                        run_evaluation(None, config, base_url=base_url, check=check)
                    )
                    result["eval_s"] = round(time.monotonic() - eval_start, 3)
                    check()
                measure_start = time.monotonic()
                result["performance"] = _pd_performance(
                    config, endpoints, base_url, check
                )
                result["bench_s"] = round(time.monotonic() - measure_start, 3)
                check()
                write("pd-measured.json", status="ok")
                if workers:
                    ready = wait(
                        lambda: records("pd-cleanup-ready", workers),
                        time.monotonic() + 60,
                    )
                    if any(doc.get("live") is not True for doc in ready):
                        raise ValueError("PD worker cleanup readiness missing")
                check()
                authorized = True
                write("pd-cleanup.json", status="ok")
                if workers:
                    _wait_workers_exit(
                        barrier,
                        nnodes,
                        check=check,
                        read_record=lambda name: read(name, int(name[10:-5])),
                    )
            else:
                measured = wait(lambda: read("pd-measured.json", 0), deadline)
                if measured.get("status") != "ok":
                    raise ValueError("PD measurement failed")
                check()
                write(f"pd-cleanup-ready-{rank}.json", live=True)
                cleanup_ready = True
                cleanup = wait(
                    lambda: read("pd-cleanup.json", 0), time.monotonic() + 90
                )
                if cleanup.get("status") != "ok":
                    raise ValueError("PD cleanup not authorized")
                authorized = True
            check()
        # A success marker is written only AFTER every process context cleaned up.
        processes.clear()
        check()
        if rank == 0:
            write("rank0.done", status="ok")
        else:
            write(f"exit-rank-{rank}.json", exit_code=0, reason="authorized_cleanup")
        check()
        result["outcome"] = (
            "pass" if result.get("accuracy_within_band", True) else "fail"
        )
        return result
    except BaseException as exc:
        write(
            f"fail-rank-{rank}.json",
            exit_code=128 + interrupted[0] if interrupted else 1,
            reason=str(exc) if isinstance(exc, StartupError) else type(exc).__name__,
        )
        if rank == 0:
            write("rank0.done", status="error")
        else:
            write(f"exit-rank-{rank}.json", exit_code=1, reason="pd_runtime")
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def _steady_state_measurement(row):
    def positive(key):
        value = row.get(key)
        return type(value) in (int, float) and 0 < value < math.inf

    rate = row.get("spec_accept_rate")
    if (
        not all(
            positive(key)
            for key in (
                STEADY_STATE_METRIC,
                "output_throughput",
                "acc_length",
                "steady_state_window_s",
            )
        )
        or type(rate) not in (int, float)
        or not 0 <= rate <= 1
    ):
        raise ValueError(
            "invalid speculative decode metrics or missing full-batch window"
        )
    return {
        "output_throughput": row["output_throughput"],
        "acc_length": row["acc_length"],
        "spec_accept_rate": rate,
        "steady_state_window_s": row["steady_state_window_s"],
    }


def check_one_batch_results(output, case, *, engine="one_batch"):
    shape = case["input"]
    expected = {
        (shape["batch_size"], length, shape["output_len"])
        for length in shape["input_len"]
    }
    threshold = case["threshold"]
    collecting = threshold.get("baseline_established") is False
    if not collecting:
        floor = threshold["min_tokens_per_s"]
        floors = (
            floor
            if isinstance(floor, dict)
            else dict.fromkeys(shape["input_len"], floor)
        )
        throughput_ratio = 1 - threshold.get("allowed_drop_ratio", 0)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    samples = light_perf_samples(case)
    by_shape = {}
    passed = True
    for row in rows:
        key = (row["batch_size"], row["input_len"], row["output_len"])
        group = by_shape.setdefault(key, [])
        if (
            row["run_name"] != case["id"]
            or key not in expected
            or len(group) >= samples
        ):
            raise ValueError(f"{case['id']}: unexpected or duplicate one_batch result")
        if (
            engine == "one_batch_server"
            and row.get("total_output_tokens") != key[0] * key[2]
        ):
            raise ValueError(
                f"{case['id']}: server did not generate the requested tokens"
            )
        value = row.get(threshold["metric"])
        valid_throughput = type(value) in (int, float) and 0 <= value < math.inf
        measurement = {
            "batch_size": key[0],
            "input_len": key[1],
            "output_len": key[2],
            "tokens_per_s": value,
        }
        if threshold["metric"] == STEADY_STATE_METRIC:
            measurement.update(_steady_state_measurement(row), samples=samples)
        group.append(measurement if valid_throughput else None)
        # Every sample must be usable, even when it is not the median.
        passed &= valid_throughput and value > 0
    if set(by_shape) != expected or any(
        len(group) != samples for group in by_shape.values()
    ):
        raise ValueError(f"{case['id']}: missing one_batch results")
    # Keep the diagnostics of the median-throughput batch, not unrelated
    # medians of acceptance and window length. All raw rows stay in the JSONL.
    measurements = [
        sorted(group, key=lambda item: item["tokens_per_s"])[samples // 2]
        for group in by_shape.values()
        if None not in group
    ]
    if not collecting:
        passed &= all(
            row["tokens_per_s"] >= floors[row["input_len"]] * throughput_ratio
            for row in measurements
        )
    return passed, measurements


def light_perf_worker_args(config, environ):
    argv = list(config["argv"])
    nodes = config["nodes"]
    rank = int(environ.get("NODE_RANK", "0"))
    if nodes != int(environ.get("NNODES", "1")) or not 0 <= rank < nodes:
        raise ValueError(f"light_perf requires {nodes} nodes and a valid node rank")
    if nodes > 1:
        argv[argv.index("--node-rank") + 1] = str(rank)
        argv[argv.index("--dist-init-addr") + 1] = (
            f"{environ['MASTER_ADDR']}:{environ['MASTER_PORT']}"
        )
        if rank:
            argv[4] = "sglang.launch_server"
    return argv, rank


def wait_for_light_perf_marker(path, timeout):
    deadline = time.monotonic() + timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"timed out waiting for light_perf marker {path.name}")
        time.sleep(1)


def run_light_perf_peer(argv, env, log, leader_done, peer_done):
    process = subprocess.Popen(
        argv,
        env={**env, "SGLANG_BLOCK_NONZERO_RANK_CHILDREN": "1"},
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        wait_for_light_perf_marker(leader_done, 3700)
    finally:
        _stop_process_group(process)
    peer_done.touch()


def run_light_perf(policy_path, assets_map, queue_s):
    policy = load_policy(policy_path, tier="light_perf")
    validate_policy_structure(policy, context=str(policy_path), tier="light_perf")
    settings = policy["tiers"]["light_perf"]
    cases = settings["cases"]
    snapshot_revision = None
    if assets_map is None:
        phase("model_cache_check")
        # Cases share a checkpoint, but a dummy prefill may be paired with
        # real-weight decode. Validate the snapshot before starting either.
        configs = [
            resolve_test(policy_path, tier="light_perf", case_id=case["id"])
            for case in cases
        ]
        config = configs[0]
        model_path, snapshot_revision = cached_model_path(
            config["hf_model_id"],
            _model_revision(config["hf_model_id"]),
            require_weights=any(not plan["dummy_weights"] for plan in configs),
        )
        assets_map = RESULTS.parent / "light-perf-assets.json"
        assets_map.write_text(
            json.dumps({name: model_path for name in config["assets"].values()})
        )
    phase("light_perf")
    plans = [
        resolve_test(
            policy_path,
            tier="light_perf",
            case_id=case["id"],
            assets_map_path=assets_map,
            cache_revision=snapshot_revision,
        )
        for case in cases
    ]
    allocated_width = os.environ.get("RECIPE_PPU_COUNT")
    expected_width = int(allocated_width) if allocated_width is not None else None
    for config in plans:
        nodes = config["nodes"]
        total = config["ppu_count"]
        if config["model_id"] != policy["model_id"]:
            raise ValueError("light_perf requires the policy model")
        if expected_width is not None and total != expected_width * nodes:
            raise ValueError(
                f"light_perf case {config['case_id']!r} requires "
                f"{total} PPU devices, allocation has {expected_width * nodes}"
            )
        if not all(
            Path(config[key]).is_dir()
            for key in ("resolved_model", "resolved_tokenizer")
        ):
            raise ValueError(
                "light_perf requires local model and tokenizer directories"
            )

    # Keep prefill kernels on this worker until the paired decode has finished.
    with tempfile.TemporaryDirectory(prefix="sglang-prefill-") as handoff:
        return _run_light_perf_cases(cases, plans, queue_s, Path(handoff).resolve())


def _run_light_perf_cases(cases, plans, queue_s, handoff):
    output_dir = Path(tempfile.mkdtemp(prefix="one-batch-", dir=RESULTS.resolve()))
    results = {}
    prefill = None
    for index, (case, config) in enumerate(zip(cases, plans)):
        case_id = case["id"]
        worker_args, node_rank = light_perf_worker_args(config, os.environ)
        env = {**os.environ, **config["server_env"]}
        if case.get("warmup_per_shape"):
            env["SGLANG_BENCHMARK_WARMUP_PER_SHAPE"] = "1"
        multi_node = config["nodes"] > 1
        case_timeout = 3600
        if not multi_node and config["benchmark_engine"] == "one_batch_server":
            env["SGLANG_BENCHMARK_SERVER_STARTUP_TIMEOUT"] = str(
                SINGLE_NODE_READY_TIMEOUT
            )
            # Leave time for the measured requests and shutdown after startup.
            case_timeout = SINGLE_NODE_READY_TIMEOUT + 900
        if multi_node:
            shared_results = Path(os.environ["PPU_CI_WORKER_ARTIFACT_DIR"])
            leader_done = shared_results / f"{case_id}.leader-done"
            peer_done = shared_results / f"{case_id}.peer-done"
        output = output_dir / f"{case_id}.jsonl"
        log_path = output.with_suffix(".log")
        if node_rank:
            with log_path.open("wb") as log:
                run_light_perf_peer(worker_args, env, log, leader_done, peer_done)
            continue
        argv = light_perf_argv(
            worker_args, case, engine=config["benchmark_engine"], output=output
        )
        if os.environ.get("PPU_CI_DEEPGEMM_SEED_MODE") == "per_case":
            worker = REPO_ROOT / ".ppu-deepgemm-runtime/worker.sh"
            bridge = REPO_ROOT / "scripts/ci/ppu/light_perf_deepgemm.py"
            is_prefill = case["threshold"]["metric"] in (
                "prefill_throughput",
                "input_throughput",
            )
            if is_prefill:
                prefill = handoff / str(index)
            if prefill is not None:
                role = "prefill" if is_prefill else "decode"
                argv = [
                    sys.executable,
                    "-I",
                    "-B",
                    str(bridge),
                    role,
                    str(prefill),
                    *argv,
                ]
            argv = ["bash", str(worker), case_id, *argv]
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    argv,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    returncode = process.wait(timeout=case_timeout)
                    if returncode:
                        raise subprocess.CalledProcessError(returncode, argv)
                finally:
                    _stop_process_group(process)
        finally:
            if multi_node:
                leader_done.touch()
        if multi_node:
            wait_for_light_perf_marker(peer_done, 45)
        passed, measurements = check_one_batch_results(
            output, case, engine=config["benchmark_engine"]
        )
        if not passed:
            prefill = None
        results[case_id] = {
            "passed": passed,
            "config_digest": config["config_digest"],
            "results": str(output.relative_to(RESULTS.resolve())),
            "throughput": {
                "metric": case["threshold"]["metric"],
                "rows": measurements,
            },
        }
        if case["threshold"].get("baseline_established") is False:
            results[case_id]["baseline_established"] = False
            print(f"{case_id}: collecting baseline, no regression threshold applied")
    return {
        "queue_s": queue_s,
        "cases": results,
        "outcome": "pass"
        if all(case["passed"] for case in results.values())
        else "fail",
    }


def _run_online_benchmark(config):
    """Measure a fixed random workload and score Decode via the same server."""
    cfg = config["online_bench"]
    workload = online_workload(cfg)
    start = time.monotonic()
    for phase_name, count in (
        ("warmup", cfg["warmup_count"]),
        ("measure", cfg["request_count"]),
    ):
        # The serving client validates each request, the token counts, the
        # duration and the absence of cached tokens in both passes.
        row = bench(
            workload,
            config,
            cfg["concurrency"],
            count,
            phase_name,
            timeout=3600,
            gsp=True,
        )
    measurement = online_result(
        cfg,
        devices=config["ppu_count"],
        duration=row["duration"],
        total_input_tokens=row["total_input_tokens"],
    )
    result = {"online": measurement, "bench_s": round(time.monotonic() - start, 3)}
    if config["gsm8k"]:
        start = time.monotonic()
        result.update(run_evaluation(None, config))
        result["eval_s"] = round(time.monotonic() - start, 3)
    passed = measurement.get("passed", True) and result.get(
        "accuracy_within_band", True
    )
    result["outcome"] = "pass" if passed else "fail"
    return result


def run(policy_path, tier, queue_s):
    policy = load_policy(policy_path, tier=tier)
    assets = RESULTS.parent / "assets.json"
    effective = resolve_test(policy_path, tier=tier)
    eff_topo = effective["topology"]
    pd_perf = tier == "e2e_perf"
    expected_nnodes = int(
        os.environ.get(
            "PPU_CI_NNODES", os.environ.get("RECIPE_NNODES", "0" if pd_perf else "1")
        )
    )
    expected_width = int(os.environ.get("RECIPE_PPU_COUNT", "0" if pd_perf else "8"))
    node_rank = int(
        os.environ.get("PPU_CI_NODE_RANK", os.environ.get("NODE_RANK", "0"))
    )
    if expected_width < 1 or not 0 <= node_rank < expected_nnodes:
        raise ValueError("incorrect recipe identity or device width")

    expected_board = BOARD_BY_HARDWARE[effective["hardware"]]
    if os.environ.get("PPU_CI_BOARD", "" if pd_perf else "ZW-M890P") != expected_board:
        raise ValueError("incorrect recipe board for policy hardware")

    dist_init_addr = os.environ.get("PPU_CI_DIST_INIT_ADDR", "")
    barrier_dir = None
    if pd_perf or expected_nnodes > 1:
        if pd_perf:
            # The trusted allocator enforces pool limits; runtime checks its
            # actual reservation against the policy-selected topology.
            allocation_ok = eff_topo["kind"] == "pd_disagg"
        else:
            allocation_ok = supports_multinode_allocation(
                tier, effective["hardware"], expected_nnodes, expected_width
            ) and eff_topo["kind"] in {"multi_node", "multi_node_ep"}
        if (
            not allocation_ok
            or eff_topo["nodes"] != expected_nnodes
            or eff_topo["devices_per_node"] != expected_width
            or int(effective["ppu_count"]) != expected_nnodes * expected_width
        ):
            topology_label = "single-node PD" if expected_nnodes == 1 else "multi-node"
            raise ValueError(
                f"incorrect {topology_label} recipe identity or device width"
            )
        ranks_dir = os.environ.get("PPU_CI_RANKS_DIR", "")
        if not ranks_dir or (expected_nnodes > 1 and not dist_init_addr):
            raise ValueError(
                "gang execution requires ranks dir and multi-node rendezvous"
            )
        barrier_dir = Path(ranks_dir) / "barrier"
        if pd_perf and (
            any(p.is_symlink() for p in (barrier_dir, *barrier_dir.parents))
            or not barrier_dir.is_dir()
            or stat.S_IMODE(barrier_dir.lstat().st_mode) != 0o700
        ):
            raise ValueError("PD requires a private 0700 barrier")
    else:
        if eff_topo["kind"] != "single_node" or eff_topo["nodes"] != 1:
            raise ValueError(
                f"unsupported single-node worker topology for policy {policy_path.stem}"
            )
        eff_launched = resolve_launched_gpu_ids(effective, context=policy_path.stem)
        allowed_widths = (
            {1, 2, 4, 8, 16} if effective["hardware"] == "zhenwu_810e" else {1, 2, 4, 8}
        )
        if (
            eff_topo["devices_per_node"] != expected_width
            or int(effective["ppu_count"]) != expected_width
            or expected_width not in allowed_widths
            or eff_launched != list(range(expected_width))
        ):
            raise ValueError("incorrect recipe identity or device width")
    repo, revision = _checkpoint_target(effective)
    uses_cache_ref = revision is None and (
        "PPU_CI_HF_CACHE_ROOT" in os.environ
        or effective.get("requires_assets_map", False)
    )
    ready_timeout = (
        policy["tiers"][tier].get("ready_timeout_s", DEFAULT_MODEL_SANITY_READY_TIMEOUT)
        if tier == "model_sanity"
        else 1800
    )
    if revision is None and not uses_cache_ref and not pd_perf:
        if effective["hf_model_id"] != default_checkpoint(policy):
            raise ValueError(
                "container model mount only supports the default recipe checkpoint"
            )
        model_path = os.environ["PPU_RECIPE_CONTAINER_MODEL"]
    else:
        phase("model_cache_check")
        model_path, snapshot_revision = _resolve_gang_snapshot(
            repo,
            revision,
            nnodes=expected_nnodes,
            node_rank=node_rank,
            barrier_dir=barrier_dir,
            timeout_s=float(ready_timeout),
            **(
                {"read_record": lambda name: _pd_read(barrier_dir, name)}
                if pd_perf
                else {}
            ),
        )
    assets.write_text(json.dumps({effective["assets"]["model"]: model_path}))

    resolve = dict(
        tier=tier,
        assets_map_path=assets,
        served_model_name=MODEL,
    )
    if uses_cache_ref or pd_perf:
        resolve["cache_revision"] = snapshot_revision
    config = resolve_test(policy_path, **resolve)
    if (
        config["nodes"] != expected_nnodes
        or config["devices_per_node"] != expected_width
        or config["ppu_count"] != expected_nnodes * expected_width
        or (
            not pd_perf
            and resolve_launched_gpu_ids(config, context=policy_path.stem)
            != list(range(expected_width))
        )
        or policy["model_id"] != config["model_id"]
        or config["hf_model_id"] != effective["hf_model_id"]
        or config["resolved_model"] != model_path
        or config["resolved_tokenizer"] != model_path
    ):
        raise ValueError("incorrect recipe identity or device width")

    if pd_perf:
        return _run_pd(config, queue_s, node_rank, barrier_dir, dist_init_addr)

    warm_s = 0.0
    if tier == "model_sanity" and expected_nnodes > 1:
        warm_s = warm_pp_stage_shards(
            Path(model_path),
            flags=config["flags"],
            nnodes=expected_nnodes,
            node_rank=node_rank,
            barrier_dir=barrier_dir,
            server_env=config["server_env"],
        )

    if expected_nnodes > 1 and node_rank > 0:
        label = (
            "fast_2l"
            if tier == "fast_sanity" and config["layer_override"] is not None
            else ("fast_full" if tier == "fast_sanity" else "model_sanity")
        )
        return run_worker_node(
            config,
            label,
            nnodes=expected_nnodes,
            node_rank=node_rank,
            dist_init_addr=dist_init_addr,
            barrier_dir=barrier_dir,
        )

    result = {
        "queue_s": queue_s,
        "config_digest": config["config_digest"],
        "parser_checked": True,
    }
    server_kwargs = {}
    if expected_nnodes > 1:
        server_kwargs = dict(
            nnodes=expected_nnodes,
            node_rank=0,
            dist_init_addr=dist_init_addr,
            barrier_dir=barrier_dir,
            signal_done_on_exit=True,
        )
    if tier == "fast_sanity":
        sanity = policy["tiers"][tier]
        cold_total = 0
        start = time.monotonic()
        has_layer_override = config["layer_override"] is not None
        if (
            expected_nnodes > 1
            and sanity.get("fallback_full_layers")
            and has_layer_override
        ):
            raise ValueError(
                "multi-node fast_sanity does not support fallback_full_layers"
            )
        full_ready_timeout = 1800 if expected_nnodes > 1 else SINGLE_NODE_READY_TIMEOUT
        try:
            with server(
                config,
                "fast_2l" if has_layer_override else "fast_full",
                result,
                420 if has_layer_override else full_ready_timeout,
                **server_kwargs,
            ):
                probes(sanity["probe"], fast=True)
        except StartupError as error:
            if not sanity.get("fallback_full_layers") or not has_layer_override:
                raise
            cold_total = time.monotonic() - start
            result["fallback_reason"] = str(error)
            config = resolve_test(policy_path, **resolve, layer_override=None)
            with server(config, "fast_full", result, full_ready_timeout):
                probes(sanity["probe"], fast=True)
        result.update(
            config_digest=config["config_digest"],
            layer_override=config["layer_override"],
            cold_start_s=round(cold_total + result["cold_start_s"], 3),
            sse_verified=True,
        )
    elif "online_bench" in config:
        with server(config, "model_sanity", result, ready_timeout, **server_kwargs):
            result["cold_start_s"] = round(result["cold_start_s"] + warm_s, 3)
            result.update(_run_online_benchmark(config))
        return result
    else:
        stages = {stage["kind"]: stage for stage in policy["tiers"][tier]["stages"]}
        with server(config, "model_sanity", result, ready_timeout, **server_kwargs):
            if warm_s > 0:
                result["cold_start_s"] = round(result["cold_start_s"] + warm_s, 3)
            probes(stages["sanity"]["probe"], fast=False)
            result["sse_verified"] = True
            start = time.monotonic()
            result.update(run_evaluation(stages["evalscope"], config))
            result["eval_s"] = round(time.monotonic() - start, 3)
            stage = stages["bench"]
            if (
                stage["concurrencies"] != [1, 16]
                or stage["request_count_by_concurrency"] != {1: 8, 16: 32}
                or stage["cache_mode"] != "sanity_throughput_guard"
                or stage["engine"] != "sglang_bench"
            ):
                raise ValueError("incorrect micro-performance scope")
            start = time.monotonic()
            for concurrency in stage["concurrencies"]:
                flush()
                result["kv_gauge_zero_verified"] = True
                bench(
                    stage,
                    config,
                    concurrency,
                    stage["warmup_count_by_concurrency"][concurrency],
                    "warmup",
                )
                flush()
                bench(
                    stage,
                    config,
                    concurrency,
                    stage["request_count_by_concurrency"][concurrency],
                    "measure",
                )
                result[f"c{concurrency}_passed"] = True
            result["bench_s"] = round(time.monotonic() - start, 3)
            result["cache_mode"] = stage["cache_mode"]
    result["outcome"] = "pass" if result.get("accuracy_within_band", True) else "fail"
    return result


def main():
    if sys.argv[1:] == ["--eval-worker"]:
        result = evaluate(*json.load(sys.stdin))
        (RESULTS / "gsm8k-result.json").write_text(json.dumps(result) + "\n")
        return 0
    if sys.argv[1:2] == ["--chat-bench-worker"]:
        _pd_chat_worker(*sys.argv[2:])
        return 0
    parser = argparse.ArgumentParser()
    parser.add_argument("policy", type=Path)
    parser.add_argument(
        "tier", choices=("fast_sanity", "model_sanity", "e2e_perf", "light_perf")
    )
    parser.add_argument("--queue-s", type=float, required=True)
    parser.add_argument(
        "--assets-map",
        type=Path,
        help="Local assets for light_perf (default: offline cache)",
    )
    args = parser.parse_args()
    if args.assets_map is not None and args.tier != "light_perf":
        parser.error("--assets-map is only supported for light_perf")
    if (
        args.tier == "light_perf"
        and args.assets_map is None
        and not os.environ.get("HF_HUB_CACHE")
    ):
        parser.error("light_perf requires --assets-map or an offline HF_HUB_CACHE")
    os.umask(0o077)
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.tier == "light_perf":
        result = run_light_perf(args.policy, args.assets_map, args.queue_s)
    else:
        result = run(args.policy, args.tier, args.queue_s)
    node_rank = int(
        os.environ.get("PPU_CI_NODE_RANK", os.environ.get("NODE_RANK", "0"))
    )
    if node_rank == 0:
        (RESULTS / "summary.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return int(result["outcome"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())

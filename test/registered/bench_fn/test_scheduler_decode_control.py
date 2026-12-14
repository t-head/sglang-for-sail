"""CPU-only protocol and Scheduler-state regressions; not GPU performance tests."""

import contextlib
import io
import json
import multiprocessing
import socket
import sys
import tempfile
import time
import types
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from sglang.benchmark import decode_control as wire
from sglang.benchmark import scheduler_decode as coordinator
from sglang.srt.managers.scheduler_components import decode_benchmark as benchmark
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

SESSION = "7c25696609204777bce468acdfd1c393"


def endpoint():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{sock.getsockname()[1]}"


def config(root, addr, ranks=4, **kwargs):
    return benchmark.DecodeBenchmarkConfig(
        run_dir=str(root),
        ranks=ranks,
        control_address=addr,
        control_session=SESSION,
        **kwargs,
    )


def eventually(predicate, seconds=4):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise TimeoutError("CPU protocol test did not make progress")
        time.sleep(0.005)


class Params:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

    def normalize(self, _):
        pass

    def verify(self, _):
        pass


class Request:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class AbortReq(Request):
    pass


class ShutdownReq(Request):
    pass


class Stats:
    def set_created_time(self):
        pass

    def set_tokenize_finish_time(self):
        pass


def install_scheduler_stubs(seeds):
    definitions = {
        "sglang.srt.managers.io_struct": dict(
            TokenizedGenerateReqInput=Request,
            AbortReq=AbortReq,
            ShutdownReq=ShutdownReq,
            ProfileReq=Request,
        ),
        "sglang.srt.observability.req_time_stats": dict(APIServerReqTimeStats=Stats),
        "sglang.srt.sampling.sampling_params": dict(SamplingParams=Params),
        "sglang.srt.utils": dict(set_random_seed=seeds.append),
    }
    for name, values in definitions.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        sys.modules[name] = module


def worker_process(cfg, rank, output):
    try:
        seeds = []
        install_scheduler_stubs(seeds)
        worker = object.__new__(benchmark.SchedulerDecodeBenchmark)
        worker.root, worker.base_config, worker.rank = cfg.directory, cfg, rank
        worker.stages, worker.vocab = cfg.stages(), 1024
        # Toy inputs exercise orchestration only; unchanged production input
        # generation and sampling code is separately checked against baseline.
        worker.prompt, worker.warm_input = [100 + rank] * 8, [100 + rank] * 4
        worker.identity = dict(
            protocol=benchmark.PROTOCOL,
            seed=rank,
            base_seed=0,
            vocab_size=1024,
            allowed_sha256="same-vocabulary",
            token_count=131072,
            prompt_sha256=f"unique-rank-{rank}",
        )
        profiles = []

        def profile(req):
            assert worker.config.profile_stage
            assert req.start_step > worker.scheduler.forward_ct
            profiles.append(req)
            return types.SimpleNamespace(success=True)

        worker.scheduler = types.SimpleNamespace(
            is_fully_idle=lambda: True,
            forward_ct=0,
            profiler_manager=types.SimpleNamespace(_profile=profile),
        )
        worker._factory = lambda *a, **k: None
        worker.gc_callback = lambda *a: None
        worker.control = wire.ControlClient(
            cfg.control_address, cfg.control_session, asdict(cfg), "rank", rank
        )
        worker._enter_stage(0)
        worker.emit("ready")
        batch = None
        seen_stages = []
        deadline = time.monotonic() + 35
        while time.monotonic() < deadline:
            for req in profiles:
                if worker.scheduler.forward_ct > req.start_step + req.num_steps:
                    path = (
                        Path(req.output_dir)
                        / f"{req.profile_prefix}-mock.trace.json.gz"
                    )
                    if not path.exists():
                        path.write_bytes(b"mock CPU trace, not GPU data")
            prior = worker.stage_index
            requests = worker.poll()
            if worker.stage_index != prior:
                batch = None
            for req in requests:
                if isinstance(req, ShutdownReq):
                    worker.close()
                    worker.emit("exited")
                    output.put(
                        dict(rank=rank, stages=seen_stages, seeds=seeds, success=True)
                    )
                    return
                if isinstance(req, AbortReq):
                    batch = None
                    continue
                if req.rid.startswith(benchmark.WARM_RID):
                    assert (
                        req.sampling_params.temperature == 0
                        and req.sampling_params.max_new_tokens == 1
                    )
                    assert not req.return_logprob
                    warm = types.SimpleNamespace(
                        rid=req.rid,
                        finished=lambda: True,
                        output_ids_through_stop=[1],
                        finished_reason=types.SimpleNamespace(
                            to_json=lambda: {"type": "length"}
                        ),
                        cached_tokens=cfg.prefix_tokens,
                    )
                    worker.record_warm_completion(warm)
                else:
                    assert (
                        req.sampling_params.temperature == 0.3
                        and req.sampling_params.top_p == 0.95
                    )
                    assert (
                        req.sampling_params.top_k == 1024
                        and req.return_logprob
                        and req.top_logprobs_num == 5
                    )
                    if batch is None:
                        batch = types.SimpleNamespace(reqs=[])
                        seen_stages.append(worker.config.batch_size)
                    batch.reqs.append(
                        types.SimpleNamespace(
                            rid=req.rid,
                            return_logprob=req.return_logprob,
                            logprob=types.SimpleNamespace(
                                top_logprobs_num=req.top_logprobs_num
                            ),
                            cached_tokens=cfg.prefix_tokens,
                            skip_radix_cache_insert=True,
                            origin_input_ids=worker.prompt,
                        )
                    )
            worker.scheduler.waiting_queue = []
            if batch is not None and not worker.aborted:
                worker.scheduler.forward_ct += 1
                worker.record_step(batch, time.perf_counter(), 0.002 + rank * 0.0001)
            time.sleep(0.001)
        raise TimeoutError("Mock Scheduler did not finish")
    except BaseException as exc:
        output.put(dict(rank=rank, success=False, error=repr(exc)))
        raise


class CpuEngine:
    """Engine lifecycle stub used only to exercise the real launch wrapper."""

    def __init__(self, *, server_args):
        self.args = server_args

    def __enter__(self):
        ctx = multiprocessing.get_context("spawn")
        cfg = self.run_scheduler_process_func.keywords["decode_benchmark_config"]
        self.output = ctx.Queue()
        first = self.args.node_rank * 2
        self.workers = [
            ctx.Process(target=worker_process, args=(cfg, rank, self.output))
            for rank in range(first, first + 2)
        ]
        for worker in self.workers:
            worker.start()
        return self

    def __exit__(self, kind, *_):
        try:
            if kind is None:
                reports = [self.output.get(timeout=5) for _ in self.workers]
                assert all(row["success"] for row in reports), reports
                for worker in self.workers:
                    worker.join(5)
                    assert worker.exitcode == 0, worker.exitcode
        finally:
            for worker in self.workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()


def node_process(cfg, node, output):
    try:
        definitions = {
            "sglang.srt.entrypoints.engine": dict(Engine=CpuEngine),
            "sglang.srt.environ": dict(
                envs=types.SimpleNamespace(
                    SGLANG_BLOCK_NONZERO_RANK_CHILDREN=types.SimpleNamespace(
                        override=lambda _: contextlib.nullcontext()
                    )
                )
            ),
            "sglang.srt.managers.scheduler": dict(
                run_scheduler_process=lambda **_: None
            ),
        }
        for name, values in definitions.items():
            module = types.ModuleType(name)
            module.__dict__.update(values)
            sys.modules[name] = module
        args = types.SimpleNamespace(node_rank=node, nnodes=2)
        with contextlib.redirect_stdout(io.StringIO()):
            coordinator.launch(cfg, args, 8, 3.25)
        output.put(dict(node=node, success=True))
    except BaseException as exc:
        output.put(dict(node=node, success=False, error=repr(exc)))
        raise


class TransportTest(unittest.TestCase):
    def test_ack_loss_replay_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=1)
            hello = dict(
                type="hello",
                session=SESSION,
                digest=wire.config_digest(asdict(cfg)),
                role="rank",
                id=0,
            )
            event = dict(
                type="event",
                stage="b64",
                phase="ready",
                data=dict(rank=0, wall_time=1.0),
            )
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 1, 1
            ) as hub:
                with socket.create_connection(
                    wire.address(cfg.control_address)
                ) as sock:
                    with sock.makefile("rb") as stream:
                        sock.sendall(wire.frame(hello))
                        self.assertEqual(
                            json.loads(stream.readline())["type"], "welcome"
                        )
                        sock.sendall(wire.frame(event))
                        hub.wait_events("b64", "ready", seconds=3)
                        # Close without consuming the acknowledgement.
                eventually(lambda: ("rank", 0) not in hub.peers)
                with socket.create_connection(
                    wire.address(cfg.control_address)
                ) as sock:
                    with sock.makefile("rb") as stream:
                        sock.sendall(wire.frame(hello))
                        self.assertEqual(
                            json.loads(stream.readline())["type"], "welcome"
                        )
                        sock.sendall(wire.frame(event))
                        self.assertEqual(
                            json.loads(stream.readline()),
                            dict(type="ack", key=["b64", "ready"]),
                        )
                        self.assertEqual(
                            hub.wait_events("b64", "ready", seconds=1), [event["data"]]
                        )

    def test_events_commands_and_reconnect(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=2)
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 2, 1
            ) as hub:
                clients = [
                    wire.ControlClient(
                        cfg.control_address, SESSION, asdict(cfg), "rank", rank
                    )
                    for rank in range(2)
                ]
                try:
                    for rank, client in enumerate(clients):
                        client.emit("b64", "ready", {"rank": rank, "value": rank})
                    self.assertEqual(
                        [r["rank"] for r in hub.wait_events("b64", "ready", seconds=3)],
                        [0, 1],
                    )
                    for client in clients:
                        client.flush()
                    hub.publish("b64", "warm-1")
                    self.assertTrue(clients[0].wait_command("b64", "warm-1", seconds=3))
                    self.assertIsNone(clients[0].command("b128", "warm-1"))
                    # Drop one connection. Commands and acknowledged events
                    # must be replay-safe when that peer reconnects.
                    with hub.condition:
                        peer = hub.peers["rank", 0][0]
                        peer.shutdown(socket.SHUT_RDWR)
                    clients[0].emit("b64", "full", {"rank": 0, "cached_tokens": 126976})
                    clients[1].emit("b64", "full", {"rank": 1, "cached_tokens": 126976})
                    rows = hub.wait_events("b64", "full", seconds=4)
                    self.assertEqual([r["cached_tokens"] for r in rows], [126976] * 2)
                    self.assertTrue(clients[0].wait_command("b64", "warm-1", seconds=3))
                    clients[0].emit("b64", "full", rows[0])
                    with self.assertRaises(ValueError):
                        clients[0].emit("b64", "full", {"rank": 0, "cached_tokens": 0})
                finally:
                    for client in clients:
                        client.close()

    def test_wrong_session_and_workload_are_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=1)
            with wire.ControlServer(cfg.control_address, SESSION, asdict(cfg), 1, 1):
                for session, values in [
                    ("0" * 32, asdict(cfg)),
                    (SESSION, dict(asdict(cfg), top_k=512)),
                ]:
                    client = wire.ControlClient(
                        cfg.control_address, session, values, "rank", 0
                    )
                    try:
                        eventually(lambda: client.error is not None)
                        with self.assertRaises(RuntimeError):
                            client.command(".", "submit")
                    finally:
                        client.close()

    def test_missing_peer_timeout_and_failure_propagation(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=2)
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 2, 1
            ) as hub:
                client = wire.ControlClient(
                    cfg.control_address, SESSION, asdict(cfg), "rank", 0
                )
                try:
                    client.emit("b8", "ready", {"rank": 0})
                    with self.assertRaises(TimeoutError):
                        hub.wait_events("b8", "ready", seconds=0.1)
                    hub.fail("deliberate test failure")
                    eventually(lambda: client.error is not None)
                    with self.assertRaises(RuntimeError):
                        hub.wait_events("b8", "ready", seconds=1)
                finally:
                    client.close()

    def test_node_failure_reaches_other_peers(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=1)
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 1, 1
            ) as hub:
                rank = wire.ControlClient(
                    cfg.control_address, SESSION, asdict(cfg), "rank", 0
                )
                node = wire.ControlClient(
                    cfg.control_address, SESSION, asdict(cfg), "node", 0
                )
                try:
                    node.emit(".", "failed", {"node": 0})
                    eventually(lambda: rank.error is not None)
                    with self.assertRaisesRegex(RuntimeError, "peer failed"):
                        hub.wait_events(".", "timing", seconds=1)
                finally:
                    rank.close()
                    node.close()

    def test_local_audit_files_do_not_control_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(Path(temp) / "results", endpoint(), ranks=1)
            cfg.directory.mkdir()
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 1, 1
            ) as hub:
                worker = object.__new__(benchmark.SchedulerDecodeBenchmark)
                worker.root = cfg.directory
                worker.base_config = cfg
                worker.config = cfg
                worker.control = wire.ControlClient(
                    cfg.control_address, SESSION, asdict(cfg), "rank", 0
                )
                try:
                    (cfg.directory / "measure").touch()
                    self.assertFalse(worker.has_command("measure"))
                    hub.publish(".", "submit")
                    eventually(lambda: worker.has_command("submit"))
                    self.assertFalse((cfg.directory / "submit").exists())
                finally:
                    worker.control.close()


class SchedulerTest(unittest.TestCase):
    def test_resident_stage_advances_once_using_tcp_only(self):
        with tempfile.TemporaryDirectory() as temp:
            cfg = config(
                Path(temp) / "results",
                endpoint(),
                ranks=1,
                batch_size=128,
                additional_batches=[256],
                profile_only=True,
                keep_engine=True,
            )
            coordinator.initialize_run(cfg)
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 1, 1
            ) as hub:
                worker = object.__new__(benchmark.SchedulerDecodeBenchmark)
                worker.root = cfg.directory
                worker.base_config = cfg
                worker.stages = cfg.stages()
                worker.rank = 0
                worker.scheduler = types.SimpleNamespace(is_fully_idle=lambda: True)
                worker.control = wire.ControlClient(
                    cfg.control_address, SESSION, asdict(cfg), "rank", 0
                )
                worker._enter_stage(1)
                worker.aborted = worker.drained = True
                key = worker.stage_key()
                try:
                    hub.publish(key, "abort")
                    hub.publish(".", "resident-next-2", dict(index=2, batch=128))
                    eventually(
                        lambda: (
                            worker.control.command(".", "resident-next-2") is not None
                        )
                    )
                    worker.poll()
                    self.assertEqual((worker.stage_index, len(worker.stages)), (2, 3))
                    self.assertTrue(
                        (worker.config.directory / "ready-0.json").is_file()
                    )
                    self.assertFalse((cfg.directory / "resident-next.json").exists())
                    hub.publish(worker.stage_key(), "abort")
                    eventually(lambda: worker.has_command("abort"))
                    worker.aborted = worker.drained = True
                    worker.next_poll = 0
                    worker.poll()
                    self.assertEqual((worker.stage_index, len(worker.stages)), (2, 3))
                finally:
                    worker.control.close()

    def test_two_node_launch_and_complete_ack(self):
        ctx = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = config(root / "node0" / "results", endpoint(), batch_size=64)
            other = replace(cfg, run_dir=str(root / "node1" / "results"))
            cfg.directory.parent.mkdir()
            other.directory.parent.mkdir()
            output = ctx.Queue()
            nodes = [
                ctx.Process(target=node_process, args=(c, i, output))
                for i, c in enumerate((cfg, other))
            ]
            try:
                # A follower starts first and must wait for TCP bootstrap,
                # not for a shared directory to appear.
                nodes[1].start()
                time.sleep(0.05)
                nodes[0].start()
                reports = [output.get(timeout=30) for _ in nodes]
                self.assertTrue(all(r["success"] for r in reports), reports)
                for node in nodes:
                    node.join(5)
                    self.assertEqual(node.exitcode, 0)
            finally:
                for node in nodes:
                    if node.is_alive():
                        node.terminate()
                        node.join()
            self.assertTrue((cfg.directory / "result.json").is_file())
            self.assertTrue((other.directory / "timing-3.json").is_file())
            self.assertFalse((other.directory / "timing-0.json").exists())

    def test_four_process_six_batch_sweep_with_separate_node_directories(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = config(
                root / "node0" / "results",
                endpoint(),
                batch_size=8,
                additional_batches=[16, 32, 64, 128, 256],
                trace_batches=[32, 64],
                profile_lead_steps=1024,
            )
            cfg.directory.parent.mkdir()
            follower = replace(cfg, run_dir=str(root / "node1" / "results"))
            follower.directory.parent.mkdir()
            coordinator.initialize_run(cfg)
            coordinator.initialize_run(follower)
            output = context.Queue()
            with wire.ControlServer(
                cfg.control_address, SESSION, asdict(cfg), 4, 2
            ) as hub:
                hub.output_root = cfg.directory
                workers = [
                    context.Process(
                        target=worker_process,
                        args=(cfg if rank < 2 else follower, rank, output),
                    )
                    for rank in range(4)
                ]
                started = time.monotonic()
                try:
                    for worker in workers:
                        worker.start()
                    with contextlib.redirect_stdout(io.StringIO()):
                        coordinator.run_stages(cfg, 8, 3.25, hub)
                    reports = [output.get(timeout=5) for _ in workers]
                    for worker in workers:
                        worker.join(5)
                        self.assertEqual(worker.exitcode, 0)
                finally:
                    for worker in workers:
                        if worker.is_alive():
                            worker.terminate()
                            worker.join()
                elapsed = time.monotonic() - started
                self.assertTrue(all(r["success"] for r in reports), reports)
                for report in reports:
                    self.assertEqual(
                        report["stages"], [8, 16, 32, 64, 128, 256, 32, 64]
                    )
                    self.assertEqual(report["seeds"], [report["rank"]] * 8)
                result = json.loads((cfg.directory / "result.json").read_text())
                self.assertEqual(len(result["batches"]), 6)
                for row in result["batches"]:
                    self.assertEqual(
                        (row["ranks"], row["steps_per_rank"], row["throughput_tau"]),
                        (4, 60, 3.25),
                    )
                    self.assertAlmostEqual(row["step_ms"], 2.15)
                for batch in (32, 64):
                    manifest = json.loads(
                        (
                            cfg.directory
                            / f"profile-b{batch}"
                            / "profile-manifest.json"
                        ).read_text()
                    )
                    self.assertEqual([r["rank"] for r in manifest], list(range(4)))
                    self.assertEqual(len({r["start_forward"] for r in manifest}), 1)
                    self.assertEqual({r["steps"] for r in manifest}, {3})
                    self.assertFalse(
                        (cfg.directory / f"profile-b{batch}" / "measure").exists()
                    )
                # Each node stores its own ranks; the leader additionally
                # archives all received rank rows for existing analysis tools.
                self.assertTrue(
                    (follower.directory / "b256" / "timing-3.json").is_file()
                )
                self.assertFalse(
                    (follower.directory / "b256" / "timing-0.json").exists()
                )
                self.assertEqual(
                    len(list((cfg.directory / "b256").glob("timing-*.json"))), 4
                )
                print(
                    f"CPU_ORCHESTRATION six_batches=6 ranks=4 elapsed_s={elapsed:.3f}",
                    flush=True,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)

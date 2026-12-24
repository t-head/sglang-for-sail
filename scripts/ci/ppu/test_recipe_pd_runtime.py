# SPDX-License-Identifier: Apache-2.0
"""Hardware-free tests of the existing runner's four-node PD extension."""

import contextlib
import copy
import io
import json
import os
import signal
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import recipe_policy
import recipe_report
import recipe_runner as runner
from recipe_test_fixtures import ROOT, use_catalog


class Response(io.BytesIO):
    status = 200


def measurement(spec, count, concurrency):
    total = count * spec["output_length"]
    duration = total / 12800.0
    row = dict(
        backend="sglang",
        dataset_name="generated-shared-prefix",
        completed=count,
        max_concurrency=concurrency,
        duration=duration,
        random_input_len=spec["input_length"],
        random_output_len=spec["output_length"],
        random_range_ratio=1,
        total_input_tokens=count * spec["input_length"],
        total_output_tokens=total,
        request_throughput=count / duration,
        input_throughput=count * spec["input_length"] / duration,
        output_throughput=total / duration,
        total_throughput=count
        * (spec["input_length"] + spec["output_length"])
        / duration,
        input_lens=[spec["input_length"]] * count,
        output_lens=[spec["output_length"]] * count,
        errors=[""] * count,
        cached_tokens=[spec["prefix_length"]] * count,
        cache_report=dict(
            total_prompt_tokens=count * spec["input_length"],
            total_cached_tokens=count * spec["prefix_length"],
            cache_hit_rate_pct=round(
                spec["prefix_length"] / spec["input_length"] * 100, 2
            ),
        ),
    )
    for family in ("ttft", "tpot", "itl", "e2e_latency"):
        for stat in ("mean", "median", "p95", "p99"):
            row[f"{stat}_{family}_ms"] = 5.0
    return row


class PDRuntimeTest(unittest.TestCase):
    def add_nic(self, nic, port=1):
        root = self.nics / nic / "ports" / str(port)
        (root / "gids").mkdir(parents=True)
        (root / "gid_attrs/types").mkdir(parents=True)
        (root / "state").write_text("4: ACTIVE")
        for index, addr in (("3", "::ffff:c000:201"), ("5", "fd00::1")):
            (root / "gids" / index).write_text(addr)
            (root / "gid_attrs/types" / index).write_text("RoCE v2")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        old_umask = os.umask(0o077)
        self.addCleanup(os.umask, old_umask)
        self.enterContext(use_catalog())
        self.policy_path = ROOT / "test/ppu/policy/models/pd-fixture.yaml"
        self.config = recipe_policy.resolve_test(
            self.policy_path, tier="e2e_perf", served_model_name=runner.MODEL
        )
        self.stage = copy.deepcopy(self.config["stages"][0])
        self.addresses = {r: f"215.193.196.{11 + r}" for r in range(4)}
        self.nics = self.root / "nics"
        self.nics.mkdir()
        for nic in ("mlx5_0", "mlx5_1", "other_0"):
            self.add_nic(nic)
        env = patch.dict(
            os.environ,
            RECIPE_GID_SYSFS_ROOT=str(self.nics),
            NCCL_IB_HCA="mlx5",
            PCCL_IB_HCA="=mlx5_1",
            CUDA_VISIBLE_DEVICES="7,6,5,4,3,2,1,0",
            SGLANG_IS_IN_CI="1",
        )
        env.start()
        self.addCleanup(env.stop)
        result_patch = patch.object(runner, "RESULTS", self.root)
        result_patch.start()
        self.addCleanup(result_patch.stop)

    def test_proxy_bypass_internal_health_flush_external_proxy_and_restore(self):
        direct, proxied = [], []

        def handler(target):
            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    target.append(self.path)
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(
                        b"Cache flushed." if "flush_cache" in self.path else b"OK"
                    )

                do_POST = do_GET

                def log_message(self, *args):
                    pass

            return Handler

        with contextlib.ExitStack() as stack:
            servers = []
            for target in (direct, proxied):
                server = ThreadingHTTPServer(("127.0.0.1", 0), handler(target))
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                stack.callback(server.server_close)
                stack.callback(server.shutdown)
                servers.append(server)
            proxy = f"http://127.0.0.1:{servers[1].server_port}"
            stack.enter_context(
                patch.dict(
                    os.environ,
                    {
                        "HTTP_PROXY": proxy,
                        "HTTPS_PROXY": proxy,
                        "http_proxy": proxy,
                        "https_proxy": proxy,
                        "NO_PROXY": "upper.invalid",
                        "no_proxy": "lower.invalid",
                    },
                )
            )
            original = {key: os.environ[key] for key in ("NO_PROXY", "no_proxy")}
            lookup = socket.getaddrinfo
            stack.enter_context(
                patch(
                    "socket.getaddrinfo",
                    side_effect=lambda host, *a, **kw: lookup(
                        "127.0.0.1" if host == self.addresses[0] else host, *a, **kw
                    ),
                )
            )
            base = f"http://{self.addresses[0]}:{servers[0].server_port}"
            with self.assertRaisesRegex(RuntimeError, "injected"):
                with runner._pd_no_proxy(self.addresses.values()):
                    self.assertTrue(runner._pd_health(base))
                    with urlopen(
                        Request(base + "/flush_cache", method="POST")
                    ) as response:
                        self.assertEqual(response.read(), b"Cache flushed.")
                    with urlopen("http://external.invalid/resource") as response:
                        self.assertEqual(response.read(), b"OK")
                    self.assertEqual(os.environ["NO_PROXY"], os.environ["no_proxy"])
                    self.assertIn("upper.invalid,lower.invalid", os.environ["no_proxy"])
                    raise RuntimeError("injected")
            self.assertEqual(direct, ["/health", "/health_generate", "/flush_cache"])
            self.assertEqual(proxied, ["http://external.invalid/resource"])
            self.assertEqual(original, {key: os.environ[key] for key in original})
        with patch.dict(os.environ):
            os.environ.pop("no_proxy", None)
            with runner._pd_no_proxy(self.addresses.values()):
                self.assertIn("127.0.0.1", os.environ["no_proxy"])
            self.assertNotIn("no_proxy", os.environ)

    def test_role_local_ranks_nics_and_assigned_devices(self):
        gid = dict(family="ipv6", index=5, port=1, devices=["mlx5_1"])
        with runner._pd_no_proxy(self.addresses.values()):
            for role in self.config["pd_config"]["roles"].values():
                for index, placement in enumerate(role["placements"]):
                    cfg = runner._pd_role_config(
                        self.config, role, index, self.addresses, gid
                    )
                    env, flags = cfg["server_env"], cfg["argv"][5:]
                    self.assertEqual(runner._flag_value(flags, "--host"), "0.0.0.0")
                    self.assertEqual(env["MC_GID_INDEX"], "5")
                    self.assertEqual(env["MC_IB_PORT"], "1")
                    self.assertEqual(env["RANK"], str(index))
                    self.assertEqual(env["NODE_RANK"], str(index))
                    self.assertEqual(env["NNODES"], str(len(role["placements"])))
                    self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "7,6,5,4,3,2,1,0")
                    self.assertEqual(
                        runner._flag_value(flags, "--disaggregation-ib-device"),
                        "mlx5_1",
                    )
                    self.assertIn(self.addresses[3], env["no_proxy"])
                    leader = self.config["pd_config"]["nodes"][
                        role["placements"][0]["node"]
                    ]["rank"]
                    self.assertEqual(env["MASTER_ADDR"], self.addresses[leader])
                    if role["kind"] == "decode":
                        self.assertEqual(runner._flag_value(flags, "--nnodes"), "2")
                        self.assertEqual(
                            runner._flag_value(flags, "--node-rank"), str(index)
                        )
                        self.assertEqual(
                            runner._flag_value(flags, "--dist-init-addr"),
                            self.addresses[2] + ":2040",
                        )
                    else:
                        self.assertIsNone(runner._flag_value(flags, "--nnodes"))
        with patch.dict(os.environ, HOST_IP="10.0.0.99", SGLANG_HOST_IP="", POD_IP=""):
            sock = Mock()
            sock.getsockname.return_value = (self.addresses[1], 1234)
            with patch.object(runner.socket, "socket") as factory:
                factory.return_value.__enter__.return_value = sock
                self.assertEqual(
                    runner._pd_host_address(self.addresses[0] + ":2040"),
                    self.addresses[1],
                )
                sock.connect.assert_called_once_with((self.addresses[0], 2040))

    def test_hca_list_modifiers_apply_to_every_entry(self):
        for nic in ("mlx5_2", "mlx5_20", "mlx5_10"):
            self.add_nic(nic)
        self.add_nic("mlx5_2", port=2)
        for selected, expected in (
            ("=mlx5_1,mlx5_2", "mlx5_1,mlx5_2"),
            ("=mlx5_1:1,mlx5_2:2", "mlx5_1,mlx5_2"),
            ("mlx5_1,mlx5_2", "mlx5_1,mlx5_10,mlx5_2,mlx5_20"),
            ("^=mlx5_1,mlx5_2", "mlx5_0,mlx5_10,mlx5_20,other_0"),
            ("^mlx5_1,mlx5_2", "mlx5_0,other_0"),
        ):
            for key in ("NCCL_IB_HCA", "PCCL_IB_HCA"):
                with (
                    self.subTest(selected=selected, key=key),
                    patch.dict(
                        os.environ,
                        {"NCCL_IB_HCA": "", "PCCL_IB_HCA": "", key: selected},
                    ),
                    runner._pd_no_proxy(self.addresses.values()),
                ):
                    gids = runner.candidates(self.nics, os.environ)
                    devices = sorted({nic for gid in gids for nic in gid["devices"]})
                    self.assertEqual(",".join(devices), expected)
        with patch.dict(os.environ, NCCL_IB_HCA="=missing", PCCL_IB_HCA=""):
            self.assertEqual(runner.candidates(self.nics, os.environ), [])

    def test_bench_command_warm_prefix_gate_and_incomplete_zero_exit(self):
        commands = []

        def launch(args, **kwargs):
            commands.append((args, kwargs["env"]))
            count = int(runner._flag_value(args, "--num-prompts"))
            spec = dict(
                input_length=int(runner._flag_value(args, "--random-input-len")),
                output_length=int(runner._flag_value(args, "--random-output-len")),
                prefix_length=99328,
            )
            row = measurement(
                spec, count, int(runner._flag_value(args, "--max-concurrency"))
            )
            Path(runner._flag_value(args, "--output-file")).write_text(
                json.dumps(row) + "\n"
            )
            return Mock(poll=Mock(return_value=0))

        with (
            patch.object(runner.subprocess, "Popen", side_effect=launch),
            patch.object(runner, "_stop_process_group"),
            patch.object(
                runner,
                "urlopen",
                side_effect=lambda *a, **kw: Response(b"Cache flushed."),
            ) as flush,
        ):
            samples = runner._pd_performance(
                self.config, ["http://worker"], "http://router", lambda: None
            )
        self.assertEqual(flush.call_count, 1)
        self.assertEqual(len(commands), 2)
        for (args, env), question, count, concurrency in zip(
            commands, (0, 3072), (32, 1280), (1, 128)
        ):
            self.assertEqual(
                runner._flag_value(args, "--gsp-question-len"), str(question)
            )
            self.assertEqual(runner._flag_value(args, "--num-prompts"), str(count))
            self.assertEqual(
                runner._flag_value(args, "--max-concurrency"), str(concurrency)
            )
            self.assertEqual(runner._flag_value(args, "--warmup-requests"), "0")
            self.assertEqual(
                runner._flag_value(args, "--seed"), str(self.stage["seed"])
            )
            self.assertIn("--cache-report", args)
            self.assertEqual(env["SGLANG_IS_IN_CI"], "0")
        self.assertEqual(os.environ["SGLANG_IS_IN_CI"], "1")
        self.assertTrue(samples[0]["golden_passed"])
        self.assertEqual(
            samples[0]["metrics"]["output_throughput_per_ppu"],
            samples[0]["metrics"]["output_throughput"] / 32,
        )
        row = measurement(self.stage["input"], 1280, 128)
        for key, value in (
            ("completed", 1279),
            ("output_lens", [1023] * 1280),
            ("errors", ["error"] * 1280),
            ("duration", float("nan")),
            ("mean_tpot_ms", float("inf")),
            ("cache_report", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner._pd_bench_metrics(
                    {**row, key: value}, self.stage["input"], 128, 1280, 32
                )
        incomplete = {
            key: value
            for key, value in row.items()
            if key not in {"cache_report", "cached_tokens"}
        }
        with self.assertRaisesRegex(ValueError, "missing PD cache report"):
            runner._pd_bench_metrics(incomplete, self.stage["input"], 128, 1280, 32)
        for golden in (
            None,
            {},
            {**self.config["golden"], "performance": {}},
            {**self.config["golden"], "model": "wrong"},
        ):
            cfg = {**self.config, "golden": golden}
            with self.assertRaises(ValueError):
                runner._pd_performance(cfg, [], "http://router", lambda: None)
        cfg = copy.deepcopy(self.config)
        rules = cfg["golden"]["performance"][self.stage["id"]]["metrics"]
        rules["output_throughput"]["value"] *= 2
        with (
            patch.object(runner, "bench", return_value=row),
            self.assertRaisesRegex(ValueError, "Golden gate"),
        ):
            runner._pd_performance(cfg, [], "http://router", lambda: None)

    def test_bench_uses_configured_performance_seed(self):
        stage = {**self.stage, "seed": 43}
        row = measurement(stage["input"], stage["request_count"], 128)

        def launch(args, **kwargs):
            self.assertEqual(runner._flag_value(args, "--seed"), "43")
            Path(runner._flag_value(args, "--output-file")).write_text(
                json.dumps(row) + "\n"
            )
            return Mock(poll=Mock(return_value=0))

        with (
            patch.object(runner.subprocess, "Popen", side_effect=launch),
            patch.object(runner, "_stop_process_group"),
        ):
            runner.bench(
                stage,
                self.config,
                128,
                stage["request_count"],
                "seed",
                check=lambda: None,
                gsp=True,
            )

    def test_performance_absolute_mean_latency_boundaries(self):
        rules = self.config["golden"]["performance"][self.stage["id"]]["metrics"]
        row = measurement(self.stage["input"], 1280, 128)
        for metric, limit in (("ttft", 3000.0), ("tpot", 30.0)):
            self.assertEqual(
                rules[f"{metric}_mean_ms"],
                dict(value=limit, direction="lower", unit="ms", tolerance_pct=0.0),
            )
            row[f"mean_{metric}_ms"] = limit
        with patch.object(runner, "bench", return_value=row):
            samples = runner._pd_performance(
                self.config, [], "http://router", lambda: None
            )
        self.assertTrue(samples[0]["golden_passed"])
        for metric in ("ttft", "tpot"):
            changed = {**row, f"mean_{metric}_ms": row[f"mean_{metric}_ms"] + 0.01}
            with (
                self.subTest(metric=metric),
                patch.object(runner, "bench", return_value=changed),
                self.assertRaisesRegex(ValueError, "Golden gate"),
            ):
                runner._pd_performance(self.config, [], "http://router", lambda: None)

    def test_performance_executes_configured_samples_and_binds_workload(self):
        cfg = copy.deepcopy(self.config)
        stage = cfg["stages"][0]
        stage.update(concurrencies=[1, 128], repeats=2, seed=43, timeout_s=1801)
        workload = {
            key: stage[key]
            for key in (
                "engine",
                "input",
                "concurrencies",
                "request_count",
                "warmup_count",
                "seed",
                "ignore_eos",
                "cache",
            )
        }
        cfg["golden"]["performance"][stage["id"]]["workload"] = copy.deepcopy(workload)
        calls = []

        def bench(stage, config, concurrency, requests, label, **kwargs):
            calls.append(
                (concurrency, requests, label, stage["seed"], kwargs["timeout"])
            )
            return measurement(stage["input"], requests, concurrency)

        with (
            patch.object(runner, "bench", side_effect=bench),
            patch.object(
                runner,
                "urlopen",
                side_effect=lambda *a, **kw: Response(b"Cache flushed."),
            ) as flush,
        ):
            samples = runner._pd_performance(
                cfg, ["http://worker"], "http://router", lambda: None
            )
        self.assertEqual(flush.call_count, 4)
        self.assertEqual(
            [(s["concurrency"], s["repeat"]) for s in samples],
            [(1, 1), (1, 2), (128, 1), (128, 2)],
        )
        self.assertTrue(all(s["workload"] == workload for s in samples))
        self.assertEqual(len(calls), 8)
        self.assertEqual(len({call[2] for call in calls}), 8)
        self.assertTrue(all(call[3:] == (43, 1801) for call in calls))
        for key, value in (("seed", 44), ("warmup_count", 33)):
            changed = copy.deepcopy(cfg)
            changed["stages"][0][key] = value
            with self.subTest(key=key), patch.object(runner, "bench") as run:
                with self.assertRaisesRegex(ValueError, "Golden workload mismatch"):
                    runner._pd_performance(changed, [], "http://router", lambda: None)
                run.assert_not_called()

    def test_report_preserves_bounded_performance_workload_evidence(self):
        results = self.root / "results"
        results.mkdir()
        output = self.root / "public.json"
        payload = {"outcome": "pass", "performance": [{"workload": self.stage}] * 32}
        text = json.dumps(payload)
        self.assertGreater(len(text), 8192)
        self.assertLess(len(text), 65536)
        (results / "summary.json").write_text(text)
        with (
            patch.dict(
                os.environ,
                PPU_CI_ARTIFACT_DIR=str(self.root),
                RECIPE_OUTCOME="success",
                TIER="e2e_perf",
                MODEL_KEY=self.policy_path.stem,
                PPU_CI_SOURCE_SHA="a" * 40,
            ),
            patch.object(recipe_report, "retain"),
            patch.object(recipe_report.sys, "argv", ["recipe_report.py", str(output)]),
        ):
            self.assertEqual(recipe_report.main(), 0)
        self.assertEqual(
            json.loads(output.read_text())["performance"], payload["performance"]
        )

    def test_bench_monitors_child_and_stops_on_failure_timeout(self):
        for failure in ("liveness", "timeout"):
            process = Mock(poll=Mock(return_value=None))
            check = (
                Mock(side_effect=[None, RuntimeError("service died")])
                if failure == "liveness"
                else Mock()
            )
            with (
                patch.object(runner.subprocess, "Popen", return_value=process),
                patch.object(runner, "_stop_process_group") as stop,
                self.assertRaises((RuntimeError, runner.subprocess.TimeoutExpired)),
            ):
                runner.bench(
                    self.stage,
                    self.config,
                    128,
                    1280,
                    failure,
                    timeout=0,
                    check=check,
                    gsp=True,
                )
            stop.assert_called_once_with(process)

    def runtime_case(self, case, rank=0, *, retry=False):
        barrier = self.root / f"{case}-{rank}"
        barrier.mkdir(mode=0o700)
        digest = self.config["config_digest"]

        def write(name, peer, **payload):
            record = dict(rank=peer, config_digest=digest, **payload)
            if name == "pd-node-1.json":
                if case == "digest_mismatch":
                    record["config_digest"] = "0" * 64
                if case == "rank_mismatch":
                    record["rank"] = 2
                if case == "duplicate_ip":
                    record["host"] = self.addresses[0]
            runner._barrier_write(barrier, name, record)

        for peer in range(4):
            if peer != rank:
                gids = runner.candidates(self.nics, os.environ)
                for gid in gids:
                    if peer >= 2:
                        gid["index"] = 8 - gid["index"]
                    family = gid["family"]
                    write(
                        f"pd-probed-{family}-{peer}.json",
                        peer,
                        ok=not (
                            peer == 1
                            and (case == "probe_failed" or (retry and family == "ipv6"))
                        ),
                    )
                if case == "mixed":
                    gids = [g for g in gids if g["index"] == 3]
                write(
                    f"pd-node-{peer}.json", peer, host=self.addresses[peer], gids=gids
                )
                write(f"pd-launched-{peer}.json", peer, parser_checked=True)
        processes, events = [], []

        def run_command(args, **kwargs):
            if args[-1].endswith("recipe_pd_probe.py"):
                payload = json.loads(kwargs["input"])
                family = payload["family"]
                events.append(("probe", family))
                self.assertEqual(
                    kwargs["env"]["MC_GID_INDEX"], "5" if family == "ipv6" else "3"
                )
                self.assertEqual(payload["devices"], ["mlx5_1"])
                self.assertEqual(payload["prefill"], [0, 1])
                self.assertTrue(kwargs["timeout"])

        def launch(args, **kwargs):
            if args[4] != "sglang_router.launch_router":
                self.assertEqual(kwargs["env"]["MC_GID_INDEX"], "3" if retry else "5")
            self.assertEqual(kwargs["env"]["NO_PROXY"], kwargs["env"]["no_proxy"])
            self.assertIn(self.addresses[3], kwargs["env"]["no_proxy"])
            process = Mock(poll=Mock(return_value=None))
            processes.append(process)
            events.append(("launch", args[4]))
            if case == "early_signal":
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            return process

        original_write = runner._barrier_write

        def publish(root, name, payload):
            events.append(("write", name))
            original_write(root, name, payload)
            if name == "pd-measured.json":
                for peer in range(1, 4):
                    write(f"pd-cleanup-ready-{peer}.json", peer, live=True)
            if name.startswith("pd-cleanup-ready-") and case == "worker_unplanned_exit":
                processes[0].poll.return_value = 7
            if name == "pd-cleanup.json":
                for peer in range(1, 4):
                    write(
                        f"exit-rank-{peer}.json",
                        peer,
                        exit_code=1 if case == "worker_failure" and peer == 3 else 0,
                    )

        def performance(*args):
            if case == "dead":
                processes[0].poll.return_value = 7
            if case == "peer_failure":
                write("fail-rank-3.json", 3, exit_code=1)
            if case == "gate_failure":
                raise ValueError("Golden failed")
            args[-1]()
            return [dict(golden_passed=True)]

        def stop(process):
            events.append(("stop", processes.index(process)))
            if case == "cleanup_signal":
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return True, 7 if case == "cleanup_failure" else -signal.SIGTERM

        if rank:
            write("pd-measured.json", 0, status="ok")
            write("pd-cleanup.json", 0, status="ok")
        handlers = {
            sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)
        }
        config = copy.deepcopy(self.config)
        if case == "readiness_timeout":
            config["pd_config"]["ready_timeout_s"] = 0.05
        with (
            patch.object(runner, "_pd_host_address", return_value=self.addresses[rank]),
            patch.object(runner, "_build_sglang_serve_parser"),
            patch.object(
                runner,
                "validate_flags_with_parser",
                side_effect=ValueError("native parser")
                if case == "parser_failure"
                else None,
            ),
            patch.object(runner.subprocess, "Popen", side_effect=launch),
            patch.object(runner.subprocess, "run", side_effect=run_command),
            patch.object(runner, "_stop_process_group", side_effect=stop),
            patch.object(
                runner, "_pd_health", return_value=case != "readiness_timeout"
            ),
            patch.object(runner, "_pd_performance", side_effect=performance),
            patch.object(runner, "_barrier_write", side_effect=publish),
        ):
            if case == "ok":
                result = runner._run_pd(
                    config, 2, rank, barrier, self.addresses[0] + ":2040", poll_s=0.001
                )
                self.assertEqual(result["outcome"], "pass")
            else:
                with self.assertRaises(
                    (ValueError, RuntimeError, InterruptedError, TimeoutError)
                ):
                    runner._run_pd(
                        config,
                        2,
                        rank,
                        barrier,
                        self.addresses[0] + ":2040",
                        poll_s=0.001,
                    )
        self.assertEqual(handlers, {sig: signal.getsignal(sig) for sig in handlers})
        self.assertEqual(sum(e[0] == "stop" for e in events), len(processes))
        if rank == 0:
            self.assertEqual(
                runner._pd_read(barrier, "rank0.done")["status"],
                "ok" if case == "ok" else "error",
            )
            if case == "ok":
                self.assertLess(
                    events.index(("stop", 0)), events.index(("write", "rank0.done"))
                )
                self.assertLess(
                    events.index(("write", "pd-measured.json")),
                    events.index(("write", "pd-cleanup.json")),
                )
        return events

    def test_probe_before_model_load_and_retry_on_peer_failure(self):
        for case in ("mixed", "probe_failed"):
            events = self.runtime_case(case)
            self.assertFalse(any(tag == "launch" for tag, _ in events))
        events = self.runtime_case("ok", retry=True)
        self.assertEqual(
            [value for tag, value in events if tag == "probe"], ["ipv6", "ipv4"]
        )
        self.assertLess(
            events.index(("probe", "ipv4")),
            next(i for i, event in enumerate(events) if event[0] == "launch"),
        )

    def test_startup_success_workers_and_failure_cleanup_signal(self):
        for rank in range(4):
            with self.subTest(rank=rank):
                events = self.runtime_case("ok", rank)
                self.assertEqual(
                    sum(event[0] == "launch" for event in events), 2 if rank == 0 else 1
                )
        for case in (
            "dead",
            "peer_failure",
            "gate_failure",
            "worker_failure",
            "cleanup_failure",
            "early_signal",
            "cleanup_signal",
            "digest_mismatch",
            "rank_mismatch",
            "duplicate_ip",
            "parser_failure",
            "readiness_timeout",
        ):
            with self.subTest(case=case):
                self.runtime_case(case)
        self.runtime_case("worker_unplanned_exit", 1)

    def test_run_pins_snapshot_and_resolves_all_role_assets(self):
        ranks = self.root / "ranks"
        ranks.mkdir()
        (ranks / "barrier").mkdir(mode=0o700)
        results = self.root / "results"
        results.mkdir()
        model = str(self.root / "snapshot")
        for rank in range(4):
            with (
                patch.dict(
                    os.environ,
                    PPU_CI_NNODES="4",
                    RECIPE_PPU_COUNT="8",
                    PPU_CI_NODE_RANK=str(rank),
                    PPU_CI_RANKS_DIR=str(ranks),
                    PPU_CI_DIST_INIT_ADDR=self.addresses[0] + ":2040",
                    PPU_CI_BOARD="ZW-M890P",
                ),
                patch.object(runner, "RESULTS", results),
                patch.object(
                    runner, "_resolve_gang_snapshot", return_value=(model, "a" * 40)
                ) as snapshot,
                patch.object(
                    runner, "_run_pd", return_value={"outcome": "pass"}
                ) as runtime,
            ):
                runner.run(self.policy_path, "e2e_perf", 2)
                self.assertEqual(snapshot.call_args.kwargs["nnodes"], 4)
                self.assertEqual(snapshot.call_args.kwargs["node_rank"], rank)
                cfg = runtime.call_args.args[0]
                self.assertEqual(cfg["resolved_model"], model)
                self.assertNotEqual(cfg["config_digest"], self.config["config_digest"])
                for role in cfg["pd_config"]["roles"].values():
                    self.assertEqual(role["resolved"]["resolved_model"], model)
                    self.assertEqual(role["resolved"]["resolved_tokenizer"], model)

    def test_private_records_fail_closed(self):
        root = self.root
        for payload in ("[]", '{"rank":0,"rank":1}', "x" * 65537, "{bad"):
            (root / "bad.json").write_text(payload)
            with self.assertRaises(ValueError):
                runner._pd_read(root, "bad.json")
        (root / "link.json").symlink_to(root / "bad.json")
        with self.assertRaises(OSError):
            runner._pd_read(root, "link.json")
        with self.assertRaises(ValueError):
            runner._pd_read(root, "../bad.json")


if __name__ == "__main__":
    unittest.main()

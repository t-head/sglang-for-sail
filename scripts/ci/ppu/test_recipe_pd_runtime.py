# SPDX-License-Identifier: Apache-2.0
"""Hardware-free tests of colocated and multi-node PD execution."""

import contextlib
import copy
import io
import json
import os
import signal
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import recipe_report
import recipe_runner as runner
from test_recipe_pd_config import (
    GENERIC_POLICY,
    POLICY,
    RECIPE,
    generic_2p1d_fixture,
    generic_fixture,
    generic_golden,
    generic_pd_files,
    resolve_generic_pd,
)


class Response(io.BytesIO):
    status = 200


def runtime_fixture():
    recipe, policy, _ = generic_2p1d_fixture()
    stage = policy["tiers"]["e2e_perf"]["stages"][0]
    stage["concurrencies"] = [4]
    golden = generic_golden([stage])
    rules = golden["performance"][stage["id"]]["metrics"]
    rules["output_throughput"]["value"] = 320.0
    rules["output_throughput_per_ppu"]["value"] = 10.0
    for name, limit in (("ttft_mean_ms", 20.0), ("tpot_mean_ms", 5.0)):
        rules[name].pop("tolerance_pct")
        rules[name]["max_value"] = limit
    return recipe, policy, golden


def measurement(spec, count, concurrency, *, chat=False):
    total = count * spec["output_length"]
    duration = total / (100.0 if spec["output_length"] == 1 else 320.0)
    row = dict(
        backend="sglang-oai-chat" if chat else "sglang",
        dataset_name="calibrated-shared-chat-v1" if chat else "generated-shared-prefix",
        completed=count,
        max_concurrency=concurrency,
        duration=duration,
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
    if not chat:
        row.update(
            gsp_system_prompt_len=spec["prefix_length"],
            gsp_question_len=spec["input_length"] - spec["prefix_length"],
            gsp_output_len=spec["output_length"],
            gsp_range_ratio=1,
        )
    for family in ("ttft", "tpot", "itl", "e2e_latency"):
        for stat in ("mean", "median", "p95", "p99"):
            row[f"{stat}_{family}_ms"] = 5.0
    return row


class PDRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        old_umask = os.umask(0o077)
        self.addCleanup(os.umask, old_umask)
        self.fixture = runtime_fixture()
        self.config = resolve_generic_pd(self.fixture, served_model_name=runner.MODEL)
        self.stage = self.config["stages"][0]
        (self.concurrency,) = self.stage["concurrencies"]
        self.addresses = {r: f"192.0.2.{11 + r}" for r in range(4)}
        self.rendezvous = self.addresses[0] + ":29500"
        self.nics = self.root / "nics"
        self.nics.mkdir()
        for nic in ("mlx5_0", "mlx5_1", "other_0"):
            (self.nics / nic).mkdir()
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
        results = self.root / "results"
        results.mkdir()
        result_patch = patch.object(runner, "RESULTS", results)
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

    def test_colocated_1p1d_maps_each_roles_four_assigned_devices(self):
        config = runner.resolve_recipe(
            RECIPE, policy_path=POLICY, tier="e2e_perf", served_model_name=runner.MODEL
        )
        addresses = {0: self.addresses[0]}
        with runner._pd_no_proxy(addresses.values()):
            for name, visible, port, nccl in (
                ("prefill", "7,6,5,4", "2000", "2020"),
                ("decode", "3,2,1,0", "2256", "2276"),
            ):
                role = config["pd_config"]["roles"][name]
                resolved = runner._pd_role_config(config, role, 0, addresses)
                env, flags = resolved["server_env"], resolved["argv"][5:]
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], visible)
                self.assertEqual(env["RANK"], "0")
                self.assertEqual(env["NNODES"], "1")
                self.assertEqual(env["SGLANG_HOST_IP"], addresses[0])
                self.assertEqual(runner._flag_value(flags, "--port"), port)
                self.assertEqual(runner._flag_value(flags, "--nccl-port"), nccl)
                self.assertEqual(
                    runner._flag_value(flags, "--disaggregation-ib-device"), "mlx5_1"
                )
                self.assertEqual("--disable-radix-cache" in flags, name == "decode")
                for placeholder in ("{kv_ip}", "{kv_port}", "{ib_devices}"):
                    self.assertFalse(any(placeholder in token for token in flags))

    def test_role_local_ranks_nics_and_assigned_devices(self):
        with runner._pd_no_proxy(self.addresses.values()):
            for role in self.config["pd_config"]["roles"].values():
                for index, placement in enumerate(role["placements"]):
                    cfg = runner._pd_role_config(
                        self.config, role, index, self.addresses
                    )
                    env, flags = cfg["server_env"], cfg["argv"][5:]
                    self.assertEqual(runner._flag_value(flags, "--host"), "0.0.0.0")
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
                            self.addresses[2] + ":2023",
                        )
                    else:
                        self.assertIsNone(runner._flag_value(flags, "--nnodes"))
        with patch.dict(os.environ, HOST_IP="10.0.0.99", SGLANG_HOST_IP="", POD_IP=""):
            sock = Mock()
            sock.getsockname.return_value = (self.addresses[1], 1234)
            with patch.object(runner.socket, "socket") as factory:
                factory.return_value.__enter__.return_value = sock
                self.assertEqual(
                    runner._pd_host_address(self.rendezvous), self.addresses[1]
                )
                sock.connect.assert_called_once_with((self.addresses[0], 29500))
            self.assertEqual(runner._pd_host_address(""), "10.0.0.99")
            with (
                patch.dict(os.environ, HOST_IP=""),
                patch.object(runner.socket, "socket") as factory,
                patch.object(
                    runner.socket, "gethostbyname", return_value="127.0.1.1"
                ) as hostname,
            ):
                route = factory.return_value.__enter__.return_value
                route.getsockname.return_value = (self.addresses[1], 1234)
                self.assertEqual(runner._pd_host_address(""), self.addresses[1])
                route.connect.assert_called_once_with(("192.0.2.1", 9))
                hostname.assert_not_called()
            with (
                patch.dict(os.environ, HOST_IP=""),
                patch.object(runner.socket, "socket", side_effect=OSError),
                patch.object(runner.socket, "gethostname", return_value="ppu-host"),
                patch.object(
                    runner.socket, "gethostbyname", return_value=self.addresses[0]
                ) as resolve,
            ):
                self.assertEqual(runner._pd_host_address(""), self.addresses[0])
                resolve.assert_called_once_with("ppu-host")

    def test_hca_list_modifiers_apply_to_every_entry(self):
        for nic in ("mlx5_2", "mlx5_20", "mlx5_10"):
            (self.nics / nic).mkdir()
        role = next(iter(self.config["pd_config"]["roles"].values()))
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
                    cfg = runner._pd_role_config(self.config, role, 0, self.addresses)
                    self.assertEqual(
                        runner._flag_value(cfg["argv"], "--disaggregation-ib-device"),
                        expected,
                    )
        with patch.dict(os.environ, NCCL_IB_HCA="=missing", PCCL_IB_HCA=""):
            with self.assertRaisesRegex(ValueError, "assigned RDMA devices"):
                runner._pd_role_config(self.config, role, 0, self.addresses)

    def test_bench_command_warm_prefix_gate_and_incomplete_zero_exit(self):
        commands = []

        def launch(args, **kwargs):
            commands.append((args, kwargs["env"]))
            count = int(runner._flag_value(args, "--num-prompts"))
            spec = dict(
                input_length=int(runner._flag_value(args, "--random-input-len")),
                output_length=int(runner._flag_value(args, "--random-output-len")),
                prefix_length=int(runner._flag_value(args, "--gsp-system-prompt-len")),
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
                self.config, {"prefill": "http://worker"}, "http://router", lambda: None
            )
        self.assertEqual(flush.call_count, 1)
        self.assertEqual(len(commands), 2)
        for (args, env), question, count, concurrency in zip(
            commands, (0, 512), (2, 8), (1, 4)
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
        spec, count = self.stage["input"], self.stage["request_count"]
        row = measurement(spec, count, self.concurrency)
        metric_args = (spec, self.concurrency, count, self.config["ppu_count"])
        for key, value in (
            ("completed", count - 1),
            ("output_lens", [spec["output_length"] - 1] * count),
            ("errors", ["error"] * count),
            ("gsp_system_prompt_len", row["gsp_system_prompt_len"] + 1),
            ("gsp_question_len", row["gsp_question_len"] + 1),
            ("gsp_output_len", row["gsp_output_len"] + 1),
            ("gsp_range_ratio", 1.01),
            ("duration", float("nan")),
            ("mean_tpot_ms", float("inf")),
            ("cache_report", {}),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                runner._pd_bench_metrics({**row, key: value}, *metric_args)
        incomplete = {
            key: value
            for key, value in row.items()
            if key not in {"cache_report", "cached_tokens"}
        }
        with self.assertRaisesRegex(ValueError, "missing PD cache report"):
            runner._pd_bench_metrics(incomplete, *metric_args)
        for golden in (
            None,
            {},
            {**self.config["golden"], "performance": {}},
            {**self.config["golden"], "model": "wrong"},
        ):
            cfg = {**self.config, "golden": golden}
            with self.assertRaises(ValueError):
                runner._pd_performance(cfg, {}, "http://router", lambda: None)
        cfg = copy.deepcopy(self.config)
        rules = cfg["golden"]["performance"][self.stage["id"]]["metrics"]
        rules["output_throughput"]["value"] *= 2
        with (
            patch.object(runner, "bench", return_value=row),
            self.assertRaisesRegex(ValueError, "Golden gate"),
        ):
            runner._pd_performance(cfg, {}, "http://router", lambda: None)

    def test_chat_calibrates_warms_and_measures_through_router(self):
        cfg = copy.deepcopy(self.config)
        stage = cfg["stages"][0]
        stage["engine"] = "sglang_chat_bench"
        baseline = cfg["golden"]["performance"][stage["id"]]
        baseline["workload"]["engine"] = stage["engine"]
        spec, prefix = stage["input"], stage["input"]["prefix_length"]
        endpoints = {
            name: f"http://{name}.worker" for name in cfg["pd_config"]["roles"]
        }
        prefill = next(
            endpoints[name]
            for name, role in cfg["pd_config"]["roles"].items()
            if role["kind"] == "prefill"
        )
        router = "http://router"
        events = []

        def respond(request, **kwargs):
            url = request.full_url
            if url.endswith("/flush_cache"):
                events.append(url)
                return Response(b"Cache flushed.")
            payload = json.loads(request.data)
            self.assertEqual(payload["chat_template_kwargs"], {"thinking": False})
            (message,) = payload["messages"]
            self.assertEqual(message["role"], "user")
            tokens = message["content"].split()
            if url == prefill + "/tokenize":
                return Response(
                    json.dumps(dict(tokens=tokens, count=len(tokens))).encode()
                )
            self.assertEqual(url, router + "/v1/chat/completions")
            self.assertTrue(payload["stream"] and payload["ignore_eos"])
            self.assertEqual(payload["stream_options"], {"include_usage": True})
            events.append(url)
            usage = dict(
                prompt_tokens=len(tokens),
                completion_tokens=16,
                prompt_tokens_details=dict(cached_tokens=prefix),
            )
            return Response(
                b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                + b"data: "
                + json.dumps({"usage": usage}).encode()
                + b"\n\ndata: [DONE]\n\n"
            )

        def launch(args, output, timeout, check, *, preserve_cache):
            self.assertEqual(args[1:4], ["-I", "-B", "-c"])
            worker = args.index("--chat-bench-worker")
            base, tokenizer, shared, result, *shape = args[worker + 1 :]
            seed, count, concurrency, inp, out, suffix_words = map(int, shape)
            self.assertEqual((base, tokenizer), (router, cfg["resolved_tokenizer"]))
            self.assertEqual(result, str(output))
            self.assertEqual(len(Path(shared).read_text().split()), prefix + 32)
            self.assertEqual((timeout, seed), (stage["timeout_s"], stage["seed"]))
            self.assertTrue(preserve_cache)
            events.append((inp, out, concurrency, count))
            self.assertEqual(suffix_words == 0, out == 1)
            return measurement(
                dict(input_length=inp, output_length=out, prefix_length=prefix),
                count,
                concurrency,
                chat=True,
            )

        with (
            patch.object(runner, "urlopen", side_effect=respond),
            patch.object(runner, "_run_bench_command", side_effect=launch),
            patch.object(runner, "bench") as native_bench,
        ):
            samples = runner._pd_performance(cfg, endpoints, router, lambda: None)
        native_bench.assert_not_called()
        self.assertEqual(
            events,
            [
                router + "/v1/chat/completions",
                *(url + "/flush_cache" for url in endpoints.values()),
                (prefix + 32, 1, 1, stage["warmup_count"]),
                router + "/v1/chat/completions",
                (
                    spec["input_length"],
                    spec["output_length"],
                    self.concurrency,
                    stage["request_count"],
                ),
            ],
        )
        self.assertTrue(samples[0]["golden_passed"])
        self.assertEqual(samples[0]["workload"], baseline["workload"])

    def test_chat_cache_gate_rejects_one_miss_even_if_average_passes(self):
        spec = self.stage["input"]
        row = measurement(spec, 2, 2, chat=True)
        row["cached_tokens"][0] -= 64
        row["cached_tokens"][1] += 64
        with self.assertRaisesRegex(ValueError, "required cached prefix"):
            runner._pd_bench_metrics(
                row, spec, 2, 2, self.config["ppu_count"], chat=True
            )

    def test_chat_worker_requires_actual_usage_not_requested_lengths(self):
        usage = {"prompt_tokens": 1024, "completion_tokens": 128}
        valid = {**usage, "prompt_tokens_details": {"cached_tokens": 512}}
        responses = [
            (None, True, "text"),
            ({**valid, "prompt_tokens": 1023}, True, "text"),
            ({**valid, "completion_tokens": 127}, True, "text"),
            (valid, False, "text"),
            (valid, True, ""),
            (usage, True, "text"),
            (
                {**usage, "prompt_tokens_details": {"cached_tokens": "512"}},
                True,
                "text",
            ),
            ({**usage, "prompt_tokens_details": {"cached_tokens": True}}, True, "text"),
            ({**usage, "prompt_tokens_details": {"cached_tokens": 1025}}, True, "text"),
            ({**usage, "prompt_tokens_details": {"cached_tokens": 0}}, True, "text"),
            (valid, True, "text"),
        ]
        server_traffic = SimpleNamespace(get_tokenizer=Mock(), random=Mock(), np=Mock())
        traffic_requests = SimpleNamespace(_record_server_prompt_len=Mock())

        async def native_chat(response, pbar):
            usage, stream_done, generated_text = response
            result = SimpleNamespace(
                success=True,
                prompt_len=1024,
                output_len=128,
                cached_tokens=777,
                stream_done=stream_done,
                generated_text=generated_text,
            )
            if usage is not None:
                traffic_requests._record_server_prompt_len({"usage": usage}, result)
            return result

        async def native_benchmark(**kwargs):
            self.assertEqual(kwargs["api_url"], "http://router/v1/chat/completions")
            args = kwargs["args"]
            self.assertEqual(args.warmup_requests, 0)
            self.assertEqual(args.max_concurrency, 4)
            self.assertEqual(args.dataset_name, "calibrated-shared-chat-v1")
            self.assertEqual(args.output_file, "result.jsonl")
            self.assertTrue(args.output_details and args.cache_report)
            self.assertEqual(
                kwargs["extra_request_body"]["chat_template_kwargs"],
                {"thinking": False},
            )
            self.assertEqual(len(kwargs["input_requests"]), 4)
            self.assertEqual(kwargs["input_requests"][0].prompt[0]["role"], "user")
            chat = traffic_requests.ASYNC_REQUEST_FUNCS[args.backend]
            results = [await chat(response) for response in responses]
            self.assertEqual([r.success for r in results], [False] * 9 + [True, True])
            self.assertEqual(
                results[3].error,
                "PD Chat response missing content or stream terminator",
            )
            self.assertEqual(results[4].error, results[3].error)
            self.assertEqual(
                results[5].error, "PD Chat response missing valid cached-token usage"
            )
            self.assertEqual([r.cached_tokens for r in results[-2:]], [0, 512])

        traffic_requests.ASYNC_REQUEST_FUNCS = {"sglang-oai-chat": native_chat}
        server_traffic.benchmark = native_benchmark
        shared = self.root / "chat-shared.txt"
        shared.write_text("Synthetic reference material")
        with patch.dict(
            sys.modules,
            {
                "sglang": SimpleNamespace(),
                "sglang.benchmark": SimpleNamespace(
                    server_traffic=server_traffic, traffic_requests=traffic_requests
                ),
                "sglang.benchmark.datasets": SimpleNamespace(
                    DatasetRow=SimpleNamespace
                ),
                "sglang.benchmark.traffic_args": SimpleNamespace(
                    TrafficArgs=SimpleNamespace
                ),
            },
        ):
            runner._pd_chat_worker(
                "http://router",
                "tokenizer",
                str(shared),
                "result.jsonl",
                "42",
                "4",
                "4",
                "1024",
                "128",
                "32",
            )

    def test_bench_uses_configured_performance_seed(self):
        stage = {**self.stage, "seed": 43}
        row = measurement(stage["input"], stage["request_count"], self.concurrency)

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
                self.concurrency,
                stage["request_count"],
                "seed",
                check=lambda: None,
                gsp=True,
            )

    def test_performance_absolute_mean_latency_boundaries(self):
        rules = self.config["golden"]["performance"][self.stage["id"]]["metrics"]
        row = measurement(
            self.stage["input"], self.stage["request_count"], self.concurrency
        )
        for metric in ("ttft", "tpot"):
            row[f"mean_{metric}_ms"] = rules[f"{metric}_mean_ms"]["max_value"]
        with patch.object(runner, "bench", return_value=row):
            samples = runner._pd_performance(
                self.config, {}, "http://router", lambda: None
            )
        self.assertTrue(samples[0]["golden_passed"])
        for metric in ("ttft", "tpot"):
            changed = {**row, f"mean_{metric}_ms": row[f"mean_{metric}_ms"] + 0.01}
            with (
                self.subTest(metric=metric),
                patch.object(runner, "bench", return_value=changed),
                self.assertRaisesRegex(ValueError, "Golden gate"),
            ):
                runner._pd_performance(self.config, {}, "http://router", lambda: None)

    def test_performance_executes_configured_samples_and_binds_workload(self):
        cfg = copy.deepcopy(self.config)
        stage = cfg["stages"][0]
        stage.update(concurrencies=[1, 4], repeats=2, seed=43, timeout_s=1801)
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
                cfg, {"prefill": "http://worker"}, "http://router", lambda: None
            )
        self.assertEqual(flush.call_count, 4)
        self.assertEqual(
            [(s["concurrency"], s["repeat"]) for s in samples],
            [(1, 1), (1, 2), (4, 1), (4, 2)],
        )
        self.assertTrue(all(s["workload"] == workload for s in samples))
        self.assertEqual(len(calls), 8)
        self.assertEqual(len({call[2] for call in calls}), 8)
        self.assertTrue(all(call[3:] == (43, 1801) for call in calls))
        for key, value in (("seed", 44), ("warmup_count", 3)):
            changed = copy.deepcopy(cfg)
            changed["stages"][0][key] = value
            with self.subTest(key=key), patch.object(runner, "bench") as run:
                with self.assertRaisesRegex(ValueError, "Golden workload mismatch"):
                    runner._pd_performance(changed, {}, "http://router", lambda: None)
                run.assert_not_called()

    def test_report_preserves_bounded_performance_workload_evidence(self):
        results = self.root / "results"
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
                MODEL_KEY=GENERIC_POLICY.stem,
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
                    self.concurrency,
                    self.stage["request_count"],
                    failure,
                    timeout=0,
                    check=check,
                    gsp=True,
                )
            stop.assert_called_once_with(process)

    def runtime_case(self, case, rank=0):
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
                write(f"pd-node-{peer}.json", peer, host=self.addresses[peer])
                write(f"pd-launched-{peer}.json", peer, parser_checked=True)
        processes, events = [], []

        def launch(args, **kwargs):
            self.assertEqual(kwargs["env"]["NO_PROXY"], kwargs["env"]["no_proxy"])
            self.assertIn(self.addresses[3], kwargs["env"]["no_proxy"])
            if case == "ok" and args[4] == "sglang_router.launch_router":
                self.assertEqual(
                    [
                        args[i + 1 : i + 3]
                        for i, flag in enumerate(args)
                        if flag == "--prefill"
                    ],
                    [
                        [f"http://{self.addresses[0]}:2000", "2002"],
                        [f"http://{self.addresses[1]}:2010", "2012"],
                    ],
                )
                self.assertEqual(
                    [args[i + 1] for i, flag in enumerate(args) if flag == "--decode"],
                    [f"http://{self.addresses[2]}:2020"],
                )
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
            patch.object(runner.subprocess, "run"),
            patch.object(runner, "_stop_process_group", side_effect=stop),
            patch.object(
                runner, "_pd_health", return_value=case != "readiness_timeout"
            ),
            patch.object(runner, "_pd_performance", side_effect=performance),
            patch.object(runner, "_barrier_write", side_effect=publish),
        ):
            if case == "ok":
                result = runner._run_pd(
                    config, 2, rank, barrier, self.rendezvous, poll_s=0.001
                )
                self.assertEqual(result["outcome"], "pass")
            else:
                with self.assertRaises(
                    (ValueError, RuntimeError, InterruptedError, TimeoutError)
                ):
                    runner._run_pd(
                        config, 2, rank, barrier, self.rendezvous, poll_s=0.001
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
        model = str(self.root / "snapshot")
        for rank in range(4):
            with (
                self.subTest(rank=rank),
                generic_pd_files(*self.fixture) as load,
                patch.object(runner, "_load_yaml", load),
                patch.dict(
                    os.environ,
                    PPU_CI_NNODES="4",
                    RECIPE_PPU_COUNT="8",
                    PPU_CI_NODE_RANK=str(rank),
                    PPU_CI_RANKS_DIR=str(ranks),
                    PPU_CI_DIST_INIT_ADDR=self.rendezvous,
                    PPU_CI_BOARD="ZW-M890P",
                ),
                patch.object(
                    runner, "_resolve_gang_snapshot", return_value=(model, "a" * 40)
                ) as snapshot,
                patch.object(
                    runner, "_run_pd", return_value={"outcome": "pass"}
                ) as runtime,
            ):
                runner.run(GENERIC_POLICY, "e2e_perf", 2)
                self.assertEqual(snapshot.call_args.kwargs["nnodes"], 4)
                self.assertEqual(snapshot.call_args.kwargs["node_rank"], rank)
                cfg = runtime.call_args.args[0]
                self.assertEqual(cfg["resolved_model"], model)
                self.assertNotEqual(cfg["config_digest"], self.config["config_digest"])
                for role in cfg["pd_config"]["roles"].values():
                    self.assertEqual(role["resolved"]["resolved_model"], model)
                    self.assertEqual(role["resolved"]["resolved_tokenizer"], model)

    def test_configured_node_and_role_counts_complete_cleanup(self):
        for nnodes in (1, 2, 6):
            placements = (
                None
                if nnodes == 1
                else [
                    (
                        "prefill" if rank < nnodes // 2 else "decode",
                        [(rank, list(range(8)))],
                    )
                    for rank in range(nnodes)
                ]
            )
            config = resolve_generic_pd(
                generic_fixture(8, placements, nnodes), served_model_name=runner.MODEL
            )
            role_count = 2 if nnodes == 1 else nnodes
            barrier = self.root / f"configured-{nnodes}"
            barrier.mkdir(mode=0o700)
            addresses = {r: f"192.0.2.{11 + r}" for r in range(nnodes)}
            digest = config["config_digest"]

            def peer_record(name, rank, **values):
                runner._barrier_write(
                    barrier, name, dict(rank=rank, config_digest=digest, **values)
                )

            for rank in range(1, nnodes):
                peer_record(f"pd-node-{rank}.json", rank, host=addresses[rank])
                peer_record(f"pd-launched-{rank}.json", rank, parser_checked=True)
            original_write = runner._barrier_write
            events, commands = [], []

            def publish(root, name, payload):
                original_write(root, name, payload)
                events.append(name)
                if name == "pd-measured.json":
                    for rank in range(1, nnodes):
                        original_write(
                            root,
                            f"pd-cleanup-ready-{rank}.json",
                            dict(rank=rank, config_digest=digest, live=True),
                        )
                if name == "pd-cleanup.json":
                    for rank in range(1, nnodes):
                        original_write(
                            root,
                            f"exit-rank-{rank}.json",
                            dict(rank=rank, config_digest=digest, exit_code=0),
                        )

            def launch(args, **kwargs):
                commands.append((args, kwargs["env"]))
                return Mock(poll=Mock(return_value=None))

            with (
                self.subTest(nnodes=nnodes),
                patch.object(
                    runner, "_pd_host_address", return_value=addresses[0]
                ) as host_address,
                patch.object(runner, "_build_sglang_serve_parser"),
                patch.object(runner, "validate_flags_with_parser"),
                patch.object(runner.subprocess, "Popen", side_effect=launch),
                patch.object(runner.subprocess, "run"),
                patch.object(
                    runner,
                    "_stop_process_group",
                    side_effect=lambda p: (
                        events.append("stop") or True,
                        -signal.SIGTERM,
                    ),
                ),
                patch.object(runner, "_pd_health", return_value=True) as health,
                patch.object(runner, "_pd_performance", return_value=[]),
                patch.object(runner, "_barrier_write", side_effect=publish),
            ):
                rendezvous = (
                    "127.0.0.1:29500" if nnodes == 1 else addresses[0] + ":29500"
                )
                result = runner._run_pd(config, 0, 0, barrier, rendezvous, poll_s=0.001)
            host_address.assert_called_once_with("" if nnodes == 1 else rendezvous)
            self.assertEqual(result["outcome"], "pass")
            self.assertIn(
                ((f"http://{addresses[0]}:8008", role_count),),
                [(c.args,) for c in health.call_args_list],
            )
            self.assertLess(events.index("stop"), events.index("rank0.done"))
            if nnodes == 1:
                self.assertEqual(commands[0][1]["CUDA_VISIBLE_DEVICES"], "7,6,5,4")
                self.assertEqual(commands[1][1]["CUDA_VISIBLE_DEVICES"], "3,2,1,0")
                self.assertEqual(len(commands), 3)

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

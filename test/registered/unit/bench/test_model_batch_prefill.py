"""CPU coverage for the one-batch benchmark."""

import multiprocessing
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.benchmark import model_batch, server_batch
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestOneBatchPrefill(CustomTestCase):
    def test_materializes_staged_ids_after_mlp_sync(self):
        ids = torch.tensor([11, 12, 13])
        batch = SimpleNamespace(device="cpu", input_ids=None)

        def prepare_for_extend():
            batch.prefill_input_ids_cpu = ids

        def check_sync(prepared, _):
            self.assertIs(prepared.prefill_input_ids_cpu, ids)
            self.assertIsNone(prepared.input_ids)

        batch.prepare_for_extend = prepare_for_extend
        with patch.object(
            model_batch, "_maybe_prepare_mlp_sync_batch", side_effect=check_sync
        ) as sync:
            model_batch._prepare_prefill_batch(batch, None)

        sync.assert_called_once_with(batch, None)
        torch.testing.assert_close(batch.input_ids, ids)
        self.assertIsNone(batch.prefill_input_ids_cpu)

    def test_preserves_existing_input_ids(self):
        ids = torch.tensor([21, 22])
        batch = SimpleNamespace(
            device="cpu",
            prepare_for_extend=lambda: None,
            input_ids=ids,
            prefill_input_ids_cpu=torch.tensor([31, 32]),
        )
        with patch.object(model_batch, "require_mlp_sync", return_value=False):
            model_batch._prepare_prefill_batch(batch, None)

        self.assertIs(batch.input_ids, ids)


class TestServerWarmup(CustomTestCase):
    def test_warmup_excludes_skipped_shapes_and_keeps_repeated_samples(self):
        """Per-shape warmup must never count as a timed batch."""
        server = SimpleNamespace(admin_api_key=None)
        info = {
            "tokenizer_path": "dummy",
            "internal_states": [
                {
                    "effective_max_running_requests_per_dp": 1,
                    "memory_usage": {"token_capacity": 10},
                }
            ],
        }
        for enabled, skip, expected in [
            (True, False, [4, 4, 4, 4, 8, 8, 8, 8]),
            (False, False, [1024, 4, 4, 4, 8, 8, 8]),
            (True, True, [4, 4, 4, 8, 8, 8]),
        ]:
            args = server_batch.ServerBatchArgs(
                result_filename="results.jsonl",
                input_len=(4, 4, 4, 16, 8, 8, 8),
                output_len=(1,),
                skip_warmup=skip,
            )
            requests = []
            saved = []

            def request(
                url, config, batch_size, input_len, output_len, tokenizer, **kw
            ):
                requests.append(input_len)
                if config.result_filename:
                    saved.append(input_len)
                return input_len

            with (
                self.subTest(enabled=enabled, skip=skip),
                envs.SGLANG_BENCHMARK_WARMUP_PER_SHAPE.override(enabled),
                patch.object(server_batch, "acquire_endpoint"),
                patch.object(server_batch, "get_server_info", return_value=info),
                patch.object(server_batch, "get_tokenizer"),
                patch.object(server_batch, "run_one_case", request),
            ):
                results, _ = server_batch.run_benchmark_internal(server, args)
                self.assertEqual(requests, expected)
                self.assertEqual(saved, [4, 4, 4, 8, 8, 8])
                self.assertEqual(results, saved)


class TestModelBatchBenchmark(CustomTestCase):
    def test_benchmark_requests_support_health_check_detection(self):
        args = model_batch.ModelBatchArgs(batch_size=(2,), cut_len=1)
        tokenizer = SimpleNamespace(encode=lambda text: [1, 2, 3])
        _, correctness = model_batch.prepare_inputs_for_correctness_test(
            args, tokenizer, ["first", "second"]
        )
        latency = model_batch.prepare_synthetic_inputs_for_latency_test(2, 3)

        for requests in (correctness, latency):
            self.assertEqual([req.rid for req in requests], ["0", "1"])
            for req in requests:
                self.assertFalse(is_health_check_generate_req(req))

    def test_cp_decode_limit(self):
        cfg = SimpleNamespace(
            attn_cp_size=8, cuda_graph_config=None, cuda_graph_max_bs_decode=16
        )
        self.assertEqual(
            model_batch._benchmark_graph_config(cfg, [1])["decode"]["max_bs"], 16
        )
        cfg.cuda_graph_config = {"decode": {"max_bs": 32}, "prefill": {"max_bs": 3}}
        self.assertEqual(
            model_batch._benchmark_graph_config(cfg, [1]), cfg.cuda_graph_config
        )

        cfg.cuda_graph_config = cfg.cuda_graph_max_bs_decode = None
        for batches, expected in [([1], 8), ([1, 9], 16)]:
            graph = model_batch._benchmark_graph_config(cfg, batches)
            self.assertEqual(graph["decode"]["max_bs"], expected)

        cfg.attn_cp_size = 1
        cfg.cuda_graph_max_bs_decode = 16
        self.assertEqual(
            model_batch._benchmark_graph_config(cfg, [1])["decode"]["max_bs"], 1
        )

    def test_decode_bucket_uses_resolved_cp_size(self):
        cfg = SimpleNamespace(
            attn_cp_size=1,
            cuda_graph_config=None,
            cuda_graph_max_bs_decode=None,
            _resolution_finished=True,
        )
        declare_resolution(cfg, "validate_deepseek_v4_cp", attn_cp_size=8)
        graph = model_batch._benchmark_graph_config(cfg, [1])
        self.assertEqual(graph.decode.max_bs, 8)

    def test_tp_failure_stops_blocked_peer(self):
        workers = [
            multiprocessing.Process(target=time.sleep, args=(10,)),
            multiprocessing.Process(target=sys.exit, args=(7,)),
        ]
        for worker in workers:
            worker.start()

        with self.assertRaisesRegex(RuntimeError, "TP rank 3 exited with code 7"):
            model_batch._wait_for_tp_workers(workers, local_rank_start=2)
        self.assertFalse(workers[0].is_alive())
        self.assertNotEqual(workers[0].exitcode, 0)

    def test_warmup_per_shape(self):
        args = model_batch.ModelBatchArgs(input_len=(4, 8, 8), output_len=(1,))
        for enabled, expected in [
            (False, [4, 4, 8, 8]),
            (True, [4, 4, 8, 8, 8]),
        ]:
            with self.subTest(enabled=enabled):
                with (
                    envs.SGLANG_BENCHMARK_WARMUP_PER_SHAPE.override(enabled),
                    patch.object(
                        model_batch,
                        "prepare_synthetic_inputs_for_latency_test",
                        side_effect=lambda *args, **kwargs: object(),
                    ),
                    patch.object(
                        model_batch,
                        "latency_test_run_once",
                        side_effect=range(len(expected)),
                    ) as run,
                ):
                    results = model_batch._run_latency_sweep(
                        args, None, lambda *_: None, 0, []
                    )

                calls = run.call_args_list
                self.assertEqual([call.args[5] for call in calls], expected)
                self.assertEqual(len({call.args[3] for call in calls}), len(expected))
                self.assertEqual(results, [1, 3, 4] if enabled else [1, 2, 3])


if __name__ == "__main__":
    unittest.main()

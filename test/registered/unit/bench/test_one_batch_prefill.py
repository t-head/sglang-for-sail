"""CPU coverage for the one-batch benchmark."""

import multiprocessing
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.benchmark import one_batch
from sglang.srt.environ import envs
from sglang.srt.managers.utils import is_health_check_generate_req
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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
            one_batch, "_maybe_prepare_mlp_sync_batch", side_effect=check_sync
        ) as sync:
            one_batch._prepare_prefill_batch(batch, None)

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
        with patch.object(one_batch, "require_mlp_sync", return_value=False):
            one_batch._prepare_prefill_batch(batch, None)

        self.assertIs(batch.input_ids, ids)


class TestOneBatchBenchmark(CustomTestCase):
    def test_benchmark_requests_support_health_check_detection(self):
        args = one_batch.BenchArgs(batch_size=(2,), cut_len=1)
        tokenizer = SimpleNamespace(encode=lambda text: [1, 2, 3])
        _, correctness = one_batch.prepare_inputs_for_correctness_test(
            args, tokenizer, ["first", "second"]
        )
        latency = one_batch.prepare_synthetic_inputs_for_latency_test(2, 3)

        for requests in (correctness, latency):
            self.assertEqual([req.rid for req in requests], ["0", "1"])
            for req in requests:
                self.assertFalse(is_health_check_generate_req(req))

    def test_cp_decode_limit(self):
        cfg = SimpleNamespace(
            attn_cp_size=8, cuda_graph_config=None, cuda_graph_max_bs_decode=16
        )
        self.assertEqual(
            one_batch._benchmark_graph_config(cfg, [1])["decode"]["max_bs"], 16
        )
        cfg.cuda_graph_config = {"decode": {"max_bs": 32}, "prefill": {"max_bs": 3}}
        self.assertEqual(
            one_batch._benchmark_graph_config(cfg, [1]), cfg.cuda_graph_config
        )

        cfg.cuda_graph_config = cfg.cuda_graph_max_bs_decode = None
        for batches, expected in [([1], 8), ([1, 9], 16)]:
            graph = one_batch._benchmark_graph_config(cfg, batches)
            self.assertEqual(graph["decode"]["max_bs"], expected)

        cfg.attn_cp_size = 1
        cfg.cuda_graph_max_bs_decode = 16
        self.assertEqual(
            one_batch._benchmark_graph_config(cfg, [1])["decode"]["max_bs"], 1
        )

    def test_tp_failure_stops_blocked_peer(self):
        workers = [
            multiprocessing.Process(target=time.sleep, args=(10,)),
            multiprocessing.Process(target=sys.exit, args=(7,)),
        ]
        for worker in workers:
            worker.start()

        with self.assertRaisesRegex(RuntimeError, "TP rank 3 exited with code 7"):
            one_batch._wait_for_tp_workers(workers, local_rank_start=2)
        self.assertFalse(workers[0].is_alive())
        self.assertNotEqual(workers[0].exitcode, 0)

    def test_warmup_per_shape(self):
        args = one_batch.BenchArgs(input_len=(4, 8, 8))
        for enabled, expected in [
            (False, [4, 4, 8, 8]),
            (True, [4, 4, 8, 8, 8]),
        ]:
            with self.subTest(enabled=enabled):
                with (
                    envs.SGLANG_BENCHMARK_WARMUP_PER_SHAPE.override(enabled),
                    patch.object(
                        one_batch,
                        "prepare_synthetic_inputs_for_latency_test",
                        side_effect=lambda *unused: object(),
                    ),
                    patch.object(
                        one_batch,
                        "latency_test_run_once",
                        side_effect=range(len(expected)),
                    ) as run,
                ):
                    results = one_batch._run_latency_sweep(
                        args, None, lambda *_: None, 0, []
                    )

                calls = run.call_args_list
                self.assertEqual([call.args[5] for call in calls], expected)
                self.assertEqual(len({call.args[3] for call in calls}), len(expected))
                self.assertEqual(results, [1, 3, 4] if enabled else [1, 2, 3])


if __name__ == "__main__":
    unittest.main()

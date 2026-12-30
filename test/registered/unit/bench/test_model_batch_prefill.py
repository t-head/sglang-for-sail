"""CPU coverage for the one-batch benchmark."""

import multiprocessing
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.benchmark import model_batch, server_batch
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.environ import envs
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    is_health_check_generate_req,
)
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")


class TestOneBatchPrefill(CustomTestCase):
    def _cpu_model(self, **options):
        config = get_context().override_server_args(
            device="cpu", attention_backend="torch_native", page_size=1, **options
        )
        config.install()
        self.addCleanup(config.restore)
        return Mock(
            device="cpu",
            model_config=SimpleNamespace(
                vocab_size=64, token_id_vocab_size=64, is_encoder_decoder=False
            ),
            req_to_token_pool=ReqToTokenPool(2, 32, "cpu", False),
            token_to_kv_pool_allocator=TokenToKVPoolAllocator(
                64, torch.float32, "cpu", kvcache=None, need_sort=False
            ),
            sampling_params_pool=SamplingParamsPool(3, 64, "cpu"),
        )

    def _spec_runner(self):
        model = self._cpu_model(
            speculative_algorithm="NEXTN",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        )
        target = Mock(model_runner=model, preloaded_weights_bytes=0)
        target.get_memory_pool.return_value = model_batch.TpModelWorker.get_memory_pool(
            target
        )
        # Keep the real decode allocator and per-request bookkeeping. Only
        # the native write to the device slot table needs a kernel.
        writer = patch("sglang.srt.mem_cache.allocation.assign_req_to_token_pool_func")
        writer.start()
        self.addCleanup(writer.stop)
        draft = Mock(preloaded_weights_bytes=0)
        with (
            patch.object(model_batch, "TpModelWorker", return_value=target),
            patch.object(
                model_batch.SpeculativeAlgorithm,
                "create_worker",
                return_value=Mock(return_value=draft),
            ),
            patch.object(model_batch, "mambaish_config", return_value=None),
        ):
            return model_batch._SpecBenchRunner(
                None, SimpleNamespace(nccl_port=1234), 0
            )

    def test_spec_runner_shares_target_pools_with_draft(self):
        runner = self._spec_runner()
        model = runner.tp_worker.model_runner
        runner.draft_worker.alloc_memory_pool.assert_called_once_with(
            memory_pool_config=model.memory_pool_config,
            req_to_token_pool=model.req_to_token_pool,
            token_to_kv_pool_allocator=model.token_to_kv_pool_allocator,
            sampling_params_pool=model.sampling_params_pool,
        )

    def test_spec_prefill_and_successive_verifies(self):
        """NEXTN needs sampling rows on every launch and only commits accepted tokens."""
        runner = self._spec_runner()
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            2, 3, custom_inputs=[[1, 2, 3], [4, 5, 6]], output_len=8
        )
        first = EagleDraftInput(bonus_tokens=torch.tensor([7, 8]))
        second = EagleDraftInput(bonus_tokens=torch.tensor([11, 12]))

        def forward(batch):
            self.assertTrue(batch.sampling_info.facts.all_greedy)
            self.assertEqual(batch.sampling_info.top_ks.tolist(), [1, 1])
            if batch.forward_mode.is_extend():
                self.assertEqual(batch.input_ids.tolist(), [1, 2, 3, 4, 5, 6])
                return GenerationBatchResult(
                    next_token_ids=first.bonus_tokens,
                    next_draft_input=first,
                    new_seq_lens=batch.seq_lens,
                )
            self.assertTrue(batch.forward_mode.is_decode())
            self.assertIsNone(batch.input_ids)
            if batch.spec_info is first:
                tokens, accepted = [9, 10, 11, -1, 12, -1, -1, -1], [3, 1]
            else:
                self.assertIs(batch.spec_info, second)
                self.assertEqual(batch.seq_lens_cpu.tolist(), [6, 4])
                self.assertEqual(batch.seq_lens_sum, 10)
                tokens, accepted = [13, -1, -1, -1, 14, 15, -1, -1], [1, 2]
            # Draft extend repurposes these fields during the forward.
            batch.forward_mode = ForwardMode.DRAFT_EXTEND_V2
            batch.input_ids = torch.tensor(tokens)
            return GenerationBatchResult(
                next_token_ids=batch.input_ids,
                accept_lens=torch.tensor(accepted),
                speculative_num_draft_tokens=4,
                new_seq_lens=batch.seq_lens + torch.tensor(accepted),
                next_draft_input=second,
            )

        runner.draft_worker.forward_batch_generation.side_effect = forward
        tokens, _, batch = runner.extend(reqs)
        self.assertEqual(tokens.tolist(), [7, 8])
        for expected in ([11, 12], [13, 15]):
            # A launch must refresh sampling rows from the pool, even if the
            # previous step's scratch values have been consumed.
            batch.sampling_info.top_ks = None
            tokens, _ = runner.decode(tokens, batch)
            self.assertEqual(tokens.tolist(), expected)
            self.assertTrue(batch.forward_mode.is_decode())
            self.assertIsNone(batch.input_ids)
        self.assertEqual(batch.seq_lens.tolist(), [7, 6])
        self.assertEqual([r.kv.kv_committed_len for r in reqs], [7, 6])
        self.assertEqual(
            [list(r.output_ids) for r in reqs], [[7, 9, 10, 11, 13], [8, 12, 14, 15]]
        )

    def test_spec_correctness_prints_all_accepted_tokens(self):
        """Discard prefix predictions and print the entire run up to output_len."""
        runner = self._spec_runner()
        decoded = []
        tokenizer = SimpleNamespace(encode=lambda _: [1, 2, 3], decode=decoded.append)
        prompts = ["prompt"]
        prefills = []

        def forward(batch):
            if batch.forward_mode.is_extend():
                ids = batch.input_ids.tolist()
                prefills.append(ids)
                token = torch.tensor([4 if len(ids) == 3 else 63])
                return GenerationBatchResult(
                    next_token_ids=token,
                    next_draft_input=EagleDraftInput(bonus_tokens=token),
                )
            return GenerationBatchResult(
                next_token_ids=torch.tensor([5, 6, 7, 8]),
                speculative_num_draft_tokens=4,
                accept_lens=torch.tensor([4]),
                new_seq_lens=batch.seq_lens + 4,
            )

        runner.draft_worker.forward_batch_generation.side_effect = forward
        with (
            patch.object(
                model_batch,
                "_load_rank_model",
                return_value=(runner, tokenizer, Mock()),
            ),
            patch.object(model_batch, "_read_prompts_from_file", return_value=prompts),
        ):
            for cut_len in (0, 1):
                runner.clear()
                args = model_batch.ModelBatchArgs(
                    batch_size=(1,), cut_len=cut_len, output_len=(4,)
                )
                model_batch.correctness_test(None, None, args, 0, 0)
        self.assertEqual(prefills, [[1, 2, 3], [1], [1, 2, 3]])
        self.assertEqual(decoded, [[1, 2, 3, 4, 5, 6, 7]] * 2)

    def test_materializes_staged_ids_after_mlp_sync(self):
        model = self._cpu_model()
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            1, 2, custom_inputs=[[11, 12]]
        )

        def check_sync(prepared, _):
            self.assertEqual(prepared.prefill_input_ids_cpu.tolist(), [11, 12])
            self.assertIsNone(prepared.input_ids)

        with patch.object(
            model_batch, "_maybe_prepare_mlp_sync_batch", side_effect=check_sync
        ) as sync:
            batch = model_batch._prepare_prefill_batch(
                reqs, model, model_batch.SpeculativeAlgorithm.NONE
            )
        sync.assert_called_once()
        self.assertEqual(batch.input_ids.tolist(), [11, 12])
        self.assertIsNone(batch.prefill_input_ids_cpu)
        self.assertTrue(batch.sampling_info.facts.all_greedy)

    def test_preserves_existing_input_ids(self):
        model = self._cpu_model()
        reqs = model_batch.prepare_synthetic_inputs_for_latency_test(
            1, 2, custom_inputs=[[31, 32]]
        )
        ids = torch.tensor([21, 22])

        def materialize(prepared, _):
            prepared.input_ids = ids

        with patch.object(model_batch, "_maybe_prepare_mlp_sync_batch", materialize):
            batch = model_batch._prepare_prefill_batch(
                reqs, model, model_batch.SpeculativeAlgorithm.NONE
            )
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

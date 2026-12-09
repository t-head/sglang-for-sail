import unittest
from contextlib import nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

from sglang.srt.layers import dp_attention
from sglang.srt.model_executor.runner import base_cuda_graph_runner as graph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSailDSparkCaptureBuckets(CustomTestCase):
    def test_empty_sail_buckets_initialize_the_eager_draft(self):
        from sglang.srt.speculative.dspark_components import dspark_worker_v2 as dspark

        runner = NS(
            model_context=nullcontext,
            decode_num_tokens_per_req=lambda: 7,
            decode_graph_gather_requirements=lambda: (False, False),
            capture_tail_hooks=[],
        )
        worker = NS(
            _hosts_draft=True,
            _decode_graph_allowed=True,
            _tp_sync=NS(available_memory_gb=lambda *args, **kwargs: 10),
            device="cuda",
            gpu_id=0,
            _draft_graph_group=None,
            _draft_context=nullcontext,
            draft_model_runner=runner,
            _draft_worker=NS(init_cuda_graphs=Mock()),
            _deferred_draft_kv=None,
            _draft_sampler=None,
            _proposer=NS(attach_draft_sampler=Mock()),
        )
        with (
            patch.object(dspark, "draft_pp_context", nullcontext),
            patch.object(dspark, "get_platform", return_value=NS(is_sail=True)),
            patch.object(
                dspark, "get_flags", return_value=NS(dp=NS(scoped_gather_slot=0))
            ),
            patch.object(graph, "get_batch_sizes_to_capture", return_value=([], [])),
        ):
            dspark.DSparkWorkerV2.init_cuda_graphs(worker)
        worker._draft_worker.init_cuda_graphs.assert_called_once_with(
            capture_decode_cuda_graph=False
        )
        self.assertEqual(runner.capture_tail_hooks, [])
        worker._proposer.attach_draft_sampler.assert_not_called()

    def test_dp_local_draft_buckets_align_to_narrowed_attention_tp(self):
        buckets = [1, 2, 4, 8, 16]
        runner = NS(
            is_draft_worker=True,
            spec_algorithm=NS(is_dspark=lambda: True),
            req_to_token_pool=NS(size=16),
            server_args=None,
        )
        config = NS(
            graph=NS(
                cuda_graph_config=NS(decode=NS(bs=buckets)), torch_compile_max_bs=8
            ),
            overlap=NS(enable_two_batch_overlap=False),
        )
        parallel = NS(attn_dp_size=1, attn_tp_size=8, attn_cp_size=1)
        flags = NS(dp=NS(scoped_gather_slot=0), capture=NS(enable_torch_compile=True))
        with (
            patch.object(graph, "get_exec", return_value=config),
            patch.object(graph, "get_flags", return_value=flags),
            patch.object(graph, "get_parallel", return_value=parallel),
            patch.object(
                graph, "get_platform", return_value=NS(is_sail=True)
            ) as platform,
            patch.object(graph.DllmConfig, "from_server_args", return_value=None),
            patch.object(graph, "can_defer_cp_decode_attn_tp", return_value=False),
            patch.object(dp_attention, "get_exec", return_value=config),
            patch.object(dp_attention, "get_parallel", return_value=parallel),
        ):

            def capture(width=7):
                return graph.get_batch_sizes_to_capture(
                    runner, width, gathered_buffer_required=False
                )

            self.assertEqual(capture(), ([8, 16], [8]))
            self.assertEqual(capture(8)[0], buckets)
            config.graph.cuda_graph_config.decode.bs = [1, 2, 4]
            self.assertEqual(capture(), ([], []))
            config.overlap.enable_two_batch_overlap = True
            self.assertEqual(capture(8), ([], []))
            config.overlap.enable_two_batch_overlap = False
            config.graph.cuda_graph_config.decode.bs = buckets
            runner.is_draft_worker = False
            self.assertEqual(capture()[0], buckets)
            runner.is_draft_worker = True
            runner.spec_algorithm.is_dspark = lambda: False
            self.assertEqual(capture()[0], buckets)
            runner.spec_algorithm.is_dspark = lambda: True
            flags.dp.scoped_gather_slot = None
            self.assertEqual(capture()[0], buckets)
            flags.dp.scoped_gather_slot = 0
            platform.return_value.is_sail = False
            self.assertEqual(capture()[0], buckets)


if __name__ == "__main__":
    unittest.main()

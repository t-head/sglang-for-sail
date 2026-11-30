"""Prompt limits must reject or truncate before requests enter the queue."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_override,
    enter_scope,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.model_config import ModelImpl  # noqa: E402
from sglang.srt.disaggregation.utils import DisaggregationMode  # noqa: E402
from sglang.srt.managers import scheduler as scheduler_module  # noqa: E402
from sglang.srt.managers import tp_worker  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.utils import validate_input_length  # noqa: E402
from sglang.srt.mem_cache.allocator.paged import (  # noqa: E402
    PagedTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.allocator.swa import (  # noqa: E402
    SWATokenToKVPoolAllocator,
)
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestPrefillRequestAdmission(CustomTestCase):
    def setUp(self):
        enter_override(
            self, get_context().override_server_args(speculative_algorithm=None)
        )
        enter_scope(self, get_parallel().override(tp_rank=0, pp_rank=0))

    def scheduler(self):
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.session_controller = {}
        scheduler.enable_session_radix_cache = False
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.model_config = SimpleNamespace(hf_eos_token_id=None, vocab_size=128)
        scheduler.metrics_reporter = SimpleNamespace(enable_metrics=False)
        scheduler.kv_events_publisher = SimpleNamespace(enable_kv_cache_events=False)
        scheduler.tokenizer = None
        scheduler.dllm_config = None
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.tree_cache = SimpleNamespace(cache_controller=None)
        scheduler.grammar_manager = SimpleNamespace(
            process_req_with_grammar=Mock(return_value=False)
        )
        scheduler._maybe_namespace_elastic_radix_cache = Mock()
        scheduler.validate_dllm_request = Mock(return_value=None)
        scheduler.max_req_input_len = 7681
        scheduler.max_req_len = 8191
        scheduler.max_total_num_tokens = 8192
        scheduler.max_new_tokens_limit = None
        scheduler.page_size = 256
        scheduler.kv_shard_widening = 1
        scheduler.sliding_window_size = None
        scheduler.chunked_prefill_size = None
        allocator = object.__new__(PagedTokenToKVPoolAllocator)
        allocator.page_size = 256
        scheduler.token_to_kv_pool_allocator = allocator
        scheduler.queued = []
        scheduler._add_request_to_queue = scheduler.queued.append
        scheduler.budget_input_lengths = []

        def initialize(req):
            scheduler.budget_input_lengths.append(len(req.origin_input_ids))
            Scheduler.init_req_max_new_tokens(scheduler, req)

        scheduler.init_req_max_new_tokens = initialize
        return scheduler

    def request(self, length, *, embedding=False, token_type_ids=None):
        fields = dict(
            rid="admission-test",
            input_text=None,
            input_ids=array("q", [1]) * length,
            mm_inputs=None,
            token_type_ids=token_type_ids,
            sampling_params=SamplingParams(max_new_tokens=1),
        )
        if embedding:
            return TokenizedEmbeddingReqInput(**fields)
        return TokenizedGenerateReqInput(
            **fields,
            input_embeds=None,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            bootstrap_port=1,
        )

    def dispatch(
        self, scheduler, request, *, truncate=False, embedding=False, queued=True
    ):
        with (
            patch.object(
                scheduler_module,
                "get_serving",
                return_value=SimpleNamespace(
                    allow_auto_truncate=truncate, weight_version="default"
                ),
            ),
            patch.object(
                scheduler_module,
                "get_device",
                return_value=SimpleNamespace(mlx_enable_sampling=False),
            ),
        ):
            handler = (
                scheduler.handle_embedding_request
                if embedding
                else scheduler.handle_generate_request
            )
            handler(request)
        if not queued:
            self.assertFalse(scheduler.queued)
            return
        self.assertEqual(len(scheduler.queued), 1)
        return scheduler.queued[0]

    def test_generation_truncates_before_allocator_budget(self):
        for length in (7681, 7936, 8185):
            with self.subTest(length=length):
                scheduler = self.scheduler()
                req = self.dispatch(scheduler, self.request(length), truncate=True)
                self.assertIsNone(req.to_finish)
                self.assertEqual(len(req.origin_input_ids), 7680)
                self.assertEqual(scheduler.budget_input_lengths, [7680])
                self.assertEqual(req.sampling_params.max_new_tokens, 1)

    def test_generation_rejects_oversized_prompt_without_truncation(self):
        scheduler = self.scheduler()
        req = self.dispatch(scheduler, self.request(7936))
        self.assertIsInstance(req.to_finish, FINISH_ABORT)
        self.assertIn("Input length", req.to_finish.message)
        self.assertEqual(scheduler.budget_input_lengths, [1])

    def test_embedding_rejects_oversized_prompt_instead_of_queueing_work(self):
        for field in ("token_indices_to_pool", "multi_item_delimiter_indices"):
            with self.subTest(field=field):
                scheduler = self.scheduler()
                scheduler.send_abort_output = Mock()
                request = self.request(7681, embedding=True, token_type_ids=[0] * 7681)
                setattr(request, field, [7680])
                self.dispatch(scheduler, request, embedding=True, queued=False)
                scheduler.send_abort_output.assert_called_once()
                response, req = scheduler.send_abort_output.call_args.args
                self.assertEqual(response.rid, request.rid)
                self.assertEqual(response.finished_reason["status_code"], 400)
                self.assertIn("Input length", response.finished_reason["message"])
                self.assertIsInstance(req.to_finish, FINISH_ABORT)
                valid = self.dispatch(
                    scheduler, self.request(2, embedding=True), embedding=True
                )
                self.assertIsNone(valid.to_finish)

    def test_embedding_auto_truncates_strictly_below_limit(self):
        scheduler = self.scheduler()
        req = self.dispatch(
            scheduler,
            self.request(7936, embedding=True),
            truncate=True,
            embedding=True,
        )
        self.assertIsNone(req.to_finish)
        self.assertEqual(len(req.origin_input_ids), 7680)

    def test_legal_generation_and_embedding_inputs_are_unchanged(self):
        for embedding in (False, True):
            with self.subTest(embedding=embedding):
                scheduler = self.scheduler()
                request = self.request(7680, embedding=embedding)
                req = self.dispatch(scheduler, request, embedding=embedding)
                self.assertIsNone(req.to_finish)
                self.assertEqual(req.origin_input_ids, request.input_ids)
                if not embedding:
                    self.assertEqual(scheduler.budget_input_lengths, [7680])

    def swa_scheduler(self, *, full=8192, swa=4096, window=128):
        scheduler = self.scheduler()
        scheduler.max_req_input_len = 7681
        scheduler.sliding_window_size = window
        scheduler.chunked_prefill_size = None
        allocator = object.__new__(SWATokenToKVPoolAllocator)
        allocator.page_size = 256
        allocator._swa_req_ring = False
        allocator._size_full = full
        allocator._size_swa = swa
        allocator.full_attn_allocator = SimpleNamespace(available_size=lambda: full)
        allocator.swa_attn_allocator = SimpleNamespace(available_size=lambda: swa)
        scheduler.token_to_kv_pool_allocator = allocator
        return scheduler

    def test_swa_prefix_reuse_prompt_is_not_rejected_or_truncated(self):
        # FULL/SWA 8,192/4,096, page 256, window 128, chunking off: the cold SWA
        # bound is 3,585 exclusive, but a 3,585-token prompt whose 3,584-token
        # prefix is cached only prefills one token, so queue admission must keep
        # it whole and let the prefix-aware budget decide.
        scheduler = self.swa_scheduler()
        req = self.dispatch(scheduler, self.request(3585))
        self.assertIsNone(req.to_finish)
        self.assertEqual(len(req.origin_input_ids), 3585)
        self.assertEqual(req.sampling_params.max_new_tokens, 1)
        self.assertEqual(scheduler.budget_input_lengths, [3585])

    def test_embedding_truncation_keeps_segment_ids_aligned(self):
        # BERT cross-encoder pair: L tokens with L segment IDs under an L-token
        # limit. Truncation must shorten both, or BertEmbeddings adds tensors
        # with different row counts.
        scheduler = self.scheduler()
        scheduler.max_req_input_len = 64
        request = self.request(64, embedding=True, token_type_ids=[0] * 32 + [1] * 32)
        req = self.dispatch(scheduler, request, truncate=True, embedding=True)
        self.assertIsNone(req.to_finish)
        self.assertEqual(len(req.origin_input_ids), 63)
        self.assertEqual(list(req.token_type_ids), [0] * 32 + [1] * 31)

    def test_truncation_rejects_empty_admission_domain(self):
        for limit in (0, 1):
            with self.subTest(limit=limit):
                req = SimpleNamespace(origin_input_ids=array("q", [1, 2]))
                self.assertIsNotNone(validate_input_length(req, limit, True))
                self.assertEqual(list(req.origin_input_ids), [1, 2])

    def test_scoring_positions_are_not_truncated(self):
        for field in ("token_indices_to_pool", "multi_item_delimiter_indices"):
            for embedding in (False, True):
                with self.subTest(field=field, embedding=embedding):
                    scheduler = self.scheduler()
                    scheduler.max_req_input_len = 64
                    scheduler.send_abort_output = Mock()
                    scheduler.retire_unadmitted_request = Mock()
                    request = self.request(64, embedding=embedding)
                    setattr(request, field, [63])
                    self.dispatch(
                        scheduler,
                        request,
                        truncate=True,
                        embedding=embedding,
                        queued=False,
                    )
                    if embedding:
                        reason = scheduler.send_abort_output.call_args.args[
                            0
                        ].finished_reason
                    else:
                        reason = scheduler.retire_unadmitted_request.call_args.args[
                            0
                        ].to_finish.to_json()
                    self.assertEqual(reason["status_code"], 400)
                    self.assertIn("position-dependent", reason["message"])
                    self.assertEqual(len(request.input_ids), 64)

    def test_truncation_detaches_prompt_history_and_carried_fill(self):
        for alias in (True, False):
            with self.subTest(alias=alias):
                prompt = array("q", range(64))
                history = prompt if alias else array("q", range(100, 164))
                carry = prompt[:]
                req = SimpleNamespace(
                    origin_input_ids=prompt,
                    origin_input_ids_unpadded=history,
                    full_untruncated_fill_ids=carry,
                    token_type_ids=[0] * 64,
                    token_indices_to_pool=None,
                    multi_item_delimiter_indices=None,
                )
                self.assertIsNone(validate_input_length(req, 64, True))
                self.assertEqual(req.origin_input_ids, prompt[:63])
                self.assertEqual(req.origin_input_ids_unpadded, history[:63])
                self.assertEqual(
                    req.origin_input_ids is req.origin_input_ids_unpadded, alias
                )
                self.assertEqual(len(req.token_type_ids), 63)
                self.assertFalse(req.full_untruncated_fill_ids)
                self.assertEqual((len(prompt), len(history), len(carry)), (64, 64, 64))
                req.origin_input_ids_unpadded = history
                self.assertIn("padded prompt", validate_input_length(req, 63, True))
                self.assertEqual(len(req.origin_input_ids), 63)

    def test_scheduler_uses_same_effective_chunk_limit_as_publisher(self):
        for configured in (None, 0, -1, 2048):
            for multimodal in (False, True):
                with self.subTest(configured=configured, multimodal=multimodal):
                    scheduler = Scheduler.__new__(Scheduler)
                    scheduler.model_config = SimpleNamespace(is_multimodal=multimodal)
                    schedule = SimpleNamespace(
                        chunked_prefill_size=configured,
                        prefill_decode_interval=0,
                        prefill_decode_interval_min_bs=1,
                        enable_mixed_chunk=True,
                    )
                    with (
                        patch.object(
                            scheduler_module, "get_schedule", return_value=schedule
                        ),
                        patch.object(
                            tp_worker,
                            "get_resolved_model_impl",
                            return_value=ModelImpl.TRANSFORMERS,
                        ),
                        patch.object(
                            scheduler_module,
                            "get_resolved_model_impl",
                            return_value=ModelImpl.TRANSFORMERS,
                        ),
                    ):
                        expected = tp_worker.get_effective_chunked_prefill_size(
                            configured, scheduler.model_config
                        )
                        scheduler.init_chunked_prefill()
                    self.assertEqual(scheduler.chunked_prefill_size, expected)
                    self.assertEqual(scheduler.is_mixed_chunk, expected is not None)
                    self.assertIsNone(scheduler.chunked_req)


if __name__ == "__main__":
    unittest.main()

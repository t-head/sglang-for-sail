import asyncio
import pickle
import unittest
from array import array
from types import SimpleNamespace

import numpy as np

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    RequestOutputStats,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.packed_output_logprobs import PackedTopLogprobHistory
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.output_streamer import (
    OutputSink,
    _GenerationStreamAccumulator,
)
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_REQUEST_STATS = RequestOutputStats(
    prompt_tokens=0,
    cached_tokens=0,
    cached_tokens_details=None,
    retraction_count=0,
    image_tokens=0,
    audio_tokens=0,
    video_tokens=0,
    time_stats=None,
)


class _FakeReq(FakeReq):
    def __init__(self, *, is_retracted: bool, max_new_tokens: int):
        self.rid = "req"
        self.http_worker_ipc = None
        self.finished_reason = None
        self.finished_output = False
        self.finished_len = None
        self.stream = False
        self.sampling_params = SimpleNamespace(
            max_new_tokens=max_new_tokens,
            stream_interval=None,
            skip_special_tokens=True,
            spaces_between_special_tokens=True,
            no_stop_trim=False,
        )
        self.output_ids = []
        self.output_ids_through_stop = []
        self.send_token_offset = 0
        self.send_output_token_logprobs_offset = 0
        self.detokenize_header_sent = False
        self.origin_input_ids = []
        self.origin_input_ids_unpadded = array("q")
        self.reasoning_tokens = 0
        self.cached_tokens = 0
        self.retraction_count = 0
        self.request_stats_retraction_count = None
        self.time_stats = SimpleNamespace(
            prefill_finished_time=0.0, enable_metrics=False
        )
        self.weight_version_events = []
        self.prefill_weight_versions = None
        self.mm_image_tokens = 0
        self.mm_audio_tokens = 0
        self.mm_video_tokens = 0
        self.multimodal_inputs = None
        self.customized_info = None
        self.is_retracted = is_retracted
        self.beam_group = None

        self.return_logprob = True
        self.input_logprob_sent = True
        self.logprob = SimpleNamespace(
            output_token_logprobs_val=[-0.5],
            output_token_logprobs_idx=[42],
            output_top_logprobs_val=[[(-0.5, 42)]],
            output_top_logprobs_idx=[[42]],
            packed_output_top_logprobs=None,
            output_token_ids_logprobs_val=[[-0.5]],
            output_token_ids_logprobs_idx=[[42]],
        )

    def finished(self):
        return False

    take_request_stats_due = Req.take_request_stats_due
    take_detokenize_header_due = Req.take_detokenize_header_due

    def get_mm_token_counts(self):
        return self.mm_image_tokens, self.mm_audio_tokens, self.mm_video_tokens


def _make_accumulator(
    *, output_sink: OutputSink = OutputSink.DETOKENIZER
) -> _GenerationStreamAccumulator:
    return _GenerationStreamAccumulator(
        return_logprob=True,
        return_hidden_states=False,
        return_routed_experts=False,
        return_indexer_topk=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        disaggregation_mode=DisaggregationMode.NULL,
        default_stream_interval=1,
        default_force_stream_interval=1,
        build_request_stats=lambda req: _REQUEST_STATS,
        output_sink=output_sink,
        is_request_level_customized_info_key=lambda key: False,
        current_weight_version="test",
    )


class TestOutputStreamerLogprobs(unittest.TestCase):
    def test_packed_top5_preserves_stream_and_full_output(self):
        class OutputSide:
            convert_logprob_style = TokenizerManager.convert_logprob_style
            add_logprob_to_meta_info = TokenizerManager.add_logprob_to_meta_info
            detokenize_logprob_tokens = TokenizerManager.detokenize_logprob_tokens
            detokenize_top_logprobs_tokens = (
                TokenizerManager.detokenize_top_logprobs_tokens
            )

        tokens = [42, 43, 44, 45, 46]
        scores = -np.arange(1, 21, dtype=np.float32).reshape(4, 5) / 8
        ids = np.arange(101, 121, dtype=np.int32).reshape(4, 5)
        # Input width is 6 (another request asked for more). Narrow to 5;
        # the last Verify token is past the stop and must not be emitted.
        words = np.full((4, 13), -123, dtype=np.int32)
        words[:, 1:6] = scores.view(np.int32)
        words[:, 7:12] = ids

        def run(packed, stream, roundtrip):
            req = _FakeReq(is_retracted=False, max_new_tokens=4)
            req.stream = stream
            req.check_match_stop_str_prefix = lambda: False
            req.logprob.output_token_logprobs_idx = tokens
            req.logprob.output_token_logprobs_val = [-0.25] * len(tokens)
            req.logprob.output_top_logprobs_val = [[-0.25] * 5] + (
                [None] * 4 if packed else scores.tolist()
            )
            req.logprob.output_top_logprobs_idx = [[10] * 5] + (
                [None] * 4 if packed else ids.tolist()
            )
            if packed:
                history = PackedTopLogprobHistory(5)
                history.append(1, words[:2], source_width=6)
                history.append(3, words[2:], source_width=6)
                req.logprob.packed_output_top_logprobs = history
            obj = GenerateReqInput(
                text="hello", return_logprob=True, top_logprobs_num=5, stream=stream
            )
            obj.normalize_batch_and_arguments()
            state = ReqState(
                out_list=[],
                finished=False,
                event=asyncio.Event(),
                obj=obj,
                time_stats=APIServerReqTimeStats(),
            )
            increments = []
            for end in (3, 4) if stream else (4,):
                req.output_ids = tokens[:end] if end < 4 else tokens
                req.output_ids_through_stop = tokens[:end]
                if end == 4:
                    req.finished = lambda: True
                    req.finished_reason = SimpleNamespace(
                        to_json=lambda: {"type": "stop"}
                    )
                acc = _make_accumulator()
                acc.accept(req=req)
                recv = acc.to_payload(dp_rank=0, is_idle_batch=False)
                self.assertEqual(recv.output_top_logprobs_packed is not None, packed)
                recv = roundtrip(recv)
                meta = {}
                OutputSide().convert_logprob_style(
                    meta, state, 5, None, False, recv, 0, end == 4
                )
                increments.append(list(meta["output_top_logprobs"]))
            return increments

        for roundtrip in (
            lambda payload: msgpack_decode(msgpack_encode(payload)),
            lambda payload: pickle.loads(pickle.dumps(payload)),
        ):
            full = run(False, False, roundtrip)
            streamed = run(False, True, roundtrip)
            self.assertEqual(streamed[-1], full[-1])
            self.assertEqual(run(True, False, roundtrip), full)
            self.assertEqual(run(True, True, roundtrip), streamed)
            self.assertEqual(len(full[-1]), 4)

    def test_retracted_empty_output_does_not_advance_logprob_offset(self):
        req = _FakeReq(is_retracted=True, max_new_tokens=16)
        accumulator = _make_accumulator()

        accumulator.accept(req=req)

        self.assertEqual(req.send_token_offset, 0)
        self.assertEqual(req.send_output_token_logprobs_offset, 0)
        self.assertEqual(accumulator.output_token_logprobs_val, [[]])

    def test_rust_server_mode_reports_cached_tokens_per_request(self):
        """The Rust frontend rejects a batch whose cached_tokens column is shorter than rids."""
        req = _FakeReq(is_retracted=False, max_new_tokens=16)
        req.cached_tokens = 7
        accumulator = _make_accumulator(output_sink=OutputSink.RUST)

        accumulator.accept(req=req)

        self.assertEqual(accumulator.rids, ["req"])
        self.assertEqual(accumulator.cached_tokens, [7])


class TestOutputStreamerReasoningUsage(unittest.TestCase):
    def test_reasoning_usage_matches_retained_prefix(self):
        # 99 closes reasoning; tokens after it are ordinary content.
        cases = (
            ([10, 11, 12, 13], 2, 2),  # Stop inside reasoning.
            ([10, 99, 20, 21], 1, 1),  # Stop before the reasoning end tag.
            ([10, 99, 20, 21], 2, 2),  # Stop at the end tag.
            ([10, 99, 20, 21], 3, 2),  # Stop inside content.
            ([10, 99, 20, 21], 4, 2),  # No discarded tokens.
        )
        for tokens, retained, expected in cases:
            for stream in (False, True):
                for rust in (False, True):
                    with self.subTest(
                        tokens=tokens, retained=retained, stream=stream, rust=rust
                    ):
                        req = _FakeReq(is_retracted=False, max_new_tokens=16)
                        req.output_ids = tokens
                        req._is_reasoning_over = False
                        req._think_end_matcher = None
                        req._think_end_match_len = 0
                        Req.update_reasoning_tokens(req, tokens, [99])
                        original_count = req.reasoning_tokens
                        req.finished_len = retained
                        req.output_ids_through_stop = Req.output_ids_through_stop.fget(
                            req
                        )
                        req.finished = lambda: True
                        req.finished_reason = SimpleNamespace(
                            to_json=lambda: {"type": "stop"}
                        )
                        req.stream = stream
                        # Streaming usage is cumulative, even after a prior emission.
                        req.send_token_offset = 1 if stream else 0
                        accumulator = _make_accumulator(
                            output_sink=(
                                OutputSink.RUST if rust else OutputSink.DETOKENIZER
                            )
                        )
                        accumulator.accept(req=req)
                        self.assertEqual(accumulator.reasoning_tokens, [expected])
                        self.assertEqual(req.reasoning_tokens, original_count)
                        self.assertEqual(
                            accumulator.output_ids_flat,
                            array("q", tokens[1 if stream else 0 : retained]),
                        )
                        if not rust:
                            self.assertEqual(accumulator.completion_tokens, [retained])


if __name__ == "__main__":
    unittest.main()

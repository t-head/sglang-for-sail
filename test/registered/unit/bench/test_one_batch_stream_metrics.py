"""Batch-local speculative decoding metrics for one_batch_server."""

import unittest

from sglang.benchmark.stream_metrics import BatchStreamRecorder
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestOneBatchStreamMetrics(CustomTestCase):
    @staticmethod
    def finish(recorder, index, tokens, **counts):
        recorder.record_chunk(
            index=index,
            completion_tokens=tokens,
            finish_type="length",
            now=2.0,
            meta_info=counts,
        )

    def test_aggregate_terminal_counts_across_requests(self):
        recorder = BatchStreamRecorder(batch_size=2)
        counts = dict(
            spec_verify_ct=2, spec_num_correct_drafts=3, spec_num_proposed_drafts=4
        )
        recorder.record_chunk(
            index=0, completion_tokens=1, finish_type=None, now=1.0, meta_info=counts
        )
        self.finish(recorder, 0, 6, **counts)
        self.finish(
            recorder,
            1,
            6,
            spec_verify_ct=5,
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=10,
        )
        self.assertEqual(recorder.speculative_acceptance(), (12 / 7, 3 / 14))

    def test_no_accepted_drafts_is_a_valid_rate(self):
        recorder = BatchStreamRecorder(batch_size=1)
        self.finish(
            recorder,
            0,
            6,
            spec_verify_ct=5,
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=10,
        )
        self.assertEqual(recorder.speculative_acceptance(), (6 / 5, 0.0))

    def test_duplicate_finish_cannot_mask_missing_counts(self):
        recorder = BatchStreamRecorder(batch_size=2)
        counts = dict(
            spec_verify_ct=2, spec_num_correct_drafts=3, spec_num_proposed_drafts=4
        )
        self.finish(recorder, 0, 6, **counts)
        self.finish(recorder, 0, 6, **counts)
        self.finish(recorder, 1, 6)
        self.assertIsNone(recorder.speculative_acceptance())


if __name__ == "__main__":
    unittest.main()

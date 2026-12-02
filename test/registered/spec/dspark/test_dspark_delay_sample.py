import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

from sglang.srt.managers.scheduler_components.dspark_delay_sample import (
    before_dspark_accept,
    process_previous_dspark_result,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _req():
    return SimpleNamespace(
        sampling_params=SimpleNamespace(
            ignore_eos=True, stop_strs=[], stop_regex_strs=[], max_new_tokens=32
        ),
        grammar=None,
        beam_group=None,
        return_sampling_mask=False,
        multimodal_inputs=None,
        session=None,
        to_finish=None,
        discard_output_reason=None,
        is_retracted=False,
        finished=lambda: False,
        output_ids=[1],
        vocab_size=100,
    )


def _result():
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
        is_extend_in_batch=False,
        reqs=[_req(), _req()],
        return_logprob=False,
        return_hidden_states=False,
        mamba_track_mask_cpu=None,
    )
    result = SimpleNamespace(
        copy_done=Mock(),
        next_token_ids=Mock(**{"tolist.return_value": [1, 2, -1, 4, -1, -1]}),
        accept_lens=Mock(**{"tolist.return_value": [2, 1]}),
        auxiliary_host_output=None,
        routed_experts_output=None,
        indexer_topk_output=None,
        kv_weight_version_record=None,
        speculative_output_stride=None,
        speculative_num_draft_tokens=3,
    )
    return batch, result


class TestDSparkDelaySample(unittest.TestCase):
    def test_processes_previous_after_verify_and_only_once(self):
        batch, result = _result()
        pending = deque([(batch, result)])
        trace = []

        def process(got_batch, got_result):
            self.assertIs(got_batch, batch)
            self.assertIs(got_result, result)
            trace.append("process")

        def drain():
            process_previous_dspark_result(pending, process)

        trace.append("verify")
        before_dspark_accept(
            drain, folded=False, has_grammar=False, has_watermark=False
        )
        drain()
        trace.append("accept")
        self.assertEqual(trace, ["verify", "process", "accept"])
        self.assertFalse(pending)
        result.copy_done.synchronize.assert_called_once_with()

    def test_flag_off_and_unsupported_verify_do_not_drain(self):
        drain = Mock()
        before_dspark_accept(None, folded=False, has_grammar=False, has_watermark=False)
        for gate in ("folded", "has_grammar", "has_watermark"):
            gates = dict(folded=False, has_grammar=False, has_watermark=False)
            gates[gate] = True
            before_dspark_accept(drain, **gates)
        drain.assert_not_called()

    def test_keeps_potentially_terminal_or_unsupported_results_queued(self):
        for reason in ("eos", "stop_regex", "limit", "abort", "bad_token", "mixed"):
            with self.subTest(reason=reason):
                batch, result = _result()
                req = batch.reqs[1]
                if reason == "eos":
                    req.sampling_params.ignore_eos = False
                elif reason == "stop_regex":
                    req.sampling_params.stop_regex_strs = ["stop"]
                elif reason == "limit":
                    req.sampling_params.max_new_tokens = 4
                elif reason == "abort":
                    req.to_finish = object()
                elif reason == "bad_token":
                    result.next_token_ids.tolist.return_value[3] = req.vocab_size
                elif reason == "mixed":
                    batch.is_extend_in_batch = True
                pending = deque([(batch, result)])
                process = Mock()
                process_previous_dspark_result(pending, process)
                self.assertEqual(len(pending), 1)
                process.assert_not_called()


if __name__ == "__main__":
    unittest.main()

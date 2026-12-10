import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


class TestGreedyLogprobDispatch(CustomTestCase):
    def test_unsupported_dispatch_does_not_access_logits(self):
        output = LogitsProcessorOutput(next_token_logits=None)
        batch = NS(top_logprobs_nums=[5], sampling_info=NS(is_all_greedy=True))
        with patch.object(forced, "is_sail", return_value=False):
            self.assertFalse(
                forced.try_write_greedy_spec_logprobs(
                    batch,
                    output,
                    torch.tensor([[0]]),
                    force_topk=1024,
                    pack_output=True,
                )
            )
        self.assertIsNone(output.packed_decode_logprobs)

    def test_default_and_unsupported_modes_keep_the_fallback(self):
        output = LogitsProcessorOutput(next_token_logits=None)
        with (
            patch.object(forced, "is_sail", return_value=True),
            patch.object(forced, "_deepselect_unsorted") as select,
        ):
            for packed, k, greedy, counts, unsorted, fused in (
                (False, 1024, True, [5], True, True),
                (True, 0, True, [5], True, True),
                (True, 1024, False, [5], True, True),
                (True, 1024, True, [3], True, True),
                (True, 1024, True, [], True, True),
                (True, 1024, True, [5], False, True),
                (True, 1024, True, [5], True, False),
            ):
                with (
                    self.subTest(
                        packed=packed,
                        k=k,
                        greedy=greedy,
                        counts=counts,
                        unsorted=unsorted,
                        fused=fused,
                    ),
                    forced.envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.override(unsorted),
                    forced.envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.override(fused),
                ):
                    batch = NS(
                        top_logprobs_nums=counts, sampling_info=NS(is_all_greedy=greedy)
                    )
                    self.assertFalse(
                        forced.try_write_greedy_spec_logprobs(
                            batch,
                            output,
                            torch.tensor([[0]]),
                            force_topk=k,
                            pack_output=packed,
                        )
                    )
            select.assert_not_called()


@unittest.skipUnless(is_sail(), "requires PPU and FP32 DeepSelect")
class TestGreedyForcedLogprobs(CustomTestCase):
    def test_shortlist_normalization_and_graph_replay(self):
        bs, stride, vocab, k = 2, 4, 4096, 1024
        raw = torch.empty(bs * stride, vocab + 32, device="cuda")[:, :vocab]
        tokens = torch.zeros(bs, stride, device="cuda", dtype=torch.int64)
        before_tokens = tokens.clone()
        info = NS(
            is_all_greedy=True,
            temperatures=torch.ones(bs, device="cuda"),
            top_ps=torch.full((bs,), 0.2, device="cuda"),
            top_ks=torch.ones(bs, device="cuda", dtype=torch.int32),
        )
        batch = NS(
            top_logprobs_nums=[0, 5], sampling_info=info, token_ids_logprobs=None
        )
        output = LogitsProcessorOutput(next_token_logits=raw)

        def update(shift):
            raw.copy_(-torch.arange(vocab, device="cuda") * 0.01)
            raw[:, :8] = torch.tensor(
                [0, 0, -1e-6, -5e-6, -1e-5, -2e-5, -3e-5, -4e-5], device="cuda"
            )
            raw[:, shift + 20] = 2e-6
            tokens.fill_(shift + 20)
            tokens[0, 0] = vocab - 1  # selected token outside the fixed shortlist
            before_tokens.copy_(tokens)

        def run():
            return forced.try_write_greedy_spec_logprobs(
                batch, output, tokens, force_topk=1024, pack_output=True
            )

        def check():
            packed = output.packed_decode_logprobs.device_buffer
            selected = packed[:, 0].view(torch.float32)
            values = packed[:, 1:6].contiguous().view(torch.float32)
            ids = packed[:, 6:11].long()
            scores, expected_ids = torch.topk(raw, k, dim=-1)
            lp = ((scores - scores.amax(-1, keepdim=True)) / 1e-5).log_softmax(-1)
            floor = torch.finfo(torch.float32).min
            expected_selected = (
                lp.masked_fill(expected_ids != tokens.view(-1, 1), -torch.inf)
                .amax(-1)
                .clamp_min(floor)
            )
            expected_values = lp.topk(5, dim=-1).values.clamp_min(floor)
            torch.testing.assert_close(
                selected, expected_selected, atol=3e-6, rtol=3e-6
            )
            torch.testing.assert_close(values, expected_values, atol=3e-6, rtol=3e-6)
            # ID ordering for equal scores is deliberately candidate-slot based.
            gathered = (
                lp[:, None, :]
                .expand(-1, 5, -1)
                .masked_fill(expected_ids[:, None, :] != ids[:, :, None], -torch.inf)
                .amax(-1)
            )
            torch.testing.assert_close(values, gathered, atol=3e-6, rtol=3e-6)
            torch.testing.assert_close(tokens, before_tokens, atol=0, rtol=0)
            self.assertEqual(output.packed_decode_logprobs.top_counts, (0, 5))

        with (
            forced.envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.override(True),
            forced.envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.override(True),
        ):
            update(0)
            with patch.object(
                torch.Tensor,
                "log_softmax",
                side_effect=AssertionError("dense logsoftmax"),
            ):
                self.assertTrue(run())
            check()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            for shift in (31, 83):
                update(shift)
                graph.replay()
                check()


if __name__ == "__main__":
    unittest.main()

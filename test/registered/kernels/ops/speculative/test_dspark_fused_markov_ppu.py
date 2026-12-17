import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.dspark import markov_sample as sampling
from sglang.kernels.ops.speculative.dspark.compact_draft import CompactDraftProbs
from sglang.kernels.ops.speculative.dspark.markov_w2_accumulate import (
    markov_w2_accumulate,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestFusedMarkov(CustomTestCase):
    def test_w2_add_rounds_bias_and_preserves_inputs(self):
        torch.manual_seed(7133)
        for rows, vocab, dtype in (
            (3, 1153, torch.bfloat16),
            (8, 129280, torch.bfloat16),
            (16, 129280, torch.bfloat16),
            (32, 129280, torch.bfloat16),
            (32, 129280, torch.float32),
            (64, 129280, torch.bfloat16),
            (64, 129280, torch.float32),
            (128, 129280, torch.bfloat16),
            (256, 129280, torch.bfloat16),
        ):
            with self.subTest(rows=rows, vocab=vocab, dtype=dtype):
                x = torch.randn(rows, 256, device="cuda", dtype=torch.bfloat16) / 16
                w = torch.randn(vocab, 256, device="cuda", dtype=torch.bfloat16) / 16
                base = torch.randn(rows, 3 * vocab, device="cuda", dtype=dtype)[
                    :, :vocab
                ]
                before = base.clone()
                ref = base.float() + torch.nn.functional.linear(x, w).float()
                got = markov_w2_accumulate(base, x, w)
                # BF16 output rounding is preserved; GEMM accumulation order
                # can differ between backends at rounding boundaries.
                torch.testing.assert_close(got, ref, atol=0.002, rtol=0.002)
                torch.testing.assert_close(base, before, atol=0, rtol=0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = markov_w2_accumulate(base, x, w)
                base.normal_()
                x.normal_(std=1 / 16)
                graph.replay()
                ref = base.float() + torch.nn.functional.linear(x, w).float()
                torch.testing.assert_close(replayed, ref, atol=0.02, rtol=0.002)

    def test_compact_sampling_mixed_rows_and_graph(self):
        torch.manual_seed(7139)
        rows, vocab, k = 4, 4096, 1024
        base = torch.randn(rows, vocab, device="cuda")
        bias = torch.randn_like(base) / 8
        # Greedy winner must be the lowest ID, including a TopK cutoff tie.
        base[0].zero_()
        bias[0].zero_()
        temps = torch.tensor([0.0, 0.3, 0.8, 1.0], device="cuda")
        ks = torch.tensor([1, 1024, 37, 1024], dtype=torch.int32, device="cuda")
        ps = torch.tensor([1.0, 0.95, 0.6, 1.0], device="cuda")
        offset = torch.tensor([7], dtype=torch.int64, device="cuda")
        out = CompactDraftProbs.empty(rows, 3, k, "cuda").take(slice(None), 1)
        reference = CompactDraftProbs.empty(rows, 3, k, "cuda").take(slice(None), 1)

        def run(target):
            return sampling.markov_sample_topk(
                base_logits=base,
                bias=bias,
                temperatures=temps,
                top_ks=ks,
                top_ps=ps,
                force_topk=k,
                key=12345,
                offset=offset,
                step=1,
                logits_out=None,
                compact_out=target,
                step_dtype=torch.float32,
            )

        def check(tokens):
            with patch.object(sampling, "_is_sail", False):
                expected = run(reference)
            torch.testing.assert_close(tokens, expected, atol=0, rtol=0)
            torch.testing.assert_close(
                out.token_ids, reference.token_ids, atol=0, rtol=0
            )
            torch.testing.assert_close(out.probs, reference.probs, atol=0, rtol=0)
            self.assertEqual(int(tokens[0]), 0)

        # Hold candidate order constant to isolate fused arithmetic and RNG.
        with patch.object(
            sampling,
            "ppu_deepselect_topk",
            side_effect=lambda scores, k, sorted: torch.topk(scores, k, sorted=sorted),
        ):
            check(run(out))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                tokens = run(out)
            for turn in range(2):
                base[1:].normal_()
                offset.add_(1)
                # The same captured graph must handle changed greedy row owners.
                if turn:
                    temps.copy_(torch.tensor([0.3, 0.0, 1.0, 0.8], device="cuda"))
                    base[0].normal_()
                    base[1].zero_()
                    bias[1].zero_()
                graph.replay()
                with patch.object(sampling, "_is_sail", False):
                    expected = run(reference)
                torch.testing.assert_close(tokens, expected, atol=0, rtol=0)
                torch.testing.assert_close(
                    out.token_ids, reference.token_ids, atol=0, rtol=0
                )
                torch.testing.assert_close(out.probs, reference.probs, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

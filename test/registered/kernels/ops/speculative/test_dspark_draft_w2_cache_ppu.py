"""Validate the optional materialized W2 cache and Compact sampler together."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dspark import draft_markov_w2_cache as w2
from sglang.kernels.ops.speculative.dspark.compact_draft import CompactDraftProbs
from sglang.kernels.ops.speculative.dspark.markov_w2_accumulate import (
    markov_w2_accumulate,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    draft_markov_block,
)
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=25, suite="extra-test-1-gpu-ppu")

DEVICE = torch.device("cuda")
ARTIFACT = Path(w2.__file__).with_name("markov-cache-w2.hgbin")


def _weights():
    # Dyadic values make the BF16 reference independent of accumulation order.
    return (
        torch.randint(-4, 5, (w2.VOCAB, w2.HIDDEN), device=DEVICE)
        .to(torch.bfloat16)
        .mul_(1 / 32)
    )


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDraftW2Cache(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not ARTIFACT.is_file():
            self.skipTest("build the optional markov-cache-w2.hgbin")

    @torch.inference_mode()
    def test_native_graph_retry_hits_and_out_of_range_ids(self):
        torch.manual_seed(82)
        weight = _weights()
        tokens = torch.arange(w2.ROWS, device=DEVICE, dtype=torch.int64)

        def embed(ids):
            return F.embedding(ids, weight)

        cache = w2.MarkovW2Cache(DEVICE, w2.W2Kernel())
        cache.project(tokens, embed, weight)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output, miss = cache.project(tokens, embed, weight)
        cache.reset()
        for ids, expected_misses in (
            (None, w2.ROWS),
            (None, 0),
            ((-1, w2.VOCAB, (1 << 32) + 3), 3),
            ((0, w2.VOCAB - 2, w2.VOCAB - 3), 2),
            (None, 0),
        ):
            if ids is not None:
                tokens[:3].copy_(torch.tensor(ids, device=DEVICE))
            graph.replay()
            valid = (tokens >= 0) & (tokens < w2.VOCAB)
            safe = torch.where(valid, tokens, 0)
            ref = F.linear(embed(safe), weight)
            ref[~valid] = 0
            self.assertEqual(miss.item(), expected_misses)
            torch.testing.assert_close(output, ref, atol=0, rtol=0)

    @torch.inference_mode()
    def test_compact_graph_cache_preserves_tokens_probabilities_and_rng(self):
        torch.manual_seed(82)
        weight, embedding = _weights(), _weights()

        def embed(ids):
            return F.embedding(ids, embedding)

        head = SimpleNamespace(
            init_state=lambda _: None,
            get_prev_embeddings=embed,
            vocab_shard=None,
            step_logits_dtype=lambda _: torch.float32,
            step_bias=lambda ids, **kw: (F.linear(embed(ids), weight), kw["state"]),
            step_corrected_logits=Mock(
                side_effect=lambda ids, logits: markov_w2_accumulate(
                    logits, embed(ids), weight
                )
            ),
        )
        gamma, k = 3, 1024
        base = torch.randn(
            (w2.ROWS, gamma, w2.VOCAB), dtype=torch.bfloat16, device=DEVICE
        )
        tokens = torch.arange(w2.ROWS, device=DEVICE, dtype=torch.int64)
        temperature = torch.full((w2.ROWS,), 0.3, device=DEVICE)
        top_ks = torch.full((w2.ROWS,), k, device=DEVICE, dtype=torch.int32)
        top_ps = torch.full((w2.ROWS,), 0.95, device=DEVICE)
        cache = w2.MarkovW2Cache(DEVICE, w2.W2Kernel())

        def capture(with_cache):
            compact = CompactDraftProbs.empty(w2.ROWS, gamma, k, DEVICE)
            offset = torch.zeros(1, dtype=torch.int64, device=DEVICE)

            def run():
                return draft_markov_block(
                    markov_head=head,
                    base_logits=base,
                    anchor_tokens=tokens,
                    draft_hidden=None,
                    step_temperatures=temperature,
                    noise=DraftNoise(key=37, offset=offset),
                    tp_sync=SimpleNamespace(sync=lambda _, value: value),
                    force_topk=k,
                    top_ks=top_ks,
                    top_ps=top_ps,
                    compact_out=compact,
                    cached_bias=(cache, weight) if with_cache else None,
                )

            run()
            graph = torch.cuda.CUDAGraph()
            head.step_corrected_logits.reset_mock()
            with torch.cuda.graph(graph):
                out, _ = run()
            self.assertEqual(
                head.step_corrected_logits.call_count, 1 if with_cache else 3
            )
            offset.zero_()
            return graph, out, compact, offset

        reference = capture(False)
        candidate = capture(True)
        cache.reset()
        for i in range(4):
            if i == 2:
                tokens.add_(17)
                base.add_(0.25)
            reference[0].replay()
            candidate[0].replay()
            for expected, actual in (
                (reference[1], candidate[1]),
                (reference[2].token_ids, candidate[2].token_ids),
                (reference[2].probs, candidate[2].probs),
                (reference[3], candidate[3]),
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(candidate[3].item(), i + 1)


if __name__ == "__main__":
    unittest.main()

"""Check the B64 Draft W2 fork/join with changing inputs and real sampling."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead
from sglang.srt.speculative.dspark_components.dspark_draft import DraftNoise
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import DsparkDraftSampler
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=25, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(torch.cuda.is_available(), "requires a PPU device")
class TestAnchorW2Overlap(CustomTestCase):
    @torch.inference_mode()
    def test_eager_and_graph_match_with_overlap(self):
        torch.manual_seed(812)
        device = torch.device("cuda")
        batch_size, gamma, vocab, rank = 64, 3, 4096, 256
        head = DSparkV4MarkovHead.__new__(DSparkV4MarkovHead)
        torch.nn.Module.__init__(head)
        head.vocab_size = vocab
        head._is_dsv41 = True
        head._tp_shard = None
        head._opt_markov_w2_bf16 = True
        head.markov_w1 = torch.nn.Embedding(vocab, rank, dtype=torch.bfloat16, device=device)
        head.markov_w2 = torch.nn.Linear(rank, vocab, bias=False, dtype=torch.bfloat16, device=device)
        lm_head = torch.nn.Linear(rank, vocab, bias=False, dtype=torch.bfloat16, device=device)
        lm_head.org_vocab_size = vocab
        model = SimpleNamespace(
            markov_head=head,
            sample_from_anchor=True,
            confidence_head=None,
            lm_head=lm_head,
            compute_base_logits=lambda hidden: (lm_head(hidden), None),
        )
        hidden = torch.randn((batch_size * gamma, rank), dtype=torch.bfloat16, device=device)
        anchor = torch.arange(batch_size, device=device)
        sync = SimpleNamespace(sync=lambda _site, tokens: tokens)

        for greedy in (True, False):
            with self.subTest(greedy=greedy):
                samplers, graphs = [], []
                for enabled in (False, True):
                    with (
                        envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(True),
                        envs.SGLANG_DSPARK_ENABLE_MULTI_STREAM.override(True),
                        envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_ANCHOR_W2_OVERLAP.override(enabled),
                    ):
                        sampler = DsparkDraftSampler(
                            model=model, gamma=gamma, max_bs=batch_size, device=device,
                            noise=DraftNoise(key=812, offset=torch.zeros(1, dtype=torch.int64, device=device)),
                            tp_sync=sync, greedy_draft=greedy,
                        )
                    self.assertEqual(sampler._anchor_w2_stream is not None, enabled)
                    if not greedy:
                        sampler.params.step_temperatures[1::2].fill_(0.3)
                    sampler._markov_block(hidden, None, anchor, batch_size)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        sampler._markov_block(hidden, None, anchor, batch_size)
                    samplers.append(sampler)
                    graphs.append(graph)

                def snapshot(sampler):
                    tensors = (sampler.out, sampler._noise.offset)
                    if not greedy:
                        tensors += (sampler.step_logits,)
                    return tuple(t.clone() for t in tensors)

                for step in range(3):
                    hidden.normal_()
                    anchor.add_(batch_size)
                    samplers[0]._noise.offset.fill_(step)
                    samplers[0]._markov_block(hidden, None, anchor, batch_size)
                    expected = snapshot(samplers[0])
                    samplers[1]._noise.offset.fill_(step)
                    samplers[1]._markov_block(hidden, None, anchor, batch_size)
                    for actual, ref in zip(snapshot(samplers[1]), expected, strict=True):
                        self.assertTrue(torch.equal(actual, ref))
                    for sampler, graph in zip(samplers, graphs, strict=True):
                        sampler._noise.offset.fill_(step)
                        graph.replay()
                        for actual, ref in zip(snapshot(sampler), expected, strict=True):
                            self.assertTrue(torch.equal(actual, ref))


if __name__ == "__main__":
    unittest.main()

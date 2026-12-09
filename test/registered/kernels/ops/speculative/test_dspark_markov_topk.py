import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp
from sglang.kernels.ops.speculative.dspark.markov_sample import markov_sample_topk
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    draft_markov_block,
)
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def _sample(base, bias, temperatures, top_ps, force_topk, logits, offset, top_ks=None):
    if top_ks is None:
        top_ks = torch.full_like(top_ps, base.shape[1], dtype=torch.int32)
    return markov_sample_topk(
        base_logits=base,
        bias=bias,
        temperatures=temperatures,
        top_ks=top_ks,
        top_ps=top_ps,
        force_topk=force_topk,
        key=12345,
        offset=offset,
        step=1,
        logits_out=logits,
    )


class TestMarkovTopK(CustomTestCase):
    def test_verify_sees_tempered_and_truncated_proposal(self):
        base = torch.tensor([[0.4, 0.3, 0.2, 0.1, 99.0]]).log().repeat(4, 1)
        # Markov bias puts token 1 above token 0, without including padded token 4.
        bias = torch.tensor([[0.0, 2.0, 0.0, 0.0]]).log1p().expand(4, -1)
        temps = torch.tensor([1.0, 1.0, 0.5, 1.0])
        top_ps = torch.tensor([0.65, 0.70, 0.70, 1.0])
        logits = torch.empty_like(base)
        tokens = _sample(
            base, bias, temps, top_ps, 2, logits, torch.zeros(1, dtype=torch.long)
        )
        # Keep only token 1 at p=.65 (0.9 / 1.3); at p=.70 include
        # token 0 too, unless the lower temperature moves token 1 past p.
        expected = torch.tensor(
            [
                [0, 1, 0, 0, 0],
                [4 / 13, 9 / 13, 0, 0, 0],
                [0, 1, 0, 0, 0],
                [4 / 13, 9 / 13, 0, 0, 0],
            ]
        )
        probs = SoftmaxTemp.execute(
            logits=logits, temperatures=temps, rows_per_request=1
        )
        torch.testing.assert_close(probs, expected)
        self.assertTrue((probs.gather(1, tokens[:, None]) > 0).all())

    def test_request_top_k_does_not_shrink_the_top_p_denominator(self):
        base = torch.tensor([[0.4, 0.3, 0.2, 0.1]]).log().expand(2, -1)
        logits = torch.empty_like(base)
        _sample(
            base,
            torch.zeros_like(base),
            torch.ones(2),
            torch.tensor([0.55, 1.0]),
            3,
            logits,
            torch.zeros(1, dtype=torch.long),
            top_ks=torch.full((2,), 2, dtype=torch.int32),
        )
        expected = base.clone()
        expected[:, 2:] = -torch.inf
        torch.testing.assert_close(logits, expected)

    def test_greedy_ties_and_top_k_larger_than_vocab(self):
        base = torch.tensor([[3.0, 3.0, 1.0, 100.0]])
        logits = torch.empty_like(base)
        for k in (1, 2, 10):
            tokens = _sample(
                base,
                torch.zeros(1, 3),
                torch.zeros(1),
                torch.ones(1),
                k,
                logits,
                torch.zeros(1, dtype=torch.long),
            )
            self.assertEqual(tokens.tolist(), [0])
            torch.testing.assert_close(
                logits, torch.tensor([[3.0, -torch.inf, -torch.inf, -torch.inf]])
            )

    @unittest.skipUnless(torch.cuda.is_available(), "requires an accelerator")
    def test_graph_replay_uses_new_top_p_and_logits(self):
        rows, width = 64, 129280
        device = "cuda"
        g = torch.Generator(device=device).manual_seed(12)
        base = torch.randn(rows, 2, width + 64, generator=g, device=device).to(
            torch.bfloat16
        )[:, 1]
        bias = torch.zeros(rows, width, dtype=torch.bfloat16, device=device)
        temps = torch.full((rows,), 0.3, device=device)
        top_ks = torch.full((rows,), 1024, dtype=torch.int32, device=device)
        top_ps = torch.full((rows,), 0.95, device=device)
        logits = torch.empty(rows, 2, width + 64, device=device)[:, 1]
        offset = torch.zeros(1, dtype=torch.long, device=device)

        def sample(out):
            return _sample(base, bias, temps, top_ps, 1024, out, offset, top_ks)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            sample(logits)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured_tokens = sample(logits)

        expected_logits = torch.empty_like(logits)
        for p, k in ((0.95, 1024), (0.05, 1024), (1.0, 64), (1.0, 1024)):
            top_ps.fill_(p)
            top_ks.fill_(k)
            bias[:, 17].add_(2)
            offset.add_(1)
            expected_tokens = sample(expected_logits)
            graph.replay()
            torch.testing.assert_close(captured_tokens, expected_tokens)
            torch.testing.assert_close(logits, expected_logits)
            self.assertFalse(logits[:, width:].isfinite().any())
            retained = logits.isfinite().sum(1)
            self.assertTrue((retained <= k).all())
            if p == 1.0:
                self.assertTrue((retained == k).all())

    @unittest.skipUnless(is_sail(), "requires PPU")
    def test_preselected_markov_draft_replays_with_its_own_proposal(self):
        rows, gamma, vocab, k = 64, 3, 129280, 1024
        device = "cuda"
        base = torch.full((rows, gamma, vocab), -8, dtype=torch.bfloat16, device=device)
        base[:, :, :k] = 2
        base[:, :, -1] = 1
        weight = torch.zeros((vocab, 256), dtype=torch.bfloat16, device=device)
        weight[5:7, 0] = 1
        weight[-1, 0] = 6
        latent = torch.zeros((rows, 256), dtype=torch.bfloat16, device=device)
        latent[:, 0] = 1
        markov = SimpleNamespace(
            vocab_shard=None,
            markov_w2=SimpleNamespace(weight=weight),
            get_prev_embeddings=lambda _tokens: latent,
        )
        anchor = torch.zeros(rows, dtype=torch.int64, device=device)
        temp = torch.full((rows,), 0.3, device=device)
        temp[::2] = 0
        top_ks = torch.full((rows,), k, dtype=torch.int32, device=device)
        top_ps = torch.full_like(temp, 0.95)
        offsets = torch.zeros(1, dtype=torch.int64, device=device)
        logits = torch.empty_like(base, dtype=torch.float32)
        eager_logits = torch.empty_like(logits)

        def run(out, offset):
            return draft_markov_block(
                markov_head=markov,
                base_logits=base,
                anchor_tokens=anchor,
                draft_hidden=None,
                step_temperatures=temp,
                noise=DraftNoise(key=199, offset=offset),
                tp_sync=SimpleNamespace(sync=lambda _site, tokens: tokens),
                logits_out=out,
                force_topk=k,
                preselect_topk=True,
                top_ks=top_ks,
                top_ps=top_ps,
            )[0]

        for _ in range(3):
            run(logits, offsets)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = run(logits, offsets)

        for new_base, new_p, new_k, expected_greedy in (
            (1, 0.95, 1024, 5),
            (9, 0.5, 64, vocab - 1),
            (1, 1.0, 128, 5),
        ):
            base[:, :, -1].fill_(new_base)
            top_ps.fill_(new_p)
            top_ks.fill_(new_k)
            control = run(eager_logits, offsets.clone())
            graph.replay()
            self.assertTrue(torch.equal(replay, control))
            self.assertTrue(torch.equal(logits, eager_logits))
            self.assertTrue((replay[::2] == expected_greedy).all())
            self.assertTrue((logits[::2].isfinite().sum(-1) == 1).all())
            self.assertTrue((logits.isfinite().sum(-1) <= new_k).all())
            if new_base == 1:
                # This token would win after dense W2, but is not a base candidate.
                self.assertTrue(logits[:, :, -1].isneginf().all())
            verify_probs = SoftmaxTemp.execute(
                logits=logits.view(rows * gamma, vocab),
                temperatures=torch.full_like(temp, 0.3),
                rows_per_request=gamma,
            ).view_as(logits)
            self.assertTrue((verify_probs.gather(2, replay.unsqueeze(-1)) > 0).all())
            self.assertTrue(torch.equal(verify_probs > 0, logits.isfinite()))


if __name__ == "__main__":
    unittest.main()

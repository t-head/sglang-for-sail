import unittest

import torch

from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp
from sglang.kernels.ops.speculative.dspark.markov_sample import markov_sample_topk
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


if __name__ == "__main__":
    unittest.main()

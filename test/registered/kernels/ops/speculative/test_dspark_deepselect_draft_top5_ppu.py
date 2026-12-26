import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.dspark import markov_sample
from sglang.kernels.ops.speculative.dspark.compact_draft import CompactDraftProbs
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail() and find_spec("deep_select"), "requires PPU DeepSelect")
class TestDSparkSortedDeepSelect(unittest.TestCase):
    def test_unsorted_single_draw_uses_candidate_probabilities(self):
        bs, k = 4096, 1024
        device = "cuda"
        values = torch.full((bs, k), -torch.inf, device=device)
        support = [871, 8, 532]
        probs = torch.tensor([0.1, 0.2, 0.7], device=device)
        values[:, support] = probs.log()
        ids = torch.arange(k, device=device, dtype=torch.int32).repeat(bs, 1)
        temperatures = torch.ones(bs, device=device)
        top_ks = torch.full((bs,), k, device=device, dtype=torch.int32)
        offset = torch.zeros((), device=device, dtype=torch.int64)
        out_ids = torch.empty_like(ids)
        out_probs = torch.empty_like(values)
        tokens = torch.empty(bs, device=device, dtype=torch.int64)
        markov_sample._filter_and_sample_compact[(bs,)](
            values,
            values,
            ids,
            temperatures,
            top_ks,
            temperatures,
            offset,
            out_ids,
            out_probs,
            tokens,
            k,
            k,
            k,
            k,
            k,
            741,
            1,
            k,
            k,
            UNSORTED=True,
            num_warps=4,
        )
        torch.testing.assert_close(out_probs[:, support], probs.expand(bs, 3))
        observed = [(tokens == token).float().mean().item() for token in support]
        self.assertAlmostEqual(sum(observed), 1.0, places=6)
        for count, expected in zip(observed, (0.1, 0.2, 0.7), strict=True):
            self.assertLess(abs(count - expected), 0.025)

    def test_unsorted_compact_draft_graph_replay(self):
        bs, vocab, k = 64, 129280, 1024
        device = "cuda"
        gen = torch.Generator(device=device).manual_seed(418)
        row = torch.randperm(vocab, device=device, generator=gen).float() / vocab
        logits = row.repeat(bs, 1)
        logits[0, :2] = 4  # Greedy resolves the tie by vocabulary ID.
        temperatures = torch.full((bs,), 0.3, device=device)
        temperatures[0] = 0
        top_ks = torch.full((bs,), k, dtype=torch.int32, device=device)
        top_ks[2::3] = 31
        top_ps = torch.full((bs,), 0.95, device=device)
        top_ps[1::3] = 1
        offset = torch.zeros((), dtype=torch.int64, device=device)
        compact = CompactDraftProbs(
            torch.empty((bs, k), device=device, dtype=torch.int32),
            torch.empty((bs, k), device=device),
        )

        def sample():
            return markov_sample.markov_sample_topk(
                base_logits=logits,
                bias=None,
                corrected_logits=logits,
                temperatures=temperatures,
                top_ks=top_ks,
                top_ps=top_ps,
                force_topk=k,
                key=915,
                offset=offset,
                step=1,
                logits_out=None,
                compact_out=compact,
                step_dtype=torch.float32,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5.override(True),
            envs.SGLANG_DSPARK_PPU_UNSORTED_DRAFT_TOPK.override(True),
            patch.object(
                markov_sample,
                "ppu_deepselect_topk",
                wraps=markov_sample.ppu_deepselect_topk,
            ) as select,
        ):
            with torch.cuda.stream(stream):
                sample()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                tokens = sample()
            self.assertEqual(select.call_count, 2)
            self.assertFalse(select.call_args.kwargs["sorted"])

        for replay in (0, 1):
            offset.fill_(replay)
            if replay:
                logits[1:, 17] = 3
                top_ps[1::3] = 0.5
            graph.replay()
            self.assertEqual(int(tokens[0]), 0)
            self.assertEqual(int(compact.token_ids[0, 0]), 0)
            self.assertEqual(float(compact.probs[0, 0]), 1)
            values, ids = logits[1:].topk(k)
            want = markov_sample.filter_markov_topk(
                values, temperatures[1:], top_ks[1:], top_ps[1:]
            )
            want = (want / temperatures[1:, None]).softmax(-1)
            got_ids, order = compact.token_ids[1:].sort(-1)
            torch.testing.assert_close(got_ids, ids.sort(-1).values.int())
            torch.testing.assert_close(
                compact.probs[1:].gather(-1, order),
                want.gather(-1, ids.argsort(-1)),
                rtol=1e-5,
                atol=2e-6,
            )
            self.assertTrue(
                ((compact.token_ids == tokens[:, None]) & (compact.probs > 0))
                .any(dim=1)
                .all()
            )

    def test_draft_graph_replay_with_changed_bias(self):
        bs, vocab = 64, 129280
        order = torch.randperm(
            vocab,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(3225),
        )
        row = order.float().div(vocab)
        base = row.repeat(bs, 1)
        bias = torch.zeros_like(base)
        # A real tie on the greedy row must retain the first vocabulary index.
        base[0, :2] = 4
        temps = torch.full((bs,), 0.3, device="cuda")
        temps[0] = 0
        top_ks = torch.full((bs,), 1024, dtype=torch.int32, device="cuda")
        top_ps = torch.full((bs,), 0.95, device="cuda")
        offset = torch.zeros(1, dtype=torch.int64, device="cuda")
        out = [torch.empty_like(base), torch.empty_like(base)]

        def sample(i):
            return markov_sample.markov_sample_topk(
                base_logits=base,
                bias=bias,
                temperatures=temps,
                top_ks=top_ks,
                top_ps=top_ps,
                force_topk=1024,
                key=915,
                offset=offset,
                step=1,
                logits_out=out[i],
            )

        flag = envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5
        graphs, proposals = [], []
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with patch.object(
            markov_sample,
            "ppu_deepselect_topk",
            wraps=markov_sample.ppu_deepselect_topk,
        ) as select:
            for i in range(2):
                with flag.override(bool(i)):
                    with torch.cuda.stream(stream):
                        sample(i)
                    stream.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        proposals.append(sample(i))
                    graphs.append(graph)
            self.assertEqual(select.call_count, 2)
            self.assertTrue(select.call_args.kwargs["sorted"])

        for i in range(3):
            offset.fill_(i)
            bias[1:, i + 10] += 2
            for graph in graphs:
                graph.replay()
            torch.testing.assert_close(proposals[0], proposals[1], rtol=0, atol=0)
            torch.testing.assert_close(out[0], out[1], rtol=0, atol=0)
            self.assertEqual(int(proposals[1][0]), 0)

    def test_top5_values_order_and_vocab_mapping(self):
        bs, rows, k = 64, 4, 1024
        shape = (bs, rows, k)
        scores = torch.randn(
            shape,
            device="cuda",
            generator=torch.Generator(device="cuda").manual_seed(5103),
        )
        scores[0, 0, 3:] = -torch.inf
        lp = scores.log_softmax(dim=-1)
        ids = torch.randperm(k, device="cuda").add(100_000).expand(shape).contiguous()
        target = forced.ForcedTargetCandidates(ids, lp, lp.exp())
        selected = ids.gather(-1, lp.argmax(dim=-1, keepdim=True)).squeeze(-1)
        batch = SimpleNamespace(top_logprobs_nums=[5] * bs, token_ids_logprobs=None)
        old, new = SimpleNamespace(), SimpleNamespace()
        flag = envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5
        with flag.override(False):
            forced.write_forced_spec_logprobs(target, batch, old, selected)
        with (
            flag.override(True),
            patch.object(
                forced, "ppu_deepselect_topk", wraps=forced.ppu_deepselect_topk
            ) as select,
        ):
            forced.write_forced_spec_logprobs(target, batch, new, selected)
            select.assert_called_once()
            self.assertTrue(select.call_args.kwargs["sorted"])
            batch.top_logprobs_nums = [3] * bs
            forced.write_forced_spec_logprobs(
                target, batch, SimpleNamespace(), selected
            )
            select.assert_called_once()  # Other response sizes retain their dispatch.

        torch.testing.assert_close(
            old.next_token_logprobs, new.next_token_logprobs, rtol=0, atol=0
        )
        values = torch.stack(new.next_token_top_logprobs_val)
        tokens = torch.stack(new.next_token_top_logprobs_idx)
        torch.testing.assert_close(
            values, torch.stack(old.next_token_top_logprobs_val), rtol=0, atol=0
        )
        self.assertTrue((values[:, :-1] >= values[:, 1:]).all())
        slots = (tokens[..., None] == ids.view(-1, 1, k)).to(torch.int32).argmax(-1)
        candidate_values = lp.view(-1, k).gather(-1, slots)
        torch.testing.assert_close(
            values,
            candidate_values.clamp_min(torch.finfo(torch.float32).min),
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()

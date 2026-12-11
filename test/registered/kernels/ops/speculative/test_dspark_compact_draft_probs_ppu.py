import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.dspark.compact_draft import (
    CompactDraftProbs,
    align_compact_draft,
)
from sglang.kernels.ops.speculative.dspark.markov_sample import markov_sample_topk
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.srt.speculative.dspark_components import dspark_verify
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestCompactDraftProbs(unittest.TestCase):
    def test_alignment_and_replay_preserve_q_outside_target(self):
        bs, gamma, k, vocab = 3, 3, 1024, 4096
        device = "cuda"
        arange = torch.arange(k, device=device)
        row = torch.arange(bs * gamma, device=device).view(bs, gamma, 1)
        draft_ids = ((arange * 3 + row * 7) % vocab).int()
        draft_q = (arange.float() + 1).expand(bs, gamma, -1).contiguous()
        draft_q.div_(draft_q.sum(-1, keepdim=True))
        target_ids = (arange * 3 + 700).expand(bs, gamma + 1, -1).contiguous().long()
        target_p = torch.full_like(target_ids, 1 / k, dtype=torch.float32)
        candidates = torch.zeros((bs, gamma + 1), dtype=torch.long, device=device)
        candidates[:, 1:] = draft_ids[..., 20]
        draft = CompactDraftProbs(draft_ids, draft_q)

        def run():
            return align_compact_draft(draft, target_ids, target_p, candidates)

        def check(got):
            dense_q = torch.zeros((bs, gamma, vocab), device=device)
            dense_q.scatter_add_(
                -1, draft_ids.long().clamp_min(0), draft_q.masked_fill(draft_ids < 0, 0)
            )
            target = forced.ForcedTargetCandidates(target_ids, target_p.log(), target_p)
            ref = forced.align_draft_to_target(target, dense_q, candidates)
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
            outside = got[0][:, 1:] == k
            self.assertTrue(outside.any())
            self.assertTrue((got[2][..., -1][outside] > 0).any())
            self.assertTrue(
                (got[2].sum(-1) < 1).any()
            )  # no renormalization on intersection

        check(run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        for delta in [233, 421]:
            target_ids.copy_(((arange * 3 + delta) % vocab).expand_as(target_ids))
            draft_ids.copy_((draft_ids + 1) % vocab)
            candidates[:, 1:] = draft_ids[..., 20]
            # A zero-mass invalid slot must not alias token zero in Verify.
            draft_ids[0, 0, -1] = -1
            draft_q[0, 0, -1] = 0
            graph.replay()
            check(output)

    @unittest.skipUnless(find_spec("deep_select"), "requires PPU FP32 DeepSelect")
    def test_markov_eager_and_graph_publish_same_proposal_probabilities(self):
        bs, gamma, vocab, k = 4, 3, 129280, 1024
        device = "cuda"
        gen = torch.Generator(device=device).manual_seed(7301)
        base = torch.randn(bs, vocab, device=device, generator=gen)
        bias = torch.randn(bs, vocab, device=device, generator=gen) * 0.3
        base[0].zero_()
        bias[0].zero_()
        temps = torch.tensor([0.0, 0.3, 0.8, 1.0], device=device)
        topk = torch.tensor([1, 1024, 47, 1024], device=device, dtype=torch.int32)
        topp = torch.tensor([1.0, 0.95, 0.6, 1.0], device=device)
        offset = torch.tensor([18], device=device, dtype=torch.int64)
        dense = torch.empty_like(base)
        compact = CompactDraftProbs.empty(bs, gamma, k, device).take(slice(None), 1)

        def sample(use_compact):
            return markov_sample_topk(
                base_logits=base,
                bias=bias,
                temperatures=temps,
                top_ks=topk,
                top_ps=topp,
                force_topk=k,
                key=13,
                offset=offset,
                step=1,
                logits_out=None if use_compact else dense,
                compact_out=compact if use_compact else None,
                step_dtype=torch.float32,
            )

        def check(tokens):
            ref = sample(False)
            torch.testing.assert_close(tokens, ref, atol=0, rtol=0)
            old_q = (dense / torch.where(temps == 0, 1.0, temps)[:, None]).softmax(-1)
            new_q = torch.zeros_like(old_q)
            new_q.scatter_add_(-1, compact.token_ids.long().clamp_min(0), compact.probs)
            self.assertTrue(torch.equal(old_q > 0, new_q > 0))
            torch.testing.assert_close(new_q, old_q, atol=4e-6, rtol=2e-5)
            self.assertEqual(int(tokens[0]), 0)
            self.assertTrue((compact.token_ids[0, 1:] == -1).all())

        with envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5.override(True):
            check(sample(True))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                tokens = sample(True)
            for _ in range(2):
                base[1:].copy_(torch.randn(3, vocab, device=device, generator=gen))
                offset.add_(1)
                graph.replay()
                check(tokens)

    def test_verify_uses_the_compact_path_without_dense_softmax(self):
        target_ids = torch.tensor([[[8, 7], [1, 2], [9, 3]]] * 2, device="cuda")
        p = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]] * 2, device="cuda")
        target = forced.ForcedTargetCandidates(target_ids, p.log(), p)
        # Proposal 8 is accepted with certainty; proposal 6 is absent in Verify.
        candidates = torch.tensor([[12, 8, 6], [12, 8, 1]], device="cuda")
        cp = CompactDraftProbs(
            torch.tensor(
                [[[8, 2], [6, 1]], [[8, 2], [1, 6]]], dtype=torch.int32, device="cuda"
            ),
            torch.tensor([[[1.0, 0.0], [1.0, 0.0]]] * 2, device="cuda"),
        )
        with patch.object(
            dspark_verify, "_draft_probs", side_effect=AssertionError("dense softmax")
        ):
            lengths, bonus, _ = dspark_verify.accept_draft_tokens(
                candidates=candidates,
                target_logits=None,
                draft_block=SimpleNamespace(greedy_mask=None, compact_probs=cp),
                sampling_info=SimpleNamespace(is_all_greedy=False, is_any_greedy=False),
                draft_input=None,
                gamma=2,
                verify_num_draft_tokens=3,
                forced_target=target,
            )
        self.assertEqual(lengths.tolist(), [1, 2])
        self.assertEqual(bonus.tolist(), [1, 9])


if __name__ == "__main__":
    unittest.main()

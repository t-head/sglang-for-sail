import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


class TestForceTopkCandidates(unittest.TestCase):
    def test_filter_and_logprobs_on_b64(self):
        device = "cuda"
        bs, rows, vocab, k = 64, 4, 129280, 1024
        # Distinct, dense scores deliberately favor a long tail in the original
        # vocabulary. The expected nucleus is measured after the forced cut.
        generator = torch.Generator(device=device).manual_seed(59)
        base = torch.randperm(vocab, generator=generator, device=device)
        scores = (base.float() / vocab).repeat(bs * rows, 1)
        info = SimpleNamespace(
            temperatures=torch.full((bs, 1), 0.3, device=device),
            top_ps=torch.full((bs,), 0.95, device=device),
            top_ks=torch.full((bs,), vocab, device=device, dtype=torch.int32),
            need_top_p_sampling=True,
            need_top_k_sampling=False,
        )
        with patch.object(forced, "radix_topk", wraps=forced.radix_topk) as topk:
            target = forced.build_forced_target_candidates(scores, info, bs=bs, rows=rows, k=k)
            topk.assert_called_once()

        ref_values, ref_ids = scores[0].topk(k)
        ref_values = ref_values / 0.3
        ref_prefix = ref_values.softmax(0).cumsum(0)
        keep = int(torch.searchsorted(ref_prefix, 0.95)) + 1
        ref_values[keep:] = -torch.inf
        ref_logprobs = ref_values.log_softmax(0)
        torch.testing.assert_close(target.token_ids, ref_ids.expand(bs, rows, k))
        torch.testing.assert_close(target.logprobs, ref_logprobs.expand(bs, rows, k), atol=2e-6, rtol=1e-6)

        # Exercise different correct lengths, including the last row under full acceptance.
        correct_len = (torch.arange(bs, device=device) % rows).to(torch.int32)
        with patch.object(forced, "radix_topk", side_effect=AssertionError("second Top-K")):
            sampled = forced.sample_forced_bonus(target, correct_len)
        self.assertTrue(torch.isin(sampled, ref_ids[:keep]).all())

        batch = SimpleNamespace(top_logprobs_nums=[5] * bs, token_ids_logprobs=None)
        output = SimpleNamespace()
        selected = ref_ids[1].expand(bs, rows)
        forced.write_forced_spec_logprobs(target, batch, output, selected)
        torch.testing.assert_close(output.next_token_logprobs, ref_logprobs[1].expand(bs, rows))
        torch.testing.assert_close(
            torch.stack(output.next_token_top_logprobs_val),
            ref_logprobs[:5].expand(bs * rows, 5),
        )
        torch.testing.assert_close(torch.stack(output.next_token_top_logprobs_idx), ref_ids[:5].expand(bs * rows, 5))

    def test_reject_outside_support_and_reuse_the_selected_row(self):
        device = "cuda"
        bs, rows, k, vocab = 3, 4, 4, 64
        winning = torch.arange(bs * rows, device=device).view(bs, rows) * 4
        ids = winning.unsqueeze(-1) + torch.arange(k, device=device)
        probs = torch.zeros_like(ids, dtype=torch.float32)
        probs[..., 0] = 1
        target = forced.ForcedTargetCandidates(ids, probs.log(), probs)
        candidates = torch.zeros((bs, rows), dtype=torch.int64, device=device)
        proposals = winning[:, :-1].clone()
        proposals[1, 0] = 63
        proposals[2, 1] = 63
        candidates[:, 1:] = proposals
        draft = torch.zeros((bs, rows - 1, vocab), device=device)
        draft.scatter_(-1, proposals.unsqueeze(-1), 1.0)

        correct, bonus, trim = forced.accept_forced_topk(target, draft, candidates, None)
        torch.testing.assert_close(correct.long(), torch.tensor([3, 0, 1], device=device))
        torch.testing.assert_close(bonus, winning[torch.arange(bs, device=device), correct.long()])
        self.assertFalse(trim.any())
        simulated = torch.tensor([1, 3, 0], device=device)
        self.assertTrue(
            torch.equal(
                forced.sample_forced_bonus(target, simulated), winning[torch.arange(bs, device=device), simulated]
            )
        )


if __name__ == "__main__":
    unittest.main()

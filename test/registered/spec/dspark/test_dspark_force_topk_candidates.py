import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.kernels.ops.speculative.dspark.compact_draft import CompactDraftProbs
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


class TestForceTopkCandidates(unittest.TestCase):
    def test_unsorted_ids_stay_int32_through_logprobs(self):
        ids = torch.tensor([[23, 56, 18, 41], [41, 56, 18, 23]], dtype=torch.int32)
        scores = torch.tensor([[1.0, 2.0, 0.0, 3.0], [1.0, 2.0, 0.0, 3.0]])
        logprobs = scores.log_softmax(-1)
        info = SimpleNamespace(
            temperatures=torch.ones(1),
            top_ps=torch.ones(1),
            top_ks=torch.tensor([4]),
            need_top_p_sampling=False,
            need_top_k_sampling=False,
        )
        # Use the wheel's native output dtype without requiring the wheel in CI.
        with (
            forced.envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.override(True),
            patch.object(forced, "_deepselect_unsorted", return_value=(scores, ids)),
            patch.object(
                forced,
                "normalize_unsorted_candidates",
                return_value=(logprobs, logprobs.exp(), scores.argmax(-1)),
            ),
        ):
            target = forced.build_forced_target_candidates(
                scores, info, bs=1, rows=2, k=4
            )
        self.assertEqual(target.token_ids.dtype, torch.int32)
        self.assertEqual(target.token_ids.data_ptr(), ids.data_ptr())

        # The request and emitted tokens keep their own integer types.
        chosen = torch.tensor([[41, 23]])
        batch = SimpleNamespace(top_logprobs_nums=[3], token_ids_logprobs=[[56, 2**31]])
        output = SimpleNamespace()
        forced.write_forced_spec_logprobs(
            target, batch, output, chosen, pack_output=True
        )
        packed = output.packed_decode_logprobs
        packed.copy_to_host()
        selected, values, top_ids = packed.unpack_after_copy()
        self.assertEqual(selected, [logprobs[:, 3].tolist()])
        self.assertEqual(values, logprobs[:, [3, 1, 0]].tolist())
        self.assertEqual(top_ids, [[41, 56, 23], [23, 56, 41]])
        for row, reported in enumerate(output.next_token_token_ids_logprobs_val):
            self.assertEqual(
                reported.tolist(),
                [logprobs[row, 1].item(), torch.finfo(torch.float32).min],
            )

    def test_dense_alignment_gathers_int32_vocab_ids(self):
        ids = torch.tensor([[[11, 4], [4, 11]]], dtype=torch.int32)
        p = torch.tensor([[[0.25, 0.75], [0.6, 0.4]]])
        target = forced.ForcedTargetCandidates(ids, p.log(), p)
        draft = torch.zeros((1, 1, 16))
        draft[0, 0, [11, 4, 7]] = torch.tensor([0.125, 0.25, 0.625])
        proposals = torch.tensor([[0, 7]])  # 7 is outside the target shortlist.
        slots, _, aligned = forced.align_draft_to_target(target, draft, proposals)
        self.assertEqual(slots.tolist(), [[0, 2]])
        torch.testing.assert_close(aligned, torch.tensor([[[0.125, 0.25, 0.625]]]))
        self.assertEqual(target.token_ids.dtype, torch.int32)

    def test_fused_logprob_top5_maps_vocab_ids_on_b64(self):
        bs, rows, k = 64, 4, 1024
        n = bs * rows
        device = "cuda"
        scores = torch.empty((n, k + 16), device=device)[:, :k]
        scores.copy_(torch.randperm(k, device=device).float() - k)
        # Ties at the cutoff must follow candidate-slot order, independent of
        # the vocabulary ID and including +/- zero and filtered entries.
        scores[0, :12] = 0.0
        scores[0, 1::2].clamp_(max=-1.0)
        scores[0, 1] = -0.0
        scores[1, :].fill_(-torch.inf)
        scores[1, k - 1] = 0.0
        ids = torch.empty((n, k + 8), dtype=torch.int32, device=device)[:, :k]
        ids.copy_(
            torch.arange(n, device=device)[:, None] * k
            + torch.arange(k - 1, -1, -1, device=device)[None, :]
        )
        ranked_slots = scores.argsort(dim=-1, descending=True, stable=True)[:, :5]
        expected_values = scores.gather(1, ranked_slots).clamp_min(
            torch.finfo(torch.float32).min
        )
        expected_ids = ids.gather(1, ranked_slots)
        target = forced.ForcedTargetCandidates(
            ids.view(bs, rows, k),
            scores.view(bs, rows, k),
            scores.exp().view(bs, rows, k),
        )
        batch = SimpleNamespace(top_logprobs_nums=[5] * bs, token_ids_logprobs=None)
        output = SimpleNamespace()
        with (
            forced.envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.override(True),
            forced.envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5.override(True),
            patch.object(forced, "is_sail", return_value=True),
            patch.object(
                forced,
                "ppu_deepselect_topk",
                side_effect=AssertionError("legacy Top-5"),
            ),
        ):
            forced.write_forced_spec_logprobs(
                target, batch, output, ids[:, 0].reshape(bs, rows)
            )
        torch.testing.assert_close(
            torch.stack(output.next_token_top_logprobs_idx), expected_ids
        )
        torch.testing.assert_close(
            torch.stack(output.next_token_top_logprobs_val), expected_values
        )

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
            target = forced.build_forced_target_candidates(
                scores, info, bs=bs, rows=rows, k=k
            )
            topk.assert_called_once()

        ref_values, ref_ids = scores[0].topk(k)
        ref_values = ref_values / 0.3
        ref_prefix = ref_values.softmax(0).cumsum(0)
        keep = int(torch.searchsorted(ref_prefix, 0.95)) + 1
        ref_values[keep:] = -torch.inf
        ref_logprobs = ref_values.log_softmax(0)
        torch.testing.assert_close(target.token_ids, ref_ids.expand(bs, rows, k))
        torch.testing.assert_close(
            target.logprobs, ref_logprobs.expand(bs, rows, k), atol=2e-6, rtol=1e-6
        )

        # Exercise different correct lengths, including the last row under full acceptance.
        correct_len = (torch.arange(bs, device=device) % rows).to(torch.int32)
        with patch.object(
            forced, "radix_topk", side_effect=AssertionError("second Top-K")
        ):
            sampled = forced.sample_forced_bonus(target, correct_len)
        self.assertTrue(torch.isin(sampled, ref_ids[:keep]).all())

        batch = SimpleNamespace(top_logprobs_nums=[5] * bs, token_ids_logprobs=None)
        output = SimpleNamespace()
        selected = ref_ids[1].expand(bs, rows)
        forced.write_forced_spec_logprobs(target, batch, output, selected)
        torch.testing.assert_close(
            output.next_token_logprobs, ref_logprobs[1].expand(bs, rows)
        )
        torch.testing.assert_close(
            torch.stack(output.next_token_top_logprobs_val),
            ref_logprobs[:5].expand(bs * rows, 5),
        )
        torch.testing.assert_close(
            torch.stack(output.next_token_top_logprobs_idx),
            ref_ids[:5].expand(bs * rows, 5),
        )

    def test_reject_outside_support_and_reuse_the_selected_row(self):
        device = "cuda"
        bs, rows, k, vocab = 3, 4, 4, 64
        winning = torch.arange(bs * rows, device=device).view(bs, rows) * 4
        ids = (winning.unsqueeze(-1) + torch.arange(k, device=device)).int()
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

        compact = CompactDraftProbs(
            proposals.unsqueeze(-1).int(), draft.gather(-1, proposals.unsqueeze(-1))
        )
        for draft_probs in (draft, compact):
            with self.subTest(draft_layout=type(draft_probs).__name__):
                correct, bonus, trim = forced.accept_forced_topk(
                    target, draft_probs, candidates, None
                )
                torch.testing.assert_close(
                    correct.long(), torch.tensor([3, 0, 1], device=device)
                )
                torch.testing.assert_close(
                    bonus, winning[torch.arange(bs, device=device), correct.long()]
                )
                self.assertFalse(trim.any())
        simulated = torch.tensor([1, 3, 0], device=device)
        self.assertTrue(
            torch.equal(
                forced.sample_forced_bonus(target, simulated),
                winning[torch.arange(bs, device=device), simulated],
            )
        )


if __name__ == "__main__":
    unittest.main()

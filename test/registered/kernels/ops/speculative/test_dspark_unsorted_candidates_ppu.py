import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.sampling.unsorted_candidates import (
    normalize_unsorted_candidates,
)
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


def sorted_reference(values, temps, ps, ks, rows):
    scores = values / temps.repeat_interleave(rows).unsqueeze(-1)
    order = torch.argsort(scores, dim=-1, descending=True, stable=True)
    descending = scores.gather(-1, order)
    cdf = descending.softmax(-1).cumsum(-1)
    prior = torch.nn.functional.pad(cdf[..., :-1], (1, 0))
    p = ps.repeat_interleave(rows).unsqueeze(-1)
    k = ks.repeat_interleave(rows).unsqueeze(-1)
    rank = torch.arange(values.shape[-1], device=values.device)
    keep = ((p >= 1) | (prior < p)) & ((k <= 0) | (rank < k))
    lp = descending.masked_fill(~keep, -torch.inf).log_softmax(-1)
    return torch.empty_like(lp).scatter_(-1, order, lp), scores.argmax(-1)


class TestUnsortedCandidateSampling(unittest.TestCase):
    @unittest.skipUnless(is_sail(), "requires PPU")
    def test_threshold_matches_sorted_reference(self):
        rows, k = 4, 1024
        gen = torch.Generator(device="cuda").manual_seed(917)
        backing = torch.randn((16, k + 32), device="cuda", generator=gen)
        scores = backing[:, :k]
        scores[0].fill_(0)
        # Exact 0.5 threshold and mixed signed zero exercise the stable tie cut.
        scores[0, ::2] = -0.0
        scores[1, ::2] = -torch.inf
        temps = torch.tensor([0.3, 1.0, 0.7, 2.0], device="cuda")
        ps = torch.tensor([0.5, 0.95, 1.0, 0.95], device="cuda")
        ks = torch.tensor([1024, 512, 11, 3], dtype=torch.int32, device="cuda")
        logprobs, probs, best = normalize_unsorted_candidates(
            scores, temps, ps, ks, rows_per_request=rows, filter_p=True, filter_k=True
        )
        want, want_best = sorted_reference(scores, temps, ps, ks, rows)
        self.assertTrue(torch.equal(torch.isfinite(logprobs), torch.isfinite(want)))
        torch.testing.assert_close(logprobs, want, atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(probs, want.exp(), atol=3e-6, rtol=3e-6)
        torch.testing.assert_close(best, want_best)
        self.assertEqual(int((probs[0] > 0).sum()), 512)

        logprobs, probs, best = normalize_unsorted_candidates(
            torch.full_like(scores, -torch.inf),
            temps,
            ps,
            ks,
            rows_per_request=rows,
            filter_p=True,
            filter_k=True,
        )
        self.assertTrue((best == 0).all())
        self.assertTrue((probs[:, 0] == 1).all() and (probs[:, 1:] == 0).all())
        self.assertTrue(
            (logprobs[:, 0] == 0).all() and torch.isneginf(logprobs[:, 1:]).all()
        )

    @unittest.skipUnless(
        is_sail() and find_spec("deep_select"), "requires PPU DeepSelect"
    )
    def test_b64_verify_and_top5_use_one_unsorted_select(self):
        bs, rows, vocab, k = 64, 4, 129280, 1024
        gen = torch.Generator(device="cuda").manual_seed(499)
        base = torch.randperm(vocab, device="cuda", generator=gen).float() / vocab
        # Token IDs differ across Verify rows even when their score distributions match.
        scores = torch.stack([base.roll(i) for i in range(bs * rows)])
        info = SimpleNamespace(
            temperatures=torch.full((bs, 1), 0.3, device="cuda"),
            top_ps=torch.full((bs,), 0.95, device="cuda"),
            top_ks=torch.full((bs,), k, dtype=torch.int32, device="cuda"),
            need_top_p_sampling=True,
            need_top_k_sampling=False,
        )
        with (
            envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.override(True),
            patch.object(
                forced, "radix_topk", side_effect=AssertionError("sorted select")
            ),
            patch.object(
                forced, "_deepselect_unsorted", wraps=forced._deepselect_unsorted
            ) as select,
        ):
            target = forced.build_forced_target_candidates(
                scores, info, bs=bs, rows=rows, k=k
            )
            row_ids = torch.arange(bs, device="cuda")
            accepted = (row_ids % rows).to(torch.int32)
            bonus = forced.sample_forced_bonus(target, accepted)
            select.assert_called_once()

        values, ids = scores.topk(k, dim=-1)
        ordered = target.token_ids.flatten(0, 1).argsort(-1)
        torch.testing.assert_close(
            target.token_ids.flatten(0, 1).gather(-1, ordered),
            ids.sort().values.to(target.token_ids.dtype),
        )
        want, _ = sorted_reference(
            values, info.temperatures.flatten(), info.top_ps, info.top_ks, rows
        )
        torch.testing.assert_close(
            target.logprobs.flatten(0, 1).gather(-1, ordered),
            want.gather(-1, ids.argsort(-1)),
            atol=5e-6,
            rtol=5e-6,
        )
        selected_ids = target.token_ids[row_ids, accepted.long()]
        self.assertTrue(
            (
                (selected_ids == bonus[:, None])
                & (target.probs[row_ids, accepted.long()] > 0)
            )
            .any(-1)
            .all()
        )

        out = SimpleNamespace()
        batch = SimpleNamespace(top_logprobs_nums=[5] * bs, token_ids_logprobs=None)
        selected = ids[:, 0].view(bs, rows)
        forced.write_forced_spec_logprobs(target, batch, out, selected)
        torch.testing.assert_close(
            out.next_token_logprobs, want[:, 0].view(bs, rows), atol=5e-6, rtol=5e-6
        )
        torch.testing.assert_close(
            torch.stack(out.next_token_top_logprobs_val),
            want[:, :5],
            atol=5e-6,
            rtol=5e-6,
        )
        torch.testing.assert_close(
            torch.stack(out.next_token_top_logprobs_idx),
            ids[:, :5].to(out.next_token_top_logprobs_idx[0].dtype),
        )


if __name__ == "__main__":
    unittest.main()

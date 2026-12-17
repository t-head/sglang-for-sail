import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components.dspark_verify import (
    sample_simulated_bonus,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


def _info(temps):
    return types.SimpleNamespace(
        temperatures=torch.tensor(temps, device="cuda"),
        need_top_k_sampling=False,
        need_top_p_sampling=False,
    )


class TestSimulatedBonus(unittest.TestCase):
    def test_top_k_uses_host_bound_without_scalar_readback(self):
        device = "cuda"
        bs, rows, vocab = 3, 4, 2048
        logits = torch.randn(
            bs * rows,
            vocab,
            device=device,
            generator=torch.Generator(device=device).manual_seed(8),
        )
        for top_ks in ([1024] * bs, [1, 17, 1024]):
            with self.subTest(top_ks=top_ks):
                info = _info([0.3] * bs)
                info.top_ks = torch.tensor(top_ks, device=device, dtype=torch.int32)
                info.top_ps = torch.full((bs,), 0.95, device=device)
                info.need_top_k_sampling = True
                info.need_top_p_sampling = True
                args = dict(
                    target_logits=logits,
                    correct_len=torch.full((bs,), 3, device=device, dtype=torch.int32),
                    greedy_bonus=torch.zeros(bs, dtype=torch.int64, device=device),
                    sampling_info=info,
                    bs=bs,
                    verify_num_draft_tokens=rows,
                    seed=0,
                )
                torch.manual_seed(9)
                fallback = sample_simulated_bonus(**args)
                info.max_top_k = max(top_ks)
                torch.manual_seed(9)
                with patch.object(
                    torch.Tensor, "item", side_effect=AssertionError("scalar readback")
                ):
                    bounded = sample_simulated_bonus(**args)
                torch.testing.assert_close(bounded, fallback)

    def test_picks_row_at_correct_len(self):
        torch.manual_seed(0)
        bs, rows, vocab = 3, 6, 1000
        logits = torch.randn(bs * rows, vocab, device="cuda")
        correct_len = torch.tensor([0, 5, 2], device="cuda", dtype=torch.int32)
        greedy_bonus = torch.zeros(bs, dtype=torch.int64, device="cuda")
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=greedy_bonus,
            sampling_info=_info([1e-6] * bs),
            bs=bs,
            verify_num_draft_tokens=rows,
            seed=0,
        )
        ref = logits.view(bs, rows, vocab).argmax(-1)[
            torch.arange(bs), correct_len.long()
        ]
        self.assertEqual(out.dtype, torch.int64)
        self.assertTrue(torch.equal(out, ref))

    def test_bf16_full_vocab_low_temperature(self):
        torch.manual_seed(2)
        bs, rows, vocab = 8, 6, 129280
        logits = torch.randn(bs * rows, vocab, device="cuda", dtype=torch.bfloat16)
        correct_len = torch.randint(0, rows, (bs,), device="cuda", dtype=torch.int64)
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=torch.zeros(bs, dtype=torch.int64, device="cuda"),
            sampling_info=_info([1e-6] * bs),
            bs=bs,
            verify_num_draft_tokens=rows,
            seed=0,
        )
        picked_rows = logits.float().view(bs, rows, vocab)[
            torch.arange(bs), correct_len
        ]
        # bf16 logits can tie at the row max; any tied token is a valid argmax.
        picked = picked_rows.gather(1, out.view(-1, 1)).squeeze(1)
        self.assertTrue(torch.equal(picked, picked_rows.max(dim=-1).values))

    def test_matches_softmax_distribution(self):
        torch.manual_seed(1)
        vocab, n = 8, 200_000
        base = torch.randn(vocab, device="cuda")
        logits = base.repeat(n, 1)
        correct_len = torch.zeros(n, dtype=torch.int32, device="cuda")
        out = sample_simulated_bonus(
            target_logits=logits,
            correct_len=correct_len,
            greedy_bonus=torch.zeros(n, dtype=torch.int64, device="cuda"),
            sampling_info=_info([0.7] * n),
            bs=n,
            verify_num_draft_tokens=1,
            seed=1,
        )
        freq = torch.bincount(out, minlength=vocab).float() / n
        want = torch.softmax(base / 0.7, dim=-1)
        self.assertLess((freq - want).abs().max().item(), 5e-3)


if __name__ == "__main__":
    unittest.main()

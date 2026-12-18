import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.dspark import compact_draft
from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=12, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU")
class TestB64FusedSampling(CustomTestCase):
    def test_alignment_replay_and_fallback(self):
        for bs in (8, 16, 32, 64, 128, 256):
            with self.subTest(bs=bs):
                self._check_alignment_replay_and_fallback(bs)

    def _check_alignment_replay_and_fallback(self, bs):
        k = 1024
        col = torch.arange(k, device="cuda", dtype=torch.int32)
        row = torch.arange(bs, device="cuda", dtype=torch.int32)[:, None, None]
        target_ids = ((col + 7 * row) * 1337 % 129280).repeat(1, 4, 1)
        draft = compact_draft.CompactDraftProbs(
            ((col + 7 * row + 500) * 1337 % 129280).repeat(1, 3, 1),
            torch.rand(bs, 3, k, device="cuda").softmax(-1),
        )
        target_probs = torch.rand(bs, 4, k, device="cuda").softmax(-1)
        candidates = torch.zeros((bs, 4), dtype=torch.int64, device="cuda")
        candidates[:, 1:] = draft.token_ids[..., -1]
        candidates[::2, 1:] = draft.token_ids[::2, :, 0]

        def align(fast):
            return compact_draft.align_compact_draft(
                draft, target_ids, target_probs, candidates, try_ppu_hash=fast
            )

        align(True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got = align(True)
        for change in (False, True):
            if change:
                # Replay with padding, a duplicate, and less support overlap.
                draft.token_ids[..., :48] = -1
                draft.token_ids[..., 49] = draft.token_ids[..., 48]
                target_ids[..., :150] = -1
                candidates[1::2, 1:] = draft.token_ids[1::2, :, 48]
                target_probs.mul_(0.5)
            graph.replay()
            for actual, expected in zip(got, align(False), strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)

        # Nonmatching layout uses the old kernel even when opted in.
        with patch.object(compact_draft, "_jit_align_compact_module") as jit:
            compact_draft.align_compact_draft(
                draft, target_ids.long(), target_probs, candidates, try_ppu_hash=True
            )
            jit.assert_not_called()

    def test_bonus_replay_preserves_rng_and_output(self):
        for bs in (8, 16, 32, 64, 128, 256):
            with self.subTest(bs=bs):
                self._check_bonus_replay_preserves_rng_and_output(bs)

    def _check_bonus_replay_preserves_rng_and_output(self, bs):
        best = torch.zeros(bs, 4, device="cuda", dtype=torch.int64)
        # Simulate a padded candidate ID row stride from the Top-K producer.
        ids = torch.arange(bs * 4 * 1040, dtype=torch.int32, device="cuda")
        ids = ids.view(bs, 4, 1040)[..., :1024]
        probs = torch.randn(bs, 4, 1024, device="cuda").softmax(-1)
        lens = torch.full((bs,), 3, dtype=torch.int32, device="cuda")
        target = forced.ForcedTargetCandidates(ids, probs.log(), probs, best)

        def capture(enabled):
            with envs.SGLANG_DSPARK_PPU_B64_FUSED_SAMPLING.override(enabled):
                forced.sample_forced_bonus(target, lens)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sample = forced.sample_forced_bonus(target, lens)
                    following_draw = torch.rand((16,), device="cuda")
            return graph, sample, following_draw

        base, fast = capture(False), capture(True)
        for step in range(16):
            if step == 8:
                probs.zero_()
                probs[..., 7] = 1
            lens.fill_(step % 4)
            for graph, _, _ in (base, fast):
                torch.cuda.manual_seed(254 + step)
                graph.replay()
            for actual, expected in zip(fast[1:], base[1:], strict=True):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

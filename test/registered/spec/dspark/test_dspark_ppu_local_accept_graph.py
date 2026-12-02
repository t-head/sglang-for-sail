"""PPU Graph replay must read current rows and retain the previous output slot."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components.dspark_ppu_local_accept_graph import (
    PpuLocalAcceptGraph,
)
from sglang.srt.speculative.dspark_components.dspark_verify import AcceptOuts
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "PPU is required")
class TestDsparkPpuLocalAcceptGraph(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.bs, self.width, vocab = 8, 4, 16
        self.candidates = torch.arange(self.bs * self.width, device="cuda").reshape(
            self.bs, self.width
        )
        self.prefix_lens = torch.arange(self.bs, device="cuda", dtype=torch.int32)
        self.draft_tokens = self.candidates[:, 1:].contiguous()
        self.logits = torch.arange(
            self.bs * self.width * vocab, device="cuda", dtype=torch.float32
        ).reshape(-1, vocab)
        self.runner = PpuLocalAcceptGraph(self.bs)

    def accept(self, candidates, prefix_lens, draft_tokens):
        # Stand-in accept logic. Each input must be reread on every replay.
        rows = self.logits.argmax(-1).view(self.bs, self.width)
        correct_len = (rows[:, 0] + candidates[:, 0]) % self.width
        bonus = rows[:, -1]
        commit_lens = correct_len.to(torch.int32) + 1
        return AcceptOuts(
            correct_len=correct_len,
            bonus=bonus,
            cap_trim_lens=torch.zeros_like(commit_lens),
            commit_lens=commit_lens,
            new_seq_lens=prefix_lens + commit_lens,
            out_tokens=torch.cat([draft_tokens, bonus[:, None]], dim=1),
        )

    def run_accept(self, logits=None):
        return self.runner.run(
            self.accept,
            logits=self.logits if logits is None else logits,
            candidates=self.candidates,
            prefix_lens=self.prefix_lens,
            draft_tokens=self.draft_tokens,
        )

    def assert_outputs(self, actual, expected):
        self.assertIsNotNone(actual)
        for name in AcceptOuts.__struct_fields__:
            torch.testing.assert_close(
                getattr(actual, name), getattr(expected, name), rtol=0, atol=0
            )

    @torch.inference_mode()
    def test_replay_updates_inputs_and_alternates_slots(self):
        slots = []
        for step in range(4):
            self.candidates.add_(1)
            self.prefix_lens.add_(5)
            self.draft_tokens.add_(2)
            self.logits.copy_(self.logits.roll(1, dims=-1))
            expected = self.accept(self.candidates, self.prefix_lens, self.draft_tokens)
            actual = self.run_accept()
            self.assert_outputs(actual, expected)
            if step:
                other, previous = slots[(step - 1) % 2]
                self.assert_outputs(other, previous)
                self.assertIsNot(actual, other)
            if step >= 2:
                self.assertIs(actual, slots[step % 2][0])
                slots[step % 2] = (actual, expected)
            else:
                slots.append((actual, expected))
        self.assertIsNone(self.run_accept(self.logits.clone()))
        self.assertIsNone(
            self.runner.run(
                self.accept,
                logits=self.logits,
                candidates=self.candidates[:-1],
                prefix_lens=self.prefix_lens[:-1],
                draft_tokens=self.draft_tokens[:-1],
            )
        )

    @torch.inference_mode()
    def test_capture_error_keeps_eager_result_and_disables_replay(self):
        expected = self.accept(self.candidates, self.prefix_lens, self.draft_tokens)
        with (
            self.assertLogs(level="ERROR"),
            patch.object(torch.cuda, "CUDAGraph", side_effect=RuntimeError("capture")),
        ):
            actual = self.run_accept()
        self.assert_outputs(actual, expected)
        self.assertIsNone(self.run_accept())


if __name__ == "__main__":
    unittest.main()

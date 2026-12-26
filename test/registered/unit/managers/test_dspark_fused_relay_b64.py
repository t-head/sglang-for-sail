import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.speculative.gather_spec_extras import (
    gather_seq_lens_and_bonus,
    scatter_seq_lens_and_bonus,
)
from sglang.srt.managers import overlap_utils as ov
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci, register_ppu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class TestFullB64Relay(unittest.TestCase):
    bs = 64

    def setUp(self):
        debug = mock.patch.object(ov, "_DEBUG_ASSERT", False)
        debug.start()
        self.addCleanup(debug.stop)
        self.fm = fm = ov.FutureMap.__new__(ov.FutureMap)
        fm.device = "cpu"
        fm.spec_algo = SpeculativeAlgorithm.DSPARK
        fm._fused_relay_b64 = True
        fm._clear_relay_pair()
        fm.relay_bypass = False
        fm._deferred_relay = None
        fm.needs_cpu_seq_lens = False
        fm.needs_confidence_relay = False
        fm.need_topk = False
        fm.need_hidden_states = False
        fm.draft_probs_buf = None
        fm.dsa_topk_indices_buf = None
        fm.new_seq_lens_buf = torch.full((192,), -1, dtype=torch.int64)
        fm.output_tokens_buf = torch.full_like(fm.new_seq_lens_buf, -1)
        fm.publish_ready = mock.Mock()
        fm._maybe_init_forward_bufs = mock.Mock()
        fm._maybe_init_dsa_topk_indices_buf = mock.Mock()

    @staticmethod
    def _batch(indices):
        return SimpleNamespace(
            spec_info=SimpleNamespace(
                future_indices=indices, future_dsa_topk_indices_available=False
            ),
            forward_mode=ForwardMode.DECODE,
            prefill_input_ids_cpu=None,
            mix_running_indices=None,
        )

    def test_publish_event_covers_both_writes_and_next_round_reads_current_values(self):
        fm = self.fm
        with mock.patch.object(
            ov, "gather_seq_lens_and_bonus", wraps=gather_seq_lens_and_bonus
        ) as gather:
            for step in range(3):
                # Alternate slots and permute ownership; neither old rows nor
                # prior-round output should be returned by the next resolution.
                ix = (torch.arange(self.bs) * 7 + step * 31) % 192
                lenses = torch.arange(self.bs) + (step + 1) * 128
                bonus = torch.arange(self.bs) + (step + 1) * 1024

                def assert_ready():
                    torch.testing.assert_close(fm.new_seq_lens_buf[ix], lenses)
                    torch.testing.assert_close(fm.output_tokens_buf[ix], bonus)

                fm.publish_ready.record.side_effect = assert_ready
                fm.publish(ix, lenses, bonus_tokens=bonus)
                fm.stash(ix, ov.RelayPayload(bonus_tokens=bonus))
                b = self._batch(ix)
                fm.resolve_seq_lens_cpu(b)
                self.assertIsNotNone(fm._gathered_bonus)
                fm._resolve_spec_extras(b)
                self.assertIsNone(fm._gathered_bonus)
                torch.testing.assert_close(b.seq_lens, lenses)
                torch.testing.assert_close(b.spec_info.bonus_tokens, bonus)
            self.assertEqual(gather.call_count, 3)

    def test_falls_back_after_filter_rebatch_or_replaced_stash_payload(self):
        fm = self.fm
        ix = torch.arange(self.bs)
        lenses = ix + 128
        bonus = ix + 1024
        with mock.patch.object(
            ov, "gather_seq_lens_and_bonus", side_effect=AssertionError("must not fuse")
        ):
            for mode in ("reorder", "shrink", "replaced_bonus", "mixed"):
                with self.subTest(mode=mode):
                    fm.publish(ix, lenses, bonus_tokens=bonus)
                    final_bonus = bonus + 3000 if mode == "replaced_bonus" else bonus
                    fm.stash(ix, ov.RelayPayload(bonus_tokens=final_bonus))
                    read_ix = (
                        ix.flip(0)
                        if mode == "reorder"
                        else ix[:-1]
                        if mode == "shrink"
                        else ix
                    )
                    b = self._batch(read_ix)
                    if mode == "mixed":
                        b.mix_running_indices = read_ix
                    fm.resolve_seq_lens_cpu(b)
                    fm._resolve_spec_extras(b)
                    torch.testing.assert_close(b.seq_lens, lenses[read_ix])
                    torch.testing.assert_close(
                        b.spec_info.bonus_tokens, final_bonus[read_ix]
                    )

    def test_nonfull_or_bypass_keeps_length_only_publish(self):
        fm = self.fm
        with mock.patch.object(
            ov,
            "scatter_seq_lens_and_bonus",
            side_effect=AssertionError("must not fuse"),
        ):
            for count, bypass in ((0, False), (self.bs - 1, False), (self.bs, True)):
                fm.relay_bypass = bypass
                ix = torch.arange(count)
                fm.publish(ix, ix + 128, bonus_tokens=ix + 1024)
                self.assertIsNone(fm._early_bonus_write)
        self.assertTrue(fm.output_tokens_buf.eq(-1).all())


class TestFullB32Relay(TestFullB64Relay):
    bs = 32


class TestSinglePPURelayKernels(unittest.TestCase):
    def test_replay_with_updated_strided_rows(self):
        for bs in (8, 16, 32, 64, 128, 256):
            with self.subTest(bs=bs):
                self._check_replay_with_updated_strided_rows(bs)

    def _check_replay_with_updated_strided_rows(self, bs):
        if not torch.cuda.is_available() or not is_sail_runtime():
            self.skipTest("Requires PPU")
        dev = "cuda"
        rows = torch.arange(bs, device=dev, dtype=torch.int64)
        ix = torch.empty(2 * bs, device=dev, dtype=torch.int32)[::2]
        lens = torch.empty(2 * bs, device=dev, dtype=torch.int64)[::2]
        bonus = torch.empty(2 * bs, device=dev, dtype=torch.int32)[::2]
        lens_buf = torch.full((3 * bs,), -1, device=dev, dtype=torch.int64)
        bonus_buf = torch.full_like(lens_buf, -1)

        def run():
            scatter_seq_lens_and_bonus(ix, lens, bonus, lens_buf, bonus_buf)
            return gather_seq_lens_and_bonus(ix, lens_buf, bonus_buf)

        ix.copy_(rows)
        lens.fill_(1)
        bonus.fill_(2)
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            got_lens, got_bonus = run()
        for step in range(3):
            ix.copy_((rows * 7 + step * 31) % lens_buf.numel())
            lens.copy_(rows + 128 * (step + 1))
            bonus.copy_(rows + 1024 * (step + 1))
            graph.replay()
            torch.testing.assert_close(got_lens, lens)
            torch.testing.assert_close(got_bonus, bonus.to(torch.int64))


if __name__ == "__main__":
    unittest.main()

import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_buffers import PackedDecodeLogprobs
from sglang.srt.managers import utils as manager_utils
from sglang.srt.speculative.dspark_components import dspark_force_topk as forced
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b", runner_config="1-gpu-small")


class TestPackedDecodeLogprobs(unittest.TestCase):
    def test_matches_legacy_under_overlap_on_b64(self):
        batch_size, rows, candidates = 64, 4, 1024
        device = "cuda"
        producer, copy = torch.cuda.Stream(), torch.cuda.Stream()
        for counts in ([5] * batch_size, [0, 1, 5, 9] * (batch_size // 4)):
            with self.subTest(mixed_counts=counts[0] == 0):
                with torch.cuda.stream(producer):
                    logits = torch.randn(batch_size, rows, candidates, device=device)
                    # Keep tied logprobs and an out-of-support selected ID in the test:
                    # packing must neither rerank the top results nor change their values.
                    logits[..., :2] = 100
                    logprobs = logits.log_softmax(-1)
                    ids = torch.arange(candidates, device=device) + 100_000
                    ids = ids.expand(batch_size, rows, candidates).contiguous()
                    target = forced.ForcedTargetCandidates(
                        ids, logprobs, logprobs.exp()
                    )
                    output_tokens = ids[..., 1].clone()
                    output_tokens[0, 0] = 0
                    batch = SimpleNamespace(
                        top_logprobs_nums=counts, token_ids_logprobs=None
                    )
                    legacy = LogitsProcessorOutput(next_token_logits=None)
                    packed = LogitsProcessorOutput(next_token_logits=None)
                    forced.write_forced_spec_logprobs(
                        target, batch, legacy, output_tokens
                    )
                    forced.write_forced_spec_logprobs(
                        target, batch, packed, output_tokens, pack_output=True
                    )
                    src = weakref.ref(packed.packed_decode_logprobs.device_buffer)
                    result = manager_utils.GenerationBatchResult(
                        logits_output=packed,
                        next_token_ids=torch.zeros(batch_size, dtype=torch.int64),
                        copy_done=torch.cuda.Event(),
                    )
                copy.wait_stream(producer)
                with (
                    torch.cuda.stream(copy),
                    patch.object(
                        manager_utils,
                        "_async_d2h_rows",
                        side_effect=AssertionError("per-row copy"),
                    ),
                    patch.object(
                        torch.Tensor,
                        "record_stream",
                        side_effect=AssertionError("record_stream"),
                    ),
                ):
                    result.copy_to_cpu(return_logprob=True, return_hidden_states=False)
                self.assertIsNotNone(src())
                self.assertTrue(packed.packed_decode_logprobs.host_buffer.is_pinned())
                result.copy_done.synchronize()
                want = (
                    legacy.next_token_logprobs.tolist(),
                    [row.tolist() for row in legacy.next_token_top_logprobs_val],
                    [row.tolist() for row in legacy.next_token_top_logprobs_idx],
                )
                got = packed.packed_decode_logprobs.unpack_after_copy()
                self.assertEqual(got, want)
                self.assertIsNone(packed.packed_decode_logprobs.device_buffer)

    def test_direct_verify_top5_replays_and_keeps_packed_layout(self):
        bs, rows, k = 64, 4, 1024
        device = "cuda"
        scores = torch.empty(bs, rows, k + 16, device=device)[..., :k]
        ids = torch.empty(bs, rows, k + 8, dtype=torch.int32, device=device)[..., :k]
        ids.copy_(torch.arange(k - 1, -1, -1, device=device))
        tokens = torch.empty((bs, rows), dtype=torch.int64, device=device)
        counts = [0, 1, 4, 5] * (bs // 4)
        target = forced.ForcedTargetCandidates(ids, scores, None)
        batch = SimpleNamespace(top_logprobs_nums=counts, token_ids_logprobs=None)
        captured = LogitsProcessorOutput(next_token_logits=None)
        floor = torch.finfo(torch.float32).min

        def update(shift):
            scores.copy_(torch.arange(k, device=device, dtype=torch.float32) - k)
            scores[..., :8] = 0
            scores[0, 0, 1] = -0.0
            scores[0, 1].fill_(-torch.inf)
            ids.add_(shift)
            ids[0, 2, 3] = ids[0, 2, 4]
            scores[0, 2, 4] = -2.0
            tokens.copy_(ids[..., 3 if shift == 0 else 17])
            tokens[0, 0] = 2**31
            tokens[0, 2] = ids[0, 2, 4]

        def reference():
            logits, vocab = scores.flatten(0, 1), ids.flatten(0, 1)
            selected = (
                logits.masked_fill(vocab != tokens.view(-1, 1), -torch.inf)
                .amax(-1)
                .clamp_min(floor)
            )
            slots = logits.argsort(dim=-1, descending=True, stable=True)[:, :5]
            return PackedDecodeLogprobs.pack(
                selected.view(bs, rows),
                logits.gather(-1, slots).clamp_min(floor),
                vocab.gather(-1, slots),
                counts,
            )

        update(0)
        with (
            forced.envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.override(True),
            patch.object(forced, "is_sail", return_value=True),
            patch.object(
                PackedDecodeLogprobs, "pack", side_effect=AssertionError("repacked")
            ),
        ):
            forced.write_forced_spec_logprobs(
                target, batch, captured, tokens, pack_output=True
            )
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                forced.write_forced_spec_logprobs(
                    target, batch, captured, tokens, pack_output=True
                )
        self.assertIsNone(captured.next_token_logprobs)
        for shift in (0, 4096):
            if shift:
                update(shift)
            graph.replay()
            actual = captured.packed_decode_logprobs
            expected = reference()
            self.assertTrue(torch.equal(actual.device_buffer, expected.device_buffer))
        for out in (actual, expected):
            out.copy_to_host()
        torch.cuda.synchronize()
        self.assertEqual(actual.unpack_after_copy(), expected.unpack_after_copy())

        # A non-contiguous selection uses the original packing path.
        strided_tokens = torch.empty(bs, rows * 2, dtype=tokens.dtype, device=device)[
            :, ::2
        ]
        strided_tokens.copy_(tokens)
        fallback = LogitsProcessorOutput(next_token_logits=None)
        with (
            forced.envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.override(True),
            patch.object(forced, "is_sail", return_value=True),
            patch.object(
                forced,
                "fused_packed_logprob_top5",
                side_effect=AssertionError("direct pack"),
            ),
        ):
            forced.write_forced_spec_logprobs(
                target, batch, fallback, strided_tokens, pack_output=True
            )
        self.assertTrue(
            torch.equal(
                fallback.packed_decode_logprobs.device_buffer, reference().device_buffer
            )
        )

    def test_no_top_logprobs_uses_selected_only(self):
        ids = torch.tensor([[[31, 32]]])
        lp = torch.tensor([[[0.1, 0.9]]]).log()
        target = forced.ForcedTargetCandidates(ids, lp, lp.exp())
        batch = SimpleNamespace(top_logprobs_nums=[0], token_ids_logprobs=None)
        out = LogitsProcessorOutput(next_token_logits=None)
        forced.write_forced_spec_logprobs(
            target, batch, out, torch.tensor([[32]]), pack_output=True
        )
        self.assertIsNone(out.packed_decode_logprobs)
        self.assertEqual(out.next_token_logprobs.tolist(), [[lp[0, 0, 1].item()]])


if __name__ == "__main__":
    unittest.main()

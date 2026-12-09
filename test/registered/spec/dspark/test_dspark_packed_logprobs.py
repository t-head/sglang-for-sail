import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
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
                    target = forced.ForcedTargetCandidates(ids, logprobs, logprobs.exp())
                    output_tokens = ids[..., 1].clone()
                    output_tokens[0, 0] = 0
                    batch = SimpleNamespace(top_logprobs_nums=counts, token_ids_logprobs=None)
                    legacy = LogitsProcessorOutput(next_token_logits=None)
                    packed = LogitsProcessorOutput(next_token_logits=None)
                    forced.write_forced_spec_logprobs(target, batch, legacy, output_tokens)
                    forced.write_forced_spec_logprobs(target, batch, packed, output_tokens, pack_output=True)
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
                    patch.object(torch.Tensor, "record_stream", side_effect=AssertionError("record_stream")),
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

    def test_no_top_logprobs_uses_selected_only(self):
        ids = torch.tensor([[[31, 32]]])
        lp = torch.tensor([[[0.1, 0.9]]]).log()
        target = forced.ForcedTargetCandidates(ids, lp, lp.exp())
        batch = SimpleNamespace(top_logprobs_nums=[0], token_ids_logprobs=None)
        out = LogitsProcessorOutput(next_token_logits=None)
        forced.write_forced_spec_logprobs(target, batch, out, torch.tensor([[32]]), pack_output=True)
        self.assertIsNone(out.packed_decode_logprobs)
        self.assertEqual(out.next_token_logprobs.tolist(), [[lp[0, 0, 1].item()]])


if __name__ == "__main__":
    unittest.main()

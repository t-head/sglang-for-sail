# SPDX-License-Identifier: Apache-2.0
"""Numerical and CUDA graph regression tests for the Step5 M890 decode kernels."""

import unittest

import torch

from sglang.kernels.ops.attention.step5.swa_decode import step5_swa_decode_gated
from sglang.kernels.ops.moe.step5_router_topk import Step5RouterTopKOp
from sglang.kernels.ops.moe.step5_router_topk_triton import step5_fused_router
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase


register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9),
    "requires an SM89 device",
)
class TestStep5DecodeFusions(CustomTestCase):
    def test_router_preserves_ties_padding_and_nan_rows(self):
        torch.manual_seed(123)
        weight = torch.randn(352, 4096, device="cuda", dtype=torch.bfloat16) / 64
        for rows in (4, 32, 128):
            with self.subTest(rows=rows):
                bias = torch.zeros(352, device="cuda")
                if rows > 4:
                    bias.normal_(std=0.1)
                x = torch.randn(rows, 4096, device="cuda", dtype=torch.bfloat16)
                x[0].zero_()
                x[1].fill_(float("nan"))
                valid = torch.tensor(rows - 1, device="cuda", dtype=torch.int32)
                logits = torch.mm(x, weight.T, out_dtype=torch.float32)
                ref_weights, ref_ids = Step5RouterTopKOp().forward_triton(
                    logits, bias, num_token_non_padded=valid
                )
                weights, ids = step5_fused_router(x, weight, bias, valid)
                torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
                torch.testing.assert_close(weights, ref_weights, rtol=1e-5, atol=1e-6)

    def test_swa_replays_changed_paged_lengths(self):
        torch.manual_seed(88)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for batch_size, width in ((3, 1), (3, 4), (32, 4)):
            with self.subTest(batch_size=batch_size, width=width):
                lengths = torch.tensor(
                    ([0, 68, 257] * batch_size)[:batch_size],
                    dtype=torch.int32,
                    device="cuda",
                )
                table = torch.randperm(batch_size * 5, dtype=torch.int32).view(-1, 5)
                key = torch.randn(batch_size * 5, 64, 1, 192, dtype=torch.bfloat16)
                value = torch.randn_like(key)
                q = torch.randn(batch_size * width, 8, 192, dtype=torch.bfloat16)
                gate = torch.randn(batch_size * width, 8, dtype=q.dtype)
                q_device, gate_device = q.cuda(), gate.cuda()
                table_device, key_device, value_device = (
                    table.cuda(),
                    key.cuda(),
                    value.cuda(),
                )
                output = torch.empty_like(q_device)

                def run():
                    step5_swa_decode_gated(
                        q_device,
                        key_device,
                        value_device,
                        table_device,
                        lengths,
                        gate_device,
                        output,
                        scale=192**-0.5,
                        window=128,
                        query_len=width,
                    )

                run()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    run()
                replay_lengths = ([0, 64, 211] * batch_size)[:batch_size]
                lengths.copy_(torch.tensor(replay_lengths, dtype=torch.int32))
                graph.replay()
                reference = torch.zeros_like(q)
                for request, length in enumerate(replay_lengths):
                    for token in range(width):
                        pos = length - width + token
                        if pos < 0:
                            continue
                        positions = torch.arange(max(0, pos - 127), pos + 1)
                        pages = table[request, positions // 64]
                        k = key[pages, positions % 64, 0].float()
                        v = value[pages, positions % 64, 0].float()
                        row = request * width + token
                        scores = q[row].float() @ k.T * 192**-0.5
                        attention = (scores.softmax(-1) @ v).to(q.dtype)
                        reference[row] = attention * gate[row].sigmoid()[:, None]
                torch.testing.assert_close(
                    output.cpu(), reference, rtol=0.018, atol=0.004
                )


if __name__ == "__main__":
    unittest.main()

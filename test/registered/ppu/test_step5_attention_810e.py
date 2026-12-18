# SPDX-License-Identifier: Apache-2.0
"""Standalone TC01 regression against Step5's portable attention on ZW810E."""

import unittest

import torch

from sglang.kernels.ops.attention.step5 import attention_810e as tc01
from sglang.kernels.ops.attention.step5_dsa_sparse_attention import (
    step5_dsa_sparse_attention,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


def inputs(rows, heads):
    torch.manual_seed(42)
    kw = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn((rows, heads, 192), **kw)
    k = torch.randn((8192, 1, 192), **kw)
    v = torch.randn_like(k)
    logical = torch.arange(513, device="cuda") * 8
    physical = torch.randperm(1024, device="cuda")[:513]
    packed = ((physical << 32) | logical).repeat(rows, 1)
    counts = torch.full((rows,), 513, device="cuda", dtype=torch.int32)
    lengths = counts * 8 - 3
    valid = counts.new_full((1,), rows)
    return q, k, v, packed, counts, lengths, valid


def decode(rows, heads, gated=False):
    q, k, v, packed, counts, lengths, valid = inputs(rows, heads)
    out = torch.empty_like(q)
    lse = torch.empty((rows, heads), device="cuda")
    partial, stats = tc01.allocate_splits(rows, heads, q.device)
    assert partial is not None and tc01.can_run(q, k, v, packed, out, lse)
    gate = torch.randn_like(q[:, :, 0]).contiguous() if gated else None
    scale = 192**-0.5

    def run():
        tc01.run_attention(
            q,
            k,
            v,
            packed,
            counts,
            lengths,
            valid,
            partial,
            stats,
            out,
            lse,
            scale,
            gate=gate,
        )

    def check():
        ref = step5_dsa_sparse_attention(
            q,
            k,
            v,
            packed=packed,
            counts=counts,
            lengths=lengths,
            out=torch.empty_like(out),
            scale=scale,
            region_size=8,
        )
        if gate is not None:
            ref *= gate.float().sigmoid().bfloat16().unsqueeze(-1)
        torch.testing.assert_close(out, ref, atol=0.008, rtol=0.02)

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    counts[::2] = 3
    lengths[::2] = 19
    packed[:, 1] = packed[:, 0]
    graph.replay()
    check()


def prefill(rows, heads):
    q, k, v, packed, counts, lengths, valid = inputs(rows, heads)
    lengths -= torch.arange(rows, device="cuda", dtype=torch.int32) % 5
    positions = lengths - 1
    out, lse = torch.empty_like(q), torch.empty((rows, heads), device="cuda")
    planes = torch.empty_like(packed, dtype=torch.int32)
    partial, stats = tc01.allocate_splits(rows, heads, q.device, prefill=True)
    scale = 192**-0.5

    def run():
        tc01.run_attention(
            q,
            k,
            v,
            packed,
            counts,
            positions,
            planes,
            partial,
            stats,
            out,
            lse,
            scale,
            prefill=True,
        )

    def check():
        ref = step5_dsa_sparse_attention(
            q,
            k,
            v,
            packed=packed,
            counts=counts,
            lengths=positions + 1,
            out=torch.empty_like(out),
            scale=scale,
            region_size=8,
        )
        torch.testing.assert_close(out, ref, atol=0.008, rtol=0.02)

    run()
    check()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    packed[0, 1] = packed[0, 0]
    counts[-1] = 0
    positions[1:9] = 20
    graph.replay()
    check()
    if rows >= 33:
        # Exceed the bounded exception list and replay with independent rows.
        packed[::2] = packed[::2].flip(1)
        graph.replay()
        check()


@unittest.skipUnless(
    torch.cuda.is_available() and tc01.is_810e(torch.device("cuda")),
    "requires a ZW810E",
)
class TestStep5Attention810E(CustomTestCase):
    def test_decode(self):
        for h in (4, 8, 16):
            for n in (1, 4, 16, 32, 64, 129):
                with self.subTest(rows=n, heads=h):
                    decode(n, h, gated=n in (4, 129))

    def test_prefill(self):
        for h in (4, 8, 16):
            for n in (1, 17, 33, 256):
                with self.subTest(rows=n, heads=h):
                    prefill(n, h)

    def test_unsupported_layouts(self):
        q, k, v, packed, *_ = inputs(4, 8)
        lse = torch.empty((4, 8), device="cuda")
        self.assertFalse(
            tc01.can_run(
                q[:, :2].contiguous(),
                k,
                v,
                packed,
                q[:, :2].contiguous(),
                lse[:, :2].contiguous(),
            )
        )
        self.assertFalse(tc01.can_run(q, k.half(), v.half(), packed, q, lse))


if __name__ == "__main__":
    unittest.main()

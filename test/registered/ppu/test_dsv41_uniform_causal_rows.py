"""Uniform Verify / Draft token rows keep their causal lengths and owners."""

import unittest

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    try_expand_uniform_causal_rows,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")


class TestDSV41UniformCausalRows(CustomTestCase):
    def setUp(self):
        super().setUp()
        if not is_sail_runtime():
            self.skipTest("Requires PPU")

    def test_eager_and_graph_replay(self):
        for bs, width, lens_dtype, req_dtype in (
            (1, 1, torch.int32, torch.int64),
            (64, 3, torch.int32, torch.int64),
            (65, 4, torch.int64, torch.int32),
            (256, 4, torch.int32, torch.int64),
        ):
            with self.subTest(bs=bs, width=width):
                # Noncontiguous, and request ownership need not be monotonic.
                lens = torch.empty((bs, 2), device="cuda", dtype=lens_dtype)[:, 0]
                owners = torch.empty((bs, 2), device="cuda", dtype=req_dtype)[:, 1]

                def update(step):
                    ids = torch.arange(bs, device="cuda")
                    lens.copy_(torch.where(ids % 3 == 0, 1, 131072 - (ids + step)))
                    owners.copy_((ids * 43 + step * 11) % (bs * 3))

                def check(result):
                    offsets = torch.arange(
                        1 - width, 1, device="cuda", dtype=torch.int32
                    )
                    expect_lens = (lens[:, None] + offsets).flatten()
                    expect_owners = owners.repeat_interleave(width)
                    self.assertEqual(result.seq_lens_casual.dtype, lens_dtype)
                    self.assertEqual(result.req_pool_indices_repeated.dtype, req_dtype)
                    self.assertTrue(torch.equal(result.seq_lens_casual, expect_lens))
                    self.assertTrue(
                        torch.equal(result.req_pool_indices_repeated, expect_owners)
                    )

                update(0)
                check(try_expand_uniform_causal_rows(lens, owners, bs, width))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = try_expand_uniform_causal_rows(lens, owners, bs, width)
                for step in (1, 7, 31):
                    update(step)
                    graph.replay()
                    check(result)

    def test_unsupported_inputs_use_fallback(self):
        t = torch.zeros((8,), device="cuda", dtype=torch.int32)
        self.assertIsNone(try_expand_uniform_causal_rows(t, t, 7, 4))
        self.assertIsNone(try_expand_uniform_causal_rows(t, t, 8, 0))
        self.assertIsNone(try_expand_uniform_causal_rows(t.cpu(), t.cpu(), 8, 4))


if __name__ == "__main__":
    unittest.main()

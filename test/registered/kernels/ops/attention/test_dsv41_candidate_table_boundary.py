"""Candidate tables must cover speculative rows beyond the 1M context boundary."""

import unittest

import torch

from sglang.kernels.ops.attention.dsv4.candidate_table import (
    build_sparse_indexer_schedule,
    sort_candidate_blocks,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_bf16_small
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestCandidateTableBoundary(CustomTestCase):
    def test_bitmap_boundary_with_padded_capacity(self):
        torch.manual_seed(1)
        for width in (8192, 8200):
            for k in (512, 2048):
                with self.subTest(width=width, k=k):
                    self._check_bitmap_replay(width, k)

    def _check_bitmap_replay(self, width, k):
        # Cross the one-word limit during replay without changing capacity.
        sizes = [262143, 262144, 262145, 131280]
        lengths = torch.tensor(sizes, dtype=torch.int32, device="cuda")
        table = torch.stack([torch.randperm(width, dtype=torch.int32) for _ in sizes])
        pages = table.cuda()
        data = torch.full((4, k + 4), -1, dtype=torch.int32, device="cuda")
        physical = torch.full_like(data, -2)

        def run():
            sort_candidate_blocks(
                data[:, :k], lengths, pages, 128, out_pages=physical[:, :k]
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        for iteration in range(2):
            lengths.copy_(torch.tensor(sizes, dtype=torch.int32))
            src = torch.full((4, k), -1, dtype=torch.int32)
            expected = torch.full_like(src, torch.iinfo(torch.int32).max)
            mapped = expected.clone()
            for row, length in enumerate(sizes):
                last = (length - 1) // 8
                # Include a dense word, bit 31 of the final word and holes.
                count = k if (row + iteration) % 2 else k // 2
                src[row, : count - 1] = torch.arange(count - 1)
                src[row, -1] = last
                src[row] = src[row, torch.randperm(k)]
                ids = src[row][src[row] >= 0].sort().values
                expected[row, :count] = ids
                mapped[row, :count] = table[row, ids.long() // 16] * 16 + ids % 16
            data[:, :k].copy_(src)
            graph.replay()
            torch.testing.assert_close(data[:, :k].cpu(), expected)
            torch.testing.assert_close(physical[:, :k].cpu(), mapped)
            self.assertTrue((data[:, k:] == -1).all())
            self.assertTrue((physical[:, k:] == -2).all())
            sizes = sizes[-1:] + sizes[:-1]

    def test_small_radix_pivot(self):
        torch.manual_seed(2)
        scores = torch.randn(5, 16384).bfloat16()
        scores[0] = -(torch.arange(16384) % 17 + 1).bfloat16()
        scores[1, ::2] = -0.0
        scores[1, 1::2] = 0.0
        scores[2, ::3] = float("inf")
        scores[3, ::3] = float("-inf")
        x = scores.cuda()
        table = torch.stack([torch.randperm(2048, dtype=torch.int32) for _ in scores])
        pages = table.cuda()
        inv = table.argsort()
        for k in (512, 2048):
            sizes = [16384, 16383, 16003, 8191, k - 1]
            lengths = torch.tensor(sizes, dtype=torch.int32, device="cuda")
            data = torch.full((5, k + 4), -2, dtype=torch.int32, device="cuda")
            out = data[:, :k]
            topk_transform_bf16_small(x, lengths, pages, out, 8)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                topk_transform_bf16_small(x, lengths, pages, out, 8)
            for _ in range(2):
                lengths.copy_(torch.tensor(sizes, dtype=torch.int32))
                graph.replay()
                for row, n in enumerate(sizes):
                    count = min(n, k)
                    slots = out[row, :count].cpu().long()
                    self.assertTrue(((slots >= 0) & (slots < 16384)).all())
                    ids = inv[row, slots // 8] * 8 + slots % 8
                    self.assertTrue((ids < n).all())
                    self.assertEqual(ids.unique().numel(), count)
                    self.assertTrue((out[row, count:] == -1).all())
                    values = scores[row, :n].float()
                    gold = values.topk(count).values
                    torch.testing.assert_close(
                        values[ids].sort(descending=True).values, gold, rtol=0, atol=0
                    )
                self.assertTrue((data[:, k:] == -2).all())
                sizes = sizes[1:] + sizes[:1]

    def test_speculative_context_boundary(self):
        torch.manual_seed(0)
        page_size = 128
        topk = 2048
        for length in (1048575, 1048576, 1048577, 1048586, 2097152):
            for captured in (False, True):
                with self.subTest(length=length, captured=captured):
                    nblocks = (length + 7) // 8
                    chosen = torch.randperm(nblocks - 1, device="cuda")[: topk - 1]
                    chosen = torch.cat([chosen, chosen.new_tensor([nblocks - 1])])
                    blocks = chosen.to(torch.int32)[None, :].contiguous()
                    expected = blocks.sort(dim=1).values
                    lengths = torch.tensor([length], dtype=torch.int32, device="cuda")
                    pages = torch.randperm((length + 127) // 128, device="cuda")
                    pages = pages.to(torch.int32)[None, :].contiguous()
                    request_ids = torch.zeros(1, dtype=torch.int32, device="cuda")
                    physical = torch.empty_like(blocks)
                    # Warm up JIT before capturing; sorting is idempotent.
                    sort_candidate_blocks(
                        blocks, lengths, pages, page_size, out_pages=physical
                    )
                    build_sparse_indexer_schedule(
                        blocks, lengths, pages, page_size, torch.int8, request_ids
                    )
                    if captured:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            sort_candidate_blocks(
                                blocks, lengths, pages, page_size, out_pages=physical
                            )
                        graph.replay()
                    build_sparse_indexer_schedule(
                        blocks, lengths, pages, page_size, torch.int8, request_ids
                    )
                    torch.cuda.synchronize()
                    torch.testing.assert_close(blocks, expected)
                    expected_physical = (
                        pages.gather(1, expected.long() // 16) * 16 + expected % 16
                    )
                    torch.testing.assert_close(physical, expected_physical)


if __name__ == "__main__":
    unittest.main()

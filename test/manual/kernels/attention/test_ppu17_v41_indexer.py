"""Single-card PPU1.7 checks for V4.1 BF16 selection and MTP grouping."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import amax8_varlen
from sglang.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_fp4_paged_mqa_logits,
)
from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
    _deep_select_bf16,
    topk_paged_bf16,
    topk_ragged,
)
from sglang.test.test_utils import CustomTestCase


class TestPPU17V41Indexer(CustomTestCase):
    def test_small_batch_long_context_graph(self):
        scores = torch.zeros((6, 1048576), device="cuda", dtype=torch.bfloat16)
        lens = torch.tensor([0, 1, 2, 7, 512, 8192], device="cuda", dtype=torch.int32)
        _deep_select_bf16(scores, 512, lens=lens)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            selected = _deep_select_bf16(scores, 512, lens=lens)
        graph.replay()
        self.assertEqual((selected >= 0).sum(1).cpu().tolist(), [0, 1, 2, 7, 512, 512])

    def test_selection_and_block_amax(self):
        torch.manual_seed(19)
        lens_cpu = [0, 7, 511, 512, 513, 4097]
        lens = torch.tensor(lens_cpu, device="cuda", dtype=torch.int32)
        scores = torch.randn(6, 4608, device="cuda").bfloat16()[:, :4097]
        offsets = torch.arange(6, device="cuda", dtype=torch.int32) * 11
        pages = torch.stack(
            [
                torch.randperm(65, device="cuda", dtype=torch.int32) + 100 * r
                for r in range(6)
            ]
        )
        out = torch.empty((6, 512), device="cuda", dtype=torch.int32)
        raw = torch.empty_like(out)
        topk_ragged(scores, lens, out=out, offsets=offsets)
        for r, length in enumerate(lens_cpu):
            selected = out[r][out[r] >= 0].long() - offsets[r]
            self.assertEqual(selected.numel(), min(512, length))
            if selected.numel():
                actual = scores[r, selected].float().sort().values
                expected = (
                    scores[r, :length]
                    .float()
                    .topk(selected.numel())
                    .values.sort()
                    .values
                )
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        topk_paged_bf16(scores, lens, pages, 64, out, raw)
        for r, length in enumerate(lens_cpu):
            selected = raw[r][raw[r] >= 0].long()
            self.assertEqual(selected.numel(), min(512, length))
            if selected.numel():
                expected = pages[r, selected // 64] * 64 + selected % 64
                torch.testing.assert_close(
                    out[r, : selected.numel()], expected.to(torch.int32)
                )
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(6, 4608, device="cuda").to(dtype)[:, :4097]
            maxima = amax8_varlen(x, lens)
            for r, length in enumerate(lens_cpu):
                count = (length + 7) // 8
                if count:
                    self.assertEqual(maxima[r, count - 1].item(), float("inf"))
                for b in range(count - 1):
                    self.assertEqual(
                        maxima[r, b].item(),
                        x[r, b * 8 : b * 8 + 8].float().max().item(),
                    )

    def test_paged_grouping(self):
        page, heads, width = 64, 32, 128
        ids = torch.tensor([7, 7, 12, 12, 13, 13], device="cuda", dtype=torch.int32)
        lens = torch.tensor([11, 12, 61, 62, 61, 62], device="cuda", dtype=torch.int32)
        table = torch.tensor(
            [[0, 1], [0, 1], [2, 3], [2, 3], [2, 3], [2, 3]],
            device="cuda",
            dtype=torch.int32,
        )
        q = torch.full((6, 1, heads, 64), 0x22, device="cuda", dtype=torch.int8)
        sf = torch.full((6, 1, heads), 0x7F7F7F7F, device="cuda", dtype=torch.int32)
        weights = torch.ones((6, heads), device="cuda", dtype=torch.bfloat16)
        flat = torch.empty((4, page * 68), device="cuda", dtype=torch.uint8)
        for p in range(4):
            flat[p, : page * 64] = 0x22 if p < 2 else 0x44
        flat[:, page * 64 :] = 0x7F
        kv = flat.view(4, page, 1, 68)

        def run(grouped):
            metadata = PagedIndexerMetadata(
                page_size=256,
                compressed_page_size=page,
                page_table=table,
                compressed_seq_lens=lens,
                use_topk_v2=False,
                force_deep_gemm_metadata=True,
                compress_ratio=1,
                request_indices=ids if grouped else None,
                rows_per_request=2 if grouped else 1,
            )
            return deep_gemm_fp4_paged_mqa_logits(
                (q, sf),
                kv,
                weights,
                lens,
                table,
                metadata.deep_gemm_metadata,
                width,
                bf16=True,
                indices=metadata.request_indices,
            )

        reference, grouped = run(False), run(True)
        valid = torch.arange(width, device="cuda")[None, :] < lens[:, None]
        torch.testing.assert_close(grouped[valid], reference[valid], rtol=0, atol=0)
        self.assertTrue((grouped[:2, :11] == 128 * heads).all().item())
        self.assertTrue((grouped[2:, :61] == 256 * heads).all().item())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = run(True)
        graph.replay()
        torch.testing.assert_close(captured[valid], reference[valid], rtol=0, atol=0)

        # A budget boundary at three rows must move back to the two-row
        # request boundary; each schedule must use the same ids as compute.
        with patch(
            "sglang.srt.layers.attention.dsv4.metadata.plan_indexer_row_chunks",
            return_value=3,
        ):
            chunked = PagedIndexerMetadata(
                page_size=256,
                compressed_page_size=page,
                page_table=table[:4],
                compressed_seq_lens=lens[:4],
                use_topk_v2=False,
                force_deep_gemm_metadata=True,
                compress_ratio=1,
                request_indices=ids[:4],
                rows_per_request=2,
            )
        self.assertEqual(chunked.rows_per_chunk, 2)
        pieces = []
        for rows, plan in chunked.row_chunks():
            pieces.append(
                deep_gemm_fp4_paged_mqa_logits(
                    (q[rows], sf[rows]),
                    kv,
                    weights[rows],
                    lens[rows],
                    table[rows],
                    plan,
                    width,
                    bf16=True,
                    indices=ids[rows],
                )
            )
        merged = torch.cat(pieces)
        torch.testing.assert_close(
            merged[valid[:4]], reference[:4][valid[:4]], rtol=0, atol=0
        )


if __name__ == "__main__":
    unittest.main()

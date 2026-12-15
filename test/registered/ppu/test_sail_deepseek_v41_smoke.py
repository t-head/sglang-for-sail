# SPDX-License-Identifier: Apache-2.0
"""Single-GPU PPU kernel smoke test for SAIL DeepSeek-V4.1 operators."""

from __future__ import annotations

import unittest

import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=300, suite="extra-test-1-gpu-ppu")


class TestSailDeepseekV41Smoke(CustomTestCase):
    """Fast 1-GPU PPU regression smoke tests for DeepSeek-V4.1 kernels."""

    @classmethod
    def setUpClass(cls):
        if not is_sail() or not torch.cuda.is_available():
            raise unittest.SkipTest("SAIL PPU device required.")

    def test_topk_v2_bf16_ragged_and_fp32_candidates(self):
        from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
            candidate_block_ids,
        )
        from sglang.kernels.ops.attention.dsv4.topk import (
            topk_transform_candidates,
            topk_transform_ragged_v2,
        )

        device = "cuda"
        rows, width, topk = 4, 256, 16
        seq_lens = torch.tensor([64, 128, 192, 256], dtype=torch.int32, device=device)
        zero_offsets = torch.zeros_like(seq_lens)

        # Verify BF16 JIT module compiles and runs without candidate-block errors.
        bf16_scores = torch.randn((rows, width), dtype=torch.bfloat16, device=device)
        bf16_out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        topk_transform_ragged_v2(
            bf16_scores.clone(),
            seq_lens,
            out_offsets=zero_offsets,
            out_indices=bf16_out,
        )
        for r in range(rows):
            ref = torch.topk(bf16_scores[r, : seq_lens[r]].float(), topk).indices
            got = bf16_out[r].to(torch.int64)
            self.assertEqual(set(got.tolist()), set(ref.tolist()))

        # Verify FP32 two-level candidate block selection + candidate top-k.
        fp32_scores = torch.randn((rows, width), dtype=torch.float32, device=device)
        nblocks = (seq_lens + 7) // 8
        blocks = candidate_block_ids(fp32_scores, seq_lens, nblocks, topk + 1)
        cand_out = torch.empty((rows, topk), dtype=torch.int32, device=device)
        topk_transform_candidates(
            fp32_scores,
            seq_lens,
            blocks,
            out_offsets=zero_offsets,
            out_indices=cand_out,
        )
        for r in range(rows):
            ref = torch.topk(fp32_scores[r, : seq_lens[r]], topk).indices
            got = cand_out[r].to(torch.int64)
            self.assertEqual(set(got.tolist()), set(ref.tolist()))

    def test_dequantize_k_cache_paged_handles_negative_sentinel(self):
        from sglang.kernels.ops.kvcache.dsv4_dequant import (
            dequantize_k_cache_paged_cuda,
            dequantize_k_cache_paged_v2_cuda,
        )

        device = "cuda"
        page_size = 64
        num_pages = 2
        bytes_per_page = page_size * 584  # page_size * (576 data + 8 scales)
        k_cache = torch.full(
            (num_pages, bytes_per_page), 0x3C, dtype=torch.uint8, device=device
        )
        # Include -1 sentinel entries in page_table alongside valid slots.
        page_table = torch.tensor([0, -1, 1, -1], dtype=torch.int32, device=device)
        out_v1 = torch.ones((4, 1, 512), dtype=torch.bfloat16, device=device)
        out_v2 = torch.ones((4, 1, 512), dtype=torch.bfloat16, device=device)

        dequantize_k_cache_paged_cuda(out_v1, k_cache, page_table, page_size)
        dequantize_k_cache_paged_v2_cuda(out_v2, k_cache, page_table, page_size)
        self.assertTrue(torch.all(out_v1[1] == 0))
        self.assertTrue(torch.all(out_v1[3] == 0))
        self.assertTrue(torch.all(out_v2[1] == 0))
        self.assertTrue(torch.all(out_v2[3] == 0))
        torch.testing.assert_close(out_v1[0], out_v2[0])
        torch.testing.assert_close(out_v1[2], out_v2[2])

    def test_store_index_k_norm_rope_skips_non_positive_loc(self):
        from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
            INDEX_K_SLOT_BYTES,
            store_index_k_norm_rope_fp4,
        )
        from sglang.srt.hardware_backend.sail.dsv4.int8_indexer import (
            store_index_k_norm_rope_int8,
        )

        device = "cuda"
        page_size = 64
        rows = 3
        x = torch.randn((rows, 128), dtype=torch.bfloat16, device=device)
        norm_w = torch.ones(128, dtype=torch.bfloat16, device=device)
        freqs = torch.ones((rows, 32), dtype=torch.complex64, device=device)
        loc = torch.tensor([-1, 0, 5], dtype=torch.int32, device=device)

        fp4_cache = torch.full(
            (2, page_size * INDEX_K_SLOT_BYTES), 0x5A, dtype=torch.uint8, device=device
        )
        store_index_k_norm_rope_fp4(
            x, norm_w, 1e-6, freqs, 64, loc=loc, cache=fp4_cache
        )
        # Slot 0 payload and scales must remain untouched (0x5A).
        self.assertTrue(torch.all(fp4_cache[0, :64] == 0x5A))
        self.assertTrue(
            torch.all(fp4_cache[0, page_size * 64 : page_size * 64 + 4] == 0x5A)
        )
        # Valid slot 5 must be written.
        self.assertFalse(torch.all(fp4_cache[0, 5 * 64 : 6 * 64] == 0x5A))

        int8_cache = torch.full(
            (2, page_size * 132), 0x5A, dtype=torch.uint8, device=device
        )
        store_index_k_norm_rope_int8(
            x, norm_w, 1e-6, freqs, 64, loc=loc, cache=int8_cache
        )
        self.assertTrue(torch.all(int8_cache[0, :128] == 0x5A))
        self.assertTrue(
            torch.all(int8_cache[0, page_size * 128 : page_size * 128 + 4] == 0x5A)
        )
        self.assertFalse(torch.all(int8_cache[0, 5 * 128 : 6 * 128] == 0x5A))


if __name__ == "__main__":
    unittest.main()

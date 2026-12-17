"""PPU regression for presorted BF16 source blocks and physical page mapping."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax_topk_blocks,
    candidate_blocks_presorted,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import sort_candidate_blocks
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

_PAD = torch.iinfo(torch.int32).max


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires PPU")
@pytest.mark.parametrize("page_size", (8, 128))
def test_presorted_blocks_and_page_mapping(page_size):
    # Include a long row with ties at the cutoff, a partial newest block, a
    # short row that retains every block, and an entirely padded row.
    width, topk = 131072, 2048
    logits = torch.zeros((4, width), dtype=torch.bfloat16, device="cuda")
    logits[0, :8192] = 1
    logits[1].fill_(float("-inf"))
    lens = torch.tensor([width, 40001, 9, 0], dtype=torch.int32, device="cuda")
    nblocks = (lens + 7) // 8
    if not candidate_blocks_presorted(logits):
        pytest.skip("requires the PPU DeepSelect wheel")

    old = amax_topk_blocks(logits, lens, nblocks, topk)
    blocks = amax_topk_blocks(logits, lens, nblocks, topk, presorted=True)
    logical_pages = torch.arange(width // page_size, dtype=torch.int32, device="cuda")
    page_table = (2 * logical_pages.flip(0) + 1).repeat(4, 1)
    original_blocks = blocks.clone()
    pages = sort_candidate_blocks(blocks, lens, page_table, page_size, pre_sorted=True)
    torch.testing.assert_close(blocks, original_blocks)

    blocks_per_page = page_size // 8
    for row, length in enumerate(lens.tolist()):
        count = min(topk, (length + 7) // 8)
        ids = blocks[row, :count]
        assert (blocks[row, count:] == _PAD).all()
        assert (pages[row, count:] == _PAD).all()
        if not count:
            continue
        assert (ids[1:] > ids[:-1]).all()
        assert (ids >= 0).all()
        assert ids[-1].item() == (length - 1) // 8
        expected = (
            page_table[row, ids.long() // blocks_per_page] * blocks_per_page
            + ids % blocks_per_page
        )
        torch.testing.assert_close(pages[row, :count], expected)

        maxima = (
            torch.nn.functional.pad(
                logits[row, :length].float(), (0, -length % 8), value=float("-inf")
            )
            .view(-1, 8)
            .amax(dim=-1)
        )
        maxima[-1] = float("inf")
        torch.testing.assert_close(
            maxima[ids.long()].sort().values,
            maxima[old[row, :count].long()].sort().values,
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

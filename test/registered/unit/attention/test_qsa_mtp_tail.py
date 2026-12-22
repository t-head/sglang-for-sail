import sys

import pytest
import torch

from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_draft_tail_follows_valid_selection():
    shared = QSAMTPSharedSparseIndices(
        layer_ids=[7], num_requests=4, token_topk=2051, tail_width=4, device="cpu"
    )
    rows = torch.tensor([2, 1, 3])
    lengths = torch.tensor([4096, 4099, 2])
    frozen = torch.full((3, 2051), -1, dtype=torch.int32)
    frozen[:2, :2048] = torch.arange(2048)
    frozen[1, 2048:] = torch.arange(4096, 4099)
    frozen[2, :2] = torch.arange(2)
    shared.capture(frozen, rows, lengths, 7)
    for step in (1, 2, 4, 0):
        output = shared.lookup(rows.flip(0), lengths.flip(0) + step - 1, 7).flip(0)
        for row, prefix, length in zip(output, frozen, lengths):
            expected = torch.cat(
                (prefix[prefix >= 0], torch.arange(length, length + step))
            )
            assert torch.equal(row[: len(expected)], expected)
            assert (row[len(expected) :] == -1).all()


def test_uncaptured_draft_has_one_visible_slot():
    shared = QSAMTPSharedSparseIndices(
        layer_ids=[7], num_requests=2, token_topk=4, tail_width=2, device="cpu"
    )
    rows = shared.lookup(torch.tensor([0, shared.trash_row]), torch.tensor([0, 0]), 7)
    assert rows.tolist() == [[0, -1, -1, -1, -1, -1]] * 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

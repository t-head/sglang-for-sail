"""Order-preserving slot lookup for eager FA3 QSA prefill."""

import pytest
import torch

from sglang.kernels import select_kernel
from sglang.kernels.ops.attention.qsa.prefill_slots import resolve_qsa_physical_slots
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
    QwenSparseAttnMetadata,
)
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=15, suite="extra-test-1-gpu-ppu")

requires_890p = pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89, reason="requires a PPU-890P"
)


def test_qsa_prefill_fused_slot_mapping_checks_shapes():
    resolve = select_kernel("attention.resolve_qsa_physical_slots").load()
    assert resolve is resolve_qsa_physical_slots
    indices = torch.zeros(2, 3, dtype=torch.int32)
    lengths = torch.tensor([3], dtype=torch.int32)
    ids = torch.zeros(2, dtype=torch.int32)
    table = torch.arange(3, dtype=torch.int32)[None, :]
    with pytest.raises(ValueError, match="top-k rows"):
        resolve(indices, lengths, ids[:1], table)
    with pytest.raises(ValueError, match="non-empty slot table"):
        resolve(indices, lengths, ids, table[:, :0])
    assert resolve(indices[:0], lengths, ids[:0], table).shape == (0, 3)
    assert resolve(indices[:, :0], lengths, ids, table).shape == (2, 0)


@requires_890p
@pytest.mark.parametrize("strided", [False, True])
def test_qsa_prefill_fused_slot_mapping_matches_reference(strided):
    device = "cuda"
    indices = torch.arange(-2, 2049, dtype=torch.int32, device=device).repeat(4, 1)
    indices[:, 4] = 0
    table = torch.tensor(
        [[7, 1, 0, 5], [10, -1, 3, 6], [9, 4, 2, 8]],
        dtype=torch.int32,
        device=device,
    )
    if strided:
        indices = indices.T.contiguous().T
        table = table.T.contiguous().T
    lengths = torch.tensor([2, 2051, 0], dtype=torch.int64, device=device)
    sequence_ids = torch.tensor([1, 0, 2, 1], dtype=torch.int32, device=device)
    if strided:
        lengths = lengths.repeat_interleave(2)[::2]
        sequence_ids = sequence_ids.repeat_interleave(3)[::3]
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=lengths,
        token_to_batch_idx=sequence_ids,
        token_slot_table=table,
        indexer_metadata=None,
    )
    expected = QwenSparseAttnBackend()._logical_to_physical(indices, metadata)
    actual = resolve_qsa_physical_slots(indices, lengths, sequence_ids, table)
    assert actual.dtype == torch.int32 and actual.is_contiguous()
    assert torch.equal(actual, expected)


@requires_890p
@pytest.mark.parametrize("width", [1, 2, 4, 8, 15, 16, 17])
def test_qsa_prefill_slots_mask_invalid_sequence_ids(width):
    indices = torch.arange(width, device="cuda").expand(3, -1)
    lengths = torch.tensor([3], dtype=torch.int32, device="cuda")
    ids = torch.tensor([-1, 0, 1], dtype=torch.int64, device="cuda")
    table = torch.tensor([[5, -7]], dtype=torch.int64, device="cuda")
    slots = resolve_qsa_physical_slots(indices, lengths, ids, table)
    valid_row = [5, -7, -7][:width] + [-1] * max(0, width - 3)
    assert slots.tolist() == [[-1] * width, valid_row, [-1] * width]


@requires_890p
def test_qsa_fused_slots_long_prefill_matches_reference():
    device = "cuda"
    rows_per_request = 4096
    table_width = 131072
    lengths = torch.tensor([100000, table_width], dtype=torch.int32, device=device)
    sequence_ids = torch.arange(2, dtype=torch.int32, device=device).repeat_interleave(
        rows_per_request
    )
    table = torch.arange(2 * table_width, dtype=torch.int32, device=device).reshape(
        2, table_width
    )
    columns = torch.arange(2051, dtype=torch.int32, device=device)
    row_lengths = lengths.index_select(0, sequence_ids.long())
    row_offsets = torch.arange(sequence_ids.numel(), dtype=torch.int32, device=device)
    positions = row_lengths - rows_per_request + row_offsets % rows_per_request
    indices = positions[:, None] - columns * 41
    indices[:, -1] = -1
    indices[:, -2] = row_lengths
    indices[:, -3] = indices[:, 0]
    metadata = QwenSparseAttnMetadata(
        sequence_lengths=lengths,
        token_to_batch_idx=sequence_ids,
        token_slot_table=table,
        indexer_metadata=None,
    )
    expected = QwenSparseAttnBackend()._logical_to_physical(indices, metadata)
    actual = resolve_qsa_physical_slots(indices, lengths, sequence_ids, table)
    assert actual.dtype == torch.int32 and actual.is_contiguous()
    assert torch.equal(actual, expected)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

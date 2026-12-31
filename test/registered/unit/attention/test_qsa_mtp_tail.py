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


def test_qsa_mtp_draft_decode_rows_keep_valid_entries_first():
    # The packed K/V gather reads each row's valid entries as a prefix.
    state = QSAMTPSharedSparseIndices(
        layer_ids=[3], num_requests=3, token_topk=8, tail_width=4, device="cpu"
    )
    selection = torch.tensor(
        [[0, 1, 2, -1, -1, -1, -1, -1], [9, 2, 5, 7, 0, 4, 1, 3]], dtype=torch.int32
    )
    state.capture(selection, torch.tensor([0, 2]), torch.tensor([3, 10]), layer_id=3)

    rows = state.lookup(torch.tensor([0, 2]), torch.tensor([4, 11]), layer_id=3)

    assert rows.tolist() == [
        [0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 5, 7, 0, 4, 1, 3, 10, 11, -1, -1],
    ]


def test_fa3_decode_uses_sparse_lengths(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend

    calls = []

    def flash(**kwargs):
        calls.append(kwargs)
        return kwargs["q"]

    monkeypatch.setattr(backend, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: flash)
    slots = torch.full((2, 2055), -1, dtype=torch.int32)
    slots[0, :2049] = torch.arange(2049)
    slots[1, :2050] = torch.arange(2050)
    fake = SimpleNamespace(_logical_to_physical=lambda indices, meta: slots)
    meta = SimpleNamespace(
        sequence_lengths=torch.tensor([4097, 4098], dtype=torch.int32)
    )
    q = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(2050, 2, 256, dtype=q.dtype)
    slots[0, 2054] = slots[0, 1]
    slots[0, 1] = -1
    backend.QwenSparseAttnBackend._forward_fa3_qsa_sparse(
        fake,
        q,
        kv,
        kv,
        SimpleNamespace(scaling=1 / 16),
        meta,
        slots,
        torch.arange(3, dtype=torch.int32),
    )
    assert calls[0]["page_table"][0, 0, :2049].tolist() == [0, *range(2, 2049), 1]
    assert calls[0]["cache_seqlens"].dtype == torch.int32
    assert calls[0]["cache_seqlens"].tolist() == [2049, 2050]
    assert calls[0]["page_table"].shape == (2, 1, 2055)


def test_uncaptured_draft_has_one_visible_slot():
    shared = QSAMTPSharedSparseIndices(
        layer_ids=[7], num_requests=2, token_topk=4, tail_width=2, device="cpu"
    )
    rows = shared.lookup(torch.tensor([0, shared.trash_row]), torch.tensor([0, 0]), 7)
    assert rows.tolist() == [[0, -1, -1, -1, -1, -1]] * 2


def test_draft_reuse_refreshes_physical_slots_and_keeps_padding_separate(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend

    impl = backend.QwenSparseAttnBackend
    attn = object.__new__(impl)
    state = QSAMTPSharedSparseIndices(
        layer_ids=[7], num_requests=3, token_topk=4, tail_width=2, device="cpu"
    )
    attn._mtp_shared_sparse_indices = state
    req = torch.tensor([1, 2, 0])
    table = torch.arange(24, dtype=torch.int32).view(3, 8)
    table[0].zero_()
    meta = SimpleNamespace(
        token_to_batch_idx=torch.arange(3),
        row_req_pool_indices=req,
        req_to_token=table,
        sequence_lengths=torch.tensor([6, 3, 1], dtype=torch.int32),
    )
    batch = SimpleNamespace(
        spec_info=None,
        batch_size=3,
        req_pool_indices=req,
        extend_seq_lens=torch.tensor([1, 1, 0]),
    )
    extend = SimpleNamespace(get_seqlens_expanded=lambda: torch.tensor([5, 2]))
    selected = torch.tensor([[4, 1, 0, -1], [1, 0, -1, -1]], dtype=torch.int32)
    q = torch.zeros(3, 16, 256, dtype=torch.bfloat16)
    kv = torch.zeros(24, 2, 256, dtype=q.dtype)
    calls = []

    def flash(**kwargs):
        calls.append(kwargs)
        return kwargs["q"]

    monkeypatch.setattr(backend, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: flash)
    for ids in ([1, 2, 0], [2, 1, 0]):
        req.copy_(torch.tensor(ids))
        table[1:] = table[1:].roll(2, 1)
        attn._capture_mtp_sparse_indices_from_extend_lens(selected, batch, extend, 7)
        assert torch.equal(state.indices[0, state.trash_row, :4], selected[1])
        indices = state.lookup(req, meta.sequence_lengths - 1, 7)
        meta.token_slot_table = table[req]
        for meta.is_cuda_graph in (False, True):
            attn._forward_fa3_qsa_sparse(
                q,
                kv,
                kv,
                SimpleNamespace(scaling=1 / 16),
                meta,
                indices,
                torch.arange(4, dtype=torch.int32),
            )
            assert calls[-1]["cache_seqlens"].tolist() == [4, 3, 1]
            assert calls[-1]["page_table"][:, 0].tolist() == [
                table[ids[0], [4, 1, 0, 5]].tolist() + [-1, -1],
                table[ids[1], [1, 0, 2]].tolist() + [-1] * 3,
                [0] + [-1] * 5,
            ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

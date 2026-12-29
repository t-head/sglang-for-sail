"""Unit tests for ``combine_topk_swa_indices`` (DSV4 sparse prefill).

Checks the Triton kernel against a per-row torch reference:

1. ``test_trailing_extend_matches_reference``: the V4 layout, where the query
   rows are the trailing extend tokens of each request and every top-k entry
   inside the scanned prefix is valid.
2. ``test_negative_one_holes_are_kept``: ``-1`` entries inside the top-k prefix
   stay ``-1`` instead of being shifted by ``compressed_base``.
3. ``test_non_trailing_query_positions``: absolute ``query_pos`` that are not
   the trailing extend tokens, with a cross-chunk ``query_start_loc`` offset.
4. ``test_swa_only_layer``: ``topk == 0`` writes only the window.
5. ``test_reused_buffers_are_overwritten_whole``: the kernel is handed
   uninitialized and already-written buffers, so it must overwrite every row it
   is given rather than rely on a ``-1`` fill pass.
6. ``test_explicit_swa_indices``: caller-provided SWA indices and lengths,
   including ``-1`` holes inside the window.
7. ``test_full_width_topk512``: the widest combined row (``topk=512``, padded
   width 640) with ``-1`` holes at both ends of the top-k block.
8. ``test_layouts_keep_same_index_multiset``: both layouts emit the same
   per-row scanned length and the same sorted multiset of valid indices.

The compiled-device tests are parametrized over ``swa_first`` so the
``[window | top-k | -1]`` layout is checked against the same torch reference as
the default ``[top-k | window | -1]`` layout.
"""

import pytest
import torch

from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
    combine_topk_swa_indices,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_ppu_ci,
)

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: swa_first is enabled for SAIL MegaAttention, so cover the
# compiled kernel on the SAIL runtime as well.
register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="combine_topk_swa_indices requires CUDA"
)

DEVICE = "cuda"
WINDOW = 128
# flash_mla_sparse_fwd reads rows in 128-wide tiles; the combined width is
# padded to that multiple.
TOPK_ALIGNMENT = 128


def _i32(values):
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


def _reference(
    topk_indices,
    query_start_loc,
    query_pos,
    seq_lens,
    gather_lens,
    compressed_base,
    swa_base,
    window_size,
    compress_ratio,
    topk,
    swa_indices=None,
    swa_lengths=None,
    swa_first=False,
):
    num_tokens = topk_indices.shape[0]
    width = -(-(topk + window_size) // TOPK_ALIGNMENT) * TOPK_ALIGNMENT
    out = torch.full((num_tokens, width), -1, dtype=torch.int32, device=DEVICE)
    lens = torch.zeros(num_tokens, dtype=torch.int32, device=DEVICE)
    qsl = query_start_loc.tolist()
    base = qsl[0]
    for r in range(seq_lens.shape[0]):
        gather_start = int(seq_lens[r]) - int(gather_lens[r])
        for token_idx in range(qsl[r] - base, qsl[r + 1] - base):
            pos = int(query_pos[token_idx])
            topk_len = min((pos + 1) // compress_ratio, topk)
            swa_len = (
                int(swa_lengths[token_idx])
                if swa_indices is not None
                else min(pos + 1, window_size)
            )
            vals = topk_indices[token_idx, :topk_len]
            mapped_topk = torch.where(
                vals >= 0, vals + compressed_base[r], torch.full_like(vals, -1)
            )
            if swa_indices is not None:
                raw = swa_indices[token_idx, :swa_len]
                swa_vals = torch.where(
                    raw >= 0, raw + swa_base[r], torch.full_like(raw, -1)
                )
            else:
                window = torch.arange(swa_len, dtype=torch.int32, device=DEVICE)
                swa_vals = swa_base[r] + window + pos - swa_len + 1 - gather_start
            if swa_first:
                out[token_idx, :swa_len] = swa_vals
                out[token_idx, swa_len : swa_len + topk_len] = mapped_topk
            else:
                out[token_idx, :topk_len] = mapped_topk
                out[token_idx, topk_len : topk_len + swa_len] = swa_vals
            lens[token_idx] = topk_len + swa_len
    return out, lens


def _check(**kwargs):
    got_idx, got_lens = combine_topk_swa_indices(**kwargs)
    ref_idx, ref_lens = _reference(**kwargs)
    assert torch.equal(got_lens, ref_lens), (got_lens.tolist(), ref_lens.tolist())
    assert torch.equal(got_idx, ref_idx)


def _trailing_case(seq_lens, extend_lens, topk, compress_ratio, seed=0, pad_rows=0):
    """Rows are the trailing ``extend_lens[r]`` tokens of request ``r``, followed by
    ``pad_rows`` rows past the last request."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    query_pos = []
    for seq_len, extend_len in zip(seq_lens, extend_lens):
        query_pos.extend(range(seq_len - extend_len, seq_len))
    # Past the last request, so the kernel never reads these positions.
    query_pos.extend([0] * pad_rows)
    num_tokens = len(query_pos)
    topk_indices = torch.randint(
        0, 1 << 20, (num_tokens, topk), generator=gen, dtype=torch.int32
    ).to(DEVICE)
    starts = [0]
    for extend_len in extend_lens:
        starts.append(starts[-1] + extend_len)
    gather_lens = [min(s, e + WINDOW - 1) for s, e in zip(seq_lens, extend_lens)]
    return dict(
        topk_indices=topk_indices,
        query_start_loc=_i32(starts),
        query_pos=_i32(query_pos),
        seq_lens=_i32(seq_lens),
        gather_lens=_i32(gather_lens),
        compressed_base=_i32([1000 * r for r in range(len(seq_lens))]),
        swa_base=_i32([5000 + 300 * r for r in range(len(seq_lens))]),
        window_size=WINDOW,
        compress_ratio=compress_ratio,
        topk=topk,
    )


@pytest.mark.parametrize("swa_first", [False, True])
@pytest.mark.parametrize("compress_ratio", [1, 2, 4, 128])
@pytest.mark.parametrize(
    "seq_lens, extend_lens",
    [([96, 144], [3, 2]), ([7, 300, 1000], [7, 130, 5]), ([1], [1])],
)
def test_trailing_extend_matches_reference(
    seq_lens, extend_lens, compress_ratio, swa_first
):
    _check(
        **_trailing_case(seq_lens, extend_lens, topk=64, compress_ratio=compress_ratio),
        swa_first=swa_first,
    )


@pytest.mark.parametrize("swa_first", [False, True])
def test_negative_one_holes_are_kept(swa_first):
    case = _trailing_case([512, 640], [4, 4], topk=64, compress_ratio=4)
    topk_indices = case["topk_indices"]
    # Holes inside the scanned prefix (every row scans the full top-k here).
    topk_indices[:, 0] = -1
    topk_indices[:, 5] = -1
    topk_indices[3, 10:20] = -1
    _check(**case, swa_first=swa_first)
    got_idx, got_lens = combine_topk_swa_indices(**case, swa_first=swa_first)
    # In the swa-first layout the top-k block starts after the full window.
    offset = WINDOW if swa_first else 0
    assert (got_idx[:, offset] == -1).all()
    assert (got_idx[:, offset + 5] == -1).all()
    assert (got_idx[3, offset + 10 : offset + 20] == -1).all()
    if swa_first:
        assert (got_idx[:, :WINDOW] >= 0).all()
    # The scanned prefix still counts the holes.
    assert int(got_lens[0]) == 64 + WINDOW


@pytest.mark.parametrize("swa_first", [False, True])
def test_non_trailing_query_positions(swa_first):
    # Two requests; each rank of a two-way interleave holds every other row of
    # the extend, so the query positions are not the trailing tokens. The
    # query_start_loc carries a cross-chunk offset that the kernel rebases.
    seq_lens = [96, 144]
    extend_lens = [6, 4]
    query_pos = [90, 92, 94, 140, 142]
    starts = [10, 13, 15]
    num_tokens = len(query_pos)
    topk = 32
    topk_indices = torch.arange(
        num_tokens * topk, dtype=torch.int32, device=DEVICE
    ).view(num_tokens, topk)
    gather_lens = [min(s, e + WINDOW - 1) for s, e in zip(seq_lens, extend_lens)]
    _check(
        topk_indices=topk_indices,
        query_start_loc=_i32(starts),
        query_pos=_i32(query_pos),
        seq_lens=_i32(seq_lens),
        gather_lens=_i32(gather_lens),
        compressed_base=_i32([0, 24]),
        swa_base=_i32([48, 181]),
        window_size=WINDOW,
        compress_ratio=4,
        topk=topk,
        swa_first=swa_first,
    )


@pytest.mark.parametrize("swa_first", [False, True])
def test_reused_buffers_are_overwritten_whole(swa_first):
    """Callers hand the kernel uninitialized or already-written buffers, so every
    row it is given must be overwritten in full. A row that keeps part of an
    earlier call's longer selection, or a row past the last request that keeps
    anything at all, is a stale index attention would read as live."""
    width = -(-(64 + WINDOW) // TOPK_ALIGNMENT) * TOPK_ALIGNMENT
    # Long selections first: every row fills 64 + WINDOW entries.
    wide = _trailing_case([512, 640], [8, 8], topk=64, compress_ratio=4)
    num_tokens = wide["topk_indices"].shape[0]
    out_indices = torch.empty((num_tokens, width), dtype=torch.int32, device=DEVICE)
    out_lens = torch.empty(num_tokens, dtype=torch.int32, device=DEVICE)

    # An uninitialized buffer is poison, not -1.
    out_indices.fill_(1 << 30)
    out_lens.fill_(1 << 30)
    got_idx, got_lens = combine_topk_swa_indices(
        **wide, out_indices=out_indices, out_lens=out_lens, swa_first=swa_first
    )
    assert got_idx.data_ptr() == out_indices.data_ptr()
    ref_idx, ref_lens = _reference(**wide, swa_first=swa_first)
    assert torch.equal(got_lens, ref_lens)
    assert torch.equal(got_idx, ref_idx)
    assert int(got_lens[0]) == 64 + WINDOW

    # Same buffers, now holding the first call's output: shorter selections, a
    # zero-length request, and rows past the last request.
    narrow = _trailing_case(
        [20, 36, 48], [2, 0, 3], topk=64, compress_ratio=4, pad_rows=num_tokens - 5
    )
    assert narrow["topk_indices"].shape[0] == num_tokens
    got_idx, got_lens = combine_topk_swa_indices(
        **narrow, out_indices=out_indices, out_lens=out_lens, swa_first=swa_first
    )
    ref_idx, ref_lens = _reference(**narrow, swa_first=swa_first)
    assert torch.equal(got_lens, ref_lens), (got_lens.tolist(), ref_lens.tolist())
    assert torch.equal(got_idx, ref_idx)
    # The shorter rows and the padding rows must not keep the first call's tails.
    assert int(got_lens[0]) < 64 + WINDOW
    assert (got_lens[5:] == 0).all()
    assert (got_idx[5:] == -1).all()


@pytest.mark.parametrize("swa_first", [False, True])
def test_swa_only_layer(swa_first):
    case = _trailing_case([200, 50], [2, 2], topk=0, compress_ratio=4)
    case["topk_indices"] = torch.zeros((4, 1), dtype=torch.int32, device=DEVICE)
    _check(**case, swa_first=swa_first)
    _, got_lens = combine_topk_swa_indices(**case, swa_first=swa_first)
    assert got_lens.tolist() == [WINDOW, WINDOW, 49, 50]


@pytest.mark.parametrize("swa_first", [False, True])
def test_explicit_swa_indices(swa_first):
    case = _trailing_case([200, 150], [3, 2], topk=64, compress_ratio=4)
    num_tokens = case["topk_indices"].shape[0]
    swa_indices = torch.arange(WINDOW, dtype=torch.int32, device=DEVICE).repeat(
        num_tokens, 1
    )
    swa_indices[:, :3] = -1
    case["swa_indices"] = swa_indices
    case["swa_lengths"] = torch.tensor(
        [min(int(p) + 1, WINDOW) for p in case["query_pos"].tolist()],
        dtype=torch.int32,
        device=DEVICE,
    )
    _check(**case, swa_first=swa_first)
    got_idx, _ = combine_topk_swa_indices(**case, swa_first=swa_first)
    # The window holes stay at the start of the window block in either layout.
    for row in range(num_tokens):
        pos = int(case["query_pos"][row])
        topk_len = min((pos + 1) // 4, 64)
        start = 0 if swa_first else topk_len
        assert (got_idx[row, start : start + 3] == -1).all()


@pytest.mark.parametrize("swa_first", [False, True])
def test_full_width_topk512(swa_first):
    case = _trailing_case([1025], [2], topk=512, compress_ratio=2)
    case["topk_indices"][0, 0] = -1
    case["topk_indices"][0, 511] = -1
    _check(**case, swa_first=swa_first)
    got_idx, got_lens = combine_topk_swa_indices(**case, swa_first=swa_first)
    assert got_idx.shape == (2, 640)
    assert (got_lens == 640).all()
    topk_offset = WINDOW if swa_first else 0
    assert got_idx[0, topk_offset] == -1
    assert got_idx[0, topk_offset + 511] == -1
    window_offset = 0 if swa_first else 512
    swa_base = int(case["swa_base"][0])
    gather_start = int(case["seq_lens"][0] - case["gather_lens"][0])
    for row, pos in enumerate((1023, 1024)):
        start = swa_base + pos - WINDOW + 1 - gather_start
        assert torch.equal(
            got_idx[row, window_offset : window_offset + WINDOW],
            torch.arange(start, start + WINDOW, dtype=torch.int32, device=DEVICE),
        )


@pytest.mark.parametrize(
    "seq_lens, extend_lens, topk, compress_ratio",
    [
        ([512, 1024], [2, 3], 128, 2),
        ([300, 40], [4, 2], 64, 1),
        ([200, 50], [2, 2], 0, 4),
    ],
)
def test_layouts_keep_same_index_multiset(seq_lens, extend_lens, topk, compress_ratio):
    case = _trailing_case(
        seq_lens, extend_lens, topk=topk, compress_ratio=compress_ratio
    )
    if topk == 0:
        num_tokens = case["query_pos"].shape[0]
        case["topk_indices"] = torch.zeros(
            (num_tokens, 1), dtype=torch.int32, device=DEVICE
        )
    _check(**case, swa_first=True)
    _check(**case, swa_first=False)
    first_idx, first_lens = combine_topk_swa_indices(**case, swa_first=True)
    default_idx, default_lens = combine_topk_swa_indices(**case, swa_first=False)
    assert torch.equal(first_lens, default_lens)
    for row in range(first_idx.shape[0]):
        length = int(first_lens[row])
        assert (first_idx[row, length:] == -1).all()
        assert (default_idx[row, length:] == -1).all()
        assert sorted(v for v in first_idx[row, :length].tolist() if v >= 0) == sorted(
            v for v in default_idx[row, :length].tolist() if v >= 0
        )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))

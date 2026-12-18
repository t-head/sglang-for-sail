from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

_DRAFT_TOPK1_BLOCK = 8192


@triton.jit
def _draft_topk1_partial_argmax_kernel(
    logits,
    partial_vals,
    partial_indices,
    logits_row_stride,
    vocab_size: tl.constexpr,
    num_splits: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # int64 row base: row * stride overflows int32 once bs * vocab reaches 2^31.
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    offsets = split * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < vocab_size
    vals = tl.load(
        logits + row * logits_row_stride + offsets,
        mask=mask,
        other=-float("inf"),
    ).to(tl.float32)
    # Keep NaNs on valid lanes from selecting the masked tail.
    vals = tl.where(vals == vals, vals, -1e30)

    max_val = tl.max(vals, axis=0)
    local_index = tl.argmax(vals, axis=0)
    out_offset = row * num_splits + split
    tl.store(partial_vals + out_offset, max_val)
    tl.store(partial_indices + out_offset, split * BLOCK + local_index)


@triton.jit
def _draft_topk1_finalize_kernel(
    partial_vals,
    partial_indices,
    topk_p,
    topk_index,
    positions,
    draft_tokens,
    draft_tokens_stride,
    draft_token_column,
    num_splits: tl.constexpr,
    WRITE_DRAFT_TOKEN: tl.constexpr,
    ADVANCE_POSITIONS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < num_splits
    vals = tl.load(
        partial_vals + row * num_splits + offsets,
        mask=mask,
        other=-float("inf"),
    )

    split = tl.argmax(vals, axis=0)
    index = tl.load(partial_indices + row * num_splits + split).to(tl.int64)
    tl.store(topk_index + row, index)
    tl.store(topk_p + row, 1.0)
    if WRITE_DRAFT_TOKEN:
        tl.store(draft_tokens + row * draft_tokens_stride + draft_token_column, index)

    if ADVANCE_POSITIONS:
        position = tl.load(positions + row)
        tl.store(positions + row, position + 1)


def draft_topk1_postprocess(
    next_token_logits: torch.Tensor,
    positions: torch.Tensor | None = None,
    draft_tokens: torch.Tensor | None = None,
    draft_token_column: int = 0,
):
    """Argmax draft logits for topk=1, optionally advancing positions.

    PyTorch eager argmax reduces each row with too little parallelism for the
    GLM/DSV4 vocab widths in CUDA graph replay. This split reduction exposes
    the vocab dimension across CTAs, then finalizes one token per row.

    If ``draft_tokens`` is given, the finalize kernel also stores the argmax
    into ``draft_tokens[:, draft_token_column]``, mutating the caller-owned
    buffer in place. ``topk_p`` is returned as constant 1.0: topk=1 drafting
    is greedy and the chain probabilities are unused downstream.
    """
    assert next_token_logits.ndim == 2
    assert next_token_logits.stride(1) == 1
    if positions is not None:
        assert positions.ndim == 1
        assert positions.is_contiguous()
        assert positions.shape[0] == next_token_logits.shape[0]
        assert positions.device == next_token_logits.device
    write_draft_token = draft_tokens is not None
    if write_draft_token:
        assert draft_tokens.ndim == 2
        assert draft_tokens.dtype == torch.long
        assert draft_tokens.device == next_token_logits.device
        assert draft_tokens.shape[0] == next_token_logits.shape[0]
        assert draft_tokens.stride(1) == 1
        assert 0 <= draft_token_column < draft_tokens.shape[1]

    bs, vocab_size = next_token_logits.shape
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=next_token_logits.device)
    topk_index = torch.empty(
        (bs, 1), dtype=torch.int64, device=next_token_logits.device
    )
    if bs == 0:
        return topk_p, topk_index

    block = _DRAFT_TOPK1_BLOCK
    num_splits = triton.cdiv(vocab_size, block)
    partial_vals = torch.empty(
        (bs, num_splits), dtype=torch.float32, device=next_token_logits.device
    )
    partial_indices = torch.empty(
        (bs, num_splits), dtype=torch.int32, device=next_token_logits.device
    )

    _draft_topk1_partial_argmax_kernel[(bs, num_splits)](
        next_token_logits,
        partial_vals,
        partial_indices,
        next_token_logits.stride(0),
        vocab_size,
        num_splits,
        BLOCK=block,
        num_warps=8,
    )
    # Dummy operand for the disabled draft-token slot: the pointer must be
    # valid even though the kernel never dereferences it (gated off by
    # WRITE_DRAFT_TOKEN).
    _draft_topk1_finalize_kernel[(bs,)](
        partial_vals,
        partial_indices,
        topk_p,
        topk_index,
        positions if positions is not None else topk_index,
        draft_tokens if write_draft_token else topk_index,
        draft_tokens.stride(0) if write_draft_token else 0,
        draft_token_column,
        num_splits,
        WRITE_DRAFT_TOKEN=write_draft_token,
        ADVANCE_POSITIONS=positions is not None,
        BLOCK=triton.next_power_of_2(num_splits),
        num_warps=1,
    )
    return topk_p, topk_index


def draft_topk1_argmax_only(next_token_logits: torch.Tensor):
    """Select top-k=1 without mutating caller-owned positions."""
    # The upstream finalizer always advances positions. Draft-extend has already
    # consumed its positions, so absorb that side effect in a discarded buffer.
    scratch_positions = torch.zeros(
        next_token_logits.shape[0],
        dtype=torch.long,
        device=next_token_logits.device,
    )
    return draft_topk1_postprocess(next_token_logits, scratch_positions)


@triton.jit
def _draft_prob_max_tiles(
    probs,
    values,
    indices,
    WIDTH: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(probs + row * WIDTH + cols, cols < WIDTH, other=-float("inf"))
    maximum = tl.max(x, 0)
    # A softmax row containing NaNs is entirely NaN; torch.max returns index zero.
    index = tl.min(tl.where((x == maximum) | (x != x), cols, 2147483647), 0)
    slot = row * TILES + tile
    tl.store(
        values + slot,
        tl.load(probs + row * WIDTH + index, index < WIDTH, other=-float("inf")),
    )
    tl.store(indices + slot, index)


@triton.jit
def _draft_prob_max_and_rotate(
    values,
    indices,
    out_p,
    out_i,
    tokens,
    starts,
    lengths,
    selected,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
    ROTATE: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.arange(0, BLOCK)
    v = tl.load(values + row * TILES + tile, tile < TILES, other=-float("inf"))
    i = tl.load(indices + row * TILES + tile, tile < TILES, other=2147483647)
    max_p = tl.max(v, 0)
    index = tl.min(tl.where((v == max_p) | (v != v), i, 2147483647), 0)
    tl.store(
        out_p + row, tl.where(tl.max((v != v).to(tl.int32), 0), float("nan"), max_p)
    )
    tl.store(out_i + row, index)
    if ROTATE > 0:
        start = tl.load(starts + row)
        length = tl.load(lengths + row)
        col = tl.arange(0, ROTATE)
        shift = col + 1 < length
        next_ids = tl.load(tokens + start + col + 1, shift, other=0)
        tl.debug_barrier()
        tl.store(tokens + start + col, next_ids, shift)
        tl.debug_barrier()
        if length > 0:
            tl.store(tokens + tl.load(selected + row), index)


@cache_once
def _step5_draft_softmax_module():
    return load_jit(
        "step5_draft_softmax_top1",
        cuda_files=["speculative/step5_draft_top1.cuh"],
        cuda_wrappers=[("run", "step5_draft::run")],
    )


def _step5_draft_softmax_top1(logits, rotation):
    rows = logits.shape[0]
    tiles = logits.new_empty((rows, 32, 4))
    sums = logits.new_empty((rows, 32))
    probs = logits.new_empty((rows, 1))
    indices = torch.empty_like(probs, dtype=torch.int64)
    buffers = rotation if rotation is not None else (indices,) * 4
    _step5_draft_softmax_module().run(
        logits, tiles, sums, probs, indices, *buffers, rotation is not None
    )
    return probs, indices


def step5_draft_top1_ppu(logits, *, rotation=None):
    """Preserve FP32 softmax ties and probabilities, optionally rotating the next draft input."""
    # The exact sum follows this SAIL PyTorch build's 1024-lane FP32 softmax.
    # Keep the probability-domain path for other builds and layouts.
    if (
        torch.version.git_version == "32d1fa953f5093e08a0cfb1d0591f91701626e4c"
        and logits.shape[1] == 128815
        and logits.shape[0] in (1, 2, 4, 8)
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and (
            rotation is None
            or (
                rotation[0].dtype == rotation[3].dtype == torch.int64
                and rotation[1].dtype == rotation[2].dtype == torch.int32
            )
        )
    ):
        return _step5_draft_softmax_top1(logits, rotation)

    probs = torch.softmax(logits, dim=-1)
    rows, width = probs.shape
    block = 2048
    tiles = triton.cdiv(width, block)
    values = probs.new_empty((rows, tiles))
    indices = torch.empty_like(values, dtype=torch.int32)
    out_p = probs.new_empty((rows, 1))
    out_i = torch.empty_like(out_p, dtype=torch.int64)
    _draft_prob_max_tiles[(rows, tiles)](
        probs, values, indices, width, tiles, block, num_warps=4
    )
    tokens, starts, lengths, selected = (
        rotation if rotation is not None else (out_i,) * 4
    )
    _draft_prob_max_and_rotate[(rows,)](
        values,
        indices,
        out_p,
        out_i,
        tokens,
        starts,
        lengths,
        selected,
        tiles,
        triton.next_power_of_2(tiles),
        8 if rotation is not None else 0,
        num_warps=1,
    )
    return out_p, out_i

"""Select the source indexer's token and candidate-block top-k from BF16 scores."""

import torch
import triton
import triton.language as tl

from .topk import topk_transform_bf16_small


@triton.jit
def _earlier_block_maxima(
    scores,
    lengths,
    maxima,
    earlier_counts,
    SCORE_STRIDE: tl.constexpr,
    MAX_STRIDE: tl.constexpr,
    TILE: tl.constexpr,
    CLIP_COUNTS: tl.constexpr = True,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    length = tl.load(lengths + row)
    earlier = tl.maximum(length - 1, 0) // 8
    if tile == 0:
        tl.store(
            earlier_counts + row, tl.minimum(earlier, 16384) if CLIP_COUNTS else earlier
        )
    if tile * TILE < earlier:
        block = tile * TILE + tl.arange(0, TILE)
        columns = block[:, None] * 8 + tl.arange(0, 8)[None, :]
        x = tl.load(
            scores + row * SCORE_STRIDE + columns,
            block[:, None] < earlier,
            -float("inf"),
        )
        tl.store(
            maxima + row * MAX_STRIDE + block,
            tl.max(x.to(tl.float32), 1),
            block < earlier,
        )


@triton.jit
def _gather_source_candidates(
    scores,
    lengths,
    page_table,
    selected,
    source_blocks,
    physical,
    compact,
    token_lengths,
    source_lengths,
    SCORE_STRIDE: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    SELECTED_STRIDE: tl.constexpr,
    SELECTED: tl.constexpr,
    PAGE: tl.constexpr,
    TILE: tl.constexpr,
    PUBLISH: tl.constexpr,
    ORDERED: tl.constexpr = False,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    slot = tile * TILE + tl.arange(0, TILE)
    length = tl.load(lengths + row)
    earlier = tl.maximum(length - 1, 0) // 8
    tail = tl.minimum(earlier, SELECTED - 1)
    if tile == 0:
        last_size = tl.where(length > 0, (length - 1) % 8 + 1, 0)
        source_tail = tl.minimum(earlier, 2047)
        tl.store(token_lengths + row, 8 * tail + last_size)
        if PUBLISH:
            tl.store(source_lengths + row, 8 * source_tail + last_size)
            if not ORDERED:
                # Each selector writes exactly its earlier slots. Pin the causal tail last.
                tl.store(source_blocks + row * 2048 + 2047, -1, source_tail < 2047)
                tl.store(
                    source_blocks + row * 2048 + source_tail,
                    tl.where(length > 0, earlier, -1),
                )

    block = tl.load(selected + row * SELECTED_STRIDE + slot, slot < tail, 0)
    block = tl.where(slot == tail, earlier, block)
    active = (slot <= tail) & (length > 0) & (block >= 0) & (block <= earlier)
    if ORDERED:
        # The selected IDs already occupy these slots. Each CTA owns disjoint slots.
        tl.store(
            source_blocks + row * 2048 + slot,
            tl.where(active, block, 2147483647),
            slot < SELECTED,
        )
    page = tl.load(page_table + row * PAGE_STRIDE + block // (PAGE // 8), active, 0)
    physical_block = page * (PAGE // 8) + block % (PAGE // 8)
    tl.store(
        physical + row * SELECTED + slot,
        tl.where(active, physical_block, 2147483647 if ORDERED else 0),
        slot < SELECTED,
    )
    columns = block[:, None] * 8 + tl.arange(0, 8)[None, :]
    x = tl.load(
        scores + row * SCORE_STRIDE + columns,
        active[:, None] & (columns < length),
        -float("inf"),
    )
    offsets = slot[:, None] * 8 + tl.arange(0, 8)[None, :]
    tl.store(compact + row * (8 * SELECTED) + offsets, x, slot[:, None] < SELECTED)


@triton.jit
def _merge_long_block_tail(
    maxima,
    lengths,
    selected,
    MAX_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    RESULT: tl.constexpr,
):
    row = tl.program_id(0)
    earlier = tl.maximum(tl.load(lengths + row) - 1, 0) // 8
    if earlier > 16384:
        # The first selector already retained the K strongest earlier blocks up to
        # 16384. Only the at most 2048 additional blocks can displace them.
        slot = tl.arange(0, TILE)
        head = tl.load(selected + row * OUT_STRIDE + slot, slot < K, 0)
        block = tl.where(slot < K, head, 16384 + slot - K)
        valid = (block >= 0) & (slot < K + earlier - 16384)
        value = tl.load(maxima + row * MAX_STRIDE + block, valid, -float("inf"))
        bits = value.to(tl.uint16, bitcast=True).to(tl.uint32)
        ordered = tl.where((bits & 0x8000) != 0, bits ^ 0xFFFF, bits ^ 0x8000)
        ranked = tl.where(valid, (ordered << 16) | block.to(tl.uint32), 0)
        best = tl.topk(ranked, RESULT)
        dst = tl.arange(0, RESULT)
        tl.store(
            selected + row * OUT_STRIDE + dst, (best & 0xFFFF).to(tl.int32), dst < K
        )


def _select_earlier(maxima, lengths, earlier_counts, page_zero, destination):
    rows, capacity = maxima.shape
    k = destination.shape[1]
    topk_transform_bf16_small(
        maxima[:, :16384], earlier_counts, page_zero, destination, 32768
    )
    if capacity > 16384:
        _merge_long_block_tail[(rows,)](
            maxima,
            lengths,
            destination,
            capacity,
            destination.stride(0),
            k,
            triton.next_power_of_2(k + capacity - 16384),
            triton.next_power_of_2(k),
            num_warps=8,
        )


def prepare_source_topk(
    scores: torch.Tensor,
    lengths: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    *,
    publish_blocks: bool = True,
    ordered_blocks: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None
]:
    """Return compact scores, their pool blocks and lengths, and the raw source blocks/lengths.

    A token discarded with its block cannot beat the maxima of 512 distinct retained
    blocks. Ties at the last selected value may be resolved by any equal-valued token.
    The newest block is always appended and its final partial group is masked.
    Ordered blocks are emitted with INT32_MAX padding alongside matching physical IDs.
    With publish_blocks=False the final two results are None.
    """
    rows, width = scores.shape
    capacity = max(8, triton.cdiv((width - 1) // 8, 8) * 8)
    assert (
        0 < capacity <= 18432 and page_size >= 8 and (page_size & (page_size - 1)) == 0
    )
    assert not ordered_blocks or (publish_blocks and width > 98304)
    peak_tile, gather_tile = 512, 64
    maxima = scores.new_empty((rows, capacity))
    earlier_counts = torch.empty_like(lengths)
    _earlier_block_maxima[(rows, triton.cdiv(capacity, peak_tile))](
        scores,
        lengths,
        maxima,
        earlier_counts,
        scores.stride(0),
        capacity,
        peak_tile,
        not ordered_blocks,
        num_warps=4,
    )

    # Page zero spans the whole maxima row, so the selector emits logical block indices.
    if ordered_blocks:
        from .ordered_block_topk_sail import select_ordered_blocks

        blocks = select_ordered_blocks(maxima, earlier_counts)
    else:
        page_zero = lengths.new_zeros((1, 1)).expand(rows, 1)
    if publish_blocks and not ordered_blocks:
        blocks = lengths.new_empty((rows, 2048))
        _select_earlier(maxima, lengths, earlier_counts, page_zero, blocks[:, :2047])
    if not publish_blocks or width <= 98304:
        count = 513
        selected = lengths.new_empty((rows, 520))
        _select_earlier(maxima, lengths, earlier_counts, page_zero, selected[:, :512])
    else:
        count, selected = 2048, blocks
    compact = scores.new_empty((rows, count * 8))
    physical = lengths.new_empty((rows, count))
    token_lengths = torch.empty_like(lengths)
    # The token-only specialization compiles out source-table accesses.
    if publish_blocks:
        source_lengths = torch.empty_like(lengths)
    else:
        source_lengths, blocks = token_lengths, selected
    _gather_source_candidates[(rows, triton.cdiv(count, gather_tile))](
        scores,
        lengths,
        page_table,
        selected,
        blocks,
        physical,
        compact,
        token_lengths,
        source_lengths,
        scores.stride(0),
        page_table.stride(0),
        selected.stride(0),
        count,
        page_size,
        gather_tile,
        publish_blocks,
        ordered_blocks,
        num_warps=4,
    )
    return (
        compact,
        physical,
        token_lengths,
        blocks if publish_blocks else None,
        source_lengths if publish_blocks else None,
    )

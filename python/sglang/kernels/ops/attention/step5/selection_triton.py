# SPDX-License-Identifier: Apache-2.0
"""Append the current Step5 region and optionally pack its addresses."""

import triton
import triton.language as tl


@triton.jit
def _canonicalize_zero(Scores, Out, N: tl.constexpr, BLOCK: tl.constexpr):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    bits = tl.load(Scores + offset, offset < N, other=0.0).to(tl.uint32, bitcast=True)
    # FlashInfer's radix ordering distinguishes signed zero. Preserve all other
    # bits, including subnormals, so numerical ties prefer the smaller region ID.
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    tl.store(Out + offset, bits.to(tl.float32, bitcast=True), offset < N)


def canonicalize_zero(scores, out):
    size = scores.numel()
    _canonicalize_zero[(triton.cdiv(size, 1024),)](scores, out, size, 1024, num_warps=4)


@triton.jit
def _scan_lengths(
    Positions, Requests, Offsets, Lengths, ROWS, WIDTH, BLOCK: tl.constexpr
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < ROWS
    position = tl.load(Positions + row, mask, other=0).to(tl.int64)
    request = tl.load(Requests + row, mask, other=0).to(tl.int64)
    # Region IDs are numbered by position, so slots past positions//8 hold
    # future regions and cannot win; a padding row scans nothing.
    length = tl.where(request > 0, position // 8, 0)
    tl.store(Offsets + row, tl.zeros([BLOCK], tl.int32), mask)
    tl.store(Lengths + row, tl.minimum(length, WIDTH).to(tl.int32), mask)


def scan_lengths(positions, row_to_req, meta, width):
    """Write per-row (ID offset, live region count) into the two halves of meta."""
    rows = positions.numel()
    offsets, lengths = meta[:rows], meta[rows:]
    _scan_lengths[(triton.cdiv(rows, 256),)](
        positions, row_to_req, offsets, lengths, rows, width, 256, num_warps=1
    )
    return offsets, lengths


@triton.jit
def _prepare_history_lengths(
    Positions, Requests, Lengths, ROWS: tl.constexpr, SKIP_SHORT: tl.constexpr
):
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    position = tl.load(Positions + row, row < ROWS, other=0)
    request = tl.load(Requests + row, row < ROWS, other=0)
    length = tl.where(request > 0, position // 8, 0)
    if SKIP_SHORT:
        length = tl.where(length > 512, length, 0)
    tl.store(Lengths + row, length, row < ROWS)


def prepare_history_lengths(positions, row_to_req, out, *, skip_short=False):
    rows = positions.numel()
    if rows:
        _prepare_history_lengths[(triton.cdiv(rows, 128),)](
            positions, row_to_req, out, rows, skip_short, num_warps=4
        )


@triton.jit
def _store_region(
    Packed, Starts, offset, physical, logical, active, mask, PLANAR: tl.constexpr
):
    if PLANAR:
        tl.store(Packed + offset, tl.where(active, physical // 8, -1), mask)
        tl.store(Starts + offset, tl.where(active, logical, -1), mask)
    else:
        word = ((physical // 8) << 32) | logical
        tl.store(Packed + offset, tl.where(active, word, -1), mask)


@triton.jit
def _pack_regions(
    Indices,
    Positions,
    Requests,
    Out,
    Counts,
    Mapping,
    Packed,
    Starts,
    Lengths,
    K: tl.constexpr,
    MAP_STRIDE: tl.constexpr,
    PACKED_WIDTH: tl.constexpr,
    SORT_HISTORY: tl.constexpr,
    DEEPSELECT: tl.constexpr,
    PLANAR: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lane = tl.arange(0, 512)
    position = tl.load(Positions + row).to(tl.int32)
    current = position // 8
    request = tl.load(Requests + row).to(tl.int64)
    live = request > 0
    count = tl.minimum(current, 512)
    if DEEPSELECT:
        ids = lane
        if live & (current > 512):
            # A NaN row receives a sentinel in slot zero. Keep a valid
            # sequential prefix for this row before looking up physical pages.
            first = tl.load(Indices + row * K)
            if (first >= 0) & (first < current):
                ids = tl.sort(tl.load(Indices + row * K + lane), descending=False)
    elif K > 0:
        ids = tl.load(Indices + row * K + lane, lane < K, other=2147483647).to(tl.int32)
        if SORT_HISTORY:
            # Radix scatter assigns slots with atomics. Short rows already
            # contain all historical IDs in order and need no sort.
            if live & (current > 512):
                ids = tl.sort(ids, descending=False)
    else:
        ids = lane
    result = tl.where(lane < count, ids, tl.where(lane == count, current, -1))
    tl.store(Out + row * 513 + lane, tl.where(live, result, -1))
    tl.store(Out + row * 513 + 512, tl.where(live & (count == 512), current, -1))
    tl.store(Counts + row, tl.where(live, count + 1, 0))

    if PACKED_WIDTH > 0:
        active = live & (lane <= count)
        logical = result.to(tl.int64) * 8
        physical = tl.load(
            Mapping + request * MAP_STRIDE + logical, active, other=0
        ).to(tl.int64)
        _store_region(
            Packed,
            Starts,
            row * PACKED_WIDTH + lane,
            physical,
            logical,
            active,
            lane < 512,
            PLANAR,
        )

        # The current region occupies slot 512 when all history slots are used.
        # Clear the remaining ABI padding for widths 513, 514 and 516 as well.
        tail = tl.arange(0, 4)
        active_tail = live & (count == 512) & (tail == 0)
        logical_tail = current.to(tl.int64) * 8
        physical_tail = tl.load(
            Mapping + request * MAP_STRIDE + logical_tail + tl.zeros((4,), tl.int64),
            active_tail,
            other=0,
        ).to(tl.int64)
        _store_region(
            Packed,
            Starts,
            row * PACKED_WIDTH + 512 + tail,
            physical_tail,
            logical_tail,
            active_tail,
            512 + tail < PACKED_WIDTH,
            PLANAR,
        )
        tl.store(Lengths + row, tl.where(live, position + 1, 0))


def launch(
    indices,
    positions,
    requests,
    out,
    counts,
    *,
    selected_k,
    req_to_token=None,
    packed=None,
    causal_lengths=None,
    sort_history=False,
    deepselect=False,
):
    planar = packed is not None and packed.ndim == 3
    _pack_regions[(out.shape[0],)](
        indices,
        positions,
        requests,
        out,
        counts,
        req_to_token,
        packed[0] if planar else packed,
        packed[1] if planar else None,
        causal_lengths,
        selected_k,
        req_to_token.stride(0) if packed is not None else 0,
        packed.shape[-1] if packed is not None else 0,
        sort_history,
        deepselect,
        planar,
        num_warps=1 if packed is not None and out.shape[0] >= 512 else 4,
    )

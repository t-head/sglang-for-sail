# SPDX-License-Identifier: Apache-2.0
"""Paged Step5 scoring over existing E4M3 compressed_index_keys."""

import functools

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

FP8_RESCALE = tl.constexpr(65536.0)


@triton.jit
def _e4m3_to_bf16(bits):
    """Decode E4M3FN bytes to BF16 with integer math (no native fp8 type).

    ``tl.float8e4nv`` is unavailable before sm89, so the portable Triton
    fallback reinterprets the compressed-index-key / query byte manually.
    The widening is exact: E4M3FN's 3 mantissa bits fit inside BF16's 7. The
    two NaN encodings (0x7F/0xFF) decode to +/-480, which never occurs for
    real index keys.
    """
    b = bits.to(tl.int32)
    sign = (b >> 7) & 1
    exp = (b >> 3) & 0xF
    man = (b & 0x7).to(tl.float32)
    mantissa = tl.where(exp == 0, man * 0.125, 1.0 + man * 0.125)
    exponent = tl.where(exp == 0, -6, exp - 7)
    scale = ((exponent + 127) << 23).to(tl.float32, bitcast=True)
    value = mantissa * scale
    value = tl.where(sign == 1, -value, value)
    return value.to(tl.bfloat16)


@triton.jit
def _decode_e4m3(bits, NATIVE_FP8: tl.constexpr):
    """E4M3FN byte to BF16: hardware widen on sm89+, integer math below it."""
    if NATIVE_FP8:
        return bits.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)
    return _e4m3_to_bf16(bits)


@functools.cache
def _native_fp8(device: torch.device) -> bool:
    """Whether this core has E4M3 hardware: the native cvt and the E4M3 MMA.

    ppu0015 (890P, 8.9) has both; ppu0010 (ZW810E, 8.0) has neither and takes the
    integer decoder plus the fp8e4b15 reading with its 2^16 rescale.
    """
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) >= (8, 9)
    )


def _fp8_indexer() -> bool:
    """Indexer operands: raw bytes for the fp8 MMA, decoded BF16 when off."""
    return envs.SGLANG_SAIL_STEP5_FP8_INDEXER.get()


@triton.jit
def _plus_zero(score):
    # FlashInfer's radix key orders floats by bit pattern, where -0.0 sorts below
    # +0.0; folding here keeps the tie-break on the region id without a copy pass.
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e4m3_bytes_to_fp8(bits, NATIVE_FP8: tl.constexpr):
    """E4M3FN raw bytes as the fp8 operand type this core's MMA accepts.

    Only used while ``FP8_INDEXER`` is on; the off path decodes to BF16 instead.
    """
    # One return: Triton records the taken static-if branch *and* any trailing
    # return, then rejects the two fp8 types when it unifies them.
    if NATIVE_FP8:
        operand = bits.to(tl.float8e4nv, bitcast=True)
    else:
        operand = bits.to(tl.float8e4b15, bitcast=True)
    return operand


@triton.jit
def _load_keys_tile(
    CompressedIndexKeys,
    ReqToToken,
    request,
    regions,
    valid,
    MAP_STRIDE: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Gather the contiguous [page, 8, 1, 256] index cache by physical region."""
    token = tl.load(
        ReqToToken + request.to(tl.int64) * MAP_STRIDE + regions.to(tl.int64) * 8,
        valid,
        other=0,
    ).to(tl.int64)
    channel = tl.arange(0, 256)
    return tl.load(
        CompressedIndexKeys + (token[None, :] // 8) * 256 + channel[:, None],
        valid[None, :],
        other=0,
    )


@triton.jit
def _live_extent(
    position,
    row_valid,
    request,
    BLOCK_R: tl.constexpr,
    REGIONS,
    CLEAR_FUTURE: tl.constexpr,
):
    """Live region count per row and the last tile any row of the group needs.

    A 1M graph capture has 4096 capacity tiles while a 60K request has about
    235 live tiles, so both modes stop at live history. The portable FlashInfer
    fallback (CLEAR_FUTURE) needs -inf past live to make a full-width top-k
    replay safe; ``launch`` covers that part of every row with the flat
    ``_wipe_scores`` pass instead of a per-tile full-width store.
    """
    live = tl.where(row_valid & (request > 0), tl.maximum(position // 8, 0), 0)
    max_live = tl.max(live, axis=0)
    last_tile = tl.minimum(tl.cdiv(max_live, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R))
    if not CLEAR_FUTURE:
        # Selecting every historical region does not consume region_scores.
        last_tile = tl.where(max_live <= 512, 0, last_tile)
    return live, max_live, last_tile


@triton.jit(
    do_not_specialize=("ROWS", "REGIONS"),
    do_not_specialize_on_alignment=("ROWS", "REGIONS"),
)
def _score_regions_ppu_opt(
    Q,
    W,
    CompressedIndexKeys,
    ReqToToken,
    RowToReq,
    Positions,
    Out,
    SpanStart,
    SpanEnd,
    HEADS: tl.constexpr,
    W_ROW: tl.constexpr,
    ROWS,
    MAP_STRIDE: tl.constexpr,
    REGIONS,
    BLOCK_R: tl.constexpr,
    GRID_TILES: tl.constexpr,
    CLEAR_FUTURE: tl.constexpr,
    EARLY_EXIT: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    MIXED: tl.constexpr,
    HAS_SPANS: tl.constexpr,
    NATIVE_FP8: tl.constexpr,
    FP8_INDEXER: tl.constexpr,
):
    """Score GROUP_ROWS rows together so they share one key-tile gather.

    Four differences from the original ``_score_regions``:
    1. key/query bytes go straight into the fp8 MMA instead of an element-wise
       software E4M3 decode (half of the instructions on the old path), unless
       ``FP8_INDEXER`` is off, which swaps in decoded BF16 operands;
    2. M = GROUP_ROWS * HEAD_BLOCK is filled with adjacent rows of the same
       request, so the key tile is reused inside the group and the gather count
       drops to 1/GROUP_ROWS;
    3. a tile that lies entirely past live skips gather/MMA; under CLEAR_FUTURE
       its -inf columns are pre-filled by ``_wipe_scores`` instead of being
       written full width by every tile;
    4. a CTA whose whole tile range lies past live returns before the query tile
       is loaded, so the fixed per-CTA cost is skipped together with the work.
       ``EARLY_EXIT`` enables that only when the launch can have an empty CTA;
       otherwise the bound is computed below the query load where the gather's
       latency hides it, and no CTA pays for a test that cannot fire.

    When the group spans several requests (a request boundary falls inside it)
    the kernel takes the per-row cold path. That path must store Out as soon as
    a row is done and must not accumulate a group-level (GROUP_ROWS, BLOCK_R)
    result in registers to avoid evicting the FP8 query tile.
    """
    # b15 stands for 2^-8 of the E4M3 value it encodes; e4nv and BF16 carry the
    # value itself, so they need no correction.
    fp8_rescale = 1.0
    if FP8_INDEXER:
        if not NATIVE_FP8:
            fp8_rescale = FP8_RESCALE
    group = tl.program_id(0).to(tl.int64)
    first_tile = tl.program_id(1)
    row_index = tl.arange(0, GROUP_ROWS)
    if HAS_SPANS:
        # Spans are cut from the per-request packed lengths, so every span holds
        # rows of one request and its length never exceeds GROUP_ROWS.
        row_base = tl.load(SpanStart + group).to(tl.int64)
        row_limit = tl.load(SpanEnd + group).to(tl.int64)
    else:
        row_base = group * GROUP_ROWS
        row_limit = ROWS
    rows = row_base + row_index
    row_valid = rows < row_limit
    # Keep padded lanes' addresses in bounds; the masks still zero their values.
    rows_safe = tl.minimum(rows, ROWS - 1)
    request = tl.load(RowToReq + rows_safe, row_valid, other=0)
    position = tl.load(Positions + rows_safe, row_valid, other=0)
    base_request = tl.max(request, axis=0)
    # Padding rows carry request slot zero, so they neither gather keys nor write
    # a live score; only the owned rows have to agree for the hot path.
    mixed = (request != base_request) & (request != 0) & row_valid
    uniform = tl.sum(mixed.to(tl.int32), axis=0) == 0

    if EARLY_EXIT:
        live, max_live, last_tile = _live_extent(
            position, row_valid, request, BLOCK_R, REGIONS, CLEAR_FUTURE
        )
        # Leave before the query tile is read: a CTA with no live tile writes
        # nothing, yet that tile is GROUP_ROWS * HEAD_BLOCK * 256 bytes (8KB at
        # group 8 / head block 4) plus its MMA operand staging. Whenever REGIONS
        # over-provisions live -- a decode step whose context is far below
        # capacity, or a replay with padded positions -- those CTA are the
        # majority and their prologue is the whole kernel.
        if first_tile >= last_tile:
            return

    matrix_row = tl.arange(0, GROUP_ROWS * HEAD_BLOCK)
    channel = tl.arange(0, 256)
    head_index = tl.arange(0, HEAD_BLOCK)
    head_index_safe = tl.where(head_index < HEADS, head_index, 0)
    query_row = row_base + matrix_row // HEAD_BLOCK
    head = matrix_row % HEAD_BLOCK
    # Head lanes past HEADS would address the next row (and past the tensor for
    # the last row), so clamp them; the mask below still zeroes their values.
    query_row_safe = tl.minimum(query_row, ROWS - 1)
    head_safe = tl.where(head < HEADS, head, 0)
    q_bits = tl.load(
        Q
        + (query_row_safe[:, None] * HEADS + head_safe[:, None]) * 256
        + channel[None, :],
        (query_row[:, None] < row_limit) & (head[:, None] < HEADS),
        other=0,
    )
    if FP8_INDEXER:
        query = _e4m3_bytes_to_fp8(q_bits, NATIVE_FP8)
    else:
        query = _decode_e4m3(q_bits, NATIVE_FP8)
    weights = (
        tl.load(
            W + rows_safe[:, None] * W_ROW + head_index_safe[None, :],
            row_valid[:, None] & (head_index[None, :] < HEADS) & (request[:, None] > 0),
            other=0.0,
        ).to(tl.float32)
        * WEIGHT_SCALE
    )
    if not EARLY_EXIT:
        # Every CTA of this launch has work, so the bound must not gate the query
        # load: computing it here lets the reduction overlap the gather latency,
        # which is why the long-prefill configuration keeps this order.
        live, max_live, last_tile = _live_extent(
            position, row_valid, request, BLOCK_R, REGIONS, CLEAR_FUTURE
        )

    for tile in range(first_tile, last_tile, GRID_TILES):
        regions = tile * BLOCK_R + tl.arange(0, BLOCK_R)
        in_range = regions < REGIONS
        # Under CLEAR_FUTURE the whole tile is written: lanes past live get -inf,
        # the same value ``_wipe_scores`` already laid down, so the duplicate
        # store is idempotent. Otherwise stop at the tile edge that holds this
        # row's live range, matching the original "never touch past live" extent
        # (live<=512 writes nothing).
        if CLEAR_FUTURE:
            written = in_range[None, :]
        else:
            row_tiles = tl.minimum(tl.cdiv(live, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R))
            row_tiles = tl.where(live <= 512, 0, row_tiles)
            # row_tiles is clamped by the tile count, so its right edge passes
            # REGIONS whenever the score width is not a multiple of BLOCK_R; those
            # -inf lanes would land on the next row's leading columns.
            written = in_range[None, :] & (
                regions[None, :] < (row_tiles * BLOCK_R)[:, None]
            )
        if uniform & (base_request > 0) & (tile * BLOCK_R < max_live):
            packed = _load_keys_tile(
                CompressedIndexKeys,
                ReqToToken,
                base_request,
                regions,
                in_range & (regions < max_live),
                MAP_STRIDE,
                BLOCK_R,
            )
            if FP8_INDEXER:
                keys = _e4m3_bytes_to_fp8(packed, NATIVE_FP8)
            else:
                keys = _decode_e4m3(packed, NATIVE_FP8)
            products = tl.dot(query, keys) * fp8_rescale
            weighted = tl.maximum(products, 0.0) * tl.reshape(
                weights, (GROUP_ROWS * HEAD_BLOCK, 1)
            )
            score = tl.sum(
                tl.reshape(weighted, (GROUP_ROWS, HEAD_BLOCK, BLOCK_R)), axis=1
            )
            score = tl.where(regions[None, :] < live[:, None], score, -float("inf"))
            tl.store(
                Out + rows_safe[:, None] * REGIONS + regions[None, :],
                _plus_zero(score),
                row_valid[:, None] & written,
            )
        elif MIXED:
            # The group spans several requests (a request boundary falls inside
            # it): the key tile cannot be shared, so do the work per row. Each
            # row stores Out as soon as it is done instead of accumulating a
            # group-level (G, B) result, which would evict the hot-path fp8
            # query tile. Keep only one row live.
            for r in tl.range(0, GROUP_ROWS, loop_unroll_factor=1):
                row = row_base + r
                row_ok = row < row_limit
                row_safe = tl.minimum(row, ROWS - 1)
                request_r = tl.load(RowToReq + row_safe, row_ok, other=0)
                position_r = tl.load(Positions + row_safe, row_ok, other=0)
                live_r = tl.maximum(position_r // 8, 0)
                if CLEAR_FUTURE:
                    row_written = in_range
                else:
                    row_tiles_r = tl.minimum(
                        tl.cdiv(live_r, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R)
                    )
                    row_written = in_range & (
                        regions < tl.where(live_r <= 512, 0, row_tiles_r) * BLOCK_R
                    )
                score_r = tl.full((BLOCK_R,), -float("inf"), tl.float32)
                if (request_r > 0) & (tile * BLOCK_R < live_r):
                    q_bits_r = tl.load(
                        Q
                        + (row_safe * HEADS + head_index_safe[:, None]) * 256
                        + channel[None, :],
                        row_ok & (head_index[:, None] < HEADS),
                        other=0,
                    )
                    if FP8_INDEXER:
                        query_r = _e4m3_bytes_to_fp8(q_bits_r, NATIVE_FP8)
                    else:
                        query_r = _decode_e4m3(q_bits_r, NATIVE_FP8)
                    weight_r = (
                        tl.load(
                            W + row_safe * W_ROW + head_index_safe,
                            row_ok & (head_index < HEADS),
                            other=0.0,
                        ).to(tl.float32)
                        * WEIGHT_SCALE
                    )
                    packed_r = _load_keys_tile(
                        CompressedIndexKeys,
                        ReqToToken,
                        request_r,
                        regions,
                        in_range & (regions < live_r),
                        MAP_STRIDE,
                        BLOCK_R,
                    )
                    if FP8_INDEXER:
                        keys_r = _e4m3_bytes_to_fp8(packed_r, NATIVE_FP8)
                    else:
                        keys_r = _decode_e4m3(packed_r, NATIVE_FP8)
                    products_r = tl.dot(query_r, keys_r) * fp8_rescale
                    score_r = tl.sum(
                        tl.maximum(products_r, 0.0) * weight_r[:, None], axis=0
                    )
                    score_r = tl.where(regions < live_r, score_r, -float("inf"))
                tl.store(
                    Out + row_safe * REGIONS + regions,
                    _plus_zero(score_r),
                    row_ok & row_written,
                )
        else:
            score = tl.zeros((GROUP_ROWS, BLOCK_R), tl.float32)
            score = tl.where(regions[None, :] < live[:, None], score, -float("inf"))
            tl.store(
                Out + rows_safe[:, None] * REGIONS + regions[None, :],
                _plus_zero(score),
                row_valid[:, None] & written,
            )


_MAX_GRID_TILES = 128


def _early_exit_worthwhile(rows: int, block_regions: int, grid_tiles: int) -> bool:
    """Whether any CTA of this launch can end before its query tile.

    Rows of one launch carry consecutive token positions, so the row count
    lower-bounds how far live reaches: the last row sits at least ``rows - 1``
    tokens past the first. When even that bound already covers every grid tile,
    no CTA can exit and pulling the bound ahead of the query tile only makes the
    gather wait for it. Shapes are fixed at graph capture, so this decision is
    identical on every replay.
    """
    live_lower_bound = max(rows - 1, 0) // 8
    return triton.cdiv(live_lower_bound, block_regions) < grid_tiles


# region_scores comes from torch.empty and the portable selector runs top-k over
# the whole row, so columns past live must be -inf. Keeping that sweep inside the
# the whole row, so columns past live must be -inf. Use flat vector stores.
_WIPE_BLOCK = 4096


@triton.jit(
    do_not_specialize=("TOTAL",),
    do_not_specialize_on_alignment=("TOTAL",),
)
def _wipe_scores(Out, TOTAL, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(
        Out + offsets,
        tl.full((BLOCK,), -float("inf"), tl.float32),
        offsets < TOTAL,
    )


def _wipe_region_scores(out):
    """Fill region_scores with -inf; the live part is overwritten afterwards."""
    total = out.numel()
    _wipe_scores[(triton.cdiv(total, _WIPE_BLOCK),)](
        out, total, _WIPE_BLOCK, num_warps=4
    )


def launch(
    q,
    weights,
    compressed_index_keys,
    req_to_token,
    row_to_req,
    positions,
    out,
    *,
    clear_future,
):
    rows, heads, _ = q.shape
    regions = out.shape[1]
    if clear_future:
        _wipe_region_scores(out)
    # Mixed requests take the per-row path inside the kernel.
    group = 8 if rows >= 128 else 4
    weight_scale = 1.0
    block_regions = 32
    num_warps = 2
    grid_tiles = min(triton.cdiv(regions, block_regions), _MAX_GRID_TILES)
    head_block = max(4, heads + (-heads % 4))
    early_exit = _early_exit_worthwhile(rows, block_regions, grid_tiles)
    _score_regions_ppu_opt[(triton.cdiv(rows, group), grid_tiles)](
        q,
        weights,
        compressed_index_keys,
        req_to_token,
        row_to_req,
        positions,
        out,
        # HAS_SPANS=False: the span pointers are never loaded, so the position
        # tensor stands in for both and keeps the argument type int32*.
        positions,
        positions,
        heads,
        weights.stride(0),
        rows,
        req_to_token.stride(0),
        regions,
        block_regions,
        grid_tiles,
        clear_future,
        early_exit,
        weight_scale,
        group,
        head_block,
        True,
        False,
        _native_fp8(q.device),
        _fp8_indexer(),
        num_warps=num_warps,
    )

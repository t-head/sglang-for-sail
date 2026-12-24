# SPDX-License-Identifier: Apache-2.0
"""Paged Step5 scoring over existing SW128 E4M3 compressed_index_keys."""

import torch
import triton
import triton.language as tl


def _native_fp8_decode(device: torch.device) -> bool:
    """sm89+ feeds native e4nv to MMA; sm80 uses the fp8e4b15 bitcast."""
    return (
        device.type == "cuda"
        and torch.version.hip is None
        and torch.cuda.get_device_capability(device) >= (8, 9)
    )


@triton.jit
def _plus_zero(score):
    # FlashInfer's radix key orders floats by bit pattern, where -0.0 sorts below
    # +0.0; folding here keeps the tie-break on the region id without a copy pass.
    bits = score.to(tl.uint32, bitcast=True)
    bits = tl.where((bits & 0x7FFFFFFF) == 0, 0, bits)
    return bits.to(tl.float32, bitcast=True)


# E4M3FN has exponent bias 7 while fp8e4b15, which this backend supports
# natively, has bias 15: the same byte read as b15 is exactly 2^-8 of its E4M3FN
# value (identical exponent field, 3-bit mantissa, denormal convention). So the
# raw bytes can be bitcast to fp8e4b15 and fed to the MMA, and the accumulator is
# rescaled by 2^16 to restore the value. The map is a power of two, hence exact,
# and it removes ~7 FP32 decode instructions per element.
FP8_RESCALE = tl.constexpr(65536.0)


@triton.jit
def _to_fp8(bits, FP8_DTYPE: tl.constexpr):
    """Bitcast E4M3FN bytes to the backend's FP8 input dtype."""
    return bits.to(FP8_DTYPE, bitcast=True)


@triton.jit
def _load_keys_tile(
    CompressedIndexKeys,
    ReqToToken,
    request,
    regions,
    valid,
    MAP_STRIDE: tl.constexpr,
    BLOCK_R: tl.constexpr,
    I64_KEYS: tl.constexpr,
):
    """Load one (256, BLOCK_R) E4M3FN key tile from the SW128-swizzled layout.

    The swizzle splits the 256 channels into 16 segments of 16 bytes, and the
    bytes inside one segment are physically contiguous. Addressing them as
    (segment, region, byte-in-segment) lets Triton fuse each segment into a
    single vector load. Computing a flat (256, BLOCK_R) offset instead makes
    every lane fetch one byte: measured 4.5 bytes per sector, 3.87x load
    wavefront over-issue and 41% of the issued instructions on IALU, while the
    MMA itself is 2.5% of the 235us this takes at rows=32 / 16384 live regions.
    The 3-D form reaches 57 bytes per sector and a 1.91x wavefront.
    """
    # req_to_token can hold >2^31 elements (2049 slots x 1M capacity); the
    # slot stride must be int64 or a high slot wraps in int32.
    token = tl.load(
        ReqToToken + request.to(tl.int64) * MAP_STRIDE + regions.to(tl.int64) * 8,
        valid,
        other=0,
    ).to(tl.int32)
    page, slot = token >> 6, (token & 63) >> 3
    # Each page contains two 128-byte channel atoms, each with eight swizzled
    # region rows; the XOR uses the physical row, never the logical ID.
    seg = tl.arange(0, 16)
    # A 2GiB+ byte cache makes page*2048 overflow int32 and read the wrong
    # page. Small caches keep the cheaper 32-bit address path.
    if I64_KEYS:
        page_offset = page.to(tl.int64)[None, :] * 2048
    else:
        page_offset = page[None, :] * 2048
    base = (
        page_offset
        + (seg[:, None] >> 3) * 1024
        + slot[None, :] * 128
        + (((seg[:, None] & 7) ^ slot[None, :]) * 16)
    )
    packed = tl.load(
        CompressedIndexKeys + base[:, :, None] + tl.arange(0, 16)[None, None, :],
        valid[None, :, None],
        other=0,
    )
    # (segment, region, byte-in-segment) -> channel = segment * 16 + byte
    return tl.reshape(tl.permute(packed, (0, 2, 1)), (256, BLOCK_R))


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
    ROWS,
    MAP_STRIDE: tl.constexpr,
    REGIONS,
    BLOCK_R: tl.constexpr,
    GRID_TILES: tl.constexpr,
    CLEAR_FUTURE: tl.constexpr,
    WEIGHT_SCALE: tl.constexpr,
    GROUP_ROWS: tl.constexpr,
    HEAD_BLOCK: tl.constexpr,
    MIXED: tl.constexpr,
    HAS_SPANS: tl.constexpr,
    FP8_DTYPE: tl.constexpr,
    FP8_RESCALE: tl.constexpr,
    I64_KEYS: tl.constexpr,
):
    """Score GROUP_ROWS rows together so they share one key-tile gather.

    Three differences from the original ``_score_regions``:
    1. key/query bytes go straight into the fp8 MMA instead of an element-wise
       software E4M3 decode (half of the instructions on the old path);
    2. M = GROUP_ROWS * HEAD_BLOCK is filled with adjacent rows of the same
       request, so the key tile is reused inside the group and the gather count
       drops to 1/GROUP_ROWS;
    3. a tile that lies entirely past live skips gather/MMA; under CLEAR_FUTURE
       its -inf columns are pre-filled by ``_wipe_scores`` instead of being
       written full width by every tile.

    When the group spans several requests (a request boundary falls inside it)
    the kernel takes the per-row cold path. That path must store Out as soon as
    a row is done and must not accumulate a group-level (GROUP_ROWS, BLOCK_R)
    result in registers: doing so evicts the hot-path fp8 query tile and was
    measured to push the capture case from 5.9us to over 20us.
    """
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

    channel = tl.arange(0, 256)
    live = tl.where(row_valid & (request > 0), tl.maximum(position // 8, 0), 0)
    max_live = tl.max(live, axis=0)
    # A 1M graph capture has 4096 capacity tiles while a 60K request has about
    # 235 live tiles, so both modes stop at live history. The portable
    # FlashInfer fallback (CLEAR_FUTURE) needs -inf past live to make a
    # full-width top-k replay safe; ``launch`` covers that part of every row
    # with the flat `_wipe_scores` pass instead of a per-tile full-width store.
    last_tile = tl.minimum(tl.cdiv(max_live, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R))
    if not CLEAR_FUTURE:
        # Selecting every historical region does not consume region_scores.
        last_tile = tl.where(max_live <= 512, 0, last_tile)

    if uniform & (base_request > 0):
        matrix_row = tl.arange(0, GROUP_ROWS * HEAD_BLOCK)
        query_row = row_base + matrix_row // HEAD_BLOCK
        head = matrix_row % HEAD_BLOCK
        query_row_safe = tl.minimum(query_row, ROWS - 1)
        head_safe = tl.where(head < HEADS, head, 0)
        query = _to_fp8(
            tl.load(
                Q
                + (query_row_safe[:, None] * HEADS + head_safe[:, None]) * 256
                + channel[None, :],
                (query_row[:, None] < row_limit) & (head[:, None] < HEADS),
                other=0,
            ),
            FP8_DTYPE,
        )
        head_w = tl.arange(0, HEAD_BLOCK)
        head_w_safe = tl.where(head_w < HEADS, head_w, 0)
        weights = (
            tl.load(
                W + rows_safe[:, None] * HEADS + head_w_safe[None, :],
                row_valid[:, None] & (head_w[None, :] < HEADS) & (request[:, None] > 0),
                other=0.0,
            ).to(tl.float32)
            * WEIGHT_SCALE
        )
        if not CLEAR_FUTURE:
            row_tiles = tl.minimum(tl.cdiv(live, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R))
            row_tiles = tl.where(live <= 512, 0, row_tiles)

        # last_tile already bounds every tile by max_live, so this loop needs no
        # per-tile hot-path branch and can be pipelined as a single gather/MMA loop.
        for tile in tl.range(first_tile, last_tile, GRID_TILES, loop_unroll_factor=1):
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
                # row_tiles is clamped by the tile *count*, so its right edge passes
                # REGIONS whenever the score width is not a multiple of BLOCK_R; those
                # -inf lanes would land on the next row's leading columns.
                written = in_range[None, :] & (
                    regions[None, :] < (row_tiles * BLOCK_R)[:, None]
                )
            packed = _load_keys_tile(
                CompressedIndexKeys,
                ReqToToken,
                base_request,
                regions,
                in_range & (regions < max_live),
                MAP_STRIDE,
                BLOCK_R,
                I64_KEYS,
            )
            products = tl.dot(query, _to_fp8(packed, FP8_DTYPE)) * FP8_RESCALE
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
        for tile in range(first_tile, last_tile, GRID_TILES):
            regions = tile * BLOCK_R + tl.arange(0, BLOCK_R)
            in_range = regions < REGIONS
            # The group spans several requests (a request boundary falls inside
            # it): the key tile cannot be shared, so do the work per row. Each
            # row stores Out as soon as it is done instead of accumulating a
            # group-level (G, B) result, which would evict the hot-path fp8
            # query tile and was measured to push the capture case from 5.9us to
            # over 20us. The cold path only keeps one row's live values alive.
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
                    # A single row only has HEADS<=4 heads; pad the MMA M axis to
                    # 16 so tl.dot obeys the tensor-core shape floor on V900P.
                    cold_head = tl.arange(0, 16)
                    cold_head_safe = tl.where(cold_head < HEADS, cold_head, 0)
                    query_r = _to_fp8(
                        tl.load(
                            Q
                            + (row_safe * HEADS + cold_head_safe[:, None]) * 256
                            + channel[None, :],
                            row_ok & (cold_head[:, None] < HEADS),
                            other=0,
                        ),
                        FP8_DTYPE,
                    )
                    weight_r = (
                        tl.load(
                            W + row_safe * HEADS + cold_head_safe,
                            row_ok & (cold_head < HEADS),
                            other=0.0,
                        )
                        * WEIGHT_SCALE
                    ).to(tl.float32)
                    packed_r = _load_keys_tile(
                        CompressedIndexKeys,
                        ReqToToken,
                        request_r,
                        regions,
                        in_range & (regions < live_r),
                        MAP_STRIDE,
                        BLOCK_R,
                        I64_KEYS,
                    )
                    products_r = (
                        tl.dot(query_r, _to_fp8(packed_r, FP8_DTYPE)) * FP8_RESCALE
                    )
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
        for tile in range(first_tile, last_tile, GRID_TILES):
            regions = tile * BLOCK_R + tl.arange(0, BLOCK_R)
            in_range = regions < REGIONS
            if CLEAR_FUTURE:
                written = in_range[None, :]
            else:
                row_tiles = tl.minimum(
                    tl.cdiv(live, BLOCK_R), tl.cdiv(REGIONS, BLOCK_R)
                )
                row_tiles = tl.where(live <= 512, 0, row_tiles)
                written = in_range[None, :] & (
                    regions[None, :] < (row_tiles * BLOCK_R)[:, None]
                )
            score = tl.zeros((GROUP_ROWS, BLOCK_R), tl.float32)
            score = tl.where(regions[None, :] < live[:, None], score, -float("inf"))
            tl.store(
                Out + rows_safe[:, None] * REGIONS + regions[None, :],
                _plus_zero(score),
                row_valid[:, None] & written,
            )


def _group_plan(rows, group_rows):
    """How many adjacent rows to fold into one MMA.

    ``group_rows`` is the caller's hint for how many rows one request owns (a
    prefill chunk, the 4 rows of an MTP verify); only a divisor of it keeps a
    group inside a single request. A group may not be wider than the row count,
    but there is no need to collect N full groups: grouping only narrows the
    first grid dimension, while the second one, ``grid_tiles`` (capped at 128),
    already fills the machine. Measured: decode at batch 1~3 (rows=4/8/12) is
    faster with the full group=4 (147us -> 47us at 16384 live regions) because
    the key-tile gather count drops to a quarter.
    """
    want = 1
    if group_rows and group_rows > 1:
        for cand in (8, 4, 2):
            if group_rows % cand == 0:
                want = cand
                break
    while want > 1 and rows < want:
        want //= 2
    return want


# Upper bound on the second grid dimension: when REGIONS is huge (a 1M graph
# capture has 4096 region tiles) one CTA per tile is unnecessary; 128 of them
# already fill the machine and the remaining tiles are looped inside the kernel.
_MAX_GRID_TILES = 128


def _ppu_opt_grid_tiles(device, regions, block_regions, num_groups):
    """Tile-CTA count for the key-tile grid.

    On V900P, one tile-CTA per group already fills the loop; a fixed 128 per
    group over-subscribes short-live batches (64 groups x 128 = 8192 CTAs) and
    each CTA re-loads the query tile. Capping the total near 2048 CTAs measured
    24.1us -> 14.4us at rows=256/live=1250 and 33.0us -> 18.2us at live=2048.
    sm80 and SM100 keep the aligned 128 cap.
    """
    if torch.cuda.get_device_capability(device)[0] == 9:
        cap = min(_MAX_GRID_TILES, max(1, 1024 // max(int(num_groups), 1)))
    else:
        cap = _MAX_GRID_TILES
    return min(triton.cdiv(regions, block_regions), cap)


# region_scores comes from torch.empty and the portable selector runs top-k over
# the whole row, so columns past live must be -inf. Keeping that sweep inside the
# scoring kernel forces stores no wider than BLOCK_R elements: measured 425us out
# of the 441us it takes for (16, 131080) went into laying down -inf. As its own
# flat kernel the same 8MB write costs ~4us, because every store is a 16B vector
# (BLOCK=4096 / 4 warps, measured 3.9us, 2.2TB/s, on par with torch fill_).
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


def _launch_spans(
    q,
    weights,
    compressed_index_keys,
    req_to_token,
    row_to_req,
    positions,
    out,
    *,
    score_groups,
    clear_future,
    weight_scale,
):
    """Score request-local spans without changing per-row causal bounds."""
    starts, ends, span_rows = score_groups
    regions = out.shape[1]
    heads = q.shape[1]
    native = _native_fp8_decode(q.device)
    fp8_dtype = tl.float8e4nv if native else tl.float8e4b15
    fp8_rescale = 1.0 if native else 65536.0
    i64_keys = compressed_index_keys.numel() >= 2**31
    compact_h2 = (
        heads == 2
        and span_rows == 32
        and torch.cuda.get_device_capability(q.device)[0] == 9
        and torch.cuda.get_device_name(q.device) == "ZW-V900P"
    )
    block_regions = 64 if compact_h2 else 32
    head_block = 2 if compact_h2 else max(4, heads, 16 // span_rows)
    grid_budget = 512 if compact_h2 else 2048
    grid_tiles = min(
        triton.cdiv(regions, block_regions),
        max(2, min(_MAX_GRID_TILES, grid_budget // max(int(starts.numel()), 1))),
    )
    _score_regions_ppu_opt[(starts.numel(), grid_tiles)](
        q,
        weights,
        compressed_index_keys,
        req_to_token,
        row_to_req,
        positions,
        out,
        starts,
        ends,
        heads,
        q.shape[0],
        req_to_token.stride(0),
        regions,
        block_regions,
        grid_tiles,
        clear_future,
        weight_scale,
        span_rows,
        head_block,
        True,
        True,
        fp8_dtype,
        fp8_rescale,
        i64_keys,
        num_warps=4,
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
    group_rows=1,
    weight_scale=1.0,
    score_groups=None,
):
    rows = q.shape[0]
    regions = out.shape[1]
    heads = q.shape[1]
    # ``clear_future`` means the portable selector reads the whole row, so future
    # columns must be -inf. One flat fill replaces the per-tile full-width store
    # of the scoring kernel (the values written are identical).
    if clear_future and rows:
        _wipe_region_scores(out)
    if score_groups is not None:
        _launch_spans(
            q,
            weights,
            compressed_index_keys,
            req_to_token,
            row_to_req,
            positions,
            out,
            score_groups=score_groups,
            clear_future=clear_future,
            weight_scale=weight_scale,
        )
        return
    native = _native_fp8_decode(q.device)
    fp8_dtype = tl.float8e4nv if native else tl.float8e4b15
    fp8_rescale = 1.0 if native else 65536.0
    i64_keys = compressed_index_keys.numel() >= 2**31
    group = _group_plan(rows, group_rows)
    # V900P's mixed-request cold path is unstable; prefill (group_rows=32)
    # falls back to one row per CTA with a 16-wide head tile, which stays on
    # the uniform hot path.
    if torch.cuda.get_device_capability(q.device)[0] == 9 and group_rows >= 32:
        group = 1
    # Now that the key tile is addressed as (segment, region, byte-in-segment),
    # widening BLOCK_R no longer inflates the address math; instead it lifts the
    # per-row score store from 32B to 128B and cuts the tile count by 4x (16384
    # live regions: rows=32 goes from 223us to 85us of kernel time).
    # A single scoring grid does not fill the CUs with one warp per CTA, and two
    # warps are never slower across the rows/group combinations (a tie at
    # group=1); four warps lose to register spilling.
    block_regions = 32
    num_warps = 2
    grid_tiles = _ppu_opt_grid_tiles(
        q.device, regions, block_regions, triton.cdiv(rows, group)
    )
    head_block = 16 if group == 1 else max(4, heads + (-heads % 4))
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
        rows,
        req_to_token.stride(0),
        regions,
        block_regions,
        grid_tiles,
        clear_future,
        weight_scale,
        group,
        head_block,
        True,
        False,
        fp8_dtype,
        fp8_rescale,
        i64_keys,
        num_warps=num_warps,
    )

"""TileLang prepare-indices kernels and launcher for multi-query QSA."""

from typing import Tuple

import tilelang
import torch
from tilelang import language as T

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    _SIDE_MASK_QUERY_BITS,
    _SMEM_ALIGN,
    MAX_SLOTS,
    MAX_SMEM_BYTES,
    MAX_TOPK,
    TileLangQSACompileError,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import (
    estimate_prepare_smem_bytes,
    get_prepare_configs,
    prepare_uses_mask_scratch,
)

_PREPARE_PASS_CONFIGS = {
    # Barriers are explicit; automatic ThreadSync aborts on counts[] in shared.dyn.
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    # Avoid divergent int64 address legalizer checks on the prefix this kernel builds.
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}

_needs_mask_scratch = prepare_uses_mask_scratch


@tilelang.jit(pass_configs=_PREPARE_PASS_CONFIGS)
def _prepare_indices_kernel(
    topk: int,
    block_q: int = 4,
    threads: int = 256,
    num_union_buckets: int = 256,
    union_format: str = "packed",
    pack_mask: bool = False,
    has_seq_lens: bool = False,
):
    num_queries = T.dynamic("num_queries")
    num_groups = T.dynamic("num_groups")
    batches = T.dynamic("batches")
    max_req_num = T.dynamic("max_req_num")
    max_ctx_len = T.dynamic("max_ctx_len")

    assert union_format in ("packed", "split")
    split = union_format == "split"
    assert 1 <= block_q <= 16
    assert 0 < topk <= MAX_TOPK, f"topk must be in [1, {MAX_TOPK}], got {topk}"
    assert 32 <= threads <= 1024 and threads % 32 == 0, (
        "union threads must be a multiple of 32 in [32, 1024]"
    )
    assert num_union_buckets >= threads and num_union_buckets % threads == 0, (
        "num_union_buckets must be a multiple of threads"
    )
    assert num_union_buckets & (num_union_buckets - 1) == 0, (
        "num_union_buckets must be a power of two"
    )

    entries = block_q * topk
    entry_rounds = tilelang.cdiv(entries, threads)
    buckets_per_thread = num_union_buckets // threads
    bucket_mask = num_union_buckets - 1
    bucket_bits = num_union_buckets.bit_length() - 1
    fib_shift = 32 - bucket_bits
    pack_mask = bool(pack_mask) and split and block_q > 1
    side_mask = split and not pack_mask
    smem_bytes = estimate_prepare_smem_bytes(
        topk,
        block_q,
        threads,
        num_union_buckets,
        pack_mask=not side_mask,
    )
    assert smem_bytes <= MAX_SMEM_BYTES, (
        f"_prepare_indices_kernel requires {smem_bytes} bytes of shared memory "
        f"(limit {MAX_SMEM_BYTES}) for topk={topk}, block_q={block_q}, "
        f"num_union_buckets={num_union_buckets}"
    )
    slot_bits = 31 - _SIDE_MASK_QUERY_BITS if side_mask else 31 - block_q
    union_warps = threads // 32
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    max_queries = (2**31 - 1) // topk
    slot_mask = (1 << slot_bits) - 1
    qmask_bits = ((1 << block_q) - 1) << slot_bits

    @T.macro
    def slot_bucket(s):
        # Mix bits above bucket_bits via a golden-ratio Weyl hash before XORing
        # into the low bits. Within any aligned num_union_buckets-slot chunk,
        # s >> bucket_bits is constant so the map stays bijective (zero skew and
        # zero shared-memory bank conflicts on contiguous slots), while breaking
        # page-stride aliasing (e.g. multi-request interleaved KV allocation).
        hi = T.cast(s >> bucket_bits, T.uint32)
        mix = T.cast((hi * T.uint32(2654435761)) >> T.uint32(fib_shift), T.int32)
        return (s ^ mix) & bucket_mask

    @T.macro
    def block_exclusive_scan(value: T.Ref, scratch, tx):
        warp = tx // 32
        lane = tx % 32
        inclusive = T.alloc_local((1,), T.int32)
        warp_total = T.alloc_local((1,), T.int32)
        inclusive[0] = value
        for step in T.unroll(5):
            delta = 1 << step
            other = T.shfl_up(inclusive[0], delta)
            inclusive[0] = T.if_then_else(
                lane >= delta, inclusive[0] + other, inclusive[0]
            )
        if lane == 31:
            scratch[warp] = inclusive[0]
        T.sync_threads()
        if warp == 0:
            warp_total[0] = T.if_then_else(
                lane < union_warps, scratch[T.min(lane, union_warps - 1)], 0
            )
            for step in T.unroll(5):
                delta = 1 << step
                other = T.shfl_up(warp_total[0], delta)
                warp_total[0] = T.if_then_else(
                    lane >= delta, warp_total[0] + other, warp_total[0]
                )
            if lane < union_warps:
                scratch[lane] = warp_total[0]
        T.sync_threads()
        value = (
            T.if_then_else(warp == 0, 0, scratch[T.max(warp - 1, 0)])
            + inclusive[0]
            - value
        )

    @T.macro
    def load_slot(
        indices,
        req_smem,
        bound_smem,
        req_to_token,
        num_slots,
        entry,
        q_base,
        slot: T.Ref,
    ):
        local_query = entry // topk
        query = q_base + local_query
        if entry < entries and query < num_queries:
            logical = indices[query, entry % topk]
            req = req_smem[local_query]
            bound = bound_smem[local_query]
            in_range = (
                logical >= 0 and logical < bound and req >= 0 and req < max_req_num
            )
            loaded = req_to_token[
                T.if_then_else(in_range, req, 0),
                T.if_then_else(in_range, logical, 0),
            ]
            keep = in_range and loaded >= 0 and loaded < num_slots
            slot = T.if_then_else(keep, loaded, -1)
        else:
            slot = -1
        return local_query

    # Keep the split-mode mask array in shared memory only when it does not
    # reduce CTA occupancy per SM (256 KB smem, 2048 threads/SM on ZW-M890P).
    shared_mask = side_mask and not _needs_mask_scratch(
        topk, block_q, threads, num_union_buckets, pack_mask
    )

    @T.macro
    def compact_buckets(
        union_list, counts, cursors, mask_list, mask_scratch, group, tx
    ):
        value = T.alloc_var(T.int32)
        old = T.alloc_var(T.int32)
        old_mask = T.alloc_var(T.int32)
        leaders = T.alloc_var(T.int32)
        found = T.alloc_var(T.int32)
        hit_index = T.alloc_var(T.int32)
        merged = T.alloc_var(T.int32)
        bit = T.alloc_var(T.int32)
        for k in T.unroll(buckets_per_thread):
            bucket = tx + k * threads
            start = cursors[bucket] - counts[bucket]
            count = T.alloc_var(T.int32)
            count = counts[bucket]
            leaders = 0
            for x in T.serial(count):
                value = union_list[start + x]
                found = 0
                hit_index = 0
                merged = 0
                if side_mask:
                    bit = T.shift_left(1, (value >> slot_bits) & 15)
                    for y in T.serial(leaders):
                        old = union_list[start + y]
                        if (old & slot_mask) == (value & slot_mask):
                            if shared_mask:
                                old_mask = T.cast(mask_list[start + y], T.int32)
                            else:
                                old_mask = T.cast(
                                    mask_scratch[group, start + y], T.int32
                                )
                            # Only merge across distinct queries so repeated slots
                            # within the same query retain their multiplicity.
                            if (old_mask & bit) == 0:
                                found = 1
                                hit_index = y
                                if shared_mask:
                                    mask_list[start + y] = T.cast(
                                        old_mask | bit, T.int16
                                    )
                                else:
                                    mask_scratch[group, start + y] = T.cast(
                                        old_mask | bit, T.int16
                                    )
                                T.loop_break()
                    if found == 0:
                        union_list[start + leaders] = value
                        if shared_mask:
                            mask_list[start + leaders] = T.cast(bit, T.int16)
                        else:
                            mask_scratch[group, start + leaders] = T.cast(bit, T.int16)
                else:
                    # Only merge across distinct queries so repeated slots
                    # within the same query retain their multiplicity:
                    # ((old ^ value) & (slot_mask | qbit)) == qbit holds iff
                    # slot bits match and this query's bit is 0 in old.
                    qbit = value & qmask_bits
                    match_mask = slot_mask | qbit
                    for y in T.serial(leaders):
                        old = union_list[start + y]
                        hit = ((old ^ value) & match_mask) == qbit
                        found = T.if_then_else(hit, 1, found)
                        hit_index = T.if_then_else(hit, y, hit_index)
                        merged = T.if_then_else(hit, old | value, merged)
                        if hit:
                            T.loop_break()
                    union_list[
                        start + T.if_then_else(found != 0, hit_index, leaders)
                    ] = T.if_then_else(found != 0, merged, value)
                leaders = leaders + 1 - found
            cursors[bucket] = start
            counts[bucket] = leaders

    @T.prim_func
    def _prepare_physical_slots(
        indices: T.Tensor((num_queries, topk), T.int32),
        token_to_batch: T.Tensor((num_queries,), T.int32),
        req_pool: T.Tensor((batches,), T.int32),
        req_to_token: T.Tensor((max_req_num, max_ctx_len), T.int32),
        unioned_slots: T.Tensor((num_groups, capacity), T.int32),
        valid_counts: T.Tensor((num_groups,), T.int32),
        num_slots: T.int32,
        unioned_masks: T.Tensor((num_groups, capacity), T.int16),
        mask_scratch: T.Tensor((num_groups, capacity), T.int16),
        seq_lens: T.Tensor((batches,), T.int32),
    ):
        with T.Kernel(num_groups, threads=threads) as group:
            T.assume(num_slots <= (1 << slot_bits))
            T.assume(num_queries <= max_queries)

            union_list = T.alloc_shared((capacity,), T.int32)
            mask_list = T.alloc_shared((capacity,), T.int16) if shared_mask else None
            counts = T.alloc_shared((num_union_buckets,), T.int32)
            cursors = T.alloc_shared((num_union_buckets,), T.int32)
            scratch = T.alloc_shared((32,), T.int32)
            req_smem = T.alloc_shared((16,), T.int32)
            bound_smem = T.alloc_shared((16,), T.int32)
            position = T.alloc_var(T.int32)
            running = T.alloc_var(T.int32)
            staging = T.alloc_local((entry_rounds,), T.int32)
            slot = T.alloc_var(T.int32)
            tx = T.get_thread_binding()
            q_base = group * block_q

            if tx < block_q:
                q_idx = q_base + tx
                if q_idx < num_queries:
                    b = token_to_batch[q_idx]
                    valid_b = b >= 0 and b < batches
                    safe_b = T.if_then_else(valid_b, b, 0)
                    req_smem[tx] = T.if_then_else(valid_b, req_pool[safe_b], -1)
                    if has_seq_lens:
                        bound_smem[tx] = T.if_then_else(
                            valid_b, T.min(max_ctx_len, seq_lens[safe_b]), 0
                        )
                    else:
                        bound_smem[tx] = T.if_then_else(valid_b, max_ctx_len, 0)
                else:
                    req_smem[tx] = -1
                    bound_smem[tx] = 0

            T.fill(counts, 0)
            T.sync_threads()

            for r in T.serial(entry_rounds):
                entry = tx + r * threads
                local_query = load_slot(
                    indices,
                    req_smem,
                    bound_smem,
                    req_to_token,
                    num_slots,
                    entry,
                    q_base,
                    slot,
                )
                if slot >= 0:
                    T.atomic_add(counts[slot_bucket(slot)], 1)
                    if side_mask:
                        staging[r] = slot | (local_query << slot_bits)
                    else:
                        staging[r] = slot | (1 << (slot_bits + local_query))
                else:
                    staging[r] = -1
            T.sync_threads()

            # Strided ownership (tx + k * threads) avoids bank conflicts and
            # decorrelates buckets owned by the same thread for 4-token blocks.
            running = 0
            for k in T.unroll(buckets_per_thread):
                running = running + counts[tx + k * threads]
            block_exclusive_scan(running, scratch, tx)
            for k in T.unroll(buckets_per_thread):
                cursors[tx + k * threads] = running
                running = running + counts[tx + k * threads]
            T.sync_threads()

            for r in T.serial(entry_rounds):
                packed = staging[r]
                if packed >= 0:
                    position = T.atomic_add(
                        cursors[slot_bucket(packed & slot_mask)], 1, return_prev=True
                    )
                    union_list[position] = packed
            T.sync_threads()

            if block_q == 1:
                for k in T.unroll(buckets_per_thread):
                    bucket = tx + k * threads
                    cursors[bucket] = cursors[bucket] - counts[bucket]
                    if split:
                        for y in T.serial(counts[bucket]):
                            if shared_mask:
                                mask_list[cursors[bucket] + y] = 1
                            else:
                                mask_scratch[group, cursors[bucket] + y] = 1
            else:
                compact_buckets(
                    union_list, counts, cursors, mask_list, mask_scratch, group, tx
                )
            T.sync_threads()

            # Emit buckets in contiguous order (0..num_union_buckets-1) so
            # consecutive KV slots stay adjacent inside attention's block_n
            # tiles for HBM row-buffer and L2 spatial locality, regardless of
            # thread count (while compaction above keeps strided ownership).
            running = 0
            for k in T.unroll(buckets_per_thread):
                running = running + counts[tx * buckets_per_thread + k]
            block_exclusive_scan(running, scratch, tx)
            if split:
                for k in T.serial(buckets_per_thread):
                    bucket = tx * buckets_per_thread + k
                    for y in T.serial(counts[bucket]):
                        entry = union_list[cursors[bucket] + y]
                        unioned_slots[group, running + y] = entry & slot_mask
                        if side_mask:
                            if shared_mask:
                                unioned_masks[group, running + y] = mask_list[
                                    cursors[bucket] + y
                                ]
                            else:
                                unioned_masks[group, running + y] = mask_scratch[
                                    group, cursors[bucket] + y
                                ]
                        else:
                            unioned_masks[group, running + y] = T.cast(
                                entry >> slot_bits, T.int16
                            )
                    running = running + counts[bucket]
            else:
                for k in T.serial(buckets_per_thread):
                    bucket = tx * buckets_per_thread + k
                    for y in T.serial(counts[bucket]):
                        unioned_slots[group, running + y] = union_list[
                            cursors[bucket] + y
                        ]
                    running = running + counts[bucket]
            total = scratch[union_warps - 1]
            if tx == 0:
                valid_counts[group] = total
            # Pad to an 8-element boundary (at least 8 so slots 0..3 are always
            # initialized for empty groups) using union_list[0] (already synced
            # in smem and guaranteed valid when total > 0) so attention never
            # gathers unused KV slot 0 (which may contain NaN/Inf).
            pad_end = T.max(((total + 7) // 8) * 8, 8)
            if tx < pad_end - total:
                pad_slot = T.if_then_else(
                    total > 0,
                    (union_list[0] & slot_mask) if split else union_list[0],
                    0,
                )
                unioned_slots[group, total + tx] = pad_slot
                if split:
                    unioned_masks[group, total + tx] = T.cast(0, T.int16)

    return _prepare_physical_slots


@tilelang.jit(pass_configs=_PREPARE_PASS_CONFIGS)
def _map_slots_kernel(topk: int, threads: int = 256, has_seq_lens: bool = False):
    """Direct logical-to-physical slot compaction for ``block_q == 1``."""
    num_queries = T.dynamic("num_queries")
    batches = T.dynamic("batches")
    max_req_num = T.dynamic("max_req_num")
    max_ctx_len = T.dynamic("max_ctx_len")
    assert 0 < topk <= MAX_TOPK, f"topk must be in [1, {MAX_TOPK}], got {topk}"
    assert 32 <= threads <= 1024 and threads % 32 == 0, (
        "map_slots threads must be a multiple of 32 in [32, 1024]"
    )
    smem_bytes = estimate_prepare_smem_bytes(topk, 1, threads, threads)
    assert smem_bytes <= MAX_SMEM_BYTES, (
        f"_map_slots_kernel requires {smem_bytes} bytes of shared memory "
        f"(limit {MAX_SMEM_BYTES}) for topk={topk}"
    )
    num_warps = threads // 32
    capacity = tilelang.cdiv(topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    rounds = tilelang.cdiv(topk, threads)
    chunk = rounds
    tail_rounds = tilelang.cdiv(capacity, threads)

    @T.macro
    def block_exclusive_scan(value: T.Ref, scratch, tx):
        warp = tx // 32
        lane = tx % 32
        inclusive = T.alloc_local((1,), T.int32)
        warp_total = T.alloc_local((1,), T.int32)
        inclusive[0] = value
        for step in T.unroll(5):
            delta = 1 << step
            other = T.shfl_up(inclusive[0], delta)
            inclusive[0] = T.if_then_else(
                lane >= delta, inclusive[0] + other, inclusive[0]
            )
        if lane == 31:
            scratch[warp] = inclusive[0]
        T.sync_threads()
        if warp == 0:
            warp_total[0] = T.if_then_else(
                lane < num_warps, scratch[T.min(lane, num_warps - 1)], 0
            )
            for step in T.unroll(5):
                delta = 1 << step
                other = T.shfl_up(warp_total[0], delta)
                warp_total[0] = T.if_then_else(
                    lane >= delta, warp_total[0] + other, warp_total[0]
                )
            if lane < num_warps:
                scratch[lane] = warp_total[0]
        T.sync_threads()
        value = (
            T.if_then_else(warp == 0, 0, scratch[T.max(warp - 1, 0)])
            + inclusive[0]
            - value
        )

    @T.prim_func
    def _map_slots(
        indices: T.Tensor((num_queries, topk), T.int32),
        token_to_batch: T.Tensor((num_queries,), T.int32),
        req_pool: T.Tensor((batches,), T.int32),
        req_to_token: T.Tensor((max_req_num, max_ctx_len), T.int32),
        unioned_slots: T.Tensor((num_queries, capacity), T.int32),
        valid_counts: T.Tensor((num_queries,), T.int32),
        num_slots: T.int32,
        seq_lens: T.Tensor((batches,), T.int32),
    ):
        with T.Kernel(num_queries, threads=threads) as query:
            tx = T.get_thread_binding()
            smem = T.alloc_shared((capacity,), T.int32)
            flags = T.alloc_shared((2,), T.int32)
            scratch = T.alloc_shared((32,), T.int32)
            local_vals = T.alloc_local((chunk,), T.int32)
            logical = T.alloc_var(T.int32)
            loaded = T.alloc_var(T.int32)
            val = T.alloc_var(T.int32)
            total = T.alloc_var(T.int32)
            pad_slot = T.alloc_var(T.int32)
            cnt = T.alloc_var(T.int32)
            offset = T.alloc_var(T.int32)
            pos = T.alloc_var(T.int32)

            batch = token_to_batch[query]
            valid_batch = batch >= 0 and batch < batches
            safe_batch = T.if_then_else(valid_batch, batch, 0)
            req = T.if_then_else(valid_batch, req_pool[safe_batch], -1)
            valid_req = req >= 0 and req < max_req_num
            bound = (
                T.if_then_else(valid_batch, T.min(max_ctx_len, seq_lens[safe_batch]), 0)
                if has_seq_lens
                else T.if_then_else(valid_batch, max_ctx_len, 0)
            )
            if tx == 0:
                flags[0] = 0
                flags[1] = topk

            for r in T.unroll(rounds):
                col = tx + r * threads
                if col < topk:
                    logical = indices[query, col]
                    in_range = valid_req and logical >= 0 and logical < bound
                    loaded = req_to_token[
                        T.if_then_else(in_range, req, 0),
                        T.if_then_else(in_range, logical, 0),
                    ]
                    keep = in_range and loaded >= 0 and loaded < num_slots
                    val = T.if_then_else(keep, loaded, -1)
                    local_vals[r] = val
                    smem[col] = val
                else:
                    local_vals[r] = -1
            T.sync_threads()

            # O(1) contiguous-prefix check: no holes iff no valid entry follows -1.
            # When flags[0] == 0, flags[1] holds the exact valid prefix length (0..topk),
            # letting decode/draft_decode with trailing -1 padding skip scan compaction.
            for r in T.unroll(rounds):
                col = tx + r * threads
                if col < topk:
                    v_cur = local_vals[r]
                    if col == 0:
                        if v_cur < 0:
                            flags[1] = 0
                    else:
                        v_prev = smem[col - 1]
                        if v_cur >= 0 and v_prev < 0:
                            flags[0] = 1
                        if v_cur < 0 and v_prev >= 0:
                            flags[1] = col
            T.sync_threads()

            if flags[0] == 0:
                total = flags[1]
                pad_slot = T.if_then_else(total > 0, smem[0], 0)
                if tx == 0:
                    valid_counts[query] = total
                for r in T.unroll(tail_rounds):
                    col = tx + r * threads
                    if col < capacity:
                        if r < rounds:
                            unioned_slots[query, col] = T.if_then_else(
                                col < total, local_vals[r], pad_slot
                            )
                        else:
                            unioned_slots[query, col] = pad_slot
            else:
                cnt = 0
                for c in T.unroll(chunk):
                    col = tx * chunk + c
                    if col < topk:
                        val = smem[col]
                    else:
                        val = -1
                    local_vals[c] = val
                    cnt = cnt + T.if_then_else(val >= 0, 1, 0)

                offset = cnt
                # block_exclusive_scan includes two sync_threads barriers, so all
                # threads finish reading smem before overwriting it below.
                block_exclusive_scan(offset, scratch, tx)

                pos = offset
                for c in T.unroll(chunk):
                    val = local_vals[c]
                    if val >= 0:
                        smem[pos] = val
                        pos = pos + 1
                T.sync_threads()

                total = scratch[num_warps - 1]
                pad_slot = T.if_then_else(total > 0, smem[0], 0)
                if tx == 0:
                    valid_counts[query] = total
                for r in T.serial(tail_rounds):
                    col = tx + r * threads
                    if col < capacity:
                        unioned_slots[query, col] = T.if_then_else(
                            col < total, smem[col], pad_slot
                        )

    return _map_slots


def prepare_indices(
    indices: torch.Tensor,
    token_to_batch_idx: torch.Tensor,
    req_pool_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    num_slots: int,
    block_q: int,
    *,
    seq_lens: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map logical top-k indices to unioned physical slots, masks, and valid counts."""
    queries, topk = indices.shape
    batches = req_pool_indices.shape[0]
    has_seq_lens = seq_lens is not None

    try:
        if not 0 < num_slots <= MAX_SLOTS:
            raise ValueError(f"num_slots must be in [1, {MAX_SLOTS}]")
        if not 0 < topk <= MAX_TOPK:
            raise ValueError(f"topk must be in [1, {MAX_TOPK}], got {topk}")
        threads, num_union_buckets = get_prepare_configs(batches, block_q, queries)
        if block_q == 1:
            smem_bytes = estimate_prepare_smem_bytes(
                topk, 1, threads, num_union_buckets
            )
            if smem_bytes > MAX_SMEM_BYTES:
                raise ValueError(
                    f"_map_slots_kernel requires {smem_bytes} bytes of shared memory "
                    f"(limit {MAX_SMEM_BYTES}) for topk={topk}"
                )
            kernel = _map_slots_kernel(topk, threads, has_seq_lens=has_seq_lens)
            needs_scratch = False
        else:
            pack_mask = num_slots <= (1 << (31 - block_q))
            needs_scratch = _needs_mask_scratch(
                topk, block_q, threads, num_union_buckets, pack_mask
            )
            smem_bytes = estimate_prepare_smem_bytes(
                topk,
                block_q,
                threads,
                num_union_buckets,
                pack_mask=pack_mask,
            )
            if smem_bytes > MAX_SMEM_BYTES:
                raise ValueError(
                    f"_prepare_indices_kernel requires {smem_bytes} bytes of shared "
                    f"memory (limit {MAX_SMEM_BYTES}) for topk={topk}, "
                    f"block_q={block_q}, num_union_buckets={num_union_buckets}"
                )
            kernel = _prepare_indices_kernel(
                topk,
                block_q,
                threads,
                num_union_buckets,
                "split",
                pack_mask,
                has_seq_lens=has_seq_lens,
            )
    except torch.cuda.OutOfMemoryError:
        raise
    except (
        AssertionError,
        ValueError,
        RuntimeError,
        ImportError,
        AttributeError,
    ) as exc:
        raise TileLangQSACompileError(str(exc)) from exc

    indices = indices.to(dtype=torch.int32).contiguous()
    token_to_batch_idx = token_to_batch_idx.to(dtype=torch.int32).contiguous()
    req_pool_indices = req_pool_indices.to(dtype=torch.int32).contiguous()
    req_to_token = req_to_token.to(dtype=torch.int32).contiguous()
    if has_seq_lens:
        seq_lens_arg = seq_lens[:batches].to(dtype=torch.int32).contiguous()
    else:
        # Unused by the kernel when has_seq_lens=False; pass a matching-shape tensor.
        seq_lens_arg = req_pool_indices

    groups = tilelang.cdiv(queries, block_q)
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    unioned_slots = torch.empty(
        (groups, capacity), dtype=torch.int32, device=indices.device
    )
    valid_counts = torch.empty((groups,), dtype=torch.int32, device=indices.device)
    unioned_masks = torch.empty(
        (groups, capacity), dtype=torch.int16, device=indices.device
    )
    if block_q == 1:
        kernel(
            indices,
            token_to_batch_idx,
            req_pool_indices,
            req_to_token,
            unioned_slots,
            valid_counts,
            num_slots,
            seq_lens_arg,
        )
        return unioned_slots, unioned_masks, valid_counts

    mask_scratch = torch.empty_like(unioned_masks) if needs_scratch else unioned_masks
    kernel(
        indices,
        token_to_batch_idx,
        req_pool_indices,
        req_to_token,
        unioned_slots,
        valid_counts,
        num_slots,
        unioned_masks,
        mask_scratch,
        seq_lens_arg,
    )
    return unioned_slots, unioned_masks, valid_counts

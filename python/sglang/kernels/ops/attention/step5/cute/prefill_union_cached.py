# Copyright (c) 2026 StepFun Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""H8 union with a shared cache for the packed per-query selections."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass.cute.nvgpu import cpasync

from .compile_cache import cached_compile_function
from .prefill_union import _atomic_or_i32, _popc_i32, elem_pointer
from .prefill_union_ppu import _atomic_add_i64, _inclusive_warp_sum


@cached_compile_function
def compile_cached_union128(num_region_bins, capacity, selection_stride, device_key):
    bit_words = (num_region_bins + 31) // 32
    threads = 512

    @cute.kernel
    def kernel_cached128(
        logical,
        physical,
        counts,
        positions,
        starts,
        ends,
        bits,
        union_physical,
        union_logical,
        union_counts,
        membership,
        routes,
        small_counts,
        small_physical,
        small_logical,
        small_members,
        route_counter,
        batch_route,
        groups: Int32,
        rows: Int32,
    ):
        group = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        lane = tid % Int32(32)
        warp = tid // Int32(32)

        @cute.struct
        class Storage:
            words: cute.struct.Align[cute.struct.MemRange[Int32, bit_words], 128]
            prefix: cute.struct.Align[cute.struct.MemRange[Int32, bit_words], 128]
            members: cute.struct.Align[cute.struct.MemRange[Int32, capacity], 128]
            warp_totals: cute.struct.Align[cute.struct.MemRange[Int32, 32], 128]
            qmins: cute.struct.MemRange[Int32, 2]
            selections: cute.struct.Align[
                cute.struct.MemRange[Int64, 16 * 513 + 2], 128
            ]

        storage = cutlass.utils.SmemAllocator().allocate(Storage, 16)
        words = storage.words.get_tensor(cute.make_layout((bit_words,), stride=(1,)))
        prefix = storage.prefix.get_tensor(cute.make_layout((bit_words,), stride=(1,)))
        members = storage.members.get_tensor(cute.make_layout((capacity,), stride=(1,)))
        totals = storage.warp_totals.get_tensor(cute.make_layout((32,), stride=(1,)))
        qmins = storage.qmins.get_tensor(cute.make_layout((2,), stride=(1,)))
        selections = storage.selections.get_tensor(
            cute.make_layout((16 * 513 + 2,), stride=(1,))
        )
        atom64 = cute.make_copy_atom(cpasync.CopyG2SOp(), Int64, num_bits_per_copy=64)
        atom128 = cute.make_copy_atom(cpasync.CopyG2SOp(), Int64, num_bits_per_copy=128)
        single = cute.make_layout((1,), stride=(1,))
        pair = cute.make_layout((2,), stride=(1,))
        cache_active = False
        leading = Int32(0)
        if starts[group] < rows and starts[group] < ends[group]:
            cache_active = counts[starts[group]] >= Int32(256)
        if cache_active:
            group_address = logical.iterator.toint() + Int64(starts[group]) * Int64(
                513 * 8
            )
            leading = Int32((group_address >> Int64(3)) & Int64(1))
            base_address = group_address - Int64(leading) * Int64(8)
            valid_elements = (min(rows, ends[group]) - starts[group]) * Int32(
                513
            ) + leading
            for i in cutlass.range(
                tid * Int32(2), Int32(16 * 513 + 2), Int32(threads * 2)
            ):
                if leading == Int32(1) and i == Int32(0):
                    selections[Int32(0)] = Int64(-1)
                    gp = cute.make_ptr(
                        Int64, group_address, logical.memspace, assumed_align=8
                    )
                    src = cute.make_tensor(gp, single)
                    dst = cute.make_tensor(elem_pointer(selections, Int32(1)), single)
                    cute.copy(atom64, src, dst)
                elif i + Int32(1) < valid_elements:
                    gp = cute.make_ptr(
                        Int64,
                        base_address + Int64(i) * Int64(8),
                        logical.memspace,
                        assumed_align=16,
                    )
                    dp = elem_pointer(selections, i)
                    dp = cute.make_ptr(
                        Int64, dp.toint(), selections.memspace, assumed_align=16
                    )
                    cute.copy(
                        atom128, cute.make_tensor(gp, pair), cute.make_tensor(dp, pair)
                    )
                elif i < valid_elements:
                    gp = cute.make_ptr(
                        Int64,
                        base_address + Int64(i) * Int64(8),
                        logical.memspace,
                        assumed_align=8,
                    )
                    cute.copy(
                        atom64,
                        cute.make_tensor(gp, single),
                        cute.make_tensor(elem_pointer(selections, i), single),
                    )
                    selections[i + Int32(1)] = Int64(-1)
                else:
                    selections[i] = Int64(-1)
                    selections[i + Int32(1)] = Int64(-1)
        cute.arch.cp_async_commit_group()
        if warp == Int32(0):
            query = starts[group] + lane
            position = Int32(2147483647)
            if lane < Int32(16) and query < rows and query < ends[group]:
                position = positions[query]
            for shift in cutlass.range_constexpr(3):
                position = min(
                    position, cute.arch.shuffle_sync(position, lane ^ Int32(1 << shift))
                )
            if lane == Int32(0) or lane == Int32(8):
                qmins[lane // Int32(8)] = position
        for i in cutlass.range(tid, Int32(bit_words), Int32(threads)):
            words[i] = Int32(0)
        for i in cutlass.range(tid, Int32(capacity), Int32(threads)):
            members[i] = Int32(0)
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # Every warp owns one of the at-most-16 query slots. Only valid windows
        # are visited; counts and addresses stay invariant within that warp.
        row = starts[group] + warp
        count = Int32(0)
        if row < rows and row < ends[group]:
            count = cutlass.min(counts[row], Int32(513))
        for window in cutlass.range(lane, count, Int32(32)):
            region = Int32(0)
            phys = Int32(0)
            if cache_active:
                packed_value = selections[leading + warp * Int32(513) + window]
                region = Int32(packed_value) // Int32(8)
                phys = Int32(packed_value >> Int64(32))
            else:
                region = logical[row, window] // Int32(8)
                phys = physical[row, window]
            if (
                region >= Int32(0)
                and region < Int32(num_region_bins)
                and phys >= Int32(0)
            ):
                _atomic_or_i32(
                    elem_pointer(words, region // Int32(32)),
                    Int32(1) << (region % Int32(32)),
                )
        cute.arch.sync_threads()

        chunk_base = Int32(0)
        for chunk in cutlass.range_constexpr((bit_words + threads - 1) // threads):
            word_idx = Int32(chunk * threads) + tid
            word = Int32(0)
            if word_idx < Int32(bit_words):
                word = words[word_idx]
                bits[group, word_idx] = word
            inclusive = _inclusive_warp_sum(_popc_i32(word), lane)
            if lane == Int32(31):
                totals[warp] = inclusive
            cute.arch.sync_threads()
            if warp == Int32(0):
                total = Int32(0)
                if lane < Int32(16):
                    total = totals[lane]
                scanned = _inclusive_warp_sum(total, lane)
                if lane < Int32(16):
                    totals[lane] = scanned
            cute.arch.sync_threads()
            preceding = Int32(0)
            if warp > Int32(0):
                preceding = totals[warp - Int32(1)]
            if word_idx < Int32(bit_words):
                prefix[word_idx] = chunk_base + preceding + inclusive
            chunk_base += totals[Int32(15)]
            # Readers must finish before the following chunk overwrites totals.
            cute.arch.sync_threads()

        for window in cutlass.range(lane, count, Int32(32)):
            region = Int32(0)
            phys = Int32(0)
            if cache_active:
                packed_value = selections[leading + warp * Int32(513) + window]
                region = Int32(packed_value) // Int32(8)
                phys = Int32(packed_value >> Int64(32))
            else:
                region = logical[row, window] // Int32(8)
                phys = physical[row, window]
            if (
                region >= Int32(0)
                and region < Int32(num_region_bins)
                and phys >= Int32(0)
            ):
                word_idx = region // Int32(32)
                bit = Int32(1) << (region % Int32(32))
                preceding = Int32(0)
                if word_idx > Int32(0):
                    preceding = prefix[word_idx - Int32(1)]
                rank = preceding + _popc_i32(words[word_idx] & (bit - Int32(1)))
                if rank < Int32(capacity):
                    old = _atomic_or_i32(elem_pointer(members, rank), Int32(1) << warp)
                    if old == Int32(0):
                        union_physical[group, rank] = phys
                        union_logical[group, rank] = region
        cute.arch.sync_threads()
        # Clear padding on every invocation, including after Graph input changes.
        n_union = cutlass.min(chunk_base, Int32(capacity))
        n_duplicate = Int32(0)
        for rank in cutlass.range(tid, Int32(capacity), Int32(threads)):
            member = members[rank]
            membership[group, rank] = member
            n_duplicate += Int32(
                ((member & Int32(255)) != Int32(0))
                and ((member & Int32(65280)) != Int32(0))
            )
        n_duplicate = _inclusive_warp_sum(n_duplicate, lane)
        if lane == Int32(31):
            totals[warp] = n_duplicate
        cute.arch.sync_threads()
        if warp == Int32(0):
            duplicate = Int32(0)
            if lane < Int32(16):
                duplicate = totals[lane]
            duplicate = _inclusive_warp_sum(duplicate, lane)
            if lane == Int32(31):
                totals[Int32(15)] = duplicate
        cute.arch.sync_threads()
        use_small = (
            (ends[group] > starts[group])
            and (n_union >= Int32(512))
            and (totals[Int32(15)] * Int32(100) <= n_union * Int32(5))
        )
        if tid == Int32(0):
            union_counts[group] = n_union
            routes[group] = Int32(use_small)
            small_counts[group, Int32(0)] = Int32(0)
            small_counts[group, Int32(1)] = Int32(0)
        # Retain original union metadata. Only profitable groups need index lists.
        if use_small:
            left_base = Int32(0)
            right_base = Int32(0)
            for chunk in cutlass.range(
                (n_union + Int32(threads - 1)) // Int32(threads), unroll=1
            ):
                rank = chunk * Int32(threads) + tid
                member = Int32(0)
                if rank < n_union:
                    member = members[rank]
                has_left = (member & Int32(255)) != Int32(0)
                has_right = (member & Int32(65280)) != Int32(0)
                l = _inclusive_warp_sum(Int32(has_left), lane)
                r = _inclusive_warp_sum(Int32(has_right), lane)
                if lane == Int32(31):
                    totals[warp] = l
                    totals[warp + Int32(16)] = r
                cute.arch.sync_threads()
                if warp == Int32(0):
                    wl = Int32(0)
                    wr = Int32(0)
                    if lane < Int32(16):
                        wl = totals[lane]
                        wr = totals[lane + Int32(16)]
                    wl = _inclusive_warp_sum(wl, lane)
                    wr = _inclusive_warp_sum(wr, lane)
                    if lane < Int32(16):
                        totals[lane] = wl
                        totals[lane + Int32(16)] = wr
                cute.arch.sync_threads()
                preceding_l = Int32(0)
                preceding_r = Int32(0)
                if warp > Int32(0):
                    preceding_l = totals[warp - Int32(1)]
                    preceding_r = totals[warp + Int32(15)]
                if has_left:
                    idx = left_base + preceding_l + l - Int32(1)
                    small_physical[group, Int32(0), idx] = union_physical[group, rank]
                    small_logical[group, Int32(0), idx] = union_logical[group, rank]
                    shared_all = (member & Int32(255)) == Int32(255)
                    full = (
                        shared_all
                        and ends[group] - starts[group] >= Int32(8)
                        and union_logical[group, rank] * Int32(8) + Int32(7)
                        <= qmins[Int32(0)]
                    )
                    small_members[group, Int32(0), idx] = (member & Int32(255)) | (
                        Int32(full) << Int32(8)
                    )
                if has_right:
                    idx = right_base + preceding_r + r - Int32(1)
                    small_physical[group, Int32(1), idx] = union_physical[group, rank]
                    small_logical[group, Int32(1), idx] = union_logical[group, rank]
                    shared_all = ((member >> Int32(8)) & Int32(255)) == Int32(255)
                    full = (
                        shared_all
                        and ends[group] - starts[group] >= Int32(16)
                        and union_logical[group, rank] * Int32(8) + Int32(7)
                        <= qmins[Int32(1)]
                    )
                    small_members[group, Int32(1), idx] = (
                        (member >> Int32(8)) & Int32(255)
                    ) | (Int32(full) << Int32(8))
                left_base += totals[Int32(15)]
                right_base += totals[Int32(31)]
                cute.arch.sync_threads()
            if tid == Int32(0):
                small_counts[group, Int32(0)] = left_base
                small_counts[group, Int32(1)] = right_base

        # Each CTA contributes one completion and one failure bit count. The
        # last atomic return contains the complete decision; no grid spin or
        # cross-CTA metadata read is needed. Stream ordering makes the reset
        # visible before the next union invocation. One plan belongs to one stream.
        if tid == Int32(0):
            increment = Int64(1) + (Int64(not use_small) << Int64(32))
            previous = _atomic_add_i64(elem_pointer(route_counter, Int32(0)), increment)
            if (previous & Int64(4294967295)) == Int64(groups - Int32(1)):
                batch_route[Int32(0)] = Int32(
                    ((previous + increment) >> Int64(32)) == Int64(0)
                )
                route_counter[Int32(0)] = Int64(0)

    @cute.jit
    def run_cached128(
        logical,
        physical,
        counts,
        positions,
        starts,
        ends,
        bits,
        union_physical,
        union_logical,
        union_counts,
        membership,
        routes,
        small_counts,
        small_physical,
        small_logical,
        small_members,
        route_counter,
        batch_route,
        groups: Int32,
        rows: Int32,
        stream,
    ):
        kernel_cached128(
            logical,
            physical,
            counts,
            positions,
            starts,
            ends,
            bits,
            union_physical,
            union_logical,
            union_counts,
            membership,
            routes,
            small_counts,
            small_physical,
            small_logical,
            small_members,
            route_counter,
            batch_route,
            groups,
            rows,
        ).launch(grid=[groups, 1, 1], block=[threads, 1, 1], stream=stream)

    def fake(width=None, stride=1):
        rows = cute.sym_int()
        return cute.runtime.make_fake_tensor(
            Int32,
            (rows,) if width is None else (rows, width),
            (1,) if width is None else (width * stride, stride),
            assumed_align=4,
        )

    def indices():
        return cute.runtime.make_fake_tensor(
            Int32, (cute.sym_int(), 2, 4104), (8208, 4104, 1), assumed_align=4
        )

    return cute.compile(
        run_cached128,
        fake(513, selection_stride),
        fake(513, selection_stride),
        fake(),
        fake(),
        fake(),
        fake(),
        fake(bit_words),
        fake(capacity),
        fake(capacity),
        fake(),
        fake(capacity),
        fake(),
        fake(2),
        indices(),
        indices(),
        indices(),
        cute.runtime.make_fake_tensor(Int64, (1,), (1,), assumed_align=8),
        fake(),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 2",
    )

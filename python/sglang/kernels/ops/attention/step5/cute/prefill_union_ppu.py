# Copyright (c) 2026 StepFun Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""V900P grouped union: warp-per-query traversal and shared-memory compaction."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import nvvm
from cutlass.cutlass_dsl import dsl_user_op

from .prefill_union import _atomic_or_i32, _popc_i32, elem_pointer


@cute.jit
def _inclusive_warp_sum(value: Int32, lane: Int32) -> Int32:
    for shift in cutlass.range_constexpr(5):
        distance = Int32(1 << shift)
        previous = cute.arch.shuffle_sync_up(value, offset=distance, mask_and_clamp=0)
        if lane >= distance:
            value += previous
    return value


@dsl_user_op
def _atomic_add_i64(ptr: cute.Pointer, value: Int64, *, loc=None, ip=None) -> Int64:
    return Int64(
        nvvm.atomicrmw(
            op=nvvm.AtomicOpKind.ADD,
            ptr=ptr.llvm_ptr,
            a=Int64(value).ir_value(loc=loc, ip=ip),
        )
    )


def compile_ppu_union(num_region_bins, capacity, selection_stride):
    bit_words = (num_region_bins + 31) // 32
    threads = 512

    @cute.kernel
    def kernel(
        logical,
        physical,
        counts,
        starts,
        ends,
        bits,
        union_physical,
        union_logical,
        union_counts,
        membership,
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
            warp_totals: cute.struct.Align[cute.struct.MemRange[Int32, 16], 128]

        storage = cutlass.utils.SmemAllocator().allocate(Storage, 16)
        words = storage.words.get_tensor(cute.make_layout((bit_words,), stride=(1,)))
        prefix = storage.prefix.get_tensor(cute.make_layout((bit_words,), stride=(1,)))
        members = storage.members.get_tensor(cute.make_layout((capacity,), stride=(1,)))
        totals = storage.warp_totals.get_tensor(cute.make_layout((16,), stride=(1,)))
        for i in cutlass.range(tid, Int32(bit_words), Int32(threads)):
            words[i] = Int32(0)
        for i in cutlass.range(tid, Int32(capacity), Int32(threads)):
            members[i] = Int32(0)
        cute.arch.sync_threads()

        # Every warp owns one of the at-most-16 query slots. Only valid windows
        # are visited; counts and addresses stay invariant within that warp.
        row = starts[group] + warp
        count = Int32(0)
        if row < rows and row < ends[group]:
            count = cutlass.min(counts[row], Int32(513))
        for window in cutlass.range(lane, count, Int32(32)):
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
        for rank in cutlass.range(tid, Int32(capacity), Int32(threads)):
            membership[group, rank] = members[rank]
        if tid == Int32(0):
            union_counts[group] = cutlass.min(chunk_base, Int32(capacity))

    @cute.jit
    def run(
        logical,
        physical,
        counts,
        starts,
        ends,
        bits,
        union_physical,
        union_logical,
        union_counts,
        membership,
        groups: Int32,
        rows: Int32,
        stream,
    ):
        kernel(
            logical,
            physical,
            counts,
            starts,
            ends,
            bits,
            union_physical,
            union_logical,
            union_counts,
            membership,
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

    return cute.compile(
        run,
        fake(513, selection_stride),
        fake(513, selection_stride),
        fake(),
        fake(),
        fake(),
        fake(bit_words),
        fake(capacity),
        fake(capacity),
        fake(),
        fake(capacity),
        Int32(1),
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi --opt-level 2",
    )

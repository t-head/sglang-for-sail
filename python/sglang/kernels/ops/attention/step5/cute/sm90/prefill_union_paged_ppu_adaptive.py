# Copyright (c) 2026 StepFun Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""V900P H8 prefill with device-selected full or split query groups."""

import math
from typing import Optional

import cutlass
import cutlass.cute as cute
import cutlass.torch as cutlass_torch
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass import Float32, Int32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import LayoutEnum

from sglang.kernels.ops.attention.step5.cute.sm90.kernel_utils import (
    cute_utils as utils,
)
from sglang.kernels.ops.attention.step5.cute.sm90.kernel_utils import (
    hopper_helpers as hop_helpers,
)
from sglang.kernels.ops.attention.step5.cute.sm90.utils import elem_pointer

from .kernel_utils.ppu_softmax import PpuSoftmax as Softmax
from .prefill_union_paged_sm90_gqa import _TokenWiseSparsePagedPrefillUnionGQA


@dsl_user_op
def _exit_unless(active: Int32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [Int32(active).ir_value(loc=loc, ip=ip)],
        "{ .reg .pred p; setp.eq.s32 p, $0, 0; @p exit; }",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


class PpuPrefillFullGroup(_TokenWiseSparsePagedPrefillUnionGQA):
    """Sixteen-query H8 groups sharing K/V across two math warpgroups."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self.ppu_prefill:
            raise ValueError("PPU TMA prefill requires V900P D192 H8/H16 b64/t512")
        self.producer_regs = 48
        self.math_regs = 208
        self.num_stages = 4
        self.k_stage_arrive_threads = self.num_producer_warps * 2
        self.v_stage_arrive_threads = self.num_producer_warps

    @cute.jit
    def _store_acc_into_pv_operand(self, acc, operand, Element) -> None:
        operand_as_acc = cute.make_tensor(operand.iterator, acc.layout)
        operand_as_acc.store(acc.load().to(Element))

    @cute.jit
    def _apply_cached_exact_union_mask(
        self,
        acc_S,
        tScS_mn,
        sVisible,
        stage: Int32,
        math_wg: Int32,
    ) -> None:
        acc = utils.make_acc_tensor_mn_view_from_mma(acc_S)
        nrows = const_expr(cute.size(tScS_mn.shape[0]))
        ncols = const_expr(cute.size(tScS_mn.shape[1]))
        if const_expr(nrows != 2):
            raise ValueError("Packed visibility requires two accumulator rows")
        lane = cute.arch.thread_idx()[0] % Int32(32)
        region = lane % Int32(self.block_n // 8)
        warp = cute.arch.warp_idx() - Int32(self.num_producer_warps)
        limit = Int32(0)
        if const_expr(self.logical_q_heads == 16):
            # Both accumulator rows belong to the same query in H16.
            limit = (sVisible[region, 0, stage] >> (warp * Int32(4))) & Int32(15)
            limits = limit | (limit << Int32(4))
        else:
            # H8 has two consecutive query rows per warp and eight per WG.
            shift = (warp % Int32(4)) * Int32(8)
            limits = (sVisible[region, math_wg, stage] >> shift) & Int32(255)
        full = (limits & Int32(15)) == Int32(8)
        full = full and ((limits >> Int32(4)) == Int32(8))
        if not cute.arch.vote_all_sync(full):
            for c in cutlass.range_constexpr(0, ncols, 2):
                col = tScS_mn[0, c][1]
                pair_limits = cute.arch.shuffle_sync(limits, col // Int32(8))
                offset = col % Int32(8)
                for r in cutlass.range_constexpr(nrows):
                    limit = (pair_limits >> Int32(4 * r)) & Int32(15)
                    if offset >= limit:
                        acc[r, c] = -Float32.inf
                    if offset + Int32(1) >= limit:
                        acc[r, c + 1] = -Float32.inf

    def _get_smem_layouts(self):
        qk_tiler_mnk = (self.WGMMA_ROWS, self.block_n, self.HEAD_DIM)
        pv_tiler_mnk = (self.WGMMA_ROWS, self.HEAD_DIM_V, self.block_n)
        sQ_layout = sm90_utils.make_smem_layout_a(
            LayoutEnum.ROW_MAJOR,
            qk_tiler_mnk,
            self.dtype,
            self.num_math_warpgroups,
        )
        sK_layout = sm90_utils.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR,
            qk_tiler_mnk,
            self.dtype,
            self.num_stages,
        )
        sV_layout = sm90_utils.make_smem_layout_b(
            LayoutEnum.COL_MAJOR,
            pv_tiler_mnk,
            self.dtype,
            3,
        )
        return sQ_layout, sK_layout, sV_layout

    def _get_shared_storage_cls(self):
        sQ_layout, sK_layout, sV_layout = self._get_smem_layouts()
        sK_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sK_layout)],
            1024,
        ]
        sV_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sV_layout)],
            1024,
        ]
        sQ_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)],
            1024,
        ]
        mbar_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages]
        sTok_struct = cute.struct.MemRange[Int32, self.block_n * self.num_stages]
        sExactQMask_struct = cute.struct.MemRange[
            Int32,
            self.block_n * self.num_stages,
        ]

        sVisible_struct = cute.struct.MemRange[
            Int32, (self.block_n // 8) * 2 * self.num_stages
        ]

        @cute.struct
        class SharedStorage:
            mbar_ptr_free: mbar_struct
            mbar_ptr_k_free: mbar_struct
            mbar_ptr_k_stage: mbar_struct
            mbar_ptr_v_stage: mbar_struct
            sQ: sQ_struct
            sK: sK_struct
            sV: sV_struct
            sTok: sTok_struct
            sExactQMask: sExactQMask_struct
            sVisible: sVisible_struct

        return SharedStorage

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVCache: cute.Tensor,
        mUnionPhys: cute.Tensor,
        mUnionLogical: Optional[cute.Tensor],
        mUnionCount: cute.Tensor,
        mExactMaskBits: Optional[cute.Tensor],
        mWorkQGlobal: cute.Tensor,
        mWorkQLocal: cute.Tensor,
        mWorkQLen: cute.Tensor,
        mCausalLimits: Optional[cute.Tensor],
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        routes: cute.Tensor,
        softmax_scale: Float32,
        stream: cutlass_torch.cuda.CUstream,
    ) -> None:
        softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))

        def _assume_stride_divisible(stride_elem, *, element_width: int):
            if const_expr(isinstance(stride_elem, int)):
                return stride_elem
            return cute.assume(stride_elem, divby=128 // element_width)

        new_stride = lambda t: (
            *(
                _assume_stride_divisible(s, element_width=t.element_type.width)
                for s in t.stride[:-1]
            ),
            t.stride[-1],
        )
        mQ, mKCache, mVCache, mO = [
            cute.make_tensor(
                t.iterator, cute.make_layout(t.shape, stride=new_stride(t))
            )
            for t in (mQ, mKCache, mVCache, mO)
        ]
        mLSE = cute.make_tensor(
            mLSE.iterator,
            cute.make_layout(mLSE.shape, stride=new_stride(mLSE)),
        )

        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, [0, 2, 1]))
        mKCache = cute.make_tensor(
            mKCache.iterator, cute.select(mKCache.layout, [1, 3, 2, 0])
        )
        mVtCache = cute.make_tensor(
            mVCache.iterator, cute.select(mVCache.layout, [3, 1, 2, 0])
        )
        mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, [0, 2, 1]))
        mKCache = cute.make_tensor(
            mKCache.iterator,
            cute.make_layout(
                (
                    mKCache.shape[0] * mKCache.shape[3],
                    mKCache.shape[1],
                    mKCache.shape[2],
                ),
                stride=(mKCache.stride[0], mKCache.stride[1], mKCache.stride[2]),
            ),
        )
        mVtCache = cute.make_tensor(
            mVtCache.iterator,
            cute.make_layout(
                (
                    mVtCache.shape[0],
                    mVtCache.shape[1] * mVtCache.shape[3],
                    mVtCache.shape[2],
                ),
                stride=(mVtCache.stride[0], mVtCache.stride[1], mVtCache.stride[2]),
            ),
        )
        mUnionPhys = cute.make_tensor(mUnionPhys.iterator, mUnionPhys.layout)
        mUnionLogical = cute.make_tensor(mUnionLogical.iterator, mUnionLogical.layout)
        mUnionCount = cute.make_tensor(mUnionCount.iterator, mUnionCount.layout)
        mExactMaskBits = cute.make_tensor(
            mExactMaskBits.iterator, mExactMaskBits.layout
        )
        mWorkQGlobal = cute.make_tensor(mWorkQGlobal.iterator, mWorkQGlobal.layout)
        mWorkQLocal = cute.make_tensor(mWorkQLocal.iterator, mWorkQLocal.layout)
        mWorkQLen = cute.make_tensor(mWorkQLen.iterator, mWorkQLen.layout)
        mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, [0, 1]))

        shape_Q_packed = (
            (self.GROUP_SIZE_PAD, mQ.shape[0]),
            mQ.shape[1],
            mKCache.shape[2],
        )
        stride_Q_packed = (
            (mQ.stride[2], mQ.stride[0]),
            mQ.stride[1],
            mQ.stride[2] * self.GROUP_SIZE_PAD,
        )
        mQ = cute.make_tensor(
            mQ.iterator, cute.make_layout(shape_Q_packed, stride=stride_Q_packed)
        )

        shape_O_packed = (
            (self.GROUP_SIZE_PAD, mO.shape[0]),
            mO.shape[1],
            mKCache.shape[2],
        )
        stride_O_packed = (
            (mO.stride[2], mO.stride[0]),
            mO.stride[1],
            mO.stride[2] * self.GROUP_SIZE_PAD,
        )
        mO = cute.make_tensor(
            mO.iterator, cute.make_layout(shape_O_packed, stride=stride_O_packed)
        )

        work_tiles = Int32(cute.size(mWorkQLocal.shape[0]))
        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        sQ_layout, sK_layout, sV_layout = self._get_smem_layouts()
        SharedStorage = self._get_shared_storage_cls()
        k_tma_layout = cute.select(
            sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (64, 8, 64), self.dtype, 1
            ),
            mode=[0, 1],
        )
        v_tma_layout = cute.select(
            sm90_utils.make_smem_layout_b(
                LayoutEnum.COL_MAJOR, (64, 64, 8), self.dtype, 1
            ),
            mode=[0, 1],
        )
        tma_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mKCache[None, None, Int32(0)],
            k_tma_layout,
            (8, 64),
        )
        tma_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mVtCache[None, None, Int32(0)],
            v_tma_layout,
            (64, 8),
        )

        self.kernel(
            mQ,
            mKCache,
            mVtCache,
            mUnionPhys,
            mUnionLogical,
            mUnionCount,
            mExactMaskBits,
            mWorkQGlobal,
            mWorkQLocal,
            mWorkQLen,
            mCausalLimits,
            mO,
            mLSE,
            routes,
            softmax_scale_log2,
            tma_k,
            tma_tensor_k,
            tma_v,
            tma_tensor_v,
            tiled_mma_qk,
            tiled_mma_pv,
            sQ_layout,
            sK_layout,
            sV_layout,
            SharedStorage,
        ).launch(
            grid=(work_tiles, 1, 1),
            block=[self.num_threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVtCache: cute.Tensor,
        mUnionPhys: cute.Tensor,
        mUnionLogical: Optional[cute.Tensor],
        mUnionCount: cute.Tensor,
        mExactMaskBits: Optional[cute.Tensor],
        mWorkQGlobal: cute.Tensor,
        mWorkQLocal: cute.Tensor,
        mWorkQLen: cute.Tensor,
        mCausalLimits: Optional[cute.Tensor],
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        routes: cute.Tensor,
        softmax_scale_log2: Float32,
        tma_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        sQ_layout,
        sK_layout,
        sV_layout,
        SharedStorage: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        work_q_block, _, _ = cute.arch.block_idx()
        route = routes[Int32(0)]
        active = route == Int32(0)
        _exit_unless(Int32(active))

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx % 32
        is_producer = warp_idx < Int32(self.num_producer_warps)
        is_compute = warp_idx >= Int32(self.num_producer_warps)
        math_thread = tidx - Int32(self.producer_threads)
        math_wg = cute.arch.make_warp_uniform(math_thread // Int32(128))
        idx_in_wg = math_thread - math_wg * Int32(128)
        wg_slot_base = math_wg * Int32(self.slots_per_warpgroup)

        region_tokens_i32 = Int32(8)
        block_n_i32 = Int32(self.block_n)
        stage_count = Int32(self.num_stages)
        v_stage_count = Int32(3)
        q_local_base = mWorkQLocal[work_q_block]
        q_req_len = mWorkQLen[work_q_block]
        q_tile_count = q_req_len - q_local_base
        if q_tile_count < Int32(0):
            q_tile_count = Int32(0)
        if q_tile_count > Int32(self.q_group):
            q_tile_count = Int32(self.q_group)
        q_base = Int32(0)
        union_windows = mUnionCount[work_q_block]
        if union_windows > Int32(self.max_union_windows):
            union_windows = Int32(self.max_union_windows)
        count_tokens = union_windows * region_tokens_i32
        tile_split_i32 = (count_tokens + block_n_i32 - Int32(1)) // block_n_i32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_free = storage.mbar_ptr_free.data_ptr()
        mbar_k_free = storage.mbar_ptr_k_free.data_ptr()
        mbar_k_stage = storage.mbar_ptr_k_stage.data_ptr()
        mbar_v_stage = storage.mbar_ptr_v_stage.data_ptr()

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sTok = storage.sTok.get_tensor(
            cute.make_layout(
                (self.block_n, self.num_stages), stride=(self.num_stages, 1)
            )
        )
        sExactQMask = storage.sExactQMask.get_tensor(
            cute.make_layout(
                (self.block_n, self.num_stages), stride=(self.num_stages, 1)
            )
        )

        sVisible = storage.sVisible.get_tensor(
            cute.make_layout(
                (self.block_n // 8, 2, self.num_stages),
                stride=(2, 1, self.block_n // 4),
            )
        )

        if tidx < Int32(self.num_stages):
            cute.arch.mbarrier_init(mbar_free + tidx, Int32(self.num_math_warpgroups))
            cute.arch.mbarrier_init(mbar_k_free + tidx, Int32(self.num_math_warpgroups))
            cute.arch.mbarrier_init(
                mbar_k_stage + tidx, Int32(self.k_stage_arrive_threads)
            )
            cute.arch.mbarrier_init(
                mbar_v_stage + tidx, Int32(self.v_stage_arrive_threads)
            )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if is_producer:
            cute.arch.warpgroup_reg_dealloc(self.producer_regs)
            region_in_tile = warp_idx
            visibility_position = q_base + lane
            visibility_position = Int32(0)
            if lane < q_tile_count:
                visibility_position = mWorkQGlobal[q_local_base + lane]
            visibility_bit = Int32(0)
            if lane < q_tile_count:
                visibility_bit = Int32(1) << lane
            for local_idx in cutlass.range(tile_split_i32, unroll=1):
                stage = local_idx % stage_count
                physical = Int32(-1)
                logical = Int32(-1)
                members = Int32(0)
                if lane == Int32(0):
                    if local_idx >= stage_count:
                        free_phase = (
                            (local_idx - stage_count - stage) // stage_count
                        ) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_k_free + stage, free_phase)
                    window_idx = local_idx * Int32(self.block_n // 8) + region_in_tile
                    if window_idx < union_windows:
                        physical = mUnionPhys[work_q_block, window_idx]
                        logical = mUnionLogical[work_q_block, window_idx]
                        members = mExactMaskBits[work_q_block, window_idx]
                physical = cute.arch.shuffle_sync(physical, Int32(0))
                logical = cute.arch.shuffle_sync(logical, Int32(0))
                members = cute.arch.shuffle_sync(members, Int32(0))
                valid_phys = physical >= Int32(0) and physical < Int32(
                    cute.size(mKCache.shape[0])
                ) // Int32(8)
                physical_safe = physical if valid_phys else Int32(0)
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_k_stage + stage, Int32(8 * 192 * 2)
                    )
                    for slab in cutlass.range_constexpr(3):
                        gK_tile = cute.local_tile(
                            tma_tensor_k, (8, 64), (physical_safe, Int32(slab))
                        )
                        sK_tile = cute.local_tile(
                            sK[None, None, stage],
                            (8, 64),
                            (region_in_tile, Int32(slab)),
                        )
                        tKsK, tKgK = cpasync.tma_partition(
                            tma_k,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sK_tile, 0, 2),
                            cute.group_modes(gK_tile, 0, 2),
                        )
                        cute.copy(tma_k, tKgK, tKsK, tma_bar_ptr=mbar_k_stage + stage)
                last = logical * Int32(8) + Int32(7)
                visible = min(
                    max(visibility_position - last + Int32(8), Int32(0)), Int32(8)
                )
                valid = (
                    valid_phys
                    and logical >= Int32(0)
                    and (members & visibility_bit) != Int32(0)
                )
                visible = visible if valid else Int32(0)
                packed_visible = visible << ((lane % Int32(8)) * Int32(4))
                for shift in cutlass.range_constexpr(3):
                    packed_visible |= cute.arch.shuffle_sync(
                        packed_visible, lane ^ Int32(1 << shift)
                    )
                if lane == Int32(0) or lane == Int32(8):
                    sVisible[region_in_tile, lane // Int32(8), stage] = packed_visible
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == Int32(0):
                    cute.arch.mbarrier_arrive(mbar_k_stage + stage)
                    v_stage = local_idx % v_stage_count
                    if local_idx >= v_stage_count:
                        v_free_phase = (
                            (local_idx - v_stage_count - v_stage) // v_stage_count
                        ) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_free + v_stage, v_free_phase)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_v_stage + v_stage, Int32(8 * 192 * 2)
                    )
                    for slab in cutlass.range_constexpr(3):
                        gV_tile = cute.local_tile(
                            tma_tensor_v, (64, 8), (Int32(slab), physical_safe)
                        )
                        sV_tile = cute.local_tile(
                            sV[None, None, v_stage],
                            (64, 8),
                            (Int32(slab), region_in_tile),
                        )
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_v,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sV_tile, 0, 2),
                            cute.group_modes(gV_tile, 0, 2),
                        )
                        cute.copy(tma_v, tVgV, tVsV, tma_bar_ptr=mbar_v_stage + v_stage)

        if is_compute:
            cute.arch.warpgroup_reg_alloc(self.math_regs)
            logical_q_heads_i32 = Int32(self.logical_q_heads)
            vec_layout_8 = cute.make_layout((8,), stride=(1,))
            q_vec_elems = Int32(8)
            q_vec_count = (self.WGMMA_ROWS * self.HEAD_DIM) // 8
            mQ_cur = mQ[None, None, Int32(0)]
            mO_cur = mO[None, None, Int32(0)]
            sQ_wg = sQ[None, None, math_wg]

            for vec_idx in cutlass.range(idx_in_wg, q_vec_count, 128, unroll=1):
                elem_idx = vec_idx * q_vec_elems
                row = elem_idx // self.HEAD_DIM
                d = elem_idx - row * self.HEAD_DIM
                slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                h = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                q_slot = wg_slot_base + slot_rel
                q_valid = (q_slot < q_tile_count) and (h < logical_q_heads_i32)
                q_local = q_local_base + q_slot
                q_local_safe = q_local if q_valid else Int32(0)
                gQ_slot = cute.local_tile(
                    mQ_cur,
                    (self.GROUP_SIZE_PAD, self.HEAD_DIM),
                    (q_local_safe, 0),
                )
                s_ptr = elem_pointer(sQ_wg, (row, d))
                s_ptr = cute.make_ptr(
                    self.dtype,
                    s_ptr.toint(),
                    sQ_wg.memspace,
                    assumed_align=self.REQUIRED_POINTER_ALIGN,
                )
                s_ptr = cute.recast_ptr(s_ptr, sQ_layout.inner)
                s_vec = cute.make_tensor(s_ptr, vec_layout_8)
                g_ptr = utils.elem_pointer_i64_offset(gQ_slot, (h, d))
                g_vec = cute.make_tensor(g_ptr, vec_layout_8)
                utils.vector_copy_with_explicit_width(
                    g_vec, s_vec, num_copy_elems=self.Q_LOAD_COPY_ELEMS
                )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(
                barrier_id=6, number_of_threads=Int32(self.num_compute_warps * 32)
            )

            thr_mma_qk = tiled_mma_qk.get_slice(math_thread)
            thr_mma_pv = tiled_mma_pv.get_slice(math_thread)

            cS = cute.make_identity_tensor((self.WGMMA_ROWS, self.block_n))
            tScS_mn = utils.make_acc_tensor_mn_view_from_mma(thr_mma_qk.partition_C(cS))
            acc_shape_S = thr_mma_qk.partition_shape_C((self.WGMMA_ROWS, self.block_n))

            cO = cute.make_identity_tensor((self.WGMMA_ROWS, self.HEAD_DIM_V))
            tOcO_mn = utils.make_acc_tensor_mn_view_from_mma(thr_mma_pv.partition_C(cO))
            acc_shape_O = thr_mma_pv.partition_shape_C(
                (self.WGMMA_ROWS, self.HEAD_DIM_V)
            )
            acc_O = thr_mma_pv.make_fragment_C(acc_shape_O)
            acc_O.fill(Float32.zero)
            softmax = Softmax.create(
                softmax_scale_log2,
                num_rows=acc_O.shape[0][0] * acc_O.shape[1],
            )
            softmax.reset()
            nrow_s = const_expr(cute.size(tScS_mn.shape[0]))
            ncol_s = const_expr(cute.size(tScS_mn.shape[1]))
            nrow_o = const_expr(cute.size(tOcO_mn.shape[0]))
            ncol_o = const_expr(cute.size(tOcO_mn.shape[1]))
            acc_O_mn = utils.make_acc_tensor_mn_view_from_mma(acc_O)
            tCrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_wg))
            exact_row_position = cute.make_rmem_tensor(nrow_s, Int32)
            exact_row_bit = cute.make_rmem_tensor(nrow_s, Int32)
            for r in cutlass.range_constexpr(nrow_s):
                row = tScS_mn[r, 0][0]
                slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                h = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                q_slot = wg_slot_base + slot_rel
                q_pos = q_base + q_slot
                q_pos = Int32(0)
                if q_slot < q_tile_count:
                    q_pos = mWorkQGlobal[q_local_base + q_slot]
                exact_row_position[r] = q_pos
                valid = (q_slot < q_tile_count) and (h < logical_q_heads_i32)
                safe_slot = q_slot if q_slot < Int32(self.q_group) else Int32(0)
                exact_row_bit[r] = (Int32(1) << safe_slot) if valid else Int32(0)
            initial_S = thr_mma_qk.make_fragment_C(acc_shape_S)
            initial_S.fill(Float32.zero)
            rP_step = self._make_acc_into_pv_operand(
                initial_S, tiled_mma_pv.tv_layout_A, self.dtype
            )
            if tile_split_i32 > Int32(0):
                stage = Int32(0)
                wait_phase = Int32(0)
                cute.arch.mbarrier_wait(mbar_k_stage + stage, wait_phase)
                cute.arch.fence_proxy("async.shared", space="cta")

                sK_stage = sK[None, None, stage]
                tCrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK_stage))
                acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_qk,
                    acc_S,
                    tCrQ,
                    tCrK,
                    zero_init=True,
                    wg_wait=0,
                )
                self._apply_cached_exact_union_mask(
                    acc_S, tScS_mn, sVisible, stage, math_wg
                )
                softmax.online_softmax(
                    acc_S,
                    is_first=True,
                    check_inf=True,
                )
                self._store_acc_into_pv_operand(acc_S, rP_step, self.dtype)

                if idx_in_wg == Int32(0) and stage_count < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_k_free)

            for local_idx in cutlass.range(Int32(1), tile_split_i32, unroll=1):
                stage = local_idx % stage_count
                wait_phase = ((local_idx - stage) // stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_k_stage + stage, wait_phase)
                cute.arch.fence_proxy("async.shared", space="cta")

                pv_idx = local_idx - Int32(1)
                pv_stage = pv_idx % v_stage_count
                pv_phase = ((pv_idx - pv_stage) // v_stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_v_stage + pv_stage, pv_phase)
                cute.arch.fence_proxy("async.shared", space="cta")
                sK_stage = sK[None, None, stage]
                tCrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK_stage))
                acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_qk,
                    acc_S,
                    tCrQ,
                    tCrK,
                    zero_init=True,
                    wg_wait=-1,
                )
                sV_stage = sV[None, None, pv_stage]
                tCrV = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sV_stage))
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_pv,
                    acc_O,
                    rP_step,
                    tCrV,
                    zero_init=False,
                    wg_wait=-1,
                    issue_fence=False,
                )
                hop_helpers.warpgroup.wait_group(1)
                self._apply_cached_exact_union_mask(
                    acc_S, tScS_mn, sVisible, stage, math_wg
                )

                row_scale = softmax.online_softmax(
                    acc_S,
                    is_first=False,
                    check_inf=True,
                )
                hop_helpers.warpgroup.wait_group(0)
                if idx_in_wg == Int32(0) and (pv_idx + v_stage_count) < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_free + pv_stage)
                if idx_in_wg == Int32(0) and (local_idx + stage_count) < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_k_free + stage)
                softmax.rescale_O(acc_O, row_scale)
                self._store_acc_into_pv_operand(acc_S, rP_step, self.dtype)

            if tile_split_i32 > Int32(0):
                pv_idx = tile_split_i32 - Int32(1)
                pv_stage = pv_idx % v_stage_count
                pv_phase = ((pv_idx - pv_stage) // v_stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_v_stage + pv_stage, pv_phase)
                cute.arch.fence_proxy("async.shared", space="cta")
                sV_stage = sV[None, None, pv_stage]
                tCrV = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sV_stage))
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_pv,
                    acc_O,
                    rP_step,
                    tCrV,
                    zero_init=False,
                    wg_wait=-1,
                )
                hop_helpers.warpgroup.wait_group(0)

            row_scale_final = softmax.finalize()
            softmax.rescale_O(acc_O, row_scale_final)
            for r in cutlass.range_constexpr(nrow_o):
                for c in cutlass.range_constexpr(0, ncol_o, 2):
                    row = tOcO_mn[r, c][0]
                    d_out = tOcO_mn[r, c][1]
                    slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                    h_out = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                    q_slot = wg_slot_base + slot_rel
                    q_valid = (q_slot < q_tile_count) and (h_out < logical_q_heads_i32)
                    q_local = q_local_base + q_slot
                    q_local_safe = q_local if q_valid else Int32(0)
                    gO_slot = cute.local_tile(
                        mO_cur,
                        (self.GROUP_SIZE_PAD, self.HEAD_DIM_V),
                        (q_local_safe, 0),
                    )
                    if q_valid and d_out < self.HEAD_DIM_V:
                        pair = cute.make_rmem_tensor((2,), self.dtype)
                        pair[0] = self.dtype(acc_O_mn[r, c])
                        pair[1] = self.dtype(acc_O_mn[r, c + 1])
                        g_pair = cute.make_tensor(
                            elem_pointer(gO_slot, (h_out, d_out)),
                            cute.make_layout((2,), stride=(1,)),
                        )
                        utils.vector_copy_with_explicit_width(
                            pair, g_pair, num_copy_elems=2
                        )

            for r in cutlass.range_constexpr(nrow_s):
                row = tScS_mn[r, 0][0]
                col = tScS_mn[r, 0][1]
                if col == Int32(0):
                    slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                    h_lse = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                    q_slot = wg_slot_base + slot_rel
                    if (q_slot < q_tile_count) and (h_lse < logical_q_heads_i32):
                        mLSE[q_local_base + q_slot, h_lse] = softmax.row_sum[r]


class PpuPrefillSplitGroup(_TokenWiseSparsePagedPrefillUnionGQA):
    """Eight-query H8 groups; each half traverses only its selected regions."""

    SUPPORTED_TOPOLOGIES = _TokenWiseSparsePagedPrefillUnionGQA.SUPPORTED_TOPOLOGIES | {
        (8, 64, 384)
    }

    @staticmethod
    def _validate_q_group_contract(*, logical_q_heads: int, q_group: int) -> None:
        if int(logical_q_heads) != 8 or int(q_group) != 8:
            raise ValueError("The V900P small-query schedule requires H8/group8")

    def __init__(self, **kwargs):
        # Validate the actual topology before applying the PPU schedule. The
        # parent PPU initializer describes its original 512-thread schedule.
        _TokenWiseSparsePagedPrefillUnionGQA.__init__(self, **kwargs)
        if not (
            kwargs.get("ppu_prefill", False)
            and self.HEAD_DIM == self.HEAD_DIM_V == 192
            and self.num_threads == 384
            and self.num_producer_warps == 8
            and self.num_math_warpgroups == 1
        ):
            raise ValueError("Expected V900P D192 H8/group8 with 384 threads")
        self.ppu_prefill = True
        self.producer_regs = 32
        self.math_regs = 224
        self.num_stages = 4
        self.v_stages = 4
        self.k_stage_arrive_threads = self.num_producer_warps
        self.v_stage_arrive_threads = self.num_producer_warps

    def _get_smem_layouts(self):
        qk_tiler_mnk = (self.WGMMA_ROWS, self.block_n, self.HEAD_DIM)
        pv_tiler_mnk = (self.WGMMA_ROWS, self.HEAD_DIM_V, self.block_n)
        sQ_layout = sm90_utils.make_smem_layout_a(
            LayoutEnum.ROW_MAJOR,
            qk_tiler_mnk,
            self.dtype,
            self.num_math_warpgroups,
        )
        sK_layout = sm90_utils.make_smem_layout_b(
            LayoutEnum.ROW_MAJOR,
            qk_tiler_mnk,
            self.dtype,
            self.num_stages,
        )
        sV_layout = sm90_utils.make_smem_layout_b(
            LayoutEnum.COL_MAJOR,
            pv_tiler_mnk,
            self.dtype,
            self.v_stages,
        )
        return sQ_layout, sK_layout, sV_layout

    @cute.jit
    def _apply_cached_exact_union_mask(
        self,
        acc_S,
        tScS_mn,
        sTok,
        sExactQMask,
        stage: Int32,
        row_position: cute.Tensor,
        row_bit: cute.Tensor,
    ) -> None:
        acc_S_mn = utils.make_acc_tensor_mn_view_from_mma(acc_S)
        nrow_s = const_expr(cute.size(tScS_mn.shape[0]))
        ncol_s = const_expr(cute.size(tScS_mn.shape[1]))
        # Each lane tests one eight-token region. Across the warp all regions
        # are covered, including invalid/tail regions and both owned query rows.
        lane = cute.arch.thread_idx()[0] % Int32(32)
        region_col = lane % Int32(self.block_n // 8)
        region_mask = sExactQMask[region_col, stage]
        full_tile = (region_mask & Int32(256)) != Int32(0)
        if not cute.arch.vote_all_sync(full_tile):
            # Row query IDs are warp-uniform for the supported H8/H16 mapping.
            # Each lane prepares its region once; shuffles distribute its two
            # four-bit visibility limits to the lanes owning that token pair.
            region_last = sTok[region_col, stage]
            packed_limits = Int32(0)
            for r in cutlass.range_constexpr(nrow_s):
                visible = min(
                    max(row_position[r] - region_last + Int32(8), Int32(0)), Int32(8)
                )
                valid = (region_last >= Int32(0)) and (
                    (region_mask & row_bit[r]) != Int32(0)
                )
                visible = Int32(8) if full_tile else (visible if valid else Int32(0))
                packed_limits |= visible << Int32(4 * r)
            for c in cutlass.range_constexpr(0, ncol_s, 2):
                col = tScS_mn[0, c][1]
                region = col // Int32(8)
                offset = col % Int32(8)
                limits = cute.arch.shuffle_sync(packed_limits, region)
                for r in cutlass.range_constexpr(nrow_s):
                    limit = (limits >> Int32(4 * r)) & Int32(15)
                    if offset >= limit:
                        acc_S_mn[r, c] = -Float32.inf
                    if offset + Int32(1) >= limit:
                        acc_S_mn[r, c + 1] = -Float32.inf

    def _get_shared_storage_cls(self):
        sQ_layout, sK_layout, sV_layout = self._get_smem_layouts()
        sK_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sK_layout)],
            1024,
        ]
        sV_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sV_layout)],
            1024,
        ]
        sQ_struct = cute.struct.Align[
            cute.struct.MemRange[self.dtype, cute.cosize(sQ_layout)],
            1024,
        ]
        mbar_struct = cute.struct.MemRange[cutlass.Int64, self.num_stages]
        sTok_struct = cute.struct.MemRange[Int32, (self.block_n // 8) * self.num_stages]
        sExactQMask_struct = cute.struct.MemRange[
            Int32,
            (self.block_n // 8) * self.num_stages,
        ]

        @cute.struct
        class SharedStorage:
            mbar_ptr_free: mbar_struct
            mbar_ptr_k_free: mbar_struct
            mbar_ptr_k_stage: mbar_struct
            mbar_ptr_v_stage: mbar_struct
            sQ: sQ_struct
            sK: sK_struct
            sV: sV_struct
            sTok: sTok_struct
            sExactQMask: sExactQMask_struct

        return SharedStorage

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVCache: cute.Tensor,
        mUnionPhys: cute.Tensor,
        mUnionLogical: Optional[cute.Tensor],
        mUnionCount: cute.Tensor,
        mExactMaskBits: Optional[cute.Tensor],
        mWorkQGlobal: cute.Tensor,
        mWorkQLocal: cute.Tensor,
        mWorkQLen: cute.Tensor,
        mCausalLimits: Optional[cute.Tensor],
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        routes: cute.Tensor,
        small_counts: cute.Tensor,
        small_physical: cute.Tensor,
        small_logical: cute.Tensor,
        small_members: cute.Tensor,
        softmax_scale: Float32,
        stream: cutlass_torch.cuda.CUstream,
    ) -> None:
        softmax_scale_log2 = Float32(softmax_scale * math.log2(math.e))

        def _assume_stride_divisible(stride_elem, *, element_width: int):
            if const_expr(isinstance(stride_elem, int)):
                return stride_elem
            return cute.assume(stride_elem, divby=128 // element_width)

        new_stride = lambda t: (
            *(
                _assume_stride_divisible(s, element_width=t.element_type.width)
                for s in t.stride[:-1]
            ),
            t.stride[-1],
        )
        mQ, mKCache, mVCache, mO = [
            cute.make_tensor(
                t.iterator, cute.make_layout(t.shape, stride=new_stride(t))
            )
            for t in (mQ, mKCache, mVCache, mO)
        ]
        mLSE = cute.make_tensor(
            mLSE.iterator,
            cute.make_layout(mLSE.shape, stride=new_stride(mLSE)),
        )

        mQ = cute.make_tensor(mQ.iterator, cute.select(mQ.layout, [0, 2, 1]))
        mKCache = cute.make_tensor(
            mKCache.iterator, cute.select(mKCache.layout, [1, 3, 2, 0])
        )
        mVtCache = cute.make_tensor(
            mVCache.iterator, cute.select(mVCache.layout, [3, 1, 2, 0])
        )
        mO = cute.make_tensor(mO.iterator, cute.select(mO.layout, [0, 2, 1]))
        mKCache = cute.make_tensor(
            mKCache.iterator,
            cute.make_layout(
                (
                    mKCache.shape[0] * mKCache.shape[3],
                    mKCache.shape[1],
                    mKCache.shape[2],
                ),
                stride=(mKCache.stride[0], mKCache.stride[1], mKCache.stride[2]),
            ),
        )
        mVtCache = cute.make_tensor(
            mVtCache.iterator,
            cute.make_layout(
                (
                    mVtCache.shape[0],
                    mVtCache.shape[1] * mVtCache.shape[3],
                    mVtCache.shape[2],
                ),
                stride=(mVtCache.stride[0], mVtCache.stride[1], mVtCache.stride[2]),
            ),
        )
        mUnionPhys = cute.make_tensor(mUnionPhys.iterator, mUnionPhys.layout)
        mUnionLogical = cute.make_tensor(mUnionLogical.iterator, mUnionLogical.layout)
        mUnionCount = cute.make_tensor(mUnionCount.iterator, mUnionCount.layout)
        mExactMaskBits = cute.make_tensor(
            mExactMaskBits.iterator, mExactMaskBits.layout
        )
        mWorkQGlobal = cute.make_tensor(mWorkQGlobal.iterator, mWorkQGlobal.layout)
        mWorkQLocal = cute.make_tensor(mWorkQLocal.iterator, mWorkQLocal.layout)
        mWorkQLen = cute.make_tensor(mWorkQLen.iterator, mWorkQLen.layout)
        mLSE = cute.make_tensor(mLSE.iterator, cute.select(mLSE.layout, [0, 1]))

        shape_Q_packed = (
            (self.GROUP_SIZE_PAD, mQ.shape[0]),
            mQ.shape[1],
            mKCache.shape[2],
        )
        stride_Q_packed = (
            (mQ.stride[2], mQ.stride[0]),
            mQ.stride[1],
            mQ.stride[2] * self.GROUP_SIZE_PAD,
        )
        mQ = cute.make_tensor(
            mQ.iterator, cute.make_layout(shape_Q_packed, stride=stride_Q_packed)
        )

        shape_O_packed = (
            (self.GROUP_SIZE_PAD, mO.shape[0]),
            mO.shape[1],
            mKCache.shape[2],
        )
        stride_O_packed = (
            (mO.stride[2], mO.stride[0]),
            mO.stride[1],
            mO.stride[2] * self.GROUP_SIZE_PAD,
        )
        mO = cute.make_tensor(
            mO.iterator, cute.make_layout(shape_O_packed, stride=stride_O_packed)
        )

        work_tiles = Int32(cute.size(mWorkQLocal.shape[0]))
        tiled_mma_qk, tiled_mma_pv = self._get_tiled_mma()
        sQ_layout, sK_layout, sV_layout = self._get_smem_layouts()
        SharedStorage = self._get_shared_storage_cls()
        k_tma_layout = cute.select(
            sm90_utils.make_smem_layout_b(
                LayoutEnum.ROW_MAJOR, (64, 8, 64), self.dtype, 1
            ),
            mode=[0, 1],
        )
        v_tma_layout = cute.select(
            sm90_utils.make_smem_layout_b(
                LayoutEnum.COL_MAJOR, (64, 64, 8), self.dtype, 1
            ),
            mode=[0, 1],
        )
        tma_k, tma_tensor_k = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mKCache[None, None, Int32(0)],
            k_tma_layout,
            (8, 64),
        )
        tma_v, tma_tensor_v = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            mVtCache[None, None, Int32(0)],
            v_tma_layout,
            (64, 8),
        )

        self.kernel(
            mQ,
            mKCache,
            mVtCache,
            mUnionPhys,
            mUnionLogical,
            mUnionCount,
            mExactMaskBits,
            mWorkQGlobal,
            mWorkQLocal,
            mWorkQLen,
            mCausalLimits,
            mO,
            mLSE,
            routes,
            small_counts,
            small_physical,
            small_logical,
            small_members,
            softmax_scale_log2,
            tma_k,
            tma_tensor_k,
            tma_v,
            tma_tensor_v,
            tiled_mma_qk,
            tiled_mma_pv,
            sQ_layout,
            sK_layout,
            sV_layout,
            SharedStorage,
        ).launch(
            grid=(work_tiles * Int32(2), 1, 1),
            block=[self.num_threads, 1, 1],
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        mQ: cute.Tensor,
        mKCache: cute.Tensor,
        mVtCache: cute.Tensor,
        mUnionPhys: cute.Tensor,
        mUnionLogical: Optional[cute.Tensor],
        mUnionCount: cute.Tensor,
        mExactMaskBits: Optional[cute.Tensor],
        mWorkQGlobal: cute.Tensor,
        mWorkQLocal: cute.Tensor,
        mWorkQLen: cute.Tensor,
        mCausalLimits: Optional[cute.Tensor],
        mO: cute.Tensor,
        mLSE: Optional[cute.Tensor],
        routes: cute.Tensor,
        small_counts: cute.Tensor,
        small_physical: cute.Tensor,
        small_logical: cute.Tensor,
        small_members: cute.Tensor,
        softmax_scale_log2: Float32,
        tma_k: cute.CopyAtom,
        tma_tensor_k: cute.Tensor,
        tma_v: cute.CopyAtom,
        tma_tensor_v: cute.Tensor,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        sQ_layout,
        sK_layout,
        sV_layout,
        SharedStorage: cutlass.Constexpr,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        work_q_block, _, _ = cute.arch.block_idx()
        half = work_q_block % Int32(2)
        work_q_block = work_q_block // Int32(2)
        route = routes[Int32(0)]
        active = route != Int32(0)
        _exit_unless(Int32(active))

        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = tidx % 32
        is_producer = warp_idx < Int32(self.num_producer_warps)
        is_compute = warp_idx >= Int32(self.num_producer_warps)
        math_thread = tidx - Int32(self.producer_threads)
        math_wg = cute.arch.make_warp_uniform(math_thread // Int32(128))
        idx_in_wg = math_thread - math_wg * Int32(128)
        wg_slot_base = math_wg * Int32(self.slots_per_warpgroup)

        region_tokens_i32 = Int32(8)
        block_n_i32 = Int32(self.block_n)
        stage_count = Int32(self.num_stages)
        v_stage_count = Int32(self.v_stages)
        q_local_base = mWorkQLocal[work_q_block] + half * Int32(8)
        q_req_len = mWorkQLen[work_q_block]
        q_tile_count = q_req_len - q_local_base
        if q_tile_count < Int32(0):
            q_tile_count = Int32(0)
        if q_tile_count > Int32(self.q_group):
            q_tile_count = Int32(self.q_group)
        q_base = Int32(0)
        union_windows = small_counts[work_q_block, half]
        if union_windows > Int32(self.max_union_windows):
            union_windows = Int32(self.max_union_windows)
        count_tokens = union_windows * region_tokens_i32
        tile_split_i32 = (count_tokens + block_n_i32 - Int32(1)) // block_n_i32

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        mbar_free = storage.mbar_ptr_free.data_ptr()
        mbar_k_free = storage.mbar_ptr_k_free.data_ptr()
        mbar_k_stage = storage.mbar_ptr_k_stage.data_ptr()
        mbar_v_stage = storage.mbar_ptr_v_stage.data_ptr()

        sQ = storage.sQ.get_tensor(sQ_layout.outer, swizzle=sQ_layout.inner)
        sK = storage.sK.get_tensor(sK_layout.outer, swizzle=sK_layout.inner)
        sV = storage.sV.get_tensor(sV_layout.outer, swizzle=sV_layout.inner)
        sTok = storage.sTok.get_tensor(
            cute.make_layout(
                (self.block_n // 8, self.num_stages), stride=(1, self.block_n // 8)
            )
        )
        sExactQMask = storage.sExactQMask.get_tensor(
            cute.make_layout(
                (self.block_n // 8, self.num_stages), stride=(1, self.block_n // 8)
            )
        )

        if tidx < Int32(self.num_stages):
            cute.arch.mbarrier_init(mbar_free + tidx, Int32(self.num_math_warpgroups))
            cute.arch.mbarrier_init(mbar_k_free + tidx, Int32(self.num_math_warpgroups))
            cute.arch.mbarrier_init(
                mbar_k_stage + tidx, Int32(self.k_stage_arrive_threads)
            )
            cute.arch.mbarrier_init(
                mbar_v_stage + tidx, Int32(self.v_stage_arrive_threads)
            )
        cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        if is_producer:
            cute.arch.warpgroup_reg_dealloc(self.producer_regs)
            if lane == Int32(0):
                region_in_tile = warp_idx
                for local_idx in cutlass.range(tile_split_i32, unroll=1):
                    stage = local_idx % stage_count
                    if local_idx >= stage_count:
                        free_phase = (
                            (local_idx - stage_count - stage) // stage_count
                        ) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_k_free + stage, free_phase)
                    window_idx = local_idx * Int32(self.block_n // 8) + region_in_tile
                    physical = Int32(-1)
                    logical = Int32(-1)
                    members = Int32(0)
                    if window_idx < union_windows:
                        physical = small_physical[work_q_block, half, window_idx]
                        logical = small_logical[work_q_block, half, window_idx]
                        members = small_members[work_q_block, half, window_idx]
                    valid_phys = physical >= Int32(0) and physical < Int32(
                        cute.size(mKCache.shape[0])
                    ) // Int32(8)
                    physical_safe = physical if valid_phys else Int32(0)
                    members = members if valid_phys else Int32(0)
                    sTok[region_in_tile, stage] = (
                        logical * Int32(8) + Int32(7)
                        if valid_phys and logical >= Int32(0)
                        else Int32(-1)
                    )
                    sExactQMask[region_in_tile, stage] = members
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_k_stage + stage, Int32(8 * 192 * 2)
                    )
                    for slab in cutlass.range_constexpr(3):
                        gK_tile = cute.local_tile(
                            tma_tensor_k, (8, 64), (physical_safe, Int32(slab))
                        )
                        sK_tile = cute.local_tile(
                            sK[None, None, stage],
                            (8, 64),
                            (region_in_tile, Int32(slab)),
                        )
                        tKsK, tKgK = cpasync.tma_partition(
                            tma_k,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sK_tile, 0, 2),
                            cute.group_modes(gK_tile, 0, 2),
                        )
                        cute.copy(tma_k, tKgK, tKsK, tma_bar_ptr=mbar_k_stage + stage)
                    v_stage = local_idx % v_stage_count
                    if local_idx >= v_stage_count:
                        v_free_phase = (
                            (local_idx - v_stage_count - v_stage) // v_stage_count
                        ) & Int32(1)
                        cute.arch.mbarrier_wait(mbar_free + v_stage, v_free_phase)
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        mbar_v_stage + v_stage, Int32(8 * 192 * 2)
                    )
                    for slab in cutlass.range_constexpr(3):
                        gV_tile = cute.local_tile(
                            tma_tensor_v, (64, 8), (Int32(slab), physical_safe)
                        )
                        sV_tile = cute.local_tile(
                            sV[None, None, v_stage],
                            (64, 8),
                            (Int32(slab), region_in_tile),
                        )
                        tVsV, tVgV = cpasync.tma_partition(
                            tma_v,
                            0,
                            cute.make_layout(1),
                            cute.group_modes(sV_tile, 0, 2),
                            cute.group_modes(gV_tile, 0, 2),
                        )
                        cute.copy(tma_v, tVgV, tVsV, tma_bar_ptr=mbar_v_stage + v_stage)

        if is_compute:
            cute.arch.warpgroup_reg_alloc(self.math_regs)
            logical_q_heads_i32 = Int32(self.logical_q_heads)
            vec_layout_8 = cute.make_layout((8,), stride=(1,))
            q_vec_elems = Int32(8)
            q_vec_count = (self.WGMMA_ROWS * self.HEAD_DIM) // 8
            mQ_cur = mQ[None, None, Int32(0)]
            mO_cur = mO[None, None, Int32(0)]
            sQ_wg = sQ[None, None, math_wg]

            for vec_idx in cutlass.range(idx_in_wg, q_vec_count, 128, unroll=1):
                elem_idx = vec_idx * q_vec_elems
                row = elem_idx // self.HEAD_DIM
                d = elem_idx - row * self.HEAD_DIM
                slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                h = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                q_slot = wg_slot_base + slot_rel
                q_valid = (q_slot < q_tile_count) and (h < logical_q_heads_i32)
                q_local = q_local_base + q_slot
                q_local_safe = q_local if q_valid else Int32(0)
                gQ_slot = cute.local_tile(
                    mQ_cur,
                    (self.GROUP_SIZE_PAD, self.HEAD_DIM),
                    (q_local_safe, 0),
                )
                s_ptr = elem_pointer(sQ_wg, (row, d))
                s_ptr = cute.make_ptr(
                    self.dtype,
                    s_ptr.toint(),
                    sQ_wg.memspace,
                    assumed_align=self.REQUIRED_POINTER_ALIGN,
                )
                s_ptr = cute.recast_ptr(s_ptr, sQ_layout.inner)
                s_vec = cute.make_tensor(s_ptr, vec_layout_8)
                g_ptr = utils.elem_pointer_i64_offset(gQ_slot, (h, d))
                g_vec = cute.make_tensor(g_ptr, vec_layout_8)
                utils.vector_copy_with_explicit_width(
                    g_vec, s_vec, num_copy_elems=self.Q_LOAD_COPY_ELEMS
                )
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(
                barrier_id=6, number_of_threads=Int32(self.num_compute_warps * 32)
            )

            thr_mma_qk = tiled_mma_qk.get_slice(math_thread)
            thr_mma_pv = tiled_mma_pv.get_slice(math_thread)

            cS = cute.make_identity_tensor((self.WGMMA_ROWS, self.block_n))
            tScS_mn = utils.make_acc_tensor_mn_view_from_mma(thr_mma_qk.partition_C(cS))
            acc_shape_S = thr_mma_qk.partition_shape_C((self.WGMMA_ROWS, self.block_n))

            cO = cute.make_identity_tensor((self.WGMMA_ROWS, self.HEAD_DIM_V))
            tOcO_mn = utils.make_acc_tensor_mn_view_from_mma(thr_mma_pv.partition_C(cO))
            acc_shape_O = thr_mma_pv.partition_shape_C(
                (self.WGMMA_ROWS, self.HEAD_DIM_V)
            )
            acc_O = thr_mma_pv.make_fragment_C(acc_shape_O)
            acc_O.fill(Float32.zero)
            softmax = Softmax.create(
                softmax_scale_log2,
                num_rows=acc_O.shape[0][0] * acc_O.shape[1],
            )
            softmax.reset()
            nrow_s = const_expr(cute.size(tScS_mn.shape[0]))
            ncol_s = const_expr(cute.size(tScS_mn.shape[1]))
            nrow_o = const_expr(cute.size(tOcO_mn.shape[0]))
            ncol_o = const_expr(cute.size(tOcO_mn.shape[1]))
            acc_O_mn = utils.make_acc_tensor_mn_view_from_mma(acc_O)
            tCrQ = thr_mma_qk.make_fragment_A(thr_mma_qk.partition_A(sQ_wg))
            exact_row_position = cute.make_rmem_tensor(nrow_s, Int32)
            exact_row_bit = cute.make_rmem_tensor(nrow_s, Int32)
            for r in cutlass.range_constexpr(nrow_s):
                row = tScS_mn[r, 0][0]
                slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                h = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                q_slot = wg_slot_base + slot_rel
                q_pos = q_base + q_slot
                q_pos = Int32(0)
                if q_slot < q_tile_count:
                    q_pos = mWorkQGlobal[q_local_base + q_slot]
                exact_row_position[r] = q_pos
                valid = (q_slot < q_tile_count) and (h < logical_q_heads_i32)
                safe_slot = q_slot if q_slot < Int32(self.q_group) else Int32(0)
                exact_row_bit[r] = (Int32(1) << safe_slot) if valid else Int32(0)
            initial_S = thr_mma_qk.make_fragment_C(acc_shape_S)
            initial_S.fill(Float32.zero)
            rP_step = self._make_acc_into_pv_operand(
                initial_S, tiled_mma_pv.tv_layout_A, self.dtype
            )
            if tile_split_i32 > Int32(0):
                stage = Int32(0)
                wait_phase = Int32(0)
                cute.arch.mbarrier_wait(mbar_k_stage + stage, wait_phase)
                cute.arch.fence_proxy("async.shared", space="cta")

                sK_stage = sK[None, None, stage]
                tCrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK_stage))
                acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_qk,
                    acc_S,
                    tCrQ,
                    tCrK,
                    zero_init=True,
                    wg_wait=0,
                )
                self._apply_cached_exact_union_mask(
                    acc_S,
                    tScS_mn,
                    sTok,
                    sExactQMask,
                    stage,
                    exact_row_position,
                    exact_row_bit,
                )
                softmax.online_softmax(
                    acc_S,
                    is_first=True,
                    check_inf=True,
                )
                self._store_acc_into_pv_operand(acc_S, rP_step, self.dtype)

                if idx_in_wg == Int32(0) and stage_count < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_k_free)

            for local_idx in cutlass.range(Int32(1), tile_split_i32, unroll=1):
                stage = local_idx % stage_count
                wait_phase = ((local_idx - stage) // stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_k_stage + stage, wait_phase)
                cute.arch.fence_proxy("async.shared", space="cta")

                pv_idx = local_idx - Int32(1)
                pv_stage = pv_idx % v_stage_count
                pv_phase = ((pv_idx - pv_stage) // v_stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_v_stage + pv_stage, pv_phase)
                cute.arch.fence_proxy("async.shared", space="cta")
                sK_stage = sK[None, None, stage]
                tCrK = thr_mma_qk.make_fragment_B(thr_mma_qk.partition_B(sK_stage))
                acc_S = thr_mma_qk.make_fragment_C(acc_shape_S)
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_qk,
                    acc_S,
                    tCrQ,
                    tCrK,
                    zero_init=True,
                    wg_wait=-1,
                )
                sV_stage = sV[None, None, pv_stage]
                tCrV = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sV_stage))
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_pv,
                    acc_O,
                    rP_step,
                    tCrV,
                    zero_init=False,
                    wg_wait=-1,
                    issue_fence=False,
                )
                hop_helpers.warpgroup.wait_group(1)
                self._apply_cached_exact_union_mask(
                    acc_S,
                    tScS_mn,
                    sTok,
                    sExactQMask,
                    stage,
                    exact_row_position,
                    exact_row_bit,
                )

                row_scale = softmax.online_softmax(
                    acc_S,
                    is_first=False,
                    check_inf=True,
                )
                hop_helpers.warpgroup.wait_group(0)
                if idx_in_wg == Int32(0) and (pv_idx + v_stage_count) < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_free + pv_stage)
                if idx_in_wg == Int32(0) and (local_idx + stage_count) < tile_split_i32:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(mbar_k_free + stage)
                softmax.rescale_O(acc_O, row_scale)
                self._store_acc_into_pv_operand(acc_S, rP_step, self.dtype)

            if tile_split_i32 > Int32(0):
                pv_idx = tile_split_i32 - Int32(1)
                pv_stage = pv_idx % v_stage_count
                pv_phase = ((pv_idx - pv_stage) // v_stage_count) & Int32(1)
                cute.arch.mbarrier_wait(mbar_v_stage + pv_stage, pv_phase)
                cute.arch.fence_proxy("async.shared", space="cta")
                sV_stage = sV[None, None, pv_stage]
                tCrV = thr_mma_pv.make_fragment_B(thr_mma_pv.partition_B(sV_stage))
                hop_helpers.warpgroup_gemm_with_optional_swap_wait(
                    tiled_mma_pv,
                    acc_O,
                    rP_step,
                    tCrV,
                    zero_init=False,
                    wg_wait=-1,
                )
                hop_helpers.warpgroup.wait_group(0)

            row_scale_final = softmax.finalize()
            softmax.rescale_O(acc_O, row_scale_final)
            for r in cutlass.range_constexpr(nrow_o):
                for c in cutlass.range_constexpr(0, ncol_o, 2):
                    row = tOcO_mn[r, c][0]
                    d_out = tOcO_mn[r, c][1]
                    slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                    h_out = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                    q_slot = wg_slot_base + slot_rel
                    q_valid = (q_slot < q_tile_count) and (h_out < logical_q_heads_i32)
                    q_local = q_local_base + q_slot
                    q_local_safe = q_local if q_valid else Int32(0)
                    gO_slot = cute.local_tile(
                        mO_cur,
                        (self.GROUP_SIZE_PAD, self.HEAD_DIM_V),
                        (q_local_safe, 0),
                    )
                    if q_valid and d_out < self.HEAD_DIM_V:
                        pair = cute.make_rmem_tensor((2,), self.dtype)
                        pair[0] = self.dtype(acc_O_mn[r, c])
                        pair[1] = self.dtype(acc_O_mn[r, c + 1])
                        g_pair = cute.make_tensor(
                            elem_pointer(gO_slot, (h_out, d_out)),
                            cute.make_layout((2,), stride=(1,)),
                        )
                        utils.vector_copy_with_explicit_width(
                            pair, g_pair, num_copy_elems=2
                        )

            for r in cutlass.range_constexpr(nrow_s):
                row = tScS_mn[r, 0][0]
                col = tScS_mn[r, 0][1]
                if col == Int32(0):
                    slot_rel = row // Int32(self.GROUP_SIZE_PAD_MMA)
                    h_lse = row - slot_rel * Int32(self.GROUP_SIZE_PAD_MMA)
                    q_slot = wg_slot_base + slot_rel
                    if (q_slot < q_tile_count) and (h_lse < logical_q_heads_i32):
                        mLSE[q_local_base + q_slot, h_lse] = softmax.row_sum[r]

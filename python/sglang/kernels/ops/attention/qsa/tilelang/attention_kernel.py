"""TileLang multi-query sparse QSA attention kernel for PPU1.5 (ZW-M890P)."""

import math

import tilelang
import torch
from tilelang import language as T
from tilelang.layout import (
    Fragment,
    make_half_bank_swizzled_layout,
    make_quarter_bank_swizzled_layout,
    make_swizzled_layout,
)

from sglang.kernels.ops.attention.qsa.tilelang.common import (
    _SMEM_ALIGN,
    MAX_SLOTS,
    MAX_SMEM_BYTES,
    _get_ppu_backend,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import (
    estimate_attention_smem_bytes,
)

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
    tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    # Explicit 64B half-bank swizzle + tix_ldmatrix_swzl(mode=1) / ptx_ldmatrix.
    tilelang.PassConfigKey.TL_DISABLE_LDMAT_SWZL: True,
}
# Dynamic per-row BF16 -> FP8 E4M3FN Q quantization constants (matching FA3 floor).
_INV_FP8_E4M3_MAX = 1.0 / 448.0
_Q_SCALE_MIN = 1e-12
_NEG_INF_SOFTMAX = -(2**30)


@tilelang.jit(pass_configs=_PASS_CONFIGS)
def sparse_qsa_attention(
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    topk: int,
    sm_scale: float,
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    block_q: int = 5,
    stages: int = 2,
    block_n: int = 64,
    threads: int = 256,
    num_splits: int = 1,
    int64_kv_addr: bool = False,
):
    target, _ = _get_ppu_backend()
    assert target.get("kind") == "ppu", (
        f"sparse_qsa_attention only supports PPU target, got {target}"
    )

    num_queries = T.dynamic("num_queries")
    num_slots = T.dynamic("num_slots")
    num_groups = T.dynamic("num_groups")

    assert kv_dtype in (torch.bfloat16, torch.float8_e4m3fn)
    fp8 = kv_dtype == torch.float8_e4m3fn
    if fp8:
        assert q_dtype in (torch.bfloat16, torch.float8_e4m3fn), (
            f"FP8 KV requires BF16 or FP8 Q, got {q_dtype}"
        )
    else:
        assert q_dtype == torch.bfloat16, f"BF16 KV requires BF16 Q, got {q_dtype}"
    q_bf16_to_fp8 = fp8 and q_dtype == torch.bfloat16

    assert num_splits in (1, 2, 4, 8, 16, 32)
    dtype = T.float8_e4m3fn if fp8 else T.bfloat16
    q_tensor_dtype = T.bfloat16 if q_bf16_to_fp8 else dtype
    elem_bytes = 1 if fp8 else 2
    elems_per_u32 = 4 // elem_bytes
    elems_per_16B = 16 // elem_bytes
    _MMA_M = 16
    _MMA_N = 16
    _MMA_K = 32 // elem_bytes
    _MMA_N_PV = 32 // elem_bytes
    mma_shape = "m16n16k32" if fp8 else "m16n16k16"
    mma_dtype = "e4m3" if fp8 else "bf16"
    # +8 bias scales max FP8 weight to 256 < 448 (E4M3 range).
    p_bias = 8.0 if fp8 else 0.0

    assert num_q_heads % num_kv_heads == 0
    q_per_kv = num_q_heads // num_kv_heads
    assert 1 <= block_q <= 16
    assert 1 <= stages <= 4
    assert block_n > 0 and block_n % _MMA_N == 0 and block_n % _MMA_K == 0
    num_warps = threads // 32

    qk_m_warps = (block_q * q_per_kv + _MMA_M - 1) // _MMA_M
    block_m = qk_m_warps * _MMA_M
    group_rows = block_q * q_per_kv
    assert threads % (qk_m_warps * 32) == 0, (
        f"threads must be qk_m_warps * 32 * qk_n_warps, got threads={threads}, "
        f"qk_m_warps={qk_m_warps}, block_q={block_q}, q_per_kv={q_per_kv}"
    )
    qk_n_warps = threads // (qk_m_warps * 32)
    use_shortcut = qk_n_warps == 1
    assert block_n % (qk_n_warps * _MMA_M) == 0, (
        f"block_n must be divisible by qk_n_warps * 16, got block_n={block_n}, "
        f"qk_n_warps={qk_n_warps}"
    )
    # Padding rows point at bit 15 of UnionedMasks, requiring block_q <= 15.
    assert block_q < 16 or block_m == block_q * q_per_kv
    if not use_shortcut:
        assert (block_n * elem_bytes) % 64 == 0, (
            f"block_n * elem_bytes must be a multiple of 64 for P half-bank swizzle, "
            f"got block_n={block_n}, elem_bytes={elem_bytes}"
        )

    n_cols_per_warp = block_n // qk_n_warps
    n_tiles_per_warp = n_cols_per_warp // _MMA_N
    k_tiles = head_dim // _MMA_K
    # For small-tile multi-query configs (e.g. verify block_q=2, stages<=2),
    # deferring post-MMA masking into fast_reduce_max_and_softmax lets
    # load_kv(K_{j+1}) start right after QK MMA while load_mask(j+1) overlaps
    # with PV GEMM; placing load_q_fragment after prologue_gathers_kv overlaps
    # Q load & dynamic FP8 quantization with cold K0/V0 gathers.
    defer_mask = block_q > 1 and stages <= 2 and n_cols_per_warp <= 32

    score_layout = Fragment(
        (block_m, block_n),
        forward_thread_fn=lambda i, j: (
            (i // _MMA_M) * (qk_n_warps * 32)
            + (j // n_cols_per_warp) * 32
            + (i % 8) * 4
            + (j % 8) // 2
        ),
        forward_index_fn=lambda i, j: (
            ((j % n_cols_per_warp) // 8) * 4 + ((i % _MMA_M) // 8) * 2 + (j % 2)
        ),
    )

    if use_shortcut:
        pv_m_warps, pv_n_warps, pv_n_cols = num_warps, 1, head_dim
    else:
        pv_m_warps = None
        pv_load = None
        for n_pv in range(num_warps, 0, -1):
            if num_warps % n_pv != 0 or head_dim % n_pv != 0:
                continue
            m_pv = num_warps // n_pv
            n_cols = head_dim // n_pv
            if qk_m_warps % m_pv != 0 or n_cols % _MMA_N_PV != 0:
                continue
            load = block_n * (m_pv * head_dim + n_pv * block_m)
            if pv_load is None or load < pv_load:
                pv_m_warps, pv_n_warps, pv_n_cols = m_pv, n_pv, n_cols
                pv_load = load
        assert pv_m_warps is not None, (
            f"no PV warp split with a multiple of {_MMA_N_PV} columns "
            f"per warp, block_m={block_m}, head_dim={head_dim}, threads={threads}"
        )
    pv_rows = qk_m_warps // pv_m_warps
    assert pv_n_cols % _MMA_N_PV == 0, (
        f"PV columns per warp must be a multiple of {_MMA_N_PV}, got {pv_n_cols}"
    )
    pv_cols = pv_n_cols // _MMA_N
    # When pv_m_warps == qk_m_warps (always true for use_shortcut, and true for
    # split configs with pv_rows == 1 such as block_q=1 decode), QK and PV
    # assign the exact same 16-row tile to every warp, so output_acc rescales
    # directly from register rescale_local before waiting on V — eliminating
    # row_scale smem completely.
    direct_rescale = pv_m_warps == qk_m_warps
    smem_bytes = estimate_attention_smem_bytes(
        q_per_kv,
        head_dim,
        kv_dtype,
        block_q=block_q,
        block_n=block_n,
        threads=threads,
        stages=stages,
        num_splits=num_splits,
    )
    assert smem_bytes <= MAX_SMEM_BYTES, (
        f"sparse_qsa_attention requires {smem_bytes} bytes of shared memory "
        f"(limit {MAX_SMEM_BYTES}) for head_dim={head_dim}, block_q={block_q}, "
        f"block_n={block_n}, stages={stages}"
    )

    output_layout = Fragment(
        (block_m, head_dim),
        forward_thread_fn=(
            (
                lambda i, j: (
                    (i // (pv_rows * 16)) * pv_n_warps * 32
                    + (j // pv_n_cols) * 32
                    + (i % 8) * 4
                    + (j % 16) // 4
                )
            )
            if fp8
            else (
                lambda i, j: (
                    (i // (pv_rows * 16)) * pv_n_warps * 32
                    + (j // pv_n_cols) * 32
                    + (i % 8) * 4
                    + (j % 8) // 2
                )
            )
        ),
        forward_index_fn=(
            (
                lambda i, j: (
                    ((i // 16) % pv_rows) * pv_cols * 8
                    + ((j // 16) % pv_cols) * 8
                    + ((i % 16) // 8) * 2
                    + (j % 4) // 2
                    + (j % 2) * 4
                )
            )
            if fp8
            else (
                lambda i, j: (
                    ((i // 16) % pv_rows) * pv_cols * 8
                    + ((j // 16) % pv_cols) * 8
                    + ((j % 16) // 8) * 4
                    + ((i % 16) // 8) * 2
                    + (j % 2)
                )
            )
        ),
    )

    # Power-of-two ring buffer depth (>= stages + 1) replaces modulo-3 division
    # with a 1-cycle bitmask in load_slots/load_kv. Pad ring/mask shared buffers
    # to 1024-byte boundaries so swizzled kv_shared, q_shared, and p_shared tiles
    # stay 1024-byte aligned for conflict-free tix_ldmatrix_swzl / ptx_ldmatrix.
    ring_size = 1 << stages.bit_length()
    ring_mask = ring_size - 1
    slots_col_align = max(1, 256 // ring_size)
    union_slots_cols = tilelang.cdiv(block_n, slots_col_align) * slots_col_align
    mask_pad = tilelang.cdiv(block_n * 2, 1024) * 512

    stat_len = tilelang.cdiv(block_m * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    max_blocks = tilelang.cdiv(block_q * topk, block_n)
    capacity = tilelang.cdiv(block_q * topk * 4, _SMEM_ALIGN) * _SMEM_ALIGN // 4
    if not (math.isfinite(sm_scale) and sm_scale > 0):
        raise ValueError(
            f"TileLang QSA requires a finite positive sm_scale, got {sm_scale}"
        )
    sm_scale_log2 = sm_scale * 1.4426950408889634

    max_slots = (
        MAX_SLOTS
        if int64_kv_addr
        else min((2**31 - 1) // (num_kv_heads * head_dim), MAX_SLOTS)
    )
    max_queries = min((2**31 - 1) // (num_q_heads * head_dim), (2**31 - 1) // topk)

    @T.macro
    def load_slots(
        UnionedSlots,
        slot_ring,
        group_idx,
        start_block,
        fill_blocks,
        valid_blocks,
        valid_count,
        tid,
        num_threads,
        block_base,
    ):
        _RING_CHUNK = 4
        chunks_per_block = block_n // _RING_CHUNK
        fill_chunks = fill_blocks * chunks_per_block
        for p in T.unroll(tilelang.cdiv(fill_chunks, num_threads)):
            idx = tid + p * num_threads
            if idx < fill_chunks:
                block = start_block + idx // chunks_per_block
                chunk = (idx % chunks_per_block) * _RING_CHUNK
                base = (block_base + block) * block_n + chunk
                ring_idx = block & ring_mask
                in_bounds = block < valid_blocks and base < valid_count
                src_base = T.if_then_else(in_bounds, base, 0)
                T.ptx_cp_async(
                    T.access_ptr(
                        slot_ring[ring_idx, chunk],
                        "w",
                        _RING_CHUNK,
                    ),
                    T.access_ptr(
                        UnionedSlots[group_idx, src_base],
                        "r",
                        _RING_CHUNK,
                    ),
                    _RING_CHUNK,
                )

    @T.macro
    def load_mask(
        UnionedMasks,
        mask_block,
        group_idx,
        block,
        valid_blocks,
        valid_count,
        tx,
        block_base,
    ):
        _MASK_CHUNK = 8
        chunks = block_n // _MASK_CHUNK
        for p in T.unroll(tilelang.cdiv(chunks, threads)):
            idx = tx + p * threads
            if idx < chunks:
                chunk = idx * _MASK_CHUNK
                base = (block_base + block) * block_n + chunk
                if block < valid_blocks and base < valid_count:
                    T.ptx_cp_async(
                        T.access_ptr(mask_block[chunk], "w", _MASK_CHUNK),
                        T.access_ptr(UnionedMasks[group_idx, base], "r", _MASK_CHUNK),
                        _MASK_CHUNK,
                    )
                else:
                    for e in T.unroll(_MASK_CHUNK):
                        mask_block[chunk + e] = T.cast(0, T.int16)

    @T.macro
    def load_kv(
        kv,
        kv_shared,
        indices,
        row_index,
        kv_head,
        block,
        slot,
        tx,
    ):
        _GATHER_LANES = 8
        assert head_dim % (_GATHER_LANES * elems_per_16B) == 0
        row_chunks = head_dim // elems_per_16B
        lane_chunks = row_chunks // _GATHER_LANES
        k_rows_per_pass = threads // _GATHER_LANES
        k_row_passes = (block_n + k_rows_per_pass - 1) // k_rows_per_pass

        use_slots_dbuf = k_row_passes > lane_chunks
        ring = block & ring_mask
        lane_row = tx // _GATHER_LANES
        lane_col = tx % _GATHER_LANES
        if use_slots_dbuf:
            slot_id = T.alloc_local((2,), T.int32)
            if lane_row < block_n:
                slot_id[0] = indices[ring, lane_row]

        for r in range(k_row_passes) if use_slots_dbuf else T.unroll(k_row_passes):
            if use_slots_dbuf and r + 1 < k_row_passes:
                row_n = lane_row + (r + 1) * k_rows_per_pass
                if row_n < block_n:
                    slot_id[(r + 1) % 2] = indices[ring, row_n]
            row = lane_row + r * k_rows_per_pass
            if row < block_n:
                src_index = slot_id[r % 2] if use_slots_dbuf else indices[ring, row]
                T.assume(src_index >= 0)
                T.assume(src_index < num_slots)
                T.assume(src_index < max_slots)
                kv_row = T.cast(src_index, T.int64) if int64_kv_addr else src_index
                for c in T.unroll(lane_chunks):
                    col = (c * _GATHER_LANES + lane_col) * elems_per_16B
                    T.ptx_cp_async(
                        T.access_ptr(kv_shared[slot, row, col], "w", elems_per_16B),
                        T.access_ptr(kv[kv_row, kv_head, col], "r", elems_per_16B),
                        elems_per_16B,
                    )

    @T.macro
    def load_q_fragment(Q, q_local, row_scale_log2, q_base, kv_head, tx):
        warp_m = (tx // 32) // qk_n_warps
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        if q_bf16_to_fp8:
            # Single-pass per-octave BF16 load -> packed BF16x2 absmax ->
            # vectorized f32x4 -> fp8x4 (__hg_cvt_float2_to_fp8x2 SATFINITE).
            word_fp8 = T.alloc_local((4,), T.float8_e4m3fn)
            word_u32 = T.view(word_fp8, shape=(1,), dtype=T.uint32)
            q_bf16 = T.alloc_local((k_tiles * 8,), T.bfloat16)
            q_f32 = T.alloc_local((4,), T.float32)
            absmax2 = T.alloc_local((2,), T.bfloat16)
            amax = T.alloc_var(T.float32)
            q_scale = T.alloc_var(T.float32)
            inv_q_scale = T.alloc_var(T.float32)
            for octave in T.unroll(2):
                h = warp_m * _MMA_M + octave * 8 + row_in_8
                q_idx = T.min(q_base + h // q_per_kv, num_queries - 1)
                head = kv_head * q_per_kv + h % q_per_kv
                absmax2[0] = T.bfloat16(0.0)
                absmax2[1] = T.bfloat16(0.0)
                for c in T.unroll(k_tiles * 2):
                    col = (c * 4 + t_col) * 4
                    for k in T.vectorized(4):
                        q_bf16[c * 4 + k] = Q[q_idx, head, col + k]
                    absmax2[T.Ramp(0, 1, 2)] = T.max2(
                        absmax2[T.Ramp(0, 1, 2)],
                        T.abs2(q_bf16[T.Ramp(c * 4, 1, 2)]),
                    )
                    absmax2[T.Ramp(0, 1, 2)] = T.max2(
                        absmax2[T.Ramp(0, 1, 2)],
                        T.abs2(q_bf16[T.Ramp(c * 4 + 2, 1, 2)]),
                    )
                amax = T.max(
                    T.Cast(T.float32, absmax2[0]), T.Cast(T.float32, absmax2[1])
                )
                amax = T.max(amax, T.shfl_xor(amax, 2))
                amax = T.max(amax, T.shfl_xor(amax, 1))
                q_scale = T.max(
                    amax * T.float32(_INV_FP8_E4M3_MAX), T.float32(_Q_SCALE_MIN)
                )
                inv_q_scale = T.float32(1.0) / q_scale
                row_scale_log2[octave] = T.float32(sm_scale_log2) * q_scale
                for c in T.unroll(k_tiles * 2):
                    for k in T.vectorized(4):
                        q_f32[k] = T.Cast(T.float32, q_bf16[c * 4 + k]) * inv_q_scale
                    for k in T.vectorized(4):
                        word_fp8[k] = T.Cast(T.float8_e4m3fn, q_f32[k])
                    q_local[c * 2 + octave] = word_u32[0]
        else:
            Q_u32 = T.view(
                Q,
                shape=(num_queries, num_q_heads, head_dim // elems_per_u32),
                dtype=T.uint32,
            )
            for octave in T.unroll(2):
                h = warp_m * _MMA_M + octave * 8 + row_in_8
                q_idx = T.min(q_base + h // q_per_kv, num_queries - 1)
                head = kv_head * q_per_kv + h % q_per_kv
                for c in T.unroll(k_tiles * 2):
                    q_local[c * 2 + octave] = Q_u32[q_idx, head, c * 4 + t_col]

    @T.macro
    def load_q_shared(Q, q_shared, row_scale_log2, q_base, kv_head, tx):
        if q_bf16_to_fp8:
            # use_shortcut guarantees qk_n_warps == 1, so each 4-lane quad owns
            # the exact same row h that it reduces in fast_reduce_max_and_softmax.
            warp_m = tx // 32
            lane = tx % 32
            row_in_8 = lane // 4
            t_col = lane % 4
            q_bf16 = T.alloc_local((head_dim // 4,), T.bfloat16)
            q_f32 = T.alloc_local((8,), T.float32)
            fp8_chunk = T.alloc_local((16,), T.float8_e4m3fn)
            absmax2 = T.alloc_local((2,), T.bfloat16)
            amax = T.alloc_var(T.float32)
            q_scale = T.alloc_var(T.float32)
            inv_q_scale = T.alloc_var(T.float32)
            chunks_per_quad = head_dim // 64
            for octave in T.unroll(2):
                h = warp_m * _MMA_M + octave * 8 + row_in_8
                q_idx = T.min(q_base + h // q_per_kv, num_queries - 1)
                head = kv_head * q_per_kv + h % q_per_kv
                absmax2[0] = T.bfloat16(0.0)
                absmax2[1] = T.bfloat16(0.0)
                for c in T.unroll(chunks_per_quad):
                    col = (c * 4 + t_col) * 16
                    for k in T.vectorized(8):
                        q_bf16[c * 16 + k] = Q[q_idx, head, col + k]
                    for k in T.vectorized(8):
                        q_bf16[c * 16 + 8 + k] = Q[q_idx, head, col + 8 + k]
                    for p in T.unroll(8):
                        absmax2[T.Ramp(0, 1, 2)] = T.max2(
                            absmax2[T.Ramp(0, 1, 2)],
                            T.abs2(q_bf16[T.Ramp(c * 16 + p * 2, 1, 2)]),
                        )
                amax = T.max(
                    T.Cast(T.float32, absmax2[0]), T.Cast(T.float32, absmax2[1])
                )
                amax = T.max(amax, T.shfl_xor(amax, 2))
                amax = T.max(amax, T.shfl_xor(amax, 1))
                q_scale = T.max(
                    amax * T.float32(_INV_FP8_E4M3_MAX), T.float32(_Q_SCALE_MIN)
                )
                inv_q_scale = T.float32(1.0) / q_scale
                row_scale_log2[octave] = T.float32(sm_scale_log2) * q_scale
                for c in T.unroll(chunks_per_quad):
                    col = (c * 4 + t_col) * 16
                    for k in T.vectorized(8):
                        q_f32[k] = T.Cast(T.float32, q_bf16[c * 16 + k]) * inv_q_scale
                    for k in T.vectorized(8):
                        fp8_chunk[k] = T.Cast(T.float8_e4m3fn, q_f32[k])
                    for k in T.vectorized(8):
                        q_f32[k] = (
                            T.Cast(T.float32, q_bf16[c * 16 + 8 + k]) * inv_q_scale
                        )
                    for k in T.vectorized(8):
                        fp8_chunk[8 + k] = T.Cast(T.float8_e4m3fn, q_f32[k])
                    for k in T.vectorized(16):
                        q_shared[h, col + k] = fp8_chunk[k]
        else:
            row_chunks = head_dim // elems_per_16B
            total = block_m * row_chunks
            for p in T.unroll(tilelang.cdiv(total, threads)):
                idx = tx + p * threads
                if idx < total:
                    row = idx // row_chunks
                    col = (idx % row_chunks) * elems_per_16B
                    q_idx = T.min(q_base + row // q_per_kv, num_queries - 1)
                    head = kv_head * q_per_kv + row % q_per_kv
                    T.ptx_cp_async(
                        T.access_ptr(q_shared[row, col], "w", elems_per_16B),
                        T.access_ptr(Q[q_idx, head, col], "r", elems_per_16B),
                        elems_per_16B,
                    )

    @T.macro
    def init_score_bq1(
        score_frag,
        block,
        valid_count,
        warp_m,
        n_warp,
        row_in_8,
        t_col,
        block_base,
    ):
        # For block_q == 1, _map_slots_kernel pads tail slots (>= valid_count)
        # with smem[0] (query 0's own selected slot 0), so tail columns share
        # the exact same K vector as column 0 and pre-MMA -inf init is
        # bit-identical to post-MMA masking for all IEEE-754 Q/K values.
        global_block = block_base + block
        if (global_block + 1) * block_n <= valid_count:
            for octave in T.unroll(2):
                h = warp_m * _MMA_M + octave * 8 + row_in_8
                init_v = T.if_then_else(
                    h < group_rows, T.float32(0.0), -T.infinity(T.float32)
                )
                for g in T.unroll(n_cols_per_warp // 8):
                    c0 = n_warp * n_cols_per_warp + g * 8 + t_col * 2
                    score_frag[h, c0] = init_v
                    score_frag[h, c0 + 1] = init_v
        else:
            for g in T.unroll(n_cols_per_warp // 8):
                c0 = n_warp * n_cols_per_warp + g * 8 + t_col * 2
                v0 = (c0 + global_block * block_n) < valid_count
                v1 = (c0 + 1 + global_block * block_n) < valid_count
                for octave in T.unroll(2):
                    h = warp_m * _MMA_M + octave * 8 + row_in_8
                    row_ok = h < group_rows
                    score_frag[h, c0] = T.if_then_else(
                        row_ok and v0, T.float32(0.0), -T.infinity(T.float32)
                    )
                    score_frag[h, c0 + 1] = T.if_then_else(
                        row_ok and v1, T.float32(0.0), -T.infinity(T.float32)
                    )

    @T.macro
    def apply_mask_multi_q(
        score_frag,
        mask_block,
        row_bit_lo,
        warp_m,
        n_warp,
        row_in_8,
        t_col,
    ):
        # For block_q > 1, apply masks AFTER QK MMA so NaN/Inf in K rows
        # belonging only to another query in the group cannot survive as
        # (NaN + -inf = NaN) in score_frag.
        mask_u32 = T.view(mask_block, shape=(mask_pad // 2,), dtype=T.uint32)
        rb_hi = T.alloc_local((2,), T.uint32)
        for octave in T.unroll(2):
            rb_hi[octave] = T.shift_left(row_bit_lo[octave], T.uint32(16))
        for g in T.unroll(n_cols_per_warp // 8):
            col_pair = (n_warp * n_cols_per_warp + g * 8) // 2 + t_col
            m_pair = mask_u32[col_pair]
            base_col = col_pair * 2
            for octave in T.unroll(2):
                h = warp_m * _MMA_M + octave * 8 + row_in_8
                score_frag[h, base_col] = T.if_then_else(
                    (m_pair & row_bit_lo[octave]) != T.uint32(0),
                    score_frag[h, base_col],
                    -T.infinity(T.float32),
                )
                score_frag[h, base_col + 1] = T.if_then_else(
                    (m_pair & rb_hi[octave]) != T.uint32(0),
                    score_frag[h, base_col + 1],
                    -T.infinity(T.float32),
                )

    @T.macro
    def matmul_qk(
        score_frag,
        kv_shared,
        k_slot,
        q_shared,
        q_local,
        mask_block,
        block,
        row_bit_lo,
        valid_count,
        tx,
        block_base,
    ):
        warp_id = tx // 32
        warp_m = warp_id // qk_n_warps
        n_warp = warp_id % qk_n_warps
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4

        if block_q == 1:
            init_score_bq1(
                score_frag,
                block,
                valid_count,
                warp_m,
                n_warp,
                row_in_8,
                t_col,
                block_base,
            )
        else:
            T.fill(score_frag, 0.0)

        a_local = T.alloc_local((4,), T.uint32) if use_shortcut else None
        a_row = warp_m * _MMA_M + (lane % 16)
        a_col_off = (lane // 16) * elems_per_16B
        b_row_base = n_warp * n_cols_per_warp + (lane & 7) + ((lane >> 4) * 8)
        b_col_off = ((lane >> 3) & 1) * elems_per_16B

        if not use_shortcut and n_tiles_per_warp >= 2:
            # 2-slot ring across all (kt, nt) tiles overlaps every ldmatrix
            # with an MMA across both nt and kt boundaries while reducing
            # b_local register pressure from n_tiles_per_warp * 4 to 8 u32s.
            b_local = T.alloc_local((8,), T.uint32)
            total_steps = k_tiles * n_tiles_per_warp
            T.ptx_ldmatrix(
                False,
                4,
                T.access_ptr(
                    kv_shared[k_slot, b_row_base, b_col_off],
                    "r",
                    elems_per_16B,
                ),
                T.access_ptr(b_local[0], "w", 4),
            )
            for step in T.unroll(total_steps):
                kt = step // n_tiles_per_warp
                nt = step % n_tiles_per_warp
                cur_b = (step % 2) * 4
                nxt_b = ((step + 1) % 2) * 4
                if step + 1 < total_steps:
                    nxt_kt = (step + 1) // n_tiles_per_warp
                    nxt_nt = (step + 1) % n_tiles_per_warp
                    T.ptx_ldmatrix(
                        False,
                        4,
                        T.access_ptr(
                            kv_shared[
                                k_slot,
                                b_row_base + nxt_nt * _MMA_M,
                                nxt_kt * _MMA_K + b_col_off,
                            ],
                            "r",
                            elems_per_16B,
                        ),
                        T.access_ptr(b_local[nxt_b], "w", 4),
                    )
                T.ptx_mma(
                    T.float32,
                    mma_shape,
                    "row",
                    "col",
                    mma_dtype,
                    mma_dtype,
                    "fp32",
                    q_local.data,
                    kt * 4,
                    b_local.data,
                    cur_b,
                    score_frag.data,
                    nt * 8,
                    T.bool(False),
                )
        else:
            b_local = T.alloc_local((n_tiles_per_warp * 4,), T.uint32)
            for kt in T.unroll(k_tiles):
                if use_shortcut:
                    T.ptx_ldmatrix(
                        False,
                        4,
                        T.access_ptr(
                            q_shared[a_row, kt * _MMA_K + a_col_off], "r", elems_per_16B
                        ),
                        T.access_ptr(a_local[0], "w", 4),
                    )
                for nt in T.unroll(n_tiles_per_warp):
                    T.ptx_ldmatrix(
                        False,
                        4,
                        T.access_ptr(
                            kv_shared[
                                k_slot,
                                b_row_base + nt * _MMA_M,
                                kt * _MMA_K + b_col_off,
                            ],
                            "r",
                            elems_per_16B,
                        ),
                        T.access_ptr(b_local[nt * 4], "w", 4),
                    )
                for nt in T.unroll(n_tiles_per_warp):
                    T.ptx_mma(
                        T.float32,
                        mma_shape,
                        "row",
                        "col",
                        mma_dtype,
                        mma_dtype,
                        "fp32",
                        a_local.data if use_shortcut else q_local.data,
                        0 if use_shortcut else kt * 4,
                        b_local.data,
                        nt * 4,
                        score_frag.data,
                        nt * 8,
                        T.bool(False),
                    )

        if block_q > 1 and not defer_mask:
            apply_mask_multi_q(
                score_frag,
                mask_block,
                row_bit_lo,
                warp_m,
                n_warp,
                row_in_8,
                t_col,
            )

    @T.macro
    def qk_step(
        j,
        k_slot,
        score,
        kv_shared,
        q_shared,
        q_local,
        union_slots,
        mask_block,
        UnionedMasks,
        group_idx,
        row_bit_lo,
        tx,
        num_blocks,
        K,
        V,
        row_index,
        kv_head,
        valid_count,
        block_base,
    ):
        qk_wait = (
            min(stages - 1, 1)
            if defer_mask
            else (min(stages - 1, 2) if block_q > 1 else stages - 1)
        )
        k_ahead_blocks = stages // 2
        k_ahead_is_k = stages % 2 == 0
        if block_q > 1 and j == 0:
            T.ptx_wait_group(0)
        else:
            T.ptx_wait_group(qk_wait)
        T.sync_threads()
        matmul_qk(
            score,
            kv_shared,
            k_slot,
            q_shared,
            q_local,
            mask_block,
            j,
            row_bit_lo,
            valid_count,
            tx,
            block_base,
        )
        T.sync_threads()
        if block_q > 1 and (not defer_mask) and j + 1 < num_blocks:
            load_mask(
                UnionedMasks,
                mask_block,
                group_idx,
                j + 1,
                num_blocks,
                valid_count,
                tx,
                block_base,
            )
            T.ptx_commit_group()
        if j + k_ahead_blocks < num_blocks:
            load_kv(
                K if k_ahead_is_k else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                j + k_ahead_blocks,
                k_slot,
                tx,
            )
        T.ptx_commit_group()

    @T.macro
    def rescale_output_acc(output_acc, rescale_local, row_scale, tx):
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        for mi in T.unroll(pv_rows):
            for octave in T.unroll(2):
                h = m_base + mi * 16 + octave * 8 + row_in_8
                s = (
                    rescale_local[octave]
                    if direct_rescale
                    else row_scale[h * 4 + t_col]
                )
                for ct in T.unroll(pv_cols):
                    if fp8:
                        d_base = n_base + ct * 16 + t_col * 4
                        for k in T.unroll(4):
                            output_acc[h, d_base + k] = output_acc[h, d_base + k] * s
                    else:
                        d0 = n_base + ct * 16 + t_col * 2
                        output_acc[h, d0] = output_acc[h, d0] * s
                        output_acc[h, d0 + 1] = output_acc[h, d0 + 1] * s
                        output_acc[h, d0 + 8] = output_acc[h, d0 + 8] * s
                        output_acc[h, d0 + 9] = output_acc[h, d0 + 9] * s

    @T.macro
    def fast_reduce_max_and_softmax(
        j,
        score,
        mask_block,
        row_bit_lo,
        row_max_local,
        row_sum_local,
        rescale_local,
        row_scale_log2,
        reduce_smem,
        row_scale,
        p_shared,
        p_local,
        output_acc,
        tx,
    ):
        warp_id = tx // 32
        warp_m = warp_id // qk_n_warps
        n_warp = warp_id % qk_n_warps
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        m_val = T.alloc_local((2,), T.float32)
        cur = T.alloc_var(T.float32)
        new_max = T.alloc_var(T.float32)

        if defer_mask:
            apply_mask_multi_q(
                score, mask_block, row_bit_lo, warp_m, n_warp, row_in_8, t_col
            )

        # intra-warp reduce max (no cross warp reduce): Local + 4-lane max reduction (zero barriers, branch-free).
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            cur = row_max_local[octave]
            for g in T.unroll(n_cols_per_warp // 8):
                c0 = n_warp * n_cols_per_warp + g * 8 + t_col * 2
                for c in T.unroll(2):
                    cur = T.max(cur, score[h, c0 + c])
            cur = T.max(cur, T.shfl_xor(cur, 2))
            cur = T.max(cur, T.shfl_xor(cur, 1))
            m_val[octave] = cur
            if qk_n_warps > 1:
                reduce_smem[n_warp, h * 4 + t_col] = cur
        if qk_n_warps > 1:
            T.sync_threads()

        # Combine across qk_n_warps & compute rescale (branch-free across lanes).
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            prev_max = row_max_local[octave]
            new_max = m_val[octave]
            if qk_n_warps == 2:
                new_max = T.max(new_max, reduce_smem[1 - n_warp, h * 4 + t_col])
            elif qk_n_warps > 2:
                for w in T.unroll(qk_n_warps):
                    new_max = T.max(new_max, reduce_smem[w, h * 4 + t_col])
            row_max_local[octave] = new_max
            scale_log2_r = (
                row_scale_log2[octave] if q_bf16_to_fp8 else T.float32(sm_scale_log2)
            )
            rescale_local[octave] = T.exp2((prev_max - new_max) * scale_log2_r)
            if not direct_rescale:
                row_scale[h * 4 + t_col] = rescale_local[octave]

        # Fuse exp2 + quantize/pack (to p_local or p_shared) + row_sum accumulation.
        p_vec = T.alloc_local((4 if fp8 else 2,), T.float32)
        if use_shortcut:
            p_word = T.alloc_local((elems_per_u32,), dtype)
            p_word_u32 = T.view(p_word, shape=(1,), dtype=T.uint32)
        for octave in T.unroll(2):
            h = warp_m * _MMA_M + octave * 8 + row_in_8
            scale_log2 = (
                row_scale_log2[octave] if q_bf16_to_fp8 else T.float32(sm_scale_log2)
            )
            neg_max = p_bias - row_max_local[octave] * scale_log2
            row_sum_local[octave] = row_sum_local[octave] * rescale_local[octave]
            for g in T.unroll(n_cols_per_warp // 16):
                base = n_warp * n_cols_per_warp + g * 16
                lo = base + t_col * 2
                hi = lo + 8
                if fp8:
                    p_vec[0] = T.exp2(score[h, lo] * scale_log2 + neg_max)
                    p_vec[1] = T.exp2(score[h, lo + 1] * scale_log2 + neg_max)
                    p_vec[2] = T.exp2(score[h, hi] * scale_log2 + neg_max)
                    p_vec[3] = T.exp2(score[h, hi + 1] * scale_log2 + neg_max)
                    if use_shortcut:
                        for k in T.vectorized(4):
                            p_word[k] = T.Cast(T.float8_e4m3fn, p_vec[k])
                        p_local[g * 2 + octave] = p_word_u32[0]
                    else:
                        for k in T.vectorized(4):
                            p_shared[h, base + t_col * 4 + k] = T.Cast(
                                T.float8_e4m3fn, p_vec[k]
                            )
                    row_sum_local[octave] = row_sum_local[octave] + (
                        (p_vec[0] + p_vec[1]) + (p_vec[2] + p_vec[3])
                    )
                else:
                    for half_idx in T.unroll(2):
                        col_h = lo + half_idx * 8
                        p_vec[0] = T.exp2(score[h, col_h] * scale_log2 + neg_max)
                        p_vec[1] = T.exp2(score[h, col_h + 1] * scale_log2 + neg_max)
                        if use_shortcut:
                            for k in T.vectorized(2):
                                p_word[k] = T.Cast(T.bfloat16, p_vec[k])
                            p_local[g * 4 + half_idx * 2 + octave] = p_word_u32[0]
                        else:
                            for k in T.vectorized(2):
                                p_shared[h, col_h + k] = T.Cast(T.bfloat16, p_vec[k])
                        row_sum_local[octave] = row_sum_local[octave] + (
                            p_vec[0] + p_vec[1]
                        )

        # Overlap output_acc rescaling with in-flight V cp.async when pv_m_warps == qk_m_warps.
        if direct_rescale and j > 0:
            rescale_output_acc(output_acc, rescale_local, row_scale, tx)

    @T.macro
    def pv_load_stage(
        p_shared,
        kv_shared,
        v_slot,
        A_atom,
        B_atom,
        raw_low,
        raw_high,
        m_base,
        n_base,
        lane,
        ki,
        stage,
    ):
        n_pairs = pv_n_cols // 32
        if fp8:
            raw_base = stage * n_pairs * 4
            for pair in T.unroll(n_pairs):
                v_col = n_base + pair * 32
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32, v_col], "r", 16),
                    T.access_ptr(raw_low[raw_base + pair * 4], "w", 4),
                    1,
                    False,
                )
                T.tix_ldmatrix_swzl(
                    True,
                    4,
                    T.access_ptr(kv_shared[v_slot, ki * 32 + 16, v_col], "r", 16),
                    T.access_ptr(raw_high[raw_base + pair * 4], "w", 4),
                    1,
                    False,
                )
        else:
            b_base = stage * pv_cols * 4
            for ct in T.unroll(pv_cols):
                T.ptx_ldmatrix(
                    True,
                    4,
                    T.access_ptr(
                        kv_shared[
                            v_slot,
                            ki * 16 + (lane % 16),
                            n_base + ct * 16 + (lane // 16) * 8,
                        ],
                        "r",
                        8,
                    ),
                    T.access_ptr(B_atom[b_base + ct * 4], "w", 4),
                )
        a_base = stage * pv_rows * 4
        for mi in T.unroll(pv_rows):
            T.tix_ldmatrix_swzl(
                False,
                4,
                T.access_ptr(
                    p_shared[m_base + mi * 16, ki * _MMA_K], "r", elems_per_16B
                ),
                T.access_ptr(A_atom[a_base + mi * 4], "w", 4),
                1,
                False,
            )

    def _emit_pv_zigzag_mma(A_atom, B_atom, output_acc, a_stage_off, b_stage_off):
        for mi in range(pv_rows):
            cols = range(pv_cols) if mi % 2 == 0 else range(pv_cols - 1, -1, -1)
            for ct in cols:
                T.evaluate(
                    T.ptx_mma(
                        T.float32,
                        mma_shape,
                        "row",
                        "col",
                        mma_dtype,
                        mma_dtype,
                        "fp32",
                        A_atom.data,
                        a_stage_off + mi * 4,
                        B_atom.data,
                        b_stage_off + ct * 4,
                        output_acc.data,
                        (mi * pv_cols + ct) * 8,
                        T.bool(False),
                    )
                )

    @T.macro
    def pv_gemm(p_shared, p_local, kv_shared, v_slot, output_acc, tx):
        k_steps = block_n // _MMA_K
        n_pairs = pv_n_cols // 32
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols

        if not use_shortcut:
            assert k_steps % 2 == 0, (
                f"expected even k_steps for split PV, got {k_steps}"
            )
            a_stride = pv_rows * 4
            b_stride = pv_cols * 4
            raw_stride = n_pairs * 4
            A_atom = T.alloc_local((2 * a_stride,), T.uint32)
            B_atom = T.alloc_local((b_stride if fp8 else 2 * b_stride,), T.uint32)
            raw_low = T.alloc_local((2 * raw_stride,), T.uint32) if fp8 else None
            raw_high = T.alloc_local((2 * raw_stride,), T.uint32) if fp8 else None
            lane = tx % 32

            # Prologue: prefetch ki = 0 into stage 0 (V first to start FP8 __byte_perm earlier).
            pv_load_stage(
                p_shared,
                kv_shared,
                v_slot,
                A_atom,
                B_atom,
                raw_low,
                raw_high,
                m_base,
                n_base,
                lane,
                0,
                0,
            )
            for ki2 in T.serial(k_steps // 2):
                # Phase 0: prefetch ki2 * 2 + 1 -> stage 1, compute ki2 * 2 from stage 0.
                pv_load_stage(
                    p_shared,
                    kv_shared,
                    v_slot,
                    A_atom,
                    B_atom,
                    raw_low,
                    raw_high,
                    m_base,
                    n_base,
                    lane,
                    ki2 * 2 + 1,
                    1,
                )
                if fp8:
                    for pair in T.unroll(n_pairs):
                        for half in T.unroll(2):
                            ct = pair * 2 + half
                            lo0 = raw_low[pair * 4 + half * 2]
                            lo1 = raw_low[pair * 4 + half * 2 + 1]
                            hi0 = raw_high[pair * 4 + half * 2]
                            hi1 = raw_high[pair * 4 + half * 2 + 1]
                            B_atom[ct * 4 + 0] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x6420
                            )
                            B_atom[ct * 4 + 1] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x6420
                            )
                            B_atom[ct * 4 + 2] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x7531
                            )
                            B_atom[ct * 4 + 3] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x7531
                            )
                _emit_pv_zigzag_mma(A_atom, B_atom, output_acc, 0, 0)
                # Phase 1: prefetch ki2 * 2 + 2 -> stage 0, compute ki2 * 2 + 1 from stage 1.
                if k_steps > 2:
                    if ki2 * 2 + 2 < k_steps:
                        pv_load_stage(
                            p_shared,
                            kv_shared,
                            v_slot,
                            A_atom,
                            B_atom,
                            raw_low,
                            raw_high,
                            m_base,
                            n_base,
                            lane,
                            ki2 * 2 + 2,
                            0,
                        )
                if fp8:
                    for pair in T.unroll(n_pairs):
                        for half in T.unroll(2):
                            ct = pair * 2 + half
                            lo0 = raw_low[raw_stride + pair * 4 + half * 2]
                            lo1 = raw_low[raw_stride + pair * 4 + half * 2 + 1]
                            hi0 = raw_high[raw_stride + pair * 4 + half * 2]
                            hi1 = raw_high[raw_stride + pair * 4 + half * 2 + 1]
                            B_atom[ct * 4 + 0] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x6420
                            )
                            B_atom[ct * 4 + 1] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x6420
                            )
                            B_atom[ct * 4 + 2] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x7531
                            )
                            B_atom[ct * 4 + 3] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x7531
                            )
                _emit_pv_zigzag_mma(
                    A_atom, B_atom, output_acc, a_stride, 0 if fp8 else b_stride
                )
        else:
            raw_buf = 4 if n_pairs == 1 else 8
            b_buf = 4 if fp8 else pv_cols * 4
            B_atom = T.alloc_local((b_buf,), T.uint32)
            raw_low = T.alloc_local((raw_buf,), T.uint32) if fp8 else None
            raw_high = T.alloc_local((raw_buf,), T.uint32) if fp8 else None

            # Unroll ki when reading register-resident p_local so p_local stays in
            # registers rather than spilling to local memory.
            for ki in T.unroll(k_steps):
                if fp8:
                    T.tix_ldmatrix_swzl(
                        True,
                        4,
                        T.access_ptr(kv_shared[v_slot, ki * 32, n_base], "r", 16),
                        T.access_ptr(raw_low[0], "w", 4),
                        1,
                        False,
                    )
                    T.tix_ldmatrix_swzl(
                        True,
                        4,
                        T.access_ptr(kv_shared[v_slot, ki * 32 + 16, n_base], "r", 16),
                        T.access_ptr(raw_high[0], "w", 4),
                        1,
                        False,
                    )
                    for pair in T.unroll(n_pairs):
                        cur_b = (pair % 2) * 4 if n_pairs > 1 else 0
                        nxt_b = ((pair + 1) % 2) * 4 if n_pairs > 1 else 0
                        if pair + 1 < n_pairs:
                            v_col_n = n_base + (pair + 1) * 32
                            T.tix_ldmatrix_swzl(
                                True,
                                4,
                                T.access_ptr(
                                    kv_shared[v_slot, ki * 32, v_col_n], "r", 16
                                ),
                                T.access_ptr(raw_low[nxt_b], "w", 4),
                                1,
                                False,
                            )
                            T.tix_ldmatrix_swzl(
                                True,
                                4,
                                T.access_ptr(
                                    kv_shared[v_slot, ki * 32 + 16, v_col_n], "r", 16
                                ),
                                T.access_ptr(raw_high[nxt_b], "w", 4),
                                1,
                                False,
                            )
                        for half in T.unroll(2):
                            lo0 = raw_low[cur_b + half * 2]
                            lo1 = raw_low[cur_b + half * 2 + 1]
                            hi0 = raw_high[cur_b + half * 2]
                            hi1 = raw_high[cur_b + half * 2 + 1]
                            B_atom[0] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x6420
                            )
                            B_atom[1] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x6420
                            )
                            B_atom[2] = T.call_pure_extern(
                                T.uint32, "__byte_perm", lo0, lo1, 0x7531
                            )
                            B_atom[3] = T.call_pure_extern(
                                T.uint32, "__byte_perm", hi0, hi1, 0x7531
                            )
                            for mi in T.unroll(pv_rows):
                                T.ptx_mma(
                                    T.float32,
                                    "m16n16k32",
                                    "row",
                                    "col",
                                    "e4m3",
                                    "e4m3",
                                    "fp32",
                                    p_local.data,
                                    ki * 4,
                                    B_atom.data,
                                    0,
                                    output_acc.data,
                                    (mi * pv_cols + pair * 2 + half) * 8,
                                    T.bool(False),
                                )
                else:
                    lane = tx % 32
                    for ct in T.unroll(pv_cols):
                        T.ptx_ldmatrix(
                            True,
                            4,
                            T.access_ptr(
                                kv_shared[
                                    v_slot,
                                    ki * 16 + (lane % 16),
                                    n_base + ct * 16 + (lane // 16) * 8,
                                ],
                                "r",
                                8,
                            ),
                            T.access_ptr(B_atom[ct * 4], "w", 4),
                        )
                    for ct in T.unroll(pv_cols):
                        for mi in T.unroll(pv_rows):
                            T.ptx_mma(
                                T.float32,
                                "m16n16k16",
                                "row",
                                "col",
                                "bf16",
                                "bf16",
                                "fp32",
                                p_local.data,
                                ki * 4,
                                B_atom.data,
                                ct * 4,
                                output_acc.data,
                                (mi * pv_cols + ct) * 8,
                                T.bool(False),
                            )

    @T.macro
    def pv_step(
        j,
        v_slot,
        p_shared,
        p_local,
        kv_shared,
        output_acc,
        union_slots,
        mask_block,
        UnionedMasks,
        tx,
        num_blocks,
        K,
        V,
        row_index,
        kv_head,
        UnionedSlots,
        group_idx,
        valid_count,
        rescale_local,
        row_scale,
        block_base,
    ):
        v_ahead_blocks = (stages + 1) // 2
        v_ahead_is_k = stages % 2 == 1
        T.ptx_wait_group(stages - 1)
        T.sync_threads()
        if defer_mask and j + 1 < num_blocks:
            load_mask(
                UnionedMasks,
                mask_block,
                group_idx,
                j + 1,
                num_blocks,
                valid_count,
                tx,
                block_base,
            )
            T.ptx_commit_group()
        if (not direct_rescale) and j > 0:
            rescale_output_acc(output_acc, rescale_local, row_scale, tx)
        pv_gemm(p_shared, p_local, kv_shared, v_slot, output_acc, tx)
        T.sync_threads()
        if j + v_ahead_blocks < num_blocks:
            load_kv(
                K if v_ahead_is_k else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                j + v_ahead_blocks,
                v_slot,
                tx,
            )
        if j + stages + 1 < num_blocks:
            load_slots(
                UnionedSlots,
                union_slots,
                group_idx,
                j + stages + 1,
                1,
                num_blocks,
                valid_count,
                tx,
                threads,
                block_base,
            )
        T.ptx_commit_group()

    @T.macro
    def prologue_gather_kv(t, kv, kv_shared, union_slots, row_index, kv_head, tx):
        load_kv(
            kv,
            kv_shared,
            union_slots,
            row_index,
            kv_head,
            t // 2,
            t,
            tx,
        )
        T.ptx_commit_group()

    def prologue_gathers_kv(kv_shared, union_slots, row_index, kv_head, K, V, tx):
        for t in range(stages):
            prologue_gather_kv(
                t,
                K if t % 2 == 0 else V,
                kv_shared,
                union_slots,
                row_index,
                kv_head,
                tx,
            )

    @T.macro
    def store_output_row(
        Output, output_acc, out_vec, q_row, head, h, inv_s, n_base, t_col
    ):
        T.assume(q_row >= 0)
        T.assume(q_row < num_queries)
        T.assume(head >= 0)
        T.assume(head < num_q_heads)
        for ct in T.unroll(pv_cols):
            if fp8:
                d_base = n_base + ct * 16 + t_col * 4
                for k in T.unroll(4):
                    out_vec[k] = output_acc[h, d_base + k] * inv_s
                for k in T.vectorized(4):
                    Output[q_row, head, d_base + k] = T.Cast(T.bfloat16, out_vec[k])
            else:
                d0 = n_base + ct * 16 + t_col * 2
                for half_idx in T.unroll(2):
                    d_h = d0 + half_idx * 8
                    out_vec[0] = output_acc[h, d_h] * inv_s
                    out_vec[1] = output_acc[h, d_h + 1] * inv_s
                    for k in T.vectorized(2):
                        Output[q_row, head, d_h + k] = T.Cast(T.bfloat16, out_vec[k])

    @T.macro
    def store_output(Output, output_acc, inv_sum, q_base, kv_head, tx):
        # Hoist row bounds, q/head int32 division, and inv_sum loads per row;
        # emit vectorized 64-bit (FP8 x4) or 32-bit (BF16 x2) BF16 stores.
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        out_vec = T.alloc_local((4 if fp8 else 2,), T.float32)
        if block_q > 1:
            q_var = T.alloc_var(T.int32)
            head_var = T.alloc_var(T.int32)
        for mi in T.unroll(pv_rows):
            for octave in T.unroll(2):
                h = m_base + mi * 16 + octave * 8 + row_in_8
                if h < group_rows:
                    if block_q > 1:
                        # Keep row/head division in int32; widen only the final linear offset.
                        q_var = q_base + h // q_per_kv
                        if q_var < num_queries:
                            head_var = kv_head * q_per_kv + h % q_per_kv
                            store_output_row(
                                Output,
                                output_acc,
                                out_vec,
                                q_var,
                                head_var,
                                h,
                                inv_sum[h],
                                n_base,
                                t_col,
                            )
                    else:
                        head = kv_head * q_per_kv + h
                        store_output_row(
                            Output,
                            output_acc,
                            out_vec,
                            q_base,
                            head,
                            h,
                            inv_sum[h],
                            n_base,
                            t_col,
                        )

    @T.macro
    def store_partial_acc(PartialAcc, output_acc, group_idx, kv_head, split_idx, tx):
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        vec4 = T.alloc_local((4,), T.float32) if fp8 else None
        for mi in T.unroll(pv_rows):
            for octave in T.unroll(2):
                h = m_base + mi * 16 + octave * 8 + row_in_8
                if h < group_rows:
                    for ct in T.unroll(pv_cols):
                        if fp8:
                            d_base = n_base + ct * 16 + t_col * 4
                            for k in T.unroll(4):
                                vec4[k] = output_acc[h, d_base + k]
                            for k in T.vectorized(4):
                                PartialAcc[
                                    group_idx, kv_head, split_idx, h, d_base + k
                                ] = vec4[k]
                        else:
                            d0 = n_base + ct * 16 + t_col * 2
                            for half_idx in T.unroll(2):
                                d_h = d0 + half_idx * 8
                                for k in T.vectorized(2):
                                    PartialAcc[
                                        group_idx, kv_head, split_idx, h, d_h + k
                                    ] = output_acc[h, d_h + k]

    @T.macro
    def accumulate_partial_acc(
        PartialAcc, split_weights, output_acc, group_idx, kv_head, tx
    ):
        warp_id = tx // 32
        warp_m = warp_id // pv_n_warps
        warp_n = warp_id % pv_n_warps
        m_base = warp_m * pv_rows * 16
        n_base = warp_n * pv_n_cols
        lane = tx % 32
        row_in_8 = lane // 4
        t_col = lane % 4
        vec4 = T.alloc_local((4,), T.float32) if fp8 else None
        w_var = T.alloc_var(T.float32)
        for part in T.unroll(num_splits):
            for mi in T.unroll(pv_rows):
                for octave in T.unroll(2):
                    h = m_base + mi * 16 + octave * 8 + row_in_8
                    if h < group_rows:
                        w_var = split_weights[part, h]
                        for ct in T.unroll(pv_cols):
                            if fp8:
                                d_base = n_base + ct * 16 + t_col * 4
                                for k in T.vectorized(4):
                                    vec4[k] = PartialAcc[
                                        group_idx, kv_head, part, h, d_base + k
                                    ]
                                for k in T.unroll(4):
                                    output_acc[h, d_base + k] = (
                                        output_acc[h, d_base + k] + w_var * vec4[k]
                                    )
                            else:
                                d0 = n_base + ct * 16 + t_col * 2
                                for half_idx in T.unroll(2):
                                    d_h = d0 + half_idx * 8
                                    for k in T.vectorized(2):
                                        output_acc[h, d_h + k] = (
                                            output_acc[h, d_h + k]
                                            + w_var
                                            * PartialAcc[
                                                group_idx, kv_head, part, h, d_h + k
                                            ]
                                        )

    @T.prim_func
    def _sparse_qsa_fwd(
        Q: T.Tensor((num_queries, num_q_heads, head_dim), q_tensor_dtype),
        K: T.Tensor((num_slots, num_kv_heads, head_dim), dtype),
        V: T.Tensor((num_slots, num_kv_heads, head_dim), dtype),
        UnionedSlots: T.Tensor((num_groups, capacity), T.int32),
        UnionedMasks: T.Tensor((num_groups, capacity), T.int16),
        ValidCounts: T.Tensor((num_groups,), T.int32),
        PartialMax: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows), T.float32
        ),
        PartialSum: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows), T.float32
        ),
        PartialAcc: T.Tensor(
            (num_groups, num_kv_heads, num_splits, group_rows, head_dim),
            T.float32,
        ),
        Counters: T.Tensor((num_groups, num_kv_heads), T.int32),
        Output: T.Tensor((num_queries, num_q_heads, head_dim), T.bfloat16),
    ):
        # Place query groups on blockIdx.x so adjacent SMs co-schedule nearby
        # groups sharing the same kv_head (maximizing L2 KV hit rate in prefill
        # and multi-query verify).
        if num_splits == 1:
            kernel_grid = (T.ceildiv(num_queries, block_q), num_kv_heads)
        else:
            kernel_grid = (
                T.ceildiv(num_queries, block_q),
                num_kv_heads,
                num_splits,
            )
        with T.Kernel(*kernel_grid, threads=threads) as block_ids:
            grid_x = block_ids[1]
            grid_y = block_ids[0]
            T.assume(num_slots <= max_slots)

            kv_shared = T.alloc_shared((stages, block_n, head_dim), dtype)
            q_shared = (
                T.alloc_shared((block_m, head_dim), dtype) if use_shortcut else None
            )
            q_local = None if use_shortcut else T.alloc_local((k_tiles * 4,), T.uint32)
            p_shared = (
                None if use_shortcut else T.alloc_shared((block_m, block_n), dtype)
            )
            p_local = (
                T.alloc_local(((block_n // _MMA_K) * 4,), T.uint32)
                if use_shortcut
                else None
            )
            reduce_smem = (
                T.alloc_shared((qk_n_warps, block_m * 4), T.float32)
                if qk_n_warps > 1
                else None
            )
            row_scale = (
                None if direct_rescale else T.alloc_shared((block_m * 4,), T.float32)
            )
            inv_sum = T.alloc_shared((stat_len,), T.float32)
            union_slots = T.alloc_shared((ring_size, union_slots_cols), T.int32)
            mask_block = T.alloc_shared((mask_pad,), T.int16) if block_q > 1 else None
            score = T.alloc_fragment((block_m, block_n), T.float32)
            output_acc = T.alloc_fragment((block_m, head_dim), T.float32)
            layouts = {
                kv_shared: (
                    make_half_bank_swizzled_layout(kv_shared)
                    if fp8
                    else make_quarter_bank_swizzled_layout(kv_shared)
                ),
                score: score_layout,
                output_acc: output_layout,
            }
            if use_shortcut:
                layouts[q_shared] = make_swizzled_layout(q_shared)
            else:
                layouts[p_shared] = make_half_bank_swizzled_layout(p_shared)
            T.annotate_layout(layouts)

            row_bit_lo = T.alloc_local((2,), T.uint32) if block_q > 1 else None
            row_scale_log2 = T.alloc_local((2,), T.float32) if q_bf16_to_fp8 else None
            row_max_local = T.alloc_local((2,), T.float32)
            row_sum_local = T.alloc_local((2,), T.float32)
            rescale_local = T.alloc_local((2,), T.float32)
            if num_splits > 1:
                # Allocate after swizzled tiles to preserve their alignment.
                last_arrival = T.alloc_shared((1,), T.int32)
                split_weights = T.alloc_shared((num_splits, block_m), T.float32)
            row_index = T.alloc_var(T.int32)
            num_union_local = T.alloc_var(T.int32)

            tx = T.get_thread_binding()
            kv_head = grid_x
            q_base = grid_y * block_q
            T.assume(num_queries <= max_queries)
            T.assume(q_base >= 0)
            T.assume(q_base < max_queries)
            T.assume(grid_y < num_groups)

            num_union_local = ValidCounts[grid_y]
            if num_splits == 1:
                block_base = 0
                num_blocks = (num_union_local + block_n - 1) // block_n
                T.assume(num_blocks >= 0)
            else:
                split_idx = block_ids[2]
                union_blocks = (num_union_local + block_n - 1) // block_n
                blocks_per_split = (union_blocks + num_splits - 1) // num_splits
                block_base = split_idx * blocks_per_split
                num_blocks = T.max(
                    T.min(union_blocks - block_base, blocks_per_split), 0
                )
                T.assume(num_blocks >= 0)
            T.assume(num_blocks <= max_blocks)

            load_slots(
                UnionedSlots,
                union_slots,
                grid_y,
                0,
                stages + 1,
                num_blocks,
                num_union_local,
                tx,
                threads,
                block_base,
            )
            T.ptx_commit_group()

            if use_shortcut and not q_bf16_to_fp8:
                load_q_shared(Q, q_shared, row_scale_log2, q_base, kv_head, tx)
                T.ptx_commit_group()
            elif (not use_shortcut) and (not defer_mask):
                # Overlaps Q load & dynamic FP8 quantization with in-flight load_slots.
                load_q_fragment(Q, q_local, row_scale_log2, q_base, kv_head, tx)

            T.ptx_wait_group(1 if (use_shortcut and not q_bf16_to_fp8) else 0)
            T.sync_threads()
            prologue_gathers_kv(kv_shared, union_slots, row_index, kv_head, K, V, tx)
            if block_q > 1:
                load_mask(
                    UnionedMasks,
                    mask_block,
                    grid_y,
                    0,
                    num_blocks,
                    num_union_local,
                    tx,
                    block_base,
                )
                T.ptx_commit_group()

            if use_shortcut and q_bf16_to_fp8:
                # Overlaps BF16->FP8 dynamic Q quantization with prologue K/V gathers.
                load_q_shared(Q, q_shared, row_scale_log2, q_base, kv_head, tx)
            elif (not use_shortcut) and defer_mask:
                # Overlaps Q load & dynamic FP8 quantization with prologue K/V gathers.
                load_q_fragment(Q, q_local, row_scale_log2, q_base, kv_head, tx)

            if block_q > 1:
                warp_m_init = (tx // 32) // qk_n_warps
                row_in_8_init = (tx % 32) // 4
                for octave in T.unroll(2):
                    h_init = warp_m_init * _MMA_M + octave * 8 + row_in_8_init
                    bit_pos = T.cast(
                        T.if_then_else(
                            h_init // q_per_kv < block_q, h_init // q_per_kv, 15
                        ),
                        T.uint32,
                    )
                    row_bit_lo[octave] = T.shift_left(T.cast(1, T.uint32), bit_pos)

            for octave in T.unroll(2):
                row_sum_local[octave] = 0.0
                row_max_local[octave] = _NEG_INF_SOFTMAX
            T.fill(output_acc, 0)

            if use_shortcut and not q_bf16_to_fp8:
                T.ptx_wait_group(stages + (1 if block_q > 1 else 0))
                T.sync_threads()

            for j in T.serial(num_blocks):
                k_slot = T.truncmod(2 * j, stages)
                v_slot = T.truncmod(2 * j + 1, stages)
                qk_step(
                    j,
                    k_slot,
                    score,
                    kv_shared,
                    q_shared,
                    q_local,
                    union_slots,
                    mask_block,
                    UnionedMasks,
                    grid_y,
                    row_bit_lo,
                    tx,
                    num_blocks,
                    K,
                    V,
                    row_index,
                    kv_head,
                    num_union_local,
                    block_base,
                )

                fast_reduce_max_and_softmax(
                    j,
                    score,
                    mask_block,
                    row_bit_lo,
                    row_max_local,
                    row_sum_local,
                    rescale_local,
                    row_scale_log2,
                    reduce_smem,
                    row_scale,
                    p_shared,
                    p_local,
                    output_acc,
                    tx,
                )

                pv_step(
                    j,
                    v_slot,
                    p_shared,
                    p_local,
                    kv_shared,
                    output_acc,
                    union_slots,
                    mask_block,
                    UnionedMasks,
                    tx,
                    num_blocks,
                    K,
                    V,
                    row_index,
                    kv_head,
                    UnionedSlots,
                    grid_y,
                    num_union_local,
                    rescale_local,
                    row_scale,
                    block_base,
                )

            # Drain any unreached prologue gathers before reusing smem in epilogue.
            T.ptx_wait_group(0)
            T.sync_threads()

            warp_id_ep = tx // 32
            warp_m_ep = warp_id_ep // qk_n_warps
            n_warp_ep = warp_id_ep % qk_n_warps
            lane_ep = tx % 32
            row_in_8_ep = lane_ep // 4
            t_col_ep = lane_ep % 4
            s_val_ep = T.alloc_var(T.float32)
            tot_ep = T.alloc_var(T.float32)

            for octave in T.unroll(2):
                h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                s_val_ep = row_sum_local[octave]
                s_val_ep = s_val_ep + T.shfl_xor(s_val_ep, 2)
                s_val_ep = s_val_ep + T.shfl_xor(s_val_ep, 1)
                if qk_n_warps > 1:
                    reduce_smem[n_warp_ep, h * 4 + t_col_ep] = s_val_ep
                else:
                    row_sum_local[octave] = s_val_ep

            if qk_n_warps > 1:
                T.sync_threads()
                if n_warp_ep == 0 and t_col_ep == 0:
                    for octave in T.unroll(2):
                        h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                        tot_ep = 0.0
                        for w in T.unroll(qk_n_warps):
                            tot_ep = tot_ep + reduce_smem[w, h * 4]
                        row_sum_local[octave] = tot_ep

            if num_splits == 1:
                if n_warp_ep == 0 and t_col_ep == 0:
                    for octave in T.unroll(2):
                        h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                        inv_sum[h] = T.if_then_else(
                            row_sum_local[octave] > 0,
                            1.0 / row_sum_local[octave],
                            0.0,
                        )
                T.sync_threads()
                store_output(Output, output_acc, inv_sum, q_base, kv_head, tx)
            else:
                if n_warp_ep == 0 and t_col_ep == 0:
                    for octave in T.unroll(2):
                        h = warp_m_ep * _MMA_M + octave * 8 + row_in_8_ep
                        if h < group_rows:
                            if q_bf16_to_fp8:
                                PartialMax[grid_y, kv_head, split_idx, h] = (
                                    T.if_then_else(
                                        row_sum_local[octave] > 0.0,
                                        row_max_local[octave] * row_scale_log2[octave],
                                        T.float32(_NEG_INF_SOFTMAX),
                                    )
                                )
                            else:
                                PartialMax[grid_y, kv_head, split_idx, h] = (
                                    row_max_local[octave]
                                )
                            PartialSum[grid_y, kv_head, split_idx, h] = row_sum_local[
                                octave
                            ]
                store_partial_acc(
                    PartialAcc, output_acc, grid_y, kv_head, split_idx, tx
                )
                T.sync_threads()
                if tx == 0:
                    arrival = T.atomic_add(
                        Counters[grid_y, kv_head],
                        1,
                        memory_order="acq_rel",
                        return_prev=True,
                    )
                    last_arrival[0] = T.if_then_else(arrival == num_splits - 1, 1, 0)
                T.sync_threads()
                if last_arrival[0] == 1:
                    # Single-barrier split merge: compute all split weights &
                    # inv_sum in one pass, then vector-accumulate PartialAcc.
                    pmax_local = T.alloc_local((num_splits,), T.float32)
                    m_max_sp = T.alloc_var(T.float32)
                    m_sum_sp = T.alloc_var(T.float32)
                    if tx < group_rows:
                        m_max_sp = _NEG_INF_SOFTMAX
                        for part in T.unroll(num_splits):
                            pm = PartialMax[grid_y, kv_head, part, tx]
                            pmax_local[part] = pm
                            m_max_sp = T.max(m_max_sp, pm)
                        m_sum_sp = 0.0
                        for part in T.unroll(num_splits):
                            w = (
                                T.exp2(pmax_local[part] - m_max_sp)
                                if q_bf16_to_fp8
                                else T.exp2(
                                    (pmax_local[part] - m_max_sp) * sm_scale_log2
                                )
                            )
                            split_weights[part, tx] = w
                            m_sum_sp = (
                                m_sum_sp + w * PartialSum[grid_y, kv_head, part, tx]
                            )
                        inv_sum[tx] = T.if_then_else(m_sum_sp > 0, 1.0 / m_sum_sp, 0.0)
                    T.sync_threads()
                    T.fill(output_acc, 0)
                    accumulate_partial_acc(
                        PartialAcc, split_weights, output_acc, grid_y, kv_head, tx
                    )
                    store_output(Output, output_acc, inv_sum, q_base, kv_head, tx)
                    T.sync_threads()
                    if tx == 0:
                        T.atomic_store(
                            Counters[grid_y, kv_head],
                            0,
                            memory_order="release",
                        )

    return _sparse_qsa_fwd

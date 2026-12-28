// SPDX-License-Identifier: Apache-2.0
// PPU SM89 High-Throughput Fused KDA Sigmoid-Gated RMSNorm +
// CP Interleave Reorder + Dynamic Per-Token FP8 E4M3 Quantization CUDA JIT Kernel (v2).
//
// Key kernel optimizations (v2):
//   1. Iterates contiguous OUTPUT `dst_row` so FP8 `out_q` and `out_s` writes are
//      100% coalesced (eliminates 16-way scattered DRAM writes).
//   2. 1 warp = 1 whole token (ZERO __syncthreads(), ZERO bytes SMEM, 8 warps/CTA
//      for high concurrent warp occupancy across SMs).
//   3. For even head counts (H=4,6,8,12,16), each warp splits into 2 half-warps
//      (16 lanes/head x 8 BF16s = 128) issuing 128-bit `uint4` loads for x/gate,
//      4-shuffle half-warp RMSNorm, and 128B cache-line-aligned `uint2` FP8 stores.
//   4. Hardware SFU `rsqrtf()` + `__expf()` + `__fdividef()` + PPU native
//      `abs.bf16x2` / `max.bf16x2` / `cvt.rn.satfinite.e4m3x2.f32`.
//   5. Pure 32-bit unsigned index inversion (`dst_row -> src_t`): zero 64-bit
//      div/mod; compile-time power-of-2 bit-shift fast path for 4K..128K +
//      Granlund-Montgomery 32-bit `FastDivMod` (`__umulhi`) for arbitrary lengths.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang::kda_gate_norm_interleave_fp8_ppu {

constexpr float kFp8E4M3Max = 448.0f;
constexpr int kHeadDim = 128;
constexpr int kWarpsPerCTA = 8;

struct FastDivMod32 {
  uint32_t d;
  uint32_t mul;
  uint32_t shift;
  uint32_t mask;
  uint32_t is_pow2;

  static FastDivMod32 make(uint32_t divisor) {
    FastDivMod32 fm{};
    fm.d = divisor;
    if (divisor <= 1u) {
      fm.is_pow2 = 1u;
      fm.shift = 0u;
      fm.mask = 0u;
      fm.mul = 0u;
      return fm;
    }
    if ((divisor & (divisor - 1u)) == 0u) {
      fm.is_pow2 = 1u;
      fm.shift = static_cast<uint32_t>(__builtin_ctz(divisor));
      fm.mask = divisor - 1u;
      fm.mul = 0u;
      return fm;
    }
    fm.is_pow2 = 0u;
    const uint32_t l = 32u - static_cast<uint32_t>(__builtin_clz(divisor - 1u));
    // Overflow-free Granlund-Montgomery multiplier: avoids UB from 1ULL << (32+l) when l == 32.
    const uint64_t rem =
        (l == 32u) ? (0x100000000ULL - static_cast<uint64_t>(divisor)) : ((1ULL << l) - static_cast<uint64_t>(divisor));
    const uint64_t m = ((rem << 32) / static_cast<uint64_t>(divisor)) + 1ULL;
    fm.mul = static_cast<uint32_t>(m);
    fm.shift = l;
    fm.mask = 0u;
    return fm;
  }

  __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    if (is_pow2) {
      q = n >> shift;
      r = n & mask;
    } else {
      const uint32_t t = __umulhi(n, mul);
      q = (t + ((n - t) >> 1)) >> (shift - 1u);
      r = n - q * d;
    }
  }
};

struct InterleaveLayout32 {
  uint32_t num_tokens;
  uint32_t gathered_rows;
  uint32_t cp_size;
  uint32_t cp_shift;
  uint32_t rank_rows_shift;
  uint32_t rank_rows_mask;
  uint32_t full_total_rows;
  uint32_t full_rank_rows;
  uint32_t chunk_shift;
  uint32_t chunk_mask;
  uint32_t chunk_rank_shift;
  uint32_t chunk_rank_mask;
  uint32_t intra_size;
  uint32_t intra_shift;
  uint32_t inter_shift;
  uint32_t inter_mask;
  uint32_t g_rank_major;
  FastDivMod32 fm_rank_rows;
  FastDivMod32 fm_chunk_rows;
  FastDivMod32 fm_chunk_rank;
  FastDivMod32 fm_inter;
  FastDivMod32 fm_rem_rank;
};

template <bool kHier, bool kPow2Fast>
__device__ __forceinline__ uint32_t invert_dst_to_src(uint32_t dst_row, const InterleaveLayout32& L, uint32_t& rm_row) {
  if constexpr (!kHier) {
    rm_row = dst_row;
    if constexpr (kPow2Fast) {
      const uint32_t cp_r = dst_row >> L.rank_rows_shift;
      const uint32_t pos = dst_row & L.rank_rows_mask;
      return (pos << L.cp_shift) | cp_r;
    } else {
      uint32_t cp_r, pos;
      L.fm_rank_rows.divmod(dst_row, cp_r, pos);
      return pos * L.cp_size + cp_r;
    }
  } else {
    if constexpr (kPow2Fast) {
      const uint32_t c = dst_row >> L.chunk_shift;
      const uint32_t rem_c = dst_row & L.chunk_mask;
      const uint32_t slot = rem_c >> L.chunk_rank_shift;
      const uint32_t lp = rem_c & L.chunk_rank_mask;
      const uint32_t grp = slot >> L.inter_shift;
      const uint32_t node = slot & L.inter_mask;
      const uint32_t cp_r = (node << L.intra_shift) | grp;
      const uint32_t pos = (c << L.chunk_rank_shift) | lp;
      rm_row = cp_r * L.fm_rank_rows.d + pos;
      return (pos << L.cp_shift) | cp_r;
    } else {
      if (dst_row < L.full_total_rows) {
        uint32_t c, rem_c, slot, lp, grp, node;
        L.fm_chunk_rows.divmod(dst_row, c, rem_c);
        L.fm_chunk_rank.divmod(rem_c, slot, lp);
        L.fm_inter.divmod(slot, grp, node);
        const uint32_t cp_r = node * L.intra_size + grp;
        const uint32_t pos = c * L.fm_chunk_rank.d + lp;
        rm_row = cp_r * L.fm_rank_rows.d + pos;
        return pos * L.cp_size + cp_r;
      } else {
        const uint32_t td = dst_row - L.full_total_rows;
        uint32_t cp_r, tp;
        L.fm_rem_rank.divmod(td, cp_r, tp);
        const uint32_t pos = L.full_rank_rows + tp;
        rm_row = cp_r * L.fm_rank_rows.d + pos;
        return pos * L.cp_size + cp_r;
      }
    }
  }
}

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float val_a, float val_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(val_b), "f"(val_a));
  return packed;
#else
  if (!isnan(val_a)) val_a = fmaxf(fminf(val_a, kFp8E4M3Max), -kFp8E4M3Max);
  if (!isnan(val_b)) val_b = fmaxf(fminf(val_b, kFp8E4M3Max), -kFp8E4M3Max);
  __nv_fp8_e4m3 fa(val_a);
  __nv_fp8_e4m3 fb(val_b);
  uint8_t ba = *reinterpret_cast<const uint8_t*>(&fa);
  uint8_t bb = *reinterpret_cast<const uint8_t*>(&fb);
  return static_cast<uint16_t>(ba) | (static_cast<uint16_t>(bb) << 8);
#endif
}

__device__ __forceinline__ uint32_t pack_bf16x2_bits(float a, float b) {
  __nv_bfloat162 pair = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&pair);
}

__device__ __forceinline__ uint32_t bf16x2_abs_max_update(uint32_t max_bits, uint32_t v) {
#if (defined(__HGGC_ARCH__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t abs_bits;
  asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(v));
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(abs_bits));
  return max_bits;
#else
  __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
  __nv_bfloat162 val = *reinterpret_cast<const __nv_bfloat162*>(&v);
  __nv_bfloat162 res = __floats2bfloat162_rn(
      fmaxf(__bfloat162float(cur.x), fabsf(__bfloat162float(val.x))),
      fmaxf(__bfloat162float(cur.y), fabsf(__bfloat162float(val.y))));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
#if (defined(__HGGC_ARCH__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t out;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
  return out;
#else
  __nv_bfloat162 ca = *reinterpret_cast<const __nv_bfloat162*>(&a);
  __nv_bfloat162 cb = *reinterpret_cast<const __nv_bfloat162*>(&b);
  __nv_bfloat162 res = __floats2bfloat162_rn(
      fmaxf(__bfloat162float(ca.x), __bfloat162float(cb.x)), fmaxf(__bfloat162float(ca.y), __bfloat162float(cb.y)));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

__device__ __forceinline__ float fast_sigmoid(float g) {
#ifdef __HGGC_ARCH__
  return __ppu_sgmdf(g);
#else
  return __fdividef(1.0f, 1.0f + __expf(-g));
#endif
}

template <typename WeightT>
__device__ __forceinline__ void load_weight8(const WeightT* __restrict__ weight, int d, float w[8]) {
  if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
    const uint4 raw = *reinterpret_cast<const uint4*>(weight + d);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
    const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
    w[0] = __bfloat162float(p0.x);
    w[1] = __bfloat162float(p0.y);
    w[2] = __bfloat162float(p1.x);
    w[3] = __bfloat162float(p1.y);
    w[4] = __bfloat162float(p2.x);
    w[5] = __bfloat162float(p2.y);
    w[6] = __bfloat162float(p3.x);
    w[7] = __bfloat162float(p3.y);
  } else {
    const float4 wf0 = *reinterpret_cast<const float4*>(weight + d);
    const float4 wf1 = *reinterpret_cast<const float4*>(weight + d + 4);
    w[0] = wf0.x;
    w[1] = wf0.y;
    w[2] = wf0.z;
    w[3] = wf0.w;
    w[4] = wf1.x;
    w[5] = wf1.y;
    w[6] = wf1.z;
    w[7] = wf1.w;
  }
}

template <typename WeightT>
__device__ __forceinline__ void load_weight4(const WeightT* __restrict__ weight, int d, float w[4]) {
  if constexpr (std::is_same_v<WeightT, __nv_bfloat16>) {
    const uint2 raw = *reinterpret_cast<const uint2*>(weight + d);
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    w[0] = __bfloat162float(p0.x);
    w[1] = __bfloat162float(p0.y);
    w[2] = __bfloat162float(p1.x);
    w[3] = __bfloat162float(p1.y);
  } else {
    const float4 wf = *reinterpret_cast<const float4*>(weight + d);
    w[0] = wf.x;
    w[1] = wf.y;
    w[2] = wf.z;
    w[3] = wf.w;
  }
}

// Fast even-head kernel (H = 4, 6, 8, 12, 16):
// 1 warp = 1 token, 2 half-warps = 2 heads simultaneously (16 lanes x 8 BF16s = 128).
// ZERO __syncthreads(), ZERO bytes SMEM, 128-bit loads, coalesced dst_row uint2 stores.
template <int kHeads, typename WeightT, bool kHier, bool kPow2Fast>
__global__ __launch_bounds__(kWarpsPerCTA * 32) void kda_gate_norm_interleave_fp8_even_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ g_ptr,
    const WeightT* __restrict__ w_ptr,
    uint8_t* __restrict__ out_q_ptr,
    float* __restrict__ out_s_ptr,
    float eps,
    int64_t x_row_stride,
    int64_t x_head_stride,
    int64_t g_row_stride,
    int64_t g_head_stride,
    InterleaveLayout32 layout) {
  static_assert((kHeads & 1) == 0 && kHeads >= 2);
  constexpr int kHeadPairs = kHeads / 2;
  constexpr int64_t kHiddenDim = static_cast<int64_t>(kHeads) * kHeadDim;

  const uint32_t warp_in_cta = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t sub_h = lane >> 4;
  const uint32_t sub_lane = lane & 15u;
  const int d = static_cast<int>(sub_lane * 8u);

  const uint32_t warp_global_id = blockIdx.x * kWarpsPerCTA + warp_in_cta;
  const uint32_t total_warps = gridDim.x * kWarpsPerCTA;

  float w[8];
  load_weight8(w_ptr, d, w);

  for (uint32_t dst_row = warp_global_id; dst_row < layout.gathered_rows; dst_row += total_warps) {
    uint32_t rm_row = dst_row;
    const uint32_t src_t = invert_dst_to_src<kHier, kPow2Fast>(dst_row, layout, rm_row);
    uint8_t* dst_base =
        out_q_ptr + static_cast<int64_t>(dst_row) * kHiddenDim + static_cast<int64_t>(sub_h) * kHeadDim + d;

    if (src_t >= layout.num_tokens) {
      const uint2 z = make_uint2(0u, 0u);
#pragma unroll
      for (int hp = 0; hp < kHeadPairs; ++hp) {
        *reinterpret_cast<uint2*>(dst_base + static_cast<int64_t>(hp * 2) * kHeadDim) = z;
      }
      if (lane == 0u) out_s_ptr[dst_row] = 0.0f;
      continue;
    }

    const uint32_t g_row = layout.g_rank_major ? rm_row : src_t;
    const __nv_bfloat16* x_base =
        x_ptr + static_cast<int64_t>(src_t) * x_row_stride + static_cast<int64_t>(sub_h) * x_head_stride + d;
    const __nv_bfloat16* g_base =
        g_ptr + static_cast<int64_t>(g_row) * g_row_stride + static_cast<int64_t>(sub_h) * g_head_stride + d;

    uint4 y_bf[kHeadPairs];
    uint32_t max_bits = 0u;

#pragma unroll
    for (int hp = 0; hp < kHeadPairs; ++hp) {
      const uint4 x_raw = *reinterpret_cast<const uint4*>(x_base + static_cast<int64_t>(hp * 2) * x_head_stride);
      const uint4 g_raw = *reinterpret_cast<const uint4*>(g_base + static_cast<int64_t>(hp * 2) * g_head_stride);

      const __nv_bfloat162 xp0 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.x);
      const __nv_bfloat162 xp1 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.y);
      const __nv_bfloat162 xp2 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.z);
      const __nv_bfloat162 xp3 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.w);

      const float x0 = __bfloat162float(xp0.x);
      const float x1 = __bfloat162float(xp0.y);
      const float x2 = __bfloat162float(xp1.x);
      const float x3 = __bfloat162float(xp1.y);
      const float x4 = __bfloat162float(xp2.x);
      const float x5 = __bfloat162float(xp2.y);
      const float x6 = __bfloat162float(xp3.x);
      const float x7 = __bfloat162float(xp3.y);

      float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
      sq += __shfl_xor_sync(0xffffffffu, sq, 8);
      sq += __shfl_xor_sync(0xffffffffu, sq, 4);
      sq += __shfl_xor_sync(0xffffffffu, sq, 2);
      sq += __shfl_xor_sync(0xffffffffu, sq, 1);
      const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

      const __nv_bfloat162 gp0 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.x);
      const __nv_bfloat162 gp1 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.y);
      const __nv_bfloat162 gp2 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.z);
      const __nv_bfloat162 gp3 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.w);

      const uint32_t b0 = pack_bf16x2_bits(
          x0 * rstd * w[0] * fast_sigmoid(__bfloat162float(gp0.x)),
          x1 * rstd * w[1] * fast_sigmoid(__bfloat162float(gp0.y)));
      const uint32_t b1 = pack_bf16x2_bits(
          x2 * rstd * w[2] * fast_sigmoid(__bfloat162float(gp1.x)),
          x3 * rstd * w[3] * fast_sigmoid(__bfloat162float(gp1.y)));
      const uint32_t b2 = pack_bf16x2_bits(
          x4 * rstd * w[4] * fast_sigmoid(__bfloat162float(gp2.x)),
          x5 * rstd * w[5] * fast_sigmoid(__bfloat162float(gp2.y)));
      const uint32_t b3 = pack_bf16x2_bits(
          x6 * rstd * w[6] * fast_sigmoid(__bfloat162float(gp3.x)),
          x7 * rstd * w[7] * fast_sigmoid(__bfloat162float(gp3.y)));

      y_bf[hp] = make_uint4(b0, b1, b2, b3);
      max_bits = bf16x2_abs_max_update(max_bits, b0);
      max_bits = bf16x2_abs_max_update(max_bits, b1);
      max_bits = bf16x2_abs_max_update(max_bits, b2);
      max_bits = bf16x2_abs_max_update(max_bits, b3);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
    }
    const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
    const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
    const float scale = __fdiv_rn(token_amax, kFp8E4M3Max);
    const float inv_scale = (scale >= 1.17549435e-38f) ? __fdiv_rn(1.0f, scale) : 0.0f;

#pragma unroll
    for (int hp = 0; hp < kHeadPairs; ++hp) {
      const uint4 yb = y_bf[hp];
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&yb.x);
      const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&yb.y);
      const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&yb.z);
      const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&yb.w);

      const uint16_t q0 = cvt_f32x2_to_e4m3x2(__bfloat162float(p0.x) * inv_scale, __bfloat162float(p0.y) * inv_scale);
      const uint16_t q1 = cvt_f32x2_to_e4m3x2(__bfloat162float(p1.x) * inv_scale, __bfloat162float(p1.y) * inv_scale);
      const uint16_t q2 = cvt_f32x2_to_e4m3x2(__bfloat162float(p2.x) * inv_scale, __bfloat162float(p2.y) * inv_scale);
      const uint16_t q3 = cvt_f32x2_to_e4m3x2(__bfloat162float(p3.x) * inv_scale, __bfloat162float(p3.y) * inv_scale);

      uint2 packed_out;
      packed_out.x = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
      packed_out.y = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
      *reinterpret_cast<uint2*>(dst_base + static_cast<int64_t>(hp * 2) * kHeadDim) = packed_out;
    }
    if (lane == 0u) out_s_ptr[dst_row] = scale;
  }
}

// General odd-head kernel (e.g. H = 3 for CP32):
// 1 warp = 1 token, 32 lanes x 4 BF16s = 128 per head, ZERO __syncthreads(), ZERO SMEM.
template <int kHeads, typename WeightT, bool kHier, bool kPow2Fast>
__global__ __launch_bounds__(kWarpsPerCTA * 32) void kda_gate_norm_interleave_fp8_odd_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    const __nv_bfloat16* __restrict__ g_ptr,
    const WeightT* __restrict__ w_ptr,
    uint8_t* __restrict__ out_q_ptr,
    float* __restrict__ out_s_ptr,
    float eps,
    int64_t x_row_stride,
    int64_t x_head_stride,
    int64_t g_row_stride,
    int64_t g_head_stride,
    InterleaveLayout32 layout) {
  constexpr int64_t kHiddenDim = static_cast<int64_t>(kHeads) * kHeadDim;

  const uint32_t warp_in_cta = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const int d = static_cast<int>(lane * 4u);

  const uint32_t warp_global_id = blockIdx.x * kWarpsPerCTA + warp_in_cta;
  const uint32_t total_warps = gridDim.x * kWarpsPerCTA;

  float w[4];
  load_weight4(w_ptr, d, w);

  for (uint32_t dst_row = warp_global_id; dst_row < layout.gathered_rows; dst_row += total_warps) {
    uint32_t rm_row = dst_row;
    const uint32_t src_t = invert_dst_to_src<kHier, kPow2Fast>(dst_row, layout, rm_row);
    uint8_t* dst_base = out_q_ptr + static_cast<int64_t>(dst_row) * kHiddenDim + d;

    if (src_t >= layout.num_tokens) {
#pragma unroll
      for (int h = 0; h < kHeads; ++h) {
        *reinterpret_cast<uint32_t*>(dst_base + static_cast<int64_t>(h) * kHeadDim) = 0u;
      }
      if (lane == 0u) out_s_ptr[dst_row] = 0.0f;
      continue;
    }

    const uint32_t g_row = layout.g_rank_major ? rm_row : src_t;
    const __nv_bfloat16* x_base = x_ptr + static_cast<int64_t>(src_t) * x_row_stride + d;
    const __nv_bfloat16* g_base = g_ptr + static_cast<int64_t>(g_row) * g_row_stride + d;

    uint2 y_bf[kHeads];
    uint32_t max_bits = 0u;

#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const uint2 x_raw = *reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(h) * x_head_stride);
      const uint2 g_raw = *reinterpret_cast<const uint2*>(g_base + static_cast<int64_t>(h) * g_head_stride);

      const __nv_bfloat162 xp0 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.x);
      const __nv_bfloat162 xp1 = *reinterpret_cast<const __nv_bfloat162*>(&x_raw.y);
      const float x0 = __bfloat162float(xp0.x);
      const float x1 = __bfloat162float(xp0.y);
      const float x2 = __bfloat162float(xp1.x);
      const float x3 = __bfloat162float(xp1.y);

      float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, offset);
      }
      const float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);

      const __nv_bfloat162 gp0 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.x);
      const __nv_bfloat162 gp1 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.y);
      const uint32_t b0 = pack_bf16x2_bits(
          x0 * rstd * w[0] * fast_sigmoid(__bfloat162float(gp0.x)),
          x1 * rstd * w[1] * fast_sigmoid(__bfloat162float(gp0.y)));
      const uint32_t b1 = pack_bf16x2_bits(
          x2 * rstd * w[2] * fast_sigmoid(__bfloat162float(gp1.x)),
          x3 * rstd * w[3] * fast_sigmoid(__bfloat162float(gp1.y)));

      y_bf[h] = make_uint2(b0, b1);
      max_bits = bf16x2_abs_max_update(max_bits, b0);
      max_bits = bf16x2_abs_max_update(max_bits, b1);
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
    }
    const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
    const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
    const float scale = __fdiv_rn(token_amax, kFp8E4M3Max);
    const float inv_scale = (scale >= 1.17549435e-38f) ? __fdiv_rn(1.0f, scale) : 0.0f;

#pragma unroll
    for (int h = 0; h < kHeads; ++h) {
      const uint2 yb = y_bf[h];
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&yb.x);
      const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&yb.y);
      const uint16_t q0 = cvt_f32x2_to_e4m3x2(__bfloat162float(p0.x) * inv_scale, __bfloat162float(p0.y) * inv_scale);
      const uint16_t q1 = cvt_f32x2_to_e4m3x2(__bfloat162float(p1.x) * inv_scale, __bfloat162float(p1.y) * inv_scale);
      *reinterpret_cast<uint32_t*>(dst_base + static_cast<int64_t>(h) * kHeadDim) =
          static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
    }
    if (lane == 0u) out_s_ptr[dst_row] = scale;
  }
}

inline bool is_pow2_u32(uint32_t x) {
  return x > 0u && (x & (x - 1u)) == 0u;
}

void kda_gate_norm_interleave_fp8(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView gate,
    const tvm::ffi::TensorView weight,
    const tvm::ffi::TensorView out_q,
    const tvm::ffi::TensorView out_s,
    double eps,
    int64_t cp_size,
    int64_t rank_rows,
    int64_t hier_chunk_rows,
    int64_t intra_size,
    int64_t inter_size,
    bool g_rank_major) {
  using namespace host;

  RuntimeCheck(
      x.ndim() == 3 && gate.ndim() == 3 && weight.ndim() == 1 && out_q.ndim() == 2 && out_s.ndim() == 2,
      "kda_gate_norm_interleave_fp8 invalid tensor ranks");
  const auto dev = x.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && gate.device().device_type == kDLCUDA && gate.device().device_id == dev.device_id &&
          weight.device().device_type == kDLCUDA && weight.device().device_id == dev.device_id &&
          out_q.device().device_type == kDLCUDA && out_q.device().device_id == dev.device_id &&
          out_s.device().device_type == kDLCUDA && out_s.device().device_id == dev.device_id,
      "kda_gate_norm_interleave_fp8 all tensors must be on the same CUDA device");
  RuntimeCheck(
      is_type<bf16_t>(x.dtype()) && is_type<bf16_t>(gate.dtype()) && out_q.dtype().bits == 8 &&
          is_type<float>(out_s.dtype()),
      "kda_gate_norm_interleave_fp8 invalid input/output dtypes");

  const int64_t gathered_rows = out_q.size(0);
  if (gathered_rows <= 0) return;

  RuntimeCheck(gathered_rows <= INT32_MAX, "kda_gate_norm_interleave_fp8 gathered_rows exceeds int32");
  const int64_t num_tokens = x.size(0);
  const int64_t num_heads = x.size(1);
  const int64_t head_dim = x.size(2);
  RuntimeCheck(head_dim == kHeadDim, "kda_gate_norm_interleave_fp8 requires head_dim == 128");
  const int64_t expected_gate_rows = g_rank_major ? gathered_rows : num_tokens;
  RuntimeCheck(
      gate.size(0) == expected_gate_rows && gate.size(1) == num_heads && gate.size(2) == kHeadDim,
      "kda_gate_norm_interleave_fp8 gate shape mismatch");
  RuntimeCheck(
      weight.size(0) == kHeadDim && weight.is_contiguous(),
      "kda_gate_norm_interleave_fp8 requires contiguous weight [128]");
  RuntimeCheck(
      out_q.size(1) == num_heads * kHeadDim && out_q.is_contiguous(),
      "kda_gate_norm_interleave_fp8 out_q shape mismatch");
  RuntimeCheck(
      out_s.size(0) == gathered_rows && out_s.size(1) == 1 && out_s.is_contiguous(),
      "kda_gate_norm_interleave_fp8 out_s shape mismatch");
  RuntimeCheck(
      cp_size > 0 && rank_rows > 0 && cp_size * rank_rows == gathered_rows && num_tokens <= gathered_rows,
      "kda_gate_norm_interleave_fp8 invalid CP geometry");
  const bool use_hier = hier_chunk_rows > 0;
  if (use_hier) {
    RuntimeCheck(
        intra_size > 0 && inter_size > 0 && intra_size * inter_size == cp_size && (hier_chunk_rows % cp_size) == 0,
        "kda_gate_norm_interleave_fp8 invalid hierarchical CP layout");
  }

  const bool even_heads = (num_heads % 2) == 0;
  const int64_t req_stride_align = even_heads ? 8 : 4;
  const uintptr_t req_ptr_align = even_heads ? 16u : 8u;
  const uintptr_t req_out_align = even_heads ? 8u : 4u;
  RuntimeCheck(
      x.stride(2) == 1 && gate.stride(2) == 1 && (x.stride(0) % req_stride_align) == 0 &&
          (x.stride(1) % req_stride_align) == 0 && (gate.stride(0) % req_stride_align) == 0 &&
          (gate.stride(1) % req_stride_align) == 0,
      "kda_gate_norm_interleave_fp8 requires vector-aligned strides");
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(x.data_ptr()) % req_ptr_align) == 0 &&
          (reinterpret_cast<uintptr_t>(gate.data_ptr()) % req_ptr_align) == 0 &&
          (reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16u) == 0u &&
          (reinterpret_cast<uintptr_t>(out_q.data_ptr()) % req_out_align) == 0,
      "kda_gate_norm_interleave_fp8 requires vector-aligned pointers");

  const bool w_is_bf16 = is_type<bf16_t>(weight.dtype());
  RuntimeCheck(w_is_bf16 || is_type<float>(weight.dtype()), "kda_gate_norm_interleave_fp8 weight must be BF16 or FP32");

  InterleaveLayout32 layout{};
  layout.num_tokens = static_cast<uint32_t>(num_tokens);
  layout.gathered_rows = static_cast<uint32_t>(gathered_rows);
  layout.cp_size = static_cast<uint32_t>(cp_size);
  layout.g_rank_major = g_rank_major ? 1u : 0u;
  layout.fm_rank_rows = FastDivMod32::make(static_cast<uint32_t>(rank_rows));

  bool pow2_fast = false;
  if (!use_hier) {
    if (is_pow2_u32(layout.cp_size) && is_pow2_u32(static_cast<uint32_t>(rank_rows))) {
      pow2_fast = true;
      layout.cp_shift = static_cast<uint32_t>(__builtin_ctz(layout.cp_size));
      layout.rank_rows_shift = static_cast<uint32_t>(__builtin_ctz(static_cast<uint32_t>(rank_rows)));
      layout.rank_rows_mask = static_cast<uint32_t>(rank_rows) - 1u;
    }
  } else {
    const uint32_t chunk_u32 = static_cast<uint32_t>(hier_chunk_rows);
    const uint32_t chunk_rank_u32 = static_cast<uint32_t>(hier_chunk_rows / cp_size);
    const uint32_t num_full = static_cast<uint32_t>(rank_rows) / chunk_rank_u32;
    const uint32_t full_rank = num_full * chunk_rank_u32;
    const uint32_t full_total = num_full * chunk_u32;
    const uint32_t rem_rank = static_cast<uint32_t>(rank_rows) - full_rank;
    layout.full_rank_rows = full_rank;
    layout.full_total_rows = full_total;
    layout.intra_size = static_cast<uint32_t>(intra_size);
    layout.fm_chunk_rows = FastDivMod32::make(chunk_u32);
    layout.fm_chunk_rank = FastDivMod32::make(chunk_rank_u32);
    layout.fm_inter = FastDivMod32::make(static_cast<uint32_t>(inter_size));
    layout.fm_rem_rank = FastDivMod32::make(rem_rank > 0u ? rem_rank : 1u);
    if (rem_rank == 0u && is_pow2_u32(layout.cp_size) && is_pow2_u32(chunk_u32) && is_pow2_u32(chunk_rank_u32) &&
        is_pow2_u32(static_cast<uint32_t>(intra_size)) && is_pow2_u32(static_cast<uint32_t>(inter_size))) {
      pow2_fast = true;
      layout.cp_shift = static_cast<uint32_t>(__builtin_ctz(layout.cp_size));
      layout.chunk_shift = static_cast<uint32_t>(__builtin_ctz(chunk_u32));
      layout.chunk_mask = chunk_u32 - 1u;
      layout.chunk_rank_shift = static_cast<uint32_t>(__builtin_ctz(chunk_rank_u32));
      layout.chunk_rank_mask = chunk_rank_u32 - 1u;
      layout.intra_shift = static_cast<uint32_t>(__builtin_ctz(static_cast<uint32_t>(intra_size)));
      layout.inter_shift = static_cast<uint32_t>(__builtin_ctz(static_cast<uint32_t>(inter_size)));
      layout.inter_mask = static_cast<uint32_t>(inter_size) - 1u;
    }
  }

  const int64_t needed_ctas = (gathered_rows + kWarpsPerCTA - 1) / kWarpsPerCTA;
  const uint32_t grid = static_cast<uint32_t>(needed_ctas < 312 ? needed_ctas : 312);

  auto launch_variant = [&](auto heads_tag, auto weight_tag, auto hier_tag, auto pow2_tag) {
    constexpr int kHeads = decltype(heads_tag)::value;
    using WeightT = typename decltype(weight_tag)::type;
    constexpr bool kHier = decltype(hier_tag)::value;
    constexpr bool kPow2 = decltype(pow2_tag)::value;
    if constexpr ((kHeads & 1) == 0) {
      LaunchKernel(grid, kWarpsPerCTA * 32, dev)(
          kda_gate_norm_interleave_fp8_even_kernel<kHeads, WeightT, kHier, kPow2>,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.data_ptr()),
          static_cast<const WeightT*>(weight.data_ptr()),
          static_cast<uint8_t*>(out_q.data_ptr()),
          static_cast<float*>(out_s.data_ptr()),
          static_cast<float>(eps),
          x.stride(0),
          x.stride(1),
          gate.stride(0),
          gate.stride(1),
          layout);
    } else {
      LaunchKernel(grid, kWarpsPerCTA * 32, dev)(
          kda_gate_norm_interleave_fp8_odd_kernel<kHeads, WeightT, kHier, kPow2>,
          static_cast<const __nv_bfloat16*>(x.data_ptr()),
          static_cast<const __nv_bfloat16*>(gate.data_ptr()),
          static_cast<const WeightT*>(weight.data_ptr()),
          static_cast<uint8_t*>(out_q.data_ptr()),
          static_cast<float*>(out_s.data_ptr()),
          static_cast<float>(eps),
          x.stride(0),
          x.stride(1),
          gate.stride(0),
          gate.stride(1),
          layout);
    }
  };

  auto dispatch_mode = [&](auto heads_tag, auto weight_tag) {
    if (!use_hier) {
      if (pow2_fast)
        launch_variant(heads_tag, weight_tag, std::false_type{}, std::true_type{});
      else
        launch_variant(heads_tag, weight_tag, std::false_type{}, std::false_type{});
    } else {
      if (pow2_fast)
        launch_variant(heads_tag, weight_tag, std::true_type{}, std::true_type{});
      else
        launch_variant(heads_tag, weight_tag, std::true_type{}, std::false_type{});
    }
  };

  auto dispatch_heads = [&](auto heads_tag) {
    if (w_is_bf16)
      dispatch_mode(heads_tag, std::type_identity<__nv_bfloat16>{});
    else
      dispatch_mode(heads_tag, std::type_identity<float>{});
  };

  switch (num_heads) {
    case 3:
      dispatch_heads(std::integral_constant<int, 3>{});
      break;
    case 4:
      dispatch_heads(std::integral_constant<int, 4>{});
      break;
    case 6:
      dispatch_heads(std::integral_constant<int, 6>{});
      break;
    case 8:
      dispatch_heads(std::integral_constant<int, 8>{});
      break;
    case 12:
      dispatch_heads(std::integral_constant<int, 12>{});
      break;
    case 16:
      dispatch_heads(std::integral_constant<int, 16>{});
      break;
    default:
      RuntimeCheck(false, "kda_gate_norm_interleave_fp8 unsupported num_heads");
  }
}

}  // namespace sglang::kda_gate_norm_interleave_fp8_ppu

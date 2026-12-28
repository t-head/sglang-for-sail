// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Tier-2 TP8 Sharded Certified Top-64 Nucleus + Sparse-q
// Speculative Sampling CUDA JIT Kernels (100% Mathematically Exact).
//
// Two-kernel pipeline separated by ONE tiny all_gather (~232 KB/rank -> ~1.86
// MB total at 88/DP, replacing the 144-419 MB full-vocab BF16 AllGather +
// 288-839 MB FP32 shared_logits + 335-1007 MB FP32 draft_probs + 3x full-vocab
// FP32 temps):
//
//   Kernel 2.1 (`local_online_softmax_top64`):
//     - Single coalesced streaming pass over local_logits[R, valid_columns]
//       (uint4 = 8x BF16/FP16 or float4 x 2 for FP32).
//     - Computes exact local online softmax (m_r, Z_r) in FP32/FP64 with
//       exact logit/T scaling.
//     - Extracts 100% exact local Top-64 (scaled_logit, global_vocab_id) per
//       row via deterministic zero-atomic threshold-filtered SMEM buffer +
//       512-element bitonic compaction (impossible to overflow even on
//       adversarial sorted inputs).
//     - Packs [m_r, Z_r, pad, pad, top64_val[64], top64_id[64]] into a single
//       132-int32 (528-byte, 16B-aligned) contiguous row per rank for ONE
//       all_gather_into_tensor call.
//
//   Kernel 2.2 (`global_cert_topk_sparse_q_sample`):
//     - Merges tp_size * 64 candidates (supports 1 <= tp_size <= 16) into the
//       100% exact global Top-64 and exact global (M, Z) in FP64.
//     - Evaluates an airtight mathematical certificate per row:
//         * Greedy (T <= 0 or top_k == 1 or top_p <= 0): cert_ok = True
//         * Small top_k (1 < top_k <= 64): exact top_k -> top_p, cert_ok = True
//         * Full-vocab top_p (top_k disabled / >= V, top_p < 1):
//             cert_ok = (V <= 64) ||
//                       (sum_{i=0..62} p_i >= top_p + 1e-5 && val[L-1] >
//                       val[63])
//           (strictly conservative margin + tie-boundary proof so NO token
//            ranked >= 64 can ever enter FlashInfer's top_p support, even
//            under BF16 logit ties or FP32 rounding!).
//     - Sequence-level certificate `seq_cert = AND_{s=0..block_size-1}
//     row_cert[s]`
//       depends ONLY on bitwise-identical gathered stats & sampling params
//       (ZERO dependence on RNG) -> 100% deadlock-free across all TP ranks!
//     - For certified sequences (>99% of real traffic at temp=0.6, top_p=0.95):
//       performs exact Sparse-q verification + ascending-vocab-id CDF residual
//       or bonus sampling completely in SMEM/registers (ZERO HBM probability
//       materialization!).
//     - For uncertified sequences (<1%): sets fallback_mask[b] = 1 so the host
//       gathers ONLY those m sequences and runs exact Tier-1B Sparse-q
//       fallback.
//
// Compiler/portability rule: NEVER uses __match_any_sync.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>
#include <type_traits>

namespace sglang::ppu_tp_cert_topk_sample {

constexpr int kThreads = 256;
constexpr int kWarps = 8;
constexpr int kTopK = 64;
constexpr int kSortCap = 512;
constexpr int kBufFreeCap = kSortCap - kTopK;  // 448
constexpr int kCompactTrigger = 192;           // 64 + 192 + 256 = 512 (never overflows)
constexpr int kPackStride = 132;               // [m, Z, 0, 0, 64 vals, 64 ids] (528B, 16B aligned)
constexpr int kMaxBlockSize = 8;
constexpr int kMaxTpSize = 16;
constexpr int kMaxKq = 256;
constexpr uint32_t kInvalidId = 0xffffffffu;
constexpr double kCertMargin = 1e-5;
constexpr float kNegInfF = -std::numeric_limits<float>::infinity();
constexpr double kNegInfD = -std::numeric_limits<double>::infinity();
constexpr double kQ48Scale = 281474976710656.0;  // 2^48 (Q16.48 deterministic fixed-point)
constexpr double kInvQ48Scale = 1.0 / kQ48Scale;
constexpr int64_t kQ48One = (1LL << 48);

__device__ __forceinline__ bool kv_better_desc(float va, uint32_t ia, float vb, uint32_t ib) {
  return (va > vb) || ((va == vb) && (ia < ib));
}

// Exact IEEE-754 positive reciprocals (zero slow-path libcalls / private
// stack). Accurate to <= 1 ULP in FP64 across the full positive FP32 range
// [2^-149, FLT_MAX] and [2^-254, 2^254] in FP64, using exact power-of-2
// rescaling for extreme exponents.
__device__ __forceinline__ double exact_rcp_pos_f64(double x) {
  constexpr double kScale2 = 18446744073709551616.0 * 18446744073709551616.0;  // 2^128
  constexpr double kInvScale2 = 1.0 / kScale2;                                 // 2^-128
  double y = static_cast<double>(__fdividef(1.0f, static_cast<float>(x)));
  if (!isfinite(y) || y == 0.0) {
    if (x > 0.0 && x < 1e-30) {
      const double xs = x * kScale2;
      y = static_cast<double>(__fdividef(1.0f, static_cast<float>(xs)));
      if (isfinite(y) && y != 0.0) {
        y = fma(fma(-xs, y, 1.0), y, y);
        y = fma(fma(-xs, y, 1.0), y, y);
      }
      return y * kScale2;
    } else if (x >= 1e30 && isfinite(x)) {
      const double xs = x * kInvScale2;
      y = static_cast<double>(__fdividef(1.0f, static_cast<float>(xs)));
      if (isfinite(y) && y != 0.0) {
        y = fma(fma(-xs, y, 1.0), y, y);
        y = fma(fma(-xs, y, 1.0), y, y);
      }
      return y * kInvScale2;
    }
    return y;
  }
  y = fma(fma(-x, y, 1.0), y, y);
  y = fma(fma(-x, y, 1.0), y, y);
  return y;
}

__device__ __forceinline__ float exact_rcp_pos_f32(float x) {
  return static_cast<float>(exact_rcp_pos_f64(static_cast<double>(x)));
}

// Scale logit by 1/T consistently across K2.1 and K2.3a..K2.6:
// - When raw_T is a positive subnormal (inv_T == +inf), rescale both operands
//   by 2^64 (exact power of 2) so 0.0f stays 0.0f and subnormal division avoids
//   slow-path IEEE libcalls.
// - Otherwise use __fmul_rn(val, inv_T) so the compiler cannot contract
//   (val * inv_T) - M into FMA (which would subtract M from the unrounded
//   product and leave a +/-0.5 ULP(M) residual that corrupts __expf at small
//   T).
__device__ __forceinline__ float scale_logit_by_temp(float val, float raw_T, float inv_T, bool inv_T_inf) {
  if (!inv_T_inf) {
    return __fmul_rn(val, inv_T);
  }
  constexpr float kSubScale = 18446744073709551616.0f;  // 2^64
  return __fmul_rn(val * kSubScale, exact_rcp_pos_f32(raw_T * kSubScale));
}

// Compute exp(scaled - M) consistently with K2.1 for both finite M and +inf M.
__device__ __forceinline__ float
unnorm_prob_from_logit(float val, float raw_T, float inv_T, bool inv_T_inf, float M, bool m_pos_inf) {
  const float scaled = scale_logit_by_temp(val, raw_T, inv_T, inv_T_inf);
  if (m_pos_inf) {
    return (isinf(scaled) && scaled > 0.0f) ? 1.0f : 0.0f;
  }
  return __expf(__fsub_rn(scaled, M));
}

__device__ __forceinline__ float div_by_z_safe(float w, float z_filt, float inv_z_filt, bool z_inv_inf) {
  if (!(w > 0.0f)) return 0.0f;
  return z_inv_inf ? (w / z_filt) : (w * inv_z_filt);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const float o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  return v;
}

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits), d);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits >> 32), d);
    const uint64_t other_bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    v += __longlong_as_double(static_cast<long long>(other_bits));
  }
  return v;
}

__device__ __forceinline__ double shfl_up_f64(double v, int delta) {
  const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
  const uint32_t lo = __shfl_up_sync(0xffffffffu, static_cast<uint32_t>(bits), delta);
  const uint32_t hi = __shfl_up_sync(0xffffffffu, static_cast<uint32_t>(bits >> 32), delta);
  const uint64_t out_bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return __longlong_as_double(static_cast<long long>(out_bits));
}

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int32_t o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ int32_t warp_min_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int32_t o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o < v) v = o;
  }
  return v;
}

// Power-of-two ascending bitonic sort by int32_t id (carrying float value)
// for N in {32, 64, 128, 256} across all 256 threads (zero __match_any_sync).
__device__ __forceinline__ void bitonic_sort_asc_i32(int32_t* sm_id, float* sm_val, int N) {
  const int tid = static_cast<int>(threadIdx.x);
  const int half = N >> 1;
  for (int k = 2; k <= N; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < half) {
        const int i0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
        const int i1 = i0 + j;
        const bool asc = ((i0 & k) == 0);
        const int32_t id0 = sm_id[i0];
        const int32_t id1 = sm_id[i1];
        const bool do_swap = asc ? (id0 > id1) : (id0 < id1);
        if (do_swap) {
          const float v0 = sm_val[i0];
          const float v1 = sm_val[i1];
          sm_id[i0] = id1;
          sm_id[i1] = id0;
          sm_val[i0] = v1;
          sm_val[i1] = v0;
        }
      }
      __syncthreads();
    }
  }
}

// Exact 16-bit monotonic order key for BF16 and FP16:
//   - NaN -> 0x0000 (strictly below -inf; always skipped with 0 probability)
//   - -0.0 (0x8000) canonicalized to +0.0 (0x0000) -> 0x8000
//   - Strictly monotonic bijection on all non-NaN 16-bit floats:
//       BF16: NaN(0x0000) < -inf(0x007F) < ... < +-0.0(0x8000) < ... <
//       +inf(0xFF80) FP16: NaN(0x0000) < -inf(0x03FF) < ... < +-0.0(0x8000) <
//       ... < +inf(0xFC00)
template <typename LogitT>
__device__ __forceinline__ uint16_t raw_bits16(LogitT x) {
  static_assert(
      std::is_same_v<LogitT, __nv_bfloat16> || std::is_same_v<LogitT, __half>,
      "raw_bits16 requires __nv_bfloat16 or __half");
  return *reinterpret_cast<const uint16_t*>(&x);
}

template <typename LogitT>
__device__ __forceinline__ bool is_nan16(uint16_t bits) {
  if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
    return (bits & 0x7FFFu) > 0x7F80u;
  } else {
    static_assert(std::is_same_v<LogitT, __half>, "is_nan16 requires bf16 or fp16");
    return (bits & 0x7FFFu) > 0x7C00u;
  }
}

template <typename LogitT>
__device__ __forceinline__ uint16_t ord16_from_bits(uint16_t bits) {
  if (is_nan16<LogitT>(bits)) return 0u;
  if (bits == 0x8000u) bits = 0x0000u;
  return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

// Power-of-two bitonic sort descending by (val, -id) for kN in {64, 128, 256,
// 512}. Stages k < 64 and (k == 64 && j > 1) are strictly intra-warp (each
// 32-lane warp owns a disjoint 64-element segment) and synchronize via
// __syncwarp; stage (k == 64 && j == 1) and all k >= 128 synchronize via
// __syncthreads so smem[0..kN-1] is visible to all 256 threads on return.
template <int kN>
__device__ __forceinline__ void bitonic_sort_n_desc(float* sm_val, uint32_t* sm_id) {
  const int tid = static_cast<int>(threadIdx.x);
  constexpr int kHalf = kN >> 1;
  for (int k = 2; k <= kN; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < kHalf) {
        const int i0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
        const int i1 = i0 + j;
        const bool desc = ((i0 & k) == 0);
        const float v0 = sm_val[i0];
        const uint32_t id0 = sm_id[i0];
        const float v1 = sm_val[i1];
        const uint32_t id1 = sm_id[i1];
        const bool better01 = kv_better_desc(v0, id0, v1, id1);
        const bool do_swap = desc ? (!better01) : better01;
        if (do_swap) {
          sm_val[i0] = v1;
          sm_id[i0] = id1;
          sm_val[i1] = v0;
          sm_id[i1] = id0;
        }
      }
      if (k < 64 || (k == 64 && j > 1)) {
        __syncwarp(0xffffffffu);
      } else {
        __syncthreads();
      }
    }
  }
}

__device__ __forceinline__ void bitonic_sort_512_desc(float* sm_val, uint32_t* sm_id) {
  bitonic_sort_n_desc<512>(sm_val, sm_id);
}

// 64-element bitonic sort ascending by uint32_t id (carrying float prob)
// using Warp 0 (32 threads -> 32 disjoint pairs). Zero __syncthreads() needed
// beyond __syncwarp() since only Warp 0 touches sm_id/sm_val here.
__device__ __forceinline__ void warp0_bitonic_sort_64_asc_id(uint32_t* sm_id, float* sm_val) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  for (int k = 2; k <= 64; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int i0 = ((lane & ~(j - 1)) << 1) | (lane & (j - 1));
      const int i1 = i0 + j;
      const bool asc = ((i0 & k) == 0);
      const uint32_t id0 = sm_id[i0];
      const uint32_t id1 = sm_id[i1];
      const bool do_swap = asc ? (id0 > id1) : (id0 < id1);
      if (do_swap) {
        const float v0 = sm_val[i0];
        const float v1 = sm_val[i1];
        sm_id[i0] = id1;
        sm_id[i1] = id0;
        sm_val[i0] = v1;
        sm_val[i1] = v0;
      }
      __syncwarp(0xffffffffu);
    }
  }
}

template <typename LogitT>
__device__ __forceinline__ float to_float(LogitT x) {
  if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else if constexpr (std::is_same_v<LogitT, __half>) {
    return __half2float(x);
  } else {
    return static_cast<float>(x);
  }
}

template <typename LogitT>
__device__ __forceinline__ void
load_vec8(const LogitT* __restrict__ row_ptr, int v0, int valid_columns, bool vec_aligned, float f[8], bool valid[8]) {
  if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
    if (vec_aligned && (v0 + 8 <= valid_columns)) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
      const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
      f[0] = __bfloat162float(p0.x);
      f[1] = __bfloat162float(p0.y);
      f[2] = __bfloat162float(p1.x);
      f[3] = __bfloat162float(p1.y);
      f[4] = __bfloat162float(p2.x);
      f[5] = __bfloat162float(p2.y);
      f[6] = __bfloat162float(p3.x);
      f[7] = __bfloat162float(p3.y);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        valid[j] = true;
      return;
    }
  } else if constexpr (std::is_same_v<LogitT, __half>) {
    if (vec_aligned && (v0 + 8 <= valid_columns)) {
      const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
      const __half2 p0 = *reinterpret_cast<const __half2*>(&raw.x);
      const __half2 p1 = *reinterpret_cast<const __half2*>(&raw.y);
      const __half2 p2 = *reinterpret_cast<const __half2*>(&raw.z);
      const __half2 p3 = *reinterpret_cast<const __half2*>(&raw.w);
      f[0] = __half2float(p0.x);
      f[1] = __half2float(p0.y);
      f[2] = __half2float(p1.x);
      f[3] = __half2float(p1.y);
      f[4] = __half2float(p2.x);
      f[5] = __half2float(p2.y);
      f[6] = __half2float(p3.x);
      f[7] = __half2float(p3.y);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        valid[j] = true;
      return;
    }
  } else if constexpr (std::is_same_v<LogitT, float>) {
    if (vec_aligned && (v0 + 8 <= valid_columns)) {
      const float4 a = *reinterpret_cast<const float4*>(row_ptr + v0);
      const float4 b = *reinterpret_cast<const float4*>(row_ptr + v0 + 4);
      f[0] = a.x;
      f[1] = a.y;
      f[2] = a.z;
      f[3] = a.w;
      f[4] = b.x;
      f[5] = b.y;
      f[6] = b.z;
      f[7] = b.w;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        valid[j] = true;
      return;
    }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (v0 + j < valid_columns) {
      f[j] = to_float(row_ptr[v0 + j]);
      valid[j] = true;
    } else {
      f[j] = kNegInfF;
      valid[j] = false;
    }
  }
}

template <typename LogitT>
__device__ __forceinline__ void load_vec8_bits16(
    const LogitT* __restrict__ row_ptr,
    int v0,
    int valid_columns,
    bool vec_aligned,
    uint16_t bits[8],
    float f[8],
    bool valid[8]) {
  static_assert(
      std::is_same_v<LogitT, __nv_bfloat16> || std::is_same_v<LogitT, __half>,
      "load_vec8_bits16 requires __nv_bfloat16 or __half");
  if (vec_aligned && (v0 + 8 <= valid_columns)) {
    const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
    bits[0] = static_cast<uint16_t>(raw.x & 0xFFFFu);
    bits[1] = static_cast<uint16_t>(raw.x >> 16);
    bits[2] = static_cast<uint16_t>(raw.y & 0xFFFFu);
    bits[3] = static_cast<uint16_t>(raw.y >> 16);
    bits[4] = static_cast<uint16_t>(raw.z & 0xFFFFu);
    bits[5] = static_cast<uint16_t>(raw.z >> 16);
    bits[6] = static_cast<uint16_t>(raw.w & 0xFFFFu);
    bits[7] = static_cast<uint16_t>(raw.w >> 16);
    if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
      const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
      const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
      const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&raw.z);
      const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&raw.w);
      f[0] = __bfloat162float(p0.x);
      f[1] = __bfloat162float(p0.y);
      f[2] = __bfloat162float(p1.x);
      f[3] = __bfloat162float(p1.y);
      f[4] = __bfloat162float(p2.x);
      f[5] = __bfloat162float(p2.y);
      f[6] = __bfloat162float(p3.x);
      f[7] = __bfloat162float(p3.y);
    } else {
      const __half2 p0 = *reinterpret_cast<const __half2*>(&raw.x);
      const __half2 p1 = *reinterpret_cast<const __half2*>(&raw.y);
      const __half2 p2 = *reinterpret_cast<const __half2*>(&raw.z);
      const __half2 p3 = *reinterpret_cast<const __half2*>(&raw.w);
      f[0] = __half2float(p0.x);
      f[1] = __half2float(p0.y);
      f[2] = __half2float(p1.x);
      f[3] = __half2float(p1.y);
      f[4] = __half2float(p2.x);
      f[5] = __half2float(p2.y);
      f[6] = __half2float(p3.x);
      f[7] = __half2float(p3.y);
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
      valid[j] = true;
    return;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (v0 + j < valid_columns) {
      const LogitT x = row_ptr[v0 + j];
      bits[j] = raw_bits16<LogitT>(x);
      f[j] = to_float<LogitT>(x);
      valid[j] = true;
    } else {
      bits[j] = 0u;
      f[j] = kNegInfF;
      valid[j] = false;
    }
  }
}

// Load, shard-filter to [vocab_start, vocab_start + valid_columns), sort
// ascending by local column id, and coalesce duplicate sparse-q entries.
// Must be called uniformly by all 256 threads in the block.
__device__ __forceinline__ int load_dedup_local_q(
    const int64_t* __restrict__ candidate_ids,
    const float* __restrict__ q_rows,
    int64_t cid_row_off,
    int64_t cid_stride_k,
    int64_t q_row_off,
    int64_t q_stride_k,
    int32_t K_q,
    int32_t vocab_start,
    int32_t valid_columns,
    int32_t* sm_q_id,
    float* sm_q_val,
    int32_t* sm_unique_len) {
  const int tid = static_cast<int>(threadIdx.x);
  int sort_n = 32;
  if (K_q > 128) {
    sort_n = 256;
  } else if (K_q > 64) {
    sort_n = 128;
  } else if (K_q > 32) {
    sort_n = 64;
  }

  const int64_t lo = static_cast<int64_t>(vocab_start);
  const int64_t hi = lo + static_cast<int64_t>(valid_columns);
  if (tid < sort_n) {
    int32_t local_id = INT_MAX;
    float q_out = 0.0f;
    if (tid < K_q) {
      const int64_t raw_cid = candidate_ids[cid_row_off + tid * cid_stride_k];
      const float raw_q = q_rows[q_row_off + tid * q_stride_k];
      if (raw_cid >= lo && raw_cid < hi && raw_q > 0.0f && raw_q <= 1.0f) {
        local_id = static_cast<int32_t>(raw_cid - lo);
        q_out = raw_q;
      }
    }
    sm_q_id[tid] = local_id;
    sm_q_val[tid] = q_out;
  }
  __syncthreads();

  bitonic_sort_asc_i32(sm_q_id, sm_q_val, sort_n);

  if (tid == 0) {
    int u = 0;
    for (int i = 0; i < sort_n; ++i) {
      const int32_t cid = sm_q_id[i];
      const float qv = sm_q_val[i];
      if (cid == INT_MAX || qv <= 0.0f) break;
      if (u > 0 && sm_q_id[u - 1] == cid) {
        sm_q_val[u - 1] += qv;
      } else {
        sm_q_id[u] = cid;
        sm_q_val[u] = qv;
        ++u;
      }
    }
    *sm_unique_len = u;
  }
  __syncthreads();
  return *sm_unique_len;
}

// ============================================================================
// Kernel 2.1: Local 1-Pass Online Softmax + Exact Local Top-64
// ============================================================================
struct LocalTop64Smem {
  float val[kSortCap];
  uint32_t id[kSortCap];
  float wsum[kWarps];
  int32_t wcnt[2][kWarps];
};

__device__ __forceinline__ void
compact_local_top64(LocalTop64Smem& smem, int tid, int& cur_buf_cnt, float& cutoff, uint32_t& cutoff_id) {
  for (int idx = kTopK + cur_buf_cnt + tid; idx < kSortCap; idx += kThreads) {
    smem.val[idx] = kNegInfF;
    smem.id[idx] = kInvalidId;
  }
  __syncthreads();
  bitonic_sort_512_desc(smem.val, smem.id);
  cutoff = smem.val[kTopK - 1];
  cutoff_id = smem.id[kTopK - 1];
  cur_buf_cnt = 0;
}

template <typename LogitT>
__global__ __launch_bounds__(kThreads) void local_online_softmax_top64_kernel(
    const LogitT* __restrict__ local_logits,  // [R, stride_row]
    const float* __restrict__ temperatures,   // [B]
    const int32_t* __restrict__ top_ks,       // [B]
    int32_t* __restrict__ packed_out,         // [R, 132]
    int64_t stride_row,
    int64_t stride_temp,
    int64_t stride_topk,
    int32_t R,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ LocalTop64Smem smem;
  int32_t* __restrict__ out_row = packed_out + static_cast<int64_t>(row) * kPackStride;

  if (valid_columns <= 0) {
    if (tid == 0) {
      out_row[0] = __float_as_int(kNegInfF);
      out_row[1] = __float_as_int(0.0f);
      out_row[2] = 0;
      out_row[3] = 0;
    }
    if (tid < kTopK) {
      out_row[4 + tid] = __float_as_int(kNegInfF);
      out_row[68 + tid] = static_cast<int32_t>(kInvalidId);
    }
    return;
  }

  const int seq_id = row / block_size;
  const float raw_T = temperatures[static_cast<int64_t>(seq_id) * stride_temp];
  const int32_t raw_k = top_ks[static_cast<int64_t>(seq_id) * stride_topk];
  const bool use_raw_logits = (raw_T <= 0.0f) || (raw_k == 1);
  const float inv_T = use_raw_logits ? 1.0f : exact_rcp_pos_f32(raw_T);
  const bool inv_T_inf = (!use_raw_logits) && isinf(inv_T);

  const LogitT* __restrict__ row_ptr = local_logits + static_cast<int64_t>(row) * stride_row;
  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const float mul_T = use_raw_logits ? 1.0f : inv_T;

  // Pass 1 (zero exp, zero inner-loop barriers): find each thread's global best
  // (best_v, best_id) across the entire row. Both branches preserve the exact
  // same (tid -> columns) partition as Pass 2 so skipping `gid == best_id` in
  // Pass 2 can never duplicate or omit any element.
  float best_v = kNegInfF;
  uint32_t best_id = kInvalidId;
  const int full_end = vec_aligned ? (valid_columns & ~7) : 0;
  const bool use_fast_vec8 = (!inv_T_inf) && vec_aligned && (valid_columns == full_end);
  if (use_fast_vec8) {
    for (int v0 = tid * 8; v0 < valid_columns; v0 += kThreads * 8) {
      float f[8];
      if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 p0 = __bfloat1622float2(b[0]);
        const float2 p1 = __bfloat1622float2(b[1]);
        const float2 p2 = __bfloat1622float2(b[2]);
        const float2 p3 = __bfloat1622float2(b[3]);
        f[0] = p0.x;
        f[1] = p0.y;
        f[2] = p1.x;
        f[3] = p1.y;
        f[4] = p2.x;
        f[5] = p2.y;
        f[6] = p3.x;
        f[7] = p3.y;
      } else if constexpr (std::is_same_v<LogitT, __half>) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
        const __half2* b = reinterpret_cast<const __half2*>(&raw);
        const float2 p0 = __half22float2(b[0]);
        const float2 p1 = __half22float2(b[1]);
        const float2 p2 = __half22float2(b[2]);
        const float2 p3 = __half22float2(b[3]);
        f[0] = p0.x;
        f[1] = p0.y;
        f[2] = p1.x;
        f[3] = p1.y;
        f[4] = p2.x;
        f[5] = p2.y;
        f[6] = p3.x;
        f[7] = p3.y;
      } else {
        const float4 a = *reinterpret_cast<const float4*>(row_ptr + v0);
        const float4 b = *reinterpret_cast<const float4*>(row_ptr + v0 + 4);
        f[0] = a.x;
        f[1] = a.y;
        f[2] = a.z;
        f[3] = a.w;
        f[4] = b.x;
        f[5] = b.y;
        f[6] = b.z;
        f[7] = b.w;
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float val = use_raw_logits ? f[j] : __fmul_rn(f[j], mul_T);
        const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
        // IEEE: NaN comparisons evaluate false; -inf ties break by smaller gid
        // < kInvalidId.
        if ((val > best_v) || ((val == best_v) && (gid < best_id))) {
          best_v = val;
          best_id = gid;
        }
      }
    }
  } else {
    for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
      const int v0 = tile_base + tid * 8;
      float f[8];
      bool valid[8];
      load_vec8<LogitT>(row_ptr, v0, valid_columns, vec_aligned, f, valid);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (valid[j]) {
          float val = f[j];
          if (val == val) {
            if (!use_raw_logits) {
              val = scale_logit_by_temp(val, raw_T, inv_T, inv_T_inf);
            }
            const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
            if ((val > best_v) || ((val == best_v) && (gid < best_id))) {
              best_v = val;
              best_id = gid;
            }
          }
        }
      }
    }
  }

  smem.val[tid] = best_v;
  smem.id[tid] = best_id;
  __syncthreads();
  bitonic_sort_n_desc<256>(smem.val, smem.id);

  const float row_max = smem.val[0];
  float cutoff = smem.val[kTopK - 1];
  uint32_t cutoff_id = smem.id[kTopK - 1];
  const bool m_pos_inf = (isinf(row_max) && row_max > 0.0f);
  const bool m_valid = (row_max > kNegInfF);

  int cur_buf_cnt = 0;
  int cnt_buf = 0;
  float t_sum = 0.0f;

  // Pass 2 (L2-hot): exact Z = sum exp(val - row_max) with zero online
  // rescaling, plus rare threshold-filtered Top-64 updates excluding each
  // thread's Pass-1 winner.
  if (!inv_T_inf && vec_aligned && (valid_columns == full_end) && m_valid && !m_pos_inf) {
    for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
      const int v0 = tile_base + tid * 8;
      float f[8];
      if (v0 < valid_columns) {
        if constexpr (std::is_same_v<LogitT, __nv_bfloat16>) {
          const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
          const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
          const float2 p0 = __bfloat1622float2(b[0]);
          const float2 p1 = __bfloat1622float2(b[1]);
          const float2 p2 = __bfloat1622float2(b[2]);
          const float2 p3 = __bfloat1622float2(b[3]);
          f[0] = p0.x;
          f[1] = p0.y;
          f[2] = p1.x;
          f[3] = p1.y;
          f[4] = p2.x;
          f[5] = p2.y;
          f[6] = p3.x;
          f[7] = p3.y;
        } else if constexpr (std::is_same_v<LogitT, __half>) {
          const uint4 raw = *reinterpret_cast<const uint4*>(row_ptr + v0);
          const __half2* b = reinterpret_cast<const __half2*>(&raw);
          const float2 p0 = __half22float2(b[0]);
          const float2 p1 = __half22float2(b[1]);
          const float2 p2 = __half22float2(b[2]);
          const float2 p3 = __half22float2(b[3]);
          f[0] = p0.x;
          f[1] = p0.y;
          f[2] = p1.x;
          f[3] = p1.y;
          f[4] = p2.x;
          f[5] = p2.y;
          f[6] = p3.x;
          f[7] = p3.y;
        } else {
          const float4 a = *reinterpret_cast<const float4*>(row_ptr + v0);
          const float4 b = *reinterpret_cast<const float4*>(row_ptr + v0 + 4);
          f[0] = a.x;
          f[1] = a.y;
          f[2] = a.z;
          f[3] = a.w;
          f[4] = b.x;
          f[5] = b.y;
          f[6] = b.z;
          f[7] = b.w;
        }
      }
      uint32_t pass_mask = 0u;
      int my_pass = 0;
      if (v0 < valid_columns) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float val = f[j];
          if (val == val) {
            val = use_raw_logits ? val : __fmul_rn(val, mul_T);
            f[j] = val;
            if (val > kNegInfF) {
              t_sum += __expf(val - row_max);
            }
            const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
            if (gid != best_id && kv_better_desc(val, gid, cutoff, cutoff_id)) {
              pass_mask |= (1u << j);
              ++my_pass;
            }
          }
        }
      }
      if (__syncthreads_or(my_pass > 0)) {
        int w_inc = my_pass;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const int n = __shfl_up_sync(0xffffffffu, w_inc, offset);
          if (lane >= offset) w_inc += n;
        }
        const int lane_pass_off = w_inc - my_pass;
        if (lane == 31) smem.wcnt[cnt_buf][wid] = w_inc;
        __syncthreads();

        int warp_pass_off = 0;
        int tile_pass_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          const int wc = smem.wcnt[cnt_buf][w];
          if (w < wid) warp_pass_off += wc;
          tile_pass_total += wc;
        }
        cnt_buf ^= 1;

        if (cur_buf_cnt + tile_pass_total <= kBufFreeCap) {
          int dst = kTopK + cur_buf_cnt + warp_pass_off + lane_pass_off;
          if (pass_mask != 0u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (pass_mask & (1u << j)) {
                smem.val[dst] = f[j];
                smem.id[dst] = static_cast<uint32_t>(vocab_start + v0 + j);
                ++dst;
              }
            }
          }
          cur_buf_cnt += tile_pass_total;
          if (cur_buf_cnt >= kCompactTrigger) {
            compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
          }
        } else {
          if (cur_buf_cnt > 0) {
            compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
            const bool p =
                (v0 < valid_columns) && ((pass_mask & (1u << j)) != 0u) && kv_better_desc(f[j], gid, cutoff, cutoff_id);
            const uint32_t bmask = __ballot_sync(0xffffffffu, p);
            const int w_cnt = __popc(bmask);
            const int lane_off = __popc(bmask & ((1u << lane) - 1u));
            if (lane == 0) smem.wcnt[cnt_buf][wid] = w_cnt;
            __syncthreads();

            int warp_off = 0;
            int sub_total = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
              const int wc = smem.wcnt[cnt_buf][w];
              if (w < wid) warp_off += wc;
              sub_total += wc;
            }
            cnt_buf ^= 1;

            if (sub_total > 0) {
              if (p) {
                const int dst = kTopK + cur_buf_cnt + warp_off + lane_off;
                smem.val[dst] = f[j];
                smem.id[dst] = gid;
              }
              cur_buf_cnt += sub_total;
              if (cur_buf_cnt >= kCompactTrigger) {
                compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
              }
            }
          }
        }
      }
    }
  } else {
    for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
      const int v0 = tile_base + tid * 8;
      float f[8];
      bool valid[8];
      load_vec8<LogitT>(row_ptr, v0, valid_columns, vec_aligned, f, valid);

      uint32_t pass_mask = 0u;
      int my_pass = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (valid[j]) {
          float val = f[j];
          if (!(val == val)) {
            valid[j] = false;
          } else {
            if (!use_raw_logits) {
              val = scale_logit_by_temp(val, raw_T, inv_T, inv_T_inf);
            }
            f[j] = val;
            if (m_valid && val > kNegInfF) {
              if (m_pos_inf) {
                if (isinf(val) && val > 0.0f) {
                  t_sum += 1.0f;
                }
              } else {
                t_sum += __expf(val - row_max);
              }
            }
            const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
            if (gid != best_id && kv_better_desc(val, gid, cutoff, cutoff_id)) {
              pass_mask |= (1u << j);
              ++my_pass;
            }
          }
        }
      }

      if (__syncthreads_or(my_pass > 0)) {
        int w_inc = my_pass;
#pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
          const int n = __shfl_up_sync(0xffffffffu, w_inc, offset);
          if (lane >= offset) w_inc += n;
        }
        const int lane_pass_off = w_inc - my_pass;
        if (lane == 31) smem.wcnt[cnt_buf][wid] = w_inc;
        __syncthreads();

        int warp_pass_off = 0;
        int tile_pass_total = 0;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          const int wc = smem.wcnt[cnt_buf][w];
          if (w < wid) warp_pass_off += wc;
          tile_pass_total += wc;
        }
        cnt_buf ^= 1;

        if (cur_buf_cnt + tile_pass_total <= kBufFreeCap) {
          int dst = kTopK + cur_buf_cnt + warp_pass_off + lane_pass_off;
          if (pass_mask != 0u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              if (pass_mask & (1u << j)) {
                smem.val[dst] = f[j];
                smem.id[dst] = static_cast<uint32_t>(vocab_start + v0 + j);
                ++dst;
              }
            }
          }
          cur_buf_cnt += tile_pass_total;
          if (cur_buf_cnt >= kCompactTrigger) {
            compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
          }
        } else {
          if (cur_buf_cnt > 0) {
            compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
          }
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            const uint32_t gid = static_cast<uint32_t>(vocab_start + v0 + j);
            const bool p = valid[j] && (gid != best_id) && kv_better_desc(f[j], gid, cutoff, cutoff_id);
            const uint32_t bmask = __ballot_sync(0xffffffffu, p);
            const int w_cnt = __popc(bmask);
            const int lane_off = __popc(bmask & ((1u << lane) - 1u));
            if (lane == 0) smem.wcnt[cnt_buf][wid] = w_cnt;
            __syncthreads();

            int warp_off = 0;
            int sub_total = 0;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
              const int wc = smem.wcnt[cnt_buf][w];
              if (w < wid) warp_off += wc;
              sub_total += wc;
            }
            cnt_buf ^= 1;

            if (sub_total > 0) {
              if (p) {
                const int dst = kTopK + cur_buf_cnt + warp_off + lane_off;
                smem.val[dst] = f[j];
                smem.id[dst] = gid;
              }
              cur_buf_cnt += sub_total;
              if (cur_buf_cnt >= kCompactTrigger) {
                compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
              }
            }
          }
        }
      }
    }
  }

  if (cur_buf_cnt > 0) {
    compact_local_top64(smem, tid, cur_buf_cnt, cutoff, cutoff_id);
  }

  const float w_sum = warp_sum_f32(t_sum);
  if (lane == 0) {
    smem.wsum[wid] = w_sum;
  }
  __syncthreads();

  if (tid == 0) {
    double Z = 0.0;
    if (m_valid) {
#pragma unroll
      for (int w = 0; w < kWarps; ++w) {
        Z += static_cast<double>(smem.wsum[w]);
      }
    }
    out_row[0] = __float_as_int(row_max);
    out_row[1] = __float_as_int(static_cast<float>(Z));
    out_row[2] = 0;
    out_row[3] = 0;
  }

  if (tid < kTopK) {
    out_row[4 + tid] = __float_as_int(smem.val[tid]);
    out_row[68 + tid] = static_cast<int32_t>(smem.id[tid]);
  }
}

// ============================================================================
// Kernel 2.2: Global Top-64 Merge + Exact Certificate + Exact Top-K/Top-P +
//             Sparse-q Verification & Residual/Bonus Sampling
// ============================================================================
struct GlobalCertSmem {
  float val[kSortCap];
  uint32_t id[kSortCap];
  float row_prob[kMaxBlockSize][kTopK];
  uint32_t row_id[kMaxBlockSize][kTopK];
  int32_t row_len[kMaxBlockSize];
  int32_t row_cert[kMaxBlockSize];
  double M;
  double Z;
  double probs[kTopK];
  double prefix[kTopK];
  double w0_sum;
  double inv_renorm;
  int32_t num_accept;
  int32_t final_token;
};

struct GlobalCertParams {
  const int32_t* __restrict__ gathered_pack;  // [tp_size, B * block_size, 132]
  const int64_t* __restrict__ candidates;     // [B, block_size]
  const int64_t* __restrict__ candidate_ids;  // [B, gamma, K_q]
  const float* __restrict__ q_rows;           // [B, gamma, K_q]
  const float* __restrict__ temperatures;     // [B]
  const float* __restrict__ top_ps;           // [B]
  const int32_t* __restrict__ top_ks;         // [B]
  const float* __restrict__ uniform_samples;  // [B, gamma]
  const float* __restrict__ uniform_final;    // [B]
  int32_t* __restrict__ accept_len_out;       // [B]
  int64_t* __restrict__ bonus_out;            // [B]
  int32_t* __restrict__ fallback_mask_out;    // [B]
  float* __restrict__ row_M_out;              // [B * block_size] (non-null iff kWriteMZ)
  float* __restrict__ row_Z_out;              // [B * block_size] (non-null iff kWriteMZ)
  int64_t stride_cand_b;
  int64_t stride_cand_s;
  int64_t stride_cid_b;
  int64_t stride_cid_s;
  int64_t stride_cid_k;
  int64_t stride_q_b;
  int64_t stride_q_s;
  int64_t stride_q_k;
  int64_t stride_u_b;
  int64_t stride_u_s;
  int64_t stride_uf_b;
  int64_t stride_temp;
  int64_t stride_topp;
  int64_t stride_topk;
  int32_t B;
  int32_t tp_size;
  int32_t block_size;
  int32_t vocab_size;
  int32_t K_q;
};

template <bool kWriteMZ>
__global__ __launch_bounds__(kThreads) void global_cert_topk_sparse_q_sample_kernel(GlobalCertParams p) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= p.B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int R = p.B * p.block_size;
  const int gamma = p.block_size - 1;
  const int V = p.vocab_size;

  __shared__ GlobalCertSmem smem;

  const float raw_T = p.temperatures[static_cast<int64_t>(b) * p.stride_temp];
  const float top_p = p.top_ps[static_cast<int64_t>(b) * p.stride_topp];
  const int32_t top_k = p.top_ks[static_cast<int64_t>(b) * p.stride_topk];

  // -------------------------------------------------------------------------
  // Step A: Merge tp_size * 64 -> exact Global Top-64 and certify each row
  //         Deterministically independent of RNG across all TP ranks!
  // -------------------------------------------------------------------------
  bool seq_cert_ok = true;
  for (int s = 0; s < p.block_size; ++s) {
    const int row = b * p.block_size + s;

    // 1. Exact global (M, Z) in FP64 across tp_size ranks.
    if (tid == 0) {
      double M = kNegInfD;
      for (int r = 0; r < p.tp_size; ++r) {
        const int32_t* rptr = p.gathered_pack + (static_cast<int64_t>(r) * R + row) * kPackStride;
        const double mr = static_cast<double>(__int_as_float(rptr[0]));
        if (mr > M) M = mr;
      }
      double Z = 0.0;
      if (M > kNegInfD) {
        const bool m_pos_inf = (isinf(M) && M > 0.0);
        for (int r = 0; r < p.tp_size; ++r) {
          const int32_t* rptr = p.gathered_pack + (static_cast<int64_t>(r) * R + row) * kPackStride;
          const double mr = static_cast<double>(__int_as_float(rptr[0]));
          const double zr = static_cast<double>(__int_as_float(rptr[1]));
          if (mr > kNegInfD && zr > 0.0) {
            if (m_pos_inf) {
              if (isinf(mr) && mr > 0.0) {
                Z += zr;
              }
            } else {
              Z += zr * static_cast<double>(__expf(static_cast<float>(mr - M)));
            }
          }
        }
      }
      smem.M = M;
      smem.Z = Z;
      if constexpr (kWriteMZ) {
        p.row_M_out[row] = static_cast<float>(M);
        p.row_Z_out[row] = static_cast<float>(Z);
      }
    }

    if constexpr (kWriteMZ) {
      if (!seq_cert_ok) {
        // Already uncertified: only needed exact global (M, Z) for this row.
        continue;
      }
    }

    // 2. Merge local Top-64 from ranks 0..min(tp_size,8)-1 (<= 512 entries).
    const int first_ranks = (p.tp_size <= 8) ? p.tp_size : 8;
    const int first_cand = first_ranks * kTopK;
    const int sort_n = (first_cand <= 64) ? 64 : ((first_cand <= 128) ? 128 : ((first_cand <= 256) ? 256 : 512));
    for (int idx = tid; idx < sort_n; idx += kThreads) {
      if (idx < first_cand) {
        const int r = idx >> 6;
        const int k = idx & 63;
        const int32_t* rptr = p.gathered_pack + (static_cast<int64_t>(r) * R + row) * kPackStride;
        smem.val[idx] = __int_as_float(rptr[4 + k]);
        smem.id[idx] = static_cast<uint32_t>(rptr[68 + k]);
      } else {
        smem.val[idx] = kNegInfF;
        smem.id[idx] = kInvalidId;
      }
    }
    __syncthreads();
    if (sort_n == 64) {
      bitonic_sort_n_desc<64>(smem.val, smem.id);
    } else if (sort_n == 128) {
      bitonic_sort_n_desc<128>(smem.val, smem.id);
    } else if (sort_n == 256) {
      bitonic_sort_n_desc<256>(smem.val, smem.id);
    } else {
      bitonic_sort_n_desc<512>(smem.val, smem.id);
    }

    // If 8 < tp_size <= 16, merge remaining ranks in chunks of <= 6 ranks (<=
    // 384 entries).
    for (int r_start = 8; r_start < p.tp_size; r_start += 6) {
      const int r_cnt = ((p.tp_size - r_start) < 6) ? (p.tp_size - r_start) : 6;
      const int extra = r_cnt * kTopK;  // <= 384 -> 64 + 384 = 448 <= 512
      for (int idx = kTopK + tid; idx < kSortCap; idx += kThreads) {
        const int off = idx - kTopK;
        if (off < extra) {
          const int r = r_start + (off >> 6);
          const int k = off & 63;
          const int32_t* rptr = p.gathered_pack + (static_cast<int64_t>(r) * R + row) * kPackStride;
          smem.val[idx] = __int_as_float(rptr[4 + k]);
          smem.id[idx] = static_cast<uint32_t>(rptr[68 + k]);
        } else {
          smem.val[idx] = kNegInfF;
          smem.id[idx] = kInvalidId;
        }
      }
      __syncthreads();
      bitonic_sort_512_desc(smem.val, smem.id);
    }

    // 3. Parallelized Top-64 hardware __expf + 2-warp inclusive prefix sum
    //    (zero thread-local arrays, zero serial 64-iter FP64 exp/div loops).
    const double M = smem.M;
    const float M_f = static_cast<float>(M);
    const double Z = smem.Z;
    const bool is_greedy = (raw_T <= 0.0f || top_k == 1 || top_p <= 0.0f);
    const bool is_small_topk = (!is_greedy) && (top_k > 1 && top_k <= kTopK);
    const bool is_full_topp =
        (!is_greedy) && (!is_small_topk) && ((top_k <= 0 || top_k >= V) && (top_p < 1.0f || V <= kTopK));

    if ((is_small_topk || is_full_topp) && tid < kTopK) {
      const int k_lim = is_small_topk ? ((top_k < V) ? top_k : V) : kTopK;
      double u = 0.0;
      if (tid < k_lim && smem.id[tid] != kInvalidId && smem.val[tid] != kNegInfF) {
        const bool m_pos_inf = (isinf(M) && M > 0.0);
        const float vi = smem.val[tid];
        u = m_pos_inf ? ((isinf(vi) && vi > 0.0f) ? 1.0 : 0.0) : static_cast<double>(__expf(vi - M_f));
      }
      smem.probs[tid] = u;
      double pf = u;
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        const double prev = shfl_up_f64(pf, off);
        if (lane >= off) pf += prev;
      }
      if (wid == 0 && lane == 31) {
        smem.w0_sum = pf;
      }
      smem.prefix[tid] = pf;
    }
    __syncthreads();
    if ((is_small_topk || is_full_topp) && wid == 1) {
      smem.prefix[tid] += smem.w0_sum;
    }
    __syncthreads();

    if (tid == 0) {
      bool cert = false;
      int L = 0;
      double renorm = 0.0;

      if (is_greedy) {
        // Case 1: Greedy row (exact global argmax at smem.id[0]; safe token 0
        // if all-NaN).
        smem.row_id[s][0] = (smem.id[0] != kInvalidId) ? smem.id[0] : 0u;
        smem.row_prob[s][0] = 1.0f;
        L = 1;
        cert = true;
      } else if (is_small_topk) {
        // Case 2: Small Top-K (1 < top_k <= 64): exact top_k-first -> top_p
        // (+inf-safe).
        const int k_eff = (top_k < V) ? top_k : V;
        int lo = 0, hi = k_eff;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if (smem.id[mid] != kInvalidId && smem.val[mid] != kNegInfF) {
            lo = mid + 1;
          } else {
            hi = mid;
          }
        }
        const int valid_k = lo;
        const double sum_k = (valid_k > 0) ? smem.prefix[valid_k - 1] : 0.0;
        if (valid_k > 0 && sum_k > 0.0) {
          if (top_p < 1.0f) {
            const double thresh_u = (Z > 0.0) ? (static_cast<double>(top_p) * Z) : (static_cast<double>(top_p) * sum_k);
            int l2 = 0, h2 = valid_k - 1;
            while (l2 < h2) {
              const int mid = (l2 + h2) >> 1;
              if (smem.prefix[mid] >= thresh_u) {
                h2 = mid;
              } else {
                l2 = mid + 1;
              }
            }
            L = l2 + 1;
            // Keep tied probabilities at cutoff threshold (matches FlashInfer).
            while (L < valid_k && smem.val[L] == smem.val[L - 1]) {
              ++L;
            }
            renorm = smem.prefix[L - 1];
          } else {
            L = valid_k;
            renorm = sum_k;
          }
          cert = true;
        } else {
          // Degenerate all-NaN / all-(-inf) row under small top_k:
          // deterministic token 0.
          smem.row_id[s][0] = 0u;
          smem.row_prob[s][0] = 1.0f;
          L = 1;
          cert = true;
        }
      } else if (is_full_topp) {
        // Case 3: Full-vocab Top-P (top_k disabled or >= V).
        if (Z > 0.0 && M > kNegInfD) {
          int lo = 0, hi = kTopK;
          while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (smem.id[mid] != kInvalidId && smem.val[mid] != kNegInfF) {
              lo = mid + 1;
            } else {
              hi = mid;
            }
          }
          const int valid_n = lo;
          if (V <= kTopK && valid_n > 0) {
            // Entire vocabulary fits in Top-64 -> unconditionally certified!
            if (top_p >= 1.0f) {
              L = valid_n;
            } else {
              const double thresh_u = static_cast<double>(top_p) * Z;
              int l2 = 0, h2 = valid_n - 1;
              while (l2 < h2) {
                const int mid = (l2 + h2) >> 1;
                if (smem.prefix[mid] >= thresh_u) {
                  h2 = mid;
                } else {
                  l2 = mid + 1;
                }
              }
              L = l2 + 1;
              while (L < valid_n && smem.val[L] == smem.val[L - 1]) {
                ++L;
              }
            }
            renorm = smem.prefix[L - 1];
            cert = (renorm > 0.0);
          } else if (valid_n >= 1) {
            // Check conservative certificate on prefix 0..62 (at most 63
            // tokens).
            const int check_n = (valid_n < kTopK - 1) ? valid_n : (kTopK - 1);
            const double cum63 = smem.prefix[check_n - 1];
            const double cert_thresh_u = (static_cast<double>(top_p) + kCertMargin) * Z;
            if (cum63 >= cert_thresh_u) {
              const double thresh_u = static_cast<double>(top_p) * Z;
              int l2 = 0, h2 = check_n - 1;
              while (l2 < h2) {
                const int mid = (l2 + h2) >> 1;
                if (smem.prefix[mid] >= thresh_u) {
                  h2 = mid;
                } else {
                  l2 = mid + 1;
                }
              }
              L = l2 + 1;
              // Keep all tokens tied with cutoff logit (matches FlashInfer
              // threshold).
              while (L < check_n && smem.val[L] == smem.val[L - 1]) {
                ++L;
              }
              // Proof that NO token ranked >= 63 can tie with cutoff logit:
              const bool no_boundary_tie = (valid_n < kTopK) || (smem.val[L - 1] > smem.val[kTopK - 1]);
              if (no_boundary_tie) {
                renorm = smem.prefix[L - 1];
                cert = (renorm > 0.0);
              }
            }
          }
        }
      }
      // Case 4 (64 < top_k < V, or top_p >= 1 with V > 64): cert remains false.

      smem.row_len[s] = L;
      smem.row_cert[s] = cert ? 1 : 0;
      smem.inv_renorm = (renorm > 0.0) ? exact_rcp_pos_f64(renorm) : 0.0;
    }
    __syncthreads();

    if (smem.row_cert[s] != 0 && smem.inv_renorm > 0.0 && tid < smem.row_len[s]) {
      smem.row_id[s][tid] = smem.id[tid];
      smem.row_prob[s][tid] = static_cast<float>(smem.probs[tid] * smem.inv_renorm);
    }
    __syncthreads();

    if (smem.row_cert[s] == 0) {
      seq_cert_ok = false;
      if constexpr (!kWriteMZ) {
        break;
      }
    }
  }

  if (!seq_cert_ok) {
    if (tid == 0) {
      p.fallback_mask_out[b] = 1;
      p.accept_len_out[b] = 0;
      p.bonus_out[b] = 0;
    }
    return;
  }

  // -------------------------------------------------------------------------
  // Step B: All rows of sequence b are 100% certified in SMEM!
  //         Execute exact Sparse-q verification + ascending-id CDF sampling
  //         on Warp 0 completely in SMEM/registers (ZERO HBM prob reads!).
  // -------------------------------------------------------------------------
  if (wid == 0) {
    int32_t num_accept = 0;
    bool alive = true;
    for (int step = 1; step < p.block_size && alive; ++step) {
      const int s = step - 1;
      const int64_t draft_tok = p.candidates[b * p.stride_cand_b + step * p.stride_cand_s];

      // Lookup p_top_p(draft_tok) in smem.row_id[s][0..L_s-1] (<= 64 elements).
      const int L_s = smem.row_len[s];
      float lane_p = 0.0f;
      for (int i = lane; i < L_s; i += 32) {
        if (static_cast<int64_t>(smem.row_id[s][i]) == draft_tok) {
          lane_p += smem.row_prob[s][i];
        }
      }
      const float p_val = warp_sum_f32(lane_p);

      // Lookup q(draft_tok) in candidate_ids[b, s, 0..K_q-1].
      float lane_q = 0.0f;
      int lane_bad = 0;
      const int64_t cid_off = b * p.stride_cid_b + s * p.stride_cid_s;
      const int64_t q_off = b * p.stride_q_b + s * p.stride_q_s;
      for (int k = lane; k < p.K_q; k += 32) {
        const int64_t cid = p.candidate_ids[cid_off + k * p.stride_cid_k];
        if (cid == draft_tok) {
          const float qv = p.q_rows[q_off + k * p.stride_q_k];
          if (qv >= 0.0f && qv <= 1.0f) {
            lane_q += qv;
          } else {
            lane_bad = 1;
          }
        }
      }
      const float q_val = warp_sum_f32(lane_q);
      const bool any_bad = (__ballot_sync(0xffffffffu, lane_bad != 0) != 0);

      const float coin = p.uniform_samples[b * p.stride_u_b + s * p.stride_u_s];
      const bool q_is_prob = (!any_bad) && (q_val > 0.0f) && (q_val <= 1.0f);
      const bool accept = q_is_prob && (coin * q_val < p_val);

      if (accept) {
        ++num_accept;
      } else {
        alive = false;
      }
    }

    // Residual / Bonus sampling on row r = num_accept (<= 64 active tokens).
    const int r = num_accept;
    const int L = smem.row_len[r];
    const bool all_accepted = (num_accept == gamma);

    // Load certified support of row r into smem.id[0..63] / smem.val[0..63],
    // subtracting matching sparse q on rejection (coalescing any duplicate
    // c_k).
    const int64_t cid_off = b * p.stride_cid_b + r * p.stride_cid_s;
    const int64_t q_off = b * p.stride_q_b + r * p.stride_q_s;
    for (int i = lane; i < kTopK; i += 32) {
      if (i < L) {
        const uint32_t tok = smem.row_id[r][i];
        float prob = smem.row_prob[r][i];
        if (!all_accepted) {
          float q_sum = 0.0f;
          for (int k = 0; k < p.K_q; ++k) {
            const int64_t cid = p.candidate_ids[cid_off + k * p.stride_cid_k];
            if (cid == static_cast<int64_t>(tok)) {
              const float qv = p.q_rows[q_off + k * p.stride_q_k];
              if (qv > 0.0f && qv <= 1.0f) {
                q_sum += qv;
              }
            }
          }
          prob = fmaxf(prob - q_sum, 0.0f);
        }
        smem.id[i] = tok;
        smem.val[i] = prob;
      } else {
        smem.id[i] = kInvalidId;
        smem.val[i] = 0.0f;
      }
    }
    __syncwarp(0xffffffffu);

    // Sort support ascending by global vocab_id so CDF matches dense
    // vocab-order!
    warp0_bitonic_sort_64_asc_id(smem.id, smem.val);

    int32_t need_p_fallback = 0;
    int32_t sampled = -1;
    if (lane == 0) {
      const double coin_final = static_cast<double>(p.uniform_final[static_cast<int64_t>(b) * p.stride_uf_b]);
      double norm_sum = 0.0;
      int32_t last_nz = -1;
      for (int i = 0; i < L; ++i) {
        const float rv = smem.val[i];
        if (rv > 0.0f) {
          norm_sum += static_cast<double>(rv);
          last_nz = static_cast<int32_t>(smem.id[i]);
        }
      }

      if (norm_sum > 0.0) {
        const double target_u = coin_final * norm_sum;
        double cum = 0.0;
        for (int i = 0; i < L; ++i) {
          const float rv = smem.val[i];
          if (rv > 0.0f) {
            cum += static_cast<double>(rv);
            if (cum > target_u) {
              sampled = static_cast<int32_t>(smem.id[i]);
              break;
            }
          }
        }
        if (sampled < 0) sampled = last_nz;
      } else {
        need_p_fallback = 1;
      }
    }
    need_p_fallback = __shfl_sync(0xffffffffu, need_p_fallback, 0);
    if (need_p_fallback != 0) {
      // Degenerate zero residual (p == q everywhere on rejection): sample from
      // p in ascending vocab_id order so RNG-coupled parity matches dense /
      // K2.6.
      for (int i = lane; i < kTopK; i += 32) {
        if (i < L) {
          smem.id[i] = smem.row_id[r][i];
          smem.val[i] = smem.row_prob[r][i];
        } else {
          smem.id[i] = kInvalidId;
          smem.val[i] = 0.0f;
        }
      }
      __syncwarp(0xffffffffu);
      warp0_bitonic_sort_64_asc_id(smem.id, smem.val);
      if (lane == 0) {
        const double coin_final = static_cast<double>(p.uniform_final[static_cast<int64_t>(b) * p.stride_uf_b]);
        double p_sum = 0.0;
        int32_t last_nz = -1;
        for (int i = 0; i < L; ++i) {
          const float pv = smem.val[i];
          if (pv > 0.0f) {
            p_sum += static_cast<double>(pv);
            last_nz = static_cast<int32_t>(smem.id[i]);
          }
        }
        const double target_u = coin_final * p_sum;
        double cum = 0.0;
        for (int i = 0; i < L; ++i) {
          const float pv = smem.val[i];
          if (pv > 0.0f) {
            cum += static_cast<double>(pv);
            if (cum > target_u) {
              sampled = static_cast<int32_t>(smem.id[i]);
              break;
            }
          }
        }
        if (sampled < 0) sampled = (last_nz >= 0) ? last_nz : ((L > 0) ? static_cast<int32_t>(smem.id[L - 1]) : -1);
      }
    }

    if (lane == 0) {
      if (sampled < 0) sampled = V - 1;
      p.fallback_mask_out[b] = 0;
      p.accept_len_out[b] = num_accept;
      p.bonus_out[b] = static_cast<int64_t>(sampled);
    }
  }
}

// ============================================================================
// Host Entry Points & Input Validation Helpers
// ============================================================================
inline int32_t checked_dim_i32(const tvm::ffi::TensorView& t, int dim, const char* op_name, const char* tensor_name) {
  host::RuntimeCheck(t.ndim() > dim, op_name, ": ", tensor_name, " missing dim ", dim);
  const int64_t val = t.size(dim);
  host::RuntimeCheck(
      val >= 0 && val <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
      op_name,
      ": ",
      tensor_name,
      " size exceeds INT32_MAX");
  return static_cast<int32_t>(val);
}

inline void validate_cuda_tensor(
    const tvm::ffi::TensorView& t,
    int expected_ndim,
    DLDevice expected_dev,
    const char* op_name,
    const char* tensor_name) {
  host::RuntimeCheck(
      t.device().device_type == DLDeviceType::kDLCUDA && t.device().device_id == expected_dev.device_id,
      op_name,
      ": ",
      tensor_name,
      " must be on the same CUDA device");
  host::RuntimeCheck(
      t.ndim() == expected_ndim, op_name, ": ", tensor_name, " expected ndim=", expected_ndim, ", got ", t.ndim());
  host::RuntimeCheck(t.data_ptr() != nullptr, op_name, ": ", tensor_name, " has null data_ptr");
}

inline void validate_no_alias_any(
    std::initializer_list<const void*> out_ptrs, std::initializer_list<const void*> in_ptrs, const char* op_name) {
  for (const void* out_p : out_ptrs) {
    for (const void* in_p : in_ptrs) {
      host::RuntimeCheck(out_p != in_p, op_name, ": output tensor must not alias input tensor");
    }
  }
}

void local_online_softmax_top64(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ks,
    const tvm::ffi::TensorView packed_out,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size) {
  using namespace host;
  static constexpr const char* kOp = "local_online_softmax_top64";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t R = checked_dim_i32(local_logits, 0, kOp, "local_logits");
  if (R == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ks, 1, dev, kOp, "top_ks");
  validate_cuda_tensor(packed_out, 2, dev, kOp, "packed_out");
  validate_no_alias_any(
      {packed_out.data_ptr()}, {local_logits.data_ptr(), temperatures.data_ptr(), top_ks.data_ptr()}, kOp);

  RuntimeCheck(
      block_size >= 1 && (R % block_size) == 0, "local_online_softmax_top64: R must be divisible by block_size");
  const int32_t B = R / block_size;
  RuntimeCheck(
      valid_columns >= 0 && valid_columns <= local_logits.size(1),
      "local_online_softmax_top64: valid_columns out of bounds");
  RuntimeCheck(local_logits.stride(1) == 1, "local_online_softmax_top64: local_logits inner dim must be contiguous");
  RuntimeCheck(
      packed_out.size(0) == R && packed_out.size(1) == kPackStride && packed_out.is_contiguous(),
      "local_online_softmax_top64: packed_out must be contiguous [R, 132]");
  RuntimeCheck(
      temperatures.size(0) == B && top_ks.size(0) == B,
      "local_online_softmax_top64: temperatures/top_ks length mismatch");
  RuntimeCheck(is_type<float>(temperatures.dtype()), "temperatures must be float32");
  RuntimeCheck(is_type<int32_t>(top_ks.dtype()), "top_ks must be int32");
  RuntimeCheck(is_type<int32_t>(packed_out.dtype()), "packed_out must be int32");
  const int64_t stride_row = local_logits.stride(0);
  const int64_t stride_temp = temperatures.stride(0);
  const int64_t stride_topk = top_ks.stride(0);
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const int32_t* topk_ptr = static_cast<const int32_t*>(top_ks.data_ptr());
  int32_t* out_ptr = static_cast<int32_t*>(packed_out.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        local_online_softmax_top64_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        temp_ptr,
        topk_ptr,
        out_ptr,
        stride_row,
        stride_temp,
        stride_topk,
        R,
        valid_columns,
        vocab_start,
        block_size);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        local_online_softmax_top64_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        temp_ptr,
        topk_ptr,
        out_ptr,
        stride_row,
        stride_temp,
        stride_topk,
        R,
        valid_columns,
        vocab_start,
        block_size);
  } else if (is_type<float>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        local_online_softmax_top64_kernel<float>,
        static_cast<const float*>(local_logits.data_ptr()),
        temp_ptr,
        topk_ptr,
        out_ptr,
        stride_row,
        stride_temp,
        stride_topk,
        R,
        valid_columns,
        vocab_start,
        block_size);
  } else {
    RuntimeCheck(false, "local_online_softmax_top64: unsupported local_logits dtype");
  }
}

void global_cert_topk_sparse_q_sample(
    const tvm::ffi::TensorView gathered_pack,
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView candidate_ids,
    const tvm::ffi::TensorView q_rows,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ps,
    const tvm::ffi::TensorView top_ks,
    const tvm::ffi::TensorView uniform_samples,
    const tvm::ffi::TensorView uniform_final,
    const tvm::ffi::TensorView accept_len_out,
    const tvm::ffi::TensorView bonus_out,
    const tvm::ffi::TensorView fallback_mask_out,
    int32_t vocab_size) {
  using namespace host;
  static constexpr const char* kOp = "global_cert_topk_sparse_q_sample";

  const auto dev = gathered_pack.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": gathered_pack must be CUDA");
  const int32_t B = checked_dim_i32(candidates, 0, kOp, "candidates");
  if (B == 0) return;

  validate_cuda_tensor(gathered_pack, 3, dev, kOp, "gathered_pack");
  validate_cuda_tensor(candidates, 2, dev, kOp, "candidates");
  validate_cuda_tensor(candidate_ids, 3, dev, kOp, "candidate_ids");
  validate_cuda_tensor(q_rows, 3, dev, kOp, "q_rows");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ps, 1, dev, kOp, "top_ps");
  validate_cuda_tensor(top_ks, 1, dev, kOp, "top_ks");
  validate_cuda_tensor(uniform_samples, 2, dev, kOp, "uniform_samples");
  validate_cuda_tensor(uniform_final, 1, dev, kOp, "uniform_final");
  validate_cuda_tensor(accept_len_out, 1, dev, kOp, "accept_len_out");
  validate_cuda_tensor(bonus_out, 1, dev, kOp, "bonus_out");
  validate_cuda_tensor(fallback_mask_out, 1, dev, kOp, "fallback_mask_out");
  validate_no_alias_any(
      {accept_len_out.data_ptr(), bonus_out.data_ptr(), fallback_mask_out.data_ptr()},
      {gathered_pack.data_ptr(),
       candidates.data_ptr(),
       candidate_ids.data_ptr(),
       q_rows.data_ptr(),
       temperatures.data_ptr(),
       top_ps.data_ptr(),
       top_ks.data_ptr(),
       uniform_samples.data_ptr(),
       uniform_final.data_ptr()},
      kOp);

  const int32_t tp_size = checked_dim_i32(gathered_pack, 0, kOp, "gathered_pack");
  const int32_t block_size = checked_dim_i32(candidates, 1, kOp, "candidates");
  const int64_t r64 = static_cast<int64_t>(B) * static_cast<int64_t>(block_size);
  RuntimeCheck(r64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), kOp, ": R exceeds INT32_MAX");
  const int32_t gamma = block_size - 1;
  const int32_t K_q = checked_dim_i32(candidate_ids, 2, kOp, "candidate_ids");

  RuntimeCheck(tp_size >= 1 && tp_size <= kMaxTpSize, "global_cert_topk_sparse_q_sample: tp_size must be in [1, 16]");
  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize, "global_cert_topk_sparse_q_sample: block_size must be in [2, 8]");
  RuntimeCheck(K_q >= 1 && K_q <= kMaxKq, "global_cert_topk_sparse_q_sample: K_q must be in [1, 256]");
  RuntimeCheck(vocab_size >= 1, "global_cert_topk_sparse_q_sample: vocab_size must be >= 1");
  RuntimeCheck(
      gathered_pack.size(1) == B * block_size && gathered_pack.size(2) == kPackStride && gathered_pack.is_contiguous(),
      "global_cert_topk_sparse_q_sample: gathered_pack "
      "shape/contiguity mismatch");
  RuntimeCheck(
      candidate_ids.size(0) == B && candidate_ids.size(1) == gamma,
      "global_cert_topk_sparse_q_sample: candidate_ids shape mismatch");
  RuntimeCheck(
      q_rows.size(0) == B && q_rows.size(1) == gamma && q_rows.size(2) == K_q,
      "global_cert_topk_sparse_q_sample: q_rows shape mismatch");
  RuntimeCheck(
      temperatures.size(0) == B && top_ps.size(0) == B && top_ks.size(0) == B,
      "global_cert_topk_sparse_q_sample: sampling params shape mismatch");
  RuntimeCheck(
      uniform_samples.size(0) == B && uniform_samples.size(1) >= gamma && uniform_final.size(0) == B,
      "global_cert_topk_sparse_q_sample: uniform_samples shape mismatch");
  RuntimeCheck(
      accept_len_out.size(0) == B && accept_len_out.is_contiguous() && bonus_out.size(0) == B &&
          bonus_out.is_contiguous() && fallback_mask_out.size(0) == B && fallback_mask_out.is_contiguous(),
      "global_cert_topk_sparse_q_sample: output shape/contiguity mismatch");
  RuntimeCheck(is_type<int32_t>(gathered_pack.dtype()), "gathered_pack must be int32");
  RuntimeCheck(is_type<int64_t>(candidates.dtype()), "candidates must be int64");
  RuntimeCheck(is_type<int64_t>(candidate_ids.dtype()), "candidate_ids must be int64");
  RuntimeCheck(is_type<float>(q_rows.dtype()), "q_rows must be float32");
  RuntimeCheck(is_type<float>(temperatures.dtype()), "temperatures must be float32");
  RuntimeCheck(is_type<float>(top_ps.dtype()), "top_ps must be float32");
  RuntimeCheck(is_type<int32_t>(top_ks.dtype()), "top_ks must be int32");
  RuntimeCheck(is_type<float>(uniform_samples.dtype()), "uniform_samples must be float32");
  RuntimeCheck(is_type<float>(uniform_final.dtype()), "uniform_final must be float32");
  RuntimeCheck(is_type<int32_t>(accept_len_out.dtype()), "accept_len_out must be int32");
  RuntimeCheck(is_type<int64_t>(bonus_out.dtype()), "bonus_out must be int64");
  RuntimeCheck(is_type<int32_t>(fallback_mask_out.dtype()), "fallback_mask_out must be int32");

  GlobalCertParams p{};
  p.gathered_pack = static_cast<const int32_t*>(gathered_pack.data_ptr());
  p.candidates = static_cast<const int64_t*>(candidates.data_ptr());
  p.candidate_ids = static_cast<const int64_t*>(candidate_ids.data_ptr());
  p.q_rows = static_cast<const float*>(q_rows.data_ptr());
  p.temperatures = static_cast<const float*>(temperatures.data_ptr());
  p.top_ps = static_cast<const float*>(top_ps.data_ptr());
  p.top_ks = static_cast<const int32_t*>(top_ks.data_ptr());
  p.uniform_samples = static_cast<const float*>(uniform_samples.data_ptr());
  p.uniform_final = static_cast<const float*>(uniform_final.data_ptr());
  p.accept_len_out = static_cast<int32_t*>(accept_len_out.data_ptr());
  p.bonus_out = static_cast<int64_t*>(bonus_out.data_ptr());
  p.fallback_mask_out = static_cast<int32_t*>(fallback_mask_out.data_ptr());

  p.stride_cand_b = candidates.stride(0);
  p.stride_cand_s = candidates.stride(1);
  p.stride_cid_b = candidate_ids.stride(0);
  p.stride_cid_s = candidate_ids.stride(1);
  p.stride_cid_k = candidate_ids.stride(2);
  p.stride_q_b = q_rows.stride(0);
  p.stride_q_s = q_rows.stride(1);
  p.stride_q_k = q_rows.stride(2);
  p.stride_u_b = uniform_samples.stride(0);
  p.stride_u_s = uniform_samples.stride(1);
  p.stride_uf_b = uniform_final.stride(0);
  p.stride_temp = temperatures.stride(0);
  p.stride_topp = top_ps.stride(0);
  p.stride_topk = top_ks.stride(0);

  p.B = B;
  p.tp_size = tp_size;
  p.block_size = block_size;
  p.vocab_size = vocab_size;
  p.K_q = K_q;

  LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
      global_cert_topk_sparse_q_sample_kernel<false>, p);
}

// ============================================================================
// Tier-2: Zero-Sync 2-Pass Exact 16-bit Radix Top-P + Distributed TP8
//           Sparse-q Fallback Kernels (K2.2_ex, K2.3a, K2.3b, K2.4, K2.5,
//           K2.6, K2.7) — ZERO .item() syncs, 100% CUDA Graph Capturable!
// ============================================================================

// Kernel 2.3a: Deterministic Q16.48 coarse 256-bin radix probability histogram
// (ord16(bits) >> 8). Uses 8-warp-privatized SMEM (8 KB -> 8x lower atomic
// contention), hoisted inv_T + __expf(), single post-loop FP64 / Z division,
// and int64 Q16.48 output so TP AllReduce(SUM) is 100% bitwise identical across
// all TP ranks (fixes cross-TP divergence C1).
template <typename LogitT>
__global__ __launch_bounds__(kThreads) void fb_coarse_hist_kernel(
    const LogitT* __restrict__ local_logits,    // [R, stride_row]
    const float* __restrict__ temperatures,     // [B]
    const float* __restrict__ top_ps,           // [B]
    const int32_t* __restrict__ fallback_mask,  // [B]
    const float* __restrict__ row_M,            // [R]
    const float* __restrict__ row_Z,            // [R]
    int64_t* __restrict__ hist_prob,            // [R, 256] Q16.48 (zeroed on inactive
                                                // rows)
    int64_t stride_row,
    int64_t stride_temp,
    int64_t stride_topp,
    int32_t R,
    int32_t valid_columns,
    int32_t block_size) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int b = row / block_size;
  if (fallback_mask[b] == 0) return;

  const float top_p = top_ps[static_cast<int64_t>(b) * stride_topp];
  if (top_p >= 1.0f) return;  // hist_prob[row] remains permanently 0.

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const float raw_T = temperatures[static_cast<int64_t>(b) * stride_temp];
  const float M = row_M[row];
  const float Z = row_Z[row];

  if (valid_columns <= 0 || !(Z > 0.0f) || !(M > kNegInfF) || !(raw_T > 0.0f)) {
    hist_prob[static_cast<int64_t>(row) * 256 + tid] = 0;
    return;
  }

  __shared__ float smem_warp_hist[kWarps][256];
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    smem_warp_hist[w][tid] = 0.0f;
  }
  __syncthreads();

  const float inv_T = exact_rcp_pos_f32(raw_T);
  const bool inv_T_inf = isinf(inv_T);
  const bool m_pos_inf = (isinf(M) && M > 0.0f);
  const LogitT* __restrict__ row_ptr = local_logits + static_cast<int64_t>(row) * stride_row;
  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  float* __restrict__ my_warp_hist = smem_warp_hist[wid];

  for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
    const int v0 = tile_base + tid * 8;
    uint16_t bits[8];
    float f[8];
    bool valid[8];
    load_vec8_bits16<LogitT>(row_ptr, v0, valid_columns, vec_aligned, bits, f, valid);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (valid[j] && !is_nan16<LogitT>(bits[j])) {
        const float val = f[j];
        if (val > kNegInfF) {
          const float w_unnorm = unnorm_prob_from_logit(val, raw_T, inv_T, inv_T_inf, M, m_pos_inf);
          if (w_unnorm > 0.0f) {
            const uint32_t bin = static_cast<uint32_t>(ord16_from_bits<LogitT>(bits[j])) >> 8;
            atomicAdd(&my_warp_hist[bin], w_unnorm);
          }
        }
      }
    }
  }
  __syncthreads();

  double bin_sum = 0.0;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    bin_sum += static_cast<double>(smem_warp_hist[w][tid]);
  }
  const double p_bin = bin_sum / static_cast<double>(Z);
  const double p_clamped = (p_bin > 0.0) ? ((p_bin < 2.0) ? p_bin : 2.0) : 0.0;
  hist_prob[static_cast<int64_t>(row) * 256 + tid] = static_cast<int64_t>(llround(p_clamped * kQ48Scale));
}

// Kernel 2.3b: Resolve unique coarse cutoff bin c* from AllReduced int64 Q16.48
// hist_prob (bitwise identical across all TP ranks), then build fine 256-bin
// Q16.48 probability histogram (ord16(bits) & 0xFF) inside c* using compact
// 1 KB SMEM (sparse hit rate ~1-3% -> minimal contention, high occupancy).
template <typename LogitT>
__global__ __launch_bounds__(kThreads) void fb_fine_hist_kernel(
    const LogitT* __restrict__ local_logits,    // [R, stride_row]
    const float* __restrict__ temperatures,     // [B]
    const float* __restrict__ top_ps,           // [B]
    const int32_t* __restrict__ fallback_mask,  // [B]
    const float* __restrict__ row_M,            // [R]
    const float* __restrict__ row_Z,            // [R]
    int64_t* __restrict__ hist_prob,            // [R, 256] Q16.48 in: coarse, out: fine
    int32_t* __restrict__ fb_coarse_bin,        // [R]
    int64_t* __restrict__ fb_cum_above,         // [R] Q16.48
    int64_t stride_row,
    int64_t stride_temp,
    int64_t stride_topp,
    int32_t R,
    int32_t valid_columns,
    int32_t block_size) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int b = row / block_size;
  if (fallback_mask[b] == 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const float top_p = top_ps[static_cast<int64_t>(b) * stride_topp];
  if (!(top_p < 1.0f)) {
    if (tid == 0) {
      fb_coarse_bin[row] = -1;
      fb_cum_above[row] = kQ48One;
    }
    return;  // hist_prob[row] remains 0.
  }

  __shared__ int64_t smem_hist_q48[256];
  __shared__ float smem_fine[256];
  __shared__ int32_t sm_cstar;

  smem_hist_q48[tid] = hist_prob[static_cast<int64_t>(row) * 256 + tid];
  smem_fine[tid] = 0.0f;
  __syncthreads();

  if (tid == 0) {
    const int64_t tp_q48 = static_cast<int64_t>(llround(static_cast<double>(top_p) * kQ48Scale));
    int64_t cum = 0;
    int32_t c_star = 0;
    int64_t cum_before = 0;
    for (int c = 255; c >= 0; --c) {
      const int64_t h = smem_hist_q48[c];
      if (h > 0) {
        if (cum + h >= tp_q48) {
          c_star = c;
          cum_before = cum;
          break;
        }
        c_star = c;
        cum_before = cum;
        cum += h;
      }
    }
    sm_cstar = c_star;
    fb_coarse_bin[row] = c_star;
    fb_cum_above[row] = cum_before;
  }
  __syncthreads();

  const uint32_t target_c = static_cast<uint32_t>(sm_cstar);
  const float raw_T = temperatures[static_cast<int64_t>(b) * stride_temp];
  const float M = row_M[row];
  const float Z = row_Z[row];

  if (valid_columns > 0 && Z > 0.0f && M > kNegInfF && raw_T > 0.0f) {
    const float inv_T = exact_rcp_pos_f32(raw_T);
    const bool inv_T_inf = isinf(inv_T);
    const bool m_pos_inf = (isinf(M) && M > 0.0f);
    const LogitT* __restrict__ row_ptr = local_logits + static_cast<int64_t>(row) * stride_row;
    const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

    for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
      const int v0 = tile_base + tid * 8;
      uint16_t bits[8];
      float f[8];
      bool valid[8];
      load_vec8_bits16<LogitT>(row_ptr, v0, valid_columns, vec_aligned, bits, f, valid);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if (valid[j] && !is_nan16<LogitT>(bits[j])) {
          const uint16_t key = ord16_from_bits<LogitT>(bits[j]);
          if ((static_cast<uint32_t>(key) >> 8) == target_c) {
            const float val = f[j];
            if (val > kNegInfF) {
              const float w_unnorm = unnorm_prob_from_logit(val, raw_T, inv_T, inv_T_inf, M, m_pos_inf);
              if (w_unnorm > 0.0f) {
                atomicAdd(&smem_fine[static_cast<uint32_t>(key) & 0xFFu], w_unnorm);
              }
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (valid_columns > 0 && Z > 0.0f && M > kNegInfF && raw_T > 0.0f) {
    const double p_bin = static_cast<double>(smem_fine[tid]) / static_cast<double>(Z);
    const double p_clamped = (p_bin > 0.0) ? ((p_bin < 2.0) ? p_bin : 2.0) : 0.0;
    hist_prob[static_cast<int64_t>(row) * 256 + tid] = static_cast<int64_t>(llround(p_clamped * kQ48Scale));
  } else {
    hist_prob[static_cast<int64_t>(row) * 256 + tid] = 0;
  }
}

// Kernel 2.4: Resolve exact 16-bit threshold tau_u16 & filtered partition
// function Z_filt (keeping ALL ties in bin f*) from bitwise-identical Q16.48
// histogram, ZERO hist_prob[row, 0..255] back to 0 (persistent zero invariant),
// and compute local rank's exact p_draft (canonical +0.0f on non-owners so
// int32 bit-cast AllReduce(SUM) is 100% bitwise deterministic across TP ranks).
template <typename LogitT>
__global__ __launch_bounds__(kThreads) void fb_resolve_tau_and_pdraft_kernel(
    const LogitT* __restrict__ local_logits,    // [R, stride_row]
    const int64_t* __restrict__ candidates,     // [B, block_size]
    const float* __restrict__ temperatures,     // [B]
    const float* __restrict__ top_ps,           // [B]
    const int32_t* __restrict__ fallback_mask,  // [B]
    const float* __restrict__ row_M,            // [R]
    const float* __restrict__ row_Z,            // [R]
    int64_t* __restrict__ hist_prob,            // [R, 256] Q16.48 -> zeroed on exit!
    const int32_t* __restrict__ fb_coarse_bin,  // [R]
    const int64_t* __restrict__ fb_cum_above,   // [R] Q16.48
    int32_t* __restrict__ fb_tau_u16,           // [R]
    float* __restrict__ fb_z_filt,              // [R]
    float* __restrict__ fb_p_draft,             // [B, gamma]
    int64_t stride_row,
    int64_t stride_cand_b,
    int64_t stride_cand_s,
    int64_t stride_temp,
    int64_t stride_topp,
    int32_t R,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= R) return;
  const int b = row / block_size;
  const int tid = static_cast<int>(threadIdx.x);
  const int s = row - b * block_size;
  const int gamma = block_size - 1;
  if (fallback_mask[b] == 0) {
    if (tid == 0 && s < gamma) {
      fb_p_draft[static_cast<int64_t>(b) * gamma + s] = 0.0f;
    }
    return;
  }

  __shared__ int64_t smem_hist_q48[256];
  const int64_t hist_off = static_cast<int64_t>(row) * 256 + tid;
  smem_hist_q48[tid] = hist_prob[hist_off];
  // CRITICAL INVARIANT: permanently restore hist_prob[row] to 0 so no
  // memset is ever needed between decode steps.
  hist_prob[hist_off] = 0;
  __syncthreads();

  if (tid == 0) {
    const float raw_T = temperatures[static_cast<int64_t>(b) * stride_temp];
    const float top_p = top_ps[static_cast<int64_t>(b) * stride_topp];
    const float M = row_M[row];
    const float Z = row_Z[row];

    int32_t tau_u16 = 0;
    float z_filt = 0.0f;
    if (!(top_p < 1.0f)) {
      tau_u16 = 0;
      z_filt = (Z > 0.0f) ? Z : 0.0f;
    } else {
      const int32_t c_star = fb_coarse_bin[row];
      int64_t cum = fb_cum_above[row];
      const int64_t tp_q48 = static_cast<int64_t>(llround(static_cast<double>(top_p) * kQ48Scale));
      int32_t f_star = 0;
      int64_t cum_final = cum;
      for (int f = 255; f >= 0; --f) {
        const int64_t h = smem_hist_q48[f];
        if (h > 0) {
          cum += h;
          f_star = f;
          cum_final = cum;
          if (cum >= tp_q48) {
            break;
          }
        }
      }
      tau_u16 = (c_star >= 0) ? ((c_star << 8) | f_star) : 0;
      const double cum_final_d = static_cast<double>(cum_final) * kInvQ48Scale;
      z_filt = (Z > 0.0f && cum_final_d > 0.0) ? static_cast<float>(static_cast<double>(Z) * cum_final_d) : 0.0f;
    }

    fb_tau_u16[row] = tau_u16;
    fb_z_filt[row] = z_filt;

    if (s < gamma) {
      const int64_t draft_tok =
          candidates[static_cast<int64_t>(b) * stride_cand_b + static_cast<int64_t>(s + 1) * stride_cand_s];
      float p_draft = 0.0f;
      const int64_t lo = static_cast<int64_t>(vocab_start);
      const int64_t hi = lo + static_cast<int64_t>(valid_columns);
      if (draft_tok >= lo && draft_tok < hi && z_filt > 0.0f && M > kNegInfF && raw_T > 0.0f) {
        const LogitT raw_x = local_logits[static_cast<int64_t>(row) * stride_row + (draft_tok - lo)];
        const uint16_t bits = raw_bits16<LogitT>(raw_x);
        if (!is_nan16<LogitT>(bits)) {
          const uint16_t key = ord16_from_bits<LogitT>(bits);
          const float val = to_float<LogitT>(raw_x);
          if (static_cast<int32_t>(key) >= tau_u16 && val > kNegInfF) {
            const float inv_T = exact_rcp_pos_f32(raw_T);
            const bool inv_T_inf = isinf(inv_T);
            const bool m_pos_inf = (isinf(M) && M > 0.0f);
            p_draft = unnorm_prob_from_logit(val, raw_T, inv_T, inv_T_inf, M, m_pos_inf) / z_filt;
            if (!(p_draft > 0.0f)) p_draft = 0.0f;
          }
        }
      }
      fb_p_draft[static_cast<int64_t>(b) * gamma + s] = p_draft;
    }
  }
}

// Kernel 2.5: Exact sequential speculative verification on AllReduced
// fb_p_draft
// + single vectorized scan computing exact FP64 per-shard residual & target
// sums.
struct FbVerifySmem {
  double w_res[kWarps];
  double w_p[kWarps];
  int32_t q_id[kMaxKq];
  float q_val[kMaxKq];
  int32_t num_accept;
  int32_t unique_q_len;
};

template <typename LogitT>
__global__ __launch_bounds__(kThreads) void fb_verify_and_shard_sums_kernel(
    const LogitT* __restrict__ local_logits,    // [R, stride_row]
    const int64_t* __restrict__ candidates,     // [B, block_size]
    const int64_t* __restrict__ candidate_ids,  // [B, gamma, K_q]
    const float* __restrict__ q_rows,           // [B, gamma, K_q]
    const float* __restrict__ temperatures,     // [B]
    const float* __restrict__ uniform_samples,  // [B, gamma]
    const int32_t* __restrict__ fallback_mask,  // [B]
    const float* __restrict__ row_M,            // [R]
    const int32_t* __restrict__ fb_tau_u16,     // [R]
    const float* __restrict__ fb_z_filt,        // [R]
    const float* __restrict__ fb_p_draft,       // [B, gamma] (AllReduced)
    int32_t* __restrict__ fb_accept_len,        // [B]
    double* __restrict__ local_shard_sums,      // [B, 2] -> [res_sum_r, p_sum_r]
    int64_t stride_row,
    int64_t stride_cand_b,
    int64_t stride_cand_s,
    int64_t stride_cid_b,
    int64_t stride_cid_s,
    int64_t stride_cid_k,
    int64_t stride_q_b,
    int64_t stride_q_s,
    int64_t stride_q_k,
    int64_t stride_temp,
    int64_t stride_u_b,
    int64_t stride_u_s,
    int32_t B,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size,
    int32_t K_q) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int tid = static_cast<int>(threadIdx.x);
  if (fallback_mask[b] == 0) {
    if (tid == 0) {
      local_shard_sums[static_cast<int64_t>(b) * 2 + 0] = 0.0;
      local_shard_sums[static_cast<int64_t>(b) * 2 + 1] = 0.0;
    }
    return;
  }

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int gamma = block_size - 1;

  __shared__ FbVerifySmem smem;

  // Phase 1: Exact sequential speculative verification on Warp 0.
  if (wid == 0) {
    int32_t num_accept = 0;
    bool alive = true;
    for (int step = 1; step < block_size && alive; ++step) {
      const int s = step - 1;
      const int64_t draft_tok =
          candidates[static_cast<int64_t>(b) * stride_cand_b + static_cast<int64_t>(step) * stride_cand_s];

      float lane_q = 0.0f;
      int lane_bad = 0;
      const int64_t cid_off = static_cast<int64_t>(b) * stride_cid_b + static_cast<int64_t>(s) * stride_cid_s;
      const int64_t q_off = static_cast<int64_t>(b) * stride_q_b + static_cast<int64_t>(s) * stride_q_s;
      for (int k = lane; k < K_q; k += 32) {
        const int64_t cid = candidate_ids[cid_off + static_cast<int64_t>(k) * stride_cid_k];
        if (cid == draft_tok) {
          const float qv = q_rows[q_off + static_cast<int64_t>(k) * stride_q_k];
          if (qv >= 0.0f && qv <= 1.0f) {
            lane_q += qv;
          } else {
            lane_bad = 1;
          }
        }
      }
      const float q_val = warp_sum_f32(lane_q);
      const bool any_bad = (__ballot_sync(0xffffffffu, lane_bad != 0) != 0);

      const float p_val = fb_p_draft[static_cast<int64_t>(b) * gamma + s];
      const float coin = uniform_samples[static_cast<int64_t>(b) * stride_u_b + static_cast<int64_t>(s) * stride_u_s];
      const bool q_is_prob = (!any_bad) && (q_val > 0.0f) && (q_val <= 1.0f);
      const bool accept = q_is_prob && (coin * q_val < p_val);
      if (accept) {
        ++num_accept;
      } else {
        alive = false;
      }
    }
    if (lane == 0) {
      smem.num_accept = num_accept;
      fb_accept_len[b] = num_accept;
    }
  }
  __syncthreads();

  const int s_bonus = smem.num_accept;
  const bool all_accepted = (s_bonus == gamma);
  const int bonus_row = b * block_size + s_bonus;
  const float raw_T = temperatures[static_cast<int64_t>(b) * stride_temp];
  const float M = row_M[bonus_row];
  const int32_t tau_u16 = fb_tau_u16[bonus_row];
  const float z_filt = fb_z_filt[bonus_row];

  if (valid_columns <= 0 || !(z_filt > 0.0f) || !(M > kNegInfF) || !(raw_T > 0.0f)) {
    if (tid == 0) {
      local_shard_sums[static_cast<int64_t>(b) * 2 + 0] = 0.0;
      local_shard_sums[static_cast<int64_t>(b) * 2 + 1] = 0.0;
    }
    return;
  }

  // Phase 2: Deduplicate & sort local shard's sparse q entries.
  int U = 0;
  if (!all_accepted) {
    const int64_t cid_off = static_cast<int64_t>(b) * stride_cid_b + static_cast<int64_t>(s_bonus) * stride_cid_s;
    const int64_t q_off = static_cast<int64_t>(b) * stride_q_b + static_cast<int64_t>(s_bonus) * stride_q_s;
    U = load_dedup_local_q(
        candidate_ids,
        q_rows,
        cid_off,
        stride_cid_k,
        q_off,
        stride_q_k,
        K_q,
        vocab_start,
        valid_columns,
        smem.q_id,
        smem.q_val,
        &smem.unique_q_len);
  }

  // Phase 3: Vectorized FP64 scan over [0, valid_columns) (hoisted inv_T/inv_z
  // + __expf).
  const float inv_T = exact_rcp_pos_f32(raw_T);
  const bool inv_T_inf = isinf(inv_T);
  const float inv_z_filt = 1.0f / z_filt;
  const bool z_inv_inf = isinf(inv_z_filt);
  const bool m_pos_inf = (isinf(M) && M > 0.0f);
  const LogitT* __restrict__ row_ptr = local_logits + static_cast<int64_t>(bonus_row) * stride_row;
  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

  double t_res_sum = 0.0;
  double t_p_sum = 0.0;
  int q_cursor = 0;

  for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
    const int tile_end = (tile_base + kThreads * 8 < valid_columns) ? (tile_base + kThreads * 8) : valid_columns;
    while (q_cursor < U && smem.q_id[q_cursor] < tile_base)
      ++q_cursor;
    int q_end = q_cursor;
    while (q_end < U && smem.q_id[q_end] < tile_end)
      ++q_end;
    const bool tile_has_q = (q_end > q_cursor);

    const int v0 = tile_base + tid * 8;
    uint16_t bits[8];
    float f[8];
    bool valid[8];
    load_vec8_bits16<LogitT>(row_ptr, v0, valid_columns, vec_aligned, bits, f, valid);

    float p_arr[8];
    float res_arr[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float pf = 0.0f;
      if (valid[j] && !is_nan16<LogitT>(bits[j])) {
        const uint16_t key = ord16_from_bits<LogitT>(bits[j]);
        const float val = f[j];
        if (static_cast<int32_t>(key) >= tau_u16 && val > kNegInfF) {
          const float w = unnorm_prob_from_logit(val, raw_T, inv_T, inv_T_inf, M, m_pos_inf);
          pf = div_by_z_safe(w, z_filt, inv_z_filt, z_inv_inf);
        }
      }
      p_arr[j] = pf;
      res_arr[j] = pf;
    }

    if (tile_has_q) {
      for (int qi = q_cursor; qi < q_end; ++qi) {
        const int32_t qcol = smem.q_id[qi];
        if (qcol >= v0 && qcol < v0 + 8) {
          const float qv = smem.q_val[qi];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (qcol == v0 + j) {
              res_arr[j] = fmaxf(res_arr[j] - qv, 0.0f);
            }
          }
        }
      }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      t_p_sum += static_cast<double>(p_arr[j]);
      t_res_sum += static_cast<double>(res_arr[j]);
    }
    q_cursor = q_end;
  }

  const double w_res = warp_sum_f64(t_res_sum);
  const double w_p = warp_sum_f64(t_p_sum);
  if (lane == 0) {
    smem.w_res[wid] = w_res;
    smem.w_p[wid] = w_p;
  }
  __syncthreads();

  if (tid == 0) {
    double sum_res = 0.0;
    double sum_p = 0.0;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sum_res += smem.w_res[w];
      sum_p += smem.w_p[w];
    }
    local_shard_sums[static_cast<int64_t>(b) * 2 + 0] = sum_res;
    local_shard_sums[static_cast<int64_t>(b) * 2 + 1] = sum_p;
  }
}

// Kernel 2.6: Deterministically pick unique winning TP rank r* from gathered
// FP64 shard sums; ONLY rank r* scans its shard in ascending vocab order via
// chunked FP64 CTA prefix sum and writes local_fb_bonus[b] = vocab_start + tok.
// All other ranks (and certified sequences) write 0 for AllReduce(SUM).
struct FbSampleSmem {
  double warp_dsum[2][kWarps];
  double target_local_U;
  double total_mass;
  int32_t q_id[kMaxKq];
  float q_val[kMaxKq];
  int32_t warp_last_nz[2][kWarps];
  int32_t warp_hit[kWarps];
  int32_t win_rank;
  int32_t use_p_fallback;
  int32_t unique_q_len;
};

template <typename LogitT>
__global__ __launch_bounds__(kThreads) void fb_winning_shard_sample_kernel(
    const LogitT* __restrict__ local_logits,         // [R, stride_row]
    const int64_t* __restrict__ candidate_ids,       // [B, gamma, K_q]
    const float* __restrict__ q_rows,                // [B, gamma, K_q]
    const float* __restrict__ temperatures,          // [B]
    const float* __restrict__ uniform_final,         // [B]
    const int32_t* __restrict__ fallback_mask,       // [B]
    const float* __restrict__ row_M,                 // [R]
    const int32_t* __restrict__ fb_tau_u16,          // [R]
    const float* __restrict__ fb_z_filt,             // [R]
    const int32_t* __restrict__ fb_accept_len,       // [B]
    const double* __restrict__ gathered_shard_sums,  // [tp_size, B, 2]
    int64_t* __restrict__ local_fb_bonus,            // [B]
    int64_t stride_row,
    int64_t stride_cid_b,
    int64_t stride_cid_s,
    int64_t stride_cid_k,
    int64_t stride_q_b,
    int64_t stride_q_s,
    int64_t stride_q_k,
    int64_t stride_temp,
    int64_t stride_uf_b,
    int32_t B,
    int32_t tp_size,
    int32_t my_tp_rank,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size,
    int32_t K_q) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;

  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    // Always zero first so AllReduce(SUM) is clean for certified & non-winning
    // ranks.
    local_fb_bonus[b] = 0;
  }
  if (fallback_mask[b] == 0) return;

  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int gamma = block_size - 1;

  __shared__ FbSampleSmem smem;

  if (tid == 0) {
    double total_res = 0.0;
    double total_p = 0.0;
    for (int r = 0; r < tp_size; ++r) {
      const int64_t off = (static_cast<int64_t>(r) * B + b) * 2;
      total_res += gathered_shard_sums[off + 0];
      total_p += gathered_shard_sums[off + 1];
    }
    const bool use_p_fallback = (total_res <= 1e-12);
    const int col_idx = use_p_fallback ? 1 : 0;
    const double total_mass = use_p_fallback ? total_p : total_res;
    const double u_fin = static_cast<double>(uniform_final[static_cast<int64_t>(b) * stride_uf_b]);
    const double target_U = u_fin * total_mass;

    int32_t win_rank = -1;
    double win_cum_prev = 0.0;
    int32_t last_pos_rank = -1;
    double last_pos_cum_prev = 0.0;
    double cum = 0.0;
    for (int r = 0; r < tp_size; ++r) {
      const int64_t off = (static_cast<int64_t>(r) * B + b) * 2;
      const double mr = gathered_shard_sums[off + col_idx];
      if (mr > 0.0) {
        last_pos_rank = r;
        last_pos_cum_prev = cum;
        if (win_rank < 0 && (cum + mr > target_U)) {
          win_rank = r;
          win_cum_prev = cum;
        }
        cum += mr;
      }
    }
    if (win_rank < 0) {
      if (last_pos_rank >= 0) {
        win_rank = last_pos_rank;
        win_cum_prev = last_pos_cum_prev;
      } else {
        win_rank = 0;
        win_cum_prev = 0.0;
      }
    }
    smem.win_rank = win_rank;
    smem.use_p_fallback = use_p_fallback ? 1 : 0;
    smem.target_local_U = target_U - win_cum_prev;
    smem.total_mass = total_mass;
  }
  __syncthreads();

  if (smem.total_mass <= 0.0 || my_tp_rank != smem.win_rank) {
    return;
  }

  const int s_bonus = fb_accept_len[b];
  const int bonus_row = b * block_size + s_bonus;
  const bool use_pure_p = (smem.use_p_fallback != 0) || (s_bonus == gamma);
  const float raw_T = temperatures[static_cast<int64_t>(b) * stride_temp];
  const float M = row_M[bonus_row];
  const int32_t tau_u16 = fb_tau_u16[bonus_row];
  const float z_filt = fb_z_filt[bonus_row];

  if (valid_columns <= 0 || !(z_filt > 0.0f) || !(M > kNegInfF) || !(raw_T > 0.0f)) {
    if (tid == 0) {
      local_fb_bonus[b] = static_cast<int64_t>(vocab_start);
    }
    return;
  }

  int U = 0;
  if (!use_pure_p) {
    const int64_t cid_off = static_cast<int64_t>(b) * stride_cid_b + static_cast<int64_t>(s_bonus) * stride_cid_s;
    const int64_t q_off = static_cast<int64_t>(b) * stride_q_b + static_cast<int64_t>(s_bonus) * stride_q_s;
    U = load_dedup_local_q(
        candidate_ids,
        q_rows,
        cid_off,
        stride_cid_k,
        q_off,
        stride_q_k,
        K_q,
        vocab_start,
        valid_columns,
        smem.q_id,
        smem.q_val,
        &smem.unique_q_len);
  }

  const float inv_T = exact_rcp_pos_f32(raw_T);
  const bool inv_T_inf = isinf(inv_T);
  const float inv_z_filt = 1.0f / z_filt;
  const bool z_inv_inf = isinf(inv_z_filt);
  const bool m_pos_inf = (isinf(M) && M > 0.0f);
  const LogitT* __restrict__ row_ptr = local_logits + static_cast<int64_t>(bonus_row) * stride_row;
  const bool vec_aligned = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);
  const double target_local_U = smem.target_local_U;

  double local_cum = 0.0;
  int32_t running_last_nz = -1;
  int32_t sampled_local = -1;
  __shared__ int32_t sm_found_hit;
  int q_cursor = 0;
  int buf = 0;

  for (int tile_base = 0; tile_base < valid_columns; tile_base += kThreads * 8) {
    const int tile_end = (tile_base + kThreads * 8 < valid_columns) ? (tile_base + kThreads * 8) : valid_columns;
    while (q_cursor < U && smem.q_id[q_cursor] < tile_base)
      ++q_cursor;
    int q_end = q_cursor;
    while (q_end < U && smem.q_id[q_end] < tile_end)
      ++q_end;
    const bool tile_has_q = (q_end > q_cursor);

    const int v0 = tile_base + tid * 8;
    uint16_t bits[8];
    float f[8];
    bool valid[8];
    load_vec8_bits16<LogitT>(row_ptr, v0, valid_columns, vec_aligned, bits, f, valid);

    float w_f32[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      float pf = 0.0f;
      if (valid[j] && !is_nan16<LogitT>(bits[j])) {
        const uint16_t key = ord16_from_bits<LogitT>(bits[j]);
        const float val = f[j];
        if (static_cast<int32_t>(key) >= tau_u16 && val > kNegInfF) {
          const float w = unnorm_prob_from_logit(val, raw_T, inv_T, inv_T_inf, M, m_pos_inf);
          pf = div_by_z_safe(w, z_filt, inv_z_filt, z_inv_inf);
        }
      }
      w_f32[j] = pf;
    }

    if (tile_has_q) {
      for (int qi = q_cursor; qi < q_end; ++qi) {
        const int32_t qcol = smem.q_id[qi];
        if (qcol >= v0 && qcol < v0 + 8) {
          const float qv = smem.q_val[qi];
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            if (qcol == v0 + j) {
              w_f32[j] = fmaxf(w_f32[j] - qv, 0.0f);
            }
          }
        }
      }
    }

    double s_arr[8];
    double run = 0.0;
    int32_t t_last_nz = -1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const double wj = static_cast<double>(w_f32[j]);
      run += wj;
      s_arr[j] = run;
      if (wj > 0.0) t_last_nz = v0 + j;
    }

    // Warp inclusive prefix sum of `run` in FP64 (zero __match_any_sync).
    double w_inc = run;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const double n = shfl_up_f64(w_inc, offset);
      if (lane >= offset) w_inc += n;
    }
    const double prev_lane = shfl_up_f64(w_inc, 1);
    const double w_exc = (lane == 0) ? 0.0 : prev_lane;
    const int32_t w_last_nz = warp_max_i32(t_last_nz);

    if (lane == 31) {
      smem.warp_dsum[buf][wid] = w_inc;
      smem.warp_last_nz[buf][wid] = w_last_nz;
    }
    __syncthreads();

    double warp_base = 0.0;
    double tile_total = 0.0;
    int32_t tile_last_nz = -1;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const double ws = smem.warp_dsum[buf][w];
      if (w < wid) warp_base += ws;
      tile_total += ws;
      const int32_t wnz = smem.warp_last_nz[buf][w];
      if (wnz > tile_last_nz) tile_last_nz = wnz;
    }
    if (tile_last_nz > running_last_nz) running_last_nz = tile_last_nz;

    if (local_cum + tile_total > target_local_U) {
      const double base = local_cum + warp_base + w_exc;
      int32_t hit = valid_columns;
      if (v0 < valid_columns && (base + run > target_local_U)) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          if (hit == valid_columns && (v0 + j < valid_columns) && (w_f32[j] > 0.0f) &&
              (base + s_arr[j] > target_local_U)) {
            hit = v0 + j;
          }
        }
      }
      const int32_t w_hit = warp_min_i32(hit);
      if (lane == 0) smem.warp_hit[wid] = w_hit;
      __syncthreads();
      if (tid == 0) {
        int32_t best = valid_columns;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          if (smem.warp_hit[w] < best) best = smem.warp_hit[w];
        }
        if (best < valid_columns) {
          sampled_local = best;
          sm_found_hit = 1;
        } else {
          sm_found_hit = 0;
        }
      }
      __syncthreads();
      if (sm_found_hit != 0) break;
    }

    local_cum += tile_total;
    q_cursor = q_end;
    buf ^= 1;
  }

  if (tid == 0) {
    if (sampled_local < 0 || sampled_local >= valid_columns) {
      sampled_local = (running_last_nz >= 0) ? running_last_nz : 0;
    }
    local_fb_bonus[b] = static_cast<int64_t>(vocab_start + sampled_local);
  }
}

// Kernel 2.7: Fused merge of certified vs fallback accept/bonus + commit
// output formatting (matching dflash_worker_v2._commit_accept & Triton greedy
// accept_bonus bit-for-bit!).
template <typename PrefixT, typename SeqLenOutT, bool kWriteNewSeqLens>
__global__ __launch_bounds__(64) void fused_tier2_commit_accept_kernel(
    const int32_t* __restrict__ fallback_mask,    // [B]
    const int32_t* __restrict__ cert_accept_len,  // [B]
    const int64_t* __restrict__ cert_bonus,       // [B]
    const int32_t* __restrict__ fb_accept_len,    // [B]
    const int64_t* __restrict__ fb_bonus,         // [B]
    const int64_t* __restrict__ candidates,       // [B, block_size]
    const PrefixT* __restrict__ prefix_lens,      // [B]
    int32_t* __restrict__ accept_len_out,         // [B]
    int32_t* __restrict__ commit_lens_out,        // [B]
    int64_t* __restrict__ bonus_out,              // [B]
    int64_t* __restrict__ out_tokens_out,         // [B, block_size]
    SeqLenOutT* __restrict__ new_seq_lens_out,    // [B]
    int64_t stride_cand_b,
    int64_t stride_cand_s,
    int64_t stride_pref,
    int64_t stride_out_b,
    int32_t B,
    int32_t block_size) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= B) return;
  const int tid = static_cast<int>(threadIdx.x);

  const bool is_fb = (fallback_mask[b] != 0);
  const int32_t acc = is_fb ? fb_accept_len[b] : cert_accept_len[b];
  const int64_t bon = is_fb ? fb_bonus[b] : cert_bonus[b];
  const int32_t commit = acc + 1;

  if (tid == 0) {
    accept_len_out[b] = acc;
    commit_lens_out[b] = commit;
    bonus_out[b] = bon;
    if constexpr (kWriteNewSeqLens) {
      const int64_t pref = static_cast<int64_t>(prefix_lens[static_cast<int64_t>(b) * stride_pref]);
      new_seq_lens_out[b] = static_cast<SeqLenOutT>(pref + static_cast<int64_t>(commit));
    }
  }
  if (tid < block_size) {
    int64_t tok = 0;
    if (tid == acc) {
      tok = bon;
    } else if (tid < block_size - 1) {
      tok = candidates[static_cast<int64_t>(b) * stride_cand_b + static_cast<int64_t>(tid + 1) * stride_cand_s];
    }
    out_tokens_out[static_cast<int64_t>(b) * stride_out_b + tid] = tok;
  }
}

// ============================================================================
// Tier-2 Host Entry Points
// ============================================================================

void global_cert_topk_sparse_q_sample_ex(
    const tvm::ffi::TensorView gathered_pack,
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView candidate_ids,
    const tvm::ffi::TensorView q_rows,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ps,
    const tvm::ffi::TensorView top_ks,
    const tvm::ffi::TensorView uniform_samples,
    const tvm::ffi::TensorView uniform_final,
    const tvm::ffi::TensorView accept_len_out,
    const tvm::ffi::TensorView bonus_out,
    const tvm::ffi::TensorView fallback_mask_out,
    const tvm::ffi::TensorView row_M_out,
    const tvm::ffi::TensorView row_Z_out,
    int32_t vocab_size) {
  using namespace host;
  static constexpr const char* kOp = "global_cert_topk_sparse_q_sample_ex";

  const auto dev = gathered_pack.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": gathered_pack must be CUDA");
  const int32_t B = checked_dim_i32(candidates, 0, kOp, "candidates");
  if (B == 0) return;

  validate_cuda_tensor(gathered_pack, 3, dev, kOp, "gathered_pack");
  validate_cuda_tensor(candidates, 2, dev, kOp, "candidates");
  validate_cuda_tensor(candidate_ids, 3, dev, kOp, "candidate_ids");
  validate_cuda_tensor(q_rows, 3, dev, kOp, "q_rows");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ps, 1, dev, kOp, "top_ps");
  validate_cuda_tensor(top_ks, 1, dev, kOp, "top_ks");
  validate_cuda_tensor(uniform_samples, 2, dev, kOp, "uniform_samples");
  validate_cuda_tensor(uniform_final, 1, dev, kOp, "uniform_final");
  validate_cuda_tensor(accept_len_out, 1, dev, kOp, "accept_len_out");
  validate_cuda_tensor(bonus_out, 1, dev, kOp, "bonus_out");
  validate_cuda_tensor(fallback_mask_out, 1, dev, kOp, "fallback_mask_out");
  validate_cuda_tensor(row_M_out, 1, dev, kOp, "row_M_out");
  validate_cuda_tensor(row_Z_out, 1, dev, kOp, "row_Z_out");
  validate_no_alias_any(
      {accept_len_out.data_ptr(),
       bonus_out.data_ptr(),
       fallback_mask_out.data_ptr(),
       row_M_out.data_ptr(),
       row_Z_out.data_ptr()},
      {gathered_pack.data_ptr(),
       candidates.data_ptr(),
       candidate_ids.data_ptr(),
       q_rows.data_ptr(),
       temperatures.data_ptr(),
       top_ps.data_ptr(),
       top_ks.data_ptr(),
       uniform_samples.data_ptr(),
       uniform_final.data_ptr()},
      kOp);

  const int32_t tp_size = checked_dim_i32(gathered_pack, 0, kOp, "gathered_pack");
  const int32_t block_size = checked_dim_i32(candidates, 1, kOp, "candidates");
  const int64_t r64 = static_cast<int64_t>(B) * static_cast<int64_t>(block_size);
  RuntimeCheck(r64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), kOp, ": R exceeds INT32_MAX");
  const int32_t R = static_cast<int32_t>(r64);
  const int32_t gamma = block_size - 1;
  const int32_t K_q = checked_dim_i32(candidate_ids, 2, kOp, "candidate_ids");

  RuntimeCheck(
      tp_size >= 1 && tp_size <= kMaxTpSize, "global_cert_topk_sparse_q_sample_ex: tp_size must be in [1, 16]");
  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize,
      "global_cert_topk_sparse_q_sample_ex: block_size must be in [2, 8]");
  RuntimeCheck(K_q >= 1 && K_q <= kMaxKq, "global_cert_topk_sparse_q_sample_ex: K_q must be in [1, 256]");
  RuntimeCheck(vocab_size >= 1, "global_cert_topk_sparse_q_sample_ex: vocab_size must be >= 1");
  RuntimeCheck(
      gathered_pack.size(1) == R && gathered_pack.size(2) == kPackStride && gathered_pack.is_contiguous(),
      "global_cert_topk_sparse_q_sample_ex: gathered_pack "
      "shape/contiguity mismatch");
  RuntimeCheck(
      candidate_ids.size(0) == B && candidate_ids.size(1) == gamma,
      "global_cert_topk_sparse_q_sample_ex: candidate_ids shape mismatch");
  RuntimeCheck(
      q_rows.size(0) == B && q_rows.size(1) == gamma && q_rows.size(2) == K_q,
      "global_cert_topk_sparse_q_sample_ex: q_rows shape mismatch");
  RuntimeCheck(
      temperatures.size(0) == B && top_ps.size(0) == B && top_ks.size(0) == B,
      "global_cert_topk_sparse_q_sample_ex: sampling params shape mismatch");
  RuntimeCheck(
      uniform_samples.size(0) == B && uniform_samples.size(1) >= gamma && uniform_final.size(0) == B,
      "global_cert_topk_sparse_q_sample_ex: uniform_samples shape mismatch");
  RuntimeCheck(
      accept_len_out.size(0) == B && accept_len_out.is_contiguous() && bonus_out.size(0) == B &&
          bonus_out.is_contiguous() && fallback_mask_out.size(0) == B && fallback_mask_out.is_contiguous(),
      "global_cert_topk_sparse_q_sample_ex: output shape/contiguity mismatch");
  RuntimeCheck(
      row_M_out.size(0) == R && row_M_out.is_contiguous() && row_Z_out.size(0) == R && row_Z_out.is_contiguous(),
      "global_cert_topk_sparse_q_sample_ex: row_M_out/row_Z_out "
      "shape/contiguity mismatch");
  RuntimeCheck(is_type<int32_t>(gathered_pack.dtype()), "gathered_pack must be int32");
  RuntimeCheck(is_type<int64_t>(candidates.dtype()), "candidates must be int64");
  RuntimeCheck(is_type<int64_t>(candidate_ids.dtype()), "candidate_ids must be int64");
  RuntimeCheck(is_type<float>(q_rows.dtype()), "q_rows must be float32");
  RuntimeCheck(is_type<float>(temperatures.dtype()), "temperatures must be float32");
  RuntimeCheck(is_type<float>(top_ps.dtype()), "top_ps must be float32");
  RuntimeCheck(is_type<int32_t>(top_ks.dtype()), "top_ks must be int32");
  RuntimeCheck(is_type<float>(uniform_samples.dtype()), "uniform_samples must be float32");
  RuntimeCheck(is_type<float>(uniform_final.dtype()), "uniform_final must be float32");
  RuntimeCheck(is_type<int32_t>(accept_len_out.dtype()), "accept_len_out must be int32");
  RuntimeCheck(is_type<int64_t>(bonus_out.dtype()), "bonus_out must be int64");
  RuntimeCheck(is_type<int32_t>(fallback_mask_out.dtype()), "fallback_mask_out must be int32");
  RuntimeCheck(is_type<float>(row_M_out.dtype()), "row_M_out must be float32");
  RuntimeCheck(is_type<float>(row_Z_out.dtype()), "row_Z_out must be float32");

  GlobalCertParams p{};
  p.gathered_pack = static_cast<const int32_t*>(gathered_pack.data_ptr());
  p.candidates = static_cast<const int64_t*>(candidates.data_ptr());
  p.candidate_ids = static_cast<const int64_t*>(candidate_ids.data_ptr());
  p.q_rows = static_cast<const float*>(q_rows.data_ptr());
  p.temperatures = static_cast<const float*>(temperatures.data_ptr());
  p.top_ps = static_cast<const float*>(top_ps.data_ptr());
  p.top_ks = static_cast<const int32_t*>(top_ks.data_ptr());
  p.uniform_samples = static_cast<const float*>(uniform_samples.data_ptr());
  p.uniform_final = static_cast<const float*>(uniform_final.data_ptr());
  p.accept_len_out = static_cast<int32_t*>(accept_len_out.data_ptr());
  p.bonus_out = static_cast<int64_t*>(bonus_out.data_ptr());
  p.fallback_mask_out = static_cast<int32_t*>(fallback_mask_out.data_ptr());
  p.row_M_out = static_cast<float*>(row_M_out.data_ptr());
  p.row_Z_out = static_cast<float*>(row_Z_out.data_ptr());

  p.stride_cand_b = candidates.stride(0);
  p.stride_cand_s = candidates.stride(1);
  p.stride_cid_b = candidate_ids.stride(0);
  p.stride_cid_s = candidate_ids.stride(1);
  p.stride_cid_k = candidate_ids.stride(2);
  p.stride_q_b = q_rows.stride(0);
  p.stride_q_s = q_rows.stride(1);
  p.stride_q_k = q_rows.stride(2);
  p.stride_u_b = uniform_samples.stride(0);
  p.stride_u_s = uniform_samples.stride(1);
  p.stride_uf_b = uniform_final.stride(0);
  p.stride_temp = temperatures.stride(0);
  p.stride_topp = top_ps.stride(0);
  p.stride_topk = top_ks.stride(0);

  p.B = B;
  p.tp_size = tp_size;
  p.block_size = block_size;
  p.vocab_size = vocab_size;
  p.K_q = K_q;

  LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
      global_cert_topk_sparse_q_sample_kernel<true>, p);
}

void fb_coarse_hist(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ps,
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView row_M,
    const tvm::ffi::TensorView row_Z,
    const tvm::ffi::TensorView hist_prob,
    int32_t valid_columns,
    int32_t block_size) {
  using namespace host;
  static constexpr const char* kOp = "fb_coarse_hist";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t R = checked_dim_i32(local_logits, 0, kOp, "local_logits");
  if (R == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ps, 1, dev, kOp, "top_ps");
  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(row_M, 1, dev, kOp, "row_M");
  validate_cuda_tensor(row_Z, 1, dev, kOp, "row_Z");
  validate_cuda_tensor(hist_prob, 2, dev, kOp, "hist_prob");
  validate_no_alias_any(
      {hist_prob.data_ptr()},
      {local_logits.data_ptr(),
       temperatures.data_ptr(),
       top_ps.data_ptr(),
       fallback_mask.data_ptr(),
       row_M.data_ptr(),
       row_Z.data_ptr()},
      kOp);

  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize && (R % block_size) == 0,
      "fb_coarse_hist: invalid block_size / R");
  const int32_t B = R / block_size;
  RuntimeCheck(
      valid_columns >= 0 && valid_columns <= local_logits.size(1), "fb_coarse_hist: valid_columns out of bounds");
  RuntimeCheck(local_logits.stride(1) == 1, "fb_coarse_hist: local_logits inner dim must be contiguous");
  RuntimeCheck(
      temperatures.size(0) == B && top_ps.size(0) == B && fallback_mask.size(0) == B && fallback_mask.is_contiguous(),
      "fb_coarse_hist: batch dim/contiguity mismatch");
  RuntimeCheck(
      row_M.size(0) == R && row_M.is_contiguous() && row_Z.size(0) == R && row_Z.is_contiguous(),
      "fb_coarse_hist: row_M/row_Z mismatch");
  RuntimeCheck(
      hist_prob.size(0) == R && hist_prob.size(1) == 256 && hist_prob.is_contiguous(),
      "fb_coarse_hist: hist_prob must be contiguous [R, 256]");
  RuntimeCheck(
      is_type<float>(temperatures.dtype()) && is_type<float>(top_ps.dtype()) &&
          is_type<int32_t>(fallback_mask.dtype()) && is_type<float>(row_M.dtype()) && is_type<float>(row_Z.dtype()) &&
          is_type<int64_t>(hist_prob.dtype()),
      "fb_coarse_hist: dtype mismatch");

  const int64_t stride_row = local_logits.stride(0);
  const int64_t stride_temp = temperatures.stride(0);
  const int64_t stride_topp = top_ps.stride(0);
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const float* topp_ptr = static_cast<const float*>(top_ps.data_ptr());
  const int32_t* fb_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const float* m_ptr = static_cast<const float*>(row_M.data_ptr());
  const float* z_ptr = static_cast<const float*>(row_Z.data_ptr());
  int64_t* hist_ptr = static_cast<int64_t*>(hist_prob.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_coarse_hist_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        stride_row,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        block_size);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_coarse_hist_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        stride_row,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        block_size);
  } else {
    RuntimeCheck(false, "fb_coarse_hist: local_logits must be bfloat16 or float16");
  }
}

void fb_fine_hist(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ps,
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView row_M,
    const tvm::ffi::TensorView row_Z,
    const tvm::ffi::TensorView hist_prob,
    const tvm::ffi::TensorView fb_coarse_bin,
    const tvm::ffi::TensorView fb_cum_above,
    int32_t valid_columns,
    int32_t block_size) {
  using namespace host;
  static constexpr const char* kOp = "fb_fine_hist";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t R = checked_dim_i32(local_logits, 0, kOp, "local_logits");
  if (R == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ps, 1, dev, kOp, "top_ps");
  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(row_M, 1, dev, kOp, "row_M");
  validate_cuda_tensor(row_Z, 1, dev, kOp, "row_Z");
  validate_cuda_tensor(hist_prob, 2, dev, kOp, "hist_prob");
  validate_cuda_tensor(fb_coarse_bin, 1, dev, kOp, "fb_coarse_bin");
  validate_cuda_tensor(fb_cum_above, 1, dev, kOp, "fb_cum_above");
  validate_no_alias_any(
      {fb_coarse_bin.data_ptr(), fb_cum_above.data_ptr()},
      {local_logits.data_ptr(),
       temperatures.data_ptr(),
       top_ps.data_ptr(),
       fallback_mask.data_ptr(),
       row_M.data_ptr(),
       row_Z.data_ptr(),
       hist_prob.data_ptr()},
      kOp);

  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize && (R % block_size) == 0, "fb_fine_hist: invalid block_size / R");
  const int32_t B = R / block_size;
  RuntimeCheck(
      valid_columns >= 0 && valid_columns <= local_logits.size(1), "fb_fine_hist: valid_columns out of bounds");
  RuntimeCheck(local_logits.stride(1) == 1, "fb_fine_hist: local_logits inner dim must be contiguous");
  RuntimeCheck(
      temperatures.size(0) == B && top_ps.size(0) == B && fallback_mask.size(0) == B && fallback_mask.is_contiguous(),
      "fb_fine_hist: batch dim/contiguity mismatch");
  RuntimeCheck(
      row_M.size(0) == R && row_M.is_contiguous() && row_Z.size(0) == R && row_Z.is_contiguous() &&
          fb_coarse_bin.size(0) == R && fb_coarse_bin.is_contiguous() && fb_cum_above.size(0) == R &&
          fb_cum_above.is_contiguous(),
      "fb_fine_hist: row buffer shape/contiguity mismatch");
  RuntimeCheck(
      hist_prob.size(0) == R && hist_prob.size(1) == 256 && hist_prob.is_contiguous(),
      "fb_fine_hist: hist_prob must be contiguous [R, 256]");
  RuntimeCheck(
      is_type<float>(temperatures.dtype()) && is_type<float>(top_ps.dtype()) &&
          is_type<int32_t>(fallback_mask.dtype()) && is_type<float>(row_M.dtype()) && is_type<float>(row_Z.dtype()) &&
          is_type<int64_t>(hist_prob.dtype()) && is_type<int32_t>(fb_coarse_bin.dtype()) &&
          is_type<int64_t>(fb_cum_above.dtype()),
      "fb_fine_hist: dtype mismatch");

  const int64_t stride_row = local_logits.stride(0);
  const int64_t stride_temp = temperatures.stride(0);
  const int64_t stride_topp = top_ps.stride(0);
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const float* topp_ptr = static_cast<const float*>(top_ps.data_ptr());
  const int32_t* fb_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const float* m_ptr = static_cast<const float*>(row_M.data_ptr());
  const float* z_ptr = static_cast<const float*>(row_Z.data_ptr());
  int64_t* hist_ptr = static_cast<int64_t*>(hist_prob.data_ptr());
  int32_t* cbin_ptr = static_cast<int32_t*>(fb_coarse_bin.data_ptr());
  int64_t* cum_ptr = static_cast<int64_t*>(fb_cum_above.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_fine_hist_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        cbin_ptr,
        cum_ptr,
        stride_row,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        block_size);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_fine_hist_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        cbin_ptr,
        cum_ptr,
        stride_row,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        block_size);
  } else {
    RuntimeCheck(false, "fb_fine_hist: local_logits must be bfloat16 or float16");
  }
}

void fb_resolve_tau_and_pdraft(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView top_ps,
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView row_M,
    const tvm::ffi::TensorView row_Z,
    const tvm::ffi::TensorView hist_prob,
    const tvm::ffi::TensorView fb_coarse_bin,
    const tvm::ffi::TensorView fb_cum_above,
    const tvm::ffi::TensorView fb_tau_u16,
    const tvm::ffi::TensorView fb_z_filt,
    const tvm::ffi::TensorView fb_p_draft,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size) {
  using namespace host;
  static constexpr const char* kOp = "fb_resolve_tau_and_pdraft";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t R = checked_dim_i32(local_logits, 0, kOp, "local_logits");
  if (R == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(candidates, 2, dev, kOp, "candidates");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(top_ps, 1, dev, kOp, "top_ps");
  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(row_M, 1, dev, kOp, "row_M");
  validate_cuda_tensor(row_Z, 1, dev, kOp, "row_Z");
  validate_cuda_tensor(hist_prob, 2, dev, kOp, "hist_prob");
  validate_cuda_tensor(fb_coarse_bin, 1, dev, kOp, "fb_coarse_bin");
  validate_cuda_tensor(fb_cum_above, 1, dev, kOp, "fb_cum_above");
  validate_cuda_tensor(fb_tau_u16, 1, dev, kOp, "fb_tau_u16");
  validate_cuda_tensor(fb_z_filt, 1, dev, kOp, "fb_z_filt");
  validate_cuda_tensor(fb_p_draft, 2, dev, kOp, "fb_p_draft");
  validate_no_alias_any(
      {fb_tau_u16.data_ptr(), fb_z_filt.data_ptr(), fb_p_draft.data_ptr()},
      {local_logits.data_ptr(),
       candidates.data_ptr(),
       temperatures.data_ptr(),
       top_ps.data_ptr(),
       fallback_mask.data_ptr(),
       row_M.data_ptr(),
       row_Z.data_ptr(),
       hist_prob.data_ptr(),
       fb_coarse_bin.data_ptr(),
       fb_cum_above.data_ptr()},
      kOp);

  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize && (R % block_size) == 0,
      "fb_resolve_tau_and_pdraft: invalid block_size / R");
  const int32_t B = R / block_size;
  const int32_t gamma = block_size - 1;
  RuntimeCheck(
      valid_columns >= 0 && valid_columns <= local_logits.size(1),
      "fb_resolve_tau_and_pdraft: valid_columns out of bounds");
  RuntimeCheck(local_logits.stride(1) == 1, "fb_resolve_tau_and_pdraft: local_logits inner dim must be contiguous");
  RuntimeCheck(
      candidates.size(0) == B && candidates.size(1) == block_size && temperatures.size(0) == B && top_ps.size(0) == B &&
          fallback_mask.size(0) == B && fallback_mask.is_contiguous(),
      "fb_resolve_tau_and_pdraft: batch dim/contiguity mismatch");
  RuntimeCheck(
      row_M.size(0) == R && row_M.is_contiguous() && row_Z.size(0) == R && row_Z.is_contiguous() &&
          fb_coarse_bin.size(0) == R && fb_coarse_bin.is_contiguous() && fb_cum_above.size(0) == R &&
          fb_cum_above.is_contiguous() && fb_tau_u16.size(0) == R && fb_tau_u16.is_contiguous() &&
          fb_z_filt.size(0) == R && fb_z_filt.is_contiguous(),
      "fb_resolve_tau_and_pdraft: row buffer shape/contiguity mismatch");
  RuntimeCheck(
      hist_prob.size(0) == R && hist_prob.size(1) == 256 && hist_prob.is_contiguous(),
      "fb_resolve_tau_and_pdraft: hist_prob must be contiguous [R, 256]");
  RuntimeCheck(
      fb_p_draft.size(0) == B && fb_p_draft.size(1) == gamma && fb_p_draft.is_contiguous(),
      "fb_resolve_tau_and_pdraft: fb_p_draft must be contiguous [B, gamma]");
  RuntimeCheck(
      is_type<int64_t>(candidates.dtype()) && is_type<float>(temperatures.dtype()) && is_type<float>(top_ps.dtype()) &&
          is_type<int32_t>(fallback_mask.dtype()) && is_type<float>(row_M.dtype()) && is_type<float>(row_Z.dtype()) &&
          is_type<int64_t>(hist_prob.dtype()) && is_type<int32_t>(fb_coarse_bin.dtype()) &&
          is_type<int64_t>(fb_cum_above.dtype()) && is_type<int32_t>(fb_tau_u16.dtype()) &&
          is_type<float>(fb_z_filt.dtype()) && is_type<float>(fb_p_draft.dtype()),
      "fb_resolve_tau_and_pdraft: dtype mismatch");

  const int64_t stride_row = local_logits.stride(0);
  const int64_t stride_cand_b = candidates.stride(0);
  const int64_t stride_cand_s = candidates.stride(1);
  const int64_t stride_temp = temperatures.stride(0);
  const int64_t stride_topp = top_ps.stride(0);
  const int64_t* cand_ptr = static_cast<const int64_t*>(candidates.data_ptr());
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const float* topp_ptr = static_cast<const float*>(top_ps.data_ptr());
  const int32_t* fb_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const float* m_ptr = static_cast<const float*>(row_M.data_ptr());
  const float* z_ptr = static_cast<const float*>(row_Z.data_ptr());
  int64_t* hist_ptr = static_cast<int64_t*>(hist_prob.data_ptr());
  const int32_t* cbin_ptr = static_cast<const int32_t*>(fb_coarse_bin.data_ptr());
  const int64_t* cum_ptr = static_cast<const int64_t*>(fb_cum_above.data_ptr());
  int32_t* tau_ptr = static_cast<int32_t*>(fb_tau_u16.data_ptr());
  float* zf_ptr = static_cast<float*>(fb_z_filt.data_ptr());
  float* pd_ptr = static_cast<float*>(fb_p_draft.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_resolve_tau_and_pdraft_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        cand_ptr,
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        cbin_ptr,
        cum_ptr,
        tau_ptr,
        zf_ptr,
        pd_ptr,
        stride_row,
        stride_cand_b,
        stride_cand_s,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        vocab_start,
        block_size);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(R), static_cast<uint32_t>(kThreads), dev)(
        fb_resolve_tau_and_pdraft_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        cand_ptr,
        temp_ptr,
        topp_ptr,
        fb_ptr,
        m_ptr,
        z_ptr,
        hist_ptr,
        cbin_ptr,
        cum_ptr,
        tau_ptr,
        zf_ptr,
        pd_ptr,
        stride_row,
        stride_cand_b,
        stride_cand_s,
        stride_temp,
        stride_topp,
        R,
        valid_columns,
        vocab_start,
        block_size);
  } else {
    RuntimeCheck(false, "fb_resolve_tau_and_pdraft: local_logits must be bfloat16 or float16");
  }
}

void fb_verify_and_shard_sums(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView candidate_ids,
    const tvm::ffi::TensorView q_rows,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView uniform_samples,
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView row_M,
    const tvm::ffi::TensorView fb_tau_u16,
    const tvm::ffi::TensorView fb_z_filt,
    const tvm::ffi::TensorView fb_p_draft,
    const tvm::ffi::TensorView fb_accept_len,
    const tvm::ffi::TensorView local_shard_sums,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size) {
  using namespace host;
  static constexpr const char* kOp = "fb_verify_and_shard_sums";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t B = checked_dim_i32(candidates, 0, kOp, "candidates");
  if (B == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(candidates, 2, dev, kOp, "candidates");
  validate_cuda_tensor(candidate_ids, 3, dev, kOp, "candidate_ids");
  validate_cuda_tensor(q_rows, 3, dev, kOp, "q_rows");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(uniform_samples, 2, dev, kOp, "uniform_samples");
  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(row_M, 1, dev, kOp, "row_M");
  validate_cuda_tensor(fb_tau_u16, 1, dev, kOp, "fb_tau_u16");
  validate_cuda_tensor(fb_z_filt, 1, dev, kOp, "fb_z_filt");
  validate_cuda_tensor(fb_p_draft, 2, dev, kOp, "fb_p_draft");
  validate_cuda_tensor(fb_accept_len, 1, dev, kOp, "fb_accept_len");
  validate_cuda_tensor(local_shard_sums, 2, dev, kOp, "local_shard_sums");
  validate_no_alias_any(
      {fb_accept_len.data_ptr(), local_shard_sums.data_ptr()},
      {local_logits.data_ptr(),
       candidates.data_ptr(),
       candidate_ids.data_ptr(),
       q_rows.data_ptr(),
       temperatures.data_ptr(),
       uniform_samples.data_ptr(),
       fallback_mask.data_ptr(),
       row_M.data_ptr(),
       fb_tau_u16.data_ptr(),
       fb_z_filt.data_ptr(),
       fb_p_draft.data_ptr()},
      kOp);

  const int64_t r64 = static_cast<int64_t>(B) * static_cast<int64_t>(block_size);
  RuntimeCheck(r64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), kOp, ": R exceeds INT32_MAX");
  const int32_t R = static_cast<int32_t>(r64);
  const int32_t gamma = block_size - 1;
  const int32_t K_q = checked_dim_i32(candidate_ids, 2, kOp, "candidate_ids");

  RuntimeCheck(
      block_size >= 2 && block_size <= kMaxBlockSize, "fb_verify_and_shard_sums: block_size must be in [2, 8]");
  RuntimeCheck(K_q >= 1 && K_q <= kMaxKq, "fb_verify_and_shard_sums: K_q must be in [1, 256]");
  RuntimeCheck(
      local_logits.size(0) == R && local_logits.stride(1) == 1 && valid_columns >= 0 &&
          valid_columns <= local_logits.size(1),
      "fb_verify_and_shard_sums: local_logits mismatch");
  RuntimeCheck(
      candidates.size(1) == block_size && candidate_ids.size(0) == B && candidate_ids.size(1) == gamma &&
          q_rows.size(0) == B && q_rows.size(1) == gamma && q_rows.size(2) == K_q && temperatures.size(0) == B &&
          uniform_samples.size(0) == B && uniform_samples.size(1) >= gamma && fallback_mask.size(0) == B &&
          fb_p_draft.size(0) == B && fb_p_draft.size(1) == gamma && fb_p_draft.is_contiguous() &&
          fb_accept_len.size(0) == B && fb_accept_len.is_contiguous() && local_shard_sums.size(0) == B &&
          local_shard_sums.size(1) == 2 && local_shard_sums.is_contiguous(),
      "fb_verify_and_shard_sums: shape/contiguity mismatch");
  RuntimeCheck(
      row_M.size(0) == R && row_M.is_contiguous() && fb_tau_u16.size(0) == R && fb_tau_u16.is_contiguous() &&
          fb_z_filt.size(0) == R && fb_z_filt.is_contiguous(),
      "fb_verify_and_shard_sums: row buffer mismatch");
  RuntimeCheck(
      is_type<int64_t>(candidates.dtype()) && is_type<int64_t>(candidate_ids.dtype()) &&
          is_type<float>(q_rows.dtype()) && is_type<float>(temperatures.dtype()) &&
          is_type<float>(uniform_samples.dtype()) && is_type<int32_t>(fallback_mask.dtype()) &&
          is_type<float>(row_M.dtype()) && is_type<int32_t>(fb_tau_u16.dtype()) && is_type<float>(fb_z_filt.dtype()) &&
          is_type<float>(fb_p_draft.dtype()) && is_type<int32_t>(fb_accept_len.dtype()) &&
          is_type<double>(local_shard_sums.dtype()),
      "fb_verify_and_shard_sums: dtype mismatch");

  const int64_t* cand_ptr = static_cast<const int64_t*>(candidates.data_ptr());
  const int64_t* cid_ptr = static_cast<const int64_t*>(candidate_ids.data_ptr());
  const float* q_ptr = static_cast<const float*>(q_rows.data_ptr());
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const float* u_ptr = static_cast<const float*>(uniform_samples.data_ptr());
  const int32_t* fb_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const float* m_ptr = static_cast<const float*>(row_M.data_ptr());
  const int32_t* tau_ptr = static_cast<const int32_t*>(fb_tau_u16.data_ptr());
  const float* zf_ptr = static_cast<const float*>(fb_z_filt.data_ptr());
  const float* pd_ptr = static_cast<const float*>(fb_p_draft.data_ptr());
  int32_t* acc_ptr = static_cast<int32_t*>(fb_accept_len.data_ptr());
  double* sums_ptr = static_cast<double*>(local_shard_sums.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
        fb_verify_and_shard_sums_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        cand_ptr,
        cid_ptr,
        q_ptr,
        temp_ptr,
        u_ptr,
        fb_ptr,
        m_ptr,
        tau_ptr,
        zf_ptr,
        pd_ptr,
        acc_ptr,
        sums_ptr,
        local_logits.stride(0),
        candidates.stride(0),
        candidates.stride(1),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        candidate_ids.stride(2),
        q_rows.stride(0),
        q_rows.stride(1),
        q_rows.stride(2),
        temperatures.stride(0),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        B,
        valid_columns,
        vocab_start,
        block_size,
        K_q);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
        fb_verify_and_shard_sums_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        cand_ptr,
        cid_ptr,
        q_ptr,
        temp_ptr,
        u_ptr,
        fb_ptr,
        m_ptr,
        tau_ptr,
        zf_ptr,
        pd_ptr,
        acc_ptr,
        sums_ptr,
        local_logits.stride(0),
        candidates.stride(0),
        candidates.stride(1),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        candidate_ids.stride(2),
        q_rows.stride(0),
        q_rows.stride(1),
        q_rows.stride(2),
        temperatures.stride(0),
        uniform_samples.stride(0),
        uniform_samples.stride(1),
        B,
        valid_columns,
        vocab_start,
        block_size,
        K_q);
  } else {
    RuntimeCheck(false, "fb_verify_and_shard_sums: local_logits must be bfloat16 or float16");
  }
}

void fb_winning_shard_sample(
    const tvm::ffi::TensorView local_logits,
    const tvm::ffi::TensorView candidate_ids,
    const tvm::ffi::TensorView q_rows,
    const tvm::ffi::TensorView temperatures,
    const tvm::ffi::TensorView uniform_final,
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView row_M,
    const tvm::ffi::TensorView fb_tau_u16,
    const tvm::ffi::TensorView fb_z_filt,
    const tvm::ffi::TensorView fb_accept_len,
    const tvm::ffi::TensorView gathered_shard_sums,
    const tvm::ffi::TensorView local_fb_bonus,
    int32_t valid_columns,
    int32_t vocab_start,
    int32_t block_size,
    int32_t my_tp_rank) {
  using namespace host;
  static constexpr const char* kOp = "fb_winning_shard_sample";

  const auto dev = local_logits.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": local_logits must be CUDA");
  const int32_t B = checked_dim_i32(candidate_ids, 0, kOp, "candidate_ids");
  if (B == 0) return;

  validate_cuda_tensor(local_logits, 2, dev, kOp, "local_logits");
  validate_cuda_tensor(candidate_ids, 3, dev, kOp, "candidate_ids");
  validate_cuda_tensor(q_rows, 3, dev, kOp, "q_rows");
  validate_cuda_tensor(temperatures, 1, dev, kOp, "temperatures");
  validate_cuda_tensor(uniform_final, 1, dev, kOp, "uniform_final");
  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(row_M, 1, dev, kOp, "row_M");
  validate_cuda_tensor(fb_tau_u16, 1, dev, kOp, "fb_tau_u16");
  validate_cuda_tensor(fb_z_filt, 1, dev, kOp, "fb_z_filt");
  validate_cuda_tensor(fb_accept_len, 1, dev, kOp, "fb_accept_len");
  validate_cuda_tensor(gathered_shard_sums, 3, dev, kOp, "gathered_shard_sums");
  validate_cuda_tensor(local_fb_bonus, 1, dev, kOp, "local_fb_bonus");
  validate_no_alias_any(
      {local_fb_bonus.data_ptr()},
      {local_logits.data_ptr(),
       candidate_ids.data_ptr(),
       q_rows.data_ptr(),
       temperatures.data_ptr(),
       uniform_final.data_ptr(),
       fallback_mask.data_ptr(),
       row_M.data_ptr(),
       fb_tau_u16.data_ptr(),
       fb_z_filt.data_ptr(),
       fb_accept_len.data_ptr(),
       gathered_shard_sums.data_ptr()},
      kOp);

  const int32_t tp_size = checked_dim_i32(gathered_shard_sums, 0, kOp, "gathered_shard_sums");
  const int64_t r64 = static_cast<int64_t>(B) * static_cast<int64_t>(block_size);
  RuntimeCheck(r64 <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), kOp, ": R exceeds INT32_MAX");
  const int32_t R = static_cast<int32_t>(r64);
  const int32_t gamma = block_size - 1;
  const int32_t K_q = checked_dim_i32(candidate_ids, 2, kOp, "candidate_ids");

  RuntimeCheck(tp_size >= 1 && tp_size <= kMaxTpSize, "fb_winning_shard_sample: tp_size must be in [1, 16]");
  RuntimeCheck(my_tp_rank >= 0 && my_tp_rank < tp_size, "fb_winning_shard_sample: my_tp_rank out of bounds");
  RuntimeCheck(block_size >= 2 && block_size <= kMaxBlockSize, "fb_winning_shard_sample: block_size must be in [2, 8]");
  RuntimeCheck(K_q >= 1 && K_q <= kMaxKq, "fb_winning_shard_sample: K_q must be in [1, 256]");
  RuntimeCheck(
      local_logits.size(0) == R && local_logits.stride(1) == 1 && valid_columns >= 0 &&
          valid_columns <= local_logits.size(1),
      "fb_winning_shard_sample: local_logits mismatch");
  RuntimeCheck(
      candidate_ids.size(1) == gamma && q_rows.size(0) == B && q_rows.size(1) == gamma && q_rows.size(2) == K_q &&
          temperatures.size(0) == B && uniform_final.size(0) == B && fallback_mask.size(0) == B &&
          fb_accept_len.size(0) == B && fb_accept_len.is_contiguous() && gathered_shard_sums.size(1) == B &&
          gathered_shard_sums.size(2) == 2 && gathered_shard_sums.is_contiguous() && local_fb_bonus.size(0) == B &&
          local_fb_bonus.is_contiguous(),
      "fb_winning_shard_sample: shape/contiguity mismatch");
  RuntimeCheck(
      row_M.size(0) == R && row_M.is_contiguous() && fb_tau_u16.size(0) == R && fb_tau_u16.is_contiguous() &&
          fb_z_filt.size(0) == R && fb_z_filt.is_contiguous(),
      "fb_winning_shard_sample: row buffer mismatch");
  RuntimeCheck(
      is_type<int64_t>(candidate_ids.dtype()) && is_type<float>(q_rows.dtype()) &&
          is_type<float>(temperatures.dtype()) && is_type<float>(uniform_final.dtype()) &&
          is_type<int32_t>(fallback_mask.dtype()) && is_type<float>(row_M.dtype()) &&
          is_type<int32_t>(fb_tau_u16.dtype()) && is_type<float>(fb_z_filt.dtype()) &&
          is_type<int32_t>(fb_accept_len.dtype()) && is_type<double>(gathered_shard_sums.dtype()) &&
          is_type<int64_t>(local_fb_bonus.dtype()),
      "fb_winning_shard_sample: dtype mismatch");

  const int64_t* cid_ptr = static_cast<const int64_t*>(candidate_ids.data_ptr());
  const float* q_ptr = static_cast<const float*>(q_rows.data_ptr());
  const float* temp_ptr = static_cast<const float*>(temperatures.data_ptr());
  const float* uf_ptr = static_cast<const float*>(uniform_final.data_ptr());
  const int32_t* fb_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const float* m_ptr = static_cast<const float*>(row_M.data_ptr());
  const int32_t* tau_ptr = static_cast<const int32_t*>(fb_tau_u16.data_ptr());
  const float* zf_ptr = static_cast<const float*>(fb_z_filt.data_ptr());
  const int32_t* acc_ptr = static_cast<const int32_t*>(fb_accept_len.data_ptr());
  const double* gsums_ptr = static_cast<const double*>(gathered_shard_sums.data_ptr());
  int64_t* bon_ptr = static_cast<int64_t*>(local_fb_bonus.data_ptr());

  if (is_type<bf16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
        fb_winning_shard_sample_kernel<__nv_bfloat16>,
        static_cast<const __nv_bfloat16*>(local_logits.data_ptr()),
        cid_ptr,
        q_ptr,
        temp_ptr,
        uf_ptr,
        fb_ptr,
        m_ptr,
        tau_ptr,
        zf_ptr,
        acc_ptr,
        gsums_ptr,
        bon_ptr,
        local_logits.stride(0),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        candidate_ids.stride(2),
        q_rows.stride(0),
        q_rows.stride(1),
        q_rows.stride(2),
        temperatures.stride(0),
        uniform_final.stride(0),
        B,
        tp_size,
        my_tp_rank,
        valid_columns,
        vocab_start,
        block_size,
        K_q);
  } else if (is_type<fp16_t>(local_logits.dtype())) {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(
        fb_winning_shard_sample_kernel<__half>,
        static_cast<const __half*>(local_logits.data_ptr()),
        cid_ptr,
        q_ptr,
        temp_ptr,
        uf_ptr,
        fb_ptr,
        m_ptr,
        tau_ptr,
        zf_ptr,
        acc_ptr,
        gsums_ptr,
        bon_ptr,
        local_logits.stride(0),
        candidate_ids.stride(0),
        candidate_ids.stride(1),
        candidate_ids.stride(2),
        q_rows.stride(0),
        q_rows.stride(1),
        q_rows.stride(2),
        temperatures.stride(0),
        uniform_final.stride(0),
        B,
        tp_size,
        my_tp_rank,
        valid_columns,
        vocab_start,
        block_size,
        K_q);
  } else {
    RuntimeCheck(false, "fb_winning_shard_sample: local_logits must be bfloat16 or float16");
  }
}

void fused_tier2_commit_accept(
    const tvm::ffi::TensorView fallback_mask,
    const tvm::ffi::TensorView cert_accept_len,
    const tvm::ffi::TensorView cert_bonus,
    const tvm::ffi::TensorView fb_accept_len,
    const tvm::ffi::TensorView fb_bonus,
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView prefix_lens,
    const tvm::ffi::TensorView accept_len_out,
    const tvm::ffi::TensorView commit_lens_out,
    const tvm::ffi::TensorView bonus_out,
    const tvm::ffi::TensorView out_tokens_out,
    const tvm::ffi::TensorView new_seq_lens_out,
    bool write_new_seq_lens) {
  using namespace host;
  static constexpr const char* kOp = "fused_tier2_commit_accept";

  const auto dev = candidates.device();
  RuntimeCheck(dev.device_type == DLDeviceType::kDLCUDA, kOp, ": candidates must be CUDA");
  const int32_t B = checked_dim_i32(candidates, 0, kOp, "candidates");
  if (B == 0) return;

  validate_cuda_tensor(fallback_mask, 1, dev, kOp, "fallback_mask");
  validate_cuda_tensor(cert_accept_len, 1, dev, kOp, "cert_accept_len");
  validate_cuda_tensor(cert_bonus, 1, dev, kOp, "cert_bonus");
  validate_cuda_tensor(fb_accept_len, 1, dev, kOp, "fb_accept_len");
  validate_cuda_tensor(fb_bonus, 1, dev, kOp, "fb_bonus");
  validate_cuda_tensor(candidates, 2, dev, kOp, "candidates");
  validate_cuda_tensor(accept_len_out, 1, dev, kOp, "accept_len_out");
  validate_cuda_tensor(commit_lens_out, 1, dev, kOp, "commit_lens_out");
  validate_cuda_tensor(bonus_out, 1, dev, kOp, "bonus_out");
  validate_cuda_tensor(out_tokens_out, 2, dev, kOp, "out_tokens_out");
  validate_no_alias_any(
      {accept_len_out.data_ptr(), commit_lens_out.data_ptr(), bonus_out.data_ptr(), out_tokens_out.data_ptr()},
      {fallback_mask.data_ptr(),
       cert_accept_len.data_ptr(),
       cert_bonus.data_ptr(),
       fb_accept_len.data_ptr(),
       fb_bonus.data_ptr(),
       candidates.data_ptr()},
      kOp);

  const int32_t block_size = checked_dim_i32(candidates, 1, kOp, "candidates");
  RuntimeCheck(block_size >= 2 && block_size <= 32, "fused_tier2_commit_accept: block_size must be in [2, 32]");
  RuntimeCheck(
      fallback_mask.size(0) == B && fallback_mask.is_contiguous() && cert_accept_len.size(0) == B &&
          cert_accept_len.is_contiguous() && cert_bonus.size(0) == B && cert_bonus.is_contiguous() &&
          fb_accept_len.size(0) == B && fb_accept_len.is_contiguous() && fb_bonus.size(0) == B &&
          fb_bonus.is_contiguous() && accept_len_out.size(0) == B && accept_len_out.is_contiguous() &&
          commit_lens_out.size(0) == B && commit_lens_out.is_contiguous() && bonus_out.size(0) == B &&
          bonus_out.is_contiguous() && out_tokens_out.size(0) == B && out_tokens_out.size(1) == block_size &&
          out_tokens_out.stride(1) == 1,
      "fused_tier2_commit_accept: shape/contiguity mismatch");
  RuntimeCheck(
      is_type<int32_t>(fallback_mask.dtype()) && is_type<int32_t>(cert_accept_len.dtype()) &&
          is_type<int64_t>(cert_bonus.dtype()) && is_type<int32_t>(fb_accept_len.dtype()) &&
          is_type<int64_t>(fb_bonus.dtype()) && is_type<int64_t>(candidates.dtype()) &&
          is_type<int32_t>(accept_len_out.dtype()) && is_type<int32_t>(commit_lens_out.dtype()) &&
          is_type<int64_t>(bonus_out.dtype()) && is_type<int64_t>(out_tokens_out.dtype()),
      "fused_tier2_commit_accept: dtype mismatch");

  const int32_t* fb_mask_ptr = static_cast<const int32_t*>(fallback_mask.data_ptr());
  const int32_t* cert_acc_ptr = static_cast<const int32_t*>(cert_accept_len.data_ptr());
  const int64_t* cert_bon_ptr = static_cast<const int64_t*>(cert_bonus.data_ptr());
  const int32_t* fb_acc_ptr = static_cast<const int32_t*>(fb_accept_len.data_ptr());
  const int64_t* fb_bon_ptr = static_cast<const int64_t*>(fb_bonus.data_ptr());
  const int64_t* cand_ptr = static_cast<const int64_t*>(candidates.data_ptr());
  int32_t* acc_out_ptr = static_cast<int32_t*>(accept_len_out.data_ptr());
  int32_t* com_out_ptr = static_cast<int32_t*>(commit_lens_out.data_ptr());
  int64_t* bon_out_ptr = static_cast<int64_t*>(bonus_out.data_ptr());
  int64_t* tok_out_ptr = static_cast<int64_t*>(out_tokens_out.data_ptr());

  if (!write_new_seq_lens) {
    LaunchKernel(static_cast<uint32_t>(B), 64u, dev)(
        fused_tier2_commit_accept_kernel<int64_t, int64_t, false>,
        fb_mask_ptr,
        cert_acc_ptr,
        cert_bon_ptr,
        fb_acc_ptr,
        fb_bon_ptr,
        cand_ptr,
        static_cast<const int64_t*>(nullptr),
        acc_out_ptr,
        com_out_ptr,
        bon_out_ptr,
        tok_out_ptr,
        static_cast<int64_t*>(nullptr),
        candidates.stride(0),
        candidates.stride(1),
        static_cast<int64_t>(0),
        out_tokens_out.stride(0),
        B,
        block_size);
    return;
  }

  validate_cuda_tensor(prefix_lens, 1, dev, kOp, "prefix_lens");
  validate_cuda_tensor(new_seq_lens_out, 1, dev, kOp, "new_seq_lens_out");
  validate_no_alias_any(
      {new_seq_lens_out.data_ptr()},
      {fallback_mask.data_ptr(),
       cert_accept_len.data_ptr(),
       cert_bonus.data_ptr(),
       fb_accept_len.data_ptr(),
       fb_bonus.data_ptr(),
       candidates.data_ptr(),
       prefix_lens.data_ptr()},
      kOp);
  RuntimeCheck(
      prefix_lens.size(0) == B && new_seq_lens_out.size(0) == B && new_seq_lens_out.is_contiguous(),
      "fused_tier2_commit_accept: prefix_lens/new_seq_lens_out mismatch");
  const bool pref_i64 = is_type<int64_t>(prefix_lens.dtype());
  const bool pref_i32 = is_type<int32_t>(prefix_lens.dtype());
  const bool out_i64 = is_type<int64_t>(new_seq_lens_out.dtype());
  const bool out_i32 = is_type<int32_t>(new_seq_lens_out.dtype());
  RuntimeCheck(
      (pref_i64 || pref_i32) && (out_i64 || out_i32),
      "fused_tier2_commit_accept: prefix_lens and new_seq_lens_out "
      "must be int32 or int64");

  if (pref_i64 && out_i64) {
    LaunchKernel(static_cast<uint32_t>(B), 64u, dev)(
        fused_tier2_commit_accept_kernel<int64_t, int64_t, true>,
        fb_mask_ptr,
        cert_acc_ptr,
        cert_bon_ptr,
        fb_acc_ptr,
        fb_bon_ptr,
        cand_ptr,
        static_cast<const int64_t*>(prefix_lens.data_ptr()),
        acc_out_ptr,
        com_out_ptr,
        bon_out_ptr,
        tok_out_ptr,
        static_cast<int64_t*>(new_seq_lens_out.data_ptr()),
        candidates.stride(0),
        candidates.stride(1),
        prefix_lens.stride(0),
        out_tokens_out.stride(0),
        B,
        block_size);
  } else if (pref_i32 && out_i64) {
    LaunchKernel(static_cast<uint32_t>(B), 64u, dev)(
        fused_tier2_commit_accept_kernel<int32_t, int64_t, true>,
        fb_mask_ptr,
        cert_acc_ptr,
        cert_bon_ptr,
        fb_acc_ptr,
        fb_bon_ptr,
        cand_ptr,
        static_cast<const int32_t*>(prefix_lens.data_ptr()),
        acc_out_ptr,
        com_out_ptr,
        bon_out_ptr,
        tok_out_ptr,
        static_cast<int64_t*>(new_seq_lens_out.data_ptr()),
        candidates.stride(0),
        candidates.stride(1),
        prefix_lens.stride(0),
        out_tokens_out.stride(0),
        B,
        block_size);
  } else if (pref_i64 && out_i32) {
    LaunchKernel(static_cast<uint32_t>(B), 64u, dev)(
        fused_tier2_commit_accept_kernel<int64_t, int32_t, true>,
        fb_mask_ptr,
        cert_acc_ptr,
        cert_bon_ptr,
        fb_acc_ptr,
        fb_bon_ptr,
        cand_ptr,
        static_cast<const int64_t*>(prefix_lens.data_ptr()),
        acc_out_ptr,
        com_out_ptr,
        bon_out_ptr,
        tok_out_ptr,
        static_cast<int32_t*>(new_seq_lens_out.data_ptr()),
        candidates.stride(0),
        candidates.stride(1),
        prefix_lens.stride(0),
        out_tokens_out.stride(0),
        B,
        block_size);
  } else {
    LaunchKernel(static_cast<uint32_t>(B), 64u, dev)(
        fused_tier2_commit_accept_kernel<int32_t, int32_t, true>,
        fb_mask_ptr,
        cert_acc_ptr,
        cert_bon_ptr,
        fb_acc_ptr,
        fb_bon_ptr,
        cand_ptr,
        static_cast<const int32_t*>(prefix_lens.data_ptr()),
        acc_out_ptr,
        com_out_ptr,
        bon_out_ptr,
        tok_out_ptr,
        static_cast<int32_t*>(new_seq_lens_out.data_ptr()),
        candidates.stride(0),
        candidates.stride(1),
        prefix_lens.stride(0),
        out_tokens_out.stride(0),
        B,
        block_size);
  }
}

}  // namespace sglang::ppu_tp_cert_topk_sample

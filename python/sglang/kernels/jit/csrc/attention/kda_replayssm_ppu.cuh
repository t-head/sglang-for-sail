// Derived producer/layout code from FlashKDA, MIT License.
// Copyright (c) 2026 MoonshotAI
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// SPDX-License-Identifier: Apache-2.0 AND MIT
// PPU KDA prototype: read-only verify records FP32 corrections, normalized
// keys and decay. Accepted-prefix recovery never recomputes the delta rule.
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cstdint>

namespace sglang {
namespace replay_ppu {

SGL_DEVICE float sum_xor(float x) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    x += __shfl_xor_sync(0xffffffffu, x, d);
  return x;
}
SGL_DEVICE float sum_down(float x) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    x += __shfl_down_sync(0xffffffffu, x, d);
  return x;
}
SGL_DEVICE float sigmoid(float x) {
#ifdef __HGGC_ARCH__
  // Same intrinsic used by the validated local FlashKDA PPU verify.
  return __ppu_sgmdf(x);
#else
  return 1.f / (1.f + __expf(-x));
#endif
}

template <typename State>
struct Verify {
  const bf16_t *q, *k, *v, *a, *b;
  const float *A, *dt;
  State* state;
  State* snapshots;
  const int32_t* indices;
  float *correction, *key, *decay;
  bf16_t* out;
  const int32_t* pending_accept;
  const int32_t* pending_track;
  const int32_t* pending_track_step;
  int32_t H, T, L, slots;
  int64_t qs, ks, vs, as, bs;
  float lower;
};

using BF16 = bf16_t;
constexpr int kD = 128;
SGL_DEVICE float half_sum_down(float x) {
  const uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int d = 8; d > 0; d >>= 1)
    x += __shfl_down_sync(mask, x, d, 16);
  return x;
}
SGL_DEVICE float half_sum_all(float x) {
  const uint32_t mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
#pragma unroll
  for (int d = 8; d > 0; d >>= 1)
    x += __shfl_xor_sync(mask, x, d, 16);
  return x;
}
SGL_DEVICE float2 bf16x2_to_float2(uint32_t raw) {
  return __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&raw));
}

SGL_DEVICE float4 load_bf16x4(BF16 const* ptr) {
  uint2 raw = *reinterpret_cast<uint2 const*>(ptr);
  float2 lo = bf16x2_to_float2(raw.x);
  float2 hi = bf16x2_to_float2(raw.y);
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

template <typename StateT>
SGL_DEVICE float4 load_state4(StateT const* ptr) {
  if constexpr (sizeof(StateT) == sizeof(float)) {
    return *reinterpret_cast<float4 const*>(ptr);
  } else {
    return load_bf16x4(reinterpret_cast<BF16 const*>(ptr));
  }
}

SGL_DEVICE float replay_sgmdf(float x) {
#ifdef __HGGC_ARCH__
  return __ppu_sgmdf(x);
#else
  return __fdividef(1.0f, 1.0f + __expf(-x));
#endif
}

template <int Rows>
SGL_DEVICE void produce_token(
    BF16 const* q,
    BF16 const* k,
    BF16 const* v,
    BF16 const* gate,
    BF16 const* beta,
    float const* dt_bias,
    float exp_A,
    float scale,
    float lower_bound,
    int64_t token,
    int head,
    int H,
    int64_t q_token_stride,
    int64_t k_token_stride,
    int64_t v_token_stride,
    int64_t gate_token_stride,
    int64_t beta_token_stride,
    int row_base,
    int warp,
    int lane,
    float* sm_q,
    float* sm_k,
    float* sm_decay,
    float* sm_beta,
    BF16* sm_v) {
  // The caller passes token as the already packed B*T token index.
  int64_t const q_base = int64_t(token) * q_token_stride + head * kD;
  int64_t const k_base = int64_t(token) * k_token_stride + head * kD;
  int64_t const v_base = int64_t(token) * v_token_stride + head * kD;
  int64_t const gate_base = int64_t(token) * gate_token_stride + head * kD;
  if (warp == 0) {
    // Run the independent Q and K reductions in the two 16-lane groups.
    // This frees a second warp for the SFU-heavy gate/decay transform.
    int const half = lane >> 4;
    int const half_lane = lane & 15;
    int const col = half_lane * 8;
    BF16 const* src = half == 0 ? q + q_base : k + k_base;
    float* dst = half == 0 ? sm_q : sm_k;
    float4 x0 = load_bf16x4(src + col);
    float4 x1 = load_bf16x4(src + col + 4);
    float sq =
        x0.x * x0.x + x0.y * x0.y + x0.z * x0.z + x0.w * x0.w + x1.x * x1.x + x1.y * x1.y + x1.z * x1.z + x1.w * x1.w;
    float inv = rsqrtf(half_sum_all(sq) + 1.0e-6f);
    inv *= half == 0 ? scale : 1.0f;
    x0.x *= inv;
    x0.y *= inv;
    x0.z *= inv;
    x0.w *= inv;
    x1.x *= inv;
    x1.y *= inv;
    x1.z *= inv;
    x1.w *= inv;
    *reinterpret_cast<float4*>(dst + col) = x0;
    *reinterpret_cast<float4*>(dst + col + 4) = x1;
  } else if (warp == 1 || warp == 2) {
    int const col = (warp - 1) * 64 + lane * 2;
    float2 a = bf16x2_to_float2(*reinterpret_cast<uint32_t const*>(gate + gate_base + col));
    float2 dt = *reinterpret_cast<float2 const*>(dt_bias + head * kD + col);
    float2 d = make_float2(
        __expf(lower_bound * replay_sgmdf(exp_A * (a.x + dt.x))),
        __expf(lower_bound * replay_sgmdf(exp_A * (a.y + dt.y))));
    *reinterpret_cast<float2*>(sm_decay + col) = d;
    if (warp == 1 && lane == 0) {
      sm_beta[0] = replay_sgmdf(float(beta[int64_t(token) * beta_token_stride + head]));
    }
  } else if (warp == 3) {
    // The scratch tail is 16-byte aligned without increasing its rounded
    // allocation, so copy eight BF16 V values per active lane.
    if (lane < Rows / 8) {
      int const row = lane * 8;
      *reinterpret_cast<uint4*>(sm_v + row) = *reinterpret_cast<uint4 const*>(v + v_base + row_base + row);
    }
  }
}

template <typename State>
SGL_DEVICE void save4(State* dst, float4 h) {
  if constexpr (sizeof(State) == 4)
    *reinterpret_cast<float4*>(dst) = h;
  else {
    const auto lo = __floats2bfloat162_rn(h.x, h.y), hi = __floats2bfloat162_rn(h.z, h.w);
    *reinterpret_cast<uint2*>(dst) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
  }
}
SGL_DEVICE void decay_update(float4& h, float4 d, float4 k, float u) {
  h.x = __fmaf_rn(k.x, u, __fmul_rn(h.x, d.x));
  h.y = __fmaf_rn(k.y, u, __fmul_rn(h.y, d.y));
  h.z = __fmaf_rn(k.z, u, __fmul_rn(h.z, d.z));
  h.w = __fmaf_rn(k.w, u, __fmul_rn(h.w, d.w));
}
SGL_DEVICE float dot4(float4 h, float4 k) {
  return h.x * k.x + h.y * k.y + h.z * k.z + h.w * k.w;
}

constexpr int kWyBStride = 136;  // 128 + 8 BF16s = 272B -> 4 mod 32 banks -> 0 bank conflicts
constexpr int kWyHStride = 72;   // 64 + 8 BF16s = 144B -> 4 mod 32 banks -> 0 bank conflicts
constexpr int kCommitMaxFold = 8;

SGL_DEVICE void fma_vec4(float4& h, float4 k, float u) {
  h.x = __fmaf_rn(k.x, u, h.x);
  h.y = __fmaf_rn(k.y, u, h.y);
  h.z = __fmaf_rn(k.z, u, h.z);
  h.w = __fmaf_rn(k.w, u, h.w);
}

SGL_DEVICE void mul_vec4(float4& h, float4 d) {
  h.x = __fmul_rn(h.x, d.x);
  h.y = __fmul_rn(h.y, d.y);
  h.z = __fmul_rn(h.z, d.z);
  h.w = __fmul_rn(h.w, d.w);
}

SGL_DEVICE void unpack_bf16x8(uint4 raw, float4& h0, float4& h1) {
  const float2 a = bf16x2_to_float2(raw.x);
  const float2 b = bf16x2_to_float2(raw.y);
  const float2 c = bf16x2_to_float2(raw.z);
  const float2 d = bf16x2_to_float2(raw.w);
  h0 = make_float4(a.x, a.y, b.x, b.y);
  h1 = make_float4(c.x, c.y, d.x, d.y);
}

SGL_DEVICE uint4 pack_bf16x8(float4 h0, float4 h1) {
  const auto a = __floats2bfloat162_rn(h0.x, h0.y);
  const auto b = __floats2bfloat162_rn(h0.z, h0.w);
  const auto c = __floats2bfloat162_rn(h1.x, h1.y);
  const auto d = __floats2bfloat162_rn(h1.z, h1.w);
  return make_uint4(
      *reinterpret_cast<const uint32_t*>(&a),
      *reinterpret_cast<const uint32_t*>(&b),
      *reinterpret_cast<const uint32_t*>(&c),
      *reinterpret_cast<const uint32_t*>(&d));
}

SGL_DEVICE uint4 ld_u4_cs(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
#else
  return *reinterpret_cast<const uint4*>(ptr);
#endif
}

SGL_DEVICE void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

SGL_DEVICE void st_f4_cs(void* ptr, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
#else
  *reinterpret_cast<float4*>(ptr) = v;
#endif
}

SGL_DEVICE void
mma_m16n8k16_bf16f32(float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

constexpr int kLazyFastMaxFold = 5;

template <bool kLazyCommit>
struct VerifyLazyPhase3Smem {};

template <>
struct VerifyLazyPhase3Smem<true> {
  alignas(16) float old_d[kD];
  // 3-term BF16 split packing for rank-<=5 Tensor Core fold:
  // p in [0..4]: k_hi[s], [5..9]: k_lo[s], [10..14]: k_hi[s], [15]: 0.
  alignas(16) BF16 old_k_pack[kD][16];
};

template <int kT, bool kSplitBF16, bool kLazyCommit>
union VerifyWySmem {
  struct {
    union {
      struct {
        alignas(16) float sm_q[kT][kD];
        alignas(16) float sm_k[kT][kD];
        alignas(16) float sm_d[kT][kD];
      } p1;
      // Compact 2*kT-row B matrices + 16-row per-warp sm_h unioned with Phase 1
      // q/k/d so total SMEM stays ~20.3 KB at kT=5 (<= 25.2 KB at kT=8) while
      // letting each warp stage all 16 rows in one pass (no a0/a2 reg array).
      struct {
        alignas(16) BF16 sm_h[4][16][kWyHStride];
        alignas(16) BF16 sm_B_hi[2 * kT][kWyBStride];
        alignas(16) BF16 sm_B_lo[kSplitBF16 ? (2 * kT) : 1][kWyBStride];
      } p3;
    } u;
    alignas(16) BF16 sm_v[kT][kD];
    alignas(16) float sm_M[kT][kT];
    alignas(16) float sm_N[kT][kT];
    alignas(16) float sm_beta[kT];
    VerifyLazyPhase3Smem<kLazyCommit> lazy3;
  } wy;
  // Used exclusively in Phase 0 for tracked crossing CTAs (~6%) or prev_n > 5
  // before Phase 1 starts (12,288 B, zero extra SMEM overhead).
  struct {
    alignas(16) float old_d_seq[kLazyCommit ? kCommitMaxFold : 1][kD];
    alignas(16) float old_k[kLazyCommit ? kCommitMaxFold : 1][kD];
    alignas(16) float old_u[kLazyCommit ? kCommitMaxFold : 1][kD];
  } track0;
};

SGL_DEVICE BF16 pack_u_split_elem(const float* sm_u_tmp, int local_row, int p_idx, int prev_n) {
  if (p_idx >= 15) return BF16(0.f);
  const int s = (p_idx < 5) ? p_idx : ((p_idx < 10) ? (p_idx - 5) : (p_idx - 10));
  if (s >= prev_n) return BF16(0.f);
  const float val = sm_u_tmp[s * 16 + local_row];
  const BF16 hi = __float2bfloat16_rn(val);
  return (p_idx < 10) ? hi : __float2bfloat16_rn(val - __bfloat162float(hi));
}

SGL_DEVICE uint32_t pack_u_split_pair(const float* sm_u_tmp, int local_row, int p0, int prev_n) {
  const auto pair = __halves2bfloat162(
      pack_u_split_elem(sm_u_tmp, local_row, p0, prev_n), pack_u_split_elem(sm_u_tmp, local_row, p0 + 1, prev_n));
  return *reinterpret_cast<const uint32_t*>(&pair);
}

// Tensor-Core rank-<=5 lazy-commit fold for one 16x8 fragment pair (a_top, a_bot):
// computes H' = H_0 * D + U @ K_eff^T via 1 mma.m16n8k16 instruction using
// 3-term split-BF16 packing (u_hi*k_hi + u_hi*k_lo + u_lo*k_hi -> ~1e-5 error),
// directly in the exact register fragment layout consumed by H' @ B.
// Uses XOR swizzle k_swiz = (g & 4) << 1 on old_k_pack for 0-way SMEM bank conflicts.
SGL_DEVICE void tc_fold_16x8_inplace(
    uint32_t& a_top,
    uint32_t& a_bot,
    const float* old_d,
    const BF16 (*old_k_pack)[16],
    uint32_t u_a0,
    uint32_t u_a1,
    uint32_t u_a2,
    uint32_t u_a3,
    int col_blk,
    int g,
    int t,
    int k_swiz) {
  const float2 d = *reinterpret_cast<const float2*>(old_d + col_blk + 2 * t);
  const float2 ht = bf16x2_to_float2(a_top);
  const float2 hb = bf16x2_to_float2(a_bot);
  float4 c = make_float4(ht.x * d.x, ht.y * d.y, hb.x * d.x, hb.y * d.y);
  const uint32_t kb0 = *reinterpret_cast<const uint32_t*>(&old_k_pack[col_blk + g][(2 * t) ^ k_swiz]);
  const uint32_t kb1 = *reinterpret_cast<const uint32_t*>(&old_k_pack[col_blk + g][(8 + 2 * t) ^ k_swiz]);
  mma_m16n8k16_bf16f32(c, u_a0, u_a1, u_a2, u_a3, kb0, kb1);
  const auto pt = __floats2bfloat162_rn(c.x, c.y);
  const auto pb = __floats2bfloat162_rn(c.z, c.w);
  a_top = *reinterpret_cast<const uint32_t*>(&pt);
  a_bot = *reinterpret_cast<const uint32_t*>(&pb);
}

// Unified WY Tensor Core GEMM for a 16x128 state tile.
// Uses a 16-row per-warp SMEM staging tile (sm_h[16][72]) with streaming
// ld/st.global.cs 16B transfers and MLP=2 kh=64 prefetch so all 16 rows
// transpose and (when kLazyCommit && need_fused_fold) fold in-place with
// only 2 warp barriers per 64-column half and zero a0/a2 register staging.
template <int kT, bool kSplitBF16, bool kLazyCommit>
SGL_DEVICE void wy_gemm_16x128_128B(
    BF16* __restrict__ H_tile,
    BF16 (&sm_h)[16][kWyHStride],
    const BF16 (&sm_B_hi)[2 * kT][kWyBStride],
    const BF16 (&sm_B_lo)[kSplitBF16 ? (2 * kT) : 1][kWyBStride],
    const float* old_d,
    const BF16 (*old_k_pack)[16],
    const float* old_u_ring,
    int row_base,
    int prev_n,
    bool need_fused_fold,
    int lane,
    float4& dk,
    float4& dq) {
  const int r_sub = lane >> 3;  // 0..3
  const int c_sub = lane & 7;   // 0..7 -> 8 * 16B = 128B full cache line per row
  const int g = lane >> 2;
  const int t = lane & 3;
  // Clamp g >= kT to row 0 so B loads are 100% branchless (columns >= kT in
  // dk/dq are never read in Phase 4); g_k + kT is always in [kT, 2*kT - 1].
  const int g_k = (g < kT) ? g : 0;
  const int k_swiz = (g & 4) << 1;

  dk = make_float4(0.f, 0.f, 0.f, 0.f);
  dq = make_float4(0.f, 0.f, 0.f, 0.f);

  uint4 t0 = ld_u4_cs(H_tile + (0 + r_sub) * kD + c_sub * 8);
  uint4 t1 = ld_u4_cs(H_tile + (4 + r_sub) * kD + c_sub * 8);
  uint4 b0 = ld_u4_cs(H_tile + (8 + r_sub) * kD + c_sub * 8);
  uint4 b1 = ld_u4_cs(H_tile + (12 + r_sub) * kD + c_sub * 8);

  uint32_t u_a0 = 0u, u_a1 = 0u, u_a2 = 0u, u_a3 = 0u;
  if constexpr (kLazyCommit) {
    if (need_fused_fold) {
      float* sm_u_tmp = reinterpret_cast<float*>(&sm_h[0][0]);
      if (lane < prev_n * 4) {
        const int step = lane >> 2;
        const int c4 = (lane & 3) * 4;
        *reinterpret_cast<float4*>(sm_u_tmp + step * 16 + c4) =
            *reinterpret_cast<const float4*>(old_u_ring + int64_t(step) * kD + row_base + c4);
      }
      __syncwarp();
      u_a0 = pack_u_split_pair(sm_u_tmp, g, 2 * t, prev_n);
      u_a1 = pack_u_split_pair(sm_u_tmp, g + 8, 2 * t, prev_n);
      u_a2 = pack_u_split_pair(sm_u_tmp, g, 8 + 2 * t, prev_n);
      u_a3 = pack_u_split_pair(sm_u_tmp, g + 8, 8 + 2 * t, prev_n);
      __syncwarp();
    }
  }

#pragma unroll
  for (int kh = 0; kh < kD; kh += 64) {
    const int col = kh + c_sub * 8;
    *reinterpret_cast<uint4*>(&sm_h[0 + r_sub][c_sub * 8]) = t0;
    *reinterpret_cast<uint4*>(&sm_h[4 + r_sub][c_sub * 8]) = t1;
    *reinterpret_cast<uint4*>(&sm_h[8 + r_sub][c_sub * 8]) = b0;
    *reinterpret_cast<uint4*>(&sm_h[12 + r_sub][c_sub * 8]) = b1;
    if (kh == 0) {
      t0 = ld_u4_cs(H_tile + (0 + r_sub) * kD + 64 + c_sub * 8);
      t1 = ld_u4_cs(H_tile + (4 + r_sub) * kD + 64 + c_sub * 8);
      b0 = ld_u4_cs(H_tile + (8 + r_sub) * kD + 64 + c_sub * 8);
      b1 = ld_u4_cs(H_tile + (12 + r_sub) * kD + 64 + c_sub * 8);
    }
    __syncwarp();
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int ko = ks * 16;
      const int bko = kh + ko;
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 2 * t]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 2 * t]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_h[g][ko + 8 + 2 * t]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_h[g + 8][ko + 8 + 2 * t]);
      if constexpr (kLazyCommit) {
        if (need_fused_fold) {
          tc_fold_16x8_inplace(a0, a1, old_d, old_k_pack, u_a0, u_a1, u_a2, u_a3, bko, g, t, k_swiz);
          tc_fold_16x8_inplace(a2, a3, old_d, old_k_pack, u_a0, u_a1, u_a2, u_a3, bko + 8, g, t, k_swiz);
          *reinterpret_cast<uint32_t*>(&sm_h[g][ko + 2 * t]) = a0;
          *reinterpret_cast<uint32_t*>(&sm_h[g + 8][ko + 2 * t]) = a1;
          *reinterpret_cast<uint32_t*>(&sm_h[g][ko + 8 + 2 * t]) = a2;
          *reinterpret_cast<uint32_t*>(&sm_h[g + 8][ko + 8 + 2 * t]) = a3;
        }
      }
      const uint32_t bk0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 2 * t]);
      const uint32_t bk1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k][bko + 8 + 2 * t]);
      mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0, bk1);
      const uint32_t bq0 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 2 * t]);
      const uint32_t bq1 = *reinterpret_cast<const uint32_t*>(&sm_B_hi[g_k + kT][bko + 8 + 2 * t]);
      mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0, bq1);
      if constexpr (kSplitBF16) {
        const uint32_t bk0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 2 * t]);
        const uint32_t bk1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dk, a0, a1, a2, a3, bk0l, bk1l);
        const uint32_t bq0l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 2 * t]);
        const uint32_t bq1l = *reinterpret_cast<const uint32_t*>(&sm_B_lo[g_k + kT][bko + 8 + 2 * t]);
        mma_m16n8k16_bf16f32(dq, a0, a1, a2, a3, bq0l, bq1l);
      }
    }
    if constexpr (kLazyCommit) {
      if (need_fused_fold) {
        __syncwarp();
        st_u4_cs(H_tile + (0 + r_sub) * kD + col, *reinterpret_cast<const uint4*>(&sm_h[0 + r_sub][c_sub * 8]));
        st_u4_cs(H_tile + (4 + r_sub) * kD + col, *reinterpret_cast<const uint4*>(&sm_h[4 + r_sub][c_sub * 8]));
        st_u4_cs(H_tile + (8 + r_sub) * kD + col, *reinterpret_cast<const uint4*>(&sm_h[8 + r_sub][c_sub * 8]));
        st_u4_cs(H_tile + (12 + r_sub) * kD + col, *reinterpret_cast<const uint4*>(&sm_h[12 + r_sub][c_sub * 8]));
      }
    }
    if (kh == 0) __syncwarp();
  }
}

// Rare (~6%) tracked radix-crossing or long-ring (prev_n > 5) pre-commit in
// Phase 0 before Phase 1. Uses 2-row MLP=2 prefetch so tracked CTAs do not
// straggle at the wave tail, while keeping track_mat in global address space
// (avoiding generic-pointer private-memory overhead).
SGL_DEVICE void lazy_commit_phase0_tracked_bf16(
    BF16* H_base,
    BF16* state_root,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    const float* __restrict__ correction,
    int64_t ring_base,
    int head,
    int H,
    int prev_n,
    bool do_track,
    int prev_track,
    int prev_track_step,
    int tid,
    float (&old_d_seq)[kCommitMaxFold][kD],
    float (&old_k)[kCommitMaxFold][kD],
    float (&old_u)[kCommitMaxFold][kD]) {
  const int col = (tid & 15) * 8;
  const int row_lane = tid >> 4;
#pragma unroll 1
  for (int s = 0; s < prev_n; ++s) {
    const int64_t off = ring_base + int64_t(s) * kD + tid;
    old_d_seq[s][tid] = decay[off];
    old_k[s][tid] = key[off];
    old_u[s][tid] = correction[off];
  }
  __syncthreads();
  const int safe_track = do_track ? prev_track : 0;
  BF16* track_mat = state_root + (int64_t(safe_track) * H + head) * kD * kD;
  uint4 rawA = *reinterpret_cast<const uint4*>(H_base + row_lane * kD + col);
  uint4 rawB = *reinterpret_cast<const uint4*>(H_base + (8 + row_lane) * kD + col);
#pragma unroll 1
  for (int row_base = 0; row_base < kD; row_base += 16) {
    const int rA = row_base + row_lane;
    const int rB = row_base + 8 + row_lane;
    uint4 nextA, nextB;
    if (row_base + 16 < kD) {
      nextA = *reinterpret_cast<const uint4*>(H_base + (rA + 16) * kD + col);
      nextB = *reinterpret_cast<const uint4*>(H_base + (rB + 16) * kD + col);
    }
    float4 hA0, hA1, hB0, hB1;
    unpack_bf16x8(rawA, hA0, hA1);
    unpack_bf16x8(rawB, hB0, hB1);
    for (int s = 0; s < prev_n; ++s) {
      const float uA = old_u[s][rA];
      const float uB = old_u[s][rB];
      const float4 d0 = *reinterpret_cast<const float4*>(old_d_seq[s] + col);
      const float4 k0 = *reinterpret_cast<const float4*>(old_k[s] + col);
      decay_update(hA0, d0, k0, uA);
      decay_update(hB0, d0, k0, uB);
      const float4 d1 = *reinterpret_cast<const float4*>(old_d_seq[s] + col + 4);
      const float4 k1 = *reinterpret_cast<const float4*>(old_k[s] + col + 4);
      decay_update(hA1, d1, k1, uA);
      decay_update(hB1, d1, k1, uB);
      if (do_track && s == prev_track_step) {
        st_u4_cs(track_mat + rA * kD + col, pack_bf16x8(hA0, hA1));
        st_u4_cs(track_mat + rB * kD + col, pack_bf16x8(hB0, hB1));
      }
    }
    *reinterpret_cast<uint4*>(H_base + rA * kD + col) = pack_bf16x8(hA0, hA1);
    *reinterpret_cast<uint4*>(H_base + rB * kD + col) = pack_bf16x8(hB0, hB1);
    if (row_base + 16 < kD) {
      rawA = nextA;
      rawB = nextB;
    }
  }
  __syncthreads();
}

// WY-chunk Tensor Core KDA verify for BF16 persistent state (1 <= kT <= 8).
// Algebraically folds the kT-step channel-wise-decay delta rule into a single
// H_0 @ [P_t * k_t, P_t * q_t] Tensor Core GEMM (m16n8k16, FP32 accumulate;
// optional 2x BF16 residual split matches FP32 SIMT to ~5e-7) plus a tiny kT x kT
// lower-triangular solve in warp registers with coalesced float4/uint4 writes.
// When kLazyCommit is true, pending accepted updates from the previous step are
// folded in registers directly inside Phase 3's single H_0 read (~20.3 KB SMEM
// at kT=5, <= 24.5 KB at kT=8 via 16-row sm_h + compact 2*kT B rows), eliminating
// the standalone commit kernel and saving a full HBM read pass of the state tensor.
template <int kT, bool kSplitBF16, bool kLazyCommit>
__global__ __launch_bounds__(128) void verify_tc_wy_kernel(Verify<BF16> p) {
  const int bh = blockIdx.x;
  const int batch = bh / p.H;
  const int head = bh % p.H;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int slot = p.indices[batch];
  if (slot < 0 || slot >= p.slots) {
    for (int idx = tid; idx < kT * kD; idx += 128) {
      const int step = idx >> 7;
      const int r = idx & 127;
      p.out[((int64_t(batch) * kT + step) * p.H + head) * kD + r] = BF16(0.f);
    }
    return;
  }

  __shared__ VerifyWySmem<kT, kSplitBF16, kLazyCommit> sm;
  const int64_t ring_base = (int64_t(slot) * p.H + head) * p.L * kD;
  BF16* H_base = p.state + (int64_t(slot) * p.H + head) * kD * kD;

  // Phase 0 + Phase 1 (fused 1-pass half-warp overlap):
  // - Rare (~6%) tracked crossing or prev_n > 5 runs Phase 0 first (uses sm.track0).
  // - Common (~94%) folded CTA overlaps Phase 0 old_decay/old_key loads with
  //   Phase 1 q/k/v/a/dt/b loads across 8 half-warps (1 pass for all kT <= 8),
  //   merging Phase 0 and Phase 1 into a single CTA barrier.
  int prev_n = 0;
  bool need_fused_fold = false;
  if constexpr (kLazyCommit) {
    prev_n = p.pending_accept[slot];
    if (prev_n > 0) {
      if (prev_n > p.L) prev_n = p.L;
      if (prev_n > kCommitMaxFold) prev_n = kCommitMaxFold;
      const int prev_track = p.pending_track[slot];
      const int prev_track_step = p.pending_track_step[slot];
      const bool tracked =
          (prev_track >= 0 && prev_track < p.slots && prev_track_step >= 0 && prev_track_step < prev_n);
      if (tracked || prev_n > kLazyFastMaxFold) {
        lazy_commit_phase0_tracked_bf16(
            H_base,
            p.state,
            p.key,
            p.decay,
            p.correction,
            ring_base,
            head,
            p.H,
            prev_n,
            tracked,
            prev_track,
            prev_track_step,
            tid,
            sm.track0.old_d_seq,
            sm.track0.old_k,
            sm.track0.old_u);
      } else {
        need_fused_fold = true;
      }
    }
  }

  const int hw = tid >> 4;  // 0..7 half-warp id (covers all kT <= 8 in 1 pass)
  const int hl = tid & 15;  // 0..15 lane within half-warp
  const int col8 = hl * 8;  // 0, 8, ..., 120
  const float exp_A = __expf(p.A[head]);

  // Issue Phase 0 old ring loads and Phase 1 activation loads in the same flight.
  float od0 = 1.f, od1 = 1.f, od2 = 1.f, od3 = 1.f, od4 = 1.f;
  float ok0 = 0.f, ok1 = 0.f, ok2 = 0.f, ok3 = 0.f, ok4 = 0.f;
  if constexpr (kLazyCommit) {
    if (need_fused_fold) {
      const int64_t r0 = ring_base + tid;
      if (prev_n > 0) {
        od0 = p.decay[r0];
        ok0 = p.key[r0];
      }
      if (prev_n > 1) {
        od1 = p.decay[r0 + kD];
        ok1 = p.key[r0 + kD];
      }
      if (prev_n > 2) {
        od2 = p.decay[r0 + 2 * kD];
        ok2 = p.key[r0 + 2 * kD];
      }
      if (prev_n > 3) {
        od3 = p.decay[r0 + 3 * kD];
        ok3 = p.key[r0 + 3 * kD];
      }
      if (prev_n > 4) {
        od4 = p.decay[r0 + 4 * kD];
        ok4 = p.key[r0 + 4 * kD];
      }
    }
  }

  // Note: host validates q/k/a for 8B alignment (stride(1) % 4 == 0) and v/dt for 16B alignment.
  uint2 q_lo{}, q_hi{}, k_lo{}, k_hi{}, a_lo{}, a_hi{};
  uint4 v_raw{};
  float4 dt0{}, dt1{};
  float b_val = 0.f;
  if (hw < kT) {
    const int64_t token = int64_t(batch) * kT + hw;
    const BF16* q_ptr = p.q + token * p.qs + head * kD + col8;
    const BF16* k_ptr = p.k + token * p.ks + head * kD + col8;
    const BF16* a_ptr = p.a + token * p.as + head * kD + col8;
    q_lo = *reinterpret_cast<const uint2*>(q_ptr);
    q_hi = *reinterpret_cast<const uint2*>(q_ptr + 4);
    k_lo = *reinterpret_cast<const uint2*>(k_ptr);
    k_hi = *reinterpret_cast<const uint2*>(k_ptr + 4);
    a_lo = *reinterpret_cast<const uint2*>(a_ptr);
    a_hi = *reinterpret_cast<const uint2*>(a_ptr + 4);
    v_raw = *reinterpret_cast<const uint4*>(p.v + token * p.vs + head * kD + col8);
    dt0 = *reinterpret_cast<const float4*>(p.dt + head * kD + col8);
    dt1 = *reinterpret_cast<const float4*>(p.dt + head * kD + col8 + 4);
    if (hl == 0) {
      b_val = float(p.b[token * p.bs + head]);
    }
  }

  // Pack Phase 0 into sm.wy.lazy3 (disjoint from sm.wy.u.p1) via 2 coalesced 16B stores.
  if constexpr (kLazyCommit) {
    if (need_fused_fold) {
      float prod = 1.0f;
      const float e4 = ok4 * prod;
      prod *= od4;
      const float e3 = ok3 * prod;
      prod *= od3;
      const float e2 = ok2 * prod;
      prod *= od2;
      const float e1 = ok1 * prod;
      prod *= od1;
      const float e0 = ok0 * prod;
      prod *= od0;
      sm.wy.lazy3.old_d[tid] = prod;
      const BF16 h0 = __float2bfloat16_rn(e0), l0 = __float2bfloat16_rn(e0 - __bfloat162float(h0));
      const BF16 h1 = __float2bfloat16_rn(e1), l1 = __float2bfloat16_rn(e1 - __bfloat162float(h1));
      const BF16 h2 = __float2bfloat16_rn(e2), l2 = __float2bfloat16_rn(e2 - __bfloat162float(h2));
      const BF16 h3 = __float2bfloat16_rn(e3), l3 = __float2bfloat16_rn(e3 - __bfloat162float(h3));
      const BF16 h4 = __float2bfloat16_rn(e4), l4 = __float2bfloat16_rn(e4 - __bfloat162float(h4));
      auto pk2 = [](BF16 x, BF16 y) -> uint32_t {
        const auto p2 = __halves2bfloat162(x, y);
        return *reinterpret_cast<const uint32_t*>(&p2);
      };
      const uint4 u_lo = make_uint4(pk2(h0, h1), pk2(h2, h3), pk2(h4, l0), pk2(l1, l2));
      const uint4 u_hi = make_uint4(pk2(l3, l4), pk2(h0, h1), pk2(h2, h3), pk2(h4, BF16(0.f)));
      const int swiz_u4 = (tid & 4) >> 2;
      uint4* dst_u4 = reinterpret_cast<uint4*>(&sm.wy.lazy3.old_k_pack[tid][0]);
      dst_u4[swiz_u4] = u_lo;
      dst_u4[1 ^ swiz_u4] = u_hi;
    }
  }

  // Complete Phase 1 into sm.wy.u.p1 + sm_v + sm_beta in 1 half-warp pass.
  if (hw < kT) {
    float4 q0, q1, k0, k1, a0, a1;
    unpack_bf16x8(make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y), q0, q1);
    unpack_bf16x8(make_uint4(k_lo.x, k_lo.y, k_hi.x, k_hi.y), k0, k1);
    unpack_bf16x8(make_uint4(a_lo.x, a_lo.y, a_hi.x, a_hi.y), a0, a1);
    const float inv_q = rsqrtf(half_sum_all(dot4(q0, q0) + dot4(q1, q1)) + 1.0e-6f) * 0.08838834764831844f;
    const float inv_k = rsqrtf(half_sum_all(dot4(k0, k0) + dot4(k1, k1)) + 1.0e-6f);
    const float4 qn0 = make_float4(q0.x * inv_q, q0.y * inv_q, q0.z * inv_q, q0.w * inv_q);
    const float4 qn1 = make_float4(q1.x * inv_q, q1.y * inv_q, q1.z * inv_q, q1.w * inv_q);
    const float4 kn0 = make_float4(k0.x * inv_k, k0.y * inv_k, k0.z * inv_k, k0.w * inv_k);
    const float4 kn1 = make_float4(k1.x * inv_k, k1.y * inv_k, k1.z * inv_k, k1.w * inv_k);
    const float4 dn0 = make_float4(
        __expf(p.lower * sigmoid(exp_A * (a0.x + dt0.x))),
        __expf(p.lower * sigmoid(exp_A * (a0.y + dt0.y))),
        __expf(p.lower * sigmoid(exp_A * (a0.z + dt0.z))),
        __expf(p.lower * sigmoid(exp_A * (a0.w + dt0.w))));
    const float4 dn1 = make_float4(
        __expf(p.lower * sigmoid(exp_A * (a1.x + dt1.x))),
        __expf(p.lower * sigmoid(exp_A * (a1.y + dt1.y))),
        __expf(p.lower * sigmoid(exp_A * (a1.z + dt1.z))),
        __expf(p.lower * sigmoid(exp_A * (a1.w + dt1.w))));
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_q[hw][col8]) = qn0;
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_q[hw][col8 + 4]) = qn1;
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_k[hw][col8]) = kn0;
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_k[hw][col8 + 4]) = kn1;
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_d[hw][col8]) = dn0;
    *reinterpret_cast<float4*>(&sm.wy.u.p1.sm_d[hw][col8 + 4]) = dn1;
    *reinterpret_cast<uint4*>(&sm.wy.sm_v[hw][col8]) = v_raw;
    if (hl == 0) {
      sm.wy.sm_beta[hw] = sigmoid(b_val);
    }
    if constexpr (!kLazyCommit) {
      st_f4_cs(p.key + ring_base + int64_t(hw) * kD + col8, kn0);
      st_f4_cs(p.key + ring_base + int64_t(hw) * kD + col8 + 4, kn1);
      st_f4_cs(p.decay + ring_base + int64_t(hw) * kD + col8, dn0);
      st_f4_cs(p.decay + ring_base + int64_t(hw) * kD + col8 + 4, dn1);
    }
  }
  __syncthreads();

  // For lazy commit, write new ring key/decay AFTER the single barrier once all
  // Phase 0 old ring reads have completed.
  if constexpr (kLazyCommit) {
    if (hw < kT) {
      st_f4_cs(
          p.key + ring_base + int64_t(hw) * kD + col8, *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[hw][col8]));
      st_f4_cs(
          p.key + ring_base + int64_t(hw) * kD + col8 + 4,
          *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[hw][col8 + 4]));
      st_f4_cs(
          p.decay + ring_base + int64_t(hw) * kD + col8, *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[hw][col8]));
      st_f4_cs(
          p.decay + ring_base + int64_t(hw) * kD + col8 + 4,
          *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[hw][col8 + 4]));
    }
  }

  // Phase 2b: Balanced 16-lane half-warp relative products M[t][s] (s<t) and N[t][s] (s<=t).
  {
    int s_idx = hw;
    int t_start = hw + 1;
    int t_end = kT - 1;
    bool do_diag = true;
    bool active = (hw < kT);
    if constexpr (kT == 5) {
      static constexpr int8_t kS[8] = {0, 1, 2, 3, 4, 0, 1, 0};
      static constexpr int8_t kT0[8] = {1, 2, 3, 4, 5, 3, 3, 5};
      static constexpr int8_t kT1[8] = {2, 2, 4, 4, 4, 4, 4, 4};
      s_idx = kS[hw];
      t_start = kT0[hw];
      t_end = kT1[hw];
      do_diag = (hw < 5);
      active = (hw < 7);
    }
    if (active) {
      float4 ks0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[s_idx][col8]);
      float4 ks1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[s_idx][col8 + 4]);
      if (do_diag) {
        const float4 qs0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_q[s_idx][col8]);
        const float4 qs1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_q[s_idx][col8 + 4]);
        const float n_ss = half_sum_all(dot4(ks0, qs0) + dot4(ks1, qs1));
        if (hl == 0) sm.wy.sm_N[s_idx][s_idx] = n_ss;
      } else {
        for (int r = s_idx + 1; r < t_start; ++r) {
          const float4 dr0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[r][col8]);
          const float4 dr1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[r][col8 + 4]);
          mul_vec4(ks0, dr0);
          mul_vec4(ks1, dr1);
        }
      }
      for (int step = t_start; step <= t_end; ++step) {
        const float4 ds0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[step][col8]);
        const float4 ds1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_d[step][col8 + 4]);
        mul_vec4(ks0, ds0);
        mul_vec4(ks1, ds1);
        const float4 kt0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[step][col8]);
        const float4 kt1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_k[step][col8 + 4]);
        const float4 qt0 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_q[step][col8]);
        const float4 qt1 = *reinterpret_cast<const float4*>(&sm.wy.u.p1.sm_q[step][col8 + 4]);
        const float m_ts = half_sum_all(dot4(ks0, kt0) + dot4(ks1, kt1));
        const float n_ts = half_sum_all(dot4(ks0, qt0) + dot4(ks1, qt1));
        if (hl == 0) {
          sm.wy.sm_M[step][s_idx] = m_ts;
          sm.wy.sm_N[step][s_idx] = n_ts;
        }
      }
    }
  }
  // Phase 2a: 2x-packed BF16x2 B = [P_t*k_t, P_t*q_t] (tid < 64 -> k, tid >= 64 -> q)
  // using float2 loads and uint32_t SMEM stores (zero 16-bit SMEM stores).
  {
    const bool is_q = (tid >= 64);
    const int j2 = (tid & 63) * 2;
    const int row_off = is_q ? kT : 0;
    float2 P = make_float2(1.0f, 1.0f);
    uint32_t hi_r[kT];
    uint32_t lo_r[kSplitBF16 ? kT : 1];
#pragma unroll
    for (int step = 0; step < kT; ++step) {
      const float2 d2 = *reinterpret_cast<const float2*>(&sm.wy.u.p1.sm_d[step][j2]);
      P.x *= d2.x;
      P.y *= d2.y;
      const float2 x2 =
          *reinterpret_cast<const float2*>(is_q ? &sm.wy.u.p1.sm_q[step][j2] : &sm.wy.u.p1.sm_k[step][j2]);
      const float vx = x2.x * P.x;
      const float vy = x2.y * P.y;
      const BF16 hx = __float2bfloat16_rn(vx);
      const BF16 hy = __float2bfloat16_rn(vy);
      const auto ph = __halves2bfloat162(hx, hy);
      hi_r[step] = *reinterpret_cast<const uint32_t*>(&ph);
      if constexpr (kSplitBF16) {
        const auto pl = __halves2bfloat162(
            __float2bfloat16_rn(vx - __bfloat162float(hx)), __float2bfloat16_rn(vy - __bfloat162float(hy)));
        lo_r[step] = *reinterpret_cast<const uint32_t*>(&pl);
      }
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < kT; ++step) {
      *reinterpret_cast<uint32_t*>(&sm.wy.u.p3.sm_B_hi[row_off + step][j2]) = hi_r[step];
      if constexpr (kSplitBF16) {
        *reinterpret_cast<uint32_t*>(&sm.wy.u.p3.sm_B_lo[row_off + step][j2]) = lo_r[step];
      }
    }
  }
  __syncthreads();

  // Phase 3 & 4: Two sequential 16x128 tiles per warp (32 rows/warp -> all 128 rows).
  const int g = lane >> 2;
  const int t = lane & 3;
  constexpr int kSrcCount = (kT + 1) / 2;
  const float* old_u_ring = p.correction + ring_base;
  const float* old_d_ptr = nullptr;
  const BF16(*old_k_pack_ptr)[16] = nullptr;
  if constexpr (kLazyCommit) {
    old_d_ptr = sm.wy.lazy3.old_d;
    old_k_pack_ptr = sm.wy.lazy3.old_k_pack;
  }
  for (int tile = 0; tile < 2; ++tile) {
    const int row_base = warp * 32 + tile * 16;
    float4 dk, dq;
    wy_gemm_16x128_128B<kT, kSplitBF16, kLazyCommit>(
        H_base + row_base * kD,
        sm.wy.u.p3.sm_h[warp],
        sm.wy.u.p3.sm_B_hi,
        sm.wy.u.p3.sm_B_lo,
        old_d_ptr,
        old_k_pack_ptr,
        old_u_ring,
        row_base,
        prev_n,
        need_fused_fold,
        lane,
        dk,
        dq);

    float yk[kSrcCount * 2];
    float yq[kSrcCount * 2];
    const int grp_base = g * 4;
#pragma unroll
    for (int src = 0; src < kSrcCount; ++src) {
      const int sl = grp_base + src;
      const float k0_r0 = __shfl_sync(0xffffffffu, dk.x, sl);
      const float k1_r0 = __shfl_sync(0xffffffffu, dk.y, sl);
      const float k0_r1 = __shfl_sync(0xffffffffu, dk.z, sl);
      const float k1_r1 = __shfl_sync(0xffffffffu, dk.w, sl);
      const float q0_r0 = __shfl_sync(0xffffffffu, dq.x, sl);
      const float q1_r0 = __shfl_sync(0xffffffffu, dq.y, sl);
      const float q0_r1 = __shfl_sync(0xffffffffu, dq.z, sl);
      const float q1_r1 = __shfl_sync(0xffffffffu, dq.w, sl);
      yk[2 * src] = (t == 0) ? k0_r0 : k0_r1;
      yk[2 * src + 1] = (t == 0) ? k1_r0 : k1_r1;
      yq[2 * src] = (t == 0) ? q0_r0 : q0_r1;
      yq[2 * src + 1] = (t == 0) ? q1_r0 : q1_r1;
    }

    // Reuse warp's sm_h (2,304 B >= kT * 96 B for kT <= 8) for coalesced float4/uint4 stores.
    float* sm_u = reinterpret_cast<float*>(&sm.wy.u.p3.sm_h[warp][0][0]);
    BF16* sm_o = reinterpret_cast<BF16*>(sm_u + kT * 16);
    __syncwarp();
    if (t < 2) {
      const int local_r = g + t * 8;
      const int row = row_base + local_r;
      float u[kT];
#pragma unroll
      for (int step = 0; step < kT; ++step) {
        float hk = yk[step];
#pragma unroll
        for (int s = 0; s < step; ++s) {
          hk = __fmaf_rn(u[s], sm.wy.sm_M[step][s], hk);
        }
        const float v_val = float(sm.wy.sm_v[step][row]);
        const float u_val = (v_val - hk) * sm.wy.sm_beta[step];
        u[step] = u_val;
        sm_u[step * 16 + local_r] = u_val;
        float hq = yq[step];
#pragma unroll
        for (int s = 0; s <= step; ++s) {
          hq = __fmaf_rn(u[s], sm.wy.sm_N[step][s], hq);
        }
        sm_o[step * 16 + local_r] = BF16(hq);
      }
    }
    __syncwarp();
    if (lane < kT * 4) {
      const int step = lane >> 2;
      const int c4 = (lane & 3) * 4;
      st_f4_cs(
          p.correction + ring_base + int64_t(step) * kD + row_base + c4,
          *reinterpret_cast<const float4*>(sm_u + step * 16 + c4));
    }
    if (lane < kT * 2) {
      const int step = lane >> 1;
      const int c8 = (lane & 1) * 8;
      *reinterpret_cast<uint4*>(p.out + ((int64_t(batch) * kT + step) * p.H + head) * kD + row_base + c8) =
          *reinterpret_cast<const uint4*>(sm_o + step * 16 + c8);
    }
    if (tile == 0) __syncwarp();
  }
}

template <typename State>
__global__ void verify_kernel(Verify<State> p) {
  constexpr int Rows = 16;
  const int row_base = blockIdx.x * Rows, head = blockIdx.y, batch = blockIdx.z;
  const int lane = threadIdx.x, warp = threadIdx.y, half = lane >> 4, hl = lane & 15, col = hl * 8;
  const int slot = p.indices[batch];
  if (slot < 0 || slot >= p.slots) {
    for (int t = 0; t < p.T; ++t)
      if (warp == 0 && lane < Rows)
        p.out[((int64_t(batch) * p.T + t) * p.H + head) * 128 + row_base + lane] = BF16(0.f);
    return;
  }
  __shared__ float sq[128], sk[128], sd[128], sb[4];
  __shared__ BF16 sv[Rows];
  float4 h0[2], h1[2];
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    const int row = row_base + warp * 2 + half + g * 8;
    const State* src = p.state + (int64_t(slot) * p.H + head) * 128 * 128 + row * 128 + col;
    h0[g] = load_state4(src);
    h1[g] = load_state4(src + 4);
  }
  const float exp_A = __shfl_sync(0xffffffffu, lane == 0 ? __expf(p.A[head]) : 0.f, 0);
  for (int t = 0; t < p.T; ++t) {
    const int64_t ring = ((int64_t(slot) * p.H + head) * p.L + t) * 128;
    produce_token<Rows>(
        p.q,
        p.k,
        p.v,
        p.a,
        p.b,
        p.dt,
        exp_A,
        0.08838834764831844f,
        p.lower,
        int64_t(batch) * p.T + t,
        head,
        p.H,
        p.qs,
        p.ks,
        p.vs,
        p.as,
        p.bs,
        row_base,
        warp,
        lane,
        sq,
        sk,
        sd,
        sb,
        sv);
    __syncthreads();
    if (blockIdx.x == 0 && warp == 3) {
      *reinterpret_cast<float4*>(p.key + ring + lane * 4) = *reinterpret_cast<const float4*>(sk + lane * 4);
      *reinterpret_cast<float4*>(p.decay + ring + lane * 4) = *reinterpret_cast<const float4*>(sd + lane * 4);
    }
    const float4 q0 = *reinterpret_cast<const float4*>(sq + col), q1 = *reinterpret_cast<const float4*>(sq + col + 4);
    const float4 k0 = *reinterpret_cast<const float4*>(sk + col), k1 = *reinterpret_cast<const float4*>(sk + col + 4);
    const float4 d0 = *reinterpret_cast<const float4*>(sd + col), d1 = *reinterpret_cast<const float4*>(sd + col + 4);
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const int row = warp * 2 + half + g * 8;
      float4& x0 = h0[g];
      float4& x1 = h1[g];
      x0.x = __fmul_rn(x0.x, d0.x);
      x0.y = __fmul_rn(x0.y, d0.y);
      x0.z = __fmul_rn(x0.z, d0.z);
      x0.w = __fmul_rn(x0.w, d0.w);
      x1.x = __fmul_rn(x1.x, d1.x);
      x1.y = __fmul_rn(x1.y, d1.y);
      x1.z = __fmul_rn(x1.z, d1.z);
      x1.w = __fmul_rn(x1.w, d1.w);
      float hk = half_sum_down(dot4(x0, k0) + dot4(x1, k1));
      hk = __shfl_sync(0xffffffffu, hk, half * 16);
      const float u = (float(sv[row]) - hk) * sb[0];
      if (hl == 0) p.correction[ring + row_base + row] = u;
      x0.x = __fmaf_rn(k0.x, u, x0.x);
      x0.y = __fmaf_rn(k0.y, u, x0.y);
      x0.z = __fmaf_rn(k0.z, u, x0.z);
      x0.w = __fmaf_rn(k0.w, u, x0.w);
      x1.x = __fmaf_rn(k1.x, u, x1.x);
      x1.y = __fmaf_rn(k1.y, u, x1.y);
      x1.z = __fmaf_rn(k1.z, u, x1.z);
      x1.w = __fmaf_rn(k1.w, u, x1.w);
      const float hq = half_sum_down(dot4(x0, q0) + dot4(x1, q1));
      if (hl == 0) p.out[((int64_t(batch) * p.T + t) * p.H + head) * 128 + row_base + row] = BF16(hq);
      if (p.snapshots) {
        State* dst = p.snapshots + ((int64_t(batch) * p.T + t) * p.H + head) * 128 * 128 + (row_base + row) * 128 + col;
        save4(dst, x0);
        save4(dst + 4, x1);
      }
    }
    __syncthreads();
  }
}
template <typename State, bool kAlign16>
SGL_DEVICE void load_state8(const State* __restrict__ ptr, float4& h0, float4& h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    h0 = *reinterpret_cast<const float4*>(ptr);
    h1 = *reinterpret_cast<const float4*>(ptr + 4);
  } else if constexpr (kAlign16) {
    const uint4 raw = *reinterpret_cast<const uint4*>(ptr);
    const float2 a = bf16x2_to_float2(raw.x);
    const float2 b = bf16x2_to_float2(raw.y);
    const float2 c = bf16x2_to_float2(raw.z);
    const float2 d = bf16x2_to_float2(raw.w);
    h0 = make_float4(a.x, a.y, b.x, b.y);
    h1 = make_float4(c.x, c.y, d.x, d.y);
  } else {
    h0 = load_bf16x4(reinterpret_cast<const BF16*>(ptr));
    h1 = load_bf16x4(reinterpret_cast<const BF16*>(ptr + 4));
  }
}

template <typename State, bool kAlign16>
SGL_DEVICE void save_state8(State* __restrict__ dst, float4 h0, float4 h1) {
  if constexpr (sizeof(State) == sizeof(float)) {
    *reinterpret_cast<float4*>(dst) = h0;
    *reinterpret_cast<float4*>(dst + 4) = h1;
  } else if constexpr (kAlign16) {
    const auto a = __floats2bfloat162_rn(h0.x, h0.y);
    const auto b = __floats2bfloat162_rn(h0.z, h0.w);
    const auto c = __floats2bfloat162_rn(h1.x, h1.y);
    const auto d = __floats2bfloat162_rn(h1.z, h1.w);
    *reinterpret_cast<uint4*>(dst) = make_uint4(
        *reinterpret_cast<const uint32_t*>(&a),
        *reinterpret_cast<const uint32_t*>(&b),
        *reinterpret_cast<const uint32_t*>(&c),
        *reinterpret_cast<const uint32_t*>(&d));
  } else {
    save4(dst, h0);
    save4(dst + 4, h1);
  }
}

template <typename State, bool kAlign16>
struct RawState8 {
  float4 h0;
  float4 h1;
};

template <>
struct RawState8<BF16, true> {
  uint4 raw;
};

template <typename State, bool kAlign16>
SGL_DEVICE RawState8<State, kAlign16> prefetch_state8(const State* __restrict__ ptr) {
  RawState8<State, kAlign16> out;
  if constexpr (sizeof(State) == sizeof(BF16) && kAlign16) {
    out.raw = *reinterpret_cast<const uint4*>(ptr);
  } else {
    load_state8<State, kAlign16>(ptr, out.h0, out.h1);
  }
  return out;
}

template <typename State, bool kAlign16>
SGL_DEVICE void unpack_state8(const RawState8<State, kAlign16>& in, float4& h0, float4& h1) {
  if constexpr (sizeof(State) == sizeof(BF16) && kAlign16) {
    unpack_bf16x8(in.raw, h0, h1);
  } else {
    h0 = in.h0;
    h1 = in.h1;
  }
}

template <bool kTrack>
struct CommitSmem {
  alignas(16) float sm_d[128];
  alignas(16) float sm_k[kCommitMaxFold][128];
  alignas(16) float sm_u[kCommitMaxFold][64];
};

template <>
struct CommitSmem<true> {
  alignas(16) float sm_d_seq[kCommitMaxFold][128];
  alignas(16) float sm_k[kCommitMaxFold][128];
  alignas(16) float sm_u[kCommitMaxFold][64];
};

template <typename State, bool kAlign16>
SGL_DEVICE void commit_tile_folded(
    State* __restrict__ tile_mat,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    int64_t ringbase,
    int row_offset,
    int n,
    int tid,
    int col,
    int row_lane,
    float* __restrict__ sm_d,
    float (&sm_k)[kCommitMaxFold][128],
    float (&sm_u)[kCommitMaxFold][64]) {
  // Stage ring vectors once in shared memory and fold the n-step linear
  // recurrence into H' = H * D + sum_t u_t * k_eff_t with MLP=2 prefetch.
  float prod = 1.0f;
  for (int t = n - 1; t >= 0; --t) {
    const float dt = decay[ringbase + int64_t(t) * 128 + tid];
    const float kt = key[ringbase + int64_t(t) * 128 + tid];
    sm_k[t][tid] = kt * prod;
    prod *= dt;
  }
  sm_d[tid] = prod;
  if (tid < 64) {
    const int r = row_offset + tid;
    for (int t = 0; t < n; ++t) {
      sm_u[t][tid] = correction[ringbase + int64_t(t) * 128 + r];
    }
  }
  __syncthreads();
  const float4 d0 = *reinterpret_cast<const float4*>(sm_d + col);
  const float4 d1 = *reinterpret_cast<const float4*>(sm_d + col + 4);
  auto rawA = prefetch_state8<State, kAlign16>(tile_mat + row_lane * 128 + col);
  auto rawB = prefetch_state8<State, kAlign16>(tile_mat + (row_lane + 8) * 128 + col);
#pragma unroll
  for (int row_base = 0; row_base < 64; row_base += 16) {
    const int rA = row_base + row_lane;
    const int rB = row_base + 8 + row_lane;
    RawState8<State, kAlign16> nextA, nextB;
    if (row_base + 16 < 64) {
      nextA = prefetch_state8<State, kAlign16>(tile_mat + (rA + 16) * 128 + col);
      nextB = prefetch_state8<State, kAlign16>(tile_mat + (rB + 16) * 128 + col);
    }
    float4 hA0, hA1, hB0, hB1;
    unpack_state8<State, kAlign16>(rawA, hA0, hA1);
    unpack_state8<State, kAlign16>(rawB, hB0, hB1);
    mul_vec4(hA0, d0);
    mul_vec4(hA1, d1);
    mul_vec4(hB0, d0);
    mul_vec4(hB1, d1);
    for (int t = 0; t < n; ++t) {
      const float uA = sm_u[t][rA];
      const float uB = sm_u[t][rB];
      const float4 k0 = *reinterpret_cast<const float4*>(sm_k[t] + col);
      const float4 k1 = *reinterpret_cast<const float4*>(sm_k[t] + col + 4);
      fma_vec4(hA0, k0, uA);
      fma_vec4(hA1, k1, uA);
      fma_vec4(hB0, k0, uB);
      fma_vec4(hB1, k1, uB);
    }
    save_state8<State, kAlign16>(tile_mat + rA * 128 + col, hA0, hA1);
    save_state8<State, kAlign16>(tile_mat + rB * 128 + col, hB0, hB1);
    if (row_base + 16 < 64) {
      rawA = nextA;
      rawB = nextB;
    }
  }
}

template <typename State, bool kAlign16>
SGL_DEVICE void commit_tile_tracked(
    State* tile_mat,
    State* track_tile,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    int64_t ringbase,
    int row_offset,
    int n,
    int track_step,
    int tid,
    int col,
    int row_lane,
    float (&sm_d_seq)[kCommitMaxFold][128],
    float (&sm_k)[kCommitMaxFold][128],
    float (&sm_u)[kCommitMaxFold][64]) {
  // Tracked path: stage decay/key/correction in shared memory and run MLP=2
  // pipelined prefetch while preserving bit-exact per-step order.
  for (int t = 0; t < n; ++t) {
    sm_d_seq[t][tid] = decay[ringbase + int64_t(t) * 128 + tid];
    sm_k[t][tid] = key[ringbase + int64_t(t) * 128 + tid];
  }
  if (tid < 64) {
    const int r = row_offset + tid;
    for (int t = 0; t < n; ++t) {
      sm_u[t][tid] = correction[ringbase + int64_t(t) * 128 + r];
    }
  }
  __syncthreads();
  auto rawA = prefetch_state8<State, kAlign16>(tile_mat + row_lane * 128 + col);
  auto rawB = prefetch_state8<State, kAlign16>(tile_mat + (row_lane + 8) * 128 + col);
#pragma unroll
  for (int row_base = 0; row_base < 64; row_base += 16) {
    const int rA = row_base + row_lane;
    const int rB = row_base + 8 + row_lane;
    RawState8<State, kAlign16> nextA, nextB;
    if (row_base + 16 < 64) {
      nextA = prefetch_state8<State, kAlign16>(tile_mat + (rA + 16) * 128 + col);
      nextB = prefetch_state8<State, kAlign16>(tile_mat + (rB + 16) * 128 + col);
    }
    float4 hA0, hA1, hB0, hB1;
    unpack_state8<State, kAlign16>(rawA, hA0, hA1);
    unpack_state8<State, kAlign16>(rawB, hB0, hB1);
    for (int t = 0; t < n; ++t) {
      const float uA = sm_u[t][rA];
      const float uB = sm_u[t][rB];
      const float4 d0 = *reinterpret_cast<const float4*>(sm_d_seq[t] + col);
      const float4 d1 = *reinterpret_cast<const float4*>(sm_d_seq[t] + col + 4);
      const float4 k0 = *reinterpret_cast<const float4*>(sm_k[t] + col);
      const float4 k1 = *reinterpret_cast<const float4*>(sm_k[t] + col + 4);
      decay_update(hA0, d0, k0, uA);
      decay_update(hA1, d1, k1, uA);
      decay_update(hB0, d0, k0, uB);
      decay_update(hB1, d1, k1, uB);
      if (t == track_step) {
        save_state8<State, kAlign16>(track_tile + rA * 128 + col, hA0, hA1);
        save_state8<State, kAlign16>(track_tile + rB * 128 + col, hB0, hB1);
      }
    }
    save_state8<State, kAlign16>(tile_mat + rA * 128 + col, hA0, hA1);
    save_state8<State, kAlign16>(tile_mat + rB * 128 + col, hB0, hB1);
    if (row_base + 16 < 64) {
      rawA = nextA;
      rawB = nextB;
    }
  }
}

template <typename State, bool kTrack, bool kAlign16>
__global__ __launch_bounds__(128) void commit_kernel(
    State* __restrict__ state,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ accepts,
    int H,
    int L,
    int slots,
    int64_t state_layer,
    int64_t ring_layer,
    const int32_t* __restrict__ track_indices,
    const int32_t* __restrict__ track_steps) {
  // Grid: (B * H * 2, Layers), block: 128 threads (64 rows per block).
  // Host guarantees L <= kCommitMaxFold (8) for this fast kernel so there is
  // no fallback or switch-case register bloat, preserving maximum occupancy.
  const int layer = blockIdx.y;
  const int tile = blockIdx.x & 1;
  const int bh = blockIdx.x >> 1;
  const int batch = bh / H;
  const int head = bh % H;
  const int tid = threadIdx.x;
  const int slot = indices[batch];
  int n = accepts[batch];
  if (slot < 0 || slot >= slots || n <= 0) return;
  if (n > L) n = L;
  if (n > kCommitMaxFold) n = kCommitMaxFold;

  const int track = kTrack ? track_indices[batch] : -1;
  const int track_step = kTrack ? track_steps[batch] : -1;

  const int row_offset = tile * 64;
  const int64_t base = int64_t(layer) * state_layer + (int64_t(slot) * H + head) * 128 * 128;
  const int64_t ringbase = int64_t(layer) * ring_layer + (int64_t(slot) * H + head) * L * 128;
  State* __restrict__ tile_mat = state + base + row_offset * 128;
  const int col = (tid & 15) * 8;
  const int row_lane = tid >> 4;  // 0..7
  __shared__ CommitSmem<kTrack> smem;

  if constexpr (!kTrack) {
    commit_tile_folded<State, kAlign16>(
        tile_mat, correction, key, decay, ringbase, row_offset, n, tid, col, row_lane, smem.sm_d, smem.sm_k, smem.sm_u);
  } else {
    // Per-CTA dispatch: non-crossing CTAs (~94% under lazy extra_buffer) take
    // the closed-form folded fast path (reusing sm_d_seq[0] as sm_d), while
    // crossing CTAs run the bit-exact sequential snapshot loop.
    if (track < 0 || track >= slots || track_step < 0 || track_step >= n) {
      commit_tile_folded<State, kAlign16>(
          tile_mat,
          correction,
          key,
          decay,
          ringbase,
          row_offset,
          n,
          tid,
          col,
          row_lane,
          smem.sm_d_seq[0],
          smem.sm_k,
          smem.sm_u);
    } else {
      State* __restrict__ track_tile =
          state + int64_t(layer) * state_layer + (int64_t(track) * H + head) * 128 * 128 + row_offset * 128;
      commit_tile_tracked<State, kAlign16>(
          tile_mat,
          track_tile,
          correction,
          key,
          decay,
          ringbase,
          row_offset,
          n,
          track_step,
          tid,
          col,
          row_lane,
          smem.sm_d_seq,
          smem.sm_k,
          smem.sm_u);
    }
  }
}

// Persistent low-SM commit kernel for async draft/commit concurrency.
// Launches at most `SGLANG_SAIL_KDA_COMMIT_MAX_CTAS` CTAs so the background
// commit stream does not saturate all device SMs while draft kernels run on
// the main stream. Identical inner loop and precision to `commit_kernel`.
template <typename State, bool kTrack, bool kAlign16>
__global__ __launch_bounds__(128) void commit_kernel_persistent(
    State* __restrict__ state,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ accepts,
    int H,
    int L,
    int slots,
    int64_t state_layer,
    int64_t ring_layer,
    const int32_t* __restrict__ track_indices,
    const int32_t* __restrict__ track_steps,
    int total_bh2,
    int total_tasks) {
  const int tid = threadIdx.x;
  const int col = (tid & 15) * 8;
  const int row_lane = tid >> 4;
  __shared__ CommitSmem<kTrack> smem;

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int layer = task / total_bh2;
    const int bx = task - layer * total_bh2;
    const int tile = bx & 1;
    const int bh = bx >> 1;
    const int batch = bh / H;
    const int head = bh - batch * H;
    const int slot = indices[batch];
    int n = accepts[batch];
    if (slot < 0 || slot >= slots || n <= 0) continue;
    if (n > L) n = L;
    if (n > kCommitMaxFold) n = kCommitMaxFold;

    const int track = kTrack ? track_indices[batch] : -1;
    const int track_step = kTrack ? track_steps[batch] : -1;

    const int row_offset = tile * 64;
    const int64_t base = int64_t(layer) * state_layer + (int64_t(slot) * H + head) * 128 * 128;
    const int64_t ringbase = int64_t(layer) * ring_layer + (int64_t(slot) * H + head) * L * 128;
    State* __restrict__ tile_mat = state + base + row_offset * 128;

    if constexpr (!kTrack) {
      commit_tile_folded<State, kAlign16>(
          tile_mat,
          correction,
          key,
          decay,
          ringbase,
          row_offset,
          n,
          tid,
          col,
          row_lane,
          smem.sm_d,
          smem.sm_k,
          smem.sm_u);
    } else {
      if (track < 0 || track >= slots || track_step < 0 || track_step >= n) {
        commit_tile_folded<State, kAlign16>(
            tile_mat,
            correction,
            key,
            decay,
            ringbase,
            row_offset,
            n,
            tid,
            col,
            row_lane,
            smem.sm_d_seq[0],
            smem.sm_k,
            smem.sm_u);
      } else {
        State* __restrict__ track_tile =
            state + int64_t(layer) * state_layer + (int64_t(track) * H + head) * 128 * 128 + row_offset * 128;
        commit_tile_tracked<State, kAlign16>(
            tile_mat,
            track_tile,
            correction,
            key,
            decay,
            ringbase,
            row_offset,
            n,
            track_step,
            tid,
            col,
            row_lane,
            smem.sm_d_seq,
            smem.sm_k,
            smem.sm_u);
      }
    }
    // Guarantee all threads finish reading smem before the next task overwrites it.
    __syncthreads();
  }
}

// Record per-slot pending accepted prefix lengths for fused lazy-commit.
__global__ __launch_bounds__(128) void record_pending_commit_kernel(
    int32_t* __restrict__ pending_accept,
    int32_t* __restrict__ pending_track,
    int32_t* __restrict__ pending_track_step,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ accepts,
    const int32_t* __restrict__ track_indices,
    const int32_t* __restrict__ track_steps,
    int32_t B,
    int32_t slots,
    int32_t L) {
  const int b = static_cast<int>(blockIdx.x) * 128 + static_cast<int>(threadIdx.x);
  if (b >= B) return;
  const int slot = indices[b];
  if (slot < 0 || slot >= slots) return;
  int n = accepts[b];
  if (n > L) n = L;
  pending_accept[slot] = n > 0 ? n : 0;
  if (track_indices != nullptr && track_steps != nullptr) {
    const int tr = track_indices[b];
    const int ts = track_steps[b];
    pending_track[slot] = (tr >= 0 && tr < slots) ? tr : -1;
    pending_track_step[slot] = (tr >= 0 && tr < slots) ? ts : -1;
  } else {
    pending_track[slot] = -1;
    pending_track_step[slot] = -1;
  }
}

// Single-CTA GPU-only compaction of all slots with pending_accept > 0,
// resetting the pending tables to (0, -1, -1) in place.
__global__ __launch_bounds__(256) void compact_pending_slots_kernel(
    int32_t* __restrict__ pending_accept,
    int32_t* __restrict__ pending_track,
    int32_t* __restrict__ pending_track_step,
    int32_t* __restrict__ compact_slots,
    int32_t* __restrict__ compact_accepts,
    int32_t* __restrict__ compact_tracks,
    int32_t* __restrict__ compact_track_steps,
    int32_t* __restrict__ compact_count,
    int32_t slots) {
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    *compact_count = 0;
  }
  __syncthreads();
  for (int s = tid; s < slots; s += 256) {
    const int n = pending_accept[s];
    if (n > 0) {
      const int idx = atomicAdd(compact_count, 1);
      compact_slots[idx] = s;
      compact_accepts[idx] = n;
      compact_tracks[idx] = pending_track[s];
      compact_track_steps[idx] = pending_track_step[s];
      pending_accept[s] = 0;
      pending_track[s] = -1;
      pending_track_step[s] = -1;
    }
  }
}

constexpr int32_t kMaxSelectedFlushSlots = 256;

// Single-CTA GPU-only selective compaction: flushes ONLY pending slots `u`
// where `u` itself OR `pending_track[u]` matches any entry in `target_slots[0..K-1]`.
// All other active slots keep their pending lazy commits intact for zero-extra-read
// fused verify on the next decode step.
__global__ __launch_bounds__(256) void compact_selected_pending_slots_kernel(
    int32_t* __restrict__ pending_accept,
    int32_t* __restrict__ pending_track,
    int32_t* __restrict__ pending_track_step,
    const int32_t* __restrict__ target_slots,
    int32_t K,
    int32_t* __restrict__ compact_slots,
    int32_t* __restrict__ compact_accepts,
    int32_t* __restrict__ compact_tracks,
    int32_t* __restrict__ compact_track_steps,
    int32_t* __restrict__ compact_count,
    int32_t slots) {
  __shared__ int32_t sm_targets[kMaxSelectedFlushSlots];
  __shared__ int32_t sm_k_valid;
  const int tid = static_cast<int>(threadIdx.x);
  if (tid == 0) {
    *compact_count = 0;
    sm_k_valid = 0;
  }
  __syncthreads();
  if (tid < K) {
    const int32_t t = target_slots[tid];
    if (t >= 0 && t < slots) {
      const int pos = atomicAdd(&sm_k_valid, 1);
      sm_targets[pos] = t;
    }
  }
  __syncthreads();
  const int k_valid = sm_k_valid;
  if (k_valid <= 0) return;

  for (int u = tid; u < slots; u += 256) {
    const int n = pending_accept[u];
    if (n <= 0) continue;
    const int tr = pending_track[u];
    bool matched = false;
    for (int i = 0; i < k_valid; ++i) {
      const int tgt = sm_targets[i];
      if (u == tgt || (tr >= 0 && tr == tgt)) {
        matched = true;
        break;
      }
    }
    if (matched) {
      const int idx = atomicAdd(compact_count, 1);
      compact_slots[idx] = u;
      compact_accepts[idx] = n;
      compact_tracks[idx] = tr;
      compact_track_steps[idx] = pending_track_step[u];
      pending_accept[u] = 0;
      pending_track[u] = -1;
      pending_track_step[u] = -1;
    }
  }
}

// GPU-only persistent flush kernel: reads device-side active count produced by
// compact_pending_slots_kernel (zero CPU sync) and commits every pending slot
// across all layers using the folded/tracked per-CTA fast path.
template <typename State, bool kAlign16>
__global__ __launch_bounds__(128) void flush_compact_commit_kernel(
    State* __restrict__ state,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    const int32_t* __restrict__ compact_slots,
    const int32_t* __restrict__ compact_accepts,
    const int32_t* __restrict__ compact_tracks,
    const int32_t* __restrict__ compact_track_steps,
    const int32_t* __restrict__ compact_count,
    int Layers,
    int H,
    int L,
    int slots,
    int64_t state_layer,
    int64_t ring_layer) {
  const int B_act = *compact_count;
  if (B_act <= 0) return;

  const int total_bh2 = B_act * H * 2;
  const int total_tasks = total_bh2 * Layers;
  const int tid = threadIdx.x;
  const int col = (tid & 15) * 8;
  const int row_lane = tid >> 4;
  __shared__ CommitSmem<true> smem;

  for (int task = static_cast<int>(blockIdx.x); task < total_tasks; task += static_cast<int>(gridDim.x)) {
    const int layer = task / total_bh2;
    const int bx = task - layer * total_bh2;
    const int tile = bx & 1;
    const int bh = bx >> 1;
    const int batch = bh / H;
    const int head = bh - batch * H;
    const int slot = compact_slots[batch];
    int n = compact_accepts[batch];
    if (slot < 0 || slot >= slots || n <= 0) continue;
    if (n > L) n = L;
    if (n > kCommitMaxFold) n = kCommitMaxFold;

    const int track = compact_tracks[batch];
    const int track_step = compact_track_steps[batch];

    const int row_offset = tile * 64;
    const int64_t base = int64_t(layer) * state_layer + (int64_t(slot) * H + head) * 128 * 128;
    const int64_t ringbase = int64_t(layer) * ring_layer + (int64_t(slot) * H + head) * L * 128;
    State* __restrict__ tile_mat = state + base + row_offset * 128;

    if (track < 0 || track >= slots || track_step < 0 || track_step >= n) {
      commit_tile_folded<State, kAlign16>(
          tile_mat,
          correction,
          key,
          decay,
          ringbase,
          row_offset,
          n,
          tid,
          col,
          row_lane,
          smem.sm_d_seq[0],
          smem.sm_k,
          smem.sm_u);
    } else {
      State* __restrict__ track_tile =
          state + int64_t(layer) * state_layer + (int64_t(track) * H + head) * 128 * 128 + row_offset * 128;
      commit_tile_tracked<State, kAlign16>(
          tile_mat,
          track_tile,
          correction,
          key,
          decay,
          ringbase,
          row_offset,
          n,
          track_step,
          tid,
          col,
          row_lane,
          smem.sm_d_seq,
          smem.sm_k,
          smem.sm_u);
    }
    __syncthreads();
  }
}

// Separate fallback kernel for L > kCommitMaxFold so its control flow never
// inflates register pressure in the hot L <= 8 commit_kernel.
template <typename State, bool kTrack, bool kAlign16>
__global__ __launch_bounds__(128) void commit_kernel_long(
    State* __restrict__ state,
    const float* __restrict__ correction,
    const float* __restrict__ key,
    const float* __restrict__ decay,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ accepts,
    int H,
    int L,
    int slots,
    int64_t state_layer,
    int64_t ring_layer,
    const int32_t* __restrict__ track_indices,
    const int32_t* __restrict__ track_steps) {
  const int layer = blockIdx.y;
  const int tile = blockIdx.x & 1;
  const int bh = blockIdx.x >> 1;
  const int batch = bh / H;
  const int head = bh % H;
  const int tid = threadIdx.x;
  const int slot = indices[batch];
  int n = accepts[batch];
  if (slot < 0 || slot >= slots || n <= 0) return;
  if (n > L) n = L;
  const int track = kTrack ? track_indices[batch] : -1;
  const int track_step = kTrack ? track_steps[batch] : -1;
  const int row_offset = tile * 64;
  const int64_t base = int64_t(layer) * state_layer + (int64_t(slot) * H + head) * 128 * 128;
  const int64_t ringbase = int64_t(layer) * ring_layer + (int64_t(slot) * H + head) * L * 128;
  State* tile_mat = state + base + row_offset * 128;
  const bool do_track_long = (kTrack && track >= 0 && track < slots);
  const int safe_track = do_track_long ? track : 0;
  State* track_tile =
      state + int64_t(layer) * state_layer + (int64_t(safe_track) * H + head) * 128 * 128 + row_offset * 128;
  const int col = (tid & 15) * 8;
  const int row_lane = tid >> 4;
#pragma unroll 1
  for (int row_base = 0; row_base < 64; row_base += 8) {
    const int r = row_base + row_lane;
    State* __restrict__ row_ptr = tile_mat + r * 128 + col;
    float4 h0, h1;
    load_state8<State, kAlign16>(row_ptr, h0, h1);
    for (int t = 0; t < n; ++t) {
      const int64_t step_off = ringbase + int64_t(t) * 128;
      const float u = correction[step_off + row_offset + r];
      const float4 d0 = *reinterpret_cast<const float4*>(decay + step_off + col);
      const float4 d1 = *reinterpret_cast<const float4*>(decay + step_off + col + 4);
      const float4 k0 = *reinterpret_cast<const float4*>(key + step_off + col);
      const float4 k1 = *reinterpret_cast<const float4*>(key + step_off + col + 4);
      decay_update(h0, d0, k0, u);
      decay_update(h1, d1, k1, u);
      if constexpr (kTrack) {
        if (do_track_long && t == track_step) {
          save_state8<State, kAlign16>(track_tile + r * 128 + col, h0, h1);
        }
      }
    }
    save_state8<State, kAlign16>(row_ptr, h0, h1);
  }
}
}  // namespace replay_ppu

/// Read-only (or fused lazy-commit) dense-chain KDA verify with lossless correction records.
void replay_verify_impl(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    double lower,
    const tvm::ffi::TensorView* snapshots,
    bool fast_bf16 = false,
    const tvm::ffi::TensorView* pending_accept = nullptr,
    const tvm::ffi::TensorView* pending_track = nullptr,
    const tvm::ffi::TensorView* pending_track_step = nullptr) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto B = SymbolicSize{"batch"}, N = SymbolicSize{"tokens"}, H = SymbolicSize{"heads"};
  auto S = SymbolicSize{"slots"}, L = SymbolicSize{"ring_len"};
  auto q0 = SymbolicSize{"q0"}, q1 = SymbolicSize{"q1"};
  auto k0 = SymbolicSize{"k0"}, k1 = SymbolicSize{"k1"};
  auto v0 = SymbolicSize{"v0"}, v1 = SymbolicSize{"v1"};
  auto a0 = SymbolicSize{"a0"}, a1 = SymbolicSize{"a1"};
  auto b0 = SymbolicSize{"b0"}, b1 = SymbolicSize{"b1"};
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({q0, q1, 128, 1}).verify(q);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({k0, k1, 128, 1}).verify(k);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({v0, v1, 128, 1}).verify(v);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).with_strides({a0, a1, 128, 1}).verify(a);
  TensorMatcher({1, N, H}).with_dtype<bf16_t>().with_device(device).with_strides({b0, b1, 1}).verify(b);
  TensorMatcher({H}).with_dtype<float>().with_device(device).verify(A);
  TensorMatcher({H, 128}).with_dtype<float>().with_device(device).verify(dt);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices);
  TensorMatcher({S, H, 128, 128}).with_dtype<bf16_t, float>().with_device(device).verify(state);
  TensorMatcher({S, H, L, 128}).with_dtype<float>().with_device(device).verify(correction).verify(key).verify(decay);
  TensorMatcher({1, N, H, 128}).with_dtype<bf16_t>().with_device(device).verify(out);
  const bool lazy_commit = (pending_accept != nullptr);
  CHECK_HOST(
      (pending_accept == nullptr) == (pending_track == nullptr) &&
      (pending_accept == nullptr) == (pending_track_step == nullptr))
      << "pending lazy-commit tables must all be provided together";
  if (lazy_commit) {
    TensorMatcher({S})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(*pending_accept)
        .verify(*pending_track)
        .verify(*pending_track_step);
    CHECK_HOST(L.unwrap() <= replay_ppu::kCommitMaxFold) << "fused lazy-commit requires ring_len <= 8";
  }
  CHECK_HOST(B.unwrap() == 0 ? N.unwrap() == 0 : N.unwrap() % B.unwrap() == 0) << "dense chains required";
  CHECK_HOST(H.unwrap() > 0 && L.unwrap() > 0) << "KDA verify requires positive heads and ring_len";
  if (B.unwrap() == 0) return;
  CHECK_HOST(B.unwrap() <= INT32_MAX / H.unwrap()) << "KDA verify grid B * H exceeds INT32_MAX";
  for (const auto tensor : {q, k, v, a}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 8 == 0 && tensor.stride(1) % 4 == 0)
        << "KDA activation views must be 8-byte aligned";
  }
  CHECK_HOST(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 && v.stride(1) % 8 == 0)
      << "KDA v activation view must be 16-byte aligned for uint4 loads";
  CHECK_HOST(reinterpret_cast<uintptr_t>(dt.data_ptr()) % 8 == 0) << "KDA dt bias must be aligned";
  const auto state_alignment = is_type<bf16_t>(state.dtype()) ? 8 : 16;
  CHECK_HOST(reinterpret_cast<uintptr_t>(state.data_ptr()) % state_alignment == 0)
      << "KDA state must be vector aligned";
  for (const auto tensor : {correction, key, decay}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0)
        << "KDA compact records must be 16-byte aligned";
  }
  const int64_t T64 = N.unwrap() / B.unwrap();
  CHECK_HOST(T64 > 0 && T64 <= L.unwrap() && T64 <= 16) << "unsupported chain length";
  const int T = static_cast<int>(T64);
  if (snapshots && snapshots->numel() > 0) {
    TensorMatcher({B, T, H, 128, 128}).with_dtype<bf16_t, float>().with_device(device).verify(*snapshots);
    CHECK_HOST(snapshots->dtype() == state.dtype()) << "snapshot/state dtype mismatch";
    CHECK_HOST(reinterpret_cast<uintptr_t>(snapshots->data_ptr()) % state_alignment == 0)
        << "KDA snapshots must be aligned";
  }
  const bool tc_wy_ok = (snapshots == nullptr || snapshots->numel() == 0) && is_type<bf16_t>(state.dtype()) &&
                        (T >= 1 && T <= 8) && (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) &&
                        (reinterpret_cast<uintptr_t>(dt.data_ptr()) % 16 == 0);
  if (lazy_commit) {
    CHECK_HOST(tc_wy_ok) << "fused lazy-commit verify requires BF16 TC-WY path (1 <= T <= 8, 16B aligned)";
  }
  if (tc_wy_ok) {
    auto p = replay_ppu::Verify<bf16_t>{
        static_cast<const bf16_t*>(q.data_ptr()),
        static_cast<const bf16_t*>(k.data_ptr()),
        static_cast<const bf16_t*>(v.data_ptr()),
        static_cast<const bf16_t*>(a.data_ptr()),
        static_cast<const bf16_t*>(b.data_ptr()),
        static_cast<const float*>(A.data_ptr()),
        static_cast<const float*>(dt.data_ptr()),
        static_cast<bf16_t*>(state.data_ptr()),
        nullptr,
        static_cast<const int32_t*>(indices.data_ptr()),
        static_cast<float*>(correction.data_ptr()),
        static_cast<float*>(key.data_ptr()),
        static_cast<float*>(decay.data_ptr()),
        static_cast<bf16_t*>(out.data_ptr()),
        lazy_commit ? static_cast<const int32_t*>(pending_accept->data_ptr()) : nullptr,
        lazy_commit ? static_cast<const int32_t*>(pending_track->data_ptr()) : nullptr,
        lazy_commit ? static_cast<const int32_t*>(pending_track_step->data_ptr()) : nullptr,
        int32_t(H.unwrap()),
        int32_t(T),
        int32_t(L.unwrap()),
        int32_t(S.unwrap()),
        q1.unwrap(),
        k1.unwrap(),
        v1.unwrap(),
        a1.unwrap(),
        b1.unwrap(),
        float(lower)};
    const dim3 grid(static_cast<uint32_t>(B.unwrap() * H.unwrap()));
    const dim3 block(128);
#define LAUNCH_WY_T(KT)                                                                                   \
  case KT:                                                                                                \
    if (lazy_commit) {                                                                                    \
      if (fast_bf16)                                                                                      \
        LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, false, true>, p);  \
      else                                                                                                \
        LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, true, true>, p);   \
    } else {                                                                                              \
      if (fast_bf16)                                                                                      \
        LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, false, false>, p); \
      else                                                                                                \
        LaunchKernel(grid, block, device.unwrap())(replay_ppu::verify_tc_wy_kernel<KT, true, false>, p);  \
    }                                                                                                     \
    return
    switch (T) {
      LAUNCH_WY_T(1);
      LAUNCH_WY_T(2);
      LAUNCH_WY_T(3);
      LAUNCH_WY_T(4);
      LAUNCH_WY_T(5);
      LAUNCH_WY_T(6);
      LAUNCH_WY_T(7);
      LAUNCH_WY_T(8);
      default:
        break;
    }
#undef LAUNCH_WY_T
  }
#define VERIFY_TYPE(TY)                                                                                            \
  do {                                                                                                             \
    auto p = replay_ppu::Verify<TY>{                                                                               \
        static_cast<const bf16_t*>(q.data_ptr()),                                                                  \
        static_cast<const bf16_t*>(k.data_ptr()),                                                                  \
        static_cast<const bf16_t*>(v.data_ptr()),                                                                  \
        static_cast<const bf16_t*>(a.data_ptr()),                                                                  \
        static_cast<const bf16_t*>(b.data_ptr()),                                                                  \
        static_cast<const float*>(A.data_ptr()),                                                                   \
        static_cast<const float*>(dt.data_ptr()),                                                                  \
        static_cast<TY*>(state.data_ptr()),                                                                        \
        (snapshots && snapshots->numel() > 0 ? static_cast<TY*>(snapshots->data_ptr()) : nullptr),                 \
        static_cast<const int32_t*>(indices.data_ptr()),                                                           \
        static_cast<float*>(correction.data_ptr()),                                                                \
        static_cast<float*>(key.data_ptr()),                                                                       \
        static_cast<float*>(decay.data_ptr()),                                                                     \
        static_cast<bf16_t*>(out.data_ptr()),                                                                      \
        nullptr,                                                                                                   \
        nullptr,                                                                                                   \
        nullptr,                                                                                                   \
        int32_t(H.unwrap()),                                                                                       \
        int32_t(T),                                                                                                \
        int32_t(L.unwrap()),                                                                                       \
        int32_t(S.unwrap()),                                                                                       \
        q1.unwrap(),                                                                                               \
        k1.unwrap(),                                                                                               \
        v1.unwrap(),                                                                                               \
        a1.unwrap(),                                                                                               \
        b1.unwrap(),                                                                                               \
        float(lower)};                                                                                             \
    LaunchKernel(dim3(8, H.unwrap(), B.unwrap()), dim3(32, 4), device.unwrap())(replay_ppu::verify_kernel<TY>, p); \
  } while (0)
  if (is_type<bf16_t>(state.dtype()))
    VERIFY_TYPE(bf16_t);
  else
    VERIFY_TYPE(float);
#undef VERIFY_TYPE
}

/// Restore accepted checkpoints for all KDA layers in one launch.
void replay_commit_impl(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    const tvm::ffi::TensorView* track_indices,
    const tvm::ffi::TensorView* track_steps,
    int64_t max_ctas_arg) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Layers = SymbolicSize{"layers"}, S = SymbolicSize{"slots"}, H = SymbolicSize{"heads"};
  auto L = SymbolicSize{"ring_len"}, B = SymbolicSize{"batch"};
  TensorMatcher({Layers, S, H, 128, 128}).with_dtype<bf16_t, float>().with_device(device).verify(state);
  TensorMatcher({Layers, S, H, L, 128})
      .with_dtype<float>()
      .with_device(device)
      .verify(correction)
      .verify(key)
      .verify(decay);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices).verify(accepts);
  const auto state_alignment = is_type<bf16_t>(state.dtype()) ? 8 : 16;
  CHECK_HOST(reinterpret_cast<uintptr_t>(state.data_ptr()) % state_alignment == 0) << "KDA state must be aligned";
  for (const auto tensor : {correction, key, decay}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0) << "KDA compact records must be aligned";
  }
  const int32_t* ti = nullptr;
  const int32_t* ts = nullptr;
  CHECK_HOST((track_indices == nullptr) == (track_steps == nullptr)) << "track tensors must be paired";
  if (track_indices) {
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(*track_indices).verify(*track_steps);
    ti = static_cast<const int32_t*>(track_indices->data_ptr());
    ts = static_cast<const int32_t*>(track_steps->data_ptr());
  }
  CHECK_HOST(H.unwrap() > 0 && L.unwrap() > 0) << "KDA commit requires positive heads and ring_len";
  if (B.unwrap() == 0 || Layers.unwrap() == 0) return;
  const bool has_track = (ti != nullptr);
  const bool align16 =
      (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0) &&
      ((static_cast<uint64_t>(state.stride(0)) * (is_type<bf16_t>(state.dtype()) ? 2ull : 4ull)) % 16ull == 0ull);
  const bool use_fast = (L.unwrap() <= replay_ppu::kCommitMaxFold);
  const int max_ctas = (max_ctas_arg > 0 && max_ctas_arg <= INT_MAX) ? static_cast<int>(max_ctas_arg) : 0;
  const int total_bh2 = static_cast<int>(B.unwrap() * H.unwrap() * 2);
  const int total_tasks = total_bh2 * static_cast<int>(Layers.unwrap());
#define COMMIT_LAUNCH(TY, TRACK, ALIGN16)                                                                              \
  do {                                                                                                                 \
    if (use_fast && max_ctas > 0 && max_ctas < total_tasks) {                                                          \
      LaunchKernel(dim3(static_cast<uint32_t>(max_ctas), 1u), dim3(128), device.unwrap())(                             \
          replay_ppu::commit_kernel_persistent<TY, TRACK, ALIGN16>,                                                    \
          static_cast<TY*>(state.data_ptr()),                                                                          \
          static_cast<const float*>(correction.data_ptr()),                                                            \
          static_cast<const float*>(key.data_ptr()),                                                                   \
          static_cast<const float*>(decay.data_ptr()),                                                                 \
          static_cast<const int32_t*>(indices.data_ptr()),                                                             \
          static_cast<const int32_t*>(accepts.data_ptr()),                                                             \
          int(H.unwrap()),                                                                                             \
          int(L.unwrap()),                                                                                             \
          int(S.unwrap()),                                                                                             \
          int64_t(state.stride(0)),                                                                                    \
          int64_t(correction.stride(0)),                                                                               \
          ti,                                                                                                          \
          ts,                                                                                                          \
          total_bh2,                                                                                                   \
          total_tasks);                                                                                                \
    } else {                                                                                                           \
      LaunchKernel(                                                                                                    \
          dim3(static_cast<uint32_t>(total_bh2), static_cast<uint32_t>(Layers.unwrap())), dim3(128), device.unwrap())( \
          use_fast ? replay_ppu::commit_kernel<TY, TRACK, ALIGN16>                                                     \
                   : replay_ppu::commit_kernel_long<TY, TRACK, ALIGN16>,                                               \
          static_cast<TY*>(state.data_ptr()),                                                                          \
          static_cast<const float*>(correction.data_ptr()),                                                            \
          static_cast<const float*>(key.data_ptr()),                                                                   \
          static_cast<const float*>(decay.data_ptr()),                                                                 \
          static_cast<const int32_t*>(indices.data_ptr()),                                                             \
          static_cast<const int32_t*>(accepts.data_ptr()),                                                             \
          int(H.unwrap()),                                                                                             \
          int(L.unwrap()),                                                                                             \
          int(S.unwrap()),                                                                                             \
          int64_t(state.stride(0)),                                                                                    \
          int64_t(correction.stride(0)),                                                                               \
          ti,                                                                                                          \
          ts);                                                                                                         \
    }                                                                                                                  \
  } while (0)
#define COMMIT_DISPATCH(TY)              \
  do {                                   \
    if (has_track) {                     \
      if (align16)                       \
        COMMIT_LAUNCH(TY, true, true);   \
      else                               \
        COMMIT_LAUNCH(TY, true, false);  \
    } else {                             \
      if (align16)                       \
        COMMIT_LAUNCH(TY, false, true);  \
      else                               \
        COMMIT_LAUNCH(TY, false, false); \
    }                                    \
  } while (0)
  if (is_type<bf16_t>(state.dtype()))
    COMMIT_DISPATCH(bf16_t);
  else
    COMMIT_DISPATCH(float);
#undef COMMIT_DISPATCH
#undef COMMIT_LAUNCH
}

/// Compact KDA verification: no persistent or intermediate state writes.
void replay_verify(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    double lower) {
  replay_verify_impl(q, k, v, a, b, A, dt, state, indices, correction, key, decay, out, lower, nullptr, false);
}

/// Fast single-BF16 WY Tensor Core verification (opt-in mode SGLANG_SAIL_KDA_VERIFY_TC_WY=2).
void replay_verify_fast_bf16(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    double lower) {
  replay_verify_impl(q, k, v, a, b, A, dt, state, indices, correction, key, decay, out, lower, nullptr, true);
}

/// Test oracle: materialize the same native recurrence snapshots.
void replay_verify_snapshot(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    double lower,
    tvm::ffi::TensorView snapshots) {
  replay_verify_impl(q, k, v, a, b, A, dt, state, indices, correction, key, decay, out, lower, &snapshots);
}

/// Restore accepted state across all layers.
void replay_commit(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    int64_t max_ctas) {
  replay_commit_impl(state, correction, key, decay, indices, accepts, nullptr, nullptr, max_ctas);
}

/// Restore accepted state and an optional prefix-cache crossing checkpoint.
void replay_commit_track(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    tvm::ffi::TensorView tracks,
    tvm::ffi::TensorView steps,
    int64_t max_ctas) {
  replay_commit_impl(state, correction, key, decay, indices, accepts, &tracks, &steps, max_ctas);
}

/// Fused lazy-commit KDA verification (2x BF16 residual split).
void replay_verify_lazy(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    double lower) {
  replay_verify_impl(
      q,
      k,
      v,
      a,
      b,
      A,
      dt,
      state,
      indices,
      correction,
      key,
      decay,
      out,
      lower,
      nullptr,
      false,
      &pending_accept,
      &pending_track,
      &pending_track_step);
}

/// Fused lazy-commit KDA verification (fast single-BF16 WY mode).
void replay_verify_lazy_fast_bf16(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView k,
    tvm::ffi::TensorView v,
    tvm::ffi::TensorView a,
    tvm::ffi::TensorView b,
    tvm::ffi::TensorView A,
    tvm::ffi::TensorView dt,
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    double lower) {
  replay_verify_impl(
      q,
      k,
      v,
      a,
      b,
      A,
      dt,
      state,
      indices,
      correction,
      key,
      decay,
      out,
      lower,
      nullptr,
      true,
      &pending_accept,
      &pending_track,
      &pending_track_step);
}

void replay_record_pending_impl(
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    const tvm::ffi::TensorView* track_indices,
    const tvm::ffi::TensorView* track_steps,
    int64_t ring_len) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto S = SymbolicSize{"slots"}, B = SymbolicSize{"batch"};
  TensorMatcher({S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(pending_accept)
      .verify(pending_track)
      .verify(pending_track_step);
  TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(indices).verify(accepts);
  CHECK_HOST((track_indices == nullptr) == (track_steps == nullptr)) << "track tensors must be paired";
  const int32_t* ti = nullptr;
  const int32_t* ts = nullptr;
  if (track_indices != nullptr) {
    TensorMatcher({B}).with_dtype<int32_t>().with_device(device).verify(*track_indices).verify(*track_steps);
    ti = static_cast<const int32_t*>(track_indices->data_ptr());
    ts = static_cast<const int32_t*>(track_steps->data_ptr());
  }
  CHECK_HOST(ring_len > 0 && ring_len <= replay_ppu::kCommitMaxFold) << "invalid ring_len for lazy commit";
  if (B.unwrap() == 0) return;
  const uint32_t blocks = static_cast<uint32_t>((B.unwrap() + 127) / 128);
  LaunchKernel(dim3(blocks), dim3(128), device.unwrap())(
      replay_ppu::record_pending_commit_kernel,
      static_cast<int32_t*>(pending_accept.data_ptr()),
      static_cast<int32_t*>(pending_track.data_ptr()),
      static_cast<int32_t*>(pending_track_step.data_ptr()),
      static_cast<const int32_t*>(indices.data_ptr()),
      static_cast<const int32_t*>(accepts.data_ptr()),
      ti,
      ts,
      static_cast<int32_t>(B.unwrap()),
      static_cast<int32_t>(S.unwrap()),
      static_cast<int32_t>(ring_len));
}

void replay_record_pending(
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    int64_t ring_len) {
  replay_record_pending_impl(
      pending_accept, pending_track, pending_track_step, indices, accepts, nullptr, nullptr, ring_len);
}

void replay_record_pending_track(
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView indices,
    tvm::ffi::TensorView accepts,
    tvm::ffi::TensorView tracks,
    tvm::ffi::TensorView steps,
    int64_t ring_len) {
  replay_record_pending_impl(
      pending_accept, pending_track, pending_track_step, indices, accepts, &tracks, &steps, ring_len);
}

/// GPU-only zero-sync flush of all pending lazy-commit slots across all layers.
void replay_flush_pending(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView compact_slots,
    tvm::ffi::TensorView compact_accepts,
    tvm::ffi::TensorView compact_tracks,
    tvm::ffi::TensorView compact_track_steps,
    tvm::ffi::TensorView compact_count) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Layers = SymbolicSize{"layers"}, S = SymbolicSize{"slots"}, H = SymbolicSize{"heads"};
  auto L = SymbolicSize{"ring_len"};
  TensorMatcher({Layers, S, H, 128, 128}).with_dtype<bf16_t, float>().with_device(device).verify(state);
  TensorMatcher({Layers, S, H, L, 128})
      .with_dtype<float>()
      .with_device(device)
      .verify(correction)
      .verify(key)
      .verify(decay);
  TensorMatcher({S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(pending_accept)
      .verify(pending_track)
      .verify(pending_track_step)
      .verify(compact_slots)
      .verify(compact_accepts)
      .verify(compact_tracks)
      .verify(compact_track_steps);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(compact_count);
  CHECK_HOST(L.unwrap() > 0 && L.unwrap() <= replay_ppu::kCommitMaxFold)
      << "lazy-commit flush requires 1 <= ring_len <= 8";
  CHECK_HOST(H.unwrap() > 0) << "lazy-commit flush requires positive heads";
  const auto state_alignment = is_type<bf16_t>(state.dtype()) ? 8 : 16;
  CHECK_HOST(reinterpret_cast<uintptr_t>(state.data_ptr()) % state_alignment == 0) << "KDA state must be aligned";
  for (const auto tensor : {correction, key, decay}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0) << "KDA compact records must be aligned";
  }
  if (Layers.unwrap() == 0 || S.unwrap() == 0) return;

  LaunchKernel(dim3(1u), dim3(256u), device.unwrap())(
      replay_ppu::compact_pending_slots_kernel,
      static_cast<int32_t*>(pending_accept.data_ptr()),
      static_cast<int32_t*>(pending_track.data_ptr()),
      static_cast<int32_t*>(pending_track_step.data_ptr()),
      static_cast<int32_t*>(compact_slots.data_ptr()),
      static_cast<int32_t*>(compact_accepts.data_ptr()),
      static_cast<int32_t*>(compact_tracks.data_ptr()),
      static_cast<int32_t*>(compact_track_steps.data_ptr()),
      static_cast<int32_t*>(compact_count.data_ptr()),
      static_cast<int32_t>(S.unwrap()));

  const bool align16 =
      (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0) &&
      ((static_cast<uint64_t>(state.stride(0)) * (is_type<bf16_t>(state.dtype()) ? 2ull : 4ull)) % 16ull == 0ull);
  constexpr uint32_t kFlushCtas = 1024u;
#define FLUSH_LAUNCH(TY, ALIGN16)                                  \
  LaunchKernel(dim3(kFlushCtas), dim3(128u), device.unwrap())(     \
      replay_ppu::flush_compact_commit_kernel<TY, ALIGN16>,        \
      static_cast<TY*>(state.data_ptr()),                          \
      static_cast<const float*>(correction.data_ptr()),            \
      static_cast<const float*>(key.data_ptr()),                   \
      static_cast<const float*>(decay.data_ptr()),                 \
      static_cast<const int32_t*>(compact_slots.data_ptr()),       \
      static_cast<const int32_t*>(compact_accepts.data_ptr()),     \
      static_cast<const int32_t*>(compact_tracks.data_ptr()),      \
      static_cast<const int32_t*>(compact_track_steps.data_ptr()), \
      static_cast<const int32_t*>(compact_count.data_ptr()),       \
      static_cast<int>(Layers.unwrap()),                           \
      static_cast<int>(H.unwrap()),                                \
      static_cast<int>(L.unwrap()),                                \
      static_cast<int>(S.unwrap()),                                \
      int64_t(state.stride(0)),                                    \
      int64_t(correction.stride(0)))
  if (is_type<bf16_t>(state.dtype())) {
    if (align16)
      FLUSH_LAUNCH(bf16_t, true);
    else
      FLUSH_LAUNCH(bf16_t, false);
  } else {
    if (align16)
      FLUSH_LAUNCH(float, true);
    else
      FLUSH_LAUNCH(float, false);
  }
#undef FLUSH_LAUNCH
}

/// GPU-only zero-sync selective flush of ONLY pending lazy-commit slots touching
/// `target_slots[0..K-1]` (either as the active slot or as its `pending_track` target).
void replay_flush_pending_slots(
    tvm::ffi::TensorView state,
    tvm::ffi::TensorView correction,
    tvm::ffi::TensorView key,
    tvm::ffi::TensorView decay,
    tvm::ffi::TensorView pending_accept,
    tvm::ffi::TensorView pending_track,
    tvm::ffi::TensorView pending_track_step,
    tvm::ffi::TensorView target_slots,
    tvm::ffi::TensorView compact_slots,
    tvm::ffi::TensorView compact_accepts,
    tvm::ffi::TensorView compact_tracks,
    tvm::ffi::TensorView compact_track_steps,
    tvm::ffi::TensorView compact_count) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto Layers = SymbolicSize{"layers"}, S = SymbolicSize{"slots"}, H = SymbolicSize{"heads"};
  auto L = SymbolicSize{"ring_len"}, K = SymbolicSize{"target_count"};
  TensorMatcher({Layers, S, H, 128, 128}).with_dtype<bf16_t, float>().with_device(device).verify(state);
  TensorMatcher({Layers, S, H, L, 128})
      .with_dtype<float>()
      .with_device(device)
      .verify(correction)
      .verify(key)
      .verify(decay);
  TensorMatcher({S})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(pending_accept)
      .verify(pending_track)
      .verify(pending_track_step)
      .verify(compact_slots)
      .verify(compact_accepts)
      .verify(compact_tracks)
      .verify(compact_track_steps);
  TensorMatcher({K}).with_dtype<int32_t>().with_device(device).verify(target_slots);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(compact_count);
  CHECK_HOST(L.unwrap() > 0 && L.unwrap() <= replay_ppu::kCommitMaxFold)
      << "lazy-commit flush requires 1 <= ring_len <= 8";
  CHECK_HOST(H.unwrap() > 0) << "lazy-commit flush requires positive heads";
  CHECK_HOST(K.unwrap() <= replay_ppu::kMaxSelectedFlushSlots)
      << "selective lazy-commit flush requires target_slots.numel() <= 256";
  const auto state_alignment = is_type<bf16_t>(state.dtype()) ? 8 : 16;
  CHECK_HOST(reinterpret_cast<uintptr_t>(state.data_ptr()) % state_alignment == 0) << "KDA state must be aligned";
  for (const auto tensor : {correction, key, decay}) {
    CHECK_HOST(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0) << "KDA compact records must be aligned";
  }
  if (Layers.unwrap() == 0 || S.unwrap() == 0 || K.unwrap() == 0) return;

  LaunchKernel(dim3(1u), dim3(256u), device.unwrap())(
      replay_ppu::compact_selected_pending_slots_kernel,
      static_cast<int32_t*>(pending_accept.data_ptr()),
      static_cast<int32_t*>(pending_track.data_ptr()),
      static_cast<int32_t*>(pending_track_step.data_ptr()),
      static_cast<const int32_t*>(target_slots.data_ptr()),
      static_cast<int32_t>(K.unwrap()),
      static_cast<int32_t*>(compact_slots.data_ptr()),
      static_cast<int32_t*>(compact_accepts.data_ptr()),
      static_cast<int32_t*>(compact_tracks.data_ptr()),
      static_cast<int32_t*>(compact_track_steps.data_ptr()),
      static_cast<int32_t*>(compact_count.data_ptr()),
      static_cast<int32_t>(S.unwrap()));

  const bool align16 =
      (reinterpret_cast<uintptr_t>(state.data_ptr()) % 16 == 0) &&
      ((static_cast<uint64_t>(state.stride(0)) * (is_type<bf16_t>(state.dtype()) ? 2ull : 4ull)) % 16ull == 0ull);
  constexpr uint32_t kFlushCtas = 1024u;
#define FLUSH_SEL_LAUNCH(TY, ALIGN16)                              \
  LaunchKernel(dim3(kFlushCtas), dim3(128u), device.unwrap())(     \
      replay_ppu::flush_compact_commit_kernel<TY, ALIGN16>,        \
      static_cast<TY*>(state.data_ptr()),                          \
      static_cast<const float*>(correction.data_ptr()),            \
      static_cast<const float*>(key.data_ptr()),                   \
      static_cast<const float*>(decay.data_ptr()),                 \
      static_cast<const int32_t*>(compact_slots.data_ptr()),       \
      static_cast<const int32_t*>(compact_accepts.data_ptr()),     \
      static_cast<const int32_t*>(compact_tracks.data_ptr()),      \
      static_cast<const int32_t*>(compact_track_steps.data_ptr()), \
      static_cast<const int32_t*>(compact_count.data_ptr()),       \
      static_cast<int>(Layers.unwrap()),                           \
      static_cast<int>(H.unwrap()),                                \
      static_cast<int>(L.unwrap()),                                \
      static_cast<int>(S.unwrap()),                                \
      int64_t(state.stride(0)),                                    \
      int64_t(correction.stride(0)))
  if (is_type<bf16_t>(state.dtype())) {
    if (align16)
      FLUSH_SEL_LAUNCH(bf16_t, true);
    else
      FLUSH_SEL_LAUNCH(bf16_t, false);
  } else {
    if (align16)
      FLUSH_SEL_LAUNCH(float, true);
    else
      FLUSH_SEL_LAUNCH(float, false);
  }
#undef FLUSH_SEL_LAUNCH
}
}  // namespace sglang

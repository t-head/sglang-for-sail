// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Tensor-Core-scored CUDA JIT kernel for Kimi-K3 Attention
// Residual (H = 7168, BF16 activations, optional pending prefix add, optional
// fused bank snapshot write, fused output RMSNorm).
//
// Key kernel design properties:
//   1. Tensor-Core trace scoring (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32):
//      Computes sumsq = tr(V V^T) and dot = tr(V C^T) directly on BF16 Tensor Cores
//      over coalesced uint4 loads with zero transpose, zero SMEM, and zero scalar
//      BF16->FP32 unpacking for scoring.
//   2. Single-barrier block reduction (1 __syncthreads() per row via double-buffered
//      per-warp SMEM slots, cutting barrier count by 2x).
//   3. Single-FMA online softmax update: at every row either old_scale == 1.0f or
//      scale == 1.0f, cutting the mixed accumulator update from 2 ops/elem to 1 FMA/elem,
//      and folding softmax denom into out_norm's eps*denom^2 to avoid a rescaling pass.
//   4. Six-regime occupancy-matched dispatch (zero local-memory spills across all modes):
//        - T <= 128        : 224-thread register-mixed software-pipelined kernel
//                            (single-wave Decode bs=16..128/DP).
//        - 128 < T <= 195  : 224-thread scoped register-mixed kernel (single-wave Decode).
//        - 195 < T <= 384  : 128-thread float4-SOA SMEM-mixed cached kernel.
//        - 384 < T <= 468  : 128-thread register-cached-cw pipelined streaming SMEM kernel
//                            (wave-aligned Decode bs=88x5=440).
//        - 468 < T <= 624  : 224-thread float4-SOA SMEM-mixed streaming kernel (2-wave sweet spot).
//        - T > 624         : 128-thread register-cached-cw non-pipelined streaming SMEM kernel
//                            (96 regs, high CTA residency, ld/st.global.cs -> large Decode & Prefill).

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::attn_res_ppu {

constexpr int kH = 7168;
constexpr int kVecU4 = kH / 8;  // 896 uint4 vectors (8 BF16 elements = 16 bytes each)
constexpr float kInvH = 1.0f / static_cast<float>(kH);

struct AttnResPpuParams {
  const __nv_bfloat16* __restrict__ prefix;
  const __nv_bfloat16* __restrict__ delta;
  __nv_bfloat16* __restrict__ prefix_out;
  __nv_bfloat16* __restrict__ bank;
  const __nv_bfloat16* __restrict__ cw;
  const __nv_bfloat16* __restrict__ out_weight_bf16;
  const float* __restrict__ out_weight_fp32;
  __nv_bfloat16* __restrict__ out;
  int64_t stride_pm;
  int64_t stride_dm;
  int64_t stride_pom;
  int64_t stride_bm;
  int64_t stride_bb;
  int64_t stride_om;
  int32_t T;
  int32_t nvb;
  float eps;
};

__device__ __forceinline__ uint4 ld_u4_ca(const void* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ uint4 ld_u4_cs(const void* ptr) {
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

__device__ __forceinline__ void st_u4(void* ptr, uint4 v) {
  *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ void st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

// Bit-exact BF16 addition matching Triton's (a.fp32 + b.fp32).to(bf16).
__device__ __forceinline__ uint4 add_u4_bf16(uint4 a, uint4 b) {
  auto add_pair = [](uint32_t x, uint32_t y) -> uint32_t {
    const __nv_bfloat162 ax = *reinterpret_cast<const __nv_bfloat162*>(&x);
    const __nv_bfloat162 by = *reinterpret_cast<const __nv_bfloat162*>(&y);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 r = __hadd2(ax, by);
#else
    const __nv_bfloat162 r = __floats2bfloat162_rn(
        __bfloat162float(ax.x) + __bfloat162float(by.x), __bfloat162float(ax.y) + __bfloat162float(by.y));
#endif
    return *reinterpret_cast<const uint32_t*>(&r);
  };
  return make_uint4(add_pair(a.x, b.x), add_pair(a.y, b.y), add_pair(a.z, b.z), add_pair(a.w, b.w));
}

__device__ __forceinline__ void
mma_m16n8k16(float4& d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, d);
  return v;
}

template <int kWarps>
__device__ __forceinline__ void
block_reduce_2_1sync(float s1, float s2, float* sm, int& flip, float& out1, float& out2) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  s1 = warp_sum(s1);
  s2 = warp_sum(s2);
  float* b1 = sm + flip * (2 * kWarps);
  float* b2 = b1 + kWarps;
  if (lane == 0) {
    b1[wid] = s1;
    b2[wid] = s2;
  }
  __syncthreads();
  float a = 0.0f, b = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w) {
    a += b1[w];
    b += b2[w];
  }
  out1 = a;
  out2 = b;
  flip ^= 1;
}

template <int kWarps>
__device__ __forceinline__ float block_reduce_1_1sync(float s1, float* sm, int& flip) {
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  s1 = warp_sum(s1);
  float* b1 = sm + flip * (2 * kWarps);
  if (lane == 0) b1[wid] = s1;
  __syncthreads();
  float a = 0.0f;
#pragma unroll
  for (int w = 0; w < kWarps; ++w)
    a += b1[w];
  flip ^= 1;
  return a;
}

template <bool kOutWeightFP32>
__device__ __forceinline__ void load_out_weight_8(const AttnResPpuParams& p, int idx, float w[8]) {
  if constexpr (kOutWeightFP32) {
    float4 w0 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx);
    float4 w1 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx + 4);
    w[0] = w0.x;
    w[1] = w0.y;
    w[2] = w0.z;
    w[3] = w0.w;
    w[4] = w1.x;
    w[5] = w1.y;
    w[6] = w1.z;
    w[7] = w1.w;
  } else {
    uint4 wu = ld_u4_ca(p.out_weight_bf16 + idx);
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
    w[0] = f0.x;
    w[1] = f0.y;
    w[2] = f1.x;
    w[3] = f1.y;
    w[4] = f2.x;
    w[5] = f2.y;
    w[6] = f3.x;
    w[7] = f3.y;
  }
}

__device__ __forceinline__ uint4 norm_pack_8(const float m[8], const float w[8], float out_inv) {
  uint4 out_u;
  __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(m[0] * out_inv * w[0], m[1] * out_inv * w[1]));
  __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(m[2] * out_inv * w[2], m[3] * out_inv * w[3]));
  __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(m[4] * out_inv * w[4], m[5] * out_inv * w[5]));
  __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(m[6] * out_inv * w[6], m[7] * out_inv * w[7]));
  out_u.x = *reinterpret_cast<const uint32_t*>(&b0);
  out_u.y = *reinterpret_cast<const uint32_t*>(&b1);
  out_u.z = *reinterpret_cast<const uint32_t*>(&b2);
  out_u.w = *reinterpret_cast<const uint32_t*>(&b3);
  return out_u;
}

// ============================================================================
// REGIME 1 (Decode T <= 128): Software-pipelined 224-thread register-mixed TC
// kernel. Prefetches next bank/prefix row before __syncthreads() and prefetches
// out_weight before the final reduction. 0B local spill, 4 CTAs/SM (156 >= 128).
// ============================================================================
template <int kThreads, bool kHasDelta, bool kWriteBank, bool kOutWeightFP32>
__global__ void attn_res_tc_reg_pipe_kernel(const __grid_constant__ AttnResPpuParams p) {
  static_assert(kVecU4 % kThreads == 0);
  constexpr int kIters = kVecU4 / kThreads;
  constexpr int kWarps = kThreads / 32;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= p.T) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const bool is_diag = (tid4 == (gid >> 1));
  const bool is_odd = (gid & 1) != 0;

  __shared__ float sm_red[4 * kWarps];
  int flip = 0;

  __nv_bfloat16* bank_t = p.bank + t * p.stride_bm;
  const __nv_bfloat16* p_row = p.prefix + t * p.stride_pm;
  __nv_bfloat16* o_row = p.out + t * p.stride_om;

  auto load_bank = [&](int r, uint4 dst[kIters]) {
    const __nv_bfloat16* rp = bank_t + static_cast<int64_t>(r) * p.stride_bb;
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      dst[i] = ld_u4_ca(rp + (tid + i * kThreads) * 8);
  };

  auto load_prefix = [&](uint4 dst[kIters]) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      uint4 pv = ld_u4_ca(p_row + idx);
      if constexpr (kHasDelta) {
        pv = add_u4_bf16(pv, ld_u4_ca(p.delta + t * p.stride_dm + idx));
        st_u4(p.prefix_out + t * p.stride_pom + idx, pv);
      }
      if constexpr (kWriteBank) {
        st_u4(bank_t + static_cast<int64_t>(p.nvb) * p.stride_bb + idx, pv);
      }
      dst[i] = pv;
    }
  };

  if (p.nvb == 0) {
    uint4 pv[kIters];
    load_prefix(pv);
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      mma_m16n8k16(d_top, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].x, pv[i].z);
      mma_m16n8k16(d_bot, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].y, pv[i].w);
    }
    float ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(ssq, sm_red, flip) * kInvH + p.eps);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      float w[8], m[8];
      load_out_weight_8<kOutWeightFP32>(p, idx, w);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].w));
      m[0] = f0.x;
      m[1] = f0.y;
      m[2] = f1.x;
      m[3] = f1.y;
      m[4] = f2.x;
      m[5] = f2.y;
      m[6] = f3.x;
      m[7] = f3.y;
      st_u4(o_row + idx, norm_pack_8(m, w, out_inv));
    }
    return;
  }

  uint4 cw_u4[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    cw_u4[i] = ld_u4_ca(p.cw + (tid + i * kThreads) * 8);

  auto tc_stats = [&](const uint4 rv[kIters], float& ssq, float& dot) {
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
    float4 e_top = make_float4(0, 0, 0, 0), e_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      uint4 v = rv[i], c = cw_u4[i];
      mma_m16n8k16(d_top, v.x, v.y, v.z, v.w, v.x, v.z);
      mma_m16n8k16(d_bot, v.x, v.y, v.z, v.w, v.y, v.w);
      mma_m16n8k16(e_top, v.x, v.y, v.z, v.w, c.x, c.z);
      mma_m16n8k16(e_bot, v.x, v.y, v.z, v.w, c.y, c.w);
    }
    ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    dot = is_diag ? (is_odd ? (e_top.y + e_bot.w) : (e_top.x + e_bot.z)) : 0.0f;
  };

  float reg_mix[kIters][8];
  uint4 cur_rv[kIters];
  load_bank(0, cur_rv);

  float max_score, denom;
  {
    float ssq, dot, t_ssq, t_dot;
    tc_stats(cur_rv, ssq, dot);
    uint4 nxt_rv[kIters];
    if (p.nvb > 1)
      load_bank(1, nxt_rv);
    else
      load_prefix(nxt_rv);
    block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
    max_score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
    denom = 1.0f;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].x));
      float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].y));
      float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].z));
      float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].w));
      reg_mix[i][0] = v0.x;
      reg_mix[i][1] = v0.y;
      reg_mix[i][2] = v1.x;
      reg_mix[i][3] = v1.y;
      reg_mix[i][4] = v2.x;
      reg_mix[i][5] = v2.y;
      reg_mix[i][6] = v3.x;
      reg_mix[i][7] = v3.y;
      cur_rv[i] = nxt_rv[i];
    }
  }

  for (int r = 1; r < p.nvb; ++r) {
    float ssq, dot, t_ssq, t_dot;
    tc_stats(cur_rv, ssq, dot);
    uint4 nxt_rv[kIters];
    if (r + 1 < p.nvb)
      load_bank(r + 1, nxt_rv);
    else
      load_prefix(nxt_rv);
    block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
    float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
    if (score <= max_score) {
      float sc = expf(score - max_score);
      denom += sc;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].w));
        reg_mix[i][0] = fmaf(sc, v0.x, reg_mix[i][0]);
        reg_mix[i][1] = fmaf(sc, v0.y, reg_mix[i][1]);
        reg_mix[i][2] = fmaf(sc, v1.x, reg_mix[i][2]);
        reg_mix[i][3] = fmaf(sc, v1.y, reg_mix[i][3]);
        reg_mix[i][4] = fmaf(sc, v2.x, reg_mix[i][4]);
        reg_mix[i][5] = fmaf(sc, v2.y, reg_mix[i][5]);
        reg_mix[i][6] = fmaf(sc, v3.x, reg_mix[i][6]);
        reg_mix[i][7] = fmaf(sc, v3.y, reg_mix[i][7]);
        cur_rv[i] = nxt_rv[i];
      }
    } else {
      float os = expf(max_score - score);
      denom = fmaf(denom, os, 1.0f);
      max_score = score;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].w));
        reg_mix[i][0] = fmaf(os, reg_mix[i][0], v0.x);
        reg_mix[i][1] = fmaf(os, reg_mix[i][1], v0.y);
        reg_mix[i][2] = fmaf(os, reg_mix[i][2], v1.x);
        reg_mix[i][3] = fmaf(os, reg_mix[i][3], v1.y);
        reg_mix[i][4] = fmaf(os, reg_mix[i][4], v2.x);
        reg_mix[i][5] = fmaf(os, reg_mix[i][5], v2.y);
        reg_mix[i][6] = fmaf(os, reg_mix[i][6], v3.x);
        reg_mix[i][7] = fmaf(os, reg_mix[i][7], v3.y);
        cur_rv[i] = nxt_rv[i];
      }
    }
  }

  // Final prefix row already loaded in cur_rv; prefetch BF16 out_weight during final reduce!
  {
    float ssq, dot, t_ssq, t_dot;
    tc_stats(cur_rv, ssq, dot);
    uint4 wu_bf16[kOutWeightFP32 ? 1 : kIters];
    if constexpr (!kOutWeightFP32) {
#pragma unroll
      for (int i = 0; i < kIters; ++i)
        wu_bf16[i] = ld_u4_ca(p.out_weight_bf16 + (tid + i * kThreads) * 8);
    }
    block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
    float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
    float out_ssq = 0.0f;
    if (score <= max_score) {
      float sc = expf(score - max_score);
      denom += sc;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].w));
        reg_mix[i][0] = fmaf(sc, v0.x, reg_mix[i][0]);
        reg_mix[i][1] = fmaf(sc, v0.y, reg_mix[i][1]);
        reg_mix[i][2] = fmaf(sc, v1.x, reg_mix[i][2]);
        reg_mix[i][3] = fmaf(sc, v1.y, reg_mix[i][3]);
        reg_mix[i][4] = fmaf(sc, v2.x, reg_mix[i][4]);
        reg_mix[i][5] = fmaf(sc, v2.y, reg_mix[i][5]);
        reg_mix[i][6] = fmaf(sc, v3.x, reg_mix[i][6]);
        reg_mix[i][7] = fmaf(sc, v3.y, reg_mix[i][7]);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          out_ssq += reg_mix[i][k] * reg_mix[i][k];
      }
    } else {
      float os = expf(max_score - score);
      denom = fmaf(denom, os, 1.0f);
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&cur_rv[i].w));
        reg_mix[i][0] = fmaf(os, reg_mix[i][0], v0.x);
        reg_mix[i][1] = fmaf(os, reg_mix[i][1], v0.y);
        reg_mix[i][2] = fmaf(os, reg_mix[i][2], v1.x);
        reg_mix[i][3] = fmaf(os, reg_mix[i][3], v1.y);
        reg_mix[i][4] = fmaf(os, reg_mix[i][4], v2.x);
        reg_mix[i][5] = fmaf(os, reg_mix[i][5], v2.y);
        reg_mix[i][6] = fmaf(os, reg_mix[i][6], v3.x);
        reg_mix[i][7] = fmaf(os, reg_mix[i][7], v3.y);
#pragma unroll
        for (int k = 0; k < 8; ++k)
          out_ssq += reg_mix[i][k] * reg_mix[i][k];
      }
    }
    float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(out_ssq, sm_red, flip) * kInvH + p.eps * denom * denom);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      float w[8];
      if constexpr (kOutWeightFP32) {
        load_out_weight_8<true>(p, idx, w);
      } else {
        float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].x));
        float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].y));
        float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].z));
        float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].w));
        w[0] = f0.x;
        w[1] = f0.y;
        w[2] = f1.x;
        w[3] = f1.y;
        w[4] = f2.x;
        w[5] = f2.y;
        w[6] = f3.x;
        w[7] = f3.y;
      }
      st_u4(o_row + idx, norm_pack_8(reg_mix[i], w, out_inv));
    }
  }
}

// ============================================================================
// REGIME 2 (Decode 128 < T <= 195) & REGIME 3 (Prefill T > 195):
// Scoped-register TC kernel (no persistent cur_rv across scopes!) ->
//   - kSmemMix=false, 224 threads: 96 regs, 0B local spill (high-occupancy Decode)
//   - kSmemMix=true,  128 threads: 88 regs, 0B local spill (Prefill 4K)
//   - kSmemMix=true,  224 threads: 64 regs, 0B local spill (Prefill 32K+)
// ============================================================================
template <int kThreads, bool kSmemMix, bool kUseCS, bool kHasDelta, bool kWriteBank, bool kOutWeightFP32>
__global__ void attn_res_tc_scoped_kernel(const __grid_constant__ AttnResPpuParams p) {
  static_assert(kVecU4 % kThreads == 0);
  constexpr int kIters = kVecU4 / kThreads;
  constexpr int kWarps = kThreads / 32;

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= p.T) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const bool is_diag = (tid4 == (gid >> 1));
  const bool is_odd = (gid & 1) != 0;

  extern __shared__ __align__(16) char smem_raw[];
  float4* sm_f4 = kSmemMix ? reinterpret_cast<float4*>(smem_raw) : nullptr;
  __shared__ float sm_red[4 * kWarps];
  int flip = 0;

  float reg_mix[kSmemMix ? 1 : kIters][8];

  auto load_s = [&](const __nv_bfloat16* ptr) -> uint4 {
    if constexpr (kUseCS)
      return ld_u4_cs(ptr);
    else
      return ld_u4_ca(ptr);
  };

  __nv_bfloat16* bank_t = p.bank + t * p.stride_bm;
  const __nv_bfloat16* p_row = p.prefix + t * p.stride_pm;
  __nv_bfloat16* o_row = p.out + t * p.stride_om;

  auto get_prefix_u4 = [&](int i) -> uint4 {
    const int idx = (tid + i * kThreads) * 8;
    uint4 pv = load_s(p_row + idx);
    if constexpr (kHasDelta) {
      pv = add_u4_bf16(pv, load_s(p.delta + t * p.stride_dm + idx));
      st_u4(p.prefix_out + t * p.stride_pom + idx, pv);
    }
    if constexpr (kWriteBank) {
      st_u4(bank_t + static_cast<int64_t>(p.nvb) * p.stride_bb + idx, pv);
    }
    return pv;
  };

  if (p.nvb == 0) {
    uint4 pv[kIters];
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      pv[i] = get_prefix_u4(i);
      mma_m16n8k16(d_top, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].x, pv[i].z);
      mma_m16n8k16(d_bot, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].y, pv[i].w);
    }
    float ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(ssq, sm_red, flip) * kInvH + p.eps);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      float2 w0, w1, w2, w3;
      if constexpr (kOutWeightFP32) {
        float4 wf0 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx);
        float4 wf1 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx + 4);
        w0 = make_float2(wf0.x, wf0.y);
        w1 = make_float2(wf0.z, wf0.w);
        w2 = make_float2(wf1.x, wf1.y);
        w3 = make_float2(wf1.z, wf1.w);
      } else {
        uint4 wu = ld_u4_ca(p.out_weight_bf16 + idx);
        w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
      }
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].w));
      uint4 out_u;
      __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(f0.x * out_inv * w0.x, f0.y * out_inv * w0.y));
      __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(f1.x * out_inv * w1.x, f1.y * out_inv * w1.y));
      __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(f2.x * out_inv * w2.x, f2.y * out_inv * w2.y));
      __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(f3.x * out_inv * w3.x, f3.y * out_inv * w3.y));
      out_u.x = *reinterpret_cast<const uint32_t*>(&b0);
      out_u.y = *reinterpret_cast<const uint32_t*>(&b1);
      out_u.z = *reinterpret_cast<const uint32_t*>(&b2);
      out_u.w = *reinterpret_cast<const uint32_t*>(&b3);
      st_u4(o_row + idx, out_u);
    }
    return;
  }

  uint4 cw_u4[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    cw_u4[i] = ld_u4_ca(p.cw + (tid + i * kThreads) * 8);

  auto score_row = [&](const uint4 rv[kIters]) -> float {
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
    float4 e_top = make_float4(0, 0, 0, 0), e_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      uint4 v = rv[i], c = cw_u4[i];
      mma_m16n8k16(d_top, v.x, v.y, v.z, v.w, v.x, v.z);
      mma_m16n8k16(d_bot, v.x, v.y, v.z, v.w, v.y, v.w);
      mma_m16n8k16(e_top, v.x, v.y, v.z, v.w, c.x, c.z);
      mma_m16n8k16(e_bot, v.x, v.y, v.z, v.w, c.y, c.w);
    }
    float ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    float dot = is_diag ? (is_odd ? (e_top.y + e_bot.w) : (e_top.x + e_bot.z)) : 0.0f;
    float t_ssq, t_dot;
    block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
    return t_dot * rsqrtf(t_ssq * kInvH + p.eps);
  };

  // r = 0
  float max_score, denom;
  {
    uint4 rv[kIters];
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      rv[i] = load_s(bank_t + (tid + i * kThreads) * 8);
    max_score = score_row(rv);
    denom = 1.0f;
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].x));
      float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].y));
      float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].z));
      float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].w));
      if constexpr (kSmemMix) {
        // float4 SOA layout: 4-way min bank conflict (2x fewer conflicts than AoS!)
        sm_f4[(2 * i) * kThreads + tid] = make_float4(v0.x, v0.y, v1.x, v1.y);
        sm_f4[(2 * i + 1) * kThreads + tid] = make_float4(v2.x, v2.y, v3.x, v3.y);
      } else {
        reg_mix[i][0] = v0.x;
        reg_mix[i][1] = v0.y;
        reg_mix[i][2] = v1.x;
        reg_mix[i][3] = v1.y;
        reg_mix[i][4] = v2.x;
        reg_mix[i][5] = v2.y;
        reg_mix[i][6] = v3.x;
        reg_mix[i][7] = v3.y;
      }
    }
  }

  for (int r = 1; r < p.nvb; ++r) {
    uint4 rv[kIters];
    const __nv_bfloat16* rp = bank_t + static_cast<int64_t>(r) * p.stride_bb;
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      rv[i] = load_s(rp + (tid + i * kThreads) * 8);
    float score = score_row(rv);
    if (score <= max_score) {
      float sc = expf(score - max_score);
      denom += sc;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].w));
        if constexpr (kSmemMix) {
          float4 m0 = sm_f4[(2 * i) * kThreads + tid];
          float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
          sm_f4[(2 * i) * kThreads + tid] =
              make_float4(fmaf(sc, v0.x, m0.x), fmaf(sc, v0.y, m0.y), fmaf(sc, v1.x, m0.z), fmaf(sc, v1.y, m0.w));
          sm_f4[(2 * i + 1) * kThreads + tid] =
              make_float4(fmaf(sc, v2.x, m1.x), fmaf(sc, v2.y, m1.y), fmaf(sc, v3.x, m1.z), fmaf(sc, v3.y, m1.w));
        } else {
          reg_mix[i][0] = fmaf(sc, v0.x, reg_mix[i][0]);
          reg_mix[i][1] = fmaf(sc, v0.y, reg_mix[i][1]);
          reg_mix[i][2] = fmaf(sc, v1.x, reg_mix[i][2]);
          reg_mix[i][3] = fmaf(sc, v1.y, reg_mix[i][3]);
          reg_mix[i][4] = fmaf(sc, v2.x, reg_mix[i][4]);
          reg_mix[i][5] = fmaf(sc, v2.y, reg_mix[i][5]);
          reg_mix[i][6] = fmaf(sc, v3.x, reg_mix[i][6]);
          reg_mix[i][7] = fmaf(sc, v3.y, reg_mix[i][7]);
        }
      }
    } else {
      float os = expf(max_score - score);
      denom = fmaf(denom, os, 1.0f);
      max_score = score;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv[i].w));
        if constexpr (kSmemMix) {
          float4 m0 = sm_f4[(2 * i) * kThreads + tid];
          float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
          sm_f4[(2 * i) * kThreads + tid] =
              make_float4(fmaf(os, m0.x, v0.x), fmaf(os, m0.y, v0.y), fmaf(os, m0.z, v1.x), fmaf(os, m0.w, v1.y));
          sm_f4[(2 * i + 1) * kThreads + tid] =
              make_float4(fmaf(os, m1.x, v2.x), fmaf(os, m1.y, v2.y), fmaf(os, m1.z, v3.x), fmaf(os, m1.w, v3.y));
        } else {
          reg_mix[i][0] = fmaf(os, reg_mix[i][0], v0.x);
          reg_mix[i][1] = fmaf(os, reg_mix[i][1], v0.y);
          reg_mix[i][2] = fmaf(os, reg_mix[i][2], v1.x);
          reg_mix[i][3] = fmaf(os, reg_mix[i][3], v1.y);
          reg_mix[i][4] = fmaf(os, reg_mix[i][4], v2.x);
          reg_mix[i][5] = fmaf(os, reg_mix[i][5], v2.y);
          reg_mix[i][6] = fmaf(os, reg_mix[i][6], v3.x);
          reg_mix[i][7] = fmaf(os, reg_mix[i][7], v3.y);
        }
      }
    }
  }

  // Final prefix row
  {
    uint4 pv[kIters];
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      pv[i] = get_prefix_u4(i);
    float score = score_row(pv);
    float out_ssq = 0.0f;
    if (score <= max_score) {
      float sc = expf(score - max_score);
      denom += sc;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].w));
        if constexpr (kSmemMix) {
          float4 m0 = sm_f4[(2 * i) * kThreads + tid];
          float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
          m0 = make_float4(fmaf(sc, v0.x, m0.x), fmaf(sc, v0.y, m0.y), fmaf(sc, v1.x, m0.z), fmaf(sc, v1.y, m0.w));
          m1 = make_float4(fmaf(sc, v2.x, m1.x), fmaf(sc, v2.y, m1.y), fmaf(sc, v3.x, m1.z), fmaf(sc, v3.y, m1.w));
          sm_f4[(2 * i) * kThreads + tid] = m0;
          sm_f4[(2 * i + 1) * kThreads + tid] = m1;
          out_ssq += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z +
                     m1.w * m1.w;
        } else {
          reg_mix[i][0] = fmaf(sc, v0.x, reg_mix[i][0]);
          reg_mix[i][1] = fmaf(sc, v0.y, reg_mix[i][1]);
          reg_mix[i][2] = fmaf(sc, v1.x, reg_mix[i][2]);
          reg_mix[i][3] = fmaf(sc, v1.y, reg_mix[i][3]);
          reg_mix[i][4] = fmaf(sc, v2.x, reg_mix[i][4]);
          reg_mix[i][5] = fmaf(sc, v2.y, reg_mix[i][5]);
          reg_mix[i][6] = fmaf(sc, v3.x, reg_mix[i][6]);
          reg_mix[i][7] = fmaf(sc, v3.y, reg_mix[i][7]);
#pragma unroll
          for (int k = 0; k < 8; ++k)
            out_ssq += reg_mix[i][k] * reg_mix[i][k];
        }
      }
    } else {
      float os = expf(max_score - score);
      denom = fmaf(denom, os, 1.0f);
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].x));
        float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].y));
        float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].z));
        float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].w));
        if constexpr (kSmemMix) {
          float4 m0 = sm_f4[(2 * i) * kThreads + tid];
          float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
          m0 = make_float4(fmaf(os, m0.x, v0.x), fmaf(os, m0.y, v0.y), fmaf(os, m0.z, v1.x), fmaf(os, m0.w, v1.y));
          m1 = make_float4(fmaf(os, m1.x, v2.x), fmaf(os, m1.y, v2.y), fmaf(os, m1.z, v3.x), fmaf(os, m1.w, v3.y));
          sm_f4[(2 * i) * kThreads + tid] = m0;
          sm_f4[(2 * i + 1) * kThreads + tid] = m1;
          out_ssq += m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z +
                     m1.w * m1.w;
        } else {
          reg_mix[i][0] = fmaf(os, reg_mix[i][0], v0.x);
          reg_mix[i][1] = fmaf(os, reg_mix[i][1], v0.y);
          reg_mix[i][2] = fmaf(os, reg_mix[i][2], v1.x);
          reg_mix[i][3] = fmaf(os, reg_mix[i][3], v1.y);
          reg_mix[i][4] = fmaf(os, reg_mix[i][4], v2.x);
          reg_mix[i][5] = fmaf(os, reg_mix[i][5], v2.y);
          reg_mix[i][6] = fmaf(os, reg_mix[i][6], v3.x);
          reg_mix[i][7] = fmaf(os, reg_mix[i][7], v3.y);
#pragma unroll
          for (int k = 0; k < 8; ++k)
            out_ssq += reg_mix[i][k] * reg_mix[i][k];
        }
      }
    }
    float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(out_ssq, sm_red, flip) * kInvH + p.eps * denom * denom);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      float2 w0, w1, w2, w3;
      if constexpr (kOutWeightFP32) {
        float4 wf0 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx);
        float4 wf1 = *reinterpret_cast<const float4*>(p.out_weight_fp32 + idx + 4);
        w0 = make_float2(wf0.x, wf0.y);
        w1 = make_float2(wf0.z, wf0.w);
        w2 = make_float2(wf1.x, wf1.y);
        w3 = make_float2(wf1.z, wf1.w);
      } else {
        uint4 wu = ld_u4_ca(p.out_weight_bf16 + idx);
        w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.x));
        w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.y));
        w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.z));
        w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu.w));
      }
      uint4 out_u;
      if constexpr (kSmemMix) {
        float4 m0 = sm_f4[(2 * i) * kThreads + tid];
        float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
        __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(m0.x * out_inv * w0.x, m0.y * out_inv * w0.y));
        __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(m0.z * out_inv * w1.x, m0.w * out_inv * w1.y));
        __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(m1.x * out_inv * w2.x, m1.y * out_inv * w2.y));
        __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(m1.z * out_inv * w3.x, m1.w * out_inv * w3.y));
        out_u.x = *reinterpret_cast<const uint32_t*>(&b0);
        out_u.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_u.z = *reinterpret_cast<const uint32_t*>(&b2);
        out_u.w = *reinterpret_cast<const uint32_t*>(&b3);
      } else {
        __nv_bfloat162 b0 =
            __float22bfloat162_rn(make_float2(reg_mix[i][0] * out_inv * w0.x, reg_mix[i][1] * out_inv * w0.y));
        __nv_bfloat162 b1 =
            __float22bfloat162_rn(make_float2(reg_mix[i][2] * out_inv * w1.x, reg_mix[i][3] * out_inv * w1.y));
        __nv_bfloat162 b2 =
            __float22bfloat162_rn(make_float2(reg_mix[i][4] * out_inv * w2.x, reg_mix[i][5] * out_inv * w2.y));
        __nv_bfloat162 b3 =
            __float22bfloat162_rn(make_float2(reg_mix[i][6] * out_inv * w3.x, reg_mix[i][7] * out_inv * w3.y));
        out_u.x = *reinterpret_cast<const uint32_t*>(&b0);
        out_u.y = *reinterpret_cast<const uint32_t*>(&b1);
        out_u.z = *reinterpret_cast<const uint32_t*>(&b2);
        out_u.w = *reinterpret_cast<const uint32_t*>(&b3);
      }
      st_u4(o_row + idx, out_u);
    }
  }
}

// ============================================================================
// REGIME 4 (384 < T <= 468, kPipe=true) & REGIME 5 (T > 624, kPipe=false):
// 128-thread (2x64 SIMD-aligned, kIters=7 exact) float4-SOA SMEM-mixed TC
// kernel with streaming ld/st.global.cs, register-cached cw_u4[7], and late
// out_weight prefetch overlapping the final out_ssq reduction (after cw/rv
// registers are dead). Zero local spills, zero private memory.
// ============================================================================
template <bool kPipe, bool kHasDelta, bool kWriteBank, bool kOutWeightFP32>
__global__ void attn_res_tc_128_smem_kernel(const __grid_constant__ AttnResPpuParams p) {
  constexpr int kThreads = 128;
  constexpr int kIters = kVecU4 / kThreads;  // 7 exact
  constexpr int kWarps = kThreads / 32;      // 4 warps = 2 SIMD64 waves

  const int64_t t = static_cast<int64_t>(blockIdx.x);
  if (t >= p.T) return;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;
  const bool is_diag = (tid4 == (gid >> 1));
  const bool is_odd = (gid & 1) != 0;

  extern __shared__ __align__(16) char smem_raw[];
  float4* sm_f4 = reinterpret_cast<float4*>(smem_raw);
  __shared__ float sm_red[4 * kWarps];
  int flip = 0;

  __nv_bfloat16* bank_t = p.bank + t * p.stride_bm;
  const __nv_bfloat16* p_row = p.prefix + t * p.stride_pm;
  __nv_bfloat16* o_row = p.out + t * p.stride_om;

  auto load_bank = [&](int r, uint4 dst[kIters]) {
    const __nv_bfloat16* rp = bank_t + static_cast<int64_t>(r) * p.stride_bb;
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      dst[i] = ld_u4_cs(rp + (tid + i * kThreads) * 8);
  };
  auto load_prefix = [&](uint4 dst[kIters]) {
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      uint4 pv = ld_u4_cs(p_row + idx);
      if constexpr (kHasDelta) {
        pv = add_u4_bf16(pv, ld_u4_cs(p.delta + t * p.stride_dm + idx));
        st_u4_cs(p.prefix_out + t * p.stride_pom + idx, pv);
      }
      if constexpr (kWriteBank) {
        st_u4_cs(bank_t + static_cast<int64_t>(p.nvb) * p.stride_bb + idx, pv);
      }
      dst[i] = pv;
    }
  };

  if (p.nvb == 0) {
    uint4 pv[kIters];
    load_prefix(pv);
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      mma_m16n8k16(d_top, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].x, pv[i].z);
      mma_m16n8k16(d_bot, pv[i].x, pv[i].y, pv[i].z, pv[i].w, pv[i].y, pv[i].w);
    }
    float ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(ssq, sm_red, flip) * kInvH + p.eps);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      const int idx = (tid + i * kThreads) * 8;
      float w[8], m[8];
      load_out_weight_8<kOutWeightFP32>(p, idx, w);
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&pv[i].w));
      m[0] = f0.x;
      m[1] = f0.y;
      m[2] = f1.x;
      m[3] = f1.y;
      m[4] = f2.x;
      m[5] = f2.y;
      m[6] = f3.x;
      m[7] = f3.y;
      st_u4_cs(o_row + idx, norm_pack_8(m, w, out_inv));
    }
    return;
  }

  uint4 cw_u4[kIters];
#pragma unroll
  for (int i = 0; i < kIters; ++i)
    cw_u4[i] = ld_u4_ca(p.cw + (tid + i * kThreads) * 8);

  auto tc_stats = [&](const uint4 rv[kIters], float& ssq, float& dot) {
    float4 d_top = make_float4(0, 0, 0, 0), d_bot = make_float4(0, 0, 0, 0);
    float4 e_top = make_float4(0, 0, 0, 0), e_bot = make_float4(0, 0, 0, 0);
#pragma unroll
    for (int i = 0; i < kIters; ++i) {
      uint4 v = rv[i], c = cw_u4[i];
      mma_m16n8k16(d_top, v.x, v.y, v.z, v.w, v.x, v.z);
      mma_m16n8k16(d_bot, v.x, v.y, v.z, v.w, v.y, v.w);
      mma_m16n8k16(e_top, v.x, v.y, v.z, v.w, c.x, c.z);
      mma_m16n8k16(e_bot, v.x, v.y, v.z, v.w, c.y, c.w);
    }
    ssq = is_diag ? (is_odd ? (d_top.y + d_bot.w) : (d_top.x + d_bot.z)) : 0.0f;
    dot = is_diag ? (is_odd ? (e_top.y + e_bot.w) : (e_top.x + e_bot.z)) : 0.0f;
  };

  auto init_sm = [&](int i, uint4 rv_i) {
    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.y));
    float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.z));
    float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.w));
    sm_f4[(2 * i) * kThreads + tid] = make_float4(v0.x, v0.y, v1.x, v1.y);
    sm_f4[(2 * i + 1) * kThreads + tid] = make_float4(v2.x, v2.y, v3.x, v3.y);
  };

  auto accum_sm_sc = [&](int i, uint4 rv_i, float sc, float* out_ssq_ptr) {
    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.y));
    float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.z));
    float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.w));
    float4 m0 = sm_f4[(2 * i) * kThreads + tid];
    float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
    m0 = make_float4(fmaf(sc, v0.x, m0.x), fmaf(sc, v0.y, m0.y), fmaf(sc, v1.x, m0.z), fmaf(sc, v1.y, m0.w));
    m1 = make_float4(fmaf(sc, v2.x, m1.x), fmaf(sc, v2.y, m1.y), fmaf(sc, v3.x, m1.z), fmaf(sc, v3.y, m1.w));
    sm_f4[(2 * i) * kThreads + tid] = m0;
    sm_f4[(2 * i + 1) * kThreads + tid] = m1;
    if (out_ssq_ptr != nullptr) {
      *out_ssq_ptr +=
          m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w;
    }
  };

  auto accum_sm_os = [&](int i, uint4 rv_i, float os, float* out_ssq_ptr) {
    float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.x));
    float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.y));
    float2 v2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.z));
    float2 v3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rv_i.w));
    float4 m0 = sm_f4[(2 * i) * kThreads + tid];
    float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
    m0 = make_float4(fmaf(os, m0.x, v0.x), fmaf(os, m0.y, v0.y), fmaf(os, m0.z, v1.x), fmaf(os, m0.w, v1.y));
    m1 = make_float4(fmaf(os, m1.x, v2.x), fmaf(os, m1.y, v2.y), fmaf(os, m1.z, v3.x), fmaf(os, m1.w, v3.y));
    sm_f4[(2 * i) * kThreads + tid] = m0;
    sm_f4[(2 * i + 1) * kThreads + tid] = m1;
    if (out_ssq_ptr != nullptr) {
      *out_ssq_ptr +=
          m0.x * m0.x + m0.y * m0.y + m0.z * m0.z + m0.w * m0.w + m1.x * m1.x + m1.y * m1.y + m1.z * m1.z + m1.w * m1.w;
    }
  };

  float max_score, denom;
  float out_ssq = 0.0f;
  if constexpr (kPipe) {
    uint4 cur_rv[kIters];
    load_bank(0, cur_rv);
    {
      float ssq, dot, t_ssq, t_dot;
      tc_stats(cur_rv, ssq, dot);
      uint4 nxt_rv[kIters];
      if (p.nvb > 1)
        load_bank(1, nxt_rv);
      else
        load_prefix(nxt_rv);
      block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
      max_score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
      denom = 1.0f;
#pragma unroll
      for (int i = 0; i < kIters; ++i) {
        init_sm(i, cur_rv[i]);
        cur_rv[i] = nxt_rv[i];
      }
    }
    for (int r = 1; r < p.nvb; ++r) {
      float ssq, dot, t_ssq, t_dot;
      tc_stats(cur_rv, ssq, dot);
      uint4 nxt_rv[kIters];
      if (r + 1 < p.nvb)
        load_bank(r + 1, nxt_rv);
      else
        load_prefix(nxt_rv);
      block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
      float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
      if (score <= max_score) {
        float sc = expf(score - max_score);
        denom += sc;
#pragma unroll
        for (int i = 0; i < kIters; ++i) {
          accum_sm_sc(i, cur_rv[i], sc, nullptr);
          cur_rv[i] = nxt_rv[i];
        }
      } else {
        float os = expf(max_score - score);
        denom = fmaf(denom, os, 1.0f);
        max_score = score;
#pragma unroll
        for (int i = 0; i < kIters; ++i) {
          accum_sm_os(i, cur_rv[i], os, nullptr);
          cur_rv[i] = nxt_rv[i];
        }
      }
    }
    float ssq, dot, t_ssq, t_dot;
    tc_stats(cur_rv, ssq, dot);
    block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
    float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
    if (score <= max_score) {
      float sc = expf(score - max_score);
      denom += sc;
#pragma unroll
      for (int i = 0; i < kIters; ++i)
        accum_sm_sc(i, cur_rv[i], sc, &out_ssq);
    } else {
      float os = expf(max_score - score);
      denom = fmaf(denom, os, 1.0f);
#pragma unroll
      for (int i = 0; i < kIters; ++i)
        accum_sm_os(i, cur_rv[i], os, &out_ssq);
    }
  } else {
    {
      uint4 rv[kIters];
      load_bank(0, rv);
      float ssq, dot, t_ssq, t_dot;
      tc_stats(rv, ssq, dot);
      block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
      max_score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
      denom = 1.0f;
#pragma unroll
      for (int i = 0; i < kIters; ++i)
        init_sm(i, rv[i]);
    }
    for (int r = 1; r < p.nvb; ++r) {
      uint4 rv[kIters];
      load_bank(r, rv);
      float ssq, dot, t_ssq, t_dot;
      tc_stats(rv, ssq, dot);
      block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
      float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
      if (score <= max_score) {
        float sc = expf(score - max_score);
        denom += sc;
#pragma unroll
        for (int i = 0; i < kIters; ++i)
          accum_sm_sc(i, rv[i], sc, nullptr);
      } else {
        float os = expf(max_score - score);
        denom = fmaf(denom, os, 1.0f);
        max_score = score;
#pragma unroll
        for (int i = 0; i < kIters; ++i)
          accum_sm_os(i, rv[i], os, nullptr);
      }
    }
    {
      uint4 rv[kIters];
      load_prefix(rv);
      float ssq, dot, t_ssq, t_dot;
      tc_stats(rv, ssq, dot);
      block_reduce_2_1sync<kWarps>(ssq, dot, sm_red, flip, t_ssq, t_dot);
      float score = t_dot * rsqrtf(t_ssq * kInvH + p.eps);
      if (score <= max_score) {
        float sc = expf(score - max_score);
        denom += sc;
#pragma unroll
        for (int i = 0; i < kIters; ++i)
          accum_sm_sc(i, rv[i], sc, &out_ssq);
      } else {
        float os = expf(max_score - score);
        denom = fmaf(denom, os, 1.0f);
#pragma unroll
        for (int i = 0; i < kIters; ++i)
          accum_sm_os(i, rv[i], os, &out_ssq);
      }
    }
  }

  // cw_u4 and cur_rv/rv are dead; prefetch BF16 out_weight during final out_ssq reduction.
  uint4 wu_bf16[kOutWeightFP32 ? 1 : kIters];
  if constexpr (!kOutWeightFP32) {
#pragma unroll
    for (int i = 0; i < kIters; ++i)
      wu_bf16[i] = ld_u4_ca(p.out_weight_bf16 + (tid + i * kThreads) * 8);
  }
  float out_inv = rsqrtf(block_reduce_1_1sync<kWarps>(out_ssq, sm_red, flip) * kInvH + p.eps * denom * denom);
#pragma unroll
  for (int i = 0; i < kIters; ++i) {
    const int idx = (tid + i * kThreads) * 8;
    float w[8], m[8];
    float4 m0 = sm_f4[(2 * i) * kThreads + tid];
    float4 m1 = sm_f4[(2 * i + 1) * kThreads + tid];
    m[0] = m0.x;
    m[1] = m0.y;
    m[2] = m0.z;
    m[3] = m0.w;
    m[4] = m1.x;
    m[5] = m1.y;
    m[6] = m1.z;
    m[7] = m1.w;
    if constexpr (kOutWeightFP32) {
      load_out_weight_8<true>(p, idx, w);
    } else {
      float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].x));
      float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].y));
      float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].z));
      float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wu_bf16[i].w));
      w[0] = f0.x;
      w[1] = f0.y;
      w[2] = f1.x;
      w[3] = f1.y;
      w[4] = f2.x;
      w[5] = f2.y;
      w[6] = f3.x;
      w[7] = f3.y;
    }
    st_u4_cs(o_row + idx, norm_pack_8(m, w, out_inv));
  }
}

void run(
    const tvm::ffi::TensorView prefix,
    const tvm::ffi::TensorView delta,
    const tvm::ffi::TensorView prefix_out,
    const tvm::ffi::TensorView bank,
    const tvm::ffi::TensorView cw,
    const tvm::ffi::TensorView out_weight,
    const tvm::ffi::TensorView out,
    int32_t nvb,
    double eps,
    bool has_delta,
    bool write_bank) {
  using namespace host;

  RuntimeCheck(
      prefix.ndim() == 2 && bank.ndim() == 3 && out.ndim() == 2 && cw.ndim() == 1 && out_weight.ndim() == 1,
      "attn_res_ppu: invalid tensor ranks");
  const auto dev = prefix.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && bank.device().device_type == kDLCUDA && bank.device().device_id == dev.device_id &&
          cw.device().device_type == kDLCUDA && cw.device().device_id == dev.device_id &&
          out_weight.device().device_type == kDLCUDA && out_weight.device().device_id == dev.device_id &&
          out.device().device_type == kDLCUDA && out.device().device_id == dev.device_id,
      "attn_res_ppu: all tensors must be on the same CUDA device");
  const bool ow_fp32 = (out_weight.dtype().code == kDLFloat && out_weight.dtype().bits == 32);
  RuntimeCheck(
      is_type<bf16_t>(prefix.dtype()) && is_type<bf16_t>(bank.dtype()) && is_type<bf16_t>(cw.dtype()) &&
          is_type<bf16_t>(out.dtype()) && (ow_fp32 || is_type<bf16_t>(out_weight.dtype())),
      "attn_res_ppu: invalid tensor dtypes");
  RuntimeCheck(
      cw.size(0) == kH && cw.is_contiguous() && out_weight.size(0) == kH && out_weight.is_contiguous(),
      "attn_res_ppu: cw and out_weight must be contiguous [7168]");

  const int64_t T64 = prefix.size(0);
  RuntimeCheck(T64 >= 0 && T64 <= INT32_MAX, "attn_res_ppu: invalid T");
  const int32_t T = static_cast<int32_t>(T64);
  if (T == 0) return;

  RuntimeCheck(std::isfinite(eps) && eps >= 0.0, "attn_res_ppu: eps must be finite and >= 0");
  RuntimeCheck(
      prefix.size(1) == kH && out.size(0) == T && out.size(1) == kH,
      "attn_res_ppu: hidden_size must be 7168 and out must match [T, 7168]");
  RuntimeCheck(nvb >= 0, "attn_res_ppu: nvb must be >= 0");
  const int64_t req_bank_rows = static_cast<int64_t>(nvb) + (write_bank ? 1 : 0);
  RuntimeCheck(
      bank.size(0) >= T64 && bank.size(1) >= req_bank_rows && bank.size(2) == kH,
      "attn_res_ppu: bank shape out of bounds for T/nvb/write_bank");
  RuntimeCheck(
      prefix.stride(1) == 1 && bank.stride(2) == 1 && out.stride(1) == 1, "attn_res_ppu: inner dim must be contiguous");

  auto check_ptr_16b = [](const void* ptr, const char* msg) {
    RuntimeCheck(ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % 16u) == 0u, msg);
  };
  auto span_bytes_2d = [](int64_t rows, int64_t row_stride, size_t elem_bytes) -> size_t {
    RuntimeCheck(
        row_stride >= 0 && (row_stride % 8) == 0,
        "attn_res_ppu: 2D row stride must be non-negative and divisible by 8");
    RuntimeCheck(rows <= 1 || row_stride <= (INT64_MAX - kH) / (rows - 1), "attn_res_ppu: 2D tensor stride overflow");
    const int64_t elem_span = (rows > 1 ? (rows - 1) * row_stride : 0) + kH;
    RuntimeCheck(
        static_cast<uint64_t>(elem_span) <= (static_cast<uint64_t>(UINTPTR_MAX) / elem_bytes),
        "attn_res_ppu: 2D tensor byte span overflow");
    return static_cast<size_t>(elem_span) * elem_bytes;
  };
  auto ranges_overlap = [](const void* p1, size_t b1, const void* p2, size_t b2) -> bool {
    if (b1 == 0 || b2 == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
    return (a0 < b0) ? ((b0 - a0) < b1) : ((a0 - b0) < b2);
  };

  check_ptr_16b(prefix.data_ptr(), "attn_res_ppu: prefix must be non-null and 16B-aligned");
  check_ptr_16b(cw.data_ptr(), "attn_res_ppu: cw must be non-null and 16B-aligned");
  check_ptr_16b(out_weight.data_ptr(), "attn_res_ppu: out_weight must be non-null and 16B-aligned");
  check_ptr_16b(out.data_ptr(), "attn_res_ppu: out must be non-null and 16B-aligned");

  const size_t prefix_bytes = span_bytes_2d(T64, prefix.stride(0), sizeof(__nv_bfloat16));
  const size_t out_bytes = span_bytes_2d(T64, out.stride(0), sizeof(__nv_bfloat16));
  RuntimeCheck(T64 <= 1 || out.stride(0) >= kH, "attn_res_ppu: out rows must not overlap");
  const size_t cw_bytes = static_cast<size_t>(kH) * sizeof(__nv_bfloat16);
  const size_t ow_bytes = static_cast<size_t>(kH) * (ow_fp32 ? sizeof(float) : sizeof(__nv_bfloat16));

  size_t bank_bytes = 0;
  if (req_bank_rows > 0) {
    check_ptr_16b(bank.data_ptr(), "attn_res_ppu: bank must be non-null and 16B-aligned");
    const int64_t sb0 = bank.stride(0);
    const int64_t sb1 = bank.stride(1);
    RuntimeCheck(
        sb0 >= 0 && sb1 >= 0 && (sb0 % 8) == 0 && (sb1 % 8) == 0,
        "attn_res_ppu: bank strides must be non-negative and divisible by 8");
    if (write_bank) {
      RuntimeCheck(
          req_bank_rows <= 1 || sb1 >= kH, "attn_res_ppu: bank block rows must not overlap when write_bank=true");
      if (T64 > 1) {
        RuntimeCheck(
            sb1 <= INT64_MAX / req_bank_rows && sb0 >= req_bank_rows * sb1,
            "attn_res_ppu: bank token rows must not overlap when write_bank=true");
      }
    }
    RuntimeCheck(
        req_bank_rows <= 1 || sb1 <= (INT64_MAX - kH) / (req_bank_rows - 1),
        "attn_res_ppu: bank inner stride overflow");
    const int64_t inner_span = (req_bank_rows > 1 ? (req_bank_rows - 1) * sb1 : 0) + kH;
    RuntimeCheck(T64 <= 1 || sb0 <= (INT64_MAX - inner_span) / (T64 - 1), "attn_res_ppu: bank outer stride overflow");
    const int64_t bank_elem_span = (T64 > 1 ? (T64 - 1) * sb0 : 0) + inner_span;
    RuntimeCheck(
        static_cast<uint64_t>(bank_elem_span) <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(__nv_bfloat16)),
        "attn_res_ppu: bank byte span overflow");
    bank_bytes = static_cast<size_t>(bank_elem_span) * sizeof(__nv_bfloat16);
  }

  size_t delta_bytes = 0;
  size_t prefix_out_bytes = 0;
  if (has_delta) {
    RuntimeCheck(
        delta.ndim() == 2 && prefix_out.ndim() == 2 && delta.device().device_type == kDLCUDA &&
            delta.device().device_id == dev.device_id && prefix_out.device().device_type == kDLCUDA &&
            prefix_out.device().device_id == dev.device_id && is_type<bf16_t>(delta.dtype()) &&
            is_type<bf16_t>(prefix_out.dtype()) && delta.size(0) == T && delta.size(1) == kH &&
            prefix_out.size(0) == T && prefix_out.size(1) == kH && delta.stride(1) == 1 && prefix_out.stride(1) == 1,
        "attn_res_ppu: delta/prefix_out must be contiguous-inner BF16 [T, 7168] on same CUDA device");
    check_ptr_16b(delta.data_ptr(), "attn_res_ppu: delta must be non-null and 16B-aligned");
    check_ptr_16b(prefix_out.data_ptr(), "attn_res_ppu: prefix_out must be non-null and 16B-aligned");
    delta_bytes = span_bytes_2d(T64, delta.stride(0), sizeof(__nv_bfloat16));
    prefix_out_bytes = span_bytes_2d(T64, prefix_out.stride(0), sizeof(__nv_bfloat16));
    RuntimeCheck(T64 <= 1 || prefix_out.stride(0) >= kH, "attn_res_ppu: prefix_out rows must not overlap");
  }

  // Enforce strict __restrict__ non-aliasing for all writable buffers.
  RuntimeCheck(
      !ranges_overlap(out.data_ptr(), out_bytes, prefix.data_ptr(), prefix_bytes) &&
          !ranges_overlap(out.data_ptr(), out_bytes, cw.data_ptr(), cw_bytes) &&
          !ranges_overlap(out.data_ptr(), out_bytes, out_weight.data_ptr(), ow_bytes) &&
          !ranges_overlap(out.data_ptr(), out_bytes, bank.data_ptr(), bank_bytes),
      "attn_res_ppu: out must not alias prefix/cw/out_weight/bank");
  if (has_delta) {
    RuntimeCheck(
        !ranges_overlap(out.data_ptr(), out_bytes, delta.data_ptr(), delta_bytes) &&
            !ranges_overlap(out.data_ptr(), out_bytes, prefix_out.data_ptr(), prefix_out_bytes) &&
            !ranges_overlap(prefix_out.data_ptr(), prefix_out_bytes, prefix.data_ptr(), prefix_bytes) &&
            !ranges_overlap(prefix_out.data_ptr(), prefix_out_bytes, delta.data_ptr(), delta_bytes) &&
            !ranges_overlap(prefix_out.data_ptr(), prefix_out_bytes, cw.data_ptr(), cw_bytes) &&
            !ranges_overlap(prefix_out.data_ptr(), prefix_out_bytes, out_weight.data_ptr(), ow_bytes) &&
            !ranges_overlap(prefix_out.data_ptr(), prefix_out_bytes, bank.data_ptr(), bank_bytes),
        "attn_res_ppu: prefix_out/out must not alias other active buffers");
  }
  if (write_bank) {
    RuntimeCheck(
        !ranges_overlap(bank.data_ptr(), bank_bytes, prefix.data_ptr(), prefix_bytes) &&
            !ranges_overlap(bank.data_ptr(), bank_bytes, cw.data_ptr(), cw_bytes) &&
            !ranges_overlap(bank.data_ptr(), bank_bytes, out_weight.data_ptr(), ow_bytes) &&
            (!has_delta || !ranges_overlap(bank.data_ptr(), bank_bytes, delta.data_ptr(), delta_bytes)),
        "attn_res_ppu: bank must not alias input buffers when write_bank=true");
  }

  AttnResPpuParams p{};
  p.prefix = static_cast<const __nv_bfloat16*>(prefix.data_ptr());
  p.delta = has_delta ? static_cast<const __nv_bfloat16*>(delta.data_ptr()) : nullptr;
  p.prefix_out = has_delta ? static_cast<__nv_bfloat16*>(prefix_out.data_ptr()) : nullptr;
  p.bank = static_cast<__nv_bfloat16*>(bank.data_ptr());
  p.cw = static_cast<const __nv_bfloat16*>(cw.data_ptr());
  p.out_weight_bf16 = ow_fp32 ? nullptr : static_cast<const __nv_bfloat16*>(out_weight.data_ptr());
  p.out_weight_fp32 = ow_fp32 ? static_cast<const float*>(out_weight.data_ptr()) : nullptr;
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.stride_pm = prefix.stride(0);
  p.stride_dm = has_delta ? delta.stride(0) : 0;
  p.stride_pom = has_delta ? prefix_out.stride(0) : 0;
  p.stride_bm = bank.stride(0);
  p.stride_bb = bank.stride(1);
  p.stride_om = out.stride(0);
  p.T = T;
  p.nvb = nvb;
  p.eps = static_cast<float>(eps);

  auto dispatch = [&](auto tag_hd, auto tag_wb, auto tag_fp32) {
    constexpr bool kHD = decltype(tag_hd)::value;
    constexpr bool kWB = decltype(tag_wb)::value;
    constexpr bool kOW32 = decltype(tag_fp32)::value;
    if (T <= 128) {
      LaunchKernel(T, 224, dev)(attn_res_tc_reg_pipe_kernel<224, kHD, kWB, kOW32>, p);
    } else if (T <= 195) {
      LaunchKernel(T, 224, dev)(attn_res_tc_scoped_kernel<224, false, false, kHD, kWB, kOW32>, p);
    } else if (T <= 384) {
      LaunchKernel(T, 128, dev, kH * sizeof(float))(attn_res_tc_scoped_kernel<128, true, false, kHD, kWB, kOW32>, p);
    } else if (T <= 468) {
      LaunchKernel(T, 128, dev, kH * sizeof(float))(attn_res_tc_128_smem_kernel<true, kHD, kWB, kOW32>, p);
    } else if (T <= 624) {
      LaunchKernel(T, 224, dev, kH * sizeof(float))(attn_res_tc_scoped_kernel<224, true, true, kHD, kWB, kOW32>, p);
    } else {
      LaunchKernel(T, 128, dev, kH * sizeof(float))(attn_res_tc_128_smem_kernel<false, kHD, kWB, kOW32>, p);
    }
  };

  auto dispatch_flags = [&](auto tag_fp32) {
    if (!has_delta && !write_bank)
      dispatch(std::false_type{}, std::false_type{}, tag_fp32);
    else if (has_delta && !write_bank)
      dispatch(std::true_type{}, std::false_type{}, tag_fp32);
    else if (!has_delta && write_bank)
      dispatch(std::false_type{}, std::true_type{}, tag_fp32);
    else
      dispatch(std::true_type{}, std::true_type{}, tag_fp32);
  };

  if (ow_fp32)
    dispatch_flags(std::true_type{});
  else
    dispatch_flags(std::false_type{});
}

}  // namespace sglang::attn_res_ppu

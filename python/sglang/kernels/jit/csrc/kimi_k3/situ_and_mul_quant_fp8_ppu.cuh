// SPDX-License-Identifier: Apache-2.0
// Fused SiTU (SoftCap-GLU) + Dynamic Per-Token FP8 E4M3 Quantization CUDA JIT kernel.
//
// Eliminates the intermediate [M, I] BF16 HBM write/read round-trip between
// `situ_and_mul` and `sglang_per_token_quant_fp8` (e.g. Kimi-K3 shared_experts
// and dense MLP down_proj input), matching the exact SiTU activation math
// (beta * tanh(gate / beta) * sigmoid(gate) * linear_beta * tanh(up / linear_beta))
// and per-token FP8 E4M3 scaling/rounding semantics of `per_token_quant_fp8.cuh`.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace sglang::situ_and_mul_quant_fp8_ppu {

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float exact_div_e4m3_max_f32(float x) {
#if defined(__HGGC_ARCH__)
  return static_cast<float>(static_cast<double>(x) * (1.0 / static_cast<double>(kFp8E4M3Max)));
#else
  return x / kFp8E4M3Max;
#endif
}

__device__ __forceinline__ float exact_rcp_f32(float s) {
#if defined(__HGGC_ARCH__)
  return static_cast<float>(1.0 / static_cast<double>(s));
#else
  return 1.0f / s;
#endif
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

__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(ptr) = v;
#endif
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

inline bool ranges_overlap(const void* p1, size_t b1, const void* p2, size_t b2) {
  if (b1 == 0 || b2 == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
  return (a0 < b0) ? ((b0 - a0) < b1) : ((a0 - b0) < b2);
}

__device__ __forceinline__ float situ_tanhf(float x) {
#if defined(__HGGC_ARCH__)
  return __ppu_tanhf(x);
#else
  return tanhf(x);
#endif
}

__device__ __forceinline__ float situ_sigmoidf(float x) {
#if defined(__HGGC_ARCH__)
  return __ppu_sgmdf(x);
#else
  return 1.0f / (1.0f + expf(-x));
#endif
}

template <bool kHasLinearBeta>
__device__ __forceinline__ float
situ_activate(float g, float u, float beta, float inv_beta, float linear_beta, float inv_linear_beta) {
  const float gate_out = beta * situ_tanhf(g * inv_beta) * situ_sigmoidf(g);
  float up_out;
  if constexpr (kHasLinearBeta) {
    up_out = linear_beta * situ_tanhf(u * inv_linear_beta);
  } else {
    up_out = u;
  }
  return gate_out * up_out;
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

__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float val_a, float val_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(val_b), "f"(val_a));
  return packed;
#else
  if (!isnan(val_a)) {
    val_a = fmaxf(fminf(val_a, kFp8E4M3Max), -kFp8E4M3Max);
  }
  if (!isnan(val_b)) {
    val_b = fmaxf(fminf(val_b, kFp8E4M3Max), -kFp8E4M3Max);
  }
  __nv_fp8_e4m3 fa(val_a);
  __nv_fp8_e4m3 fb(val_b);
  uint8_t ba = *reinterpret_cast<const uint8_t*>(&fa);
  uint8_t bb = *reinterpret_cast<const uint8_t*>(&fb);
  return static_cast<uint16_t>(ba) | (static_cast<uint16_t>(bb) << 8);
#endif
}

template <bool kHasLinearBeta>
__device__ __forceinline__ uint4 compute_situ_u4(
    uint4 g_raw,
    uint4 u_raw,
    float beta,
    float inv_beta,
    float linear_beta,
    float inv_linear_beta,
    uint32_t& max_bits) {
  const __nv_bfloat162 gp0 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.x);
  const __nv_bfloat162 gp1 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.y);
  const __nv_bfloat162 gp2 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.z);
  const __nv_bfloat162 gp3 = *reinterpret_cast<const __nv_bfloat162*>(&g_raw.w);

  const __nv_bfloat162 up0 = *reinterpret_cast<const __nv_bfloat162*>(&u_raw.x);
  const __nv_bfloat162 up1 = *reinterpret_cast<const __nv_bfloat162*>(&u_raw.y);
  const __nv_bfloat162 up2 = *reinterpret_cast<const __nv_bfloat162*>(&u_raw.z);
  const __nv_bfloat162 up3 = *reinterpret_cast<const __nv_bfloat162*>(&u_raw.w);

  const uint32_t b0 = pack_bf16x2_bits(
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp0.x), __bfloat162float(up0.x), beta, inv_beta, linear_beta, inv_linear_beta),
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp0.y), __bfloat162float(up0.y), beta, inv_beta, linear_beta, inv_linear_beta));
  const uint32_t b1 = pack_bf16x2_bits(
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp1.x), __bfloat162float(up1.x), beta, inv_beta, linear_beta, inv_linear_beta),
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp1.y), __bfloat162float(up1.y), beta, inv_beta, linear_beta, inv_linear_beta));
  const uint32_t b2 = pack_bf16x2_bits(
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp2.x), __bfloat162float(up2.x), beta, inv_beta, linear_beta, inv_linear_beta),
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp2.y), __bfloat162float(up2.y), beta, inv_beta, linear_beta, inv_linear_beta));
  const uint32_t b3 = pack_bf16x2_bits(
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp3.x), __bfloat162float(up3.x), beta, inv_beta, linear_beta, inv_linear_beta),
      situ_activate<kHasLinearBeta>(
          __bfloat162float(gp3.y), __bfloat162float(up3.y), beta, inv_beta, linear_beta, inv_linear_beta));

  max_bits = bf16x2_abs_max_update(max_bits, b0);
  max_bits = bf16x2_abs_max_update(max_bits, b1);
  max_bits = bf16x2_abs_max_update(max_bits, b2);
  max_bits = bf16x2_abs_max_update(max_bits, b3);
  return make_uint4(b0, b1, b2, b3);
}

__device__ __forceinline__ uint2 quant_u4_bf16_to_u2_fp8(uint4 yb, float inv_scale) {
  const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&yb.x);
  const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&yb.y);
  const __nv_bfloat162 p2 = *reinterpret_cast<const __nv_bfloat162*>(&yb.z);
  const __nv_bfloat162 p3 = *reinterpret_cast<const __nv_bfloat162*>(&yb.w);

  const uint16_t q0 = cvt_f32x2_to_e4m3x2(__bfloat162float(p0.x) * inv_scale, __bfloat162float(p0.y) * inv_scale);
  const uint16_t q1 = cvt_f32x2_to_e4m3x2(__bfloat162float(p1.x) * inv_scale, __bfloat162float(p1.y) * inv_scale);
  const uint16_t q2 = cvt_f32x2_to_e4m3x2(__bfloat162float(p2.x) * inv_scale, __bfloat162float(p2.y) * inv_scale);
  const uint16_t q3 = cvt_f32x2_to_e4m3x2(__bfloat162float(p3.x) * inv_scale, __bfloat162float(p3.y) * inv_scale);

  uint2 out;
  out.x = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
  out.y = static_cast<uint32_t>(q2) | (static_cast<uint32_t>(q3) << 16);
  return out;
}

struct Params {
  const __nv_bfloat16* __restrict__ input;
  uint8_t* __restrict__ out_q;
  float* __restrict__ out_s;
  int64_t input_row_stride;
  int64_t hidden_dim;  // I (half of input last dim)
  int64_t num_tokens;
  float beta;
  float inv_beta;
  float linear_beta;
  float inv_linear_beta;
};

// ---------------------------------------------------------------------------
// Tier 1: Warp-per-row register-cached kernel for narrow I <= 1024 (I % 8 == 0).
// 4 warps/CTA = 4 tokens/CTA, zero __syncthreads(), zero SMEM.
// ---------------------------------------------------------------------------
template <bool kHasLinearBeta, int kMaxIters>
__global__ __launch_bounds__(128) void situ_and_mul_quant_fp8_warp_reg_kernel(const __grid_constant__ Params p) {
  constexpr int kWarpsPerCTA = 4;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerCTA + warp_id;
  if (row >= p.num_tokens) return;

  const int64_t num_u4 = p.hidden_dim >> 3;  // 8 BF16s per uint4
  const __nv_bfloat16* gate_ptr = p.input + row * p.input_row_stride;
  const __nv_bfloat16* up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  uint4 y_bf[kMaxIters];
  uint32_t max_bits = 0u;

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * 32 + lane;
    if (idx < num_u4) {
      const uint4 g_raw = ld_u4_cs(gate_ptr + idx * 8);
      const uint4 u_raw = ld_u4_cs(up_ptr + idx * 8);
      y_bf[it] =
          compute_situ_u4<kHasLinearBeta>(g_raw, u_raw, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, max_bits);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
  }
  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
  const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = exact_div_e4m3_max_f32(token_amax);
  const float inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * 32 + lane;
    if (idx < num_u4) {
      st_u2_cs(dst_ptr + idx * 8, quant_u4_bf16_to_u2_fp8(y_bf[it], inv_scale));
    }
  }
  if (lane == 0) {
    p.out_s[row] = scale;
  }
}

// ---------------------------------------------------------------------------
// Tier 2: CTA-per-row register-cached kernel for 1024 < I <= 8192 (I % 8 == 0).
// Covers Kimi-K3 shared_experts (I = 6144 -> kThreads=256, kExactIters=3 ->
// 12 uint32 registers/thread, zero SMEM spill, single __syncthreads()).
// ---------------------------------------------------------------------------
template <bool kHasLinearBeta, int kThreads, int kMaxIters, bool kExactFull>
__global__ __launch_bounds__(kThreads) void situ_and_mul_quant_fp8_cta_reg_kernel(const __grid_constant__ Params p) {
  constexpr int kWarps = kThreads / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_tokens) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t num_u4 = p.hidden_dim >> 3;

  const __nv_bfloat16* gate_ptr = p.input + row * p.input_row_stride;
  const __nv_bfloat16* up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  uint4 y_bf[kMaxIters];
  uint32_t max_bits = 0u;

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * kThreads + tid;
    if (kExactFull || idx < num_u4) {
      const uint4 g_raw = ld_u4_cs(gate_ptr + idx * 8);
      const uint4 u_raw = ld_u4_cs(up_ptr + idx * 8);
      y_bf[it] =
          compute_situ_u4<kHasLinearBeta>(g_raw, u_raw, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, max_bits);
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
  }

  __shared__ uint32_t smem_warp_max[kWarps];
  if (lane == 0) {
    smem_warp_max[warp_id] = max_bits;
  }
  __syncthreads();

  uint32_t block_max = smem_warp_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    block_max = bf16x2_max(block_max, smem_warp_max[w]);
  }

  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&block_max);
  const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = exact_div_e4m3_max_f32(token_amax);
  const float inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int it = 0; it < kMaxIters; ++it) {
    const int64_t idx = static_cast<int64_t>(it) * kThreads + tid;
    if (kExactFull || idx < num_u4) {
      st_u2_cs(dst_ptr + idx * 8, quant_u4_bf16_to_u2_fp8(y_bf[it], inv_scale));
    }
  }
  if (tid == 0) {
    p.out_s[row] = scale;
  }
}

// ---------------------------------------------------------------------------
// Tier 2b: Specialized 16-byte FP8 store CTA-per-row kernel for I % 16 == 0
// with exact 128-bit streaming loads + 128-bit FP8 stores (e.g. I = 4096:
// 128 threads x 2 x 16 = 4096 -> 16 uint32 regs/thread, 128 threads/CTA).
// ---------------------------------------------------------------------------
template <bool kHasLinearBeta, int kThreads, int kVec16Iters>
__global__ __launch_bounds__(kThreads) void situ_and_mul_quant_fp8_cta_vec16_kernel(const __grid_constant__ Params p) {
  constexpr int kWarps = kThreads / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_tokens) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  const __nv_bfloat16* gate_ptr = p.input + row * p.input_row_stride;
  const __nv_bfloat16* up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  uint4 y_lo[kVec16Iters];
  uint4 y_hi[kVec16Iters];
  uint32_t max_bits = 0u;

#pragma unroll
  for (int it = 0; it < kVec16Iters; ++it) {
    const int64_t base16 = (static_cast<int64_t>(it) * kThreads + tid) * 16;
    const uint4 g0 = ld_u4_cs(gate_ptr + base16);
    const uint4 g1 = ld_u4_cs(gate_ptr + base16 + 8);
    const uint4 u0 = ld_u4_cs(up_ptr + base16);
    const uint4 u1 = ld_u4_cs(up_ptr + base16 + 8);
    y_lo[it] = compute_situ_u4<kHasLinearBeta>(g0, u0, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, max_bits);
    y_hi[it] = compute_situ_u4<kHasLinearBeta>(g1, u1, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, max_bits);
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
  }

  __shared__ uint32_t smem_warp_max[kWarps];
  if (lane == 0) {
    smem_warp_max[warp_id] = max_bits;
  }
  __syncthreads();

  uint32_t block_max = smem_warp_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    block_max = bf16x2_max(block_max, smem_warp_max[w]);
  }

  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&block_max);
  const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = exact_div_e4m3_max_f32(token_amax);
  const float inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int it = 0; it < kVec16Iters; ++it) {
    const int64_t base16 = (static_cast<int64_t>(it) * kThreads + tid) * 16;
    const uint2 q_lo = quant_u4_bf16_to_u2_fp8(y_lo[it], inv_scale);
    const uint2 q_hi = quant_u4_bf16_to_u2_fp8(y_hi[it], inv_scale);
    st_u4_cs(dst_ptr + base16, make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y));
  }
  if (tid == 0) {
    p.out_s[row] = scale;
  }
}

// ---------------------------------------------------------------------------
// Tier 3: Wide-I fallback (I > 8192, I % 8 == 0).
// Caches BF16 activations in dynamic SMEM when kUseSmem=true (I <= 24560),
// or recomputes in 2 passes for arbitrarily large I.
// ---------------------------------------------------------------------------
template <bool kHasLinearBeta, bool kUseSmem>
__global__ __launch_bounds__(256) void situ_and_mul_quant_fp8_wide_kernel(const __grid_constant__ Params p) {
  constexpr int kThreads = 256;
  constexpr int kWarps = kThreads / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= p.num_tokens) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t num_u4 = p.hidden_dim >> 3;

  const __nv_bfloat16* gate_ptr = p.input + row * p.input_row_stride;
  const __nv_bfloat16* up_ptr = gate_ptr + p.hidden_dim;
  uint8_t* dst_ptr = p.out_q + row * p.hidden_dim;

  extern __shared__ __align__(16) char smem_raw[];
  uint4* smem_y = kUseSmem ? reinterpret_cast<uint4*>(smem_raw) : nullptr;

  uint32_t max_bits = 0u;
  for (int64_t idx = tid; idx < num_u4; idx += kThreads) {
    const uint4 g_raw = kUseSmem ? ld_u4_cs(gate_ptr + idx * 8) : *reinterpret_cast<const uint4*>(gate_ptr + idx * 8);
    const uint4 u_raw = kUseSmem ? ld_u4_cs(up_ptr + idx * 8) : *reinterpret_cast<const uint4*>(up_ptr + idx * 8);
    const uint4 yb =
        compute_situ_u4<kHasLinearBeta>(g_raw, u_raw, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, max_bits);
    if constexpr (kUseSmem) {
      smem_y[idx] = yb;
    }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_bits = bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, offset));
  }

  __shared__ uint32_t smem_warp_max[kWarps];
  if (lane == 0) {
    smem_warp_max[warp_id] = max_bits;
  }
  __syncthreads();

  uint32_t block_max = smem_warp_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w) {
    block_max = bf16x2_max(block_max, smem_warp_max[w]);
  }

  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&block_max);
  const float token_amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = exact_div_e4m3_max_f32(token_amax);
  const float inv_scale = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

  for (int64_t idx = tid; idx < num_u4; idx += kThreads) {
    uint4 yb;
    if constexpr (kUseSmem) {
      yb = smem_y[idx];
    } else {
      const uint4 g_raw = *reinterpret_cast<const uint4*>(gate_ptr + idx * 8);
      const uint4 u_raw = *reinterpret_cast<const uint4*>(up_ptr + idx * 8);
      uint32_t dummy = 0u;
      yb = compute_situ_u4<kHasLinearBeta>(g_raw, u_raw, p.beta, p.inv_beta, p.linear_beta, p.inv_linear_beta, dummy);
    }
    st_u2_cs(dst_ptr + idx * 8, quant_u4_bf16_to_u2_fp8(yb, inv_scale));
  }
  if (tid == 0) {
    p.out_s[row] = scale;
  }
}

void run(
    const tvm::ffi::TensorView input,
    const tvm::ffi::TensorView out_q,
    const tvm::ffi::TensorView out_s,
    double beta,
    double linear_beta,
    bool has_linear_beta) {
  using namespace host;

  RuntimeCheck(
      input.ndim() == 2 && out_q.ndim() == 2 && out_s.ndim() == 2, "situ_and_mul_quant_fp8_ppu requires 2D tensors");
  const auto dev = input.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && out_q.device().device_type == kDLCUDA &&
          out_q.device().device_id == dev.device_id && out_s.device().device_type == kDLCUDA &&
          out_s.device().device_id == dev.device_id,
      "situ_and_mul_quant_fp8_ppu requires all tensors on the same CUDA device");
  RuntimeCheck(
      is_type<bf16_t>(input.dtype()) && out_q.dtype().bits == 8 && out_q.dtype().lanes == 1 &&
          is_type<float>(out_s.dtype()),
      "situ_and_mul_quant_fp8_ppu requires BF16 input, scalar 8-bit out_q, and FP32 out_s");
  const int64_t num_tokens = input.size(0);
  RuntimeCheck(
      num_tokens >= 0 && num_tokens <= INT32_MAX, "situ_and_mul_quant_fp8_ppu: num_tokens must be in [0, INT32_MAX]");
  const int64_t hidden_dim = out_q.size(1);
  RuntimeCheck(
      hidden_dim > 0 && hidden_dim <= (INT32_MAX / 2) && (hidden_dim % 8) == 0,
      "situ_and_mul_quant_fp8_ppu requires hidden_dim > 0, <= INT32_MAX/2, and hidden_dim % 8 == 0");
  RuntimeCheck(input.size(1) == hidden_dim * 2, "situ_and_mul_quant_fp8_ppu requires input.size(1) == 2 * hidden_dim");
  RuntimeCheck(
      out_q.size(0) == num_tokens && out_s.size(0) == num_tokens && out_s.size(1) == 1,
      "situ_and_mul_quant_fp8_ppu output shape mismatch");
  const int64_t in_row_stride = input.stride(0);
  RuntimeCheck(
      input.stride(1) == 1 && in_row_stride >= 0 && (in_row_stride % 8) == 0 && out_q.is_contiguous() &&
          out_s.is_contiguous(),
      "situ_and_mul_quant_fp8_ppu requires non-negative vector-aligned input stride and contiguous outputs");

  RuntimeCheck(std::isfinite(beta) && beta != 0.0, "situ_and_mul_quant_fp8_ppu requires finite non-zero beta");
  const float beta_f = static_cast<float>(beta);
  const float inv_beta_f = 1.0f / beta_f;
  RuntimeCheck(
      std::isfinite(beta_f) && beta_f != 0.0f && std::isfinite(inv_beta_f),
      "situ_and_mul_quant_fp8_ppu requires float32-representable beta with finite reciprocal");
  float linear_beta_f = 0.0f;
  float inv_linear_beta_f = 0.0f;
  if (has_linear_beta) {
    RuntimeCheck(
        std::isfinite(linear_beta) && linear_beta != 0.0,
        "situ_and_mul_quant_fp8_ppu requires finite non-zero linear_beta");
    linear_beta_f = static_cast<float>(linear_beta);
    inv_linear_beta_f = 1.0f / linear_beta_f;
    RuntimeCheck(
        std::isfinite(linear_beta_f) && linear_beta_f != 0.0f && std::isfinite(inv_linear_beta_f),
        "situ_and_mul_quant_fp8_ppu requires float32-representable linear_beta with finite reciprocal");
  }

  if (num_tokens == 0) return;

  const void* in_ptr = input.data_ptr();
  void* oq_ptr = out_q.data_ptr();
  void* os_ptr = out_s.data_ptr();
  RuntimeCheck(
      in_ptr != nullptr && oq_ptr != nullptr && os_ptr != nullptr &&
          (reinterpret_cast<uintptr_t>(in_ptr) % 16u) == 0u && (reinterpret_cast<uintptr_t>(oq_ptr) % 8u) == 0u &&
          (reinterpret_cast<uintptr_t>(os_ptr) % alignof(float)) == 0u,
      "situ_and_mul_quant_fp8_ppu requires non-null 16B-aligned input, 8B-aligned out_q, and 4B-aligned out_s");

  const int64_t in_cols = hidden_dim * 2;
  RuntimeCheck(
      num_tokens <= 1 || in_row_stride <= (INT64_MAX - in_cols) / (num_tokens - 1),
      "situ_and_mul_quant_fp8_ppu: input stride overflow");
  const int64_t in_elem_span = (num_tokens > 1 ? (num_tokens - 1) * in_row_stride : 0) + in_cols;
  const uint64_t out_elems = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(hidden_dim);
  RuntimeCheck(
      static_cast<uint64_t>(in_elem_span) <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(__nv_bfloat16)) &&
          out_elems <= static_cast<uint64_t>(UINTPTR_MAX),
      "situ_and_mul_quant_fp8_ppu: tensor byte span overflow");
  const size_t in_bytes = static_cast<size_t>(in_elem_span) * sizeof(__nv_bfloat16);
  const size_t oq_bytes = static_cast<size_t>(out_elems);
  const size_t os_bytes = static_cast<size_t>(num_tokens) * sizeof(float);
  RuntimeCheck(
      !ranges_overlap(oq_ptr, oq_bytes, in_ptr, in_bytes) && !ranges_overlap(os_ptr, os_bytes, in_ptr, in_bytes) &&
          !ranges_overlap(oq_ptr, oq_bytes, os_ptr, os_bytes),
      "situ_and_mul_quant_fp8_ppu: input/out_q/out_s must not alias");

  Params p{};
  p.input = static_cast<const __nv_bfloat16*>(in_ptr);
  p.out_q = static_cast<uint8_t*>(oq_ptr);
  p.out_s = static_cast<float*>(os_ptr);
  p.input_row_stride = in_row_stride;
  p.hidden_dim = hidden_dim;
  p.num_tokens = num_tokens;
  p.beta = beta_f;
  p.inv_beta = inv_beta_f;
  p.linear_beta = linear_beta_f;
  p.inv_linear_beta = inv_linear_beta_f;

  const int64_t num_u4 = hidden_dim >> 3;
  const uint32_t sm_count = host::runtime::get_sm_count(dev.device_id);

  auto dispatch = [&](auto lb_tag) {
    constexpr bool kLB = decltype(lb_tag)::value;
    if (hidden_dim <= 1536) {
      const uint32_t grid = static_cast<uint32_t>((static_cast<uint64_t>(num_tokens) + 3ULL) / 4ULL);
      if (num_u4 <= 32) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 1>, p);
      } else if (num_u4 <= 64) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 2>, p);
      } else if (num_u4 <= 96) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 3>, p);
      } else if (num_u4 <= 128) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 4>, p);
      } else if (num_u4 <= 160) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 5>, p);
      } else {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_warp_reg_kernel<kLB, 6>, p);
      }
    } else if (hidden_dim == 4096 && (reinterpret_cast<uintptr_t>(oq_ptr) % 16u) == 0u) {
      const uint32_t grid = static_cast<uint32_t>(num_tokens);
      LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_cta_vec16_kernel<kLB, 128, 2>, p);
    } else if (hidden_dim <= 2048) {
      const uint32_t grid = static_cast<uint32_t>(num_tokens);
      if (num_u4 == 256) {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 128, 2, true>, p);
      } else {
        LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 128, 2, false>, p);
      }
    } else if (hidden_dim <= 8192) {
      const uint32_t grid = static_cast<uint32_t>(num_tokens);
      if (num_u4 <= 512) {
        LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 256, 2, false>, p);
      } else if (num_u4 == 768) {
        // Wave-aligned CTA occupancy selection for I = 6144: 128t fits up to
        // 16 CTAs/SM in 1 wave when num_tokens falls in the 1-to-2 wave cliff of 256t.
        if (static_cast<uint64_t>(num_tokens) > static_cast<uint64_t>(sm_count) * 8ULL &&
            static_cast<uint64_t>(num_tokens) <= static_cast<uint64_t>(sm_count) * 16ULL) {
          LaunchKernel(grid, 128, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 128, 6, true>, p);
        } else {
          LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 256, 3, true>, p);
        }
      } else if (num_u4 <= 768) {
        LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 256, 3, false>, p);
      } else if (num_u4 == 1024) {
        LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 256, 4, true>, p);
      } else {
        LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_cta_reg_kernel<kLB, 256, 4, false>, p);
      }
    } else {
      const uint32_t grid = static_cast<uint32_t>(num_tokens);
      const size_t smem_bytes = static_cast<size_t>(hidden_dim) * sizeof(__nv_bfloat16);
      constexpr size_t kStaticSmemBytes = sizeof(uint32_t) * 8;
      if (smem_bytes + kStaticSmemBytes <= 48 * 1024) {
        LaunchKernel(grid, 256, dev, static_cast<uint32_t>(smem_bytes))(
            situ_and_mul_quant_fp8_wide_kernel<kLB, true>, p);
      } else {
        LaunchKernel(grid, 256, dev)(situ_and_mul_quant_fp8_wide_kernel<kLB, false>, p);
      }
    }
  };

  if (has_linear_beta)
    dispatch(std::true_type{});
  else
    dispatch(std::false_type{});
}

}  // namespace sglang::situ_and_mul_quant_fp8_ppu

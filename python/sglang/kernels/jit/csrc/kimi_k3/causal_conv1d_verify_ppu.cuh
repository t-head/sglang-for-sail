// SPDX-License-Identifier: Apache-2.0
// Zero-SMEM, channel-contiguous CUDA JIT Causal Conv1D (width=4, SiLU) kernel
// for KDA speculative-decode verification (1 <= T <= 8).
//
// Reads strided [B*T, D] BF16 mixed_qkv directly without transpose, prefetches
// the full [3 + T] channel window in parallel (high MLP), computes unrolled
// T-step depthwise conv1d + SiLU in FP32 with 4-channel uint2 vectorization
// (128 threads / 512 channels per CTA -> exact divisor of 4608, low registers),
// hoists weight loads outside a persistent grid-strided batch loop (capped at
// 12 CTAs/SM to amortize weight fetches and eliminate wave-tail overhead),
// writes cold intermediate scratch with streaming non-allocating stores so
// L1/L2 capacity stays hot for weights/inputs/outputs, and optionally skips
// the redundant in-place conv_states write when post-verify rollback
// immediately overwrites conv_states from the intermediate scratch.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <type_traits>

namespace sglang::causal_conv1d_verify_ppu {

constexpr int kThreads = 128;             // 4 warps per CTA
constexpr int kVec = 4;                   // 4 BF16 channels per thread (8B uint2 -> 256B/warp)
constexpr int kBlockD = kThreads * kVec;  // 512 channels per CTA (exact divisor of 4608)

struct Params {
  const __nv_bfloat16* __restrict__ x;
  const void* __restrict__ weight;
  __nv_bfloat16* __restrict__ conv_states;
  const int32_t* __restrict__ conv_state_indices;
  __nv_bfloat16* __restrict__ inter_conv;
  const int32_t* __restrict__ inter_state_indices;
  __nv_bfloat16* __restrict__ out;
  int64_t stride_x_tok;
  int64_t stride_cs_slot;
  int64_t stride_cs_tap;
  int64_t stride_inter_slot;
  int64_t stride_inter_step;
  int64_t stride_inter_tap;
  int32_t B;
  int32_t D;
  int32_t cs_slots;
  int32_t inter_slots;
};

__device__ __forceinline__ float4 u2_to_f4(uint2 raw) {
  const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
  const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 f4_to_u2(float4 v) {
  const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
  const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
  return make_uint2(*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b));
}

__device__ __forceinline__ void st_u2_cs(void* ptr, uint2 v) {
#if defined(__CUDA_ARCH__)
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" : : "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ float silu_f32(float v) {
#ifdef __HGGC_ARCH__
  return v * __ppu_sgmdf(v);
#else
  return v / (1.0f + __expf(-v));
#endif
}

template <typename WeightT>
__device__ __forceinline__ void
load_weights_4ch(const void* __restrict__ weight_raw, int32_t d_col, float4& w0, float4& w1, float4& w2, float4& w3) {
  if constexpr (std::is_same_v<WeightT, float>) {
    const float* wp = static_cast<const float*>(weight_raw) + static_cast<int64_t>(d_col) * 4;
    const float4 r0 = *reinterpret_cast<const float4*>(wp + 0);
    const float4 r1 = *reinterpret_cast<const float4*>(wp + 4);
    const float4 r2 = *reinterpret_cast<const float4*>(wp + 8);
    const float4 r3 = *reinterpret_cast<const float4*>(wp + 12);
    w0 = make_float4(r0.x, r1.x, r2.x, r3.x);
    w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
    w2 = make_float4(r0.z, r1.z, r2.z, r3.z);
    w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
  } else {
    const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(weight_raw) + static_cast<int64_t>(d_col) * 4;
    const float4 r0 = u2_to_f4(*reinterpret_cast<const uint2*>(wp + 0));
    const float4 r1 = u2_to_f4(*reinterpret_cast<const uint2*>(wp + 4));
    const float4 r2 = u2_to_f4(*reinterpret_cast<const uint2*>(wp + 8));
    const float4 r3 = u2_to_f4(*reinterpret_cast<const uint2*>(wp + 12));
    w0 = make_float4(r0.x, r1.x, r2.x, r3.x);
    w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
    w2 = make_float4(r0.z, r1.z, r2.z, r3.z);
    w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
  }
}

__device__ __forceinline__ float4
conv4_silu(float4 c0, float4 c1, float4 c2, float4 c3, float4 w0, float4 w1, float4 w2, float4 w3) {
  float4 acc;
  acc.x = silu_f32(fmaf(w3.x, c3.x, fmaf(w2.x, c2.x, fmaf(w1.x, c1.x, w0.x * c0.x))));
  acc.y = silu_f32(fmaf(w3.y, c3.y, fmaf(w2.y, c2.y, fmaf(w1.y, c1.y, w0.y * c0.y))));
  acc.z = silu_f32(fmaf(w3.z, c3.z, fmaf(w2.z, c2.z, fmaf(w1.z, c1.z, w0.z * c0.z))));
  acc.w = silu_f32(fmaf(w3.w, c3.w, fmaf(w2.w, c2.w, fmaf(w1.w, c1.w, w0.w * c0.w))));
  return acc;
}

template <int kT, typename WeightT, bool kDedupInter, bool kUpdateConvState>
__global__ __launch_bounds__(kThreads) void causal_conv1d_verify_kernel(const __grid_constant__ Params p) {
  const int32_t d_col = (static_cast<int32_t>(blockIdx.y) * kThreads + static_cast<int32_t>(threadIdx.x)) * kVec;
  if (d_col >= p.D) return;

  // Hoist channel weights outside the grid-strided batch loop so multi-row
  // CTAs amortize [D, 4] weight fetches in registers with 0B SMEM and 0 barriers.
  float4 w0, w1, w2, w3;
  load_weights_4ch<WeightT>(p.weight, d_col, w0, w1, w2, w3);

  for (int32_t b = static_cast<int32_t>(blockIdx.x); b < p.B; b += static_cast<int32_t>(gridDim.x)) {
    const int32_t slot = p.conv_state_indices[b];
    __nv_bfloat16* o_base = p.out + static_cast<int64_t>(b) * kT * p.D + d_col;
    if (slot < 0 || slot >= p.cs_slots) {
      // Pad or out-of-range slot: write zero outputs and leave conv_states / scratch untouched.
      const uint2 zero = make_uint2(0u, 0u);
#pragma unroll
      for (int t = 0; t < kT; ++t) {
        *reinterpret_cast<uint2*>(o_base + static_cast<int64_t>(t) * p.D) = zero;
      }
      continue;
    }

    // Prefetch the full [3 + kT] window in one parallel burst (high MLP).
    __nv_bfloat16* cs_base = p.conv_states + static_cast<int64_t>(slot) * p.stride_cs_slot + d_col;
    const __nv_bfloat16* x_base = p.x + static_cast<int64_t>(b) * kT * p.stride_x_tok + d_col;
    uint2 win[kT + 3];
    win[0] = *reinterpret_cast<const uint2*>(cs_base + 0 * p.stride_cs_tap);
    win[1] = *reinterpret_cast<const uint2*>(cs_base + 1 * p.stride_cs_tap);
    win[2] = *reinterpret_cast<const uint2*>(cs_base + 2 * p.stride_cs_tap);
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      win[t + 3] = *reinterpret_cast<const uint2*>(x_base + static_cast<int64_t>(t) * p.stride_x_tok);
    }

    const int32_t inter_slot = p.inter_state_indices[b];
    if (inter_slot >= 0 && inter_slot < p.inter_slots) {
      __nv_bfloat16* inter_base = p.inter_conv + static_cast<int64_t>(inter_slot) * p.stride_inter_slot + d_col;
      if constexpr (kDedupInter) {
        // Compact sliding-window buffer [T+2, D]:
        //   row 0 = conv_state[1], row 1 = conv_state[2], row t+2 = x[t].
        // Use streaming non-allocating stores so cold rollback scratch does not
        // evict hot weights/inputs/outputs from L1/L2.
#pragma unroll
        for (int i = 0; i < kT + 2; ++i) {
          st_u2_cs(inter_base + static_cast<int64_t>(i) * p.stride_inter_step, win[i + 1]);
        }
      } else {
#pragma unroll
        for (int t = 0; t < kT; ++t) {
          __nv_bfloat16* step_base = inter_base + static_cast<int64_t>(t) * p.stride_inter_step;
          st_u2_cs(step_base + 0 * p.stride_inter_tap, win[t + 1]);
          st_u2_cs(step_base + 1 * p.stride_inter_tap, win[t + 2]);
          st_u2_cs(step_base + 2 * p.stride_inter_tap, win[t + 3]);
        }
      }
    }

    if constexpr (kUpdateConvState) {
      *reinterpret_cast<uint2*>(cs_base + 0 * p.stride_cs_tap) = win[kT + 0];
      *reinterpret_cast<uint2*>(cs_base + 1 * p.stride_cs_tap) = win[kT + 1];
      *reinterpret_cast<uint2*>(cs_base + 2 * p.stride_cs_tap) = win[kT + 2];
    }

    float4 c0 = u2_to_f4(win[0]);
    float4 c1 = u2_to_f4(win[1]);
    float4 c2 = u2_to_f4(win[2]);
#pragma unroll
    for (int t = 0; t < kT; ++t) {
      const float4 c3 = u2_to_f4(win[t + 3]);
      const float4 y = conv4_silu(c0, c1, c2, c3, w0, w1, w2, w3);
      *reinterpret_cast<uint2*>(o_base + static_cast<int64_t>(t) * p.D) = f4_to_u2(y);
      c0 = c1;
      c1 = c2;
      c2 = c3;
    }
  }
}

inline int cached_sm_count(int device_id) {
  if (device_id < 0) return 0;
  static std::atomic<int> sm_cache[64];
  if (device_id < 64) {
    int cached = sm_cache[device_id].load(std::memory_order_relaxed);
    if (cached > 0) return cached;
  }
  int sm_count = 0;
  const cudaError_t err = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device_id);
  if (err != cudaSuccess || sm_count <= 0) {
    if (err != cudaSuccess) (void)cudaGetLastError();
    return 0;
  }
  if (device_id < 64) {
    sm_cache[device_id].store(sm_count, std::memory_order_relaxed);
  }
  return sm_count;
}

void run(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView weight,
    const tvm::ffi::TensorView conv_states,
    const tvm::ffi::TensorView conv_state_indices,
    const tvm::ffi::TensorView inter_conv,
    const tvm::ffi::TensorView inter_state_indices,
    const tvm::ffi::TensorView out,
    int32_t draft_token_num,
    bool update_conv_state) {
  using namespace host;

  RuntimeCheck(
      x.ndim() == 2 && weight.ndim() == 2 && conv_states.ndim() == 3 && inter_conv.ndim() == 4 && out.ndim() == 2 &&
          conv_state_indices.ndim() == 1 && inter_state_indices.ndim() == 1,
      "causal_conv1d_verify_ppu: unexpected tensor rank");

  const int32_t B = static_cast<int32_t>(conv_state_indices.size(0));
  const int32_t T = draft_token_num;
  const int32_t D = static_cast<int32_t>(x.size(1));
  if (B == 0 || T == 0 || D == 0) return;

  RuntimeCheck(T >= 1 && T <= 8, "causal_conv1d_verify_ppu: draft_token_num must be in [1, 8]");
  RuntimeCheck(x.size(0) == static_cast<int64_t>(B) * T, "causal_conv1d_verify_ppu: x.size(0) != B * T");
  RuntimeCheck((D % kVec) == 0, "causal_conv1d_verify_ppu: D must be a multiple of 4");
  RuntimeCheck(weight.size(0) == D && weight.size(1) == 4, "causal_conv1d_verify_ppu: weight must be [D, 4]");
  RuntimeCheck(
      conv_states.size(1) == 3 && conv_states.size(2) == D,
      "causal_conv1d_verify_ppu: conv_states must be [slots, 3, D]");
  RuntimeCheck(
      inter_conv.size(1) >= T && inter_conv.size(2) == 3 && inter_conv.size(3) == D,
      "causal_conv1d_verify_ppu: inter_conv must be [spec_slots, >=T, 3, D]");
  RuntimeCheck(inter_state_indices.size(0) == B, "causal_conv1d_verify_ppu: inter_state_indices length mismatch");
  RuntimeCheck(
      out.size(0) == static_cast<int64_t>(B) * T && out.size(1) == D && out.stride(1) == 1 && out.stride(0) == D,
      "causal_conv1d_verify_ppu: out must be contiguous [B*T, D]");
  RuntimeCheck(
      x.stride(1) == 1 && (x.stride(0) % kVec) == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8) == 0,
      "causal_conv1d_verify_ppu: x must be 8B aligned with inner stride 1 and row stride % 4 == 0");
  RuntimeCheck(
      conv_states.stride(2) == 1 && (conv_states.stride(1) % kVec) == 0 && (conv_states.stride(0) % kVec) == 0 &&
          (reinterpret_cast<uintptr_t>(conv_states.data_ptr()) % 8) == 0,
      "causal_conv1d_verify_ppu: conv_states must be 8B aligned with strides % 4 == 0");
  RuntimeCheck(
      inter_conv.stride(3) == 1 && (inter_conv.stride(2) % kVec) == 0 && (inter_conv.stride(1) % kVec) == 0 &&
          (inter_conv.stride(0) % kVec) == 0 && (reinterpret_cast<uintptr_t>(inter_conv.data_ptr()) % 8) == 0,
      "causal_conv1d_verify_ppu: inter_conv must be 8B aligned with strides % 4 == 0");
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(out.data_ptr()) % 8) == 0, "causal_conv1d_verify_ppu: out must be 8B aligned");
  const bool w_fp32 = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
  const bool w_bf16 = (weight.dtype().code == kDLBfloat && weight.dtype().bits == 16);
  RuntimeCheck(w_fp32 || w_bf16, "causal_conv1d_verify_ppu: weight must be float32 or bfloat16");
  RuntimeCheck(
      weight.is_contiguous() && (reinterpret_cast<uintptr_t>(weight.data_ptr()) % (w_fp32 ? 16u : 8u)) == 0u,
      "causal_conv1d_verify_ppu: weight must be contiguous and vector-aligned");
  RuntimeCheck(
      x.dtype().code == kDLBfloat && x.dtype().bits == 16 && conv_states.dtype().code == kDLBfloat &&
          conv_states.dtype().bits == 16 && inter_conv.dtype().code == kDLBfloat && inter_conv.dtype().bits == 16 &&
          out.dtype().code == kDLBfloat && out.dtype().bits == 16,
      "causal_conv1d_verify_ppu: x, conv_states, inter_conv, and out must be bfloat16");
  RuntimeCheck(
      conv_state_indices.is_contiguous() && inter_state_indices.is_contiguous() &&
          conv_state_indices.dtype().code == kDLInt && conv_state_indices.dtype().bits == 32 &&
          inter_state_indices.dtype().code == kDLInt && inter_state_indices.dtype().bits == 32,
      "causal_conv1d_verify_ppu: state indices must be contiguous int32");
  const DLDevice dev = x.device();
  auto same_gpu = [dev](const tvm::ffi::TensorView& t) {
    return t.device().device_type == kDLCUDA && t.device().device_id == dev.device_id;
  };
  RuntimeCheck(
      dev.device_type == kDLCUDA && same_gpu(weight) && same_gpu(conv_states) && same_gpu(conv_state_indices) &&
          same_gpu(inter_conv) && same_gpu(inter_state_indices) && same_gpu(out),
      "causal_conv1d_verify_ppu: all tensors must reside on the same GPU device");

  const bool dedup_inter = (inter_conv.stride(1) == inter_conv.stride(2));

  Params p{};
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.weight = weight.data_ptr();
  p.conv_states = static_cast<__nv_bfloat16*>(conv_states.data_ptr());
  p.conv_state_indices = static_cast<const int32_t*>(conv_state_indices.data_ptr());
  p.inter_conv = static_cast<__nv_bfloat16*>(inter_conv.data_ptr());
  p.inter_state_indices = static_cast<const int32_t*>(inter_state_indices.data_ptr());
  p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  p.stride_x_tok = x.stride(0);
  p.stride_cs_slot = conv_states.stride(0);
  p.stride_cs_tap = conv_states.stride(1);
  p.stride_inter_slot = inter_conv.stride(0);
  p.stride_inter_step = inter_conv.stride(1);
  p.stride_inter_tap = inter_conv.stride(2);
  p.B = B;
  p.D = D;
  p.cs_slots = static_cast<int32_t>(conv_states.size(0));
  p.inter_slots = static_cast<int32_t>(inter_conv.size(0));

  const uint32_t grid_d = static_cast<uint32_t>((D + kBlockD - 1) / kBlockD);
  uint32_t grid_b = static_cast<uint32_t>(B);
  const int sm_count = cached_sm_count(dev.device_id);
  if (sm_count > 0) {
    // Cap active CTAs to 12 CTAs/SM (48 warps/SM full occupancy for 128t) so
    // larger batches reuse hoisted weights across rows without wave tails.
    const uint32_t max_ctas = static_cast<uint32_t>(sm_count) * 12u;
    const uint32_t cap_b = (max_ctas >= grid_d) ? (max_ctas / grid_d) : 1u;
    if (grid_b > cap_b) grid_b = cap_b;
  }
  const dim3 grid(grid_b, grid_d);
  const dim3 block(kThreads);

  auto dispatch_t = [&](auto w_tag, auto dedup_tag, auto upd_tag) {
    using WT = decltype(w_tag);
    constexpr bool kDedup = decltype(dedup_tag)::value;
    constexpr bool kUpd = decltype(upd_tag)::value;
    switch (T) {
      case 1:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<1, WT, kDedup, kUpd>, p);
        break;
      case 2:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<2, WT, kDedup, kUpd>, p);
        break;
      case 3:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<3, WT, kDedup, kUpd>, p);
        break;
      case 4:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<4, WT, kDedup, kUpd>, p);
        break;
      case 5:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<5, WT, kDedup, kUpd>, p);
        break;
      case 6:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<6, WT, kDedup, kUpd>, p);
        break;
      case 7:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<7, WT, kDedup, kUpd>, p);
        break;
      case 8:
        LaunchKernel(grid, block, dev)(causal_conv1d_verify_kernel<8, WT, kDedup, kUpd>, p);
        break;
      default:
        break;
    }
  };

  auto dispatch_upd = [&](auto w_tag, auto dedup_tag) {
    if (update_conv_state)
      dispatch_t(w_tag, dedup_tag, std::true_type{});
    else
      dispatch_t(w_tag, dedup_tag, std::false_type{});
  };

  auto dispatch_dedup = [&](auto w_tag) {
    if (dedup_inter)
      dispatch_upd(w_tag, std::true_type{});
    else
      dispatch_upd(w_tag, std::false_type{});
  };

  if (w_fp32)
    dispatch_dedup(float{});
  else
    dispatch_dedup(__nv_bfloat16{});
}

}  // namespace sglang::causal_conv1d_verify_ppu

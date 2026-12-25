// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Zero-Copy Split-QKV Causal Conv1D (width=4) CUDA JIT
// kernel for Kimi-K3 KDA Prefill / Extend.
//
// Replaces Triton `_causal_conv1d_fwd_kernel` (BLOCK_M=8 -> 37.5% halo re-read
// waste, 36,864 CTAs/layer) AND eliminates the 3x `q/k/v.contiguous()` HBM copy
// passes (`41.30 ms` on 32K Prefill) by reading strided `[T, D]` mixed_qkv
// directly and writing 3 contiguous `[T, q_dim]`, `[T, k_dim]`, `[T, v_dim]`
// tensors in a single register-pipelined, zero-SMEM pass.
//
// Race-free conv_states update: only (blockIdx.x == 0 && warp_id == 0) reads
// and updates `conv_states[cache_idx, 0..2, d_col]`, matching the exact tap
// order and `seqlen < 3` shift semantics of `causal_conv1d_triton.py`.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <type_traits>

namespace sglang::causal_conv1d_split_qkv_ppu {

constexpr int kBlockD = 128;                         // 32 lanes * 4 channels = 128 channels/warp
constexpr int kWarps = 4;                            // 128 threads/CTA
constexpr int kWarpTokens = 32;                      // 32 tokens per warp
constexpr int kTokensPerCTA = kWarps * kWarpTokens;  // 128 tokens/CTA
constexpr int kPadSlotId = -1;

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

struct Params {
  const __nv_bfloat16* __restrict__ x;
  const void* __restrict__ weight;
  const void* __restrict__ bias;
  __nv_bfloat16* __restrict__ conv_states;
  const uint8_t* __restrict__ has_initial_state;
  const int32_t* __restrict__ cache_indices;
  const int32_t* __restrict__ query_start_loc;
  __nv_bfloat16* __restrict__ q_out;
  __nv_bfloat16* __restrict__ k_out;
  __nv_bfloat16* __restrict__ v_out;
  int64_t stride_x_tok;
  int64_t stride_q_tok;
  int64_t stride_k_tok;
  int64_t stride_v_tok;
  int64_t stride_cs_slot;
  int64_t stride_cs_tap;
  int32_t q_dim;
  int32_t k_dim;
  int32_t v_dim;
  int32_t num_seqs;
  int32_t num_slots;
  int32_t cp_rank_rows;
  uint32_t cp_shift;
  uint32_t cp_mask;
  FastDivMod32 cp_fm;
};

template <int kCpMode>
__device__ __forceinline__ int64_t map_x_row(int64_t logical_tok, const Params& p) {
  if constexpr (kCpMode == 0) {
    return logical_tok;
  } else if constexpr (kCpMode == 1) {
    const uint32_t u = static_cast<uint32_t>(logical_tok);
    return static_cast<int64_t>(u & p.cp_mask) * p.cp_rank_rows + static_cast<int64_t>(u >> p.cp_shift);
  } else {
    uint32_t pos, r;
    p.cp_fm.divmod(static_cast<uint32_t>(logical_tok), pos, r);
    return static_cast<int64_t>(r) * p.cp_rank_rows + static_cast<int64_t>(pos);
  }
}

__device__ __forceinline__ uint2 ld_u2(const __nv_bfloat16* ptr) {
  return *reinterpret_cast<const uint2*>(ptr);
}

__device__ __forceinline__ uint2 ld_u2_cs(const __nv_bfloat16* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ void st_u2(__nv_bfloat16* ptr, uint2 v) {
  *reinterpret_cast<uint2*>(ptr) = v;
}

__device__ __forceinline__ float4 u2_to_f4(uint2 v) {
  float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
  float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ uint2 f4_to_u2(float4 v) {
  __nv_bfloat162 a = __float22bfloat162_rn(make_float2(v.x, v.y));
  __nv_bfloat162 b = __float22bfloat162_rn(make_float2(v.z, v.w));
  uint2 out;
  out.x = *reinterpret_cast<const uint32_t*>(&a);
  out.y = *reinterpret_cast<const uint32_t*>(&b);
  return out;
}

__device__ __forceinline__ float silu_f32(float v) {
#if defined(__HGGC_ARCH__)
  return v * __ppu_sgmdf(v);
#else
  return v * __fdividef(1.0f, 1.0f + __expf(-v));
#endif
}

template <typename WeightT>
__device__ __forceinline__ void
load_weights_4ch(const void* __restrict__ weight_raw, int32_t d_col, float4& w0, float4& w1, float4& w2, float4& w3) {
  if constexpr (std::is_same_v<WeightT, float>) {
    const float* wp = static_cast<const float*>(weight_raw) + static_cast<int64_t>(d_col) * 4;
    float4 r0 = *reinterpret_cast<const float4*>(wp + 0);
    float4 r1 = *reinterpret_cast<const float4*>(wp + 4);
    float4 r2 = *reinterpret_cast<const float4*>(wp + 8);
    float4 r3 = *reinterpret_cast<const float4*>(wp + 12);
    w0 = make_float4(r0.x, r1.x, r2.x, r3.x);
    w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
    w2 = make_float4(r0.z, r1.z, r2.z, r3.z);
    w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
  } else {
    const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(weight_raw) + static_cast<int64_t>(d_col) * 4;
    float4 r0 = u2_to_f4(ld_u2(wp + 0));
    float4 r1 = u2_to_f4(ld_u2(wp + 4));
    float4 r2 = u2_to_f4(ld_u2(wp + 8));
    float4 r3 = u2_to_f4(ld_u2(wp + 12));
    w0 = make_float4(r0.x, r1.x, r2.x, r3.x);
    w1 = make_float4(r0.y, r1.y, r2.y, r3.y);
    w2 = make_float4(r0.z, r1.z, r2.z, r3.z);
    w3 = make_float4(r0.w, r1.w, r2.w, r3.w);
  }
}

template <typename BiasT>
__device__ __forceinline__ float4 load_bias_4ch(const void* __restrict__ bias_raw, int32_t d_col) {
  if constexpr (std::is_same_v<BiasT, float>) {
    const float* bp = static_cast<const float*>(bias_raw) + d_col;
    return *reinterpret_cast<const float4*>(bp);
  } else {
    const __nv_bfloat16* bp = static_cast<const __nv_bfloat16*>(bias_raw) + d_col;
    return u2_to_f4(ld_u2(bp));
  }
}

template <typename WeightT, typename BiasT, bool kHasBias, bool kHasInit, bool kSilu, int kCpMode>
__global__ __launch_bounds__(128) void causal_conv1d_split_qkv_kernel(const __grid_constant__ Params p) {
  const int32_t seq_idx = static_cast<int32_t>(blockIdx.z);
  if (seq_idx >= p.num_seqs) return;

  const int32_t seq_start = p.query_start_loc[seq_idx];
  const int32_t seq_end = p.query_start_loc[seq_idx + 1];
  const int32_t seqlen = seq_end - seq_start;
  if (seqlen <= 0) return;

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int32_t t_block = static_cast<int32_t>(blockIdx.y);
  const int32_t t_start = t_block * kTokensPerCTA + warp_id * kWarpTokens;
  if (t_start >= seqlen) return;

  const int32_t seg_len = min(kWarpTokens, seqlen - t_start);
  const int32_t d_block = static_cast<int32_t>(blockIdx.x) * kBlockD;
  const int32_t d_col = d_block + lane * 4;

  // Select contiguous Q, K, or V destination pointer once per warp.
  __nv_bfloat16* dst_base;
  int64_t dst_stride;
  int32_t dst_col;
  if (d_block < p.q_dim) {
    dst_base = p.q_out;
    dst_stride = p.stride_q_tok;
    dst_col = d_col;
  } else if (d_block < p.q_dim + p.k_dim) {
    dst_base = p.k_out;
    dst_stride = p.stride_k_tok;
    dst_col = d_col - p.q_dim;
  } else {
    dst_base = p.v_out;
    dst_stride = p.stride_v_tok;
    dst_col = d_col - p.q_dim - p.k_dim;
  }

  const int32_t cache_idx = p.cache_indices[seq_idx];
  if (cache_idx < 0 || cache_idx >= p.num_slots) {
    // Pad or out-of-range slot: zero q/k/v outputs (allocated via torch.empty)
    // and leave conv_states untouched (matching causal_conv1d_verify_ppu.cuh).
    const uint2 zero_u2 = make_uint2(0u, 0u);
    const int64_t tok0 = static_cast<int64_t>(seq_start) + t_start;
    __nv_bfloat16* o_ptr = dst_base + tok0 * dst_stride + dst_col;
    for (int32_t dt = 0; dt < seg_len; ++dt) {
      st_u2(o_ptr + static_cast<int64_t>(dt) * dst_stride, zero_u2);
    }
    return;
  }

  float4 c0, c1, c2;
  if (t_block == 0 && warp_id == 0) {
    __nv_bfloat16* cs_slot = p.conv_states + static_cast<int64_t>(cache_idx) * p.stride_cs_slot + d_col;
    const bool load_init = kHasInit && (p.has_initial_state[seq_idx] != 0);
    uint2 s0_u2 = make_uint2(0, 0);
    uint2 s1_u2 = make_uint2(0, 0);
    uint2 s2_u2 = make_uint2(0, 0);
    if (load_init) {
      s0_u2 = ld_u2(cs_slot + 0 * p.stride_cs_tap);
      s1_u2 = ld_u2(cs_slot + 1 * p.stride_cs_tap);
      s2_u2 = ld_u2(cs_slot + 2 * p.stride_cs_tap);
    }
    c0 = u2_to_f4(s0_u2);
    c1 = u2_to_f4(s1_u2);
    c2 = u2_to_f4(s2_u2);

    // Update conv_states in-place exclusively from chunk 0 (race-free).
    uint2 n0_u2, n1_u2, n2_u2;
    if (seqlen >= 3) {
      n0_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_end - 3), p) * p.stride_x_tok + d_col);
      n1_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_end - 2), p) * p.stride_x_tok + d_col);
      n2_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_end - 1), p) * p.stride_x_tok + d_col);
    } else if (seqlen == 2) {
      n0_u2 = s2_u2;
      n1_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_start), p) * p.stride_x_tok + d_col);
      n2_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_start + 1), p) * p.stride_x_tok + d_col);
    } else {
      n0_u2 = s1_u2;
      n1_u2 = s2_u2;
      n2_u2 = ld_u2(p.x + map_x_row<kCpMode>(static_cast<int64_t>(seq_start), p) * p.stride_x_tok + d_col);
    }
    st_u2(cs_slot + 0 * p.stride_cs_tap, n0_u2);
    st_u2(cs_slot + 1 * p.stride_cs_tap, n1_u2);
    st_u2(cs_slot + 2 * p.stride_cs_tap, n2_u2);
  } else {
    const int64_t t_base = static_cast<int64_t>(seq_start) + t_start;
    c0 = u2_to_f4(ld_u2(p.x + map_x_row<kCpMode>(t_base - 3, p) * p.stride_x_tok + d_col));
    c1 = u2_to_f4(ld_u2(p.x + map_x_row<kCpMode>(t_base - 2, p) * p.stride_x_tok + d_col));
    c2 = u2_to_f4(ld_u2(p.x + map_x_row<kCpMode>(t_base - 1, p) * p.stride_x_tok + d_col));
  }

  float4 w0, w1, w2, w3;
  load_weights_4ch<WeightT>(p.weight, d_col, w0, w1, w2, w3);

  float4 bias_v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (kHasBias) {
    bias_v = load_bias_4ch<BiasT>(p.bias, d_col);
  }

  const int64_t tok0 = static_cast<int64_t>(seq_start) + t_start;
  __nv_bfloat16* o_ptr = dst_base + tok0 * dst_stride + dst_col;

  auto step_token = [&](uint2 raw_u2, __nv_bfloat16* out_p) {
    const float4 c3 = u2_to_f4(raw_u2);
    float4 acc = bias_v;
    acc.x = fmaf(w0.x, c0.x, acc.x);
    acc.y = fmaf(w0.y, c0.y, acc.y);
    acc.z = fmaf(w0.z, c0.z, acc.z);
    acc.w = fmaf(w0.w, c0.w, acc.w);

    acc.x = fmaf(w1.x, c1.x, acc.x);
    acc.y = fmaf(w1.y, c1.y, acc.y);
    acc.z = fmaf(w1.z, c1.z, acc.z);
    acc.w = fmaf(w1.w, c1.w, acc.w);

    acc.x = fmaf(w2.x, c2.x, acc.x);
    acc.y = fmaf(w2.y, c2.y, acc.y);
    acc.z = fmaf(w2.z, c2.z, acc.z);
    acc.w = fmaf(w2.w, c2.w, acc.w);

    acc.x = fmaf(w3.x, c3.x, acc.x);
    acc.y = fmaf(w3.y, c3.y, acc.y);
    acc.z = fmaf(w3.z, c3.z, acc.z);
    acc.w = fmaf(w3.w, c3.w, acc.w);

    if constexpr (kSilu) {
      acc.x = silu_f32(acc.x);
      acc.y = silu_f32(acc.y);
      acc.z = silu_f32(acc.z);
      acc.w = silu_f32(acc.w);
    }

    st_u2(out_p, f4_to_u2(acc));
    c0 = c1;
    c1 = c2;
    c2 = c3;
  };

  // Issue 4 streaming global loads in parallel per unrolled step (4x MLP) to
  // hide DRAM latency on both logical and strided rank-major reads.
  int32_t i = 0;
  for (; i + 4 <= seg_len; i += 4) {
    uint2 r0, r1, r2, r3;
    if constexpr (kCpMode == 0) {
      const __nv_bfloat16* xp = p.x + (tok0 + i) * p.stride_x_tok + d_col;
      r0 = ld_u2_cs(xp + 0 * p.stride_x_tok);
      r1 = ld_u2_cs(xp + 1 * p.stride_x_tok);
      r2 = ld_u2_cs(xp + 2 * p.stride_x_tok);
      r3 = ld_u2_cs(xp + 3 * p.stride_x_tok);
    } else {
      r0 = ld_u2_cs(p.x + map_x_row<kCpMode>(tok0 + i + 0, p) * p.stride_x_tok + d_col);
      r1 = ld_u2_cs(p.x + map_x_row<kCpMode>(tok0 + i + 1, p) * p.stride_x_tok + d_col);
      r2 = ld_u2_cs(p.x + map_x_row<kCpMode>(tok0 + i + 2, p) * p.stride_x_tok + d_col);
      r3 = ld_u2_cs(p.x + map_x_row<kCpMode>(tok0 + i + 3, p) * p.stride_x_tok + d_col);
    }
    step_token(r0, o_ptr + 0 * dst_stride);
    step_token(r1, o_ptr + 1 * dst_stride);
    step_token(r2, o_ptr + 2 * dst_stride);
    step_token(r3, o_ptr + 3 * dst_stride);
    o_ptr += 4 * dst_stride;
  }
  for (; i < seg_len; ++i) {
    const uint2 r = ld_u2_cs(p.x + map_x_row<kCpMode>(tok0 + i, p) * p.stride_x_tok + d_col);
    step_token(r, o_ptr);
    o_ptr += dst_stride;
  }
}

void run(
    const tvm::ffi::TensorView x,
    const tvm::ffi::TensorView weight,
    const tvm::ffi::TensorView bias,
    const tvm::ffi::TensorView conv_states,
    const tvm::ffi::TensorView has_initial_state,
    const tvm::ffi::TensorView cache_indices,
    const tvm::ffi::TensorView query_start_loc,
    const tvm::ffi::TensorView q_out,
    const tvm::ffi::TensorView k_out,
    const tvm::ffi::TensorView v_out,
    int32_t q_dim,
    int32_t k_dim,
    int32_t v_dim,
    int32_t max_seqlen,
    bool has_bias,
    bool has_init,
    bool silu_activation,
    int32_t cp_rank_major_size) {
  using namespace host;

  RuntimeCheck(
      x.ndim() == 2 && weight.ndim() == 2 && conv_states.ndim() == 3 && cache_indices.ndim() == 1 &&
          query_start_loc.ndim() == 1 && q_out.ndim() == 2 && k_out.ndim() == 2 && v_out.ndim() == 2,
      "causal_conv1d_split_qkv_ppu: invalid tensor ranks");
  const auto dev = x.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && weight.device().device_type == kDLCUDA &&
          weight.device().device_id == dev.device_id && conv_states.device().device_type == kDLCUDA &&
          conv_states.device().device_id == dev.device_id && cache_indices.device().device_type == kDLCUDA &&
          cache_indices.device().device_id == dev.device_id && query_start_loc.device().device_type == kDLCUDA &&
          query_start_loc.device().device_id == dev.device_id && q_out.device().device_type == kDLCUDA &&
          q_out.device().device_id == dev.device_id && k_out.device().device_type == kDLCUDA &&
          k_out.device().device_id == dev.device_id && v_out.device().device_type == kDLCUDA &&
          v_out.device().device_id == dev.device_id,
      "causal_conv1d_split_qkv_ppu: all tensors must be on the same CUDA device");
  RuntimeCheck(
      is_type<bf16_t>(x.dtype()) && is_type<bf16_t>(conv_states.dtype()) && is_type<bf16_t>(q_out.dtype()) &&
          is_type<bf16_t>(k_out.dtype()) && is_type<bf16_t>(v_out.dtype()),
      "causal_conv1d_split_qkv_ppu: x, conv_states, and q/k/v outputs must be BF16");
  RuntimeCheck(
      is_type<int32_t>(cache_indices.dtype()) && is_type<int32_t>(query_start_loc.dtype()) &&
          cache_indices.is_contiguous() && query_start_loc.is_contiguous(),
      "causal_conv1d_split_qkv_ppu: cache_indices and query_start_loc must be contiguous int32");

  const int32_t input_tokens = static_cast<int32_t>(x.size(0));
  const int32_t out_tokens = static_cast<int32_t>(q_out.size(0));
  const int32_t num_seqs = static_cast<int32_t>(query_start_loc.size(0)) - 1;
  if (input_tokens == 0 || out_tokens == 0 || num_seqs <= 0 || max_seqlen <= 0) return;

  RuntimeCheck(cache_indices.size(0) >= num_seqs, "causal_conv1d_split_qkv_ppu: cache_indices too short for num_seqs");
  const int32_t D = q_dim + k_dim + v_dim;
  RuntimeCheck(q_dim >= 0 && k_dim >= 0 && v_dim >= 0 && D > 0, "causal_conv1d_split_qkv_ppu: invalid q/k/v dims");
  RuntimeCheck(x.size(1) == D, "causal_conv1d_split_qkv_ppu: x.size(1) mismatch");
  RuntimeCheck(
      q_out.size(0) == out_tokens && k_out.size(0) == out_tokens && v_out.size(0) == out_tokens &&
          q_out.size(1) == q_dim && k_out.size(1) == k_dim && v_out.size(1) == v_dim && out_tokens <= input_tokens,
      "causal_conv1d_split_qkv_ppu: output shape mismatch");
  RuntimeCheck(weight.size(0) == D && weight.size(1) == 4, "causal_conv1d_split_qkv_ppu: weight must be [D, 4]");
  RuntimeCheck(
      conv_states.size(1) == 3 && conv_states.size(2) == D,
      "causal_conv1d_split_qkv_ppu: conv_states must be [slots, 3, D]");
  RuntimeCheck(
      (q_dim % kBlockD) == 0 && (k_dim % kBlockD) == 0 && (v_dim % kBlockD) == 0,
      "causal_conv1d_split_qkv_ppu: q/k/v dims must be multiples of 128");
  RuntimeCheck(
      x.stride(1) == 1 && (x.stride(0) % 4) == 0 && (reinterpret_cast<uintptr_t>(x.data_ptr()) % 8u) == 0u,
      "causal_conv1d_split_qkv_ppu: x must be 8B-aligned with inner stride 1 and row stride % 4 == 0");
  RuntimeCheck(
      conv_states.stride(2) == 1 && (conv_states.stride(1) % 4) == 0 && (conv_states.stride(0) % 4) == 0 &&
          (reinterpret_cast<uintptr_t>(conv_states.data_ptr()) % 8u) == 0u,
      "causal_conv1d_split_qkv_ppu: conv_states must be 8B-aligned with strides % 4 == 0");
  RuntimeCheck(
      q_out.stride(1) == 1 && (q_out.stride(0) % 4) == 0 && q_out.stride(0) >= q_dim && k_out.stride(1) == 1 &&
          (k_out.stride(0) % 4) == 0 && k_out.stride(0) >= k_dim && v_out.stride(1) == 1 &&
          (v_out.stride(0) % 4) == 0 && v_out.stride(0) >= v_dim &&
          (reinterpret_cast<uintptr_t>(q_out.data_ptr()) % 8u) == 0u &&
          (reinterpret_cast<uintptr_t>(k_out.data_ptr()) % 8u) == 0u &&
          (reinterpret_cast<uintptr_t>(v_out.data_ptr()) % 8u) == 0u,
      "causal_conv1d_split_qkv_ppu: q/k/v outputs must be inner-contiguous, 8B-aligned, with row stride % 4 == 0");
  const bool w_fp32_chk = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
  RuntimeCheck(
      (w_fp32_chk || is_type<bf16_t>(weight.dtype())) && weight.is_contiguous() &&
          (reinterpret_cast<uintptr_t>(weight.data_ptr()) % (w_fp32_chk ? 16u : 8u)) == 0u,
      "causal_conv1d_split_qkv_ppu: weight must be contiguous BF16/FP32 and vector-aligned");
  if (has_bias) {
    const bool b_fp32_chk = (bias.dtype().code == kDLFloat && bias.dtype().bits == 32);
    RuntimeCheck(
        bias.ndim() == 1 && bias.size(0) == D && bias.device().device_type == kDLCUDA &&
            bias.device().device_id == dev.device_id && (b_fp32_chk || is_type<bf16_t>(bias.dtype())) &&
            bias.is_contiguous() && (reinterpret_cast<uintptr_t>(bias.data_ptr()) % (b_fp32_chk ? 16u : 8u)) == 0u,
        "causal_conv1d_split_qkv_ppu: bias must be contiguous BF16/FP32 [D] on same CUDA device and vector-aligned");
  }
  if (has_init) {
    RuntimeCheck(
        has_initial_state.ndim() == 1 && has_initial_state.size(0) >= num_seqs &&
            has_initial_state.device().device_type == kDLCUDA &&
            has_initial_state.device().device_id == dev.device_id && has_initial_state.is_contiguous() &&
            has_initial_state.dtype().bits == 8,
        "causal_conv1d_split_qkv_ppu: has_initial_state must be contiguous 1-byte [>=num_seqs] on same CUDA device");
  }

  int cp_mode = 0;
  int32_t cp_rank_rows = 0;
  uint32_t cp_shift = 0u;
  uint32_t cp_mask = 0u;
  FastDivMod32 cp_fm{};
  if (cp_rank_major_size > 1) {
    RuntimeCheck(
        (input_tokens % cp_rank_major_size) == 0,
        "causal_conv1d_split_qkv_ppu: rank-major input rows must be divisible by cp_rank_major_size");
    cp_rank_rows = input_tokens / cp_rank_major_size;
    const uint32_t cp_u32 = static_cast<uint32_t>(cp_rank_major_size);
    if ((cp_u32 & (cp_u32 - 1u)) == 0u) {
      cp_mode = 1;
      cp_shift = static_cast<uint32_t>(__builtin_ctz(cp_u32));
      cp_mask = cp_u32 - 1u;
    } else {
      cp_mode = 2;
      cp_fm = FastDivMod32::make(cp_u32);
    }
  }

  Params p{};
  p.x = static_cast<const __nv_bfloat16*>(x.data_ptr());
  p.weight = weight.data_ptr();
  p.bias = has_bias ? bias.data_ptr() : nullptr;
  p.conv_states = static_cast<__nv_bfloat16*>(conv_states.data_ptr());
  p.has_initial_state = has_init ? static_cast<const uint8_t*>(has_initial_state.data_ptr()) : nullptr;
  p.cache_indices = static_cast<const int32_t*>(cache_indices.data_ptr());
  p.query_start_loc = static_cast<const int32_t*>(query_start_loc.data_ptr());
  p.q_out = static_cast<__nv_bfloat16*>(q_out.data_ptr());
  p.k_out = static_cast<__nv_bfloat16*>(k_out.data_ptr());
  p.v_out = static_cast<__nv_bfloat16*>(v_out.data_ptr());
  p.stride_x_tok = x.stride(0);
  p.stride_q_tok = q_out.stride(0);
  p.stride_k_tok = k_out.stride(0);
  p.stride_v_tok = v_out.stride(0);
  p.stride_cs_slot = conv_states.stride(0);
  p.stride_cs_tap = conv_states.stride(1);
  p.q_dim = q_dim;
  p.k_dim = k_dim;
  p.v_dim = v_dim;
  p.num_seqs = num_seqs;
  p.num_slots = static_cast<int32_t>(conv_states.size(0));
  p.cp_rank_rows = cp_rank_rows;
  p.cp_shift = cp_shift;
  p.cp_mask = cp_mask;
  p.cp_fm = cp_fm;

  const uint32_t grid_t = static_cast<uint32_t>((max_seqlen + kTokensPerCTA - 1) / kTokensPerCTA);
  const uint32_t grid_d = static_cast<uint32_t>(D / kBlockD);
  RuntimeCheck(
      grid_t <= 65535u && static_cast<uint32_t>(num_seqs) <= 65535u,
      "causal_conv1d_split_qkv_ppu: gridDim.y/z exceeds 65535");
  // Put grid_d on blockIdx.x so CTAs covering the same token rows run together
  // for DRAM row-buffer & TLB locality across channels.
  const dim3 grid(grid_d, grid_t, static_cast<uint32_t>(num_seqs));
  const dim3 block(kWarps * 32);

  const bool w_fp32 = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
  const bool b_fp32 = has_bias && (bias.dtype().code == kDLFloat && bias.dtype().bits == 32);

  auto launch = [&](auto w_tag, auto b_tag, auto hb_tag, auto hi_tag, auto s_tag, auto cp_tag) {
    using WT = decltype(w_tag);
    using BT = decltype(b_tag);
    constexpr bool kHB = decltype(hb_tag)::value;
    constexpr bool kHI = decltype(hi_tag)::value;
    constexpr bool kS = decltype(s_tag)::value;
    constexpr int kCM = decltype(cp_tag)::value;
    LaunchKernel(grid, block, dev)(causal_conv1d_split_qkv_kernel<WT, BT, kHB, kHI, kS, kCM>, p);
  };

  auto dispatch_cp = [&](auto w_tag, auto b_tag, auto hb_tag, auto hi_tag, auto s_tag) {
    if (cp_mode == 0)
      launch(w_tag, b_tag, hb_tag, hi_tag, s_tag, std::integral_constant<int, 0>{});
    else if (cp_mode == 1)
      launch(w_tag, b_tag, hb_tag, hi_tag, s_tag, std::integral_constant<int, 1>{});
    else
      launch(w_tag, b_tag, hb_tag, hi_tag, s_tag, std::integral_constant<int, 2>{});
  };

  auto dispatch_silu = [&](auto w_tag, auto b_tag, auto hb_tag, auto hi_tag) {
    if (silu_activation)
      dispatch_cp(w_tag, b_tag, hb_tag, hi_tag, std::true_type{});
    else
      dispatch_cp(w_tag, b_tag, hb_tag, hi_tag, std::false_type{});
  };

  auto dispatch_init = [&](auto w_tag, auto b_tag, auto hb_tag) {
    if (has_init)
      dispatch_silu(w_tag, b_tag, hb_tag, std::true_type{});
    else
      dispatch_silu(w_tag, b_tag, hb_tag, std::false_type{});
  };

  auto dispatch_bias = [&](auto w_tag) {
    if (!has_bias) {
      dispatch_init(w_tag, float{}, std::false_type{});
    } else if (b_fp32) {
      dispatch_init(w_tag, float{}, std::true_type{});
    } else {
      dispatch_init(w_tag, __nv_bfloat16{}, std::true_type{});
    }
  };

  if (w_fp32)
    dispatch_bias(float{});
  else
    dispatch_bias(__nv_bfloat16{});
}

}  // namespace sglang::causal_conv1d_split_qkv_ppu

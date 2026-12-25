// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Quantize-Before-AllGather FP8 Pack & Unpack-Interleave
// CUDA JIT kernels for Kimi-K3 Context-Parallel (CP16) Prefill.
//
// Per-token FP8 E4M3 quantization is row-independent. Quantizing each CP rank's
// local BF16 shard `[local_rows, H]` into a 16B-aligned packed buffer
// `[physical_rank_len, (H + 16) / 2]` (viewed as BF16 for native PCCL /
// symmetric-memory AllGather compatibility):
//   - Cuts CP AllGather wire bytes by 2.00x (469.8 MB -> 235.4 MB on 32K)
//   - Cuts FP8 quantization work by 16x (32768 -> 2048 rows/rank)
//   - Cuts post-AllGather interleave HBM traffic by 1.50x (FP8 1B vs BF16 2B)
//   - Preserves bit-for-bit identical FP8 E4M3 values and FP32 scales to
//     `per_token_quant_fp8.cuh` (`abs.bf16x2` + `max.bf16x2` +
//     `cvt.rn.satfinite.e4m3x2.f32`).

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

namespace sglang::cp_fp8_allgather_ppu {

constexpr float kFp8E4M3Max = 448.0f;
constexpr int kScalePadBytes = 16;  // 4B float32 scale + 12B zero padding (16B row alignment)
constexpr int kPackThreads = 256;
constexpr int kPackWarps = kPackThreads / 32;
constexpr int64_t kRegResidentMaxHidden = static_cast<int64_t>(kPackThreads) * 2 * 16;  // 8192 BF16s (4 uint4/thr)
constexpr int64_t kMaxGridX = 65535;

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

__device__ __forceinline__ uint4 ld_u4_ca(const void* ptr) {
  return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ void st_u4(void* ptr, uint4 v) {
  *reinterpret_cast<uint4*>(ptr) = v;
}

__device__ __forceinline__ uint16_t cvt_bf16x2_to_e4m3x2(uint32_t bf16x2_bits, float scale_inv) {
  __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(&bf16x2_bits);
  float val_a = __bfloat162float(pair.x) * scale_inv;
  float val_b = __bfloat162float(pair.y) * scale_inv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed_fp8x2;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed_fp8x2) : "f"(val_b), "f"(val_a));
  return packed_fp8x2;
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
  float mx = fmaxf(__bfloat162float(cur.x), fabsf(__bfloat162float(val.x)));
  float my = fmaxf(__bfloat162float(cur.y), fabsf(__bfloat162float(val.y)));
  __nv_bfloat162 res = __floats2bfloat162_rn(mx, my);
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

__device__ __forceinline__ uint4 quant_bf16x16_to_e4m3_u4(uint4 v0, uint4 v1, float scale_inv) {
  uint16_t p0 = cvt_bf16x2_to_e4m3x2(v0.x, scale_inv);
  uint16_t p1 = cvt_bf16x2_to_e4m3x2(v0.y, scale_inv);
  uint16_t p2 = cvt_bf16x2_to_e4m3x2(v0.z, scale_inv);
  uint16_t p3 = cvt_bf16x2_to_e4m3x2(v0.w, scale_inv);
  uint16_t p4 = cvt_bf16x2_to_e4m3x2(v1.x, scale_inv);
  uint16_t p5 = cvt_bf16x2_to_e4m3x2(v1.y, scale_inv);
  uint16_t p6 = cvt_bf16x2_to_e4m3x2(v1.z, scale_inv);
  uint16_t p7 = cvt_bf16x2_to_e4m3x2(v1.w, scale_inv);
  uint4 out_u4;
  out_u4.x = static_cast<uint32_t>(p0) | (static_cast<uint32_t>(p1) << 16);
  out_u4.y = static_cast<uint32_t>(p2) | (static_cast<uint32_t>(p3) << 16);
  out_u4.z = static_cast<uint32_t>(p4) | (static_cast<uint32_t>(p5) << 16);
  out_u4.w = static_cast<uint32_t>(p6) | (static_cast<uint32_t>(p7) << 16);
  return out_u4;
}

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
    const uint64_t m = ((((1ULL << l) - static_cast<uint64_t>(divisor)) << 32) / divisor) + 1ULL;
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

// ---------------------------------------------------------------------------
// Kernel 1: Local BF16 -> Packed [FP8_E4M3 (H bytes) | float32 scale (4B) | 12B pad]
// 256 threads/row (8 warps, 0B dynamic SMEM, 64B static warp reduction scratch).
// For H <= 8192 (kRegResident=true), holds <=4 uint4s/thread in registers for a
// single HBM read and 1 barrier per row; for H > 8192, uses a 2-pass L1-cached
// scan with identical 0B dynamic SMEM occupancy.
// Zero-fills rows [local_logical_len, physical_rank_len) directly in-kernel.
// ---------------------------------------------------------------------------
template <bool kRegResident>
__global__ __launch_bounds__(kPackThreads) void quant_fp8_pack_rows_kernel(
    const __nv_bfloat16* __restrict__ input,
    uint8_t* __restrict__ packed_out,
    int64_t input_row_stride,
    int64_t hidden_dim,
    int64_t local_logical_len,
    int64_t physical_rank_len) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t packed_row_bytes = hidden_dim + kScalePadBytes;
  const int64_t num_u4_bf16 = hidden_dim >> 3;  // 8 BF16s per uint4
  const int64_t num_u4_fp8 = hidden_dim >> 4;   // 16 FP8s per uint4

  __shared__ uint32_t sm_max[2][kPackWarps];
  int buf = 0;

  for (int64_t row = static_cast<int64_t>(blockIdx.x); row < physical_rank_len;
       row += static_cast<int64_t>(gridDim.x)) {
    uint8_t* dst_row = packed_out + row * packed_row_bytes;
    if (row >= local_logical_len) {
      const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
      for (int64_t i = tid; i < num_u4_fp8; i += kPackThreads) {
        st_u4(dst_row + i * 16, zero_u4);
      }
      if (tid == 0) {
        st_u4(dst_row + hidden_dim, zero_u4);
      }
      continue;
    }

    const __nv_bfloat16* src_row = input + row * input_row_stride;
    uint32_t max_bits = 0u;
    uint4 v0a{}, v0b{}, v1a{}, v1b{};
    const bool has0 = (static_cast<int64_t>(tid) < num_u4_fp8);
    const bool has1 = (static_cast<int64_t>(tid) + kPackThreads < num_u4_fp8);

    if constexpr (kRegResident) {
      if (has0) {
        const int64_t i0 = static_cast<int64_t>(tid);
        v0a = ld_u4_cs(src_row + (i0 * 2) * 8);
        v0b = ld_u4_cs(src_row + (i0 * 2 + 1) * 8);
        max_bits = bf16x2_abs_max_update(max_bits, v0a.x);
        max_bits = bf16x2_abs_max_update(max_bits, v0a.y);
        max_bits = bf16x2_abs_max_update(max_bits, v0a.z);
        max_bits = bf16x2_abs_max_update(max_bits, v0a.w);
        max_bits = bf16x2_abs_max_update(max_bits, v0b.x);
        max_bits = bf16x2_abs_max_update(max_bits, v0b.y);
        max_bits = bf16x2_abs_max_update(max_bits, v0b.z);
        max_bits = bf16x2_abs_max_update(max_bits, v0b.w);
      }
      if (has1) {
        const int64_t i1 = static_cast<int64_t>(tid) + kPackThreads;
        v1a = ld_u4_cs(src_row + (i1 * 2) * 8);
        v1b = ld_u4_cs(src_row + (i1 * 2 + 1) * 8);
        max_bits = bf16x2_abs_max_update(max_bits, v1a.x);
        max_bits = bf16x2_abs_max_update(max_bits, v1a.y);
        max_bits = bf16x2_abs_max_update(max_bits, v1a.z);
        max_bits = bf16x2_abs_max_update(max_bits, v1a.w);
        max_bits = bf16x2_abs_max_update(max_bits, v1b.x);
        max_bits = bf16x2_abs_max_update(max_bits, v1b.y);
        max_bits = bf16x2_abs_max_update(max_bits, v1b.z);
        max_bits = bf16x2_abs_max_update(max_bits, v1b.w);
      }
    } else {
      for (int64_t i = tid; i < num_u4_bf16; i += kPackThreads) {
        uint4 v = ld_u4_ca(src_row + i * 8);
        max_bits = bf16x2_abs_max_update(max_bits, v.x);
        max_bits = bf16x2_abs_max_update(max_bits, v.y);
        max_bits = bf16x2_abs_max_update(max_bits, v.z);
        max_bits = bf16x2_abs_max_update(max_bits, v.w);
      }
    }

    // 32-lane sub-warp reduction followed by 8-warp shared reduction (1 barrier/row).
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      uint32_t tmp = __shfl_xor_sync(0xffffffffu, max_bits, offset);
      max_bits = bf16x2_max(max_bits, tmp);
    }
    if (lane == 0) {
      sm_max[buf][warp_id] = max_bits;
    }
    __syncthreads();

    uint32_t row_max_bits = sm_max[buf][0];
#pragma unroll
    for (int w = 1; w < kPackWarps; ++w) {
      row_max_bits = bf16x2_max(row_max_bits, sm_max[buf][w]);
    }
    buf ^= 1;

    __nv_bfloat162 max_bf2 = *reinterpret_cast<const __nv_bfloat162*>(&row_max_bits);
    const float row_max = fmaxf(__bfloat162float(max_bf2.x), __bfloat162float(max_bf2.y));
    const float scale = exact_div_e4m3_max_f32(row_max);
    const float scale_inv = (scale >= 1.17549435e-38f) ? exact_rcp_f32(scale) : 0.0f;

    if constexpr (kRegResident) {
      if (has0) {
        st_u4(dst_row + static_cast<int64_t>(tid) * 16, quant_bf16x16_to_e4m3_u4(v0a, v0b, scale_inv));
      }
      if (has1) {
        st_u4(dst_row + (static_cast<int64_t>(tid) + kPackThreads) * 16, quant_bf16x16_to_e4m3_u4(v1a, v1b, scale_inv));
      }
    } else {
      for (int64_t i = tid; i < num_u4_fp8; i += kPackThreads) {
        uint4 v0 = ld_u4_ca(src_row + (2 * i) * 8);
        uint4 v1 = ld_u4_ca(src_row + (2 * i + 1) * 8);
        st_u4(dst_row + i * 16, quant_bf16x16_to_e4m3_u4(v0, v1, scale_inv));
      }
    }
    if (tid == 0) {
      uint32_t s_bits = *reinterpret_cast<const uint32_t*>(&scale);
      st_u4(dst_row + hidden_dim, make_uint4(s_bits, 0u, 0u, 0u));
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Unpack + Interleave Gathered Packed FP8 -> Contiguous (output_q, output_s)
// 256 threads/row (8 warps), streaming uint4 loads/stores, 0B SMEM.
// ---------------------------------------------------------------------------
template <bool kHasGatherIndex, bool kCpPow2, typename IdxT>
__global__ __launch_bounds__(kPackThreads) void unpack_interleave_fp8_rows_kernel(
    const uint8_t* __restrict__ gathered_packed,
    uint8_t* __restrict__ output_q,
    float* __restrict__ output_s,
    const IdxT* __restrict__ gather_index,
    int64_t hidden_dim,
    int64_t input_rows,
    int64_t output_rows,
    int64_t cp_size,
    int64_t rank_rows,
    uint32_t cp_shift,
    uint32_t cp_mask,
    FastDivMod32 cp_fm) {
  const int tid = static_cast<int>(threadIdx.x);
  const int64_t packed_row_bytes = hidden_dim + kScalePadBytes;
  const int64_t num_u4 = hidden_dim >> 4;  // 16 FP8 bytes per uint4

  for (int64_t t = static_cast<int64_t>(blockIdx.x); t < output_rows; t += static_cast<int64_t>(gridDim.x)) {
    int64_t src_row;
    if constexpr (kHasGatherIndex) {
      src_row = static_cast<int64_t>(gather_index[t]);
    } else if constexpr (kCpPow2) {
      const uint64_t u = static_cast<uint64_t>(t);
      src_row = static_cast<int64_t>(u & cp_mask) * rank_rows + static_cast<int64_t>(u >> cp_shift);
    } else if (t <= static_cast<int64_t>(UINT32_MAX)) {
      uint32_t pos, r;
      cp_fm.divmod(static_cast<uint32_t>(t), pos, r);
      src_row = static_cast<int64_t>(r) * rank_rows + static_cast<int64_t>(pos);
    } else {
      src_row = (t % cp_size) * rank_rows + (t / cp_size);
    }

    uint8_t* dst = output_q + t * hidden_dim;
    if (src_row < 0 || src_row >= input_rows) {
      const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
      for (int64_t i = tid; i < num_u4; i += kPackThreads) {
        st_u4(dst + i * 16, zero_u4);
      }
      if (tid == 0) output_s[t] = 0.0f;
      continue;
    }

    const uint8_t* src = gathered_packed + src_row * packed_row_bytes;
    for (int64_t i = tid; i < num_u4; i += kPackThreads) {
      st_u4(dst + i * 16, ld_u4_cs(src + i * 16));
    }
    if (tid == 0) {
      output_s[t] = *reinterpret_cast<const float*>(src + hidden_dim);
    }
  }
}

inline bool ranges_overlap(const void* p1, size_t b1, const void* p2, size_t b2) {
  if (b1 == 0 || b2 == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
  return (a0 < b0) ? ((b0 - a0) < b1) : ((a0 - b0) < b2);
}

void quant_pack(
    const tvm::ffi::TensorView input,
    const tvm::ffi::TensorView packed_out,
    int64_t local_logical_len,
    int64_t physical_rank_len) {
  using namespace host;

  RuntimeCheck(input.ndim() == 2 && packed_out.ndim() == 2, "cp_fp8_allgather_ppu::quant_pack requires 2D tensors");
  RuntimeCheck(
      input.dtype().code == kDLBfloat && input.dtype().bits == 16 && input.dtype().lanes == 1 &&
          packed_out.dtype().code == kDLBfloat && packed_out.dtype().bits == 16 && packed_out.dtype().lanes == 1,
      "cp_fp8_allgather_ppu::quant_pack requires scalar bfloat16 tensors");
  const auto dev = input.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && packed_out.device().device_type == kDLCUDA &&
          packed_out.device().device_id == dev.device_id,
      "cp_fp8_allgather_ppu::quant_pack requires tensors on the same CUDA device");
  RuntimeCheck(physical_rank_len >= 0, "cp_fp8_allgather_ppu::quant_pack physical_rank_len must be >= 0");
  const int64_t hidden_dim = input.size(1);
  RuntimeCheck(
      hidden_dim > 0 && hidden_dim <= INT64_MAX - kScalePadBytes && (hidden_dim % 16) == 0,
      "cp_fp8_allgather_ppu::quant_pack requires hidden_dim % 16 == 0");
  const uint64_t row_out_bytes = static_cast<uint64_t>(hidden_dim) + static_cast<uint64_t>(kScalePadBytes);
  const int64_t in_stride0 = input.stride(0);
  RuntimeCheck(
      input.stride(1) == 1 && in_stride0 >= 0 && (in_stride0 % 8) == 0,
      "cp_fp8_allgather_ppu::quant_pack requires contiguous inner dim and non-negative 16B-aligned row stride");
  RuntimeCheck(
      packed_out.size(0) == physical_rank_len && packed_out.size(1) >= 0 &&
          static_cast<uint64_t>(packed_out.size(1)) == (row_out_bytes >> 1) && packed_out.is_contiguous(),
      "cp_fp8_allgather_ppu::quant_pack packed_out shape mismatch");
  RuntimeCheck(
      local_logical_len >= 0 && local_logical_len <= input.size(0) && local_logical_len <= physical_rank_len,
      "cp_fp8_allgather_ppu::quant_pack local_logical_len out of bounds");
  if (physical_rank_len == 0) return;

  const void* in_ptr = input.data_ptr();
  void* out_ptr = packed_out.data_ptr();
  RuntimeCheck(
      (local_logical_len == 0 || in_ptr != nullptr) && out_ptr != nullptr &&
          (local_logical_len == 0 || (reinterpret_cast<uintptr_t>(in_ptr) % 16u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(out_ptr) % 16u) == 0u),
      "cp_fp8_allgather_ppu::quant_pack requires non-null 16B-aligned input and packed_out pointers");
  if (local_logical_len > 0) {
    RuntimeCheck(
        local_logical_len <= 1 || in_stride0 <= (INT64_MAX - hidden_dim) / (local_logical_len - 1),
        "cp_fp8_allgather_ppu::quant_pack input stride overflow");
    const int64_t in_elem_span = (local_logical_len > 1 ? (local_logical_len - 1) * in_stride0 : 0) + hidden_dim;
    RuntimeCheck(
        static_cast<uint64_t>(in_elem_span) <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(__nv_bfloat16)) &&
            static_cast<uint64_t>(physical_rank_len) <= (static_cast<uint64_t>(UINTPTR_MAX) / row_out_bytes),
        "cp_fp8_allgather_ppu::quant_pack byte span overflow");
    const size_t in_bytes = static_cast<size_t>(in_elem_span) * sizeof(__nv_bfloat16);
    const size_t out_bytes = static_cast<size_t>(static_cast<uint64_t>(physical_rank_len) * row_out_bytes);
    RuntimeCheck(
        !ranges_overlap(out_ptr, out_bytes, in_ptr, in_bytes),
        "cp_fp8_allgather_ppu::quant_pack input and packed_out must not alias");
  }
  const uint32_t grid = static_cast<uint32_t>(physical_rank_len < kMaxGridX ? physical_rank_len : kMaxGridX);
  if (hidden_dim <= kRegResidentMaxHidden) {
    LaunchKernel(grid, kPackThreads, dev)(
        quant_fp8_pack_rows_kernel<true>,
        static_cast<const __nv_bfloat16*>(in_ptr),
        static_cast<uint8_t*>(out_ptr),
        in_stride0,
        hidden_dim,
        local_logical_len,
        physical_rank_len);
  } else {
    LaunchKernel(grid, kPackThreads, dev)(
        quant_fp8_pack_rows_kernel<false>,
        static_cast<const __nv_bfloat16*>(in_ptr),
        static_cast<uint8_t*>(out_ptr),
        in_stride0,
        hidden_dim,
        local_logical_len,
        physical_rank_len);
  }
}

void unpack_interleave(
    const tvm::ffi::TensorView gathered_packed,
    const tvm::ffi::TensorView output_q,
    const tvm::ffi::TensorView output_s,
    const tvm::ffi::TensorView gather_index,
    int64_t cp_size,
    int64_t rank_rows,
    bool has_gather_index) {
  using namespace host;

  RuntimeCheck(
      gathered_packed.ndim() == 2 && output_q.ndim() == 2 &&
          (output_s.ndim() == 1 || (output_s.ndim() == 2 && output_s.size(1) == 1)),
      "cp_fp8_allgather_ppu::unpack_interleave unexpected tensor rank");
  const int64_t output_rows = output_q.size(0);
  if (output_rows <= 0) return;

  const int64_t hidden_dim = output_q.size(1);
  const int64_t input_rows = gathered_packed.size(0);
  RuntimeCheck(
      hidden_dim > 0 && (hidden_dim % 16) == 0,
      "cp_fp8_allgather_ppu::unpack_interleave requires hidden_dim % 16 == 0");
  RuntimeCheck(
      gathered_packed.dtype().bits == 16 && output_q.dtype().bits == 8 && output_s.dtype().code == kDLFloat &&
          output_s.dtype().bits == 32,
      "cp_fp8_allgather_ppu::unpack_interleave unexpected tensor dtype");
  RuntimeCheck(
      gathered_packed.is_contiguous() && output_q.is_contiguous() && output_s.is_contiguous(),
      "cp_fp8_allgather_ppu::unpack_interleave requires contiguous tensors");
  RuntimeCheck(output_s.size(0) == output_rows, "cp_fp8_allgather_ppu::unpack_interleave output_s length mismatch");
  RuntimeCheck(
      ((reinterpret_cast<uintptr_t>(gathered_packed.data_ptr()) % 16u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(output_q.data_ptr()) % 16u) == 0u) &&
          ((reinterpret_cast<uintptr_t>(output_s.data_ptr()) % 4u) == 0u),
      "cp_fp8_allgather_ppu::unpack_interleave requires 16B-aligned payload and 4B-aligned scales");
  RuntimeCheck(
      gathered_packed.size(1) * 2 == hidden_dim + kScalePadBytes,
      "cp_fp8_allgather_ppu::unpack_interleave gathered_packed width mismatch");
  RuntimeCheck(
      cp_size > 0 && cp_size <= static_cast<int64_t>(UINT32_MAX) && rank_rows > 0,
      "cp_fp8_allgather_ppu::unpack_interleave invalid cp_size/rank_rows");

  const uint32_t grid = static_cast<uint32_t>(output_rows < kMaxGridX ? output_rows : kMaxGridX);
  const auto dev = gathered_packed.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && output_q.device().device_type == kDLCUDA &&
          output_s.device().device_type == kDLCUDA && output_q.device().device_id == dev.device_id &&
          output_s.device().device_id == dev.device_id,
      "cp_fp8_allgather_ppu::unpack_interleave requires tensors on the same CUDA device");
  const uint32_t cp_u32 = static_cast<uint32_t>(cp_size);
  const bool cp_pow2 = (cp_u32 & (cp_u32 - 1u)) == 0u;
  const uint32_t cp_shift = cp_pow2 ? static_cast<uint32_t>(__builtin_ctz(cp_u32)) : 0u;
  const uint32_t cp_mask = cp_pow2 ? (cp_u32 - 1u) : 0u;
  const FastDivMod32 cp_fm = has_gather_index ? FastDivMod32{} : FastDivMod32::make(cp_u32);

  auto launch = [&](auto has_idx_tag, auto pow2_tag, auto idx_tag) {
    constexpr bool kHI = decltype(has_idx_tag)::value;
    constexpr bool kP2 = decltype(pow2_tag)::value;
    using IT = decltype(idx_tag);
    LaunchKernel(grid, kPackThreads, dev)(
        unpack_interleave_fp8_rows_kernel<kHI, kP2, IT>,
        static_cast<const uint8_t*>(gathered_packed.data_ptr()),
        static_cast<uint8_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        kHI ? static_cast<const IT*>(gather_index.data_ptr()) : nullptr,
        hidden_dim,
        input_rows,
        output_rows,
        cp_size,
        rank_rows,
        cp_shift,
        cp_mask,
        cp_fm);
  };

  if (!has_gather_index) {
    if (cp_pow2)
      launch(std::false_type{}, std::true_type{}, int64_t{});
    else
      launch(std::false_type{}, std::false_type{}, int64_t{});
  } else {
    RuntimeCheck(
        gather_index.device().device_type == kDLCUDA && gather_index.device().device_id == dev.device_id,
        "cp_fp8_allgather_ppu::unpack_interleave gather_index must reside on the same CUDA device");
    RuntimeCheck(
        gather_index.ndim() == 1 && gather_index.size(0) >= output_rows && gather_index.is_contiguous() &&
            gather_index.dtype().code == kDLInt && (gather_index.dtype().bits == 32 || gather_index.dtype().bits == 64),
        "cp_fp8_allgather_ppu::unpack_interleave invalid gather_index shape/dtype/contiguity");
    if (gather_index.dtype().bits == 32) {
      launch(std::true_type{}, std::false_type{}, int32_t{});
    } else {
      launch(std::true_type{}, std::false_type{}, int64_t{});
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Tiny Fused Rank-Major -> Logical Sequence Interleave for (f_a, beta)
// Reads strided BF16 `fa_in [gathered_rows, fa_dim]` and `beta_in [gathered_rows, beta_dim]`
// in CP rank-major order and writes contiguous logical-order `(fa_out, beta_out)`.
// 16 threads (half-warp) per token -> 16 tokens per 256-thread CTA, 0B SMEM.
// ---------------------------------------------------------------------------

template <bool kCpPow2, bool kFaVec16B>
__global__ __launch_bounds__(256) void interleave_fa_beta_kernel(
    const __nv_bfloat16* __restrict__ fa_in,
    const __nv_bfloat16* __restrict__ beta_in,
    __nv_bfloat16* __restrict__ fa_out,
    __nv_bfloat16* __restrict__ beta_out,
    int64_t fa_in_stride,
    int64_t beta_in_stride,
    int64_t fa_dim,
    int64_t beta_dim,
    int64_t input_rows,
    int64_t output_rows,
    int64_t rank_rows,
    uint32_t cp_shift,
    uint32_t cp_mask,
    FastDivMod32 cp_fm) {
  const uint32_t half_warp = threadIdx.x >> 4;
  const uint32_t sub_lane = threadIdx.x & 15u;
  const int64_t t = static_cast<int64_t>(blockIdx.x) * 16 + half_warp;
  if (t >= output_rows) return;

  int64_t src_row;
  if constexpr (kCpPow2) {
    const uint32_t u = static_cast<uint32_t>(t);
    src_row = static_cast<int64_t>(u & cp_mask) * rank_rows + static_cast<int64_t>(u >> cp_shift);
  } else {
    uint32_t pos, r;
    cp_fm.divmod(static_cast<uint32_t>(t), pos, r);
    src_row = static_cast<int64_t>(r) * rank_rows + static_cast<int64_t>(pos);
  }

  __nv_bfloat16* fa_dst = fa_out + t * fa_dim;
  __nv_bfloat16* beta_dst = beta_out + t * beta_dim;

  if (src_row < 0 || src_row >= input_rows) {
    if constexpr (kFaVec16B) {
      const uint4 z = make_uint4(0u, 0u, 0u, 0u);
      const int64_t num_u4 = fa_dim >> 3;
      for (int64_t j = sub_lane; j < num_u4; j += 16) {
        st_u4(fa_dst + j * 8, z);
      }
    } else {
      const __nv_bfloat16 z_bf = __float2bfloat16(0.0f);
      for (int64_t j = sub_lane; j < fa_dim; j += 16) {
        fa_dst[j] = z_bf;
      }
    }
    const __nv_bfloat16 z_bf = __float2bfloat16(0.0f);
    for (int64_t j = sub_lane; j < beta_dim; j += 16) {
      beta_dst[j] = z_bf;
    }
    return;
  }

  const __nv_bfloat16* fa_src = fa_in + src_row * fa_in_stride;
  const __nv_bfloat16* beta_src = beta_in + src_row * beta_in_stride;

  if constexpr (kFaVec16B) {
    const int64_t num_u4 = fa_dim >> 3;
    for (int64_t j = sub_lane; j < num_u4; j += 16) {
      st_u4(fa_dst + j * 8, ld_u4_cs(fa_src + j * 8));
    }
  } else {
    for (int64_t j = sub_lane; j < fa_dim; j += 16) {
      fa_dst[j] = fa_src[j];
    }
  }

  for (int64_t j = sub_lane; j < beta_dim; j += 16) {
    beta_dst[j] = beta_src[j];
  }
}

void interleave_fa_beta(
    const tvm::ffi::TensorView fa_in,
    const tvm::ffi::TensorView beta_in,
    const tvm::ffi::TensorView fa_out,
    const tvm::ffi::TensorView beta_out,
    int64_t cp_size,
    int64_t rank_rows) {
  using namespace host;

  RuntimeCheck(
      fa_in.ndim() == 2 && beta_in.ndim() == 2 && fa_out.ndim() == 2 && beta_out.ndim() == 2,
      "cp_fp8_allgather_ppu::interleave_fa_beta requires 2D tensors");
  const int64_t output_rows = fa_out.size(0);
  if (output_rows <= 0) return;

  const int64_t input_rows = fa_in.size(0);
  const int64_t fa_dim = fa_in.size(1);
  const int64_t beta_dim = beta_in.size(1);
  const auto dev = fa_in.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && beta_in.device().device_type == kDLCUDA && fa_out.device().device_type == kDLCUDA &&
          beta_out.device().device_type == kDLCUDA && beta_in.device().device_id == dev.device_id &&
          fa_out.device().device_id == dev.device_id && beta_out.device().device_id == dev.device_id,
      "cp_fp8_allgather_ppu::interleave_fa_beta requires tensors on the same CUDA device");
  RuntimeCheck(
      fa_in.dtype().code == kDLBfloat && fa_in.dtype().bits == 16 && beta_in.dtype().code == kDLBfloat &&
          beta_in.dtype().bits == 16 && fa_out.dtype().code == kDLBfloat && fa_out.dtype().bits == 16 &&
          beta_out.dtype().code == kDLBfloat && beta_out.dtype().bits == 16,
      "cp_fp8_allgather_ppu::interleave_fa_beta requires bfloat16 tensors");
  RuntimeCheck(
      beta_in.size(0) == input_rows && beta_out.size(0) == output_rows && fa_out.size(1) == fa_dim &&
          beta_out.size(1) == beta_dim,
      "cp_fp8_allgather_ppu::interleave_fa_beta shape mismatch");
  RuntimeCheck(
      fa_in.stride(1) == 1 && beta_in.stride(1) == 1 && fa_out.is_contiguous() && beta_out.is_contiguous(),
      "cp_fp8_allgather_ppu::interleave_fa_beta requires inner-contiguous inputs and contiguous outputs");
  RuntimeCheck(
      cp_size > 0 && cp_size <= static_cast<int64_t>(UINT32_MAX) && rank_rows > 0 &&
          output_rows <= static_cast<int64_t>(UINT32_MAX),
      "cp_fp8_allgather_ppu::interleave_fa_beta invalid cp_size/rank_rows/output_rows");

  const uint32_t cp_u32 = static_cast<uint32_t>(cp_size);
  const bool cp_pow2 = (cp_u32 & (cp_u32 - 1u)) == 0u;
  const uint32_t cp_shift = cp_pow2 ? static_cast<uint32_t>(__builtin_ctz(cp_u32)) : 0u;
  const uint32_t cp_mask = cp_pow2 ? (cp_u32 - 1u) : 0u;
  const FastDivMod32 cp_fm = FastDivMod32::make(cp_u32);

  const bool fa_vec16 = (fa_dim % 8 == 0) && (fa_in.stride(0) % 8 == 0) &&
                        ((reinterpret_cast<uintptr_t>(fa_in.data_ptr()) % 16u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(fa_out.data_ptr()) % 16u) == 0u);

  const uint32_t grid = static_cast<uint32_t>((output_rows + 15) / 16);

  auto launch = [&](auto pow2_tag, auto vec_tag) {
    constexpr bool kPow2 = decltype(pow2_tag)::value;
    constexpr bool kVec = decltype(vec_tag)::value;
    LaunchKernel(grid, 256, dev)(
        interleave_fa_beta_kernel<kPow2, kVec>,
        static_cast<const __nv_bfloat16*>(fa_in.data_ptr()),
        static_cast<const __nv_bfloat16*>(beta_in.data_ptr()),
        static_cast<__nv_bfloat16*>(fa_out.data_ptr()),
        static_cast<__nv_bfloat16*>(beta_out.data_ptr()),
        fa_in.stride(0),
        beta_in.stride(0),
        fa_dim,
        beta_dim,
        input_rows,
        output_rows,
        rank_rows,
        cp_shift,
        cp_mask,
        cp_fm);
  };

  if (cp_pow2) {
    if (fa_vec16)
      launch(std::true_type{}, std::true_type{});
    else
      launch(std::true_type{}, std::false_type{});
  } else {
    if (fa_vec16)
      launch(std::false_type{}, std::true_type{});
    else
      launch(std::false_type{}, std::false_type{});
  }
}

}  // namespace sglang::cp_fp8_allgather_ppu

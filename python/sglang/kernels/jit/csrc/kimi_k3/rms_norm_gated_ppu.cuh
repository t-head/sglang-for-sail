// SPDX-License-Identifier: Apache-2.0
// PPU High-Throughput Fused Gated RMSNorm (D=128) CUDA JIT Kernel.
//
// Optimized for inference hot paths across KDA layers (both contiguous and
// token-strided gate slices from fused projections):
//   1. 16 threads/row x 8 BF16 elements (128-bit uint4 vector loads/stores),
//      128 threads/CTA (4 warps = 8 rows/CTA), 0B shared memory, 0 __syncthreads().
//   2. 4-step 16-lane sub-warp XOR reduction with uniform full-warp participation.
//   3. Hardware SFU rsqrtf() and native PPU __ppu_sgmdf() sigmoid with
//      support for sigmoid and swish/silu activations and fp32/bf16/none weight.
//   4. 2D (token_blocks, heads) grid for strided gates eliminates 64-bit div/mod;
//      1D grid for contiguous gates; single-shot register-lean dispatch.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang::rms_norm_gated_ppu {

constexpr int kHeadDim = 128;
constexpr int kThreadsPerRow = 16;
constexpr int kElemsPerThread = kHeadDim / kThreadsPerRow;  // 8 BF16s = 1 uint4
constexpr int kThreadsPerBlock = 128;                       // 4 warps = 8 rows/CTA
constexpr int kRowsPerBlock = kThreadsPerBlock / kThreadsPerRow;
constexpr int64_t kMaxGridX = 2147483647LL;
constexpr int64_t kMaxGridY = 65535LL;

__device__ __forceinline__ float fast_sigmoid(float v) {
#if defined(__HGGC_ARCH__)
  return __ppu_sgmdf(v);
#else
  return 1.0f / (1.0f + expf(-v));
#endif
}

template <bool kSwish, int kWeightMode, bool kStrided>
__global__ void rms_norm_gated_d128_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ g,
    const void* __restrict__ weight_ptr,
    __nv_bfloat16* y,
    float eps,
    int64_t num_rows,
    int64_t num_tokens,
    int64_t num_heads,
    int64_t g_tok_stride) {
  const int lane16 = static_cast<int>(threadIdx.x) & (kThreadsPerRow - 1);
  const int row_in_blk = static_cast<int>(threadIdx.x) >> 4;
  const int col = lane16 * kElemsPerThread;

  bool valid = false;
  int64_t x_off = 0;
  int64_t g_off = 0;
  if constexpr (kStrided) {
    const int64_t tok = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
    const int64_t h = static_cast<int64_t>(blockIdx.y);
    valid = (tok < num_tokens) && (h < num_heads);
    x_off = (tok * num_heads + h) * kHeadDim + col;
    g_off = tok * g_tok_stride + h * kHeadDim + col;
  } else {
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock + row_in_blk;
    valid = (row < num_rows);
    x_off = row * kHeadDim + col;
    g_off = x_off;
  }

  uint4 xv = make_uint4(0u, 0u, 0u, 0u);
  uint4 gv = make_uint4(0u, 0u, 0u, 0u);
  if (valid) {
    xv = *reinterpret_cast<const uint4*>(x + x_off);
    gv = *reinterpret_cast<const uint4*>(g + g_off);
  }

  float wf[kElemsPerThread];
  if constexpr (kWeightMode == 1) {
    const float* w_f32 = static_cast<const float*>(weight_ptr);
    const float4 w0 = *reinterpret_cast<const float4*>(w_f32 + col);
    const float4 w1 = *reinterpret_cast<const float4*>(w_f32 + col + 4);
    wf[0] = w0.x;
    wf[1] = w0.y;
    wf[2] = w0.z;
    wf[3] = w0.w;
    wf[4] = w1.x;
    wf[5] = w1.y;
    wf[6] = w1.z;
    wf[7] = w1.w;
  } else if constexpr (kWeightMode == 2) {
    const __nv_bfloat16* w_bf16 = static_cast<const __nv_bfloat16*>(weight_ptr);
    const uint4 wv = *reinterpret_cast<const uint4*>(w_bf16 + col);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fw = __bfloat1622float2(wb[i]);
      wf[2 * i] = fw.x;
      wf[2 * i + 1] = fw.y;
    }
  }

  const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);

  const float2 fx0 = __bfloat1622float2(xb[0]);
  const float2 fx1 = __bfloat1622float2(xb[1]);
  const float2 fx2 = __bfloat1622float2(xb[2]);
  const float2 fx3 = __bfloat1622float2(xb[3]);

  float sum_sq = 0.0f;
  if (valid) {
    sum_sq = fx0.x * fx0.x;
    sum_sq = fmaf(fx0.y, fx0.y, sum_sq);
    sum_sq = fmaf(fx1.x, fx1.x, sum_sq);
    sum_sq = fmaf(fx1.y, fx1.y, sum_sq);
    sum_sq = fmaf(fx2.x, fx2.x, sum_sq);
    sum_sq = fmaf(fx2.y, fx2.y, sum_sq);
    sum_sq = fmaf(fx3.x, fx3.x, sum_sq);
    sum_sq = fmaf(fx3.y, fx3.y, sum_sq);
  }

// All 32 warp lanes participate uniformly in the 16-lane sub-warp reduction
// (no cross-half-warp leakage since d in {8,4,2,1} never flips bit 4).
#pragma unroll
  for (int d = kThreadsPerRow / 2; d >= 1; d >>= 1) {
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, d, kThreadsPerRow);
  }

  if (!valid) {
    return;
  }

  const float rstd = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHeadDim)) + eps);

  auto apply_pair = [&](float2 fx, int pair_idx, __nv_bfloat162 gb_pair) -> __nv_bfloat162 {
    float v0 = fx.x * rstd;
    float v1 = fx.y * rstd;
    if constexpr (kWeightMode != 0) {
      v0 *= wf[2 * pair_idx];
      v1 *= wf[2 * pair_idx + 1];
    }
    const float2 fg = __bfloat1622float2(gb_pair);
    float s0 = fast_sigmoid(fg.x);
    float s1 = fast_sigmoid(fg.y);
    if constexpr (kSwish) {
      s0 *= fg.x;
      s1 *= fg.y;
    }
    return __floats2bfloat162_rn(v0 * s0, v1 * s1);
  };

  uint4 yv;
  __nv_bfloat162* yb = reinterpret_cast<__nv_bfloat162*>(&yv);
  yb[0] = apply_pair(fx0, 0, gb[0]);
  yb[1] = apply_pair(fx1, 1, gb[1]);
  yb[2] = apply_pair(fx2, 2, gb[2]);
  yb[3] = apply_pair(fx3, 3, gb[3]);

  *reinterpret_cast<uint4*>(y + x_off) = yv;
}

inline bool is_bf16(const tvm::ffi::TensorView& t) {
  return t.dtype().code == kDLBfloat && t.dtype().bits == 16 && t.dtype().lanes == 1;
}

inline bool is_fp32(const tvm::ffi::TensorView& t) {
  return t.dtype().code == kDLFloat && t.dtype().bits == 32 && t.dtype().lanes == 1;
}

inline bool byte_ranges_overlap(uintptr_t a_start, uintptr_t a_bytes, uintptr_t b_start, uintptr_t b_bytes) {
  if (a_bytes == 0 || b_bytes == 0) {
    return false;
  }
  const uintptr_t a_end = a_start + a_bytes;
  const uintptr_t b_end = b_start + b_bytes;
  return !(a_end <= b_start || b_end <= a_start);
}

void rms_norm_gated_d128(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView g,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView y,
    double eps,
    bool has_weight,
    bool is_swish,
    bool g_strided) {
  using namespace ::sglang::host;

  RuntimeCheck(x.ndim() == 2 && y.ndim() == 2, "rms_norm_gated_ppu: x and y must be 2D [num_rows, 128]");
  RuntimeCheck(
      x.device().device_type == kDLCUDA && g.device().device_type == kDLCUDA && y.device().device_type == kDLCUDA,
      "rms_norm_gated_ppu: x, g, y must be CUDA tensors");
  const int dev_id = x.device().device_id;
  RuntimeCheck(
      g.device().device_id == dev_id && y.device().device_id == dev_id,
      "rms_norm_gated_ppu: x, g, y must be on the same CUDA device");
  RuntimeCheck(is_bf16(x) && is_bf16(g) && is_bf16(y), "rms_norm_gated_ppu: x, g, y must be bfloat16");

  const int64_t num_rows = x.size(0);
  RuntimeCheck(num_rows >= 0, "rms_norm_gated_ppu: num_rows must be >= 0");
  RuntimeCheck(
      x.size(1) == kHeadDim && y.size(1) == kHeadDim && y.size(0) == num_rows,
      "rms_norm_gated_ppu: x and y shape must be [num_rows, 128]");
  RuntimeCheck(x.stride(1) == 1 && y.stride(1) == 1, "rms_norm_gated_ppu: x and y inner stride must be 1");
  RuntimeCheck(
      num_rows <= 1 || (x.stride(0) == kHeadDim && y.stride(0) == kHeadDim),
      "rms_norm_gated_ppu: x and y must be contiguous");

  int weight_mode = 0;
  const void* weight_ptr = nullptr;
  uintptr_t w_bytes = 0;
  if (has_weight) {
    RuntimeCheck(
        w.ndim() == 1 && w.size(0) == kHeadDim && w.stride(0) == 1,
        "rms_norm_gated_ppu: weight must be contiguous 1D [128]");
    RuntimeCheck(
        w.device().device_type == kDLCUDA && w.device().device_id == dev_id,
        "rms_norm_gated_ppu: weight must be on the same CUDA device as x");
    if (is_fp32(w)) {
      weight_mode = 1;
      w_bytes = static_cast<uintptr_t>(kHeadDim) * sizeof(float);
    } else if (is_bf16(w)) {
      weight_mode = 2;
      w_bytes = static_cast<uintptr_t>(kHeadDim) * sizeof(__nv_bfloat16);
    } else {
      RuntimeCheck(false, "rms_norm_gated_ppu: weight must be float32 or bfloat16");
    }
    RuntimeCheck(
        w.data_ptr() != nullptr && (reinterpret_cast<uintptr_t>(w.data_ptr()) % 16) == 0,
        "rms_norm_gated_ppu: weight must be non-null and 16-byte aligned");
    weight_ptr = w.data_ptr();
  }

  int64_t num_tokens = 0;
  int64_t num_heads = 1;
  int64_t g_tok_stride = 0;
  if (g_strided) {
    RuntimeCheck(
        g.ndim() == 3 && g.size(2) == kHeadDim,
        "rms_norm_gated_ppu: strided g must be 3D [num_tokens, num_heads, 128]");
    num_tokens = g.size(0);
    num_heads = g.size(1);
    RuntimeCheck(
        num_tokens >= 0 && num_heads > 0 && num_heads <= kMaxGridY, "rms_norm_gated_ppu: invalid strided g dimensions");
    RuntimeCheck(
        (num_rows % num_heads) == 0 && (num_rows / num_heads) == num_tokens,
        "rms_norm_gated_ppu: g numel must match x numel");
    RuntimeCheck(num_tokens <= kMaxGridX * kRowsPerBlock, "rms_norm_gated_ppu: num_tokens exceeds grid limit");
    RuntimeCheck(
        g.stride(2) == 1 && (num_heads <= 1 || g.stride(1) == kHeadDim),
        "rms_norm_gated_ppu: strided g head layout must be contiguous");
    g_tok_stride = g.stride(0);
    RuntimeCheck(
        num_tokens <= 1 || (g_tok_stride >= 0 && (g_tok_stride % 8) == 0),
        "rms_norm_gated_ppu: strided g token stride must be non-negative multiple of 8");
  } else {
    RuntimeCheck(
        g.ndim() == 2 && g.size(0) == num_rows && g.size(1) == kHeadDim,
        "rms_norm_gated_ppu: contiguous g must be 2D [num_rows, 128]");
    RuntimeCheck(
        g.stride(1) == 1 && (num_rows <= 1 || g.stride(0) == kHeadDim),
        "rms_norm_gated_ppu: contiguous g must be row-major contiguous");
    RuntimeCheck(num_rows <= kMaxGridX * kRowsPerBlock, "rms_norm_gated_ppu: num_rows exceeds grid limit");
  }

  if (num_rows == 0) {
    return;
  }

  const uintptr_t x_addr = reinterpret_cast<uintptr_t>(x.data_ptr());
  const uintptr_t g_addr = reinterpret_cast<uintptr_t>(g.data_ptr());
  const uintptr_t y_addr = reinterpret_cast<uintptr_t>(y.data_ptr());
  RuntimeCheck(
      x.data_ptr() != nullptr && (x_addr % 16) == 0, "rms_norm_gated_ppu: x must be non-null and 16-byte aligned");
  RuntimeCheck(
      g.data_ptr() != nullptr && (g_addr % 16) == 0, "rms_norm_gated_ppu: g must be non-null and 16-byte aligned");
  RuntimeCheck(
      y.data_ptr() != nullptr && (y_addr % 16) == 0, "rms_norm_gated_ppu: y must be non-null and 16-byte aligned");

  const uintptr_t xy_bytes = static_cast<uintptr_t>(num_rows) * kHeadDim * sizeof(__nv_bfloat16);
  const uintptr_t g_bytes = g_strided ? (static_cast<uintptr_t>(num_tokens - 1) * static_cast<uintptr_t>(g_tok_stride) +
                                         static_cast<uintptr_t>(num_heads) * kHeadDim) *
                                            sizeof(__nv_bfloat16)
                                      : xy_bytes;
  RuntimeCheck(
      y_addr == x_addr || !byte_ranges_overlap(y_addr, xy_bytes, x_addr, xy_bytes),
      "rms_norm_gated_ppu: y must either match x identically or not overlap x");
  RuntimeCheck(!byte_ranges_overlap(y_addr, xy_bytes, g_addr, g_bytes), "rms_norm_gated_ppu: y must not overlap g");
  if (has_weight) {
    const uintptr_t w_addr = reinterpret_cast<uintptr_t>(weight_ptr);
    RuntimeCheck(
        !byte_ranges_overlap(y_addr, xy_bytes, w_addr, w_bytes), "rms_norm_gated_ppu: y must not overlap weight");
  }

  const auto* x_ptr = static_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* g_ptr = static_cast<const __nv_bfloat16*>(g.data_ptr());
  auto* y_ptr = static_cast<__nv_bfloat16*>(y.data_ptr());
  const float eps_f = static_cast<float>(eps);

  auto launch = [&]<bool kSw, int kWm, bool kSt>() {
    dim3 grid;
    if constexpr (kSt) {
      const int64_t gx = (num_tokens + kRowsPerBlock - 1) / kRowsPerBlock;
      grid = dim3(static_cast<uint32_t>(gx), static_cast<uint32_t>(num_heads));
    } else {
      const int64_t gx = (num_rows + kRowsPerBlock - 1) / kRowsPerBlock;
      grid = dim3(static_cast<uint32_t>(gx), 1u);
    }
    LaunchKernel(grid, dim3(kThreadsPerBlock), x.device())(
        rms_norm_gated_d128_kernel<kSw, kWm, kSt>,
        x_ptr,
        g_ptr,
        weight_ptr,
        y_ptr,
        eps_f,
        num_rows,
        num_tokens,
        num_heads,
        g_tok_stride);
  };

  auto dispatch_weight = [&]<bool kSw, bool kSt>() {
    if (weight_mode == 1) {
      launch.template operator()<kSw, 1, kSt>();
    } else if (weight_mode == 2) {
      launch.template operator()<kSw, 2, kSt>();
    } else {
      launch.template operator()<kSw, 0, kSt>();
    }
  };

  if (is_swish) {
    if (g_strided) {
      dispatch_weight.template operator()<true, true>();
    } else {
      dispatch_weight.template operator()<true, false>();
    }
  } else {
    if (g_strided) {
      dispatch_weight.template operator()<false, true>();
    } else {
      dispatch_weight.template operator()<false, false>();
    }
  }
}

}  // namespace sglang::rms_norm_gated_ppu

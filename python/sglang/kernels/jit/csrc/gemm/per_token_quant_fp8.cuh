#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/cta.cuh>
#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

#ifndef USE_ROCM
#include <cuda_pipeline.h>
#if defined(SGL_PER_TOKEN_QUANT_SAIL_BULK) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#include <cuda/ptx>
#endif
#endif

// Ported from the v0.5.18_rel AOT gemm/per_token_quant_fp8.cu implementation.
// Restore persistent-prefill and small-batch-decode dispatch while retaining
// the JIT TensorView interface, stream resolution and padded-output contract.
namespace sglang {

constexpr uint32_t kPerTokenQuantWarpSize = 32;
constexpr uint32_t kPerTokenQuantTokensPerCTA = 8;

inline bool ptq_ranges_overlap(const void* p1, size_t b1, const void* p2, size_t b2) {
  if (b1 == 0 || b2 == 0) return false;
  const uintptr_t a0 = reinterpret_cast<uintptr_t>(p1);
  const uintptr_t b0 = reinterpret_cast<uintptr_t>(p2);
  return (a0 < b0) ? ((b0 - a0) < b1) : ((a0 - b0) < b2);
}

#ifndef USE_ROCM
// Match AOT's 16/8/4-element chunks using at most 128-bit memory transactions.
// AlignedVector<T, 16> itself exceeds the sm80 vector limit for fp16/fp32.
template <typename T, int N>
struct PerTokenQuantVector {
  alignas(16) T values[N];
  SGL_DEVICE void cast_load(const T* ptr) {
    constexpr int kChunk = N < 16 / sizeof(T) ? N : 16 / sizeof(T);
#pragma unroll
    for (int i = 0; i < N; i += kChunk) {
      device::AlignedVector<T, kChunk> chunk;
      chunk.load(ptr + i);
#pragma unroll
      for (int j = 0; j < kChunk; ++j)
        values[i + j] = chunk[j];
    }
  }
  SGL_DEVICE T& operator[](int i) {
    return values[i];
  }
  SGL_DEVICE const T& operator[](int i) const {
    return values[i];
  }
};

SGL_DEVICE float per_token_quant_block_max(float value) {
  __shared__ float warp_maxima[kPerTokenQuantWarpSize];
  const int lane = threadIdx.x % kPerTokenQuantWarpSize;
  const int warp = threadIdx.x / kPerTokenQuantWarpSize;
  value = device::warp::reduce_max(value);
  if (lane == 0) warp_maxima[warp] = value;
  __syncthreads();
  value = threadIdx.x < blockDim.x / kPerTokenQuantWarpSize ? warp_maxima[lane] : 0.0f;
  if (warp == 0) value = device::warp::reduce_max(value);
  return value;
}

#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <typename T, typename DST_DTYPE, int kVecSize>
SGL_DEVICE void
per_token_quant_store_fp32(const PerTokenQuantVector<T, kVecSize>& input_vec, float scale_inv, DST_DTYPE* output_arr) {
  // bf16/fp32 input: use cvt.rn.satfinite.e4m3x2.f32
  uint16_t* output_u16 = reinterpret_cast<uint16_t*>(output_arr);
#pragma unroll
  for (uint32_t j = 0; j < kVecSize / 2; ++j) {
    float val_a = static_cast<float>(input_vec[j * 2]) * scale_inv;
    float val_b = static_cast<float>(input_vec[j * 2 + 1]) * scale_inv;

    // cvt.rn.satfinite.e4m3x2.f32: d[15:8]=cvt(first_arg), d[7:0]=cvt(second_arg)
    // On little-endian: low byte (d[7:0]) stored first -> output_arr[j*2]
    // So pass val_b as first arg (-> high byte = arr[j*2+1]),
    //         val_a as second arg (-> low byte = arr[j*2])
    uint16_t packed_fp8x2;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed_fp8x2) : "f"(val_b), "f"(val_a));

    output_u16[j] = packed_fp8x2;
  }

  // Handle odd element (won't trigger for kVecSize = 4, 8, 16)
  if constexpr (kVecSize % 2 != 0) {
    float val = static_cast<float>(input_vec[kVecSize - 1]) * scale_inv;
    val = fmaxf(fminf(val, device::math::FP8_E4M3_MAX), -device::math::FP8_E4M3_MAX);
    output_arr[kVecSize - 1] = static_cast<DST_DTYPE>(val);
  }
}
#endif

// Exact 0-ULP IEEE-754 RN helpers avoiding FP32 division slow-path libcalls on PPU.
// Proof: neither x / 448 (448 = 7 * 64) nor 1 / s (for any 24-bit significand) can
// land on an FP32 half-way midpoint, so FP64 multiplication/reciprocal rounds identically
// to IEEE-754 fdiv.rn.f32 for all 2^32 float32 inputs (including subnormals, Inf, NaN).
__device__ __forceinline__ float ptq_exact_div_e4m3_max(float x) {
#if defined(SGL_PER_TOKEN_QUANT_SAIL)
  return static_cast<float>(static_cast<double>(x) * (1.0 / static_cast<double>(device::math::FP8_E4M3_MAX)));
#else
  return x / device::math::FP8_E4M3_MAX;
#endif
}

__device__ __forceinline__ float ptq_exact_rcp_f32(float s) {
#if defined(SGL_PER_TOKEN_QUANT_SAIL)
  return static_cast<float>(1.0 / static_cast<double>(s));
#else
  return 1.0f / s;
#endif
}

__device__ __forceinline__ uint4 ptq_ld_u4_cs(const void* ptr) {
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

__device__ __forceinline__ void ptq_st_u4_cs(void* ptr, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#else
  *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

__device__ __forceinline__ uint32_t ptq_bf16x2_abs_max_update(uint32_t max_bits, uint32_t v) {
#if (defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t abs_bits;
  asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(v));
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(abs_bits));
  return max_bits;
#else
  const __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
  const __nv_bfloat162 val = *reinterpret_cast<const __nv_bfloat162*>(&v);
  const __nv_bfloat162 res = __floats2bfloat162_rn(
      fmaxf(__bfloat162float(cur.x), fabsf(__bfloat162float(val.x))),
      fmaxf(__bfloat162float(cur.y), fabsf(__bfloat162float(val.y))));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

__device__ __forceinline__ uint32_t ptq_bf16x2_max(uint32_t a, uint32_t b) {
#if (defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
  uint32_t out;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(out) : "r"(a), "r"(b));
  return out;
#else
  const __nv_bfloat162 ca = *reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162 cb = *reinterpret_cast<const __nv_bfloat162*>(&b);
  const __nv_bfloat162 res = __floats2bfloat162_rn(
      fmaxf(__bfloat162float(ca.x), __bfloat162float(cb.x)), fmaxf(__bfloat162float(ca.y), __bfloat162float(cb.y)));
  return *reinterpret_cast<const uint32_t*>(&res);
#endif
}

inline uint32_t ptq_div_ceil_u32(uint32_t n, uint32_t d) {
  return static_cast<uint32_t>((static_cast<uint64_t>(n) + static_cast<uint64_t>(d) - 1ULL) / static_cast<uint64_t>(d));
}

struct ScopedCudaDevice {
  int prev_device = -1;
  bool switched = false;
  explicit ScopedCudaDevice(int target_device) {
    CHECK_CUDA(cudaGetDevice(&prev_device));
    if (prev_device != target_device) {
      CHECK_CUDA(cudaSetDevice(target_device));
      switched = true;
    }
  }
  ~ScopedCudaDevice() {
    if (switched) {
      (void)cudaSetDevice(prev_device);
    }
  }
  ScopedCudaDevice(const ScopedCudaDevice&) = delete;
  ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

__device__ __forceinline__ uint16_t ptq_cvt_f32x2_to_e4m3x2(float val_a, float val_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint16_t packed;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(packed) : "f"(val_b), "f"(val_a));
  return packed;
#else
  if (!isnan(val_a)) {
    val_a = fmaxf(fminf(val_a, device::math::FP8_E4M3_MAX), -device::math::FP8_E4M3_MAX);
  }
  if (!isnan(val_b)) {
    val_b = fmaxf(fminf(val_b, device::math::FP8_E4M3_MAX), -device::math::FP8_E4M3_MAX);
  }
  fp8_e4m3_t fa = static_cast<fp8_e4m3_t>(val_a);
  fp8_e4m3_t fb = static_cast<fp8_e4m3_t>(val_b);
  const uint8_t ba = *reinterpret_cast<const uint8_t*>(&fa);
  const uint8_t bb = *reinterpret_cast<const uint8_t*>(&fb);
  return static_cast<uint16_t>(ba) | (static_cast<uint16_t>(bb) << 8);
#endif
}

__device__ __forceinline__ uint4 ptq_quant_bf16x16_to_e4m3_u4(uint4 v0, uint4 v1, float scale_inv) {
  auto cvt2 = [scale_inv](uint32_t bits) -> uint16_t {
    const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&bits);
    return ptq_cvt_f32x2_to_e4m3x2(__bfloat162float(p.x) * scale_inv, __bfloat162float(p.y) * scale_inv);
  };
  uint4 out;
  out.x = static_cast<uint32_t>(cvt2(v0.x)) | (static_cast<uint32_t>(cvt2(v0.y)) << 16);
  out.y = static_cast<uint32_t>(cvt2(v0.z)) | (static_cast<uint32_t>(cvt2(v0.w)) << 16);
  out.z = static_cast<uint32_t>(cvt2(v1.x)) | (static_cast<uint32_t>(cvt2(v1.y)) << 16);
  out.w = static_cast<uint32_t>(cvt2(v1.z)) | (static_cast<uint32_t>(cvt2(v1.w)) << 16);
  return out;
}

template <typename T, typename DST_DTYPE, int kVecSize>
SGL_DEVICE void per_token_quant_store(
    const PerTokenQuantVector<T, kVecSize>& input_vec, float scale_inv, DST_DTYPE* token_output, int i) {
  alignas(16) DST_DTYPE output_arr[kVecSize];
#if !defined(USE_ROCM) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // SM89+ path: use cvt.rn.satfinite.e4m3x2 for packed 2-element conversion
  // satfinite automatically clamps, no manual fmaxf/fminf needed
  if constexpr (std::is_same_v<T, __nv_half>) {
    // Tiny-magnitude rows (max < 448 / 65504) produce a scale_inv above the
    // fp16 finite range; converting it to fp16 yields inf, so 0 * inf = NaN.
    // Keep the packed fp16 fast path only when scale_inv is representable.
    if (scale_inv <= 65504.0f) {
      // Full fp16 path: mul.rn.f16x2 + cvt.rn.satfinite.e4m3x2.f16x2
      __half scale_inv_h = __float2half(scale_inv);
      uint32_t scale_inv_f16x2;
      asm("mov.b32 %0, {%1, %2};\n"
          : "=r"(scale_inv_f16x2)
          : "h"(*(reinterpret_cast<const uint16_t*>(&scale_inv_h))),
            "h"(*(reinterpret_cast<const uint16_t*>(&scale_inv_h))));

      uint16_t* output_u16 = reinterpret_cast<uint16_t*>(output_arr);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize / 2; ++j) {
        // Pack two fp16 inputs into a uint32
        uint32_t input_f16x2;
        asm("mov.b32 %0, {%1, %2};\n"
            : "=r"(input_f16x2)
            : "h"(reinterpret_cast<const uint16_t*>(&input_vec[0])[j * 2]),
              "h"(reinterpret_cast<const uint16_t*>(&input_vec[0])[j * 2 + 1]));

        // fp16x2 multiply
        uint32_t scaled_f16x2;
        asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(scaled_f16x2) : "r"(input_f16x2), "r"(scale_inv_f16x2));

        // fp16x2 -> e4m3x2
        // cvt.rn.satfinite.e4m3x2.f16x2: d[15:8]=cvt(a[31:16]), d[7:0]=cvt(a[15:0])
        // On little-endian: a[15:0] is first element, a[31:16] is second
        // So d[7:0]=cvt(first)=output_arr[j*2], d[15:8]=cvt(second)=output_arr[j*2+1] -> correct!
        uint16_t packed_fp8x2;
        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(packed_fp8x2) : "r"(scaled_f16x2));

        output_u16[j] = packed_fp8x2;
      }

      // Handle odd element (won't trigger for kVecSize = 4, 8, 16)
      if constexpr (kVecSize % 2 != 0) {
        float val = static_cast<float>(input_vec[kVecSize - 1]) * scale_inv;
        val = fmaxf(fminf(val, device::math::FP8_E4M3_MAX), -device::math::FP8_E4M3_MAX);
        output_arr[kVecSize - 1] = static_cast<DST_DTYPE>(val);
      }
    } else {
      per_token_quant_store_fp32(input_vec, scale_inv, output_arr);
    }
  } else {
    per_token_quant_store_fp32(input_vec, scale_inv, output_arr);
  }
#else
  // Original path for SM < 89 and ROCm
#pragma unroll
  for (uint32_t j = 0; j < kVecSize; ++j) {
    float val = static_cast<float>(input_vec[j]) * scale_inv;
    val = fmaxf(fminf(val, device::math::FP8_E4M3_MAX), -device::math::FP8_E4M3_MAX);
    output_arr[j] = static_cast<DST_DTYPE>(val);
  }
#endif
  if constexpr (kVecSize == 16) {
    *(uint4*)(token_output + i * kVecSize) = *(uint4*)output_arr;
  } else {
    // Use element-wise copy for vector size 8 to ensure correctness
    for (int k = 0; k < kVecSize; ++k) {
      token_output[i * kVecSize + k] = output_arr[k];
    }
  }
}

#if defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <typename Dtype, bool trans>
__device__ __forceinline__ void load_128b_aiu(
    void* smem_ptr,
    const void* gmem_ptr,
    const int32_t tensor_dims_x,
    const int32_t tensor_dims_z,
    const int32_t cube_w,
    const int32_t cube_h,
    const int32_t x_offset,
    const int32_t z_offset) {
  uint64_t tensor_stride_w = tensor_dims_x * 2;
  uint64_t tensor_stride_n = tensor_stride_w * tensor_dims_z;
  int swzl_mode = cube_w * 2 == 128 ? 0 : 1;
  static_assert(!trans && sizeof(Dtype) == 2);
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.padz.linear.b16"
      "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n" ::"r"(smem_ptr),
      "l"(gmem_ptr),
      "r"(tensor_dims_x),
      "r"(tensor_dims_z),
      "r"(1),
      "r"(cube_w),
      "r"(cube_h),
      "r"(1),
      "l"(tensor_stride_w),
      "l"(tensor_stride_n),
      "r"(x_offset),
      "r"(z_offset),
      "r"(0),
      "r"(swzl_mode));
}
#endif

// Linear bulk AIU copies complete through a per-warp memory barrier.
#if defined(SGL_PER_TOKEN_QUANT_SAIL_BULK) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ void load_token_aiu_bulk(void* dst, const void* src, uint32_t bytes, uint64_t* barrier) {
  namespace ptx = cuda::ptx;
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);

  __syncwarp();
  if (lane_id == 0) {
    ptx::mbarrier_init(barrier, 1);
    ptx::fence_proxy_async(ptx::space_shared);
    (void)ptx::mbarrier_arrive_expect_tx(ptx::sem_release, ptx::scope_cta, ptx::space_shared, barrier, bytes);
    ptx::cp_async_bulk(ptx::space_cluster, ptx::space_global, dst, src, bytes, barrier);
  }
  __syncwarp();

  while (!ptx::mbarrier_try_wait_parity(barrier, 0)) {
  }
  __syncwarp();
  if (lane_id == 0) {
    // This SDK's PTX wrapper does not expose mbarrier.inval.
    const uint32_t bar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("mbarrier.inval.shared.b64 [%0];" ::"r"(bar_addr) : "memory");
  }
  __syncwarp();
}
#endif

// ---------------------------------------------------------------------------
// 1. Warp-local with configurable shared memory
//    - One warp handles one token.
//    - Eight tokens per 256-thread CTA.
//    - Shared memory usage is configurable via template parameter.
// ---------------------------------------------------------------------------
template <typename T, typename DST_DTYPE, int kTokensPerCTA = 8, int kVecSize = 16, bool USE_SMEM = true>
__global__ void per_token_quant_fp8_warp_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens) {
  const int warp_id = threadIdx.x / kPerTokenQuantWarpSize;        // 0-7  (8 warps)
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);  // 0-31
  const int token_id = blockIdx.x * kTokensPerCTA + warp_id;
  if (token_id >= num_tokens) return;

  // Global tensors for this token
  const T* token_input = input + token_id * hidden_dim;
  DST_DTYPE* token_output = output_q + token_id * hidden_dim;
  float* token_scale = output_s + token_id;

  extern __shared__ __align__(16) char smem_buffer[];
  const int smem_padding = 32;  // Pad to bank boundary (32 banks * 4 bytes = 128 bytes)
  const int warp_smem_stride = (hidden_dim * sizeof(T) + smem_padding - 1) / smem_padding * smem_padding;
  const int warp_smem_offset = warp_id * warp_smem_stride;
  T* shared_input = reinterpret_cast<T*>(smem_buffer + warp_smem_offset);

  //
  // Pass-1: Load data and compute max_value
  //
  float max_value = 0.f;
  using vec_t = PerTokenQuantVector<T, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

    // Store to shared memory if USE_SMEM=true
    if constexpr (USE_SMEM) {
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        shared_input[i * kVecSize + j] = input_vec[j];
      }
    }

    // Compute max value in parallel
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      max_value = fmaxf(max_value, fabsf(static_cast<float>(input_vec[j])));
    }
  }

  // Ensure all threads in the warp have finished writing to shared memory
  if constexpr (USE_SMEM) {
    __syncwarp();
  }

  float warp_max = device::warp::reduce_max(max_value);

  // NOTE: one CTA has multiple warps (each warp handles one token), so `scale`
  // must be per-warp/per-thread (register) instead of a single shared variable.
  const float scale = warp_max / device::math::FP8_E4M3_MAX;
  // Broadcast scale
  if (lane_id == 0) {
    token_scale[0] = scale;
  }
  const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  //
  // Pass-2: Quantize and write back
  //
  for (int i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
    vec_t input_vec;

    if constexpr (USE_SMEM) {
      // Load from shared memory
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        input_vec[j] = shared_input[i * kVecSize + j];
      }
    } else {
      // Reload from global memory
      input_vec.cast_load(token_input + i * kVecSize);
    }

    per_token_quant_store(input_vec, scale_inv, token_output, i);
  }
}

// ---------------------------------------------------------------------------
// 1b. Persistent warp-local kernel with cp.async single-buffered smem
//     - Each warp persistently iterates over multiple tokens.
//     - Single smem buffer per warp: rely on multi-CTA warp scheduling
//       (8 CTA/SM target) to hide memory latency instead of double-buffer.
//     - Grid size is sized to OCC (sm_count * blocks_per_sm) so launch
//       overhead is paid once instead of per token-batch.
// ---------------------------------------------------------------------------
template <typename T, typename DST_DTYPE, int kTokensPerCTA = 8, int kVecSize = 16, bool useAIU = false>
__global__ void per_token_quant_fp8_persistent_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens) {
  const int warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);
  const int64_t first_token = static_cast<int64_t>(blockIdx.x) * kTokensPerCTA + warp_id;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kTokensPerCTA;

  // 128B aligned per-warp stride (cp.async friendly + bank-conflict avoidance)
  extern __shared__ __align__(16) char smem_buffer[];
  const int warp_smem_stride = (hidden_dim * static_cast<int>(sizeof(T)) + 127) / 128 * 128;
  T* smem_buf = reinterpret_cast<T*>(smem_buffer + warp_id * warp_smem_stride);

#if defined(SGL_PER_TOKEN_QUANT_SAIL_BULK) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  uint64_t* aiu_bar = nullptr;
  if constexpr (useAIU && sizeof(T) == 2) {
    // Static storage is accounted for by the compiler and occupancy API.
    __shared__ uint64_t aiu_barriers[kTokensPerCTA];
    aiu_bar = &aiu_barriers[warp_id];
  }
#endif

  // Number of 16B copies per kVecSize-element chunk (compile-time constant)
  constexpr int kCopiesPerVec = kVecSize * static_cast<int>(sizeof(T)) / 16;

  using vec_t = PerTokenQuantVector<T, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  // Main persistent loop: each iteration handles one token per warp
  for (int64_t token_id = first_token; token_id < num_tokens; token_id += stride) {
    // Step 1: async copy current token to smem
    // Use outer loop over num_vec_elems + inner unrolled loop (kCopiesPerVec is
    // compile-time: 2 for fp16/bf16, 4 for fp32) to enable full unrolling.
    const T* src = input + token_id * hidden_dim;
#if defined(SGL_PER_TOKEN_QUANT_SAIL_BULK) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if constexpr (useAIU && sizeof(T) == 2) {
      load_token_aiu_bulk(smem_buf, src, static_cast<uint32_t>(hidden_dim * sizeof(T)), aiu_bar);
    } else
#endif
    {
      // hidden_dim x fp16 per warp
#if defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      if constexpr (sizeof(T) == 2 and useAIU) {
        constexpr int AIU_CHUNK_SLISE_4 = 16 * 64;
        for (int aiu_cp_offset = 0; aiu_cp_offset < hidden_dim; aiu_cp_offset += AIU_CHUNK_SLISE_4) {
          load_128b_aiu<T, false>(smem_buf + aiu_cp_offset, src + aiu_cp_offset, 64, 16, 64, 16, 0, 0);
        }
      } else
#endif
      {
        for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
          for (int j = 0; j < kCopiesPerVec; ++j) {
            __pipeline_memcpy_async(
                reinterpret_cast<char*>(smem_buf + i * kVecSize) + j * 16,
                reinterpret_cast<const char*>(src + i * kVecSize) + j * 16,
                16);
          }
        }
      }
      __pipeline_commit();
      __pipeline_wait_prior(0);
      __syncwarp();
    }

    //
    // Pass-1: read from smem, compute warp-level absolute max
    //         Vectorized path: stay in native fp16x2/bf16x2 precision
    //
    float warp_max_result;

    if constexpr (std::is_same_v<T, __nv_half>) {
      // fp16 path: __habs2 + __hmax2 (SM53+)
      // Use outer loop over num_vec_elems + inner unrolled loop over kVecSize/2
      // to enable compile-time unrolling (kVecSize is a template constant).
      __half2 max_h2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));

      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
        const __half2* chunk = reinterpret_cast<const __half2*>(smem_buf + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize / 2; ++j) {
          __half2 val = chunk[j];
          __half2 abs_val = __habs2(val);
          max_h2 = __hmax2(max_h2, abs_val);
        }
      }

      // Warp reduce in fp16x2
#pragma unroll
      for (int offset = kPerTokenQuantWarpSize / 2; offset > 0; offset >>= 1) {
        __half2 tmp = __shfl_xor_sync(0xffffffff, max_h2, offset);
        max_h2 = __hmax2(max_h2, tmp);
      }

      // Final conversion: reduce the 2 lanes of half2 to a single fp32 max
      float2 max_f2 = __half22float2(max_h2);
      warp_max_result = fmaxf(max_f2.x, max_f2.y);

#if defined(SGL_PER_TOKEN_QUANT_SAIL) || SGL_CUDA_ARCH >= 900
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      // PPU / NVIDIA SM90+: packed bf16 absolute maximum via inline PTX.
      // Use outer loop over num_vec_elems + inner unrolled loop over kVecSize/2
      // to enable compile-time unrolling.
      uint32_t max_bits = 0;  // two bf16 zeros packed

      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
        const uint32_t* chunk = reinterpret_cast<const uint32_t*>(smem_buf + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize / 2; ++j) {
          uint32_t val_bits = chunk[j];
          uint32_t abs_bits;
          asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(val_bits));
          asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(abs_bits));
        }
      }

      // Warp reduce in bf16x2
#pragma unroll
      for (int offset = kPerTokenQuantWarpSize / 2; offset > 0; offset >>= 1) {
        uint32_t tmp = __shfl_xor_sync(0xffffffff, max_bits, offset);
        asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(tmp));
      }

      // Final conversion to fp32
      __nv_bfloat162 max_bf2 = *reinterpret_cast<__nv_bfloat162*>(&max_bits);
      warp_max_result = fmaxf(__bfloat162float(max_bf2.x), __bfloat162float(max_bf2.y));

#endif
    } else {
      // Also use fp32 reduction for bf16 on NVIDIA targets without bf16x2 PTX.
      float max_value = 0.f;
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          max_value = fmaxf(max_value, fabsf(static_cast<float>(smem_buf[i * kVecSize + j])));
        }
      }
      warp_max_result = device::warp::reduce_max(max_value);
    }

    const float scale = warp_max_result / device::math::FP8_E4M3_MAX;
    if (lane_id == 0) {
      output_s[token_id] = scale;
    }
    const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

    //
    // Pass-2: re-read smem, quantize and write back (mirrors the original
    //         kernel, including the SM89+ PTX fast path)
    //
    DST_DTYPE* token_output = output_q + token_id * hidden_dim;
    for (int i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t input_vec;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        input_vec[j] = smem_buf[i * kVecSize + j];
      }

      per_token_quant_store(input_vec, scale_inv, token_output, i);
    }
    __syncwarp();
  }
}

// ---------------------------------------------------------------------------
// 2. Baseline kernel (1 token / CTA, two-level warp reduction)
// ---------------------------------------------------------------------------
template <typename T, typename DST_DTYPE, int kVecSize = 16>
__global__ void per_token_quant_fp8_small_batch_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens) {
  const int token_idx = blockIdx.x;
  if (token_idx >= num_tokens) return;

  const int tid = threadIdx.x;
  const int block_dim = blockDim.x;

  const T* token_input = input + token_idx * hidden_dim;
  DST_DTYPE* token_output = output_q + token_idx * hidden_dim;

  float max_value = 0.0f;

  // Use template parameter for vector size
  using vec_t = PerTokenQuantVector<T, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  // Find max using vectorized loads
  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      float val = static_cast<float>(input_vec[j]);
      max_value = fmaxf(max_value, fabsf(val));
    }
  }

  max_value = per_token_quant_block_max(max_value);

  __shared__ float scale;
  if (tid == 0) {
    scale = max_value / device::math::FP8_E4M3_MAX;
    output_s[token_idx] = scale;
  }
  __syncthreads();

  const float scale_inv = (scale == 0.f) ? 0.f : 1.0f / scale;

  // Quantize using vectorized loads
  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);

    per_token_quant_store(input_vec, scale_inv, token_output, i);
  }
}

// AOT's selection policy: maximise active warps/SM, prefer larger CTAs on ties.
// Deliberately do not gate on runtime capability >= sm89: PPU reports sm80.

template <int kMaxPairs>
__global__ __launch_bounds__(256) void per_token_quant_fp8_bf16_warp_reg_kernel(
    const __nv_bfloat16* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens) {
  constexpr int kWarpsPerCTA = 8;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerCTA + warp_id;
  if (row >= num_tokens) return;

  const int64_t num_u4_fp8 = hidden_dim >> 4;
  const __nv_bfloat16* src = input + row * hidden_dim;
  uint8_t* dst = reinterpret_cast<uint8_t*>(output_q) + row * hidden_dim;

  uint4 va[kMaxPairs];
  uint4 vb[kMaxPairs];
  uint32_t max_bits = 0u;
#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * 32 + lane;
    if (idx < num_u4_fp8) {
      va[p] = ptq_ld_u4_cs(src + idx * 16);
      vb[p] = ptq_ld_u4_cs(src + idx * 16 + 8);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].w);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].w);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max_bits = ptq_bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, off));
  }
  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&max_bits);
  const float amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = ptq_exact_div_e4m3_max(amax);
  if (lane == 0) output_s[row] = scale;
  const float scale_inv = (scale >= 1.17549435e-38f) ? ptq_exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * 32 + lane;
    if (idx < num_u4_fp8) {
      ptq_st_u4_cs(dst + idx * 16, ptq_quant_bf16x16_to_e4m3_u4(va[p], vb[p], scale_inv));
    }
  }
}

template <int kThreads, int kMaxPairs>
__global__ __launch_bounds__(kThreads) void per_token_quant_fp8_bf16_cta_reg_kernel(
    const __nv_bfloat16* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t num_tokens) {
  constexpr int kWarps = kThreads / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= num_tokens) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t num_u4_fp8 = hidden_dim >> 4;
  const __nv_bfloat16* src = input + row * hidden_dim;
  uint8_t* dst = reinterpret_cast<uint8_t*>(output_q) + row * hidden_dim;

  uint4 va[kMaxPairs];
  uint4 vb[kMaxPairs];
  uint32_t max_bits = 0u;
#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * kThreads + tid;
    if (idx < num_u4_fp8) {
      va[p] = ptq_ld_u4_cs(src + idx * 16);
      vb[p] = ptq_ld_u4_cs(src + idx * 16 + 8);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].w);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].w);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max_bits = ptq_bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, off));
  }
  __shared__ uint32_t sm_max[kWarps];
  if (lane == 0) sm_max[warp_id] = max_bits;
  __syncthreads();
  uint32_t row_max = sm_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w)
    row_max = ptq_bf16x2_max(row_max, sm_max[w]);
  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&row_max);
  const float amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = ptq_exact_div_e4m3_max(amax);
  if (tid == 0) output_s[row] = scale;
  const float scale_inv = (scale >= 1.17549435e-38f) ? ptq_exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * kThreads + tid;
    if (idx < num_u4_fp8) {
      ptq_st_u4_cs(dst + idx * 16, ptq_quant_bf16x16_to_e4m3_u4(va[p], vb[p], scale_inv));
    }
  }
}

// AOT's selection policy: maximise active warps/SM, prefer larger CTAs on ties.
// Deliberately do not gate on runtime capability >= sm89: PPU reports sm80.
// Config & MaxDynamicSharedMemorySize are cached per (device_id, hidden_dim)
// with a monotonic per-(device_id, cta) high-water mark so warmed-up calls and
// CUDA Graph captures do not invoke cudaFuncSetAttribute / cudaDeviceGetAttribute.
// Uncached calls occurring during stream capture fall back safely to the 0-SMEM kernel.
template <typename T, bool kUseAIU>
bool launch_per_token_quant_fp8_persistent(
    DLDevice device,
    const T* input,
    fp8_e4m3_t* output_q,
    float* output_s,
    uint32_t hidden_dim,
    uint32_t num_tokens,
    uint32_t sm_count) {
  struct CachedPersistCfg {
    int best_cta = 0;
    int best_score = 0;
    int best_blocks = 0;
    size_t best_smem = 0;
  };
  static std::mutex cfg_mu;
  static std::unordered_map<uint64_t, CachedPersistCfg> cfg_cache;
  static std::unordered_map<uint64_t, size_t> smem_hwm_cache;
  const uint64_t cache_key =
      (static_cast<uint64_t>(static_cast<uint32_t>(device.device_id)) << 32) | static_cast<uint64_t>(hidden_dim);
  CachedPersistCfg cfg{};
  {
    std::lock_guard<std::mutex> lock(cfg_mu);
    auto it = cfg_cache.find(cache_key);
    if (it != cfg_cache.end()) {
      cfg = it->second;
    } else {
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(host::LaunchKernel::resolve_device(device), &capture_status) == cudaSuccess &&
          capture_status != cudaStreamCaptureStatusNone) {
        return false;
      }
      ScopedCudaDevice dev_guard(device.device_id);
      const size_t stride = (static_cast<size_t>(hidden_dim) * sizeof(T) + 127) / 128 * 128;
      int max_smem = 0;
      CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device.device_id));
      auto consider = [&](auto kernel, int cta) {
        const size_t smem = stride * cta;
        if (smem > static_cast<size_t>(max_smem)) return;
        const uint64_t hwm_key =
            (static_cast<uint64_t>(static_cast<uint32_t>(device.device_id)) << 8) | static_cast<uint64_t>(cta);
        auto hwm_it = smem_hwm_cache.find(hwm_key);
        const size_t cur_hwm = (hwm_it != smem_hwm_cache.end()) ? hwm_it->second : 0;
        if (smem > cur_hwm) {
          if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
              cudaSuccess) {
            (void)cudaGetLastError();
            return;
          }
          smem_hwm_cache[hwm_key] = smem;
        }
        const int blocks = host::runtime::get_blocks_per_sm(kernel, cta * kPerTokenQuantWarpSize, smem);
        const int score = blocks * cta;
        if (score > cfg.best_score || (score == cfg.best_score && cta > cfg.best_cta)) {
          cfg.best_cta = cta;
          cfg.best_score = score;
          cfg.best_blocks = blocks;
          cfg.best_smem = smem;
        }
      };
      consider(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 2, 16, kUseAIU>, 2);
      consider(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 4, 16, kUseAIU>, 4);
      consider(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 8, 16, kUseAIU>, 8);
      cfg_cache.emplace(cache_key, cfg);
    }
  }
  const int best_cta = cfg.best_cta;
  const int best_score = cfg.best_score;
  const int best_blocks = cfg.best_blocks;
  const size_t best_smem = cfg.best_smem;
  if (best_score == 0) return false;
  const uint32_t grid = std::min(
      sm_count * static_cast<uint32_t>(best_blocks), ptq_div_ceil_u32(num_tokens, static_cast<uint32_t>(best_cta)));
  // Use the selected typed kernel with the JIT stream and launch error checking.
  auto launch = [&](auto kernel) {
    host::LaunchKernel(grid, best_cta * kPerTokenQuantWarpSize, device, best_smem)(
        kernel, input, output_q, output_s, static_cast<int64_t>(hidden_dim), static_cast<int64_t>(num_tokens));
  };
  switch (best_cta) {
    case 2:
      launch(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 2, 16, kUseAIU>);
      break;
    case 4:
      launch(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 4, 16, kUseAIU>);
      break;
    case 8:
      launch(per_token_quant_fp8_persistent_kernel<T, fp8_e4m3_t, 8, 16, kUseAIU>);
      break;
  }
  return true;
}

template <typename T, int kVecSize>
void launch_per_token_quant_fp8(
    DLDevice device, const T* input, fp8_e4m3_t* output_q, float* output_s, uint32_t hidden_dim, uint32_t num_tokens) {
  constexpr uint32_t kBlockSize = 256;
  const uint32_t sm_count = host::runtime::get_sm_count(device.device_id);
#if defined(SGL_PER_TOKEN_QUANT_SAIL_REG) && SGL_CUDA_ARCH >= 890
  if constexpr (std::is_same_v<T, __nv_bfloat16> && kVecSize == 16) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(input) % 16u) == 0u) && ((reinterpret_cast<uintptr_t>(output_q) % 16u) == 0u);
    if (aligned16 && hidden_dim <= 8192u && num_tokens <= static_cast<uint32_t>(INT32_MAX)) {
      if (hidden_dim <= 1024u) {
        if (num_tokens < sm_count * 4u) {
          host::LaunchKernel(num_tokens, 64, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<64, 1>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        } else {
          const uint32_t grid = ptq_div_ceil_u32(num_tokens, kPerTokenQuantTokensPerCTA);
          if (hidden_dim <= 512u) {
            host::LaunchKernel(grid, 256, device)(
                per_token_quant_fp8_bf16_warp_reg_kernel<1>,
                input,
                output_q,
                output_s,
                static_cast<int64_t>(hidden_dim),
                static_cast<int64_t>(num_tokens));
          } else {
            host::LaunchKernel(grid, 256, device)(
                per_token_quant_fp8_bf16_warp_reg_kernel<2>,
                input,
                output_q,
                output_s,
                static_cast<int64_t>(hidden_dim),
                static_cast<int64_t>(num_tokens));
          }
        }
        return;
      }
      if (hidden_dim <= 2048u) {
        if (num_tokens >= sm_count * 16u) {
          const uint32_t grid = ptq_div_ceil_u32(num_tokens, kPerTokenQuantTokensPerCTA);
          if (hidden_dim <= 1536u) {
            host::LaunchKernel(grid, 256, device)(
                per_token_quant_fp8_bf16_warp_reg_kernel<3>,
                input,
                output_q,
                output_s,
                static_cast<int64_t>(hidden_dim),
                static_cast<int64_t>(num_tokens));
          } else {
            host::LaunchKernel(grid, 256, device)(
                per_token_quant_fp8_bf16_warp_reg_kernel<4>,
                input,
                output_q,
                output_s,
                static_cast<int64_t>(hidden_dim),
                static_cast<int64_t>(num_tokens));
          }
        } else {
          host::LaunchKernel(num_tokens, 128, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<128, 1>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        }
        return;
      }
      // Wave-aligned CTA occupancy selection: 128t fits up to 16 CTAs/SM in 1 wave
      // when num_tokens falls in the 1-to-2 wave cliff of 256t (sm_count*8 < M <= sm_count*16).
      const bool use_128t = (num_tokens > sm_count * 8u) && (num_tokens <= sm_count * 16u);
      if (hidden_dim <= 4096u) {
        if (use_128t) {
          host::LaunchKernel(num_tokens, 128, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<128, 2>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        } else {
          host::LaunchKernel(num_tokens, 256, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<256, 1>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        }
      } else {
        if (use_128t) {
          host::LaunchKernel(num_tokens, 128, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<128, 4>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        } else {
          host::LaunchKernel(num_tokens, 256, device)(
              per_token_quant_fp8_bf16_cta_reg_kernel<256, 2>,
              input,
              output_q,
              output_s,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(num_tokens));
        }
      }
      return;
    }
  }
#endif
  const bool use_large_batch = num_tokens >= sm_count * 2 * kPerTokenQuantTokensPerCTA;
  if (use_large_batch) {
#if SGL_CUDA_ARCH >= 800
    if constexpr (kVecSize == 16) {
      if (hidden_dim % 1024 == 0) {
        if (launch_per_token_quant_fp8_persistent<T, true>(
                device, input, output_q, output_s, hidden_dim, num_tokens, sm_count))
          return;
      } else {
        if (launch_per_token_quant_fp8_persistent<T, false>(
                device, input, output_q, output_s, hidden_dim, num_tokens, sm_count))
          return;
      }
    }
#endif
    const uint32_t grid = ptq_div_ceil_u32(num_tokens, kPerTokenQuantTokensPerCTA);
    // Preserve AOT's fallback smem policy (including its legacy byte threshold).
    const size_t smem = ((static_cast<size_t>(hidden_dim) * sizeof(T) + 31) / 32 * 32) * kPerTokenQuantTokensPerCTA;
    if (hidden_dim < 2048 && smem < 48) {
      host::LaunchKernel(grid, kBlockSize, device, smem)(
          per_token_quant_fp8_warp_kernel<T, fp8_e4m3_t, 8, kVecSize, true>,
          input,
          output_q,
          output_s,
          static_cast<int64_t>(hidden_dim),
          static_cast<int64_t>(num_tokens));
    } else {
      host::LaunchKernel(grid, kBlockSize, device)(
          per_token_quant_fp8_warp_kernel<T, fp8_e4m3_t, 8, kVecSize, false>,
          input,
          output_q,
          output_s,
          static_cast<int64_t>(hidden_dim),
          static_cast<int64_t>(num_tokens));
    }
  } else {
    host::LaunchKernel(num_tokens, kBlockSize, device)(
        per_token_quant_fp8_small_batch_kernel<T, fp8_e4m3_t, kVecSize>,
        input,
        output_q,
        output_s,
        static_cast<int64_t>(hidden_dim),
        static_cast<int64_t>(num_tokens));
  }
}
#else
/** \brief Quantize one token per warp for large token batches. */
template <typename T, int kVecSize>
__global__ void per_token_quant_fp8_warp_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    uint32_t hidden_dim,
    uint32_t num_tokens) {
  using namespace device;
  using input_vec_t = AlignedVector<T, kVecSize>;
  using output_vec_t = AlignedVector<fp8_e4m3_t, kVecSize>;

  const uint32_t warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const uint32_t lane_id = threadIdx.x % kPerTokenQuantWarpSize;
  const uint32_t token_id = blockIdx.x * kPerTokenQuantTokensPerCTA + warp_id;
  if (token_id >= num_tokens) {
    return;
  }

  const T* token_input = input + token_id * hidden_dim;
  fp8_e4m3_t* token_output = output_q + token_id * hidden_dim;
  const uint32_t num_vecs = hidden_dim / kVecSize;

  float max_value = 0.0f;
  for (uint32_t i = lane_id; i < num_vecs; i += kPerTokenQuantWarpSize) {
    input_vec_t input_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      max_value = math::max(max_value, math::abs(static_cast<float>(input_vec[j])));
    }
  }

  const float scale = warp::reduce_max(max_value) / math::FP8_E4M3_MAX;
  if (lane_id == 0) {
    output_s[token_id] = scale;
  }
  const float scale_inv = scale == 0.0f ? 0.0f : 1.0f / scale;

  for (uint32_t i = lane_id; i < num_vecs; i += kPerTokenQuantWarpSize) {
    input_vec_t input_vec;
    output_vec_t output_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      const float value = static_cast<float>(input_vec[j]) * scale_inv;
      output_vec[j] = static_cast<fp8_e4m3_t>(math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
    }
    output_vec.store(token_output, i);
  }
}

/** \brief Quantize one token per CTA for small token batches. */
template <typename T, int kVecSize>
__global__ void per_token_quant_fp8_cta_kernel(
    const T* __restrict__ input, fp8_e4m3_t* __restrict__ output_q, float* __restrict__ output_s, uint32_t hidden_dim) {
  using namespace device;
  using input_vec_t = AlignedVector<T, kVecSize>;
  using output_vec_t = AlignedVector<fp8_e4m3_t, kVecSize>;

  const uint32_t token_id = blockIdx.x;
  const T* token_input = input + token_id * hidden_dim;
  fp8_e4m3_t* token_output = output_q + token_id * hidden_dim;
  const uint32_t num_vecs = hidden_dim / kVecSize;

  float max_value = 0.0f;
  for (uint32_t i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    input_vec_t input_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      max_value = math::max(max_value, math::abs(static_cast<float>(input_vec[j])));
    }
  }

  __shared__ float reduction_smem[kPerTokenQuantWarpSize];
  __shared__ float scale_smem;
  cta::reduce_max(max_value, reduction_smem);
  __syncthreads();
  if (threadIdx.x == 0) {
    scale_smem = reduction_smem[0] / math::FP8_E4M3_MAX;
    output_s[token_id] = scale_smem;
  }
  __syncthreads();
  const float scale_inv = 1.0f / scale_smem;

  for (uint32_t i = threadIdx.x; i < num_vecs; i += blockDim.x) {
    input_vec_t input_vec;
    output_vec_t output_vec;
    input_vec.load(token_input, i);
#pragma unroll
    for (int j = 0; j < kVecSize; ++j) {
      const float value = static_cast<float>(input_vec[j]) * scale_inv;
      output_vec[j] = static_cast<fp8_e4m3_t>(math::max(math::min(value, math::FP8_E4M3_MAX), -math::FP8_E4M3_MAX));
    }
    output_vec.store(token_output, i);
  }
}

template <typename T, int kVecSize>
void launch_per_token_quant_fp8(
    DLDevice device, const T* input, fp8_e4m3_t* output_q, float* output_s, uint32_t hidden_dim, uint32_t num_tokens) {
  constexpr uint32_t kBlockSize = 256;
  const uint32_t sm_count = host::runtime::get_sm_count(device.device_id);
  const bool use_warp_kernel = num_tokens >= sm_count * 2 * kPerTokenQuantTokensPerCTA;
  if (use_warp_kernel) {
#if defined(SGL_PER_TOKEN_QUANT_SAIL) && !defined(USE_ROCM) && SGL_CUDA_ARCH >= 800
    if (hidden_dim % 16 == 0) {
      const bool launched = hidden_dim % 1024 == 0
                                ? launch_per_token_quant_fp8_persistent<T, true>(
                                      device, input, output_q, output_s, hidden_dim, num_tokens, sm_count)
                                : launch_per_token_quant_fp8_persistent<T, false>(
                                      device, input, output_q, output_s, hidden_dim, num_tokens, sm_count);
      if (launched) return;
    }
#endif
    const uint32_t grid = host::div_ceil(num_tokens, kPerTokenQuantTokensPerCTA);
    host::LaunchKernel(grid, kBlockSize, device)(
        per_token_quant_fp8_warp_kernel<T, kVecSize>, input, output_q, output_s, hidden_dim, num_tokens);
  } else {
    host::LaunchKernel(num_tokens, kBlockSize, device)(
        per_token_quant_fp8_cta_kernel<T, kVecSize>, input, output_q, output_s, hidden_dim);
  }
}

#endif

// ---------------------------------------------------------------------------
// 4. RMSNorm + per-token quant, one launch (prefill).
//    y = (x * rsqrt(mean(x^2) + eps)) * weight is rounded to T once, written as
//    the normalized row (the indexer reads it) and quantized per token from
//    those same rounded values (the following GEMM reads that). Both passes
//    run off one staged copy of the row, so the activation is read from HBM
//    once instead of once per kernel. kInt8 selects the int8 contract
//    (scale = max(max|y|, 1e-10) / 127, round half to even) instead of FP8.
// ---------------------------------------------------------------------------
#ifndef USE_ROCM
template <int kVecSize>
SGL_DEVICE void per_token_quant_store_int8(
    const PerTokenQuantVector<__nv_bfloat16, kVecSize>& input_vec, float scale_inv, int8_t* token_output, int i) {
  constexpr int kChunk = 16;
  int8_t packed[kVecSize];
#pragma unroll
  for (uint32_t j = 0; j < kVecSize; ++j) {
#if defined(SGL_SAIL) || defined(__HGGCCC__)
    // SAIL rintf does not implement ties-to-even on every toolchain.
    const float value = static_cast<float>(input_vec[j]) * scale_inv;
    const float magnitude = fabsf(value);
    const int lo = static_cast<int>(magnitude);
    const float frac = magnitude - static_cast<float>(lo);
    const int rounded = lo + (frac > 0.5f || (frac == 0.5f && (lo & 1)));
    packed[j] = static_cast<int8_t>(value < 0.0f ? -rounded : rounded);
#else
    packed[j] = static_cast<int8_t>(rintf(static_cast<float>(input_vec[j]) * scale_inv));
#endif
  }
#pragma unroll
  for (int j = 0; j < kVecSize; j += kChunk) {
    device::AlignedVector<int8_t, kChunk> chunk;
#pragma unroll
    for (int t = 0; t < kChunk; ++t) {
      chunk[t] = packed[j + t];
    }
    chunk.store(token_output + i * kVecSize + j);
  }
}

template <
    typename T,
    typename DST_DTYPE,
    int kTokensPerCTA = 8,
    int kVecSize = 16,
    bool useAIU = false,
    bool kInt8 = false>
__global__ void rmsnorm_per_token_quant_persistent_kernel(
    const T* __restrict__ input,
    const T* __restrict__ weight,
    T* __restrict__ output_y,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    const int64_t hidden_dim,
    const int64_t input_stride,
    const int64_t num_tokens,
    const float eps) {
  const int warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);
  const int64_t first_token = static_cast<int64_t>(blockIdx.x) * kTokensPerCTA + warp_id;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kTokensPerCTA;

  extern __shared__ __align__(16) char smem_buffer[];
  const int warp_smem_stride = (hidden_dim * static_cast<int>(sizeof(T)) + 127) / 128 * 128;
  T* smem_buf = reinterpret_cast<T*>(smem_buffer + warp_id * warp_smem_stride);

  using vec_t = PerTokenQuantVector<T, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  for (int64_t token_id = first_token; token_id < num_tokens; token_id += stride) {
    const T* src = input + token_id * input_stride;
    // Stage the row once; the norm, the max and the quantize passes all read
    // it back from shared memory.
#if defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if constexpr (sizeof(T) == 2 and useAIU) {
      constexpr int AIU_CHUNK_SLISE_4 = 16 * 64;
      for (int aiu_cp_offset = 0; aiu_cp_offset < hidden_dim; aiu_cp_offset += AIU_CHUNK_SLISE_4) {
        load_128b_aiu<T, false>(smem_buf + aiu_cp_offset, src + aiu_cp_offset, 64, 16, 64, 16, 0, 0);
      }
    } else
#endif
    {
      constexpr int kCopiesPerVec = kVecSize * static_cast<int>(sizeof(T)) / 16;
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
        for (int j = 0; j < kCopiesPerVec; ++j) {
          __pipeline_memcpy_async(
              reinterpret_cast<char*>(smem_buf + i * kVecSize) + j * 16,
              reinterpret_cast<const char*>(src + i * kVecSize) + j * 16,
              16);
        }
      }
      __pipeline_commit();
      __pipeline_wait_prior(0);
    }
    __syncwarp();

    // Pass-1: E[x^2] over the row.
    float sum_sq = 0.0f;
    for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t x_vec;
      x_vec.cast_load(smem_buf + i * kVecSize);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float value = static_cast<float>(x_vec[j]);
        sum_sq = fmaf(value, value, sum_sq);
      }
    }
    const float inv = rsqrtf(device::warp::reduce_sum(sum_sq) / static_cast<float>(hidden_dim) + eps);

    // Pass-2: normalize, emit the rounded row, and track the per-token max of
    // that row (the quantize scale is derived from it, not from fp32 values).
    constexpr int kStoreChunk = 16 / static_cast<int>(sizeof(T));
    float row_max = 0.0f;
    T* dst_y = output_y + token_id * hidden_dim;
    for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t x_vec, w_vec, out_vec;
      x_vec.cast_load(smem_buf + i * kVecSize);
      w_vec.cast_load(weight + static_cast<int64_t>(i) * kVecSize);
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        const float value = static_cast<float>(x_vec[j]) * inv * static_cast<float>(w_vec[j]);
        const T rounded = static_cast<T>(value);
        out_vec[j] = rounded;
        row_max = fmaxf(row_max, fabsf(static_cast<float>(rounded)));
      }
      T* dst = dst_y + static_cast<int64_t>(i) * kVecSize;
#pragma unroll
      for (int j = 0; j < kVecSize; j += kStoreChunk) {
        device::AlignedVector<T, kStoreChunk> chunk;
#pragma unroll
        for (int t = 0; t < kStoreChunk; ++t) {
          chunk[t] = out_vec[j + t];
        }
        chunk.store(dst + j);
      }
      // Keep the rounded row for the quantize pass.
      T* smem_dst = smem_buf + i * kVecSize;
#pragma unroll
      for (int j = 0; j < kVecSize; j += kStoreChunk) {
        device::AlignedVector<T, kStoreChunk> chunk;
#pragma unroll
        for (int t = 0; t < kStoreChunk; ++t) {
          chunk[t] = out_vec[j + t];
        }
        chunk.store(smem_dst + j);
      }
    }

    const float row_absmax = device::warp::reduce_max(row_max);
    // Int8 floors the absmax and rounds half to even; FP8 uses E4M3's 448.
    const float quant_range = kInt8 ? 127.0f : device::math::FP8_E4M3_MAX;
    const float denom = kInt8 ? fmaxf(row_absmax, 1e-10f) : row_absmax;
    const float scale = denom / quant_range;
    if (lane_id == 0) {
      output_s[token_id] = scale;
    }
    // fp8 keeps the reciprocal of the stored scale (that is what the plain
    // per-token quant kernel does); int8 mirrors the triton reference's
    // 127 / absmax and relies on its 1e-10 floor instead of a zero guard.
    const float scale_inv = kInt8 ? (quant_range / denom) : (scale == 0.f ? 0.f : 1.0f / scale);

    // Pass-3: quantize the rounded row.
    DST_DTYPE* token_output = output_q + token_id * hidden_dim;
    for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t input_vec;
      input_vec.cast_load(smem_buf + i * kVecSize);
      if constexpr (kInt8) {
        per_token_quant_store_int8(input_vec, scale_inv, token_output, i);
      } else {
        per_token_quant_store(input_vec, scale_inv, token_output, i);
      }
    }
    __syncwarp();
  }
}

// Same CTA-size selection as the plain quant kernel so both launches pick a
// comparable occupancy on the same row shape.
template <typename T, typename DST_DTYPE, bool kInt8, bool kUseAIU>
bool launch_rmsnorm_per_token_quant_persistent(
    DLDevice device,
    const T* input,
    const T* weight,
    T* output_y,
    DST_DTYPE* output_q,
    float* output_s,
    uint32_t hidden_dim,
    int64_t input_stride,
    uint32_t num_tokens,
    float eps,
    uint32_t sm_count) {
  const size_t stride = (static_cast<size_t>(hidden_dim) * sizeof(T) + 127) / 128 * 128;
  int max_smem = 0;
  CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device.device_id));
  int best_cta = 0, best_score = 0, best_blocks = 0;
  size_t best_smem = 0;
  auto consider = [&](auto kernel, int cta) {
    const size_t smem = stride * cta;
    if (smem > static_cast<size_t>(max_smem)) return;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
        cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    const int blocks = host::runtime::get_blocks_per_sm(kernel, cta * kPerTokenQuantWarpSize, smem);
    const int score = blocks * cta;
    if (score > best_score || (score == best_score && cta > best_cta)) {
      best_cta = cta;
      best_score = blocks * cta;
      best_blocks = blocks;
      best_smem = smem;
    }
  };
  consider(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 2, 16, kUseAIU, kInt8>, 2);
  consider(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 4, 16, kUseAIU, kInt8>, 4);
  consider(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 8, 16, kUseAIU, kInt8>, 8);
  if (best_score == 0) return false;
  const uint32_t grid = std::min(sm_count * best_blocks, host::div_ceil(num_tokens, static_cast<uint32_t>(best_cta)));
  auto launch = [&](auto kernel) {
    host::LaunchKernel(grid, best_cta * kPerTokenQuantWarpSize, device, best_smem)(
        kernel,
        input,
        weight,
        output_y,
        output_q,
        output_s,
        static_cast<int64_t>(hidden_dim),
        input_stride,
        static_cast<int64_t>(num_tokens),
        eps);
  };
  switch (best_cta) {
    case 2:
      launch(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 2, 16, kUseAIU, kInt8>);
      break;
    case 4:
      launch(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 4, 16, kUseAIU, kInt8>);
      break;
    case 8:
      launch(rmsnorm_per_token_quant_persistent_kernel<T, DST_DTYPE, 8, 16, kUseAIU, kInt8>);
      break;
  }
  return true;
}

template <typename T, typename DST_DTYPE, bool kInt8>
bool launch_rmsnorm_per_token_quant(
    DLDevice device,
    const T* input,
    const T* weight,
    T* output_y,
    DST_DTYPE* output_q,
    float* output_s,
    uint32_t hidden_dim,
    int64_t input_stride,
    uint32_t num_tokens,
    float eps) {
  const uint32_t sm_count = host::runtime::get_sm_count(device.device_id);
  if (hidden_dim % 1024 == 0) {
    return launch_rmsnorm_per_token_quant_persistent<T, DST_DTYPE, kInt8, true>(
        device, input, weight, output_y, output_q, output_s, hidden_dim, input_stride, num_tokens, eps, sm_count);
  }
  return launch_rmsnorm_per_token_quant_persistent<T, DST_DTYPE, kInt8, false>(
      device, input, weight, output_y, output_q, output_s, hidden_dim, input_stride, num_tokens, eps, sm_count);
}
#endif

/** \brief Validate and launch dynamic per-token FP8 E4M3 quantization. */
template <typename T>
void per_token_quant_fp8(tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  using namespace host;
  auto M = SymbolicSize{"num_tokens"};
  auto MOutput = SymbolicSize{"output_num_tokens"};
  auto K = SymbolicSize{"hidden_dim"};
  auto device = SymbolicDevice{};
  device.set_options<kDLGPU>();

  TensorMatcher({M, K}).with_dtype<T>().with_device(device).verify(input);
  TensorMatcher({MOutput, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
  TensorMatcher({MOutput, 1}).with_dtype<float>().with_device(device).verify(output_s);

  CHECK_HOST(M.unwrap() > 0) << "per_token_quant_fp8: num_tokens must be positive";
  CHECK_HOST(MOutput.unwrap() >= M.unwrap())
      << "per_token_quant_fp8: output buffers must have at least " << M.unwrap() << " rows, got " << MOutput.unwrap();
  CHECK_HOST(K.unwrap() > 0 && K.unwrap() % 4 == 0)
      << "per_token_quant_fp8: hidden_dim must be positive and divisible by 4, got " << K.unwrap();
  CHECK_HOST(M.unwrap() <= UINT32_MAX && K.unwrap() <= UINT32_MAX)
      << "per_token_quant_fp8: dimensions exceed uint32 indexing";

  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t hidden_dim = static_cast<uint32_t>(K.unwrap());
  const void* in_ptr = input.data_ptr();
  void* oq_ptr = output_q.data_ptr();
  void* os_ptr = output_s.data_ptr();
  CHECK_HOST(in_ptr != nullptr && oq_ptr != nullptr && os_ptr != nullptr)
      << "per_token_quant_fp8: null tensor data pointer";
  constexpr size_t kMinInAlign = 4u * sizeof(T);
  CHECK_HOST(
      (reinterpret_cast<uintptr_t>(in_ptr) % kMinInAlign) == 0u &&
      (reinterpret_cast<uintptr_t>(os_ptr) % alignof(float)) == 0u)
      << "per_token_quant_fp8: misaligned input or output_s pointer";
  const uint64_t elems = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(hidden_dim);
  CHECK_HOST(elems <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(T))) << "per_token_quant_fp8: byte span overflow";
  const size_t in_bytes = static_cast<size_t>(elems) * sizeof(T);
  const size_t oq_bytes = static_cast<size_t>(elems) * sizeof(fp8_e4m3_t);
  const size_t os_bytes = static_cast<size_t>(num_tokens) * sizeof(float);
  CHECK_HOST(
      !ptq_ranges_overlap(oq_ptr, oq_bytes, in_ptr, in_bytes) &&
      !ptq_ranges_overlap(os_ptr, os_bytes, in_ptr, in_bytes) &&
      !ptq_ranges_overlap(oq_ptr, oq_bytes, os_ptr, os_bytes))
      << "per_token_quant_fp8: input/output_q/output_s must not alias";
#ifndef USE_ROCM
  constexpr uint32_t kMaxVecSize = 16;
  const bool in_aligned16 = (reinterpret_cast<uintptr_t>(in_ptr) % 16u) == 0u;
  const bool oq_aligned16 = (reinterpret_cast<uintptr_t>(oq_ptr) % 16u) == 0u;
#else
  constexpr uint32_t kMaxVecSize = 16 / sizeof(T);
  const bool in_aligned16 = true;
  const bool oq_aligned16 = true;
#endif
  if (hidden_dim % kMaxVecSize == 0 && in_aligned16 && oq_aligned16) {
    launch_per_token_quant_fp8<T, kMaxVecSize>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens);
#ifndef USE_ROCM
  } else if (hidden_dim % 8 == 0 && in_aligned16) {
    launch_per_token_quant_fp8<T, 8>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens);
#endif
  } else {
    launch_per_token_quant_fp8<T, 4>(
        device.unwrap(),
        static_cast<const T*>(input.data_ptr()),
        static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
        static_cast<float*>(output_s.data_ptr()),
        hidden_dim,
        num_tokens);
  }
}

#ifndef USE_ROCM
/** \brief Validate and launch fused RMSNorm + per-token quantization.
 *
 * ``input`` is ``[M, K]`` and may be a row slice with ``stride(0) > K``;
 * ``output_y`` receives the normalized row in the input dtype, ``output_q`` /
 * ``output_s`` the per-token payload for the following GEMM. The fp8 entry
 * point takes an E4M3 payload, the int8 entry point an int8 payload whose
 * scale is max(max|y|, 1e-10) / 127.
 */
template <typename T, typename DST_DTYPE, bool kInt8>
void rmsnorm_per_token_quant_impl(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output_y,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    double eps) {
  using namespace host;
  auto M = SymbolicSize{"num_tokens"};
  auto K = SymbolicSize{"hidden_dim"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({M, K}).with_dtype<T>().with_device(device).with_strides({-1, 1}).verify(input);
  TensorMatcher({K}).with_dtype<T>().with_device(device).verify(weight);
  TensorMatcher({M, K}).with_dtype<T>().with_device(device).verify(output_y);
  if constexpr (kInt8) {
    TensorMatcher({M, K}).with_dtype<int8_t>().with_device(device).verify(output_q);
  } else {
    TensorMatcher({M, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
  }
  TensorMatcher({M, 1}).with_dtype<float>().with_device(device).verify(output_s);

  CHECK_HOST(M.unwrap() > 0) << "rmsnorm_per_token_quant: num_tokens must be positive";
  CHECK_HOST(K.unwrap() > 0 && K.unwrap() % 16 == 0)
      << "rmsnorm_per_token_quant: hidden_dim must be positive and a multiple of 16, got " << K.unwrap();
  CHECK_HOST(M.unwrap() <= UINT32_MAX && K.unwrap() <= UINT32_MAX)
      << "rmsnorm_per_token_quant: dimensions exceed uint32 indexing";

  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t hidden_dim = static_cast<uint32_t>(K.unwrap());
  // Bound to a local first: CHECK_HOST is a macro, and the commas inside the
  // template argument list would be read as extra macro arguments.
  const bool launched = launch_rmsnorm_per_token_quant<T, DST_DTYPE, kInt8>(
      device.unwrap(),
      static_cast<const T*>(input.data_ptr()),
      static_cast<const T*>(weight.data_ptr()),
      static_cast<T*>(output_y.data_ptr()),
      static_cast<DST_DTYPE*>(output_q.data_ptr()),
      static_cast<float*>(output_s.data_ptr()),
      hidden_dim,
      input.stride(0),
      num_tokens,
      static_cast<float>(eps));
  CHECK_HOST(launched) << "rmsnorm_per_token_quant: no launch configuration fits hidden_dim=" << hidden_dim;
}

template <typename T>
void rmsnorm_per_token_quant_fp8(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output_y,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    double eps) {
  rmsnorm_per_token_quant_impl<T, fp8_e4m3_t, false>(input, weight, output_y, output_q, output_s, eps);
}

template <typename T>
void rmsnorm_per_token_quant_int8(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView output_y,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    double eps) {
  rmsnorm_per_token_quant_impl<T, int8_t, true>(input, weight, output_y, output_q, output_s, eps);
}

#endif  // !USE_ROCM (fused RMSNorm quantization)

#ifndef USE_ROCM
// ---------------------------------------------------------------------------
// 5. Fused CP interleave_rows + dynamic per-token FP8 E4M3 quantization
// ---------------------------------------------------------------------------
template <
    typename T,
    typename DST_DTYPE,
    int kTokensPerCTA,
    int kVecSize,
    bool useAIU,
    bool kToRankMajor,
    bool kWriteRaw>
__global__ void per_token_quant_fp8_interleave_persistent_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    T* __restrict__ output_raw,
    const int64_t hidden_dim,
    const int64_t input_rows,
    const int64_t output_rows,
    const int64_t cp_size,
    const int64_t rank_rows) {
  const int warp_id = threadIdx.x / kPerTokenQuantWarpSize;
  const int lane_id = threadIdx.x & (kPerTokenQuantWarpSize - 1);
  const int64_t first_token = static_cast<int64_t>(blockIdx.x) * kTokensPerCTA + warp_id;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * kTokensPerCTA;

  extern __shared__ __align__(16) char smem_buffer[];
  const int warp_smem_stride = (hidden_dim * static_cast<int>(sizeof(T)) + 127) / 128 * 128;
  T* smem_buf = reinterpret_cast<T*>(smem_buffer + warp_id * warp_smem_stride);

  constexpr int kCopiesPerVec = kVecSize * static_cast<int>(sizeof(T)) / 16;
  using vec_t = PerTokenQuantVector<T, kVecSize>;
  const int32_t num_vec_elems = hidden_dim / kVecSize;

  for (int64_t token_id = first_token; token_id < output_rows; token_id += stride) {
    const int64_t src_row = kToRankMajor ? ((token_id % rank_rows) * cp_size + (token_id / rank_rows))
                                         : ((token_id % cp_size) * rank_rows + (token_id / cp_size));
    DST_DTYPE* token_output = output_q + token_id * hidden_dim;
    if (src_row >= input_rows) {
      if (lane_id == 0) output_s[token_id] = 0.0f;
      const uint4 zero_u4 = make_uint4(0, 0, 0, 0);
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
        if constexpr (kVecSize == 16) {
          *reinterpret_cast<uint4*>(token_output + i * kVecSize) = zero_u4;
        } else {
          for (int k = 0; k < kVecSize; ++k) {
            token_output[i * kVecSize + k] = static_cast<DST_DTYPE>(0.0f);
          }
        }
        if constexpr (kWriteRaw) {
          T* raw_dst = output_raw + token_id * hidden_dim + i * kVecSize;
#pragma unroll
          for (int j = 0; j < kCopiesPerVec; ++j) {
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(raw_dst) + j * 16) = zero_u4;
          }
        }
      }
      continue;
    }

    const T* src = input + src_row * hidden_dim;
#if defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if constexpr (sizeof(T) == 2 and useAIU) {
      constexpr int AIU_CHUNK_SLISE_4 = 16 * 64;
      for (int aiu_cp_offset = 0; aiu_cp_offset < hidden_dim; aiu_cp_offset += AIU_CHUNK_SLISE_4) {
        load_128b_aiu<T, false>(smem_buf + aiu_cp_offset, src + aiu_cp_offset, 64, 16, 64, 16, 0, 0);
      }
    } else
#endif
    {
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
        for (int j = 0; j < kCopiesPerVec; ++j) {
          __pipeline_memcpy_async(
              reinterpret_cast<char*>(smem_buf + i * kVecSize) + j * 16,
              reinterpret_cast<const char*>(src + i * kVecSize) + j * 16,
              16);
        }
      }
    }
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncwarp();

    float warp_max_result;
    if constexpr (std::is_same_v<T, __nv_half>) {
      __half2 max_h2 = __halves2half2(__float2half(0.0f), __float2half(0.0f));
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
        const __half2* chunk = reinterpret_cast<const __half2*>(smem_buf + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize / 2; ++j) {
          max_h2 = __hmax2(max_h2, __habs2(chunk[j]));
        }
      }
#pragma unroll
      for (int offset = kPerTokenQuantWarpSize / 2; offset > 0; offset >>= 1) {
        max_h2 = __hmax2(max_h2, __shfl_xor_sync(0xffffffff, max_h2, offset));
      }
      float2 max_f2 = __half22float2(max_h2);
      warp_max_result = fmaxf(max_f2.x, max_f2.y);
#if (defined(SGL_PER_TOKEN_QUANT_SAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890) || \
    (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900)
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
      uint32_t max_bits = 0;
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
        const uint32_t* chunk = reinterpret_cast<const uint32_t*>(smem_buf + i * kVecSize);
#pragma unroll
        for (uint32_t j = 0; j < kVecSize / 2; ++j) {
          uint32_t abs_bits;
          asm("abs.bf16x2 %0, %1;\n" : "=r"(abs_bits) : "r"(chunk[j]));
          asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(abs_bits));
        }
      }
#pragma unroll
      for (int offset = kPerTokenQuantWarpSize / 2; offset > 0; offset >>= 1) {
        uint32_t tmp = __shfl_xor_sync(0xffffffff, max_bits, offset);
        asm("max.bf16x2 %0, %1, %2;\n" : "=r"(max_bits) : "r"(max_bits), "r"(tmp));
      }
      __nv_bfloat162 max_bf2 = *reinterpret_cast<__nv_bfloat162*>(&max_bits);
      warp_max_result = fmaxf(__bfloat162float(max_bf2.x), __bfloat162float(max_bf2.y));
#endif
    } else {
      float max_value = 0.f;
      for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
#pragma unroll
        for (uint32_t j = 0; j < kVecSize; ++j) {
          max_value = fmaxf(max_value, fabsf(static_cast<float>(smem_buf[i * kVecSize + j])));
        }
      }
      warp_max_result = device::warp::reduce_max(max_value);
    }

    const float scale = ptq_exact_div_e4m3_max(warp_max_result);
    if (lane_id == 0) output_s[token_id] = scale;
    const float scale_inv = (scale >= 1.17549435e-38f) ? ptq_exact_rcp_f32(scale) : 0.f;

    for (int32_t i = lane_id; i < num_vec_elems; i += kPerTokenQuantWarpSize) {
      vec_t input_vec;
#pragma unroll
      for (uint32_t j = 0; j < kVecSize; ++j) {
        input_vec[j] = smem_buf[i * kVecSize + j];
      }
      per_token_quant_store(input_vec, scale_inv, token_output, i);
      if constexpr (kWriteRaw) {
        T* raw_dst = output_raw + token_id * hidden_dim + i * kVecSize;
#pragma unroll
        for (int j = 0; j < kCopiesPerVec; ++j) {
          *reinterpret_cast<uint4*>(reinterpret_cast<char*>(raw_dst) + j * 16) =
              *reinterpret_cast<const uint4*>(reinterpret_cast<const char*>(input_vec.values) + j * 16);
        }
      }
    }
    __syncwarp();
  }
}

template <typename T, typename DST_DTYPE, int kVecSize, bool kToRankMajor, bool kWriteRaw>
__global__ void per_token_quant_fp8_interleave_small_kernel(
    const T* __restrict__ input,
    DST_DTYPE* __restrict__ output_q,
    float* __restrict__ output_s,
    T* __restrict__ output_raw,
    const int64_t hidden_dim,
    const int64_t input_rows,
    const int64_t output_rows,
    const int64_t cp_size,
    const int64_t rank_rows) {
  const int64_t token_id = blockIdx.x;
  if (token_id >= output_rows) return;
  const int tid = threadIdx.x;
  const int block_dim = blockDim.x;
  const int64_t src_row = kToRankMajor ? ((token_id % rank_rows) * cp_size + (token_id / rank_rows))
                                       : ((token_id % cp_size) * rank_rows + (token_id / cp_size));
  DST_DTYPE* token_output = output_q + token_id * hidden_dim;
  const int32_t num_vec_elems = hidden_dim / kVecSize;
  using vec_t = PerTokenQuantVector<T, kVecSize>;

  if (src_row >= input_rows) {
    if (tid == 0) output_s[token_id] = 0.0f;
    for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
      for (int k = 0; k < kVecSize; ++k) {
        token_output[i * kVecSize + k] = static_cast<DST_DTYPE>(0.0f);
        if constexpr (kWriteRaw) {
          output_raw[token_id * hidden_dim + i * kVecSize + k] = static_cast<T>(0.0f);
        }
      }
    }
    return;
  }

  const T* token_input = input + src_row * hidden_dim;
  float max_value = 0.f;
  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);
#pragma unroll
    for (uint32_t j = 0; j < kVecSize; ++j) {
      max_value = fmaxf(max_value, fabsf(static_cast<float>(input_vec[j])));
    }
  }
  __shared__ float block_max_shared;
  float block_max = per_token_quant_block_max(max_value);
  if (tid == 0) {
    block_max_shared = ptq_exact_div_e4m3_max(block_max);
    output_s[token_id] = block_max_shared;
  }
  __syncthreads();
  const float scale = block_max_shared;
  const float scale_inv = (scale >= 1.17549435e-38f) ? ptq_exact_rcp_f32(scale) : 0.f;

  for (int32_t i = tid; i < num_vec_elems; i += block_dim) {
    vec_t input_vec;
    input_vec.cast_load(token_input + i * kVecSize);
    per_token_quant_store(input_vec, scale_inv, token_output, i);
    if constexpr (kWriteRaw) {
      for (int k = 0; k < kVecSize; ++k) {
        output_raw[token_id * hidden_dim + i * kVecSize + k] = input_vec[k];
      }
    }
  }
}

template <typename T, bool kUseAIU, bool kToRankMajor, bool kWriteRaw>
bool launch_per_token_quant_fp8_interleave_persistent(
    DLDevice device,
    const T* input,
    fp8_e4m3_t* output_q,
    float* output_s,
    T* output_raw,
    uint32_t hidden_dim,
    uint32_t input_rows,
    uint32_t output_rows,
    int64_t cp_size,
    int64_t rank_rows,
    uint32_t sm_count) {
  if (hidden_dim <= 0 || static_cast<uint64_t>(hidden_dim) > 0xFFFFFFFFULL) return false;
  struct CachedInterleaveCfg {
    int best_cta = 0;
    int best_score = 0;
    int best_blocks = 0;
    size_t best_smem = 0;
  };
  static std::mutex cfg_mu;
  static std::unordered_map<uint64_t, CachedInterleaveCfg> cfg_cache;
  // Monotonic per-(device_id, cta) high-water mark for MaxDynamicSharedMemorySize
  // so misses on smaller hidden_dim never clobber a larger cached hidden_dim downward.
  static std::unordered_map<uint64_t, size_t> smem_hwm_cache;
  const uint64_t cache_key = (static_cast<uint64_t>(static_cast<uint32_t>(device.device_id)) << 32) |
                             static_cast<uint64_t>(static_cast<uint32_t>(hidden_dim));
  CachedInterleaveCfg cfg{};
  {
    std::lock_guard<std::mutex> lock(cfg_mu);
    auto it = cfg_cache.find(cache_key);
    if (it != cfg_cache.end()) {
      cfg = it->second;
    } else {
      cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
      if (cudaStreamIsCapturing(host::LaunchKernel::resolve_device(device), &capture_status) == cudaSuccess &&
          capture_status != cudaStreamCaptureStatusNone) {
        return false;
      }
      ScopedCudaDevice dev_guard(device.device_id);
      const size_t stride = (static_cast<size_t>(hidden_dim) * sizeof(T) + 127) / 128 * 128;
      int max_smem = 0;
      CHECK_CUDA(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device.device_id));
      auto consider = [&](auto kernel, int cta) {
        const size_t smem = stride * cta;
        if (smem > static_cast<size_t>(max_smem)) return;
        const uint64_t hwm_key =
            (static_cast<uint64_t>(static_cast<uint32_t>(device.device_id)) << 8) | static_cast<uint64_t>(cta);
        auto hwm_it = smem_hwm_cache.find(hwm_key);
        const size_t cur_hwm = (hwm_it != smem_hwm_cache.end()) ? hwm_it->second : 0;
        if (smem > cur_hwm) {
          if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) !=
              cudaSuccess) {
            (void)cudaGetLastError();
            return;
          }
          smem_hwm_cache[hwm_key] = smem;
        }
        const int blocks = host::runtime::get_blocks_per_sm(kernel, cta * kPerTokenQuantWarpSize, smem);
        const int score = blocks * cta;
        if (score > cfg.best_score || (score == cfg.best_score && cta > cfg.best_cta)) {
          cfg.best_cta = cta;
          cfg.best_score = score;
          cfg.best_blocks = blocks;
          cfg.best_smem = smem;
        }
      };
      consider(
          per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 2, 16, kUseAIU, kToRankMajor, kWriteRaw>, 2);
      consider(
          per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 4, 16, kUseAIU, kToRankMajor, kWriteRaw>, 4);
      consider(
          per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 8, 16, kUseAIU, kToRankMajor, kWriteRaw>, 8);
      cfg_cache.emplace(cache_key, cfg);
    }
  }
  const int best_cta = cfg.best_cta;
  const int best_score = cfg.best_score;
  const int best_blocks = cfg.best_blocks;
  const size_t best_smem = cfg.best_smem;
  if (best_score == 0) return false;
  const uint32_t grid = std::min(
      sm_count * static_cast<uint32_t>(best_blocks), ptq_div_ceil_u32(output_rows, static_cast<uint32_t>(best_cta)));
  auto launch = [&](auto kernel) {
    host::LaunchKernel(grid, best_cta * kPerTokenQuantWarpSize, device, best_smem)(
        kernel,
        input,
        output_q,
        output_s,
        output_raw,
        static_cast<int64_t>(hidden_dim),
        static_cast<int64_t>(input_rows),
        static_cast<int64_t>(output_rows),
        cp_size,
        rank_rows);
  };
  switch (best_cta) {
    case 2:
      launch(per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 2, 16, kUseAIU, kToRankMajor, kWriteRaw>);
      break;
    case 4:
      launch(per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 4, 16, kUseAIU, kToRankMajor, kWriteRaw>);
      break;
    case 8:
      launch(per_token_quant_fp8_interleave_persistent_kernel<T, fp8_e4m3_t, 8, 16, kUseAIU, kToRankMajor, kWriteRaw>);
      break;
  }
  return true;
}

template <int kThreads, int kMaxPairs, bool kToRankMajor, bool kWriteRaw>
__global__ __launch_bounds__(kThreads) void per_token_quant_fp8_interleave_bf16_reg_kernel(
    const __nv_bfloat16* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    float* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_raw,
    const int64_t hidden_dim,
    const int64_t input_rows,
    const int64_t output_rows,
    const int64_t cp_size,
    const int64_t rank_rows) {
  constexpr int kWarps = kThreads / 32;
  const int64_t token_id = static_cast<int64_t>(blockIdx.x);
  if (token_id >= output_rows) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t num_u4_fp8 = hidden_dim >> 4;
  const int64_t src_row = kToRankMajor ? ((token_id % rank_rows) * cp_size + (token_id / rank_rows))
                                       : ((token_id % cp_size) * rank_rows + (token_id / cp_size));
  uint8_t* dst = reinterpret_cast<uint8_t*>(output_q) + token_id * hidden_dim;

  if (src_row >= input_rows) {
    if (tid == 0) output_s[token_id] = 0.0f;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < kMaxPairs; ++p) {
      const int64_t idx = static_cast<int64_t>(p) * kThreads + tid;
      if (idx < num_u4_fp8) {
        ptq_st_u4_cs(dst + idx * 16, zero_u4);
        if constexpr (kWriteRaw) {
          __nv_bfloat16* raw_dst = output_raw + token_id * hidden_dim + idx * 16;
          ptq_st_u4_cs(raw_dst, zero_u4);
          ptq_st_u4_cs(raw_dst + 8, zero_u4);
        }
      }
    }
    return;
  }

  const __nv_bfloat16* src = input + src_row * hidden_dim;
  uint4 va[kMaxPairs];
  uint4 vb[kMaxPairs];
  uint32_t max_bits = 0u;
#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * kThreads + tid;
    if (idx < num_u4_fp8) {
      va[p] = ptq_ld_u4_cs(src + idx * 16);
      vb[p] = ptq_ld_u4_cs(src + idx * 16 + 8);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, va[p].w);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].x);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].y);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].z);
      max_bits = ptq_bf16x2_abs_max_update(max_bits, vb[p].w);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    max_bits = ptq_bf16x2_max(max_bits, __shfl_xor_sync(0xffffffffu, max_bits, off));
  }
  __shared__ uint32_t sm_max[kWarps];
  if (lane == 0) sm_max[warp_id] = max_bits;
  __syncthreads();
  uint32_t row_max = sm_max[0];
#pragma unroll
  for (int w = 1; w < kWarps; ++w)
    row_max = ptq_bf16x2_max(row_max, sm_max[w]);
  const __nv_bfloat162 mb = *reinterpret_cast<const __nv_bfloat162*>(&row_max);
  const float amax = fmaxf(__bfloat162float(mb.x), __bfloat162float(mb.y));
  const float scale = ptq_exact_div_e4m3_max(amax);
  if (tid == 0) output_s[token_id] = scale;
  const float scale_inv = (scale >= 1.17549435e-38f) ? ptq_exact_rcp_f32(scale) : 0.0f;

#pragma unroll
  for (int p = 0; p < kMaxPairs; ++p) {
    const int64_t idx = static_cast<int64_t>(p) * kThreads + tid;
    if (idx < num_u4_fp8) {
      ptq_st_u4_cs(dst + idx * 16, ptq_quant_bf16x16_to_e4m3_u4(va[p], vb[p], scale_inv));
      if constexpr (kWriteRaw) {
        __nv_bfloat16* raw_dst = output_raw + token_id * hidden_dim + idx * 16;
        ptq_st_u4_cs(raw_dst, va[p]);
        ptq_st_u4_cs(raw_dst + 8, vb[p]);
      }
    }
  }
}

template <typename T, int kVecSize, bool kToRankMajor, bool kWriteRaw>
void launch_per_token_quant_fp8_interleave(
    DLDevice device,
    const T* input,
    fp8_e4m3_t* output_q,
    float* output_s,
    T* output_raw,
    uint32_t hidden_dim,
    uint32_t input_rows,
    uint32_t output_rows,
    int64_t cp_size,
    int64_t rank_rows) {
  const uint32_t sm_count = host::runtime::get_sm_count(device.device_id);
#if defined(SGL_PER_TOKEN_QUANT_SAIL_REG) && SGL_CUDA_ARCH >= 890
  if constexpr (std::is_same_v<T, __nv_bfloat16> && kVecSize == 16) {
    const bool aligned16 = (input_rows == 0u || (reinterpret_cast<uintptr_t>(input) % 16u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(output_q) % 16u) == 0u) &&
                           (!kWriteRaw || ((reinterpret_cast<uintptr_t>(output_raw) % 16u) == 0u));
    if (aligned16 && hidden_dim > 1024u && hidden_dim <= 8192u && output_rows <= static_cast<uint32_t>(INT32_MAX)) {
      const bool use_128t = (output_rows > sm_count * 8u) && (output_rows <= sm_count * 16u);
      if (hidden_dim <= 4096u) {
        if (use_128t) {
          host::LaunchKernel(output_rows, 128, device)(
              per_token_quant_fp8_interleave_bf16_reg_kernel<128, 2, kToRankMajor, kWriteRaw>,
              input,
              output_q,
              output_s,
              output_raw,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(input_rows),
              static_cast<int64_t>(output_rows),
              cp_size,
              rank_rows);
        } else {
          host::LaunchKernel(output_rows, 256, device)(
              per_token_quant_fp8_interleave_bf16_reg_kernel<256, 1, kToRankMajor, kWriteRaw>,
              input,
              output_q,
              output_s,
              output_raw,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(input_rows),
              static_cast<int64_t>(output_rows),
              cp_size,
              rank_rows);
        }
      } else {
        if (use_128t) {
          host::LaunchKernel(output_rows, 128, device)(
              per_token_quant_fp8_interleave_bf16_reg_kernel<128, 4, kToRankMajor, kWriteRaw>,
              input,
              output_q,
              output_s,
              output_raw,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(input_rows),
              static_cast<int64_t>(output_rows),
              cp_size,
              rank_rows);
        } else {
          host::LaunchKernel(output_rows, 256, device)(
              per_token_quant_fp8_interleave_bf16_reg_kernel<256, 2, kToRankMajor, kWriteRaw>,
              input,
              output_q,
              output_s,
              output_raw,
              static_cast<int64_t>(hidden_dim),
              static_cast<int64_t>(input_rows),
              static_cast<int64_t>(output_rows),
              cp_size,
              rank_rows);
        }
      }
      return;
    }
  }
#endif
  const bool use_large_batch = output_rows >= sm_count * 2 * kPerTokenQuantTokensPerCTA;
#if SGL_CUDA_ARCH >= 800
  if (use_large_batch && kVecSize == 16) {
    if (hidden_dim % 1024 == 0) {
      if (launch_per_token_quant_fp8_interleave_persistent<T, true, kToRankMajor, kWriteRaw>(
              device,
              input,
              output_q,
              output_s,
              output_raw,
              hidden_dim,
              input_rows,
              output_rows,
              cp_size,
              rank_rows,
              sm_count))
        return;
    } else {
      if (launch_per_token_quant_fp8_interleave_persistent<T, false, kToRankMajor, kWriteRaw>(
              device,
              input,
              output_q,
              output_s,
              output_raw,
              hidden_dim,
              input_rows,
              output_rows,
              cp_size,
              rank_rows,
              sm_count))
        return;
    }
  }
#endif
  host::LaunchKernel(output_rows, 256, device)(
      per_token_quant_fp8_interleave_small_kernel<T, fp8_e4m3_t, kVecSize, kToRankMajor, kWriteRaw>,
      input,
      output_q,
      output_s,
      output_raw,
      static_cast<int64_t>(hidden_dim),
      static_cast<int64_t>(input_rows),
      static_cast<int64_t>(output_rows),
      cp_size,
      rank_rows);
}

template <typename T, bool kWriteRaw>
void per_token_quant_fp8_interleave_impl(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    const tvm::ffi::TensorView* output_raw_view,
    int64_t cp_size,
    int64_t rank_rows,
    bool to_rank_major) {
  using namespace host;
  auto MIn = SymbolicSize{"input_rows"};
  auto MOut = SymbolicSize{"output_rows"};
  auto K = SymbolicSize{"hidden_dim"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({MIn, K}).with_dtype<T>().with_device(device).verify(input);
  TensorMatcher({MOut, K}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
  TensorMatcher({MOut, 1}).with_dtype<float>().with_device(device).verify(output_s);
  T* output_raw_ptr = nullptr;
  if constexpr (kWriteRaw) {
    CHECK_HOST(output_raw_view != nullptr) << "per_token_quant_fp8_interleave_dual: missing output_raw";
    TensorMatcher({MOut, K}).with_dtype<T>().with_device(device).verify(*output_raw_view);
    output_raw_ptr = static_cast<T*>(output_raw_view->data_ptr());
  }

  CHECK_HOST(K.unwrap() > 0 && K.unwrap() % 4 == 0)
      << "per_token_quant_fp8_interleave: hidden_dim must be positive and divisible by 4";
  CHECK_HOST(cp_size > 0 && rank_rows > 0 && rank_rows <= INT64_MAX / cp_size)
      << "per_token_quant_fp8_interleave: invalid cp_size/rank_rows";
  CHECK_HOST(
      MIn.unwrap() >= 0 && MOut.unwrap() >= 0 && MOut.unwrap() <= cp_size * rank_rows && MIn.unwrap() <= INT32_MAX &&
      MOut.unwrap() <= INT32_MAX && K.unwrap() <= INT32_MAX)
      << "per_token_quant_fp8_interleave: dimensions exceed valid CP/int32 limits";
  if (MOut.unwrap() == 0) return;

  const uint32_t input_rows = static_cast<uint32_t>(MIn.unwrap());
  const uint32_t output_rows = static_cast<uint32_t>(MOut.unwrap());
  const uint32_t hidden_dim = static_cast<uint32_t>(K.unwrap());
  const void* in_ptr = input.data_ptr();
  void* oq_ptr = output_q.data_ptr();
  void* os_ptr = output_s.data_ptr();
  CHECK_HOST(
      (input_rows == 0 || in_ptr != nullptr) && oq_ptr != nullptr && os_ptr != nullptr &&
      (!kWriteRaw || output_raw_ptr != nullptr))
      << "per_token_quant_fp8_interleave: null tensor data pointer";
  constexpr size_t kMinInAlign = 4u * sizeof(T);
  CHECK_HOST(
      (input_rows == 0 || (reinterpret_cast<uintptr_t>(in_ptr) % kMinInAlign) == 0u) &&
      (reinterpret_cast<uintptr_t>(os_ptr) % alignof(float)) == 0u &&
      (!kWriteRaw || (reinterpret_cast<uintptr_t>(output_raw_ptr) % alignof(T)) == 0u))
      << "per_token_quant_fp8_interleave: misaligned tensor pointer";
  const uint64_t in_elems = static_cast<uint64_t>(input_rows) * static_cast<uint64_t>(hidden_dim);
  const uint64_t out_elems = static_cast<uint64_t>(output_rows) * static_cast<uint64_t>(hidden_dim);
  CHECK_HOST(
      in_elems <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(T)) &&
      out_elems <= (static_cast<uint64_t>(UINTPTR_MAX) / sizeof(T)))
      << "per_token_quant_fp8_interleave: byte span overflow";
  const size_t in_bytes = static_cast<size_t>(in_elems) * sizeof(T);
  const size_t oq_bytes = static_cast<size_t>(out_elems) * sizeof(fp8_e4m3_t);
  const size_t os_bytes = static_cast<size_t>(output_rows) * sizeof(float);
  const size_t raw_bytes = kWriteRaw ? (static_cast<size_t>(out_elems) * sizeof(T)) : 0;
  CHECK_HOST(
      !ptq_ranges_overlap(oq_ptr, oq_bytes, in_ptr, in_bytes) &&
      !ptq_ranges_overlap(os_ptr, os_bytes, in_ptr, in_bytes) &&
      !ptq_ranges_overlap(oq_ptr, oq_bytes, os_ptr, os_bytes) &&
      (!kWriteRaw || (!ptq_ranges_overlap(output_raw_ptr, raw_bytes, in_ptr, in_bytes) &&
                      !ptq_ranges_overlap(output_raw_ptr, raw_bytes, oq_ptr, oq_bytes) &&
                      !ptq_ranges_overlap(output_raw_ptr, raw_bytes, os_ptr, os_bytes))))
      << "per_token_quant_fp8_interleave: buffers must not alias";

#define DISPATCH_INTERLEAVE_VEC(VEC)                                   \
  do {                                                                 \
    if (to_rank_major) {                                               \
      launch_per_token_quant_fp8_interleave<T, VEC, true, kWriteRaw>(  \
          device.unwrap(),                                             \
          static_cast<const T*>(input.data_ptr()),                     \
          static_cast<fp8_e4m3_t*>(output_q.data_ptr()),               \
          static_cast<float*>(output_s.data_ptr()),                    \
          output_raw_ptr,                                              \
          hidden_dim,                                                  \
          input_rows,                                                  \
          output_rows,                                                 \
          cp_size,                                                     \
          rank_rows);                                                  \
    } else {                                                           \
      launch_per_token_quant_fp8_interleave<T, VEC, false, kWriteRaw>( \
          device.unwrap(),                                             \
          static_cast<const T*>(input.data_ptr()),                     \
          static_cast<fp8_e4m3_t*>(output_q.data_ptr()),               \
          static_cast<float*>(output_s.data_ptr()),                    \
          output_raw_ptr,                                              \
          hidden_dim,                                                  \
          input_rows,                                                  \
          output_rows,                                                 \
          cp_size,                                                     \
          rank_rows);                                                  \
    }                                                                  \
  } while (0)

  const bool in_aligned16 = (input_rows == 0u) || ((reinterpret_cast<uintptr_t>(in_ptr) % 16u) == 0u);
  const bool oq_aligned16 = (reinterpret_cast<uintptr_t>(oq_ptr) % 16u) == 0u;
  const bool raw_aligned16 = !kWriteRaw || ((reinterpret_cast<uintptr_t>(output_raw_ptr) % 16u) == 0u);
  if (hidden_dim % 16 == 0 && in_aligned16 && oq_aligned16 && raw_aligned16) {
    DISPATCH_INTERLEAVE_VEC(16);
  } else if (hidden_dim % 8 == 0 && in_aligned16) {
    DISPATCH_INTERLEAVE_VEC(8);
  } else {
    DISPATCH_INTERLEAVE_VEC(4);
  }
#undef DISPATCH_INTERLEAVE_VEC
}

template <typename T>
void per_token_quant_fp8_interleave(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    int64_t cp_size,
    int64_t rank_rows,
    bool to_rank_major) {
  per_token_quant_fp8_interleave_impl<T, false>(input, output_q, output_s, nullptr, cp_size, rank_rows, to_rank_major);
}

template <typename T>
void per_token_quant_fp8_interleave_dual(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output_q,
    tvm::ffi::TensorView output_s,
    tvm::ffi::TensorView output_raw,
    int64_t cp_size,
    int64_t rank_rows,
    bool to_rank_major) {
  per_token_quant_fp8_interleave_impl<T, true>(
      input, output_q, output_s, &output_raw, cp_size, rank_rows, to_rank_major);
}
#endif

}  // namespace sglang

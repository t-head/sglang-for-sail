#pragma once

// Include after per_token_quant_fp8.cuh in the SAIL-only JIT module.
namespace sglang {

// Preserve the persistent kernel's lane ownership and reduction order.
// 1280 BF16 values occupy at most three 16-element vectors per lane.
template <typename T, bool WriteY>
__global__ void q_lora_verify_kernel(const T* input, const T* weight, T* y, fp8_e4m3_t* q, float* scales, float eps) {
  constexpr int kHidden = 1280, kStride = 1792, kVec = 16, kWarps = 2;
  constexpr int kVectors = kHidden / kVec;
  const int row = blockIdx.x * kWarps + threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  using Vec = PerTokenQuantVector<T, kVec>;
  Vec values[3];
  float sum = 0.0f;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int i = lane + 32 * u;
    if (i < kVectors) {
      values[u].cast_load(input + row * kStride + i * kVec);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const float x = static_cast<float>(values[u][j]);
        sum = fmaf(x, x, sum);
      }
    }
  }
  const float inv = rsqrtf(device::warp::reduce_sum(sum) / static_cast<float>(kHidden) + eps);
  float amax = 0.0f;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int i = lane + 32 * u;
    if (i < kVectors) {
      Vec w;
      w.cast_load(weight + i * kVec);
#pragma unroll
      for (int j = 0; j < kVec; ++j) {
        const T rounded = static_cast<T>(static_cast<float>(values[u][j]) * inv * static_cast<float>(w[j]));
        values[u][j] = rounded;
        amax = fmaxf(amax, fabsf(static_cast<float>(rounded)));
      }
      if constexpr (WriteY) {
#pragma unroll
        for (int j = 0; j < kVec; j += 8) {
          device::AlignedVector<T, 8> chunk;
#pragma unroll
          for (int k = 0; k < 8; ++k)
            chunk[k] = values[u][j + k];
          chunk.store(y + row * kHidden + i * kVec + j);
        }
      }
    }
  }
  const float scale = device::warp::reduce_max(amax) / device::math::FP8_E4M3_MAX;
  if (lane == 0) scales[row] = scale;
  const float scale_inv = scale == 0.f ? 0.f : 1.f / scale;
#pragma unroll
  for (int u = 0; u < 3; ++u) {
    const int i = lane + 32 * u;
    if (i < kVectors) per_token_quant_store(values[u], scale_inv, q + row * kHidden, i);
  }
}

template <typename T>
void q_lora_verify(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView weight,
    tvm::ffi::TensorView y,
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView scales,
    double eps) {
  using namespace host;
  auto dev = SymbolicDevice{};
  dev.set_options<kDLCUDA>();
  TensorMatcher({32, 1280}).with_dtype<T>().with_device(dev).with_strides({1792, 1}).verify(input);
  TensorMatcher({1280}).with_dtype<T>().with_device(dev).verify(weight);
  TensorMatcher({32, 1280}).with_dtype<fp8_e4m3_t>().with_device(dev).verify(q);
  TensorMatcher({32, 1}).with_dtype<float>().with_device(dev).verify(scales);
  const bool write_y = y.ndim() == 2;
  if (write_y) {
    TensorMatcher({32, 1280}).with_dtype<T>().with_device(dev).verify(y);
  } else {
    TensorMatcher({0}).with_dtype<T>().with_device(dev).verify(y);
  }
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
      (!write_y || reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0));
  LaunchKernel(dim3(16), dim3(64), dev.unwrap())(
      write_y ? q_lora_verify_kernel<T, true> : q_lora_verify_kernel<T, false>,
      static_cast<const T*>(input.data_ptr()),
      static_cast<const T*>(weight.data_ptr()),
      static_cast<T*>(y.data_ptr()),
      static_cast<fp8_e4m3_t*>(q.data_ptr()),
      static_cast<float*>(scales.data_ptr()),
      static_cast<float>(eps));
}

}  // namespace sglang

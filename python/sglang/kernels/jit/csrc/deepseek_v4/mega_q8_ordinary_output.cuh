#include <sgl_kernel/tensor.h>  // TensorMatcher and symbolic tensor metadata
#include <sgl_kernel/type.cuh>  // packed BF16 and FP8 types
#include <sgl_kernel/utils.cuh>  // LaunchKernel
#include <sgl_kernel/utils.h>  // RuntimeCheck
#include <sgl_kernel/warp.cuh>  // warp::reduce_max

#include <cstdint>
#include <tvm/ffi/container/tensor.h>

namespace sglang {
namespace {

constexpr int kContractHeadDim = 512;
constexpr int kContractGroupHeads = 8;
constexpr int kContractGroupDim = kContractGroupHeads * kContractHeadDim;
constexpr int kContractThreads = 256;

// Keep the same PPU E4M3 conversion as ordinary per_token_quant_fp8.
SGL_DEVICE uint16_t ordinary_contract_pack_fp8(float first, float second) {
  uint16_t result;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
      : "=h"(result) : "f"(second), "f"(first));
  return result;
}

__global__ void q8_ordinary_contract_output_kernel(
    const bf16_t* __restrict__ input,
    const int32_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    fp8_e4m3_t* __restrict__ output,
    float* __restrict__ scales,
    int head_count, int group_count) {
  using BF16Pair = packed_t<bf16_t>;
  const int row = blockIdx.x;
  const int group = blockIdx.y;
  const int thread = threadIdx.x;
  const int dim = 2 * thread;
  const bool use_rope = dim >= 448;
  const float* rope = cos_sin_cache + int64_t(positions[row]) * 64;
  float cos = 0.0f;
  float sin = 0.0f;
  if (use_rope) {
    const int pair = (dim - 448) / 2;
    cos = rope[pair];
    sin = rope[32 + pair];
  }

  const bf16_t* group_input = input + int64_t(row) * head_count * kContractHeadDim +
                             group * kContractGroupDim + dim;
  fp32x2_t values[kContractGroupHeads];
  float max_value = 0.0f;
#pragma unroll
  for (int head = 0; head < kContractGroupHeads; ++head) {
    const BF16Pair packed = *reinterpret_cast<const BF16Pair*>(group_input + head * kContractHeadDim);
    auto value = device::cast<fp32x2_t>(packed);
    if (use_rope) {
      const fp32x2_t rotated{fmaf(value.x, cos, value.y * sin),
                            fmaf(-value.x, sin, value.y * cos)};
      value = device::cast<fp32x2_t>(device::cast<BF16Pair>(rotated));
    }
    values[head] = value;
    max_value = fmaxf(max_value, fmaxf(fabsf(value.x), fabsf(value.y)));
  }

  const int lane = thread % 32;
  const int warp = thread / 32;
  __shared__ float warp_max[kContractThreads / 32];
  const float reduced = device::warp::reduce_max<32>(max_value);
  if (lane == 0) warp_max[warp] = reduced;
  __syncthreads();
  if (warp == 0) {
    const float local = lane < kContractThreads / 32 ? warp_max[lane] : 0.0f;
    const float amax = device::warp::reduce_max<32>(local);
    if (lane == 0) {
      const float scale = amax * (1.0f / kFP8E4M3Max);
      scales[int64_t(row) * group_count + group] = scale;
      warp_max[0] = scale;
    }
  }
  __syncthreads();

  const float scale = warp_max[0];
  const float inverse = scale == 0.0f ? 0.0f : 1.0f / scale;
  fp8_e4m3_t* group_output = output + (int64_t(row) * group_count + group) * kContractGroupDim + dim;
#pragma unroll
  for (int head = 0; head < kContractGroupHeads; ++head) {
    const auto value = values[head];
    *reinterpret_cast<uint16_t*>(group_output + head * kContractHeadDim) =
        ordinary_contract_pack_fp8(value.x * inverse, value.y * inverse);
  }
}
}  // namespace

struct Q8OrdinaryContractOutput {
  static void run(tvm::ffi::TensorView input, tvm::ffi::TensorView positions,
                  tvm::ffi::TensorView cos_sin_cache,
                  tvm::ffi::TensorView fp8_output, tvm::ffi::TensorView scales) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto rows = SymbolicSize{"rows"};
    auto heads = SymbolicSize{"heads"};
    auto groups = SymbolicSize{"groups"};
    auto positions_count = SymbolicSize{"positions_count"};
    TensorMatcher({rows, heads, kContractHeadDim}).with_dtype<bf16_t>().with_device(device).verify(input);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(positions);
    TensorMatcher({positions_count, 64}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({rows, groups, kContractGroupDim}).with_dtype<fp8_e4m3_t>().with_device(device).verify(fp8_output);
    TensorMatcher({rows, groups, 1}).with_dtype<float>().with_device(device).verify(scales);
    RuntimeCheck(heads.unwrap() == groups.unwrap() * kContractGroupHeads,
                 "ordinary wo_a requires 8 heads per group");
    if (rows.unwrap() == 0) return;
    host::LaunchKernel(dim3(rows.unwrap(), groups.unwrap()), dim3(kContractThreads), device.unwrap())(
        q8_ordinary_contract_output_kernel,
        static_cast<const bf16_t*>(input.data_ptr()),
        static_cast<const int32_t*>(positions.data_ptr()),
        static_cast<const float*>(cos_sin_cache.data_ptr()),
        static_cast<fp8_e4m3_t*>(fp8_output.data_ptr()),
        static_cast<float*>(scales.data_ptr()),
        static_cast<int>(heads.unwrap()), static_cast<int>(groups.unwrap()));
  }
};

}  // namespace sglang

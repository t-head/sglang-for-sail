#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>  // pack_fp8
#include <sgl_kernel/tensor.h>                    // TensorMatcher, SymbolicSize
#include <sgl_kernel/type.cuh>                    // packed_t, device::cast
#include <sgl_kernel/utils.cuh>                   // LaunchKernel
#include <sgl_kernel/utils.h>                     // RuntimeCheck
#include <sgl_kernel/warp.cuh>                    // warp::reduce_max

#include <cstdint>
#include <tvm/ffi/container/tensor.h>

namespace sglang {

using deepseek_v4::fp8::pack_fp8;

constexpr int kHeadDim = 512;
constexpr int kHeadsPerGroup = 8;
constexpr int kGroupDim = kHeadsPerGroup * kHeadDim;
constexpr int kThreads = 256;
constexpr float kFp8MaxInv = 1.0f / kFP8E4M3Max;

__global__ void mega_q8_query_rope_kernel(
    bf16_t* __restrict__ q,
    const int32_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    int s_q, int h_q) {
  using DType2 = packed_t<bf16_t>;
  const int token = blockIdx.x;
  if (token >= s_q) return;
  const int pos = positions[token];
  const float* rope = cos_sin_cache + (int64_t)pos * 64;
  bf16_t* token_tail = q + (int64_t)token * h_q * kHeadDim + (kHeadDim - 64);
  const int total_pairs = h_q * 32;
  for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
    const int head = p >> 5;
    const int k = p & 31;
    const float c = rope[k];
    const float s = rope[32 + k];
    DType2* base = reinterpret_cast<DType2*>(token_tail + (int64_t)head * kHeadDim);
    const auto [x, y] = device::cast<fp32x2_t>(base[k]);
    base[k] = device::cast<DType2>(fp32x2_t{x * c - y * s, x * s + y * c});
  }
}

struct MegaQ8QueryRoPE {
  static void run(tvm::ffi::TensorView q, tvm::ffi::TensorView positions,
                  tvm::ffi::TensorView cos_sin_cache) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto SSize = SymbolicSize{"s_q"};
    auto HSize = SymbolicSize{"h_q"};
    auto CSize = SymbolicSize{"cos_sin_rows"};
    auto DSize = SymbolicSize{"cos_sin_cols"};
    TensorMatcher({SSize, HSize, 512}).with_dtype<bf16_t>().with_device(device).verify(q);
    TensorMatcher({SSize}).with_dtype<int32_t>().with_device(device).verify(positions);
    TensorMatcher({CSize, DSize}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    RuntimeCheck(DSize.unwrap() == 64, "cos_sin_cache last dim must be 64");
    const auto s_q = SSize.unwrap();
    if (s_q == 0) return;
    const auto grid = dim3(s_q);
    const auto block = dim3(kThreads);
    host::LaunchKernel(grid, block, device.unwrap())(
        mega_q8_query_rope_kernel,
        static_cast<bf16_t*>(q.data_ptr()),
        static_cast<const int32_t*>(positions.data_ptr()),
        static_cast<const float*>(cos_sin_cache.data_ptr()),
        static_cast<int>(s_q),
        static_cast<int>(HSize.unwrap()));
  }
};

// Each thread rotates one channel pair across eight heads. The output packs
// a 32-channel tile per head into the order used by the native Mega wo_a.
__global__ void mega_q8_output_kernel(
    const bf16_t* __restrict__ o,
    const int32_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    fp8_e4m3_t* __restrict__ out_fp8,
    float* __restrict__ out_s,
    int s_q, int h_q, int n_groups) {
  const int token = blockIdx.x;
  const int group = blockIdx.y;
  const int tid = threadIdx.x;
  if (token >= s_q || group >= n_groups) return;

  const int dim = 2 * tid;        // 0..510
  const int tile = tid >> 4;      // 0..15
  const int d_start = 2 * (tid & 15);
  const bool do_rope = (dim >= 448);

  const int pos = positions[token];
  const float* rope = cos_sin_cache + (int64_t)pos * 64;
  // The last two tiles contain the rotated channels.
  float c = 0.0f, s = 0.0f;
  if (do_rope) {
    const int pb = (tile - 14) * 16 + (d_start >> 1);
    c = rope[pb];
    s = rope[32 + pb];
  }

  const bf16_t* base = o + (int64_t)token * h_q * kHeadDim
                         + (int64_t)(group * kHeadsPerGroup) * kHeadDim + dim;

  float vals[2 * kHeadsPerGroup];
#pragma unroll
  for (int h = 0; h < kHeadsPerGroup; ++h) {
    const auto v = device::cast<fp32x2_t>(
        *reinterpret_cast<const packed_t<bf16_t>*>(base + (int64_t)h * kHeadDim));
    if (do_rope) {
      vals[2 * h] = fmaf(v.x, c, v.y * s);
      vals[2 * h + 1] = fmaf(-v.x, s, v.y * c);
    } else {
      vals[2 * h] = v.x;
      vals[2 * h + 1] = v.y;
    }
  }

  float local_absmax = 0.0f;
#pragma unroll
  for (int i = 0; i < 2 * kHeadsPerGroup; ++i) {
    local_absmax = fmaxf(local_absmax, fabsf(vals[i]));
  }

  local_absmax = device::warp::reduce_max<32>(local_absmax);

  __shared__ float smem[kThreads / 32];
  const int lane = tid % 32;
  const int warp = tid / 32;
  if (lane == 0) smem[warp] = local_absmax;
  __syncthreads();

  if (warp == 0) {
    float v = lane < kThreads / 32 ? smem[lane] : 0.0f;
    v = device::warp::reduce_max<32>(v);
    if (lane == 0) {
      const float scale = fmaxf(v * kFp8MaxInv, 1e-10f);
      out_s[(int64_t)token * n_groups + group] = scale;
      smem[0] = scale;
    }
  }
  __syncthreads();

  const float inv_scale = 1.0f / smem[0];
  fp8_e4m3_t* dst = out_fp8 + (int64_t)token * n_groups * kGroupDim
                      + (int64_t)group * kGroupDim + tile * 256 + d_start;
#pragma unroll
  for (int h = 0; h < kHeadsPerGroup; ++h) {
    *reinterpret_cast<fp8x2_e4m3_t*>(dst + h * 32) =
        pack_fp8(vals[2 * h] * inv_scale, vals[2 * h + 1] * inv_scale);
  }
}

struct MegaQ8Output {
  static void run(tvm::ffi::TensorView o, tvm::ffi::TensorView positions,
                  tvm::ffi::TensorView cos_sin_cache,
                  tvm::ffi::TensorView out_fp8, tvm::ffi::TensorView out_s) {
    using namespace host;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    auto SSize = SymbolicSize{"s_q"};
    auto HSize = SymbolicSize{"h_q"};
    auto GSize = SymbolicSize{"n_groups"};
    auto CSize = SymbolicSize{"cos_sin_rows"};
    auto DSize = SymbolicSize{"cos_sin_cols"};
    TensorMatcher({SSize, HSize, 512}).with_dtype<bf16_t>().with_device(device).verify(o);
    TensorMatcher({SSize}).with_dtype<int32_t>().with_device(device).verify(positions);
    TensorMatcher({CSize, DSize}).with_dtype<float>().with_device(device).verify(cos_sin_cache);
    TensorMatcher({SSize, GSize, kGroupDim}).with_dtype<fp8_e4m3_t>().with_device(device).verify(out_fp8);
    TensorMatcher({SSize, GSize, 1}).with_dtype<float>().with_device(device).verify(out_s);
    const auto s_q = SSize.unwrap();
    const auto h_q = HSize.unwrap();
    const auto n_groups = GSize.unwrap();
    RuntimeCheck(h_q == n_groups * kHeadsPerGroup, "h_q must equal n_groups * 8");
    RuntimeCheck(DSize.unwrap() == 64, "cos_sin_cache last dim must be 64");
    if (s_q == 0) return;
    const auto grid = dim3(s_q, n_groups);
    const auto block = dim3(kThreads);
    host::LaunchKernel(grid, block, device.unwrap())(
        mega_q8_output_kernel,
        static_cast<const bf16_t*>(o.data_ptr()),
        static_cast<const int32_t*>(positions.data_ptr()),
        static_cast<const float*>(cos_sin_cache.data_ptr()),
        static_cast<fp8_e4m3_t*>(out_fp8.data_ptr()),
        static_cast<float*>(out_s.data_ptr()),
        static_cast<int>(s_q),
        static_cast<int>(h_q),
        static_cast<int>(n_groups));
  }
};

} // namespace sglang

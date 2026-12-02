#pragma once
#include "hc_combine.cuh"

namespace sglang {
namespace hc_combine_verify_detail {

constexpr int64_t kRows = 4;
constexpr int64_t kBranches = 4;
constexpr int64_t kHiddenSize = 2560;
constexpr int64_t kRowSize = kBranches * kHiddenSize;
constexpr uint32_t kBlocks = kRows * kBranches;
constexpr uint32_t kSplit = hc_combine_split_detail::kSplit;
constexpr uint32_t kGateThreads = hc_combine_split_detail::kRefThreads;
constexpr uint32_t kApplyThreads = hc_combine_split_detail::kApplyThreads;

struct GateInputs {
  const bf16_t* normalized_residual;
  const bf16_t* inject_weight;
};

struct ApplyNormParams {
  const bf16_t* block_output;
  const bf16_t* residual;
  const bf16_t* norm_weight;
  bf16_t* combined;
  bf16_t* normalized;
  float eps;
};

SGL_DEVICE float gate_partial(GateInputs inputs, uint32_t row, uint32_t branch) {
  using namespace device;
  using Storage = AlignedVector<packed_t<bf16_t>, 4>;
  constexpr uint32_t kVecLen = hc_combine_split_detail::kVecLen;
  constexpr uint32_t kVecsPerThread = kRowSize / (kVecLen * kGateThreads);
  static_assert(kGateThreads == kSplit * kWarpThreads);
  static_assert(kVecsPerThread * kVecLen * kGateThreads == kRowSize);

  const auto* n_ptr = inputs.normalized_residual + row * kRowSize;
  const auto* w_ptr = inputs.inject_weight + branch * kRowSize;
  // Warp s now occupies the old split-s CTA's range [32s, 32s + 32).
  const auto ref_tid = threadIdx.x;
  Storage input[kVecsPerThread];
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    input[j].load(n_ptr, ref_tid + j * kGateThreads);
  }

  float sum = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kVecsPerThread; ++j) {
    Storage weight;
    weight.load(w_ptr, ref_tid + j * kGateThreads);
#pragma unroll
    for (uint32_t i = 0; i < kVecLen / 2; ++i) {
      const auto [nx, ny] = cast<fp32x2_t>(input[j][i]);
      const auto [wx, wy] = cast<fp32x2_t>(weight[i]);
      sum += nx * wx + ny * wy;
    }
  }
  return warp::reduce_sum(sum);
}

template <uint32_t kStride>
SGL_DEVICE float gate_from_partials(const float* partials) {
  using namespace device;
  float total = 0.0f;
#pragma unroll
  for (uint32_t split = 0; split < kSplit; ++split) {
    total += partials[split * kStride];
  }
  return 2.0f / (1.0f + math::exp(-total / kBranches));
}

template <uint32_t kBlockThreads>
SGL_DEVICE void apply_norm_branch(
    const ApplyNormParams& params, uint32_t row, uint32_t branch, float gate, float* norm_sums) {
  using namespace device;
  using Float2 = packed_t<bf16_t>;
  using Storage = AlignedVector<Float2, 4>;
  constexpr uint32_t kNumLoads = 2;
  constexpr uint32_t kNumWarps = kApplyThreads / kWarpThreads;
  static_assert(kApplyThreads * kNumLoads * 8 == kHiddenSize);
  static_assert(kBlockThreads >= kApplyThreads);

  const uint32_t tid = threadIdx.x;
  const uint32_t warp = tid / kWarpThreads;
  const bool computes_norm = kBlockThreads == kApplyThreads || tid < kApplyThreads;
  const auto offset = (row * kBranches + branch) * kHiddenSize;
  const auto mem = tile::Memory<Storage>::cta(kApplyThreads);
  Storage combined[kNumLoads];
  if (computes_norm) {
    const auto* residual = params.residual + offset;
    const auto* block_output = params.block_output + row * kHiddenSize;
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      const auto residual_vec = mem.load(residual, j);
      const auto block_vec = mem.load(block_output, j);
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const auto [rx, ry] = cast<fp32x2_t>(residual_vec[i]);
        const auto [yx, yy] = cast<fp32x2_t>(block_vec[i]);
        // Round at the stock Apply boundary before computing RMSNorm.
        combined[j][i] = cast<Float2>(fp32x2_t{rx + gate * yx, ry + gate * yy});
      }
      mem.store(params.combined + offset, combined[j], j);
    }

    float sum = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined[j][i]);
        sum += x * x + y * y;
      }
    }
    norm_sums[warp] = warp::reduce_sum(sum);
  }
  // In the 256-thread fused kernel the last three warps wait here too.
  __syncthreads();
  if (warp == 0) {
    const auto local_sum = tid < kNumWarps ? norm_sums[tid] : 0.0f;
    const auto sum = warp::reduce_sum(local_sum);
    norm_sums[tid] = math::rsqrt(sum / kHiddenSize + params.eps);
  }
  __syncthreads();

  if (computes_norm) {
    const auto inv_rms = norm_sums[warp];
    const auto* weight = params.norm_weight + branch * kHiddenSize;
#pragma unroll
    for (uint32_t j = 0; j < kNumLoads; ++j) {
      const auto weight_vec = mem.load(weight, j);
      Storage normalized;
#pragma unroll
      for (uint32_t i = 0; i < 4; ++i) {
        const auto [x, y] = cast<fp32x2_t>(combined[j][i]);
        const auto [wx, wy] = cast<fp32x2_t>(weight_vec[i]);
        normalized[i] = cast<Float2>(fp32x2_t{x * inv_rms * (1.0f + wx), y * inv_rms * (1.0f + wy)});
      }
      mem.store(params.normalized + offset, normalized, j);
    }
  }
}

}  // namespace hc_combine_verify_detail

__global__ __launch_bounds__(hc_combine_verify_detail::kGateThreads) void hc_combine_verify_gate16_kernel(
    const hc_combine_verify_detail::GateInputs __grid_constant__ inputs, float* partials) {
  using namespace device;
  using namespace hc_combine_verify_detail;
  const uint32_t row = blockIdx.x / kBranches;
  const uint32_t branch = blockIdx.x % kBranches;
  const auto partial = gate_partial(inputs, row, branch);
  if (threadIdx.x % kWarpThreads == 0) {
    const auto split = threadIdx.x / kWarpThreads;
    partials[(row * kSplit + split) * kBranches + branch] = partial;
  }
}

__global__ __launch_bounds__(hc_combine_verify_detail::kApplyThreads) void hc_combine_verify_apply_norm_kernel(
    const hc_combine_verify_detail::ApplyNormParams __grid_constant__ params, const float* partials) {
  using namespace device;
  using namespace hc_combine_verify_detail;
  const uint32_t row = blockIdx.x / kBranches;
  const uint32_t branch = blockIdx.x % kBranches;
  __shared__ float norm_sums[kWarpThreads];
  const auto gate = gate_from_partials<kBranches>(partials + row * kSplit * kBranches + branch);
  apply_norm_branch<kApplyThreads>(params, row, branch, gate, norm_sums);
}

__global__ __launch_bounds__(hc_combine_verify_detail::kGateThreads) void hc_combine_verify_fused_kernel(
    const hc_combine_verify_detail::GateInputs __grid_constant__ inputs,
    const hc_combine_verify_detail::ApplyNormParams __grid_constant__ params) {
  using namespace device;
  using namespace hc_combine_verify_detail;
  const uint32_t row = blockIdx.x / kBranches;
  const uint32_t branch = blockIdx.x % kBranches;
  __shared__ float partials[kSplit];
  __shared__ float norm_sums[kWarpThreads];

  const auto partial = gate_partial(inputs, row, branch);
  if (threadIdx.x % kWarpThreads == 0) {
    partials[threadIdx.x / kWarpThreads] = partial;
  }
  __syncthreads();

  const auto gate = threadIdx.x < kApplyThreads ? gate_from_partials<1>(partials) : 0.0f;
  apply_norm_branch<kGateThreads>(params, row, branch, gate, norm_sums);
}

struct HcCombineVerify {
 private:
  using TensorView = tvm::ffi::TensorView;

  static auto check_gate(TensorView normed, TensorView inject_weight, host::SymbolicDevice& device)
      -> hc_combine_verify_detail::GateInputs {
    using namespace host;
    using namespace hc_combine_verify_detail;
    TensorMatcher({kRows, kRowSize}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(normed);
    TensorMatcher({kBranches, kRowSize})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(inject_weight);
    return {static_cast<const bf16_t*>(normed.data_ptr()), static_cast<const bf16_t*>(inject_weight.data_ptr())};
  }

  static void check_partials(TensorView partials, host::SymbolicDevice& device) {
    using namespace host;
    using namespace hc_combine_verify_detail;
    TensorMatcher({kRows, kSplit, kBranches}).with_dtype<fp32_t>().with_device(device).verify(partials);
  }

  static auto check_apply_norm(
      TensorView block_output,
      TensorView residual,
      TensorView norm_weight,
      TensorView combined,
      TensorView normalized,
      float eps,
      host::SymbolicDevice& device) -> hc_combine_verify_detail::ApplyNormParams {
    using namespace host;
    using namespace hc_combine_verify_detail;
    TensorMatcher({kRows, kHiddenSize})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(block_output);
    TensorMatcher({kRows, kRowSize})
        .with_dtype<bf16_t>()
        .with_device(device)
        .ensure_alignment(16)
        .verify(residual)
        .verify(combined)
        .verify(normalized);
    TensorMatcher({kRowSize}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(norm_weight);
    return {
        .block_output = static_cast<const bf16_t*>(block_output.data_ptr()),
        .residual = static_cast<const bf16_t*>(residual.data_ptr()),
        .norm_weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .combined = static_cast<bf16_t*>(combined.data_ptr()),
        .normalized = static_cast<bf16_t*>(normalized.data_ptr()),
        .eps = eps,
    };
  }

 public:
  static void gate128(TensorView normed, TensorView inject_weight, TensorView partials) {
    using namespace host;
    using namespace hc_combine_verify_detail;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const auto inputs = check_gate(normed, inject_weight, device);
    check_partials(partials, device);
    const HcCombineSplitParams params{
        .block_output = nullptr,
        .residual = nullptr,
        .normed_residual = inputs.normalized_residual,
        .inject_weight = inputs.inject_weight,
        .output = nullptr,
        .partials = static_cast<float*>(partials.data_ptr()),
    };
    LaunchKernel(dim3(kRows, kSplit * kBranches, 1), hc_combine_split_detail::kGateThreads, device.unwrap())(
        hc_combine_gate_kernel<kBranches, kHiddenSize, false, bf16_t>, params);
  }

  static void gate16(TensorView normed, TensorView inject_weight, TensorView partials) {
    using namespace host;
    using namespace hc_combine_verify_detail;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const auto inputs = check_gate(normed, inject_weight, device);
    check_partials(partials, device);
    LaunchKernel(kBlocks, kGateThreads, device.unwrap())(
        hc_combine_verify_gate16_kernel, inputs, static_cast<float*>(partials.data_ptr()));
  }

  static void apply_norm(
      TensorView block_output,
      TensorView residual,
      TensorView partials,
      TensorView norm_weight,
      TensorView combined,
      TensorView normalized,
      float eps) {
    using namespace host;
    using namespace hc_combine_verify_detail;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const auto params = check_apply_norm(block_output, residual, norm_weight, combined, normalized, eps, device);
    check_partials(partials, device);
    LaunchKernel(kBlocks, kApplyThreads, device.unwrap())(
        hc_combine_verify_apply_norm_kernel, params, static_cast<const float*>(partials.data_ptr()));
  }

  static void fused(
      TensorView block_output,
      TensorView residual,
      TensorView normed,
      TensorView inject_weight,
      TensorView norm_weight,
      TensorView combined,
      TensorView normalized,
      float eps) {
    using namespace host;
    using namespace hc_combine_verify_detail;
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    const auto inputs = check_gate(normed, inject_weight, device);
    const auto params = check_apply_norm(block_output, residual, norm_weight, combined, normalized, eps, device);
    LaunchKernel(kBlocks, kGateThreads, device.unwrap())(hc_combine_verify_fused_kernel, inputs, params);
  }
};

}  // namespace sglang

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/utils.h>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>

#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

template <typename Id, typename Bound>
__global__ void prepare_megamoe_routes_kernel(
    const Id* __restrict__ ids,
    const fp32_t* __restrict__ weights,
    const Bound* __restrict__ bound,
    fp32_t scale,
    int64_t* __restrict__ ids_out,
    fp32_t* __restrict__ weights_out,
    int64_t total,
    int64_t top_k) {
  const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= total) return;

  const bool padded = bound != nullptr && index / top_k >= static_cast<int64_t>(bound[0]);
  ids_out[index] = padded ? int64_t{-1} : static_cast<int64_t>(ids[index]);
  // Padding and invalid IDs do not zero weights in the existing CUDA path.
  weights_out[index] = weights[index] * scale;
}

template <typename Id, typename Bound>
void prepare_megamoe_routes(
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView weights,
    tvm::ffi::Optional<tvm::ffi::TensorView> bound,
    fp32_t scale,
    tvm::ffi::TensorView ids_out,
    tvm::ffi::TensorView weights_out) {
  static_assert(std::is_same_v<Id, int32_t> || std::is_same_v<Id, int64_t>);
  static_assert(std::is_same_v<Bound, int32_t> || std::is_same_v<Bound, int64_t>);
  using namespace host;

  auto N = SymbolicSize{"num_tokens"};
  auto K = SymbolicSize{"top_k"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({N, K}).with_dtype<Id>().with_device(device).verify(ids);
  TensorMatcher({N, K})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(weights)
      .verify(weights_out);
  TensorMatcher({N, K}).with_dtype<int64_t>().with_device(device).verify(ids_out);

  const Bound* bound_ptr = nullptr;
  if (bound.has_value()) {
    const auto tensor = bound.value();
    if (tensor.ndim() == 0) {
      TensorMatcher({}).with_dtype<Bound>().with_device(device).verify(tensor);
    } else {
      TensorMatcher({1}).with_dtype<Bound>().with_device(device).verify(tensor);
    }
    bound_ptr = static_cast<const Bound*>(tensor.data_ptr());
  }

  const int64_t total = ids.numel();
  if (total == 0) return;

  constexpr uint32_t kThreads = 256;
  const int64_t grid = div_ceil(total, static_cast<int64_t>(kThreads));
  CHECK_HOST(grid <= std::numeric_limits<int32_t>::max()) << "Too many routing elements for a CUDA grid";
  LaunchKernel(static_cast<uint32_t>(grid), kThreads, device.unwrap())(
      prepare_megamoe_routes_kernel<Id, Bound>,
      static_cast<const Id*>(ids.data_ptr()),
      static_cast<const fp32_t*>(weights.data_ptr()),
      bound_ptr,
      scale,
      static_cast<int64_t*>(ids_out.data_ptr()),
      static_cast<fp32_t*>(weights_out.data_ptr()),
      total,
      K.unwrap());
}

}  // namespace sglang

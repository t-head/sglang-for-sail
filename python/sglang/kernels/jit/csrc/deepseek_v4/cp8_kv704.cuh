// Included after deepseek_v4/main_norm_rope.cuh in this JIT module only.
namespace sglang {

using CP8Row704 = deepseek_v4::PagedKV<deepseek_v4::KVLayout::V41_NEW, 8>;
static_assert(CP8Row704::kDataStride == 528 && CP8Row704::kPageBytes == 256 * 528);
static_assert(CP8Row704::scale_offset(0) == 512 && CP8Row704::scale_offset(1) == 1040);
static_assert(device::kWarpThreads == 32 && kFusedKV41MinTokens == 2048);

__global__ __launch_bounds__(128) void cp8_kv704_scatter(
    const uint4* __restrict__ gathered,
    const int32_t* __restrict__ slots,
    uint4* __restrict__ output,
    const uint32_t count,
    const int64_t capacity) {
  // One warp copies 32 x 16 bytes of E4M3 and one 16-byte UE8M0 vector.
  const uint32_t row = blockIdx.x * 4 + threadIdx.x / 32;
  if (row >= count) return;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t src = (row % 8) * (count / 8) + row / 8;
  const auto slot = slots[row];
  if (slot < 0 || slot >= capacity) return;
  const int64_t dst = static_cast<int64_t>(slot) * 33;
  const uint4 data = gathered[src * 33 + lane];
  if (lane == 0) output[dst + 32] = gathered[src * 33 + 32];
  output[dst + lane] = data;
}

inline void cp8_kv704_scatter_forward(
    const tvm::ffi::TensorView gathered, const tvm::ffi::TensorView slots, const tvm::ffi::TensorView output) {
  using namespace host;
  auto device_ = SymbolicDevice{};
  device_.set_options<kDLCUDA>();
  auto rows = SymbolicSize{"cp8_rows"};
  auto pages = SymbolicSize{"cp8_pages"};
  TensorMatcher({rows, 528}).with_strides({528, 1}).with_dtype<uint8_t>().with_device(device_).verify(gathered);
  TensorMatcher({rows}).with_strides({1}).with_dtype<int32_t>().with_device(device_).verify(slots);
  TensorMatcher({pages, 256 * 528})
      .with_strides({256 * 528, 1})
      .with_dtype<uint8_t>()
      .with_device(device_)
      .verify(output);
  const int64_t count = rows.unwrap();
  RuntimeCheck(count == 4000 || count == 16000 || count == 19968 || count == 4096);
  RuntimeCheck(
      (reinterpret_cast<uintptr_t>(gathered.data_ptr()) | reinterpret_cast<uintptr_t>(output.data_ptr())) % 16 == 0);
  LaunchKernel(div_ceil(static_cast<uint32_t>(count), 4u), 128, device_.unwrap())(
      cp8_kv704_scatter,
      static_cast<const uint4*>(gathered.data_ptr()),
      static_cast<const int32_t*>(slots.data_ptr()),
      static_cast<uint4*>(output.data_ptr()),
      static_cast<uint32_t>(count),
      static_cast<int64_t>(pages.unwrap()) * 256);
}

}  // namespace sglang

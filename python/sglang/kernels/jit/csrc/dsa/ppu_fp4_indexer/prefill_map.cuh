#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>

#include <cassert>
#include <cstdint>

namespace sglang {
namespace {

constexpr int kTopK = 2048;
constexpr int kThreads = 256;
constexpr int kItemsPerThread = 4;
constexpr int kTilesPerRow = kTopK / (kThreads * kItemsPerThread);

__global__ void ppu_prefill_topk_map(
    const int32_t* __restrict__ raw, const int32_t* __restrict__ owners,
    const int32_t* __restrict__ pages, int32_t* __restrict__ output,
    int64_t page_stride, int64_t page_count, int64_t page_width) {
  const auto row = static_cast<int64_t>(blockIdx.x) / kTilesPerRow;
  const auto tile = blockIdx.x % kTilesPerRow;
  const int32_t owner = owners[row];
  const auto* request_pages =
      owner >= 0 && owner < page_count ? pages + owner * page_stride : nullptr;
  const auto offset = row * kTopK + tile * kThreads * kItemsPerThread;
#pragma unroll
  for (int item = 0; item < kItemsPerThread; ++item) {
    const auto index = offset + item * kThreads + threadIdx.x;
    const auto logical = raw[index];
    output[index] = !request_pages || logical < 0 || logical >= page_width
                        ? -1
                        : request_pages[logical];
  }
}

}  // namespace

struct PPUPrefillTopKMap {
  static void run(const tvm::ffi::TensorView raw, const tvm::ffi::TensorView owners,
                  const tvm::ffi::TensorView pages, const tvm::ffi::TensorView output) {
    using namespace host;
    auto rows = SymbolicSize{"rows"};
    auto page_count = SymbolicSize{"page_count"};
    auto page_width = SymbolicSize{"page_width"};
    auto page_stride = SymbolicSize{"page_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(raw);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(owners);
    TensorMatcher({page_count, page_width})
        .with_strides({page_stride, 1}).with_dtype<int32_t>().with_device(device).verify(pages);
    TensorMatcher({rows, kTopK}).with_dtype<int32_t>().with_device(device).verify(output);
    RuntimeCheck(page_count.unwrap() > 0 && page_width.unwrap() > 0, "Empty page table");
    if (rows.unwrap() == 0) {
      return;
    }
    const auto blocks = static_cast<uint32_t>(rows.unwrap() * kTilesPerRow);
    LaunchKernel(blocks, kThreads, device.unwrap())(ppu_prefill_topk_map,
        static_cast<const int32_t*>(raw.data_ptr()),
        static_cast<const int32_t*>(owners.data_ptr()),
        static_cast<const int32_t*>(pages.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        page_stride.unwrap(), page_count.unwrap(), page_width.unwrap());
  }
};

}  // namespace sglang

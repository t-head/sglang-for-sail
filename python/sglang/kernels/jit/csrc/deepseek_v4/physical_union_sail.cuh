#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::physical_union {
constexpr int kThreads = 512;
constexpr int kHashSlots = 16384;
constexpr int kInputSlots = 8192;
constexpr int kWarpCounts = kHashSlots / 32;
constexpr size_t kSharedBytes = (kHashSlots + kWarpCounts + 4) * sizeof(int32_t);

// One CTA per four query rows. At most half the hash slots can be occupied,
// including when every query owns a completely independent set of pages.
__global__ __launch_bounds__(kThreads) void build(
    const int* blocks,
    int64_t stride,
    const int* lengths,
    int pool_blocks,
    int* physical,
    int* inverse,
    int* group_lengths) {
  const int group = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  extern __shared__ int keys[];
  int* prefix = keys + kHashSlots;
  int* counts = prefix + kWarpCounts;
  if (tid < 4) counts[tid] = (max(0, min(16384, lengths[group * 4 + tid])) + 7) / 8;
  for (int slot = tid; slot < kHashSlots; slot += kThreads)
    keys[slot] = -1;
  __syncthreads();

  int slots[kInputSlots / kThreads];
#pragma unroll
  for (int tile = 0; tile < kInputSlots / kThreads; ++tile) {
    const int index = tile * kThreads + tid, row = index / 2048, col = index % 2048;
    int slot = -1;
    if (col < counts[row]) {
      const unsigned key = blocks[(group * 4 + row) * stride + col];
      if (key < static_cast<unsigned>(pool_blocks)) {
        unsigned pos = key % kHashSlots;
        for (;;) {
          const int old = atomicCAS(keys + pos, -1, static_cast<int>(key));
          if (old == -1 || old == static_cast<int>(key)) {
            slot = pos;
            break;
          }
          pos = (pos + 1) % kHashSlots;
        }
      }
    }
    slots[tile] = slot;
  }
  __syncthreads();
  for (int index = tid; index < kHashSlots; index += kThreads) {
    const unsigned present = __ballot_sync(0xffffffffu, keys[index] >= 0);
    if (!lane) prefix[index / 32] = __popc(present);
  }
  __syncthreads();
  if (!warp) {
    int carry = 0;
    for (int start = 0; start < kWarpCounts; start += 32) {
      const int i = start + lane, own = prefix[i];
      int sum = own;
#pragma unroll
      for (int delta = 1; delta < 32; delta *= 2) {
        const int x = __shfl_up_sync(0xffffffffu, sum, delta);
        if (lane >= delta) sum += x;
      }
      prefix[i] = carry + sum - own;
      carry += __shfl_sync(0xffffffffu, sum, 31);
    }
    if (lane < 4) group_lengths[group * 4 + lane] = carry * 8;
  }
  __syncthreads();
  for (int i = tid; i < kHashSlots; i += kThreads) {
    const int key = keys[i];
    const unsigned present = __ballot_sync(0xffffffffu, key >= 0);
    if (key >= 0) {
      const int offset = prefix[i / 32] + __popc(present & ((1u << lane) - 1));
      physical[group * kInputSlots + offset] = key;
      keys[i] = offset;
    }
  }
  __syncthreads();
#pragma unroll
  for (int tile = 0; tile < kInputSlots / kThreads; ++tile) {
    const int slot = slots[tile];
    inverse[group * kInputSlots + tile * kThreads + tid] = slot < 0 ? -1 : keys[slot];
  }
}
}  // namespace sglang::physical_union

namespace sglang {
struct PhysicalBlockUnion {
  using Tensor = tvm::ffi::TensorView;
  static void
  run(Tensor blocks, Tensor lengths, int64_t pool_blocks, Tensor physical, Tensor inverse, Tensor group_lengths) {
    using namespace host;
    using namespace physical_union;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({1024, 2048}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(blocks);
    TensorMatcher({1024}).with_dtype<int32_t>().with_device(dev).verify(lengths);
    TensorMatcher({256, 8192}).with_dtype<int32_t>().with_device(dev).verify(physical);
    TensorMatcher({1024, 2048}).with_dtype<int32_t>().with_device(dev).verify(inverse);
    TensorMatcher({1024, 1}).with_dtype<int32_t>().with_device(dev).verify(group_lengths);
    CHECK_HOST(pool_blocks > 0 && pool_blocks <= INT32_MAX);
    host::runtime::set_max_dynamic_smem_per_device<build>(dev.unwrap(), kSharedBytes);
    LaunchKernel(256, kThreads, dev.unwrap(), kSharedBytes)(
        build,
        static_cast<const int*>(blocks.data_ptr()),
        blocks.stride(0),
        static_cast<const int*>(lengths.data_ptr()),
        static_cast<int>(pool_blocks),
        static_cast<int*>(physical.data_ptr()),
        static_cast<int*>(inverse.data_ptr()),
        static_cast<int*>(group_lengths.data_ptr()));
  }
};
}  // namespace sglang

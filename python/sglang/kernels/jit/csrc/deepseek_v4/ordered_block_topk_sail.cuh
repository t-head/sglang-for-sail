#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <cstdint>

namespace sglang::ordered_block_topk {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kSelect = 2047;
constexpr int kCapacity = 18432;
constexpr int kWindow = 16;
constexpr int kWaves = kCapacity / (8 * kThreads);
constexpr int kGroups = kWaves * kWarps;

__device__ inline unsigned numeric_key(uint16_t value) {
  if ((value & 0x7fff) > 0x7f80) value = 0xff80;
  if ((value & 0x7fff) == 0) value = 0;
  return value & 0x8000u ? uint16_t(~value) : value ^ 0x8000u;
}

__device__ inline unsigned inclusive_scan(unsigned count) {
  const int lane = threadIdx.x % 32;
#pragma unroll
  for (int delta = 1; delta < 32; delta *= 2) {
    const unsigned left = __shfl_up_sync(0xffffffffu, count, delta);
    if (lane >= delta) count += left;
  }
  return count;
}

__device__ inline uint4 load_eight(const uint16_t* row, int first, int length) {
  if (first + 8 <= length) return *reinterpret_cast<const uint4*>(row + first);
  uint4 words{};
  if (first < length) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (first + j < length) reinterpret_cast<uint16_t*>(&words)[j] = row[first + j];
    }
  }
  return words;
}

__global__ __launch_bounds__(kThreads) void select(
    const uint16_t* scores, int64_t pitch, const int* lengths, const int* low, int* output, int64_t output_stride) {
  const int row = blockIdx.x, tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int length = lengths[row], window = low[row];
  scores += int64_t(row) * pitch;
  output += int64_t(row) * output_stride;
  if (length <= kSelect) {
    for (int i = tid; i < kSelect; i += kThreads)
      output[i] = i < length ? i : -1;
    return;
  }

  __shared__ unsigned bins[256], groups[kGroups], remaining, above;
  __shared__ int pivot;
  if (tid < kWindow) bins[tid] = 0;
  __syncthreads();
  unsigned higher = 0;
#pragma unroll
  for (int wave = 0; wave < kWaves; ++wave) {
    const int first = (wave * kThreads + tid) * 8;
    const auto words = load_eight(scores, first, length);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int digit = int(numeric_key(reinterpret_cast<const uint16_t*>(&words)[i])) - window;
      if (first + i < length) {
        if (unsigned(digit) < kWindow)
          atomicAdd(&bins[digit], 1u);
        else
          higher += digit >= kWindow;
      }
    }
  }
  higher = inclusive_scan(higher);
  if (lane == 31) groups[warp] = higher;
  __syncthreads();
  if (tid == 0) {
    above = 0;
    for (int w = 0; w < kWarps; ++w)
      above += groups[w];
    pivot = -1;
    for (int j = kWindow - 1; j >= 0; --j) {
      if (above < kSelect && above + bins[j] >= kSelect) {
        pivot = window + j;
        break;
      }
      above += bins[j];
    }
  }
  __syncthreads();
  // Every warp must snapshot the decision before thread 0 can reset the shared pivot.
  const bool need_retry = pivot < 0;
  __syncthreads();
  if (need_retry) {
    // The estimate missed the boundary. Two exact BF16 radix digits cover the entire row.
    if (tid == 0) {
      pivot = 0;
      above = 0;
      remaining = kSelect;
    }
    __syncthreads();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      bins[tid] = 0;
      __syncthreads();
      for (int i = tid; i < length; i += kThreads) {
        const unsigned key = numeric_key(scores[i]);
        if (!pass || (key >> 8) == unsigned(pivot)) atomicAdd(&bins[pass ? key & 255u : key >> 8], 1u);
      }
      __syncthreads();
      if (tid == 0) {
        unsigned count = 0;
        for (int j = 255; j >= 0; --j) {
          if (count + bins[j] >= remaining) {
            pivot = (pivot << 8) | j;
            above += count;
            remaining -= count;
            break;
          }
          count += bins[j];
        }
      }
      __syncthreads();
    }
  }

  // Each 16-bit half counts at most kCapacity entries. A prefix over logical
  // positions writes already-sorted block IDs and breaks boundary ties by position.
  const unsigned cutoff = unsigned(pivot), needed_ties = kSelect - above;
  unsigned greater[kWaves], equal[kWaves], lane_prefix[kWaves];
#pragma unroll
  for (int wave = 0; wave < kWaves; ++wave) {
    const int first = (wave * kThreads + tid) * 8;
    const auto words = load_eight(scores, first, length);
    unsigned g = 0, e = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const unsigned key = numeric_key(reinterpret_cast<const uint16_t*>(&words)[i]);
      if (first + i < length) {
        g |= unsigned(key > cutoff) << i;
        e |= unsigned(key == cutoff) << i;
      }
    }
    greater[wave] = g;
    equal[wave] = e;
    const unsigned own = (__popc(g) << 16) | __popc(e);
    const unsigned sum = inclusive_scan(own);
    lane_prefix[wave] = sum - own;
    if (lane == 31) groups[wave * kWarps + warp] = sum;
  }
  __syncthreads();
  if (warp == 0) {
    unsigned carry = 0;
#pragma unroll
    for (int first = 0; first < kGroups; first += 32) {
      const int i = first + lane;
      const unsigned own = i < kGroups ? groups[i] : 0;
      const unsigned sum = inclusive_scan(own);
      if (i < kGroups) groups[i] = carry + sum - own;
      carry += __shfl_sync(0xffffffffu, sum, 31);
    }
  }
  __syncthreads();
#pragma unroll
  for (int wave = 0; wave < kWaves; ++wave) {
    const unsigned prefix = groups[wave * kWarps + warp] + lane_prefix[wave];
    unsigned g = prefix >> 16, e = prefix & 65535u;
    unsigned selected = greater[wave] | equal[wave];
    while (selected) {
      const int bit = __ffs(selected) - 1;
      const bool larger = (greater[wave] >> bit) & 1u;
      if (larger || e < needed_ties) {
        output[g + min(e, needed_ties)] = (wave * kThreads + tid) * 8 + bit;
      }
      g += larger;
      e += !larger;
      selected &= selected - 1;
    }
  }
}
}  // namespace sglang::ordered_block_topk

namespace sglang {
struct OrderedBlockTopK {
  using Tensor = tvm::ffi::TensorView;
  static void run(Tensor scores, Tensor lengths, Tensor low, Tensor output) {
    using namespace host;
    using namespace ordered_block_topk;
    auto rows = SymbolicSize{"rows"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({rows, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(dev).verify(scores);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(dev).verify(lengths);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(dev).verify(low);
    TensorMatcher({rows, kSelect}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(output);
    CHECK_HOST(scores.size(1) <= kCapacity && scores.stride(0) % 8 == 0);
    CHECK_HOST(reinterpret_cast<uintptr_t>(scores.data_ptr()) % 16 == 0);
    LaunchKernel(scores.size(0), kThreads, dev.unwrap())(
        ordered_block_topk::select,
        static_cast<const uint16_t*>(scores.data_ptr()),
        scores.stride(0),
        static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<const int32_t*>(low.data_ptr()),
        static_cast<int32_t*>(output.data_ptr()),
        output.stride(0));
  }
};
}  // namespace sglang

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <bit>
#include <cstdint>

namespace sglang::sampled_topk {

constexpr int kThreads = 128;
constexpr int kVectors = 4;
constexpr int kTile = kThreads * kVectors * 8;
constexpr int kCapacity = 4096;
constexpr int kTopK = 512;

struct PagedRows {
  const uint16_t* scores;
  const int32_t* lengths;
  const int32_t* pages;
  int32_t* counts;
  int64_t score_stride;
  int64_t page_stride;
  int32_t page_bits;
  const int32_t* inverse = nullptr;

  __device__ int32_t slot(int row, int pos) const {
    const auto page = static_cast<uint32_t>(pages[row * page_stride + (pos >> page_bits)]);
    return (page << page_bits) | (pos & ((1u << page_bits) - 1));
  }
};

/// One bit per BF16 element. Ordered packed comparisons exclude NaNs and treat signed zeros equally.
__device__ inline unsigned pair_bits(unsigned mask) {
  return (mask & 1u) | ((mask >> 15) & 2u);
}

template <bool FullTile, bool Indirect>
__device__ inline void compare_tile(
    const uint16_t* scores,
    const int32_t* inverse,
    int begin,
    int length,
    __nv_bfloat162 cutoff,
    unsigned& greater,
    unsigned& equal,
    uint4 (&cache)[kVectors]) {
#pragma unroll
  for (int v = 0; v < kVectors; ++v) {
    const int first = begin + (v * kThreads + threadIdx.x) * 8;
    if (FullTile || first < length) {
      uint4 data{};
      if constexpr (Indirect) {
        const int block = inverse[first / 8];
        // The union contains whole eight-token blocks, including a partial last block.
        data = block >= 0 ? *reinterpret_cast<const uint4*>(scores + block * 8)
                          : make_uint4(0xff80ff80u, 0xff80ff80u, 0xff80ff80u, 0xff80ff80u);
        cache[v] = data;
      } else if (FullTile || first + 8 <= length) {
        data = *reinterpret_cast<const uint4*>(scores + first);
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          if (first + i < length) reinterpret_cast<uint16_t*>(&data)[i] = scores[first + i];
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const auto values = reinterpret_cast<const __nv_bfloat162*>(&data)[j];
        unsigned live = 3;
        if constexpr (!FullTile) {
          live = unsigned(first + 2 * j < length) | (unsigned(first + 2 * j + 1 < length) << 1);
        }
        const int shift = v * 8 + 2 * j;
        greater |= (pair_bits(__hgt2_mask(values, cutoff)) & live) << shift;
        equal |= (pair_bits(__heq2_mask(values, cutoff)) & live) << shift;
      }
    }
  }
}

template <bool Indirect>
__global__ __launch_bounds__(kThreads) void compact_kernel(
    PagedRows rows, const float* cutoff, uint16_t* compact, int32_t* slots, int32_t* ties) {
  const int row = blockIdx.y, begin = blockIdx.x * kTile, length = rows.lengths[row];
  if (begin >= length) return;
  const uint16_t* scores = rows.scores + row * rows.score_stride;
  const auto threshold = __float2bfloat162_rn(cutoff[row]);
  const int32_t* inverse = Indirect ? rows.inverse + row * 2048 : nullptr;
  uint4 cache[kVectors];
  unsigned greater = 0, equal = 0;
  if (begin + kTile <= length) {
    compare_tile<true, Indirect>(scores, inverse, begin, length, threshold, greater, equal, cache);
  } else {
    compare_tile<false, Indirect>(scores, inverse, begin, length, threshold, greater, equal, cache);
  }

  // At most 1024 elements per warp: two 16-bit prefix sums share a shuffle.
  // The global census needs 32 bits per count for tied or mispredicted rows.
  const int lane = threadIdx.x % 32;
  const unsigned own = (__popc(greater) << 16) | __popc(equal);
  unsigned prefix = own;
#pragma unroll
  for (int offset = 1; offset < 32; offset *= 2) {
    const auto upstream = __shfl_up_sync(0xffffffffu, prefix, offset);
    if (lane >= offset) prefix += upstream;
  }
  unsigned long long base = 0;
  if (lane == 31 && prefix) {
    const auto increment = (static_cast<unsigned long long>(prefix & 0xffffu) << 32) | (prefix >> 16);
    base = atomicAdd(reinterpret_cast<unsigned long long*>(rows.counts + row * 2), increment);
  }
  const auto exclusive = prefix - own;
  unsigned g = __shfl_sync(0xffffffffu, unsigned(base), 31) + (exclusive >> 16);
  unsigned e = __shfl_sync(0xffffffffu, unsigned(base >> 32), 31) + (exclusive & 0xffffu);
  while (greater && g < kCapacity) {
    const int bit = __ffs(greater) - 1;
    const int pos = begin + ((bit / 8) * kThreads + threadIdx.x) * 8 + bit % 8;
    slots[row * kCapacity + g] = rows.slot(row, pos);
    // The short radix selector uses bit order. Canonical zero keeps its
    // histogram and ordered equality census consistent for mixed signed zeros.
    uint16_t value;
    if constexpr (Indirect)
      value = reinterpret_cast<const uint16_t*>(&cache[bit / 8])[bit % 8];
    else
      value = scores[pos];
    compact[row * kCapacity + g++] = value == 0x8000u ? uint16_t(0) : value;
    greater &= greater - 1;
  }
  while (equal && e < kTopK) {
    const int bit = __ffs(equal) - 1;
    const int pos = begin + ((bit / 8) * kThreads + threadIdx.x) * 8 + bit % 8;
    ties[row * kTopK + e++] = rows.slot(row, pos);
    equal &= equal - 1;
  }
}

// Reserve zero for NaNs. Normalize signed zero before ordering all numeric BF16 bit patterns.
__device__ inline unsigned numeric_key(uint16_t v) {
  if ((v & 0x7fff) > 0x7f80) return 0;
  if ((v & 0x7fff) == 0) v = 0;
  return v & 0x8000u ? uint16_t(~v) : v ^ 0x8000u;
}

template <bool Indirect>
__global__ void repair_kernel(PagedRows rows, int32_t* output, int64_t output_stride) {
  const int row = blockIdx.x, tid = threadIdx.x, length = rows.lengths[row];
  const int k = min(kTopK, length);
  const int greater = rows.counts[row * 2], equal = rows.counts[row * 2 + 1];
  if (greater <= kCapacity && greater + equal >= k) return;
  const auto* scores = rows.scores + row * rows.score_stride;
  auto score_at = [&](int pos) {
    if constexpr (Indirect) {
      const int block = rows.inverse[row * 2048 + pos / 8];
      return block < 0 ? uint16_t(0xff80u) : scores[block * 8 + pos % 8];
    } else
      return scores[pos];
  };
  output += row * output_stride;
  __shared__ unsigned bins[256], pivot, required, above, cursors[2];
  if (tid == 0) {
    pivot = 0;
    required = k;
    above = 0;
  }
  // The compact selector already wrote -1 to every slot of this failed row.
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    bins[tid] = 0;
    __syncthreads();
    for (int i = tid; i < length; i += blockDim.x) {
      const auto key = numeric_key(score_at(i));
      if (pass == 0 || key >> 8 == pivot) atomicAdd(&bins[pass ? key & 255 : key >> 8], 1u);
    }
    __syncthreads();
    if (tid == 0) {
      unsigned higher = 0;
      for (int j = 255; j >= 0; --j) {
        if (higher + bins[j] >= required) {
          pivot = (pivot << 8) | j;
          above += higher;
          required -= higher;
          break;
        }
        higher += bins[j];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    cursors[0] = 0;
    cursors[1] = above;
  }
  __syncthreads();
  for (int i = tid; i < length; i += blockDim.x) {
    const auto key = numeric_key(score_at(i));
    if (key && key >= pivot) {
      const auto dest = atomicAdd(&cursors[key == pivot], 1u);
      if (dest < k) output[dest] = rows.slot(row, i);
    }
  }
}

}  // namespace sglang::sampled_topk

namespace sglang {

struct SampledTopK {
  using Tensor = tvm::ffi::TensorView;

  static sampled_topk::PagedRows
  rows(Tensor scores, Tensor lengths, Tensor pages, Tensor counts, uint32_t page_size, host::SymbolicDevice& dev) {
    using namespace host;
    auto batch = SymbolicSize{"rows"};
    TensorMatcher({batch, -1}).with_strides({-1, 1}).with_dtype<bf16_t>().with_device(dev).verify(scores);
    TensorMatcher({batch}).with_dtype<int32_t>().with_device(dev).verify(lengths);
    TensorMatcher({batch, -1}).with_strides({-1, 1}).with_dtype<int32_t>().with_device(dev).verify(pages);
    TensorMatcher({batch, 2}).with_dtype<int32_t>().with_device(dev).verify(counts);
    CHECK_HOST(std::has_single_bit(page_size));
    CHECK_HOST(scores.stride(0) % 8 == 0 && reinterpret_cast<uintptr_t>(scores.data_ptr()) % 16 == 0);
    return {
        static_cast<const uint16_t*>(scores.data_ptr()),
        static_cast<const int32_t*>(lengths.data_ptr()),
        static_cast<const int32_t*>(pages.data_ptr()),
        static_cast<int32_t*>(counts.data_ptr()),
        scores.stride(0),
        pages.stride(0),
        std::countr_zero(page_size)};
  }

  template <bool Indirect>
  static void bind_inverse(
      sampled_topk::PagedRows& input, Tensor scores, Tensor pages, const Tensor* inverse, host::SymbolicDevice& dev) {
    if constexpr (Indirect) {
      host::TensorMatcher({scores.size(0), 2048}).with_dtype<int32_t>().with_device(dev).verify(*inverse);
      CHECK_HOST(scores.size(1) == 65536 && pages.size(1) == 2048 && input.page_bits == 3);
      input.inverse = static_cast<const int32_t*>(inverse->data_ptr());
    }
  }

  template <bool Indirect>
  static void compact_impl(
      Tensor scores,
      Tensor lengths,
      Tensor pages,
      Tensor counts,
      Tensor cutoff,
      Tensor compact_scores,
      Tensor slots,
      Tensor ties,
      uint32_t page_size,
      const Tensor* inverse) {
    using namespace host;
    using namespace sampled_topk;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto input = rows(scores, lengths, pages, counts, page_size, dev);
    bind_inverse<Indirect>(input, scores, pages, inverse, dev);
    const auto batch = scores.size(0);
    TensorMatcher({batch}).with_dtype<float>().with_device(dev).verify(cutoff);
    TensorMatcher({batch, kCapacity}).with_dtype<bf16_t>().with_device(dev).verify(compact_scores);
    TensorMatcher({batch, kCapacity}).with_dtype<int32_t>().with_device(dev).verify(slots);
    TensorMatcher({batch, kTopK}).with_dtype<int32_t>().with_device(dev).verify(ties);
    const dim3 grid(((Indirect ? 16384 : scores.size(1)) + kTile - 1) / kTile, batch);
    LaunchKernel(grid, kThreads, dev.unwrap())
        .launch(
            compact_kernel<Indirect>,
            input,
            static_cast<const float*>(cutoff.data_ptr()),
            static_cast<uint16_t*>(compact_scores.data_ptr()),
            static_cast<int32_t*>(slots.data_ptr()),
            static_cast<int32_t*>(ties.data_ptr()));
  }

  template <bool Indirect>
  static void repair_impl(
      Tensor scores,
      Tensor lengths,
      Tensor pages,
      Tensor counts,
      Tensor output,
      uint32_t page_size,
      const Tensor* inverse) {
    using namespace host;
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    auto input = rows(scores, lengths, pages, counts, page_size, dev);
    bind_inverse<Indirect>(input, scores, pages, inverse, dev);
    TensorMatcher({scores.size(0), sampled_topk::kTopK})
        .with_strides({-1, 1})
        .with_dtype<int32_t>()
        .with_device(dev)
        .verify(output);
    LaunchKernel(scores.size(0), 256, dev.unwrap())
        .launch(
            sampled_topk::repair_kernel<Indirect>, input, static_cast<int32_t*>(output.data_ptr()), output.stride(0));
  }
  static void compact(
      Tensor s,
      Tensor lens,
      Tensor pages,
      Tensor counts,
      Tensor cutoff,
      Tensor scores,
      Tensor slots,
      Tensor ties,
      uint32_t page_size) {
    compact_impl<false>(s, lens, pages, counts, cutoff, scores, slots, ties, page_size, nullptr);
  }

  static void compact_union(
      Tensor s,
      Tensor lens,
      Tensor pages,
      Tensor counts,
      Tensor cutoff,
      Tensor scores,
      Tensor slots,
      Tensor ties,
      Tensor inverse) {
    compact_impl<true>(s, lens, pages, counts, cutoff, scores, slots, ties, 8, &inverse);
  }

  static void repair(Tensor s, Tensor lens, Tensor pages, Tensor counts, Tensor output, uint32_t page_size) {
    repair_impl<false>(s, lens, pages, counts, output, page_size, nullptr);
  }

  static void repair_union(Tensor s, Tensor lens, Tensor pages, Tensor counts, Tensor output, Tensor inverse) {
    repair_impl<true>(s, lens, pages, counts, output, 8, &inverse);
  }
};

}  // namespace sglang

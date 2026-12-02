// Radix-select fast top-k with the AOT fast_topk_v2 semantics: for each row b,
// select the kTopK largest scores in [row_starts[b], row_starts[b] + lengths[b])
// and write their indices relative to row_starts[b]; order within a row is unspecified.
// Without row_starts, every row starts at 0.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

namespace sglang {

namespace fast_topk_detail {

constexpr uint32_t kThreadsPerBlock = 1024;
constexpr int kRadix = 256;
constexpr int kHistogramWarps = kRadix / 32;
// Two rounds of up to 4K buffered candidates each.
constexpr size_t kSmemBytes = 8 * 1024 * sizeof(uint32_t);  // 32KB

struct FastTopKParams {
  const float* __restrict__ input;         // [B, input_stride]
  const int32_t* __restrict__ row_starts;  // [B]
  int32_t* __restrict__ indices;           // [B, kTopK]
  const int32_t* __restrict__ row_bounds;  // [B]: lengths or packed ends
  int64_t input_stride;
};

SGL_DEVICE auto convert_to_uint8(float x) -> uint8_t {
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000);
  return static_cast<uint8_t>(key >> 8);
}

SGL_DEVICE auto convert_to_uint32(float x) -> uint32_t {
  const uint32_t bits = __float_as_uint(x);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// When length <= kTopK, write the indices directly.
template <int kTopK>
SGL_DEVICE void naive_topk(int32_t* __restrict__ indice, int32_t length) {
  const auto tid = threadIdx.x;
  for (int i = tid; i < kTopK; i += kThreadsPerBlock) {
    indice[i] = (i < length) ? i : -1;
  }
}

// Scan each warp's 32 bins, then add the totals of subsequent warps.
SGL_DEVICE void histogram_suffix(int* histogram, int* warp_totals) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid / 32;
  int suffix = 0;
  if (tid < kRadix) {
    suffix = histogram[tid];
#pragma unroll
    for (int shift = 1; shift < 32; shift *= 2) {
#ifdef USE_ROCM
      const int next = __shfl_down(suffix, shift, 32);
#else
      const int next = __shfl_down_sync(0xffffffffu, suffix, shift, 32);
#endif
      if (lane + shift < 32) suffix += next;
    }
    if (lane == 0) warp_totals[warp] = suffix;
  }
  __syncthreads();
  if (tid < kRadix) {
#pragma unroll
    for (int next_warp = 1; next_warp < kHistogramWarps; ++next_warp) {
      if (next_warp > warp) suffix += warp_totals[next_warp];
    }
    histogram[tid] = suffix;
  }
  __syncthreads();
}

// Refine the kth key over the complete row, without buffering candidate IDs.
template <int kTopK>
SGL_DEVICE void radix_select_topk_full_row(
    const float* __restrict__ input,
    int* __restrict__ index,
    int length,
    int* histogram,
    int* warp_totals,
    int* threshold,
    int* counter,
    int* remaining_ties) {
  const int tid = threadIdx.x;
  uint32_t prefix = 0;
  uint32_t prefix_mask = 0;
  int remaining = kTopK;
  // All lanes must finish reading the coarse histogram before resetting it.
  __syncthreads();
#pragma unroll
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < kRadix) histogram[tid] = 0;
    __syncthreads();
    for (int i = tid; i < length; i += kThreadsPerBlock) {
      const uint32_t key = convert_to_uint32(input[i]);
      if ((key & prefix_mask) == prefix) {
        ::atomicAdd(&histogram[(key >> shift) & 255u], 1);
      }
    }
    __syncthreads();
    histogram_suffix(histogram, warp_totals);
    if (tid < kRadix && histogram[tid] >= remaining && histogram[tid + 1] < remaining) {
      *threshold = tid;
    }
    __syncthreads();
    const int bin = *threshold;
    remaining -= histogram[bin + 1];
    prefix |= static_cast<uint32_t>(bin) << shift;
    prefix_mask |= 255u << shift;
    __syncthreads();
  }

  if (tid == 0) {
    *counter = 0;
    *remaining_ties = remaining;
  }
  __syncthreads();
  for (int i = tid; i < length; i += kThreadsPerBlock) {
    const uint32_t key = convert_to_uint32(input[i]);
    if (key > prefix) {
      const int pos = ::atomicAdd(counter, 1);
      index[pos] = i;
    } else if (key == prefix) {
      const int pos = ::atomicAdd(remaining_ties, -1);
      if (pos > 0) index[kTopK - pos] = i;
    }
  }
  __syncthreads();
}

// Radix-select top-k. Assumes length > kTopK (checked by the caller).
template <int kTopK, bool kRelativeWindow = false>
SGL_DEVICE void radix_select_topk(const float* __restrict__ input, int* __restrict__ index, int row_start, int length) {
  int topk = kTopK;
  constexpr auto BLOCK_SIZE = kThreadsPerBlock;
  constexpr auto RADIX = kRadix;
  constexpr auto SMEM_INPUT_SIZE = kSmemBytes / (2 * sizeof(int));
  constexpr auto RESET_BINS = kRelativeWindow ? RADIX : RADIX + 1;

  alignas(128) __shared__ int s_histogram_buf[kRelativeWindow ? 1 : 2][kRelativeWindow ? RADIX + 1 : RADIX + 128];
  alignas(128) __shared__ int s_counter;
  alignas(128) __shared__ int s_threshold_bin_id;
  alignas(128) __shared__ int s_num_input[2];

  auto& s_histogram = s_histogram_buf[0];
  int* warp_totals = nullptr;
  if constexpr (kRelativeWindow) {
    __shared__ int s_warp_totals[kHistogramWarps];
    warp_totals = s_warp_totals;
  }
  // allocate for two rounds
  extern __shared__ int s_input_idx[][SMEM_INPUT_SIZE];

  const int tx = threadIdx.x;

  // stage 1: 8bit coarse histogram
  if (tx < RADIX + 1) s_histogram[tx] = 0;
  __syncthreads();

  for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
    const auto bin = convert_to_uint8(input[idx + row_start]);
    ::atomicAdd(&s_histogram[bin], 1);
  }
  __syncthreads();

  const auto run_cumsum = [&] {
    if constexpr (kRelativeWindow) {
      histogram_suffix(s_histogram, warp_totals);
    } else {
#pragma unroll 8
      for (int i = 0; i < 8; ++i) {
        static_assert(1 << 8 == RADIX);
        if (tx < RADIX) {
          const auto j = 1 << i;
          const auto k = i & 1;
          auto value = s_histogram_buf[k][tx];
          if (tx < RADIX - j) {
            value += s_histogram_buf[k][tx + j];
          }
          s_histogram_buf[k ^ 1][tx] = value;
        }
        __syncthreads();
      }
    }
  };

  run_cumsum();
  if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
    s_threshold_bin_id = tx;
    s_num_input[0] = 0;
    s_counter = 0;
  }
  __syncthreads();

  const auto threshold_bin = s_threshold_bin_id;
  topk -= s_histogram[threshold_bin + 1];
  if constexpr (kRelativeWindow) {
    const int coarse_count = s_histogram[threshold_bin] - s_histogram[threshold_bin + 1];
    if (topk != 0 && coarse_count > int(SMEM_INPUT_SIZE)) {
      __shared__ int s_full_row_ties;
      radix_select_topk_full_row<kTopK>(
          input + row_start, index, length, s_histogram, warp_totals, &s_threshold_bin_id, &s_counter, &s_full_row_ties);
      return;
    }
  }

  if (topk == 0) {
    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto bin = static_cast<int>(convert_to_uint8(input[idx + row_start]));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      }
    }
    __syncthreads();
    return;
  } else {
    __syncthreads();
    if (tx < RESET_BINS) {
      s_histogram[tx] = 0;
    }
    __syncthreads();

    for (int idx = tx; idx < length; idx += BLOCK_SIZE) {
      const auto raw_input = input[idx + row_start];
      const auto bin = static_cast<int>(convert_to_uint8(raw_input));
      if (bin > threshold_bin) {
        const auto pos = ::atomicAdd(&s_counter, 1);
        index[pos] = idx;
      } else if (bin == threshold_bin) {
        const auto pos = ::atomicAdd(&s_num_input[0], 1);
        // fuse the histogram computation here
        if (pos < int(SMEM_INPUT_SIZE)) {
          s_input_idx[0][pos] = idx;
          const auto bin = convert_to_uint32(raw_input);
          const auto sub_bin = (bin >> 24) & 0xFF;
          ::atomicAdd(&s_histogram[sub_bin], 1);
        }
      }
    }
    __syncthreads();
  }

  // stage 2: refine with 8bit radix passes
#pragma unroll 4
  for (int round = 0; round < 4; ++round) {
    __shared__ int s_last_remain;
    const auto r_idx = round % 2;

    // Relative-window rows with an oversized candidate set took the exact path.
    const auto raw_num_input = s_num_input[r_idx];
    const auto num_input = kRelativeWindow || raw_num_input < int(SMEM_INPUT_SIZE)
        ? raw_num_input
        : int(SMEM_INPUT_SIZE);

    run_cumsum();
    if (tx < RADIX && s_histogram[tx] > topk && s_histogram[tx + 1] <= topk) {
      s_threshold_bin_id = tx;
      s_num_input[r_idx ^ 1] = 0;
      s_last_remain = topk - s_histogram[tx + 1];
    }
    __syncthreads();

    const auto threshold_bin = s_threshold_bin_id;
    topk -= s_histogram[threshold_bin + 1];

    if (topk == 0) {
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(input[idx + row_start]) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        }
      }
      __syncthreads();
      break;
    } else {
      __syncthreads();
      if (tx < RESET_BINS) {
        s_histogram[tx] = 0;
      }
      __syncthreads();
      for (int i = tx; i < num_input; i += BLOCK_SIZE) {
        const auto idx = s_input_idx[r_idx][i];
        const auto raw_input = input[idx + row_start];
        const auto offset = 24 - round * 8;
        const auto bin = (convert_to_uint32(raw_input) >> offset) & 0xFF;
        if (bin > threshold_bin) {
          const auto pos = ::atomicAdd(&s_counter, 1);
          index[pos] = idx;
        } else if (bin == threshold_bin) {
          if (round == 3) {
            const auto pos = ::atomicAdd(&s_last_remain, -1);
            if (pos > 0) {
              index[kTopK - pos] = idx;
            }
          } else {
            const auto pos = ::atomicAdd(&s_num_input[r_idx ^ 1], 1);
            if (pos < int(SMEM_INPUT_SIZE)) {
              // fuse the histogram computation here
              s_input_idx[r_idx ^ 1][pos] = idx;
              const auto bin = convert_to_uint32(raw_input);
              const auto sub_bin = (bin >> (offset - 8)) & 0xFF;
              ::atomicAdd(&s_histogram[sub_bin], 1);
            }
          }
        }
      }
      __syncthreads();
    }
  }
}

template <int kTopK, bool kUsePDL>
__global__ __launch_bounds__(fast_topk_detail::kThreadsPerBlock) void fast_topk_kernel(
    const fast_topk_detail::FastTopKParams __grid_constant__ params) {
  using namespace fast_topk_detail;
  device::PDLWaitPrimary<kUsePDL>();

  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto row_start = params.row_starts != nullptr ? params.row_starts[bid] : 0;
  const auto length = params.row_bounds[bid];
  const auto indice = params.indices + bid * kTopK;
  const auto score = params.input + bid * params.input_stride;
  if (length <= kTopK) {
    naive_topk<kTopK>(indice, length);
  } else {
    radix_select_topk<kTopK>(score, indice, row_start, length);
  }

  device::PDLTriggerSecondary<kUsePDL>();
}

template <int kTopK>
__global__ __launch_bounds__(kThreadsPerBlock) void fast_topk_relative_kernel(
    const FastTopKParams __grid_constant__ params) {
  const auto bid = static_cast<uint64_t>(blockIdx.x);
  const auto length = params.row_bounds[bid] - params.row_starts[bid];
  auto* indices = params.indices + bid * kTopK;
  if (length <= kTopK) {
    naive_topk<kTopK>(indices, length);
  } else {
    const auto* score = params.input + bid * params.input_stride;
    radix_select_topk<kTopK, true>(score, indices, 0, length);
  }
}

}  // namespace fast_topk_detail

/**
 * \brief Per-row top-k selection over ragged rows of a fp32 score matrix.
 *
 * Row b selects the kTopK largest values in
 * score[b, row_starts[b] : row_starts[b] + lengths[b]) and writes their
 * indices (relative to row_starts[b]) into indices[b]. Unfilled slots are
 * -1 when lengths[b] < kTopK. Without row_starts, every row starts at 0.
 */
template <int kTopK, bool kUsePDL>
struct FastTopKKernel {
  static constexpr auto kernel = fast_topk_detail::fast_topk_kernel<kTopK, kUsePDL>;

  static void
  run(const tvm::ffi::TensorView score,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView lengths) {
    launch<kernel>(score, row_starts, indices, lengths);
  }

  // Native QSA packs the valid keys at column zero within each score row.
  // Packed start/end offsets give the valid length; indices go into a caller-owned tile.
  static void run_relative(
      const tvm::ffi::TensorView score,
      const tvm::ffi::TensorView row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView row_ends) {
    static_assert(kTopK == 512 && !kUsePDL);
    launch<fast_topk_detail::fast_topk_relative_kernel<kTopK>>(score, row_starts, indices, row_ends);
  }

 private:
  template <auto kKernel>
  static void launch(
      const tvm::ffi::TensorView score,
      const tvm::ffi::Optional<tvm::ffi::TensorView> row_starts,
      const tvm::ffi::TensorView indices,
      const tvm::ffi::TensorView row_bounds) {
    using namespace host;
    auto B = SymbolicSize{"batch"};
    auto L = SymbolicSize{"length"};
    auto S = SymbolicSize{"input_stride"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();

    TensorMatcher({B, L})  // score
        .with_strides({S, 1})
        .with_dtype<fp32_t>()
        .with_device(device)
        .verify(score);
    const int32_t* row_starts_ptr = nullptr;
    if (row_starts.has_value()) {
      TensorMatcher({B})  // row_starts
          .with_dtype<int32_t>()
          .with_device(device)
          .verify(row_starts.value());
      row_starts_ptr = static_cast<const int32_t*>(row_starts.value().data_ptr());
    }
    TensorMatcher({B, kTopK})  // indices
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(indices);
    TensorMatcher({B})  // lengths or packed ends
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(row_bounds);

    const auto params = fast_topk_detail::FastTopKParams{
        .input = static_cast<const float*>(score.data_ptr()),
        .row_starts = row_starts_ptr,
        .indices = static_cast<int32_t*>(indices.data_ptr()),
        .row_bounds = static_cast<const int32_t*>(row_bounds.data_ptr()),
        .input_stride = S.unwrap(),
    };

    const auto num_rows = static_cast<uint32_t>(B.unwrap());
    LaunchKernel(num_rows, fast_topk_detail::kThreadsPerBlock, device.unwrap(), fast_topk_detail::kSmemBytes)
        .enable_pdl(kUsePDL)(kKernel, params);
  }
};

}  // namespace sglang

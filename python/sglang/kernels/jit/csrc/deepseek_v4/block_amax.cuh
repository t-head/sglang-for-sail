#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace sglang {

/// Level-one keys of the two-level indexer: the max of each kBlockTokens-score
/// block, the row's newest block forced to +inf. Scores and keys are each fp32
/// or bf16; a bf16 score's max is exact in either key type. Contract: BlockAmaxKernel.
template <typename InT, typename OutT>
struct BlockAmaxConfig {
  using DType = InT;
  using KeyT = OutT;
  static constexpr uint32_t kBlockTokens = 8;  // scores per key
  static constexpr uint32_t kBlockSize = 512;
  static constexpr uint32_t kOccupancy = 4;
  // One fp32 block is 32 B: a single load on Blackwell, two 16 B loads before it.
  // A bf16 block is one 16 B load anywhere.
  static constexpr uint32_t kBlockBytes = kBlockTokens * sizeof(DType);
  static constexpr uint32_t kVecBytes = std::min<uint32_t>(kBlockBytes, device::kMaxVecBytes);
  static constexpr uint32_t kVecSize = kVecBytes / sizeof(DType);
  static constexpr uint32_t kVecsPerBlock = kBlockTokens / kVecSize;
  static constexpr uint32_t kNumItems = 64 / kBlockBytes;  // 64B scores (16 registers) per thread
  static constexpr uint32_t kKeysPerCTA = kBlockSize * kNumItems;
  // grid.y covers this many waves of resident CTAs; 2 is unswept (56-84% faster than the full-width grid on CC 10.7).
  static constexpr uint32_t kWaves = 2;
  static_assert(kVecsPerBlock * kVecSize == kBlockTokens);
  using vec_t = device::AlignedVector<DType, kVecSize>;
};

template <typename InT, typename OutT>
struct BlockAmaxParams {
  const InT* __restrict__ scores;
  OutT* __restrict__ amax_scores;
  const int32_t* __restrict__ seq_len;
  int64_t stride_scores;       // in elements
  int64_t stride_amax_scores;  // in elements
  uint32_t topk;               // rows with <= topk blocks are skipped, 0 = never skip
};

/// grid = (rows, <= ceil(max_keys / kKeysPerCTA)); a CTA owns chunks blockIdx.y, blockIdx.y + gridDim.y, ...
/// of kKeysPerCTA consecutive keys of one row, a thread kNumItems keys kBlockSize apart (coalesced loads).
template <bool kUsePDL, typename InT, typename OutT>
__global__ __launch_bounds__(BlockAmaxConfig<InT, OutT>::kBlockSize, BlockAmaxConfig<InT, OutT>::kOccupancy)  //
    void amax8_varlen_kernel(const __grid_constant__ BlockAmaxParams<InT, OutT> params) {
  using namespace device;
  using C = BlockAmaxConfig<InT, OutT>;
  using vec_t = typename C::vec_t;
  const auto bx = blockIdx.x;
  const auto by = blockIdx.y;
  const auto tx = threadIdx.x;

  PDLWaitPrimary<kUsePDL>();  // seq_len and scores are the previous kernels' outputs
  const auto seq_len = static_cast<uint32_t>(params.seq_len[bx]);
  const auto num_keys = (seq_len + C::kBlockTokens - 1) / C::kBlockTokens;
  if (num_keys <= params.topk || by * C::kKeysPerCTA >= num_keys) {
    return PDLTriggerSecondary<kUsePDL>();
  }
  const auto* __restrict__ in = params.scores + bx * params.stride_scores;
  auto* __restrict__ out = params.amax_scores + bx * params.stride_amax_scores;

  for (uint32_t first_key = by * C::kKeysPerCTA; first_key < num_keys; first_key += gridDim.y * C::kKeysPerCTA) {
    vec_t vec[C::kNumItems][C::kVecsPerBlock];
#pragma unroll
    for (uint32_t i = 0; i < C::kNumItems; ++i) {
      const auto idx = first_key + tx + i * C::kBlockSize;
      if (idx < num_keys) {
#pragma unroll
        for (uint32_t v = 0; v < C::kVecsPerBlock; ++v) {
          vec[i][v].load(in, idx * C::kVecsPerBlock + v);
        }
      }
    }
    // The dependent grid may start its prologue now; its griddepcontrol.wait still
    // covers every store below (it waits for this grid to complete).
    PDLTriggerSecondary<kUsePDL>();

#pragma unroll
    for (uint32_t i = 0; i < C::kNumItems; ++i) {
      const auto idx = first_key + tx + i * C::kBlockSize;
      if (idx < num_keys) {
        // fmaxf and __hmax2 ignore a NaN score, torch.amax would propagate it
        if constexpr (std::is_same_v<InT, float>) {
          float key = vec[i][0][0];
#pragma unroll
          for (uint32_t v = 0; v < C::kVecsPerBlock; ++v) {
#pragma unroll
            for (uint32_t j = 0; j < C::kVecSize; ++j) {
              key = fmaxf(key, vec[i][v][j]);
            }
          }
          const auto fp32_inf = std::numeric_limits<float>::infinity();
          out[idx] = cast<OutT>(idx + 1 == num_keys ? fp32_inf : key);
        } else {
          const auto vec_ptr = reinterpret_cast<bf16x2_t*>(vec[i][0].data());
          static_assert(C::kVecSize % 2 == 0);
          bf16x2_t key2 = vec_ptr[0];
#pragma unroll
          for (uint32_t v = 1; v < C::kVecsPerBlock * C::kVecSize / 2; ++v) {
            key2 = __hmax2(key2, vec_ptr[v]);
          }
          const auto key = __hmax(key2.x, key2.y);
          const auto bf16_inf = cast<bf16_t>(std::numeric_limits<float>::infinity());
          out[idx] = cast<OutT>(idx + 1 == num_keys ? bf16_inf : key);
        }
      }
    }
  }
}

// Rank BF16 values without flushing subnormals. Equal numerical values
// take the right operand; the caller follows torch's K=8 reduction tree.
SGL_DEVICE uint32_t publisher_bf16_rank(uint16_t bits) {
  const uint32_t magnitude = bits & 0x7fff;
  if (magnitude > 0x7f80) return 0xffff;
  if (magnitude == 0) return 0x8000;
  return bits & 0x8000 ? (bits ^ 0xffff) : (bits | 0x8000);
}

// The SAIL Torch K=8 reduce combines warp offsets 4, 2, 1.
// Traverse the identical tree leaves so NaN payloads and zero signs agree.
SGL_DEVICE uint32_t publisher_amax_leaf(uint32_t i) {
  return ((i & 1) << 2) | (i & 2) | (i >> 2);
}

struct PrefillPublisherBlockKeysParams {
  const uint16_t* __restrict__ scores;
  const int32_t* __restrict__ lens;
  uint16_t* __restrict__ keys;
  int64_t score_stride;
  int64_t length_stride;
  int32_t width;
  int32_t num_keys;
};

using PrefillPublisherConfig = BlockAmaxConfig<uint16_t, uint16_t>;
static constexpr int kPublisherThreads = 256;
static_assert(PrefillPublisherConfig::kVecSize == PrefillPublisherConfig::kBlockTokens);

// Use the same one-thread-per-key vector layout as amax8_varlen. Each thread
// publishes all its keys, including masked keys consumed by the original top-k.
template <bool kAligned>
__global__ void prefill_publisher_block_keys_kernel(const PrefillPublisherBlockKeysParams params) {
  using C = PrefillPublisherConfig;
  const int64_t row = blockIdx.x;
  const int32_t len = params.lens[row * params.length_stride];
  constexpr int32_t kBlockTokens = C::kBlockTokens;
  const int32_t last = len > 0 ? (len - 1) / kBlockTokens : -1;
  const auto* __restrict__ scores = params.scores + row * params.score_stride;
  auto* __restrict__ keys = params.keys + row * params.num_keys;
  constexpr uint16_t kNegativeInf = 0xff80;
  constexpr uint16_t kPositiveInf = 0x7f80;
  const int32_t first = blockIdx.y * (kPublisherThreads * C::kNumItems) + threadIdx.x;
#pragma unroll
  for (int32_t item = 0; item < C::kNumItems; ++item) {
    const int32_t block = first + item * kPublisherThreads;
    if (block >= params.num_keys) continue;
    if (block >= last) {
      keys[block] = block == last ? kPositiveInf : kNegativeInf;
      continue;
    }
    const int32_t column = block * C::kBlockTokens;
    uint16_t best;
    uint32_t rank;
    bool first_is_nan;
    auto consider = [&](uint16_t bits) {
      const uint32_t next_rank = publisher_bf16_rank(bits);
      if (rank != 0xffff && next_rank >= rank) {
        best = bits;
        rank = next_rank;
      }
    };
    if constexpr (kAligned) {
      C::vec_t values;
      values.load(scores, block);
      best = values[0];
      rank = publisher_bf16_rank(best);
      first_is_nan = rank == 0xffff;
#pragma unroll
      for (uint32_t i = 1; i < C::kBlockTokens; ++i) {
        consider(values[publisher_amax_leaf(i)]);
      }
    } else {
      best = scores[column];
      rank = publisher_bf16_rank(best);
      first_is_nan = rank == 0xffff;
#pragma unroll
      for (uint32_t i = 1; i < C::kBlockTokens; ++i) {
        const int32_t idx = column + publisher_amax_leaf(i);
        consider(idx < params.width ? scores[idx] : kNegativeInf);
      }
    }
    // SAIL Torch preserves lane 0's input NaN. The other lanes' NaNs
    // arrive through warp shuffle and are canonicalized to BF16 0x7fff.
    keys[block] = rank == 0xffff && !first_is_nan ? 0x7fff : best;
  }
}

/// Reduce BF16 rows in groups of eight, padding a partial group with -inf.
/// Mark the last visible group +inf and all later groups -inf.
struct PrefillPublisherKernel {
  static void prefill_publisher_block_keys(
      const tvm::ffi::TensorView scores, const tvm::ffi::TensorView seq_lens, const tvm::ffi::TensorView keys) {
    using namespace host;
    auto B = SymbolicSize{"rows"};
    auto L = SymbolicSize{"width"};
    auto K = SymbolicSize{"num_blocks"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({B, L})  // scores
        .with_strides({-1, 1})
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_strides({-1})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(seq_lens);
    TensorMatcher({B, K})  // keys
        .with_dtype<bf16_t>()
        .with_device(device)
        .verify(keys);
    using C = PrefillPublisherConfig;
    const auto width = L.unwrap();
    const auto num_keys = K.unwrap();
    const auto rows = B.unwrap();
    const auto expected = div_ceil(width, int64_t{C::kBlockTokens});
    CHECK_HOST(width <= 131072 && num_keys == expected)
        << "Invalid publisher shape: width=" << width << " (max 131072), num_keys=" << num_keys
        << ", expected=" << expected;
    if (rows == 0 || num_keys == 0) return;
    const auto params = PrefillPublisherBlockKeysParams{
        .scores = static_cast<const uint16_t*>(scores.data_ptr()),
        .lens = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .keys = static_cast<uint16_t*>(keys.data_ptr()),
        .score_stride = scores.stride(0),
        .length_stride = seq_lens.stride(0),
        .width = static_cast<int32_t>(width),
        .num_keys = static_cast<int32_t>(num_keys),
    };
    const auto blocks = div_ceil(num_keys, int64_t{kPublisherThreads * C::kNumItems});
    const auto grid = dim3(rows, blocks);
    const bool aligned = width % C::kBlockTokens == 0 && scores.stride(0) % C::kBlockTokens == 0 &&
                         reinterpret_cast<uintptr_t>(scores.data_ptr()) % C::kVecBytes == 0;
    const auto kernel =
        aligned ? prefill_publisher_block_keys_kernel<true> : prefill_publisher_block_keys_kernel<false>;
    LaunchKernel(grid, kPublisherThreads, device.unwrap()).launch(kernel, params);
  }
};

/// Host entry: `amax_scores[b, i] = max(scores[b, 8 i : 8 i + 8])` for
/// `i < ceil(seq_len[b] / 8)`, the last of them +inf; rows with at most `topk`
/// blocks untouched. `scores` (`InT`) rows must keep every block of 8 aligned
/// (stride % 8 == 0); `amax_scores` is `OutT`. Each type is fp32 or bf16.
/// The grid covers `amax_scores`' width, so the caller sizes it for the longest
/// row: `seq_len[b] <= 8 * amax_scores.shape[1]` for every row (not checked).
template <bool kPDL, typename InT, typename OutT>
struct BlockAmaxKernel {
  static uint32_t max_grid_y(int device_id, uint32_t rows) {
    using C = BlockAmaxConfig<InT, OutT>;
    if (rows == 0) return 1;
    const uint32_t resident_ctas = host::init_once(device_id, [device_id] {
      int sms = 0, ctas_per_sm = 0;
      host::RuntimeDeviceCheck(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_id));
      host::RuntimeDeviceCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &ctas_per_sm, amax8_varlen_kernel<kPDL, InT, OutT>, C::kBlockSize, 0));
      return static_cast<uint32_t>(sms * ctas_per_sm);
    });
    return std::max(1u, host::div_ceil(resident_ctas * C::kWaves, rows));
  }

  static void amax8_varlen(
      const tvm::ffi::TensorView scores,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView amax_scores,
      const uint32_t topk) {
    using namespace host;
    using C = BlockAmaxConfig<InT, OutT>;
    auto B = SymbolicSize{"batch_size"};
    auto L = SymbolicSize{"max_seq_len"};
    auto K = SymbolicSize{"max_keys"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({B, L})  // scores
        .with_strides({-1, 1})
        .with_dtype<typename C::DType>()
        .with_device(device_)
        .ensure_alignment(C::kBlockBytes)
        .verify(scores);
    TensorMatcher({B})  // seq_lens
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(seq_lens);
    TensorMatcher({B, K})  // amax_scores
        .with_strides({-1, 1})
        .with_dtype<typename C::KeyT>()
        .with_device(device_)
        .verify(amax_scores);
    const auto max_keys = K.unwrap();  // ceil(longest row / 8), sized by the caller
    const auto params = BlockAmaxParams<InT, OutT>{
        .scores = static_cast<const InT*>(scores.data_ptr()),
        .amax_scores = static_cast<OutT*>(amax_scores.data_ptr()),
        .seq_len = static_cast<const int32_t*>(seq_lens.data_ptr()),
        .stride_scores = scores.stride(0),
        .stride_amax_scores = amax_scores.stride(0),
        .topk = topk,
    };
    const auto rows = static_cast<uint32_t>(B.unwrap());
    const auto chunks = static_cast<uint32_t>(div_ceil(max_keys, static_cast<int64_t>(C::kKeysPerCTA)));
    const auto grid = dim3(rows, std::min(chunks, max_grid_y(device_.unwrap().device_id, rows)));
    LaunchKernel(grid, C::kBlockSize, device_.unwrap())
        .config({.use_pdl = kPDL})
        .launch(amax8_varlen_kernel<kPDL, InT, OutT>, params);
  }
};

}  // namespace sglang

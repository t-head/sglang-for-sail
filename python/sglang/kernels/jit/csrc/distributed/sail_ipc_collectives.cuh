// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits>

namespace sglang::sail_ipc {

namespace {

// Lock-free per-tile symmetric IPC collectives (AllGather, ReduceScatter, AllReduce)
// for low-latency intra-node decode workloads on Sail/PPU.
//
// Why a Sail-native implementation:
//   - SGLang's CUDA `CustomAllreduce` is disabled on Sail/PPU due to NVML P2P
//     probing and CUDA-specific IPC assumptions; `sp_collective.py` targets
//     NVIDIA NVLink/NVLS sequence-parallel patterns rather than general
//     intra-node AllReduce / AllGather / ReduceScatter on Sail/PPU.
//   - Fixed `Tiles=32` keeps all blocks co-resident in a single wave on
//     Sail/PPU GPUs (matching `custom_all_reduce.cuh`'s bounded CTA count).
//
// Generality:
//   - Supports any intra-node world size in [2, 16] (including non-power-of-two).
//   - Shape-agnostic (any contiguous 1D/2D/ND 16-byte aligned buffer whose shard
//     size is a positive multiple of 16 bytes within the workspace slot).
//   - AllGather is dtype-agnostic (raw 16-byte uint4 transfers).
//   - ReduceScatter and AllReduce support BF16 (0), FP16 (1), and FP32 (2) with
//     deterministic fixed rank-order (0..World-1) reduction.
//
// Workspace layout per rank:
//   [0, 65536):        per-tile peer ready flags: tile * (World * Stride) + peer * Stride
//   [65536, 131072):   per-tile local epoch counter: tile * 128
//   [131072, ...):     2 fixed-stride double-buffered payload slots of slot_stride_bytes each
//
// Invariant: each workspace must be launched with a fixed `Tiles` count and fixed
// `slot_stride_bytes`, ensuring every tile advances in lockstep across epochs and
// Slot 0 / Slot 1 never overlap even when message sizes vary between calls.

// Shared workspace layout constants (mirrored in
// python/sglang/kernels/ops/communication/sail_ipc_collectives.py).
static constexpr size_t kFlagRegionBytes = 65536;
static constexpr size_t kEpochRegionBytes = 65536;
static constexpr size_t kEpochSlotStrideBytes = 128;
static constexpr size_t kEpochRegionOffsetBytes = kFlagRegionBytes;
static constexpr size_t kPayloadRegionOffsetBytes = kFlagRegionBytes + kEpochRegionBytes;

template <int DType>
struct ReduceTraits;

template <>
struct ReduceTraits<0> {  // BF16 (FP32 accumulation)
  using VecT = __nv_bfloat162;
  using AccT = float2;
  static constexpr int kCode = kDLBfloat;
  static constexpr int kBits = 16;
  static __device__ __forceinline__ AccT to_acc(VecT v) {
    return __bfloat1622float2(v);
  }
  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
    return make_float2(a.x + b.x, a.y + b.y);
  }
  static __device__ __forceinline__ VecT from_acc(AccT a) {
    return __float22bfloat162_rn(a);
  }
};

template <>
struct ReduceTraits<1> {  // FP16 (FP32 accumulation)
  using VecT = __half2;
  using AccT = float2;
  static constexpr int kCode = kDLFloat;
  static constexpr int kBits = 16;
  static __device__ __forceinline__ AccT to_acc(VecT v) {
    return __half22float2(v);
  }
  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
    return make_float2(a.x + b.x, a.y + b.y);
  }
  static __device__ __forceinline__ VecT from_acc(AccT a) {
    return __float22half2_rn(a);
  }
};

template <>
struct ReduceTraits<2> {  // FP32
  using VecT = float;
  using AccT = float;
  static constexpr int kCode = kDLFloat;
  static constexpr int kBits = 32;
  static __device__ __forceinline__ AccT to_acc(VecT v) {
    return v;
  }
  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
    return a + b;
  }
  static __device__ __forceinline__ VecT from_acc(AccT a) {
    return a;
  }
};

template <int World, int Tiles, int Stride>
__device__ __forceinline__ void sync_tile_peers(
    char* own, const uint64_t* __restrict__ peers, int rank, int tile, unsigned epoch, int64_t max_spin_cycles) {
  if (threadIdx.x < World) {
    const int peer = threadIdx.x;
    auto* flag =
        reinterpret_cast<unsigned*>(reinterpret_cast<char*>(peers[peer]) + tile * (World * Stride) + rank * Stride);
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(epoch) : "memory");

    auto* local_flag = reinterpret_cast<unsigned*>(own + tile * (World * Stride) + peer * Stride);
    unsigned observed;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(observed) : "l"(local_flag) : "memory");
    if (static_cast<int>(observed - epoch) < 0) {
      const long long start_clock = max_spin_cycles > 0 ? clock64() : 0LL;
      unsigned spin = 0;
      bool timed_out = false;
      do {
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(observed) : "l"(local_flag) : "memory");
        if (static_cast<int>(observed - epoch) >= 0) {
          break;
        }
        if (max_spin_cycles > 0 && (++spin & 0x3FFu) == 0u) {
          if (static_cast<int64_t>(clock64() - start_clock) >= max_spin_cycles) {
            timed_out = true;
            break;
          }
        }
      } while (true);
      // Keep __trap() outside the spin loop so the PPU LLVM CFG annotator sees
      // a structured loop exit.
      if (timed_out) {
        printf(
            "[SailIPC] sync_tile_peers timeout: rank=%d tile=%d epoch=%u peer=%d observed=%u\n",
            rank,
            tile,
            epoch,
            peer,
            observed);
        __trap();
      }
    }
  }
}

inline int64_t resolve_timeout_cycles(int dev_id, int64_t timeout_ms) {
  if (timeout_ms <= 0) {
    return 0;
  }
  constexpr int kMaxCachedDevices = 64;
  constexpr int kFallbackClockKHz = 1300000;
  static std::atomic<int> kCachedClockKHz[kMaxCachedDevices] = {};

  int clock_khz = 0;
  if (dev_id >= 0 && dev_id < kMaxCachedDevices) {
    clock_khz = kCachedClockKHz[dev_id].load(std::memory_order_relaxed);
    if (clock_khz <= 0) {
      int queried = 0;
      const cudaError_t attr_err = cudaDeviceGetAttribute(&queried, cudaDevAttrClockRate, dev_id);
      if (attr_err != cudaSuccess || queried <= 0) {
        if (attr_err != cudaSuccess) {
          (void)cudaGetLastError();
        }
        queried = kFallbackClockKHz;
      }
      kCachedClockKHz[dev_id].store(queried, std::memory_order_relaxed);
      clock_khz = queried;
    }
  } else {
    const cudaError_t attr_err = cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_id);
    if (attr_err != cudaSuccess || clock_khz <= 0) {
      if (attr_err != cudaSuccess) {
        (void)cudaGetLastError();
      }
      clock_khz = kFallbackClockKHz;
    }
  }

  const int64_t khz = static_cast<int64_t>(clock_khz);
  const int64_t max_ms = std::numeric_limits<int64_t>::max() / khz;
  return timeout_ms >= max_ms ? std::numeric_limits<int64_t>::max() : timeout_ms * khz;
}

template <int World, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_allgather_kernel(
    const uint4* input,
    uint4* output,
    const uint64_t* __restrict__ peers,
    int rank,
    int shard_u4,
    int64_t slot_stride_bytes,
    int64_t max_spin_cycles) {
  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
  static_assert(Threads >= World, "Threads must be >= World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  constexpr int ActiveThreads = Group * World;
  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  if (threadIdx.x < ActiveThreads) {
    const int r = threadIdx.x / Group;
    const int lane = threadIdx.x % Group;
    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
                    size_t(rank) * size_t(shard_u4) + tile_start;
    for (size_t j = lane; j < V; j += Group) {
      remote[j] = input[tile_start + j];
    }
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
  __syncthreads();

  if (threadIdx.x < ActiveThreads) {
    const int r = threadIdx.x / Group;
    const int lane = threadIdx.x % Group;
    const uint4* local_in =
        reinterpret_cast<const uint4*>(own + slot_offset) + size_t(r) * size_t(shard_u4) + tile_start;
    uint4* out_ptr = output + size_t(r) * size_t(shard_u4) + tile_start;
    for (size_t j = lane; j < V; j += Group) {
      out_ptr[j] = local_in[j];
    }
  }
}

// Deterministic rank-order (0..World-1) ReduceScatter for BF16 / FP16 / FP32.
template <int World, int DType, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_reduce_scatter_kernel(
    const uint4* input,
    uint4* output,
    const uint64_t* __restrict__ peers,
    int rank,
    int shard_u4,
    int64_t slot_stride_bytes,
    int64_t max_spin_cycles) {
  using Traits = ReduceTraits<DType>;
  using VecT = typename Traits::VecT;
  static_assert(sizeof(VecT) == 4, "Reduced vector unit must be 4 bytes (4 per uint4)");
  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
  static_assert(Threads >= World, "Threads must be >= World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  constexpr int ActiveThreads = Group * World;
  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  if (threadIdx.x < ActiveThreads) {
    const int r = threadIdx.x / Group;
    const int lane = threadIdx.x % Group;
    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
                    size_t(rank) * size_t(shard_u4) + tile_start;
    const uint4* in_ptr = input + size_t(r) * size_t(shard_u4) + tile_start;
    for (size_t j = lane; j < V; j += Group) {
      remote[j] = in_ptr[j];
    }
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
  __syncthreads();

  const auto* base = reinterpret_cast<const VecT*>(own + slot_offset);
  const size_t vecs_shard = size_t(shard_u4) * 4;
  const size_t vecs_start = tile_start * 4;
  const size_t vecs_tile = V * 4;
  auto* out_vecs = reinterpret_cast<VecT*>(output) + vecs_start;
  for (size_t j = threadIdx.x; j < vecs_tile; j += Threads) {
    typename Traits::AccT sum = Traits::to_acc(base[vecs_start + j]);
#pragma unroll
    for (int sender = 1; sender < World; ++sender) {
      sum = Traits::add(sum, Traits::to_acc(base[size_t(sender) * vecs_shard + vecs_start + j]));
    }
    out_vecs[j] = Traits::from_acc(sum);
  }
}

// 1-stage direct P2P push + deterministic rank-order (0..World-1) AllReduce
// for BF16 / FP16 / FP32. Safe both in-place (output == input) and
// out-of-place: each CTA finishes copying its disjoint input tile to peer
// double-buffer slots before __syncthreads() and only writes output after all
// peers synchronize.
template <int World, int DType, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_allreduce_kernel(
    const uint4* input,
    uint4* output,
    const uint64_t* __restrict__ peers,
    int rank,
    int total_u4,
    int64_t slot_stride_bytes,
    int64_t max_spin_cycles) {
  using Traits = ReduceTraits<DType>;
  using VecT = typename Traits::VecT;
  static_assert(sizeof(VecT) == 4, "Reduced vector unit must be 4 bytes (4 per uint4)");
  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
  static_assert(Threads >= World, "Threads must be >= World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(total_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(total_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  constexpr int ActiveThreads = Group * World;
  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  if (threadIdx.x < ActiveThreads) {
    const int r = threadIdx.x / Group;
    const int lane = threadIdx.x % Group;
    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
                    size_t(rank) * size_t(total_u4) + tile_start;
    const uint4* in_ptr = input + tile_start;
    for (size_t j = lane; j < V; j += Group) {
      remote[j] = in_ptr[j];
    }
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
  __syncthreads();

  const auto* base = reinterpret_cast<const VecT*>(own + slot_offset);
  const size_t vecs_total = size_t(total_u4) * 4;
  const size_t vecs_start = tile_start * 4;
  const size_t vecs_tile = V * 4;
  auto* out_vecs = reinterpret_cast<VecT*>(output) + vecs_start;
  for (size_t j = threadIdx.x; j < vecs_tile; j += Threads) {
    typename Traits::AccT sum = Traits::to_acc(base[vecs_start + j]);
#pragma unroll
    for (int sender = 1; sender < World; ++sender) {
      sum = Traits::add(sum, Traits::to_acc(base[size_t(sender) * vecs_total + vecs_start + j]));
    }
    out_vecs[j] = Traits::from_acc(sum);
  }
}

template <int World>
inline void validate_common_args(
    tvm::ffi::TensorView input,
    tvm::ffi::TensorView output,
    tvm::ffi::TensorView peers,
    int64_t rank,
    int64_t slot_stride_bytes) {
  using namespace host;
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({World}).with_dtype<int64_t>().with_device(dev).verify(peers);
  const DLDevice expected_dev = dev.unwrap();
  CHECK_HOST(
      input.device().device_type == expected_dev.device_type && input.device().device_id == expected_dev.device_id)
      << "input tensor must reside on the same CUDA device as peers";
  CHECK_HOST(
      output.device().device_type == expected_dev.device_type && output.device().device_id == expected_dev.device_id)
      << "output tensor must reside on the same CUDA device as peers";
  CHECK_HOST(input.is_contiguous() && output.is_contiguous()) << "input and output tensors must be contiguous";
  CHECK_HOST(rank >= 0 && rank < World) << "rank " << rank << " out of range [0, " << World << ")";
  CHECK_HOST(slot_stride_bytes > 0 && slot_stride_bytes % 16 == 0)
      << "slot_stride_bytes must be a positive multiple of 16, got " << slot_stride_bytes;
  CHECK_HOST(
      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0)
      << "Sail IPC collectives require 16-byte aligned pointers";
}

}  // namespace

template <int World, int Tiles, int Threads>
struct SailIpcAllGather {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes,
      int64_t sync_timeout_ms) {
    using namespace host;
    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
    CHECK_HOST(
        input.dtype().bits % 8 == 0 && input.dtype().lanes == 1 && output.dtype().bits % 8 == 0 &&
        output.dtype().lanes == 1)
        << "SailIpcAllGather requires byte-addressable scalar dtypes";
    const int64_t shard_bytes = input.numel() * (input.dtype().bits / 8);
    const int64_t out_bytes = output.numel() * (output.dtype().bits / 8);
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0)
        << "SailIpcAllGather shard size must be a positive multiple of 16 "
           "bytes, got "
        << shard_bytes;
    CHECK_HOST(out_bytes == World * shard_bytes)
        << "Output byte size mismatch for AllGather: got " << out_bytes << ", expected " << (World * shard_bytes);
    CHECK_HOST(World * shard_bytes <= slot_stride_bytes)
        << "SailIpcAllGather payload (" << (World * shard_bytes) << " B) exceeds workspace slot (" << slot_stride_bytes
        << " B)";
    const int64_t shard_u4 = shard_bytes / 16;
    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_allgather_kernel<World, Tiles, Threads, 128>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(shard_u4),
        slot_stride_bytes,
        max_spin_cycles);
  }
};

template <int World, int DType, int Tiles, int Threads, int Stride>
struct SailIpcReduceScatter {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes,
      int64_t sync_timeout_ms) {
    using namespace host;
    using Traits = ReduceTraits<DType>;
    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
    CHECK_HOST(
        input.dtype().code == Traits::kCode && input.dtype().bits == Traits::kBits && input.dtype().lanes == 1 &&
        output.dtype().code == Traits::kCode && output.dtype().bits == Traits::kBits && output.dtype().lanes == 1)
        << "SailIpcReduceScatter dtype mismatch";
    const int64_t shard_bytes = output.numel() * (output.dtype().bits / 8);
    const int64_t in_bytes = input.numel() * (input.dtype().bits / 8);
    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0)
        << "SailIpcReduceScatter shard size must be a positive multiple of 16 "
           "bytes, got "
        << shard_bytes;
    CHECK_HOST(in_bytes == World * shard_bytes) << "Input/output byte size mismatch for ReduceScatter: got " << in_bytes
                                                << ", expected " << (World * shard_bytes);
    CHECK_HOST(World * shard_bytes <= slot_stride_bytes)
        << "SailIpcReduceScatter payload (" << (World * shard_bytes) << " B) exceeds workspace slot ("
        << slot_stride_bytes << " B)";
    const int64_t shard_u4 = shard_bytes / 16;
    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_reduce_scatter_kernel<World, DType, Tiles, Threads, Stride>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(shard_u4),
        slot_stride_bytes,
        max_spin_cycles);
  }
};

template <int World, int DType, int Tiles, int Threads, int Stride>
struct SailIpcAllReduce {
  static void
  run(tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes,
      int64_t sync_timeout_ms) {
    using namespace host;
    using Traits = ReduceTraits<DType>;
    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
    CHECK_HOST(
        input.dtype().code == Traits::kCode && input.dtype().bits == Traits::kBits && input.dtype().lanes == 1 &&
        output.dtype().code == Traits::kCode && output.dtype().bits == Traits::kBits && output.dtype().lanes == 1)
        << "SailIpcAllReduce dtype mismatch";
    const int64_t total_bytes = input.numel() * (input.dtype().bits / 8);
    const int64_t out_bytes = output.numel() * (output.dtype().bits / 8);
    CHECK_HOST(total_bytes > 0 && total_bytes % 16 == 0)
        << "SailIpcAllReduce payload size must be a positive multiple of 16 "
           "bytes, got "
        << total_bytes;
    CHECK_HOST(out_bytes == total_bytes) << "Output byte size mismatch for AllReduce: got " << out_bytes
                                         << ", expected " << total_bytes;
    CHECK_HOST(World * total_bytes <= slot_stride_bytes)
        << "SailIpcAllReduce payload (" << (World * total_bytes) << " B) exceeds workspace slot (" << slot_stride_bytes
        << " B)";
    const int64_t total_u4 = total_bytes / 16;
    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_allreduce_kernel<World, DType, Tiles, Threads, Stride>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(total_u4),
        slot_stride_bytes,
        max_spin_cycles);
  }
};

}  // namespace sglang::sail_ipc

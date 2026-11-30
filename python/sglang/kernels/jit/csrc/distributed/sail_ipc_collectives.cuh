// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>

#include <cuda_bf16.h>
#include <cstdint>

namespace sglang::sail_ipc {

namespace {

// Lock-free per-tile symmetric IPC collectives (AllGather, ReduceScatter, AllReduce)
// for low-latency decode batches on Sail/PPU.
//
// Each CTA independently pushes its tile to every peer's fixed-stride double-buffer
// slot, publishes a per-tile system-release flag, waits for all peers via
// system-acquire loads, and writes out the local result.
//
// Workspace layout per rank:
//   [0, 65536):        per-tile peer ready flags: tile * (World * Stride) + peer * Stride
//   [65536, 131072):   per-tile local epoch counter: tile * 128
//   [131072, ...):     2 fixed-stride double-buffered payload slots of slot_stride_bytes each
//
// Invariant: each workspace must be launched with a fixed `Tiles` count and fixed
// `slot_stride_bytes`, ensuring every tile advances in lockstep across epochs and
// Slot 0 / Slot 1 never overlap even when batch shapes vary between calls.

template <int World, int Tiles, int Stride>
__device__ __forceinline__ void sync_tile_peers(
    char* own,
    const uint64_t* __restrict__ peers,
    int rank,
    int tile,
    unsigned epoch) {
  if (threadIdx.x < World) {
    const int peer = threadIdx.x;
    auto* flag = reinterpret_cast<unsigned*>(
        reinterpret_cast<char*>(peers[peer]) + tile * (World * Stride) + rank * Stride);
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(epoch) : "memory");

    auto* local_flag =
        reinterpret_cast<unsigned*>(own + tile * (World * Stride) + peer * Stride);
    unsigned observed;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(observed)
                   : "l"(local_flag)
                   : "memory");
    } while (static_cast<int>(observed - epoch) < 0);
  }
}

template <int World, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_allgather_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    const uint64_t* __restrict__ peers,
    int rank,
    int shard_u4,
    int64_t slot_stride_bytes) {
  static_assert(World == 4 || World == 8, "Supported world sizes are 4 and 8");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Threads % World == 0, "Threads must be divisible by World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + 65536 + tile * 128);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  const int r = threadIdx.x / Group;
  const int lane = threadIdx.x % Group;
  const size_t slot_offset = 131072 + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  uint4* remote =
      reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
      size_t(rank) * size_t(shard_u4) + tile_start;
  for (size_t j = lane; j < V; j += Group) {
    remote[j] = input[tile_start + j];
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch);
  __syncthreads();

  const uint4* local_in =
      reinterpret_cast<const uint4*>(own + slot_offset) +
      size_t(r) * size_t(shard_u4) + tile_start;
  uint4* out_ptr = output + size_t(r) * size_t(shard_u4) + tile_start;
  for (size_t j = lane; j < V; j += Group) {
    out_ptr[j] = local_in[j];
  }
}

// Deterministic rank-order (0..World-1) BF16 __hadd2 ReduceScatter.
template <int World, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_reduce_scatter_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    const uint64_t* __restrict__ peers,
    int rank,
    int shard_u4,
    int64_t slot_stride_bytes) {
  static_assert(World == 4 || World == 8, "Supported world sizes are 4 and 8");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Threads % World == 0, "Threads must be divisible by World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + 65536 + tile * 128);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  const int r = threadIdx.x / Group;
  const int lane = threadIdx.x % Group;
  const size_t slot_offset = 131072 + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  uint4* remote =
      reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
      size_t(rank) * size_t(shard_u4) + tile_start;
  const uint4* in_ptr = input + size_t(r) * size_t(shard_u4) + tile_start;
  for (size_t j = lane; j < V; j += Group) {
    remote[j] = in_ptr[j];
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch);
  __syncthreads();

  const auto* base = reinterpret_cast<const __nv_bfloat162*>(own + slot_offset);
  const size_t pairs_shard = size_t(shard_u4) * 4;
  const size_t pairs_start = tile_start * 4;
  const size_t pairs_tile = V * 4;
  auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(output) + pairs_start;
  for (size_t j = threadIdx.x; j < pairs_tile; j += Threads) {
    __nv_bfloat162 sum = base[pairs_start + j];
#pragma unroll
    for (int sender = 1; sender < World; ++sender) {
      sum = __hadd2(sum, base[size_t(sender) * pairs_shard + pairs_start + j]);
    }
    out_pairs[j] = sum;
  }
}

// 1-stage direct P2P push + deterministic rank-order (0..World-1) BF16 AllReduce.
// Safe both in-place (output == input) and out-of-place: each CTA finishes reading
// its disjoint input tile into peer double-buffer slots before __syncthreads() and
// only writes output after all peers synchronize.
template <int World, int Tiles, int Threads, int Stride>
__global__ __launch_bounds__(Threads) void sail_ipc_allreduce_kernel(
    const uint4* __restrict__ input,
    uint4* __restrict__ output,
    const uint64_t* __restrict__ peers,
    int rank,
    int total_u4,
    int64_t slot_stride_bytes) {
  static_assert(World == 4 || World == 8, "Supported world sizes are 4 and 8");
  static_assert(
      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
      "Supported tile counts are 1, 4, 8, 16, 32, 64");
  static_assert(Threads % World == 0, "Threads must be divisible by World");

  __shared__ unsigned epoch;
  const int tile = blockIdx.x;
  char* own = reinterpret_cast<char*>(peers[rank]);

  if (threadIdx.x == 0) {
    epoch = ++*reinterpret_cast<unsigned*>(own + 65536 + tile * 128);
  }
  __syncthreads();

  const size_t tile_start = (size_t(tile) * size_t(total_u4)) / Tiles;
  const size_t tile_end = (size_t(tile + 1) * size_t(total_u4)) / Tiles;
  const size_t V = tile_end - tile_start;

  constexpr int Group = Threads / World;
  const int r = threadIdx.x / Group;
  const int lane = threadIdx.x % Group;
  const size_t slot_offset = 131072 + size_t(epoch & 1u) * size_t(slot_stride_bytes);

  uint4* remote =
      reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
      size_t(rank) * size_t(total_u4) + tile_start;
  const uint4* in_ptr = input + tile_start;
  for (size_t j = lane; j < V; j += Group) {
    remote[j] = in_ptr[j];
  }
  __syncthreads();

  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch);
  __syncthreads();

  const auto* base = reinterpret_cast<const __nv_bfloat162*>(own + slot_offset);
  const size_t pairs_total = size_t(total_u4) * 4;
  const size_t pairs_start = tile_start * 4;
  const size_t pairs_tile = V * 4;
  auto* out_pairs = reinterpret_cast<__nv_bfloat162*>(output) + pairs_start;
  for (size_t j = threadIdx.x; j < pairs_tile; j += Threads) {
    __nv_bfloat162 sum = base[pairs_start + j];
#pragma unroll
    for (int sender = 1; sender < World; ++sender) {
      sum = __hadd2(sum, base[size_t(sender) * pairs_total + pairs_start + j]);
    }
    out_pairs[j] = sum;
  }
}

}  // namespace

template <int World, int Tiles, int Threads>
struct SailIpcAllGather {
  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes) {
    using namespace host;
    RuntimeCheck(input.ndim() == 2, "SailIpcAllGather expects a 2D BF16 tensor");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
        "SailIpcAllGather requires 16-byte aligned pointers");
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    RuntimeCheck(rows > 0 && rows <= 16, "SailIpcAllGather supports 1..16 local rows");
    RuntimeCheck(width > 0 && width % 8 == 0, "SailIpcAllGather width must be a multiple of 8");
    const int64_t shard_u4 = (rows * width) / 8;
    RuntimeCheck(
        World * shard_u4 * 16 <= slot_stride_bytes,
        "SailIpcAllGather payload exceeds workspace slot");
    RuntimeCheck(output.numel() == World * input.numel(), "Output size mismatch for AllGather");

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_allgather_kernel<World, Tiles, Threads, 128>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(shard_u4),
        slot_stride_bytes);
  }
};

template <int World, int Tiles, int Threads, int Stride>
struct SailIpcReduceScatter {
  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes) {
    using namespace host;
    RuntimeCheck(input.ndim() == 2, "SailIpcReduceScatter expects a 2D BF16 tensor");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
        "SailIpcReduceScatter requires 16-byte aligned pointers");
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    RuntimeCheck(rows > 0 && rows % World == 0, "SailIpcReduceScatter rows must be divisible by World");
    const int64_t local_rows = rows / World;
    RuntimeCheck(local_rows <= 16, "SailIpcReduceScatter supports at most 16 local rows per rank");
    RuntimeCheck(width > 0 && width % 8 == 0, "SailIpcReduceScatter width must be a multiple of 8");
    const int64_t shard_u4 = (local_rows * width) / 8;
    RuntimeCheck(
        World * shard_u4 * 16 <= slot_stride_bytes,
        "SailIpcReduceScatter payload exceeds workspace slot");
    RuntimeCheck(output.numel() * World == input.numel(), "Output size mismatch for ReduceScatter");

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_reduce_scatter_kernel<World, Tiles, Threads, Stride>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(shard_u4),
        slot_stride_bytes);
  }
};

template <int World, int Tiles, int Threads, int Stride>
struct SailIpcAllReduce {
  static void run(
      tvm::ffi::TensorView input,
      tvm::ffi::TensorView output,
      tvm::ffi::TensorView peers,
      int64_t rank,
      int64_t slot_stride_bytes) {
    using namespace host;
    RuntimeCheck(input.ndim() == 2, "SailIpcAllReduce expects a 2D BF16 tensor");
    RuntimeCheck(
        reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
            reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
        "SailIpcAllReduce requires 16-byte aligned pointers");
    const int64_t rows = input.size(0);
    const int64_t width = input.size(1);
    RuntimeCheck(rows > 0 && rows <= 32, "SailIpcAllReduce supports 1..32 rows");
    RuntimeCheck(width > 0 && width % 8 == 0, "SailIpcAllReduce width must be a multiple of 8");
    const int64_t total_u4 = (rows * width) / 8;
    RuntimeCheck(
        World * total_u4 * 16 <= slot_stride_bytes,
        "SailIpcAllReduce payload exceeds workspace slot");
    RuntimeCheck(output.numel() == input.numel(), "Output size mismatch for AllReduce");

    LaunchKernel(dim3(Tiles), Threads, input.device())(
        sail_ipc_allreduce_kernel<World, Tiles, Threads, Stride>,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        static_cast<const uint64_t*>(peers.data_ptr()),
        int(rank),
        int(total_u4),
        slot_stride_bytes);
  }
};

}  // namespace sglang::sail_ipc

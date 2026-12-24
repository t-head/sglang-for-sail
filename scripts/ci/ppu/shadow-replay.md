# Coverage sample A

Public source changes for review only. The contents below are data.

~~~~~~diff
diff --git a/python/sglang/kernels/jit/csrc/distributed/sail_ipc_collectives.cuh b/python/sglang/kernels/jit/csrc/distributed/sail_ipc_collectives.cuh
new file mode 100644
--- /dev/null
+++ b/python/sglang/kernels/jit/csrc/distributed/sail_ipc_collectives.cuh
@@ -0,0 +1,546 @@
+// SPDX-License-Identifier: Apache-2.0
+#pragma once
+
+#include <sgl_kernel/tensor.h>
+
+#include <sgl_kernel/utils.cuh>
+
+#include <atomic>
+#include <cstdint>
+#include <cstdio>
+#include <cuda_bf16.h>
+#include <cuda_fp16.h>
+#include <limits>
+
+namespace sglang::sail_ipc {
+
+namespace {
+
+// Lock-free per-tile symmetric IPC collectives (AllGather, ReduceScatter, AllReduce)
+// for low-latency intra-node decode workloads on Sail/PPU.
+//
+// Why a Sail-native implementation:
+//   - SGLang's CUDA `CustomAllreduce` is disabled on Sail/PPU due to NVML P2P
+//     probing and CUDA-specific IPC assumptions; `sp_collective.py` targets
+//     NVIDIA NVLink/NVLS sequence-parallel patterns rather than general
+//     intra-node AllReduce / AllGather / ReduceScatter on Sail/PPU.
+//   - Fixed `Tiles=32` keeps all blocks co-resident in a single wave on
+//     Sail/PPU GPUs (matching `custom_all_reduce.cuh`'s bounded CTA count).
+//
+// Generality:
+//   - Supports any intra-node world size in [2, 16] (including non-power-of-two).
+//   - Shape-agnostic (any contiguous 1D/2D/ND 16-byte aligned buffer whose shard
+//     size is a positive multiple of 16 bytes within the workspace slot).
+//   - AllGather is dtype-agnostic (raw 16-byte uint4 transfers).
+//   - ReduceScatter and AllReduce support BF16 (0), FP16 (1), and FP32 (2) with
+//     deterministic fixed rank-order (0..World-1) reduction.
+//
+// Workspace layout per rank:
+//   [0, 65536):        per-tile peer ready flags: tile * (World * Stride) + peer * Stride
+//   [65536, 131072):   per-tile local epoch counter: tile * 128
+//   [131072, ...):     2 fixed-stride double-buffered payload slots of slot_stride_bytes each
+//
+// Invariant: each workspace must be launched with a fixed `Tiles` count and fixed
+// `slot_stride_bytes`, ensuring every tile advances in lockstep across epochs and
+// Slot 0 / Slot 1 never overlap even when message sizes vary between calls.
+
+// Shared workspace layout constants (mirrored in
+// python/sglang/kernels/ops/communication/sail_ipc_collectives.py).
+static constexpr size_t kFlagRegionBytes = 65536;
+static constexpr size_t kEpochRegionBytes = 65536;
+static constexpr size_t kEpochSlotStrideBytes = 128;
+static constexpr size_t kEpochRegionOffsetBytes = kFlagRegionBytes;
+static constexpr size_t kPayloadRegionOffsetBytes = kFlagRegionBytes + kEpochRegionBytes;
+
+template <int DType>
+struct ReduceTraits;
+
+template <>
+struct ReduceTraits<0> {  // BF16 (FP32 accumulation)
+  using VecT = __nv_bfloat162;
+  using AccT = float2;
+  static constexpr int kCode = kDLBfloat;
+  static constexpr int kBits = 16;
+  static __device__ __forceinline__ AccT to_acc(VecT v) {
+    return __bfloat1622float2(v);
+  }
+  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
+    return make_float2(a.x + b.x, a.y + b.y);
+  }
+  static __device__ __forceinline__ VecT from_acc(AccT a) {
+    return __float22bfloat162_rn(a);
+  }
+};
+
+template <>
+struct ReduceTraits<1> {  // FP16 (FP32 accumulation)
+  using VecT = __half2;
+  using AccT = float2;
+  static constexpr int kCode = kDLFloat;
+  static constexpr int kBits = 16;
+  static __device__ __forceinline__ AccT to_acc(VecT v) {
+    return __half22float2(v);
+  }
+  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
+    return make_float2(a.x + b.x, a.y + b.y);
+  }
+  static __device__ __forceinline__ VecT from_acc(AccT a) {
+    return __float22half2_rn(a);
+  }
+};
+
+template <>
+struct ReduceTraits<2> {  // FP32
+  using VecT = float;
+  using AccT = float;
+  static constexpr int kCode = kDLFloat;
+  static constexpr int kBits = 32;
+  static __device__ __forceinline__ AccT to_acc(VecT v) {
+    return v;
+  }
+  static __device__ __forceinline__ AccT add(AccT a, AccT b) {
+    return a + b;
+  }
+  static __device__ __forceinline__ VecT from_acc(AccT a) {
+    return a;
+  }
+};
+
+template <int World, int Tiles, int Stride>
+__device__ __forceinline__ void sync_tile_peers(
+    char* own, const uint64_t* __restrict__ peers, int rank, int tile, unsigned epoch, int64_t max_spin_cycles) {
+  if (threadIdx.x < World) {
+    const int peer = threadIdx.x;
+    auto* flag =
+        reinterpret_cast<unsigned*>(reinterpret_cast<char*>(peers[peer]) + tile * (World * Stride) + rank * Stride);
+    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(flag), "r"(epoch) : "memory");
+
+    auto* local_flag = reinterpret_cast<unsigned*>(own + tile * (World * Stride) + peer * Stride);
+    unsigned observed;
+    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(observed) : "l"(local_flag) : "memory");
+    if (static_cast<int>(observed - epoch) < 0) {
+      const long long start_clock = max_spin_cycles > 0 ? clock64() : 0LL;
+      unsigned spin = 0;
+      bool timed_out = false;
+      do {
+        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(observed) : "l"(local_flag) : "memory");
+        if (static_cast<int>(observed - epoch) >= 0) {
+          break;
+        }
+        if (max_spin_cycles > 0 && (++spin & 0x3FFu) == 0u) {
+          if (static_cast<int64_t>(clock64() - start_clock) >= max_spin_cycles) {
+            timed_out = true;
+            break;
+          }
+        }
+      } while (true);
+      // Keep __trap() outside the spin loop so the PPU LLVM CFG annotator sees
+      // a structured loop exit.
+      if (timed_out) {
+        printf(
+            "[SailIPC] sync_tile_peers timeout: rank=%d tile=%d epoch=%u peer=%d observed=%u\n",
+            rank,
+            tile,
+            epoch,
+            peer,
+            observed);
+        __trap();
+      }
+    }
+  }
+}
+
+inline int64_t resolve_timeout_cycles(int dev_id, int64_t timeout_ms) {
+  if (timeout_ms <= 0) {
+    return 0;
+  }
+  constexpr int kMaxCachedDevices = 64;
+  constexpr int kFallbackClockKHz = 1300000;
+  static std::atomic<int> kCachedClockKHz[kMaxCachedDevices] = {};
+
+  int clock_khz = 0;
+  if (dev_id >= 0 && dev_id < kMaxCachedDevices) {
+    clock_khz = kCachedClockKHz[dev_id].load(std::memory_order_relaxed);
+    if (clock_khz <= 0) {
+      int queried = 0;
+      const cudaError_t attr_err = cudaDeviceGetAttribute(&queried, cudaDevAttrClockRate, dev_id);
+      if (attr_err != cudaSuccess || queried <= 0) {
+        if (attr_err != cudaSuccess) {
+          (void)cudaGetLastError();
+        }
+        queried = kFallbackClockKHz;
+      }
+      kCachedClockKHz[dev_id].store(queried, std::memory_order_relaxed);
+      clock_khz = queried;
+    }
+  } else {
+    const cudaError_t attr_err = cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev_id);
+    if (attr_err != cudaSuccess || clock_khz <= 0) {
+      if (attr_err != cudaSuccess) {
+        (void)cudaGetLastError();
+      }
+      clock_khz = kFallbackClockKHz;
+    }
+  }
+
+  const int64_t khz = static_cast<int64_t>(clock_khz);
+  const int64_t max_ms = std::numeric_limits<int64_t>::max() / khz;
+  return timeout_ms >= max_ms ? std::numeric_limits<int64_t>::max() : timeout_ms * khz;
+}
+
+template <int World, int Tiles, int Threads, int Stride>
+__global__ __launch_bounds__(Threads) void sail_ipc_allgather_kernel(
+    const uint4* input,
+    uint4* output,
+    const uint64_t* __restrict__ peers,
+    int rank,
+    int shard_u4,
+    int64_t slot_stride_bytes,
+    int64_t max_spin_cycles) {
+  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
+  static_assert(
+      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
+      "Supported tile counts are 1, 4, 8, 16, 32, 64");
+  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
+  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
+  static_assert(Threads >= World, "Threads must be >= World");
+
+  __shared__ unsigned epoch;
+  const int tile = blockIdx.x;
+  char* own = reinterpret_cast<char*>(peers[rank]);
+
+  if (threadIdx.x == 0) {
+    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
+  }
+  __syncthreads();
+
+  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
+  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
+  const size_t V = tile_end - tile_start;
+
+  constexpr int Group = Threads / World;
+  constexpr int ActiveThreads = Group * World;
+  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);
+
+  if (threadIdx.x < ActiveThreads) {
+    const int r = threadIdx.x / Group;
+    const int lane = threadIdx.x % Group;
+    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
+                    size_t(rank) * size_t(shard_u4) + tile_start;
+    for (size_t j = lane; j < V; j += Group) {
+      remote[j] = input[tile_start + j];
+    }
+  }
+  __syncthreads();
+
+  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
+  __syncthreads();
+
+  if (threadIdx.x < ActiveThreads) {
+    const int r = threadIdx.x / Group;
+    const int lane = threadIdx.x % Group;
+    const uint4* local_in =
+        reinterpret_cast<const uint4*>(own + slot_offset) + size_t(r) * size_t(shard_u4) + tile_start;
+    uint4* out_ptr = output + size_t(r) * size_t(shard_u4) + tile_start;
+    for (size_t j = lane; j < V; j += Group) {
+      out_ptr[j] = local_in[j];
+    }
+  }
+}
+
+// Deterministic rank-order (0..World-1) ReduceScatter for BF16 / FP16 / FP32.
+template <int World, int DType, int Tiles, int Threads, int Stride>
+__global__ __launch_bounds__(Threads) void sail_ipc_reduce_scatter_kernel(
+    const uint4* input,
+    uint4* output,
+    const uint64_t* __restrict__ peers,
+    int rank,
+    int shard_u4,
+    int64_t slot_stride_bytes,
+    int64_t max_spin_cycles) {
+  using Traits = ReduceTraits<DType>;
+  using VecT = typename Traits::VecT;
+  static_assert(sizeof(VecT) == 4, "Reduced vector unit must be 4 bytes (4 per uint4)");
+  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
+  static_assert(
+      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
+      "Supported tile counts are 1, 4, 8, 16, 32, 64");
+  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
+  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
+  static_assert(Threads >= World, "Threads must be >= World");
+
+  __shared__ unsigned epoch;
+  const int tile = blockIdx.x;
+  char* own = reinterpret_cast<char*>(peers[rank]);
+
+  if (threadIdx.x == 0) {
+    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
+  }
+  __syncthreads();
+
+  const size_t tile_start = (size_t(tile) * size_t(shard_u4)) / Tiles;
+  const size_t tile_end = (size_t(tile + 1) * size_t(shard_u4)) / Tiles;
+  const size_t V = tile_end - tile_start;
+
+  constexpr int Group = Threads / World;
+  constexpr int ActiveThreads = Group * World;
+  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);
+
+  if (threadIdx.x < ActiveThreads) {
+    const int r = threadIdx.x / Group;
+    const int lane = threadIdx.x % Group;
+    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
+                    size_t(rank) * size_t(shard_u4) + tile_start;
+    const uint4* in_ptr = input + size_t(r) * size_t(shard_u4) + tile_start;
+    for (size_t j = lane; j < V; j += Group) {
+      remote[j] = in_ptr[j];
+    }
+  }
+  __syncthreads();
+
+  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
+  __syncthreads();
+
+  const auto* base = reinterpret_cast<const VecT*>(own + slot_offset);
+  const size_t vecs_shard = size_t(shard_u4) * 4;
+  const size_t vecs_start = tile_start * 4;
+  const size_t vecs_tile = V * 4;
+  auto* out_vecs = reinterpret_cast<VecT*>(output) + vecs_start;
+  for (size_t j = threadIdx.x; j < vecs_tile; j += Threads) {
+    typename Traits::AccT sum = Traits::to_acc(base[vecs_start + j]);
+#pragma unroll
+    for (int sender = 1; sender < World; ++sender) {
+      sum = Traits::add(sum, Traits::to_acc(base[size_t(sender) * vecs_shard + vecs_start + j]));
+    }
+    out_vecs[j] = Traits::from_acc(sum);
+  }
+}
+
+// 1-stage direct P2P push + deterministic rank-order (0..World-1) AllReduce
+// for BF16 / FP16 / FP32. Safe both in-place (output == input) and
+// out-of-place: each CTA finishes copying its disjoint input tile to peer
+// double-buffer slots before __syncthreads() and only writes output after all
+// peers synchronize.
+template <int World, int DType, int Tiles, int Threads, int Stride>
+__global__ __launch_bounds__(Threads) void sail_ipc_allreduce_kernel(
+    const uint4* input,
+    uint4* output,
+    const uint64_t* __restrict__ peers,
+    int rank,
+    int total_u4,
+    int64_t slot_stride_bytes,
+    int64_t max_spin_cycles) {
+  using Traits = ReduceTraits<DType>;
+  using VecT = typename Traits::VecT;
+  static_assert(sizeof(VecT) == 4, "Reduced vector unit must be 4 bytes (4 per uint4)");
+  static_assert(World >= 2 && World <= 16, "Supported world sizes are 2..16");
+  static_assert(
+      Tiles == 1 || Tiles == 4 || Tiles == 8 || Tiles == 16 || Tiles == 32 || Tiles == 64,
+      "Supported tile counts are 1, 4, 8, 16, 32, 64");
+  static_assert(Tiles * World * Stride <= kFlagRegionBytes, "Flag region exceeds kFlagRegionBytes prefix");
+  static_assert(Tiles * kEpochSlotStrideBytes <= kEpochRegionBytes, "Epoch region exceeds kEpochRegionBytes");
+  static_assert(Threads >= World, "Threads must be >= World");
+
+  __shared__ unsigned epoch;
+  const int tile = blockIdx.x;
+  char* own = reinterpret_cast<char*>(peers[rank]);
+
+  if (threadIdx.x == 0) {
+    epoch = ++*reinterpret_cast<unsigned*>(own + kEpochRegionOffsetBytes + tile * kEpochSlotStrideBytes);
+  }
+  __syncthreads();
+
+  const size_t tile_start = (size_t(tile) * size_t(total_u4)) / Tiles;
+  const size_t tile_end = (size_t(tile + 1) * size_t(total_u4)) / Tiles;
+  const size_t V = tile_end - tile_start;
+
+  constexpr int Group = Threads / World;
+  constexpr int ActiveThreads = Group * World;
+  const size_t slot_offset = kPayloadRegionOffsetBytes + size_t(epoch & 1u) * size_t(slot_stride_bytes);
+
+  if (threadIdx.x < ActiveThreads) {
+    const int r = threadIdx.x / Group;
+    const int lane = threadIdx.x % Group;
+    uint4* remote = reinterpret_cast<uint4*>(reinterpret_cast<char*>(peers[r]) + slot_offset) +
+                    size_t(rank) * size_t(total_u4) + tile_start;
+    const uint4* in_ptr = input + tile_start;
+    for (size_t j = lane; j < V; j += Group) {
+      remote[j] = in_ptr[j];
+    }
+  }
+  __syncthreads();
+
+  sync_tile_peers<World, Tiles, Stride>(own, peers, rank, tile, epoch, max_spin_cycles);
+  __syncthreads();
+
+  const auto* base = reinterpret_cast<const VecT*>(own + slot_offset);
+  const size_t vecs_total = size_t(total_u4) * 4;
+  const size_t vecs_start = tile_start * 4;
+  const size_t vecs_tile = V * 4;
+  auto* out_vecs = reinterpret_cast<VecT*>(output) + vecs_start;
+  for (size_t j = threadIdx.x; j < vecs_tile; j += Threads) {
+    typename Traits::AccT sum = Traits::to_acc(base[vecs_start + j]);
+#pragma unroll
+    for (int sender = 1; sender < World; ++sender) {
+      sum = Traits::add(sum, Traits::to_acc(base[size_t(sender) * vecs_total + vecs_start + j]));
+    }
+    out_vecs[j] = Traits::from_acc(sum);
+  }
+}
+
+template <int World>
+inline void validate_common_args(
+    tvm::ffi::TensorView input,
+    tvm::ffi::TensorView output,
+    tvm::ffi::TensorView peers,
+    int64_t rank,
+    int64_t slot_stride_bytes) {
+  using namespace host;
+  SymbolicDevice dev;
+  dev.set_options<kDLCUDA>();
+  TensorMatcher({World}).with_dtype<int64_t>().with_device(dev).verify(peers);
+  const DLDevice expected_dev = dev.unwrap();
+  CHECK_HOST(
+      input.device().device_type == expected_dev.device_type && input.device().device_id == expected_dev.device_id)
+      << "input tensor must reside on the same CUDA device as peers";
+  CHECK_HOST(
+      output.device().device_type == expected_dev.device_type && output.device().device_id == expected_dev.device_id)
+      << "output tensor must reside on the same CUDA device as peers";
+  CHECK_HOST(input.is_contiguous() && output.is_contiguous()) << "input and output tensors must be contiguous";
+  CHECK_HOST(rank >= 0 && rank < World) << "rank " << rank << " out of range [0, " << World << ")";
+  CHECK_HOST(slot_stride_bytes > 0 && slot_stride_bytes % 16 == 0)
+      << "slot_stride_bytes must be a positive multiple of 16, got " << slot_stride_bytes;
+  CHECK_HOST(
+      reinterpret_cast<uintptr_t>(input.data_ptr()) % 16 == 0 &&
+      reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0)
+      << "Sail IPC collectives require 16-byte aligned pointers";
+}
+
+}  // namespace
+
+template <int World, int Tiles, int Threads>
+struct SailIpcAllGather {
+  static void
+  run(tvm::ffi::TensorView input,
+      tvm::ffi::TensorView output,
+      tvm::ffi::TensorView peers,
+      int64_t rank,
+      int64_t slot_stride_bytes,
+      int64_t sync_timeout_ms) {
+    using namespace host;
+    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
+    CHECK_HOST(
+        input.dtype().bits % 8 == 0 && input.dtype().lanes == 1 && output.dtype().bits % 8 == 0 &&
+        output.dtype().lanes == 1)
+        << "SailIpcAllGather requires byte-addressable scalar dtypes";
+    const int64_t shard_bytes = input.numel() * (input.dtype().bits / 8);
+    const int64_t out_bytes = output.numel() * (output.dtype().bits / 8);
+    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0)
+        << "SailIpcAllGather shard size must be a positive multiple of 16 "
+           "bytes, got "
+        << shard_bytes;
+    CHECK_HOST(out_bytes == World * shard_bytes)
+        << "Output byte size mismatch for AllGather: got " << out_bytes << ", expected " << (World * shard_bytes);
+    CHECK_HOST(World * shard_bytes <= slot_stride_bytes)
+        << "SailIpcAllGather payload (" << (World * shard_bytes) << " B) exceeds workspace slot (" << slot_stride_bytes
+        << " B)";
+    const int64_t shard_u4 = shard_bytes / 16;
+    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);
+
+    LaunchKernel(dim3(Tiles), Threads, input.device())(
+        sail_ipc_allgather_kernel<World, Tiles, Threads, 128>,
+        static_cast<const uint4*>(input.data_ptr()),
+        static_cast<uint4*>(output.data_ptr()),
+        static_cast<const uint64_t*>(peers.data_ptr()),
+        int(rank),
+        int(shard_u4),
+        slot_stride_bytes,
+        max_spin_cycles);
+  }
+};
+
+template <int World, int DType, int Tiles, int Threads, int Stride>
+struct SailIpcReduceScatter {
+  static void
+  run(tvm::ffi::TensorView input,
+      tvm::ffi::TensorView output,
+      tvm::ffi::TensorView peers,
+      int64_t rank,
+      int64_t slot_stride_bytes,
+      int64_t sync_timeout_ms) {
+    using namespace host;
+    using Traits = ReduceTraits<DType>;
+    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
+    CHECK_HOST(
+        input.dtype().code == Traits::kCode && input.dtype().bits == Traits::kBits && input.dtype().lanes == 1 &&
+        output.dtype().code == Traits::kCode && output.dtype().bits == Traits::kBits && output.dtype().lanes == 1)
+        << "SailIpcReduceScatter dtype mismatch";
+    const int64_t shard_bytes = output.numel() * (output.dtype().bits / 8);
+    const int64_t in_bytes = input.numel() * (input.dtype().bits / 8);
+    CHECK_HOST(shard_bytes > 0 && shard_bytes % 16 == 0)
+        << "SailIpcReduceScatter shard size must be a positive multiple of 16 "
+           "bytes, got "
+        << shard_bytes;
+    CHECK_HOST(in_bytes == World * shard_bytes) << "Input/output byte size mismatch for ReduceScatter: got " << in_bytes
+                                                << ", expected " << (World * shard_bytes);
+    CHECK_HOST(World * shard_bytes <= slot_stride_bytes)
+        << "SailIpcReduceScatter payload (" << (World * shard_bytes) << " B) exceeds workspace slot ("
+        << slot_stride_bytes << " B)";
+    const int64_t shard_u4 = shard_bytes / 16;
+    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);
+
+    LaunchKernel(dim3(Tiles), Threads, input.device())(
+        sail_ipc_reduce_scatter_kernel<World, DType, Tiles, Threads, Stride>,
+        static_cast<const uint4*>(input.data_ptr()),
+        static_cast<uint4*>(output.data_ptr()),
+        static_cast<const uint64_t*>(peers.data_ptr()),
+        int(rank),
+        int(shard_u4),
+        slot_stride_bytes,
+        max_spin_cycles);
+  }
+};
+
+template <int World, int DType, int Tiles, int Threads, int Stride>
+struct SailIpcAllReduce {
+  static void
+  run(tvm::ffi::TensorView input,
+      tvm::ffi::TensorView output,
+      tvm::ffi::TensorView peers,
+      int64_t rank,
+      int64_t slot_stride_bytes,
+      int64_t sync_timeout_ms) {
+    using namespace host;
+    using Traits = ReduceTraits<DType>;
+    validate_common_args<World>(input, output, peers, rank, slot_stride_bytes);
+    CHECK_HOST(
+        input.dtype().code == Traits::kCode && input.dtype().bits == Traits::kBits && input.dtype().lanes == 1 &&
+        output.dtype().code == Traits::kCode && output.dtype().bits == Traits::kBits && output.dtype().lanes == 1)
+        << "SailIpcAllReduce dtype mismatch";
+    const int64_t total_bytes = input.numel() * (input.dtype().bits / 8);
+    const int64_t out_bytes = output.numel() * (output.dtype().bits / 8);
+    CHECK_HOST(total_bytes > 0 && total_bytes % 16 == 0)
+        << "SailIpcAllReduce payload size must be a positive multiple of 16 "
+           "bytes, got "
+        << total_bytes;
+    CHECK_HOST(out_bytes == total_bytes) << "Output byte size mismatch for AllReduce: got " << out_bytes
+                                         << ", expected " << total_bytes;
+    CHECK_HOST(World * total_bytes <= slot_stride_bytes)
+        << "SailIpcAllReduce payload (" << (World * total_bytes) << " B) exceeds workspace slot (" << slot_stride_bytes
+        << " B)";
+    const int64_t total_u4 = total_bytes / 16;
+    const int64_t max_spin_cycles = resolve_timeout_cycles(input.device().device_id, sync_timeout_ms);
+
+    LaunchKernel(dim3(Tiles), Threads, input.device())(
+        sail_ipc_allreduce_kernel<World, DType, Tiles, Threads, Stride>,
+        static_cast<const uint4*>(input.data_ptr()),
+        static_cast<uint4*>(output.data_ptr()),
+        static_cast<const uint64_t*>(peers.data_ptr()),
+        int(rank),
+        int(total_u4),
+        slot_stride_bytes,
+        max_spin_cycles);
+  }
+};
+
+}  // namespace sglang::sail_ipc
diff --git a/python/sglang/kernels/ops/communication/sail_ipc_collectives.py b/python/sglang/kernels/ops/communication/sail_ipc_collectives.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/kernels/ops/communication/sail_ipc_collectives.py
@@ -0,0 +1,141 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Stateless JIT loaders for Sail/PPU lock-free symmetric IPC collectives."""
+
+from typing import Dict, Tuple
+
+import torch
+
+from sglang.kernels.jit.utils import cache_once, load_jit
+
+MIN_WORLD_SIZE = 2
+MAX_WORLD_SIZE = 16
+MAX_SHARD_BYTES = 256 * 1024  # 256 KiB per-rank shard cap for AllGather / ReduceScatter
+MAX_ALLREDUCE_BYTES = 128 * 1024  # 128 KiB crossover measured on ZW-M890P vs PCCL
+DEFAULT_TILES = 32
+# Must match kFlagRegionBytes / kEpochRegionBytes / kEpochSlotStrideBytes /
+# kPayloadRegionOffsetBytes in csrc/distributed/sail_ipc_collectives.cuh.
+FLAG_REGION_BYTES = 65536
+EPOCH_REGION_BYTES = 65536
+FLAG_SLOT_STRIDE_BYTES = 128
+FLAG_AND_EPOCH_PREFIX_BYTES = FLAG_REGION_BYTES + EPOCH_REGION_BYTES
+PRELOAD_THREADS: Tuple[int, ...] = (128, 256)
+
+REDUCE_DTYPE_TO_TAG: Dict[torch.dtype, int] = {
+    torch.bfloat16: 0,
+    torch.float16: 1,
+    torch.float32: 2,
+}
+
+
+def is_supported_world_size(world_size: int) -> bool:
+    return MIN_WORLD_SIZE <= world_size <= MAX_WORLD_SIZE
+
+
+def select_threads(shard_bytes: int) -> int:
+    """Select block thread count for a fixed-tile workspace from shard byte size."""
+    return 256 if shard_bytes >= 32768 else 128
+
+
+@cache_once
+def load_sail_ipc_allgather(
+    world_size: int, tiles: int = DEFAULT_TILES, threads: int = 128
+):
+    if not is_supported_world_size(world_size):
+        raise ValueError(
+            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
+        )
+    if (
+        tiles not in (16, 32, 64)
+        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
+        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
+    ):
+        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
+    if threads not in (128, 256, 512):
+        raise ValueError(f"Unsupported threads={threads}")
+    return load_jit(
+        "sail_ipc_allgather",
+        str(world_size),
+        str(tiles),
+        str(threads),
+        cuda_files=["distributed/sail_ipc_collectives.cuh"],
+        cuda_wrappers=[
+            (
+                "run",
+                f"sglang::sail_ipc::SailIpcAllGather<{world_size}, {tiles}, {threads}>::run",
+            )
+        ],
+    )
+
+
+@cache_once
+def load_sail_ipc_reduce_scatter(
+    world_size: int,
+    dtype_tag: int = 0,
+    tiles: int = DEFAULT_TILES,
+    threads: int = 128,
+):
+    if not is_supported_world_size(world_size):
+        raise ValueError(
+            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
+        )
+    if dtype_tag not in (0, 1, 2):
+        raise ValueError(f"Unsupported dtype_tag={dtype_tag}")
+    if (
+        tiles not in (16, 32, 64)
+        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
+        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
+    ):
+        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
+    if threads not in (128, 256, 512):
+        raise ValueError(f"Unsupported threads={threads}")
+    return load_jit(
+        "sail_ipc_reduce_scatter",
+        str(world_size),
+        str(dtype_tag),
+        str(tiles),
+        str(threads),
+        cuda_files=["distributed/sail_ipc_collectives.cuh"],
+        cuda_wrappers=[
+            (
+                "run",
+                f"sglang::sail_ipc::SailIpcReduceScatter<{world_size}, {dtype_tag}, {tiles}, {threads}, {FLAG_SLOT_STRIDE_BYTES}>::run",
+            )
+        ],
+    )
+
+
+@cache_once
+def load_sail_ipc_allreduce(
+    world_size: int,
+    dtype_tag: int = 0,
+    tiles: int = DEFAULT_TILES,
+    threads: int = 128,
+):
+    if not is_supported_world_size(world_size):
+        raise ValueError(
+            f"Unsupported world_size={world_size} (expected {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE})"
+        )
+    if dtype_tag not in (0, 1, 2):
+        raise ValueError(f"Unsupported dtype_tag={dtype_tag}")
+    if (
+        tiles not in (16, 32, 64)
+        or tiles * world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
+        or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
+    ):
+        raise ValueError(f"Unsupported tiles={tiles} for world_size={world_size}")
+    if threads not in (128, 256, 512):
+        raise ValueError(f"Unsupported threads={threads}")
+    return load_jit(
+        "sail_ipc_allreduce",
+        str(world_size),
+        str(dtype_tag),
+        str(tiles),
+        str(threads),
+        cuda_files=["distributed/sail_ipc_collectives.cuh"],
+        cuda_wrappers=[
+            (
+                "run",
+                f"sglang::sail_ipc::SailIpcAllReduce<{world_size}, {dtype_tag}, {tiles}, {threads}, {FLAG_SLOT_STRIDE_BYTES}>::run",
+            )
+        ],
+    )
diff --git a/python/sglang/srt/distributed/parallel_state.py b/python/sglang/srt/distributed/parallel_state.py
--- a/python/sglang/srt/distributed/parallel_state.py
+++ b/python/sglang/srt/distributed/parallel_state.py
@@ -75,6 +75,7 @@ from sglang.srt.utils import (
     is_mlu,
     is_musa,
     is_npu,
+    is_sail,
     is_shm_available,
     is_xpu,
 )
@@ -87,6 +88,16 @@ _is_cpu = is_cpu()
 _is_xpu = is_xpu()
 _is_musa = is_musa()
 _is_mlu = is_mlu()
+_is_sail = is_sail()
+
+
+def _get_sail_ipc_manager():
+    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import (
+        get_sail_ipc_collective_manager,
+    )
+
+    return get_sail_ipc_collective_manager()
+

 TensorMetadata = namedtuple(
     "TensorMetadata", ["device", "dtype", "size"], module=__name__
@@ -1089,12 +1100,30 @@ class GroupCoordinator:
         elif outplace_all_reduce_method == "pcie_ipc":
             return self.pcie_ipc_comm.pcie_ipc_all_reduce(input_)
         elif outplace_all_reduce_method == "pynccl":
+            if (
+                _is_sail
+                and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()
+                and not self._deterministic_collectives_enabled()
+            ):
+                out = _get_sail_ipc_manager().try_all_reduce(self, input_)
+                if out is not None:
+                    return out
             with pynccl_comm.change_state(enable=True):
                 out = pynccl_comm.outplace_all_reduce(input_)
         assert out is not None
         return out

     def _all_reduce_in_place(self, input_: torch.Tensor) -> None:
+        if (
+            _is_sail
+            and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()
+            and not self._deterministic_collectives_enabled()
+        ):
+            if (
+                _get_sail_ipc_manager().try_all_reduce(self, input_, out=input_)
+                is not None
+            ):
+                return
         pynccl_comm = self.get_available_pynccl_comm()
         torch_symm_mem_comm = self.torch_symm_mem_comm
         if pynccl_comm is not None and not pynccl_comm.disabled:
@@ -1150,6 +1179,13 @@ class GroupCoordinator:
         output: torch.Tensor,
         input: torch.Tensor,
     ) -> torch.Tensor:
+        if (
+            _is_sail
+            and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()
+            and not self._deterministic_collectives_enabled()
+        ):
+            if _get_sail_ipc_manager().try_reduce_scatter(self, output, input):
+                return output
         pynccl_comm = self.get_available_pynccl_comm()
         if pynccl_comm is not None and (
             not pynccl_comm.disabled or self.is_symmetric_memory_enabled()
@@ -1321,6 +1357,9 @@ class GroupCoordinator:
             return output

     def _all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor):
+        if _is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get():
+            if _get_sail_ipc_manager().try_all_gather(self, output, input):
+                return
         # Aiter custom all-gather (ROCm). Set SGLANG_USE_AITER_AG=0 to disable.
         # Aiter's should_custom_ag still owns shape/layout validation:
         # 16B alignment, weak-contiguous, supported topology, and per-rank
@@ -2123,8 +2162,10 @@ class GroupCoordinator:
         return tensor

     def destroy(self):
-        # Must precede destroy_process_group(): FlashInfer's workspace
-        # teardown collectives on the group it was built with.
+        # Must precede destroy_process_group(): workspace teardown collectives
+        # on the group it was built with.
+        if _is_sail:
+            _get_sail_ipc_manager().close_group(self)
         if self.pcie_ipc_comm is not None:
             self.pcie_ipc_comm.destroy()
             self.pcie_ipc_comm = None
diff --git a/python/sglang/srt/environ.py b/python/sglang/srt/environ.py
--- a/python/sglang/srt/environ.py
+++ b/python/sglang/srt/environ.py
@@ -1842,6 +1842,13 @@ class Envs:
     # See docs/references/environment_variables.
     SGLANG_ENABLE_PCIE_IPC_ALLREDUCE = EnvBool(False)
     SGLANG_PCIE_IPC_MAX_NUMEL = EnvInt(0)
+    # Lock-free symmetric IPC AllReduce / AllGather / ReduceScatter fast path
+    # for small/medium intra-node decode collectives (world_size 2..16) on Sail/PPU.
+    SGLANG_OPT_SAIL_IPC_COLLECTIVES = EnvBool(True)
+    # Bounded spin-wait timeout (milliseconds) in Sail IPC peer synchronization.
+    # Exceeding the threshold prints (rank, tile, epoch, peer, observed) and calls
+    # __trap() instead of hanging silently. Set <= 0 to disable timeout trapping.
+    SGLANG_SAIL_IPC_SYNC_TIMEOUT_MS = EnvInt(30000)

     # ===================================================================
     # RoPE cache
diff --git a/python/sglang/srt/hardware_backend/sail/sail_ipc_collectives.py b/python/sglang/srt/hardware_backend/sail/sail_ipc_collectives.py
new file mode 100644
--- /dev/null
+++ b/python/sglang/srt/hardware_backend/sail/sail_ipc_collectives.py
@@ -0,0 +1,581 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Sail/PPU Lock-Free Symmetric IPC Collective Workspace & Manager."""
+
+import ctypes
+import logging
+import socket
+import warnings
+from typing import Callable, Dict, List, Optional, Set, Tuple
+
+import torch
+import torch.distributed as dist
+
+from sglang.kernels.ops.communication.sail_ipc_collectives import (
+    DEFAULT_TILES,
+    EPOCH_REGION_BYTES,
+    FLAG_AND_EPOCH_PREFIX_BYTES,
+    FLAG_REGION_BYTES,
+    FLAG_SLOT_STRIDE_BYTES,
+    MAX_ALLREDUCE_BYTES,
+    MAX_SHARD_BYTES,
+    MAX_WORLD_SIZE,
+    MIN_WORLD_SIZE,
+    PRELOAD_THREADS,
+    REDUCE_DTYPE_TO_TAG,
+    is_supported_world_size,
+    load_sail_ipc_allgather,
+    load_sail_ipc_allreduce,
+    load_sail_ipc_reduce_scatter,
+    select_threads,
+)
+from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
+from sglang.srt.environ import envs
+from sglang.srt.runtime_context import get_resources
+from sglang.srt.utils import is_sail
+
+logger = logging.getLogger(__name__)
+_is_sail = is_sail()
+
+
+def _is_eligible_buffer(t: torch.Tensor) -> bool:
+    # Only check SPMD-invariant shape/layout properties here (never data_ptr()
+    # alignment) so ranks never diverge on backend selection; unaligned views
+    # are staged locally into 16-byte aligned CUDA allocations on demand.
+    return (
+        isinstance(t, torch.Tensor)
+        and t.is_cuda
+        and t.is_contiguous()
+        and t.nbytes > 0
+        and t.nbytes % 16 == 0
+    )
+
+
+class SailIpcWorkspace:
+    """Symmetric double-buffered IPC workspace for one (kind, group, device, stream).
+
+    Uses a fixed tile count and fixed per-slot stride so all tiles advance in
+    lockstep across epochs and Slot 0 / Slot 1 remain strictly disjoint across
+    mixed message sizes and dtypes. All preload, allocation, peer handle open,
+    and peer-pointer tensor creation steps complete with symmetric consensus
+    across ranks so a failure on one rank never deadlocks peers or leaks handles.
+    """
+
+    def __init__(
+        self,
+        cpu_group: dist.ProcessGroup,
+        max_shard_bytes: int = MAX_SHARD_BYTES,
+        tiles: int = DEFAULT_TILES,
+        device: Optional[torch.device] = None,
+        preload_fn: Optional[Callable[[], None]] = None,
+        sync_timeout_ms: Optional[int] = None,
+    ):
+        # Initialize teardown state first so __del__ never sees missing attributes
+        # if validation below raises.
+        self.closed = True
+        self.lib: Optional[CudaRTLibrary] = None
+        self.pointer = None
+        self.raw_ptrs: List[int] = []
+        self._stage_in: Optional[torch.Tensor] = None
+        self._stage_out: Optional[torch.Tensor] = None
+        self.sync_timeout_ms = sync_timeout_ms
+
+        self.group = cpu_group
+        self.world_size = dist.get_world_size(cpu_group)
+        self.rank = dist.get_rank(cpu_group)
+        if not is_supported_world_size(self.world_size):
+            raise ValueError(
+                f"SailIpcWorkspace requires world_size in {MIN_WORLD_SIZE}..{MAX_WORLD_SIZE}, "
+                f"got {self.world_size}"
+            )
+        if (
+            tiles not in (16, 32, 64)
+            or tiles * self.world_size * FLAG_SLOT_STRIDE_BYTES > FLAG_REGION_BYTES
+            or tiles * FLAG_SLOT_STRIDE_BYTES > EPOCH_REGION_BYTES
+        ):
+            raise ValueError(
+                f"Unsupported tiles={tiles} for world_size={self.world_size}"
+            )
+        if max_shard_bytes <= 0 or max_shard_bytes % 16 != 0:
+            raise ValueError(
+                f"max_shard_bytes must be a positive multiple of 16, got {max_shard_bytes}"
+            )
+
+        self.max_shard_bytes = max_shard_bytes
+        self.tiles = tiles
+        self.device = (
+            torch.device("cuda", torch.cuda.current_device())
+            if device is None
+            else torch.device(device)
+        )
+
+        # Fixed per-slot stride: world_size * max_shard_bytes (dtype- and shape-agnostic)
+        self.slot_stride_bytes = self.world_size * max_shard_bytes
+        self.workspace_bytes = FLAG_AND_EPOCH_PREFIX_BYTES + 2 * self.slot_stride_bytes
+
+        # Reject multi-node groups before JIT compilation or device allocation.
+        peer_hosts = [None] * self.world_size
+        dist.all_gather_object(peer_hosts, socket.gethostname(), group=cpu_group)
+        if len(set(peer_hosts)) != 1:
+            raise RuntimeError(
+                "SailIpcWorkspace requires all ranks to reside on the same node"
+            )
+
+        opened_peer_ptrs: List[int] = []
+        try:
+            with torch.cuda.device(self.device):
+                local_err: Optional[str] = None
+                handle = None
+                try:
+                    self.lib = CudaRTLibrary()
+                    if preload_fn is not None:
+                        preload_fn()
+                    self.pointer = self.lib.cudaMalloc(self.workspace_bytes)
+                    self.lib.cudaMemset(self.pointer, 0, self.workspace_bytes)
+                    # Preallocate 256B-aligned staging buffers outside capture
+                    # so unaligned views require zero allocations during CUDA
+                    # Graph capture.
+                    self._stage_in = torch.empty(
+                        self.slot_stride_bytes, dtype=torch.uint8, device=self.device
+                    )
+                    self._stage_out = torch.empty(
+                        self.slot_stride_bytes, dtype=torch.uint8, device=self.device
+                    )
+                    # Ensure asynchronous default-stream zeroing of flags/epochs
+                    # completes before publishing IPC handles to peers.
+                    torch.cuda.default_stream(self.device).synchronize()
+                    handle = self.lib.cudaIpcGetMemHandle(self.pointer)
+                except Exception as exc:
+                    local_err = str(exc)
+
+                peer_info = [None] * self.world_size
+                dist.all_gather_object(
+                    peer_info,
+                    (local_err, handle),
+                    group=cpu_group,
+                )
+
+                # Reject preload/allocation failures symmetrically on every rank.
+                alloc_errors = [err for err, _ in peer_info if err is not None]
+                if alloc_errors:
+                    raise RuntimeError(
+                        f"SailIpcWorkspace initialization failed on peer: {alloc_errors[0]}"
+                    )
+
+                # Open peer IPC handles and build the device peer-pointer table inside
+                # the same guarded block so any failure rolls back symmetrically across ranks.
+                open_err: Optional[str] = None
+                raw_ptrs: List[int] = []
+                peers_tensor: Optional[torch.Tensor] = None
+                try:
+                    for i, (_, h) in enumerate(peer_info):
+                        if i == self.rank:
+                            raw_ptrs.append(self.pointer.value)
+                        else:
+                            ptr_val = self.lib.cudaIpcOpenMemHandle(h).value
+                            opened_peer_ptrs.append(ptr_val)
+                            raw_ptrs.append(ptr_val)
+                    peers_tensor = torch.tensor(
+                        raw_ptrs, dtype=torch.int64, device=self.device
+                    )
+                except Exception as exc:
+                    open_err = str(exc)
+
+                open_errors = [None] * self.world_size
+                dist.all_gather_object(open_errors, open_err, group=cpu_group)
+                first_open_err = next((e for e in open_errors if e is not None), None)
+                if first_open_err is not None:
+                    try:
+                        self._close_peer_ptrs(opened_peer_ptrs)
+                    finally:
+                        opened_peer_ptrs.clear()
+                        dist.barrier(group=cpu_group)
+                        if self.pointer is not None:
+                            self.lib.cudaFree(self.pointer)
+                            self.pointer = None
+                    raise RuntimeError(
+                        f"SailIpcWorkspace failed to initialize IPC peers: {first_open_err}"
+                    )
+
+                self.raw_ptrs = raw_ptrs
+                self.peers = peers_tensor
+            dist.barrier(group=cpu_group)
+            self.closed = False
+        except Exception:
+            # Safety net for unexpected transport/collective exceptions (e.g. Gloo timeout)
+            # where the symmetric rollback above did not run.
+            self._stage_in = None
+            self._stage_out = None
+            if self.lib is not None and (opened_peer_ptrs or self.pointer is not None):
+                with torch.cuda.device(self.device):
+                    if opened_peer_ptrs:
+                        try:
+                            self._close_peer_ptrs(opened_peer_ptrs)
+                        except Exception:
+                            pass
+                        opened_peer_ptrs.clear()
+                    if self.pointer is not None:
+                        try:
+                            self.lib.cudaFree(self.pointer)
+                        except Exception:
+                            pass
+                        self.pointer = None
+            raise
+
+    def _close_peer_ptrs(self, ptrs: List[int]) -> None:
+        close_fn = self.lib.lib.cudaIpcCloseMemHandle
+        close_fn.restype = ctypes.c_int
+        close_fn.argtypes = [ctypes.c_void_p]
+        errors: List[Exception] = []
+        for ptr in ptrs:
+            try:
+                self.lib.CUDART_CHECK(close_fn(ctypes.c_void_p(ptr)))
+            except Exception as exc:
+                errors.append(exc)
+        if errors:
+            raise errors[0]
+
+    def stage_input(self, t: torch.Tensor) -> torch.Tensor:
+        if t.data_ptr() % 16 == 0:
+            return t
+        buf = self._stage_in[: t.nbytes].view(t.dtype).view(t.shape)
+        buf.copy_(t)
+        return buf
+
+    def stage_output(self, t: torch.Tensor) -> Tuple[torch.Tensor, bool]:
+        if t.data_ptr() % 16 == 0:
+            return t, False
+        return self._stage_out[: t.nbytes].view(t.dtype).view(t.shape), True
+
+    def _sync_timeout_ms(self) -> int:
+        if self.sync_timeout_ms is not None:
+            return int(self.sync_timeout_ms)
+        return int(envs.SGLANG_SAIL_IPC_SYNC_TIMEOUT_MS.get())
+
+    def all_gather(self, output: torch.Tensor, input_: torch.Tensor) -> None:
+        threads = select_threads(input_.nbytes)
+        mod = load_sail_ipc_allgather(self.world_size, self.tiles, threads)
+        mod.run(
+            input_,
+            output,
+            self.peers,
+            self.rank,
+            self.slot_stride_bytes,
+            self._sync_timeout_ms(),
+        )
+
+    def reduce_scatter(self, output: torch.Tensor, input_: torch.Tensor) -> None:
+        dtype_tag = REDUCE_DTYPE_TO_TAG[output.dtype]
+        threads = select_threads(output.nbytes)
+        mod = load_sail_ipc_reduce_scatter(
+            self.world_size, dtype_tag, self.tiles, threads
+        )
+        mod.run(
+            input_,
+            output,
+            self.peers,
+            self.rank,
+            self.slot_stride_bytes,
+            self._sync_timeout_ms(),
+        )
+
+    def all_reduce(self, output: torch.Tensor, input_: torch.Tensor) -> None:
+        dtype_tag = REDUCE_DTYPE_TO_TAG[input_.dtype]
+        threads = select_threads(input_.nbytes)
+        mod = load_sail_ipc_allreduce(self.world_size, dtype_tag, self.tiles, threads)
+        mod.run(
+            input_,
+            output,
+            self.peers,
+            self.rank,
+            self.slot_stride_bytes,
+            self._sync_timeout_ms(),
+        )
+
+    def close(self) -> None:
+        if self.closed:
+            return
+        self.closed = True
+        self._stage_in = None
+        self._stage_out = None
+        errors: List[Exception] = []
+        with torch.cuda.device(self.device):
+            try:
+                torch.cuda.synchronize(self.device)
+            except Exception as exc:
+                # Record async CUDA error without skipping the collective barrier
+                # so healthy peers never hang waiting in teardown.
+                errors.append(exc)
+            dist.barrier(group=self.group)
+            peer_ptrs = [p for i, p in enumerate(self.raw_ptrs) if i != self.rank]
+            try:
+                if peer_ptrs:
+                    self._close_peer_ptrs(peer_ptrs)
+            except Exception as exc:
+                errors.append(exc)
+            finally:
+                dist.barrier(group=self.group)
+                if self.pointer is not None and self.lib is not None:
+                    try:
+                        self.lib.cudaFree(self.pointer)
+                    except Exception as exc:
+                        errors.append(exc)
+                    finally:
+                        self.pointer = None
+        if errors:
+            raise errors[0]
+
+    def __del__(self):
+        # Never call collective barriers inside GC; explicit close() handles teardown.
+        if not self.closed and warnings is not None:
+            warnings.warn(
+                "SailIpcWorkspace was garbage collected without being explicitly closed. "
+                "This can leak CUDA memory and IPC handles.",
+                ResourceWarning,
+                stacklevel=2,
+            )
+
+
+class SailIpcCollectiveManager:
+    """Manages per-(kind, group, device, stream) Sail IPC workspaces.
+
+    General across intra-node world sizes (2..16), tensor dimensions (1D/2D/ND),
+    and dtypes (AllGather: any dtype; ReduceScatter / AllReduce: BF16/FP16/FP32).
+    Safe with CUDA graph capture: never allocates, exchanges IPC handles, or
+    triggers JIT compilation while a stream is capturing.
+
+    SPMD & stream invariants (matching CustomAllreduce / pcie_ipc_comm / aiter):
+    Workspaces are keyed by ``(kind, group, device, stream)``. During SGLang's
+    execution, a CUDA graph captured on a dedicated capture stream binds to that
+    capture stream's workspace (``W_cap``), while eager collectives use the
+    forward stream's workspace (``W_fwd``); ``full_cuda_graph_backend.replay()``
+    then replays the captured graph on the current forward stream, interleaved
+    with eager collectives (including breakable CUDA graph replay). Correctness
+    therefore relies on:
+
+    1. All ranks in the collective group invoking collectives symmetrically with
+       matching shapes, dtypes, and identical graph-vs-eager (and graph-variant)
+       decisions on every step; and
+    2. Kernels bound to ``W_cap`` and ``W_fwd`` never executing concurrently on
+       the same rank (ensured by issuing both graph replays and eager calls on
+       the same forward stream).
+
+    Local eligibility checks therefore avoid costly hot-path CPU barriers, while
+    asymmetric non-16-byte-aligned views are staged locally into preallocated
+    workspace buffers without allocating inside CUDA graph capture.
+    """
+
+    def __init__(
+        self,
+        max_shard_bytes: int = MAX_SHARD_BYTES,
+        max_allreduce_bytes: int = MAX_ALLREDUCE_BYTES,
+        tiles: int = DEFAULT_TILES,
+    ):
+        self.max_shard_bytes = max_shard_bytes
+        self.max_allreduce_bytes = max_allreduce_bytes
+        self.tiles = tiles
+        self._workspaces: Dict[Tuple[str, int, int, int], SailIpcWorkspace] = {}
+        self._disabled_groups: Set[int] = set()
+
+    def _load_kernel(
+        self, kind: str, world_size: int, dtype_tag: int, threads: int
+    ) -> None:
+        if kind == "all_gather":
+            load_sail_ipc_allgather(world_size, self.tiles, threads)
+        elif kind == "reduce_scatter":
+            load_sail_ipc_reduce_scatter(world_size, dtype_tag, self.tiles, threads)
+        elif kind == "all_reduce":
+            load_sail_ipc_allreduce(world_size, dtype_tag, self.tiles, threads)
+        else:
+            raise ValueError(f"Unknown collective kind={kind}")
+
+    def _preload_workspace_kernels(self, kind: str, world_size: int) -> None:
+        from functools import partial
+
+        from sglang.kernels.jit.utils.compile.parallel import parallel_compile
+
+        # Concurrently compile every supported dtype and thread tier during
+        # symmetric workspace initialization so all ranks are guaranteed ready
+        # without hot-path CPU consensus barriers.
+        dtype_tags = (-1,) if kind == "all_gather" else REDUCE_DTYPE_TO_TAG.values()
+        parallel_compile(
+            partial(self._load_kernel, kind, world_size, dtype_tag, threads)
+            for dtype_tag in dtype_tags
+            for threads in PRELOAD_THREADS
+        )
+
+    def _get_workspace(
+        self, kind: str, group, device: torch.device
+    ) -> Optional[SailIpcWorkspace]:
+        group_id = id(group)
+        if group_id in self._disabled_groups:
+            return None
+        cpu_group = group.cpu_group
+        if cpu_group is None:
+            return None
+        world_size = group.world_size
+        if not is_supported_world_size(world_size):
+            return None
+        device_idx = (
+            device.index if device.index is not None else torch.cuda.current_device()
+        )
+        stream_id = int(torch.cuda.current_stream(device).cuda_stream)
+        key = (kind, group_id, device_idx, stream_id)
+        ws = self._workspaces.get(key)
+        if ws is not None and not ws.closed:
+            return ws
+        # Never open IPC handles or compile kernels during CUDA graph capture.
+        if torch.cuda.is_current_stream_capturing():
+            return None
+        try:
+            max_bytes = (
+                self.max_allreduce_bytes
+                if kind == "all_reduce"
+                else self.max_shard_bytes
+            )
+            ws = SailIpcWorkspace(
+                cpu_group=cpu_group,
+                max_shard_bytes=max_bytes,
+                tiles=self.tiles,
+                device=device,
+                preload_fn=lambda: self._preload_workspace_kernels(kind, world_size),
+            )
+            self._workspaces[key] = ws
+            return ws
+        except Exception as exc:
+            logger.warning(
+                "Sail IPC collective (%s) unavailable for group world=%d, falling back to PCCL: %s",
+                kind,
+                world_size,
+                exc,
+            )
+            self._disabled_groups.add(group_id)
+            return None
+
+    def try_all_gather(self, group, output: torch.Tensor, input_: torch.Tensor) -> bool:
+        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
+            return False
+        world_size = group.world_size
+        if not is_supported_world_size(world_size):
+            return False
+        if not (
+            _is_eligible_buffer(input_)
+            and _is_eligible_buffer(output)
+            and input_.device == output.device
+            and input_.nbytes <= self.max_shard_bytes
+            and output.nbytes == world_size * input_.nbytes
+        ):
+            return False
+        ws = self._get_workspace("all_gather", group, input_.device)
+        if ws is None:
+            return False
+        in_buf = ws.stage_input(input_)
+        out_buf, staged_out = ws.stage_output(output)
+        ws.all_gather(out_buf, in_buf)
+        if staged_out:
+            output.copy_(out_buf)
+        return True
+
+    def try_reduce_scatter(
+        self, group, output: torch.Tensor, input_: torch.Tensor
+    ) -> bool:
+        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
+            return False
+        world_size = group.world_size
+        if not is_supported_world_size(world_size):
+            return False
+        if not (
+            _is_eligible_buffer(input_)
+            and _is_eligible_buffer(output)
+            and input_.dtype == output.dtype
+            and input_.device == output.device
+            and output.nbytes <= self.max_shard_bytes
+            and input_.nbytes == world_size * output.nbytes
+        ):
+            return False
+        if input_.dtype not in REDUCE_DTYPE_TO_TAG:
+            return False
+        ws = self._get_workspace("reduce_scatter", group, input_.device)
+        if ws is None:
+            return False
+        in_buf = ws.stage_input(input_)
+        out_buf, staged_out = ws.stage_output(output)
+        ws.reduce_scatter(out_buf, in_buf)
+        if staged_out:
+            output.copy_(out_buf)
+        return True
+
+    def try_all_reduce(
+        self, group, input_: torch.Tensor, out: Optional[torch.Tensor] = None
+    ) -> Optional[torch.Tensor]:
+        if not (_is_sail and envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()):
+            return None
+        world_size = group.world_size
+        if not is_supported_world_size(world_size):
+            return None
+        if not (
+            _is_eligible_buffer(input_) and input_.nbytes <= self.max_allreduce_bytes
+        ):
+            return None
+        if input_.dtype not in REDUCE_DTYPE_TO_TAG:
+            return None
+        if out is not None and not (
+            _is_eligible_buffer(out)
+            and out.shape == input_.shape
+            and out.dtype == input_.dtype
+            and out.device == input_.device
+        ):
+            return None
+        ws = self._get_workspace("all_reduce", group, input_.device)
+        if ws is None:
+            return None
+        in_buf = ws.stage_input(input_)
+        if out is None:
+            result = torch.empty_like(input_)
+            ws.all_reduce(result, in_buf)
+            return result
+        out_buf, staged_out = ws.stage_output(out)
+        ws.all_reduce(out_buf, in_buf)
+        if staged_out:
+            out.copy_(out_buf)
+        return out
+
+    def has_open_workspaces(self) -> bool:
+        return any(not ws.closed for ws in self._workspaces.values())
+
+    def close_group(self, group) -> None:
+        group_id = id(group)
+        # Drain all workspaces in SPMD creation order before propagating errors
+        # so peers never deadlock waiting at a subsequent workspace's barrier.
+        keys = [k for k in self._workspaces if k[1] == group_id]
+        errors: List[Exception] = []
+        for key in keys:
+            ws = self._workspaces.pop(key)
+            try:
+                ws.close()
+            except Exception as exc:
+                errors.append(exc)
+        self._disabled_groups.discard(group_id)
+        if errors:
+            raise errors[0]
+
+    def close_all(self) -> None:
+        keys = list(self._workspaces.keys())
+        errors: List[Exception] = []
+        for key in keys:
+            ws = self._workspaces.pop(key)
+            try:
+                ws.close()
+            except Exception as exc:
+                errors.append(exc)
+        self._disabled_groups.clear()
+        if errors:
+            raise errors[0]
+
+
+def get_sail_ipc_collective_manager() -> SailIpcCollectiveManager:
+    resources = get_resources()
+    manager = resources.sail_ipc_collective_manager
+    if manager is None:
+        manager = SailIpcCollectiveManager()
+        resources.sail_ipc_collective_manager = manager
+    return manager
diff --git a/python/sglang/srt/runtime_context.py b/python/sglang/srt/runtime_context.py
--- a/python/sglang/srt/runtime_context.py
+++ b/python/sglang/srt/runtime_context.py
@@ -684,6 +684,9 @@ class Resources(_FlagGroupBase):
     tcp_store: Any = None
     # Trace verbosity; the accessor seeds it lazily from SGLANG_TRACE_LEVEL.
     trace_level: Any = None
+    # Sail/PPU lock-free symmetric IPC collective manager (created lazily by
+    # hardware_backend.sail.sail_ipc_collectives).
+    sail_ipc_collective_manager: Any = None


 class LoRABatchLayout(Enum):
@@ -1778,6 +1781,12 @@ def reset_context() -> None:

     Used for test teardown and runtime lifecycle reset.
     """
+    sail_ipc_manager = _CONTEXT.resources.sail_ipc_collective_manager
+    if sail_ipc_manager is not None and sail_ipc_manager.has_open_workspaces():
+        raise RuntimeError(
+            "Cannot reset_context() while Sail IPC workspaces remain open; "
+            "destroy process groups or call sail_ipc_collective_manager.close_all() first."
+        )
     _CONTEXT._server_args = None
     _CONTEXT._config_bags = None
     _CONTEXT._overrides_log = []
diff --git a/scripts/ci/ppu/recipe_container.sh b/scripts/ci/ppu/recipe_container.sh
--- a/scripts/ci/ppu/recipe_container.sh
+++ b/scripts/ci/ppu/recipe_container.sh
@@ -134,6 +134,7 @@ Path(sys.argv[1]).write_text(json.dumps(versions, sort_keys=True) + "\n", encodi
 PY
 # Reuse the Recipe allocation before loading model weights; keep logs private.
 python3 -I -B - "$source_dir" "$artifact_dir" <<'PY'
+import re
 import subprocess
 import sys
 from pathlib import Path
@@ -159,6 +160,26 @@ if torch.cuda.get_device_capability() == (8, 0) and torch.cuda.device_count() >=
         raise SystemExit(result.returncode)
     if "Test Summary: 1/1 passed" not in result.stdout.splitlines():
         raise SystemExit("SM80 INT8 MegaMoE suite did not execute its registered test")
+
+if torch.cuda.is_available() and torch.cuda.device_count() >= 4:
+    result = subprocess.run(
+        [
+            sys.executable,
+            "-I", "-B", str(Path(sys.argv[1]) / "test/run_suite.py"),
+            "--hw", "ppu",
+            "--suite", "extra-test-4-gpu-ppu",
+            "--timeout-per-file", "1200",
+        ],
+        stdout=subprocess.PIPE,
+        stderr=subprocess.STDOUT,
+        text=True,
+    )
+    Path(sys.argv[2], "extra-test-4-gpu-ppu.log").write_text(result.stdout, encoding="utf-8")
+    print(result.stdout, end="", flush=True)
+    if result.returncode:
+        raise SystemExit(result.returncode)
+    if not re.search(r"^Test Summary: ([1-9][0-9]*)/\1 passed$", result.stdout, re.MULTILINE):
+        raise SystemExit("4-GPU PPU suite did not execute its registered tests")
 PY
 if [[ "${2:-}" == unit_test ]]; then
     case "${PPU_CI_BOARD:?}:$MODEL_KEY" in
diff --git a/test/manual/kernels/bench_sail_ipc_collectives.py b/test/manual/kernels/bench_sail_ipc_collectives.py
new file mode 100644
--- /dev/null
+++ b/test/manual/kernels/bench_sail_ipc_collectives.py
@@ -0,0 +1,170 @@
+# SPDX-License-Identifier: Apache-2.0
+"""Manual paired A/B latency microbenchmark: PCCL vs Sail Lock-Free IPC collectives."""
+
+import argparse
+import os
+import time
+
+import torch
+import torch.distributed as dist
+import torch.multiprocessing as mp
+
+
+def _worker_bench(rank: int, world_size: int, port: int, iters: int):
+    os.environ["MASTER_ADDR"] = "127.0.0.1"
+    os.environ["MASTER_PORT"] = str(port)
+    os.environ["RANK"] = str(rank)
+    os.environ["WORLD_SIZE"] = str(world_size)
+
+    torch.cuda.set_device(rank)
+    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
+    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
+
+    from sglang.kernels.ops.communication.sail_ipc_collectives import (
+        DEFAULT_TILES,
+        MAX_ALLREDUCE_BYTES,
+        PRELOAD_THREADS,
+        load_sail_ipc_allgather,
+        load_sail_ipc_allreduce,
+        load_sail_ipc_reduce_scatter,
+    )
+    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import SailIpcWorkspace
+
+    for threads in PRELOAD_THREADS:
+        load_sail_ipc_allgather(world_size, DEFAULT_TILES, threads)
+        load_sail_ipc_reduce_scatter(world_size, 0, DEFAULT_TILES, threads)
+        load_sail_ipc_allreduce(world_size, 0, DEFAULT_TILES, threads)
+
+    ws_ag = SailIpcWorkspace(cpu_group=cpu_group)
+    ws_rs = SailIpcWorkspace(cpu_group=cpu_group)
+    ws_ar = SailIpcWorkspace(cpu_group=cpu_group, max_shard_bytes=MAX_ALLREDUCE_BYTES)
+
+    try:
+        if rank == 0:
+            print(
+                f"\n=== Sail IPC TP{world_size} A/B Benchmark (PCCL vs Sail Lock-Free IPC) ===",
+                flush=True,
+            )
+            print(
+                f"{'Op & Shape':<32} {'PCCL(us)':>10} {'IPC(us)':>10} {'Speedup':>9} {'90x_save(ms)':>13}",
+                flush=True,
+            )
+        for hidden_size in (4096, 6144):
+            for local_rows in (1, 2, 4, 8):
+                x_ag = torch.randn(
+                    (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
+                )
+                o_ag = torch.empty(
+                    (world_size * local_rows, hidden_size),
+                    dtype=torch.bfloat16,
+                    device="cuda",
+                )
+                for _ in range(10):
+                    dist.all_gather_into_tensor(o_ag, x_ag)
+                    ws_ag.all_gather(o_ag, x_ag)
+                torch.cuda.synchronize()
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    dist.all_gather_into_tensor(o_ag, x_ag)
+                torch.cuda.synchronize()
+                t_pccl = (time.perf_counter() - t0) * 1e6 / iters
+
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    ws_ag.all_gather(o_ag, x_ag)
+                torch.cuda.synchronize()
+                t_ipc = (time.perf_counter() - t0) * 1e6 / iters
+                if rank == 0:
+                    save = (t_pccl - t_ipc) * 90 / 1000.0
+                    print(
+                        f"AllGather     H={hidden_size} B={world_size * local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
+                        flush=True,
+                    )
+
+                x_rs = torch.randn(
+                    (world_size * local_rows, hidden_size),
+                    dtype=torch.bfloat16,
+                    device="cuda",
+                )
+                o_rs = torch.empty(
+                    (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
+                )
+                for _ in range(10):
+                    dist.reduce_scatter_tensor(o_rs, x_rs)
+                    ws_rs.reduce_scatter(o_rs, x_rs)
+                torch.cuda.synchronize()
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    dist.reduce_scatter_tensor(o_rs, x_rs)
+                torch.cuda.synchronize()
+                t_pccl = (time.perf_counter() - t0) * 1e6 / iters
+
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    ws_rs.reduce_scatter(o_rs, x_rs)
+                torch.cuda.synchronize()
+                t_ipc = (time.perf_counter() - t0) * 1e6 / iters
+                if rank == 0:
+                    save = (t_pccl - t_ipc) * 90 / 1000.0
+                    print(
+                        f"ReduceScatter H={hidden_size} B={world_size * local_rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
+                        flush=True,
+                    )
+
+            for rows in (1, 2, 4, 8, 16):
+                if rows * hidden_size * 2 > MAX_ALLREDUCE_BYTES:
+                    continue
+                x_ar = torch.randn(
+                    (rows, hidden_size), dtype=torch.bfloat16, device="cuda"
+                )
+                o_ar = torch.empty_like(x_ar)
+                for _ in range(10):
+                    dist.all_reduce(x_ar)
+                    ws_ar.all_reduce(o_ar, x_ar)
+                torch.cuda.synchronize()
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    dist.all_reduce(x_ar)
+                torch.cuda.synchronize()
+                t_pccl = (time.perf_counter() - t0) * 1e6 / iters
+
+                dist.barrier(group=cpu_group)
+                t0 = time.perf_counter()
+                for _ in range(iters):
+                    ws_ar.all_reduce(o_ar, x_ar)
+                torch.cuda.synchronize()
+                t_ipc = (time.perf_counter() - t0) * 1e6 / iters
+                if rank == 0:
+                    save = (t_pccl - t_ipc) * 90 / 1000.0
+                    print(
+                        f"AllReduce     H={hidden_size} B={rows:<3}   {t_pccl:10.2f} {t_ipc:10.2f} {t_pccl / t_ipc:8.2f}x {save:12.3f}ms",
+                        flush=True,
+                    )
+    finally:
+        ws_ag.close()
+        ws_rs.close()
+        ws_ar.close()
+        dist.destroy_process_group()
+
+
+def main():
+    parser = argparse.ArgumentParser()
+    parser.add_argument("--world-size", type=int, default=4)
+    parser.add_argument("--port", type=int, default=29549)
+    parser.add_argument("--iters", type=int, default=200)
+    args = parser.parse_args()
+    mp.spawn(
+        _worker_bench,
+        args=(args.world_size, args.port, args.iters),
+        nprocs=args.world_size,
+        join=True,
+    )
+
+
+if __name__ == "__main__":
+    main()
diff --git a/test/registered/kernels/ops/communication/test_sail_ipc_collectives.py b/test/registered/kernels/ops/communication/test_sail_ipc_collectives.py
new file mode 100644
--- /dev/null
+++ b/test/registered/kernels/ops/communication/test_sail_ipc_collectives.py
@@ -0,0 +1,873 @@
+# SPDX-License-Identifier: Apache-2.0
+import os
+import unittest
+from types import SimpleNamespace
+
+import torch
+import torch.distributed as dist
+import torch.multiprocessing as mp
+
+from sglang.srt.utils import is_sail
+from sglang.test.ci.ci_register import register_ppu_ci
+from sglang.test.test_utils import CustomTestCase
+
+register_ppu_ci(
+    est_time=180,
+    suite="extra-test-4-gpu-ppu",
+)
+
+
+def _rank_order_sum_ref(
+    local_input: torch.Tensor, world_size: int, group=None
+) -> torch.Tensor:
+    """Compute exact rank-order (0..world_size-1) FP32-accumulated SUM reference."""
+    gathered = [torch.empty_like(local_input) for _ in range(world_size)]
+    dist.all_gather(gathered, local_input, group=group)
+    acc = gathered[0].float()
+    for peer_input in gathered[1:]:
+        acc = acc + peer_input.float()
+    return acc.to(local_input.dtype)
+
+
+def _rank_order_reduce_scatter_ref(
+    local_input: torch.Tensor, rank: int, world_size: int, group=None
+) -> torch.Tensor:
+    """Compute exact rank-order (0..world_size-1) FP32-accumulated ReduceScatter shard."""
+    shard_rows = local_input.shape[0] // world_size
+    local_sum = _rank_order_sum_ref(local_input, world_size, group=group)
+    return local_sum[rank * shard_rows : (rank + 1) * shard_rows].contiguous()
+
+
+def _worker_verify(rank: int, world_size: int, port: int):
+    os.environ["MASTER_ADDR"] = "127.0.0.1"
+    os.environ["MASTER_PORT"] = str(port)
+    os.environ["RANK"] = str(rank)
+    os.environ["WORLD_SIZE"] = str(world_size)
+
+    torch.cuda.set_device(rank)
+    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
+    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
+
+    from sglang.kernels.ops.communication.sail_ipc_collectives import (
+        DEFAULT_TILES,
+        MAX_ALLREDUCE_BYTES,
+        PRELOAD_THREADS,
+        REDUCE_DTYPE_TO_TAG,
+        load_sail_ipc_allgather,
+        load_sail_ipc_allreduce,
+        load_sail_ipc_reduce_scatter,
+    )
+    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import (
+        SailIpcCollectiveManager,
+        SailIpcWorkspace,
+    )
+
+    for threads in PRELOAD_THREADS:
+        load_sail_ipc_allgather(world_size, DEFAULT_TILES, threads)
+        for dtype_tag in REDUCE_DTYPE_TO_TAG.values():
+            load_sail_ipc_reduce_scatter(world_size, dtype_tag, DEFAULT_TILES, threads)
+            load_sail_ipc_allreduce(world_size, dtype_tag, DEFAULT_TILES, threads)
+
+    ws_ag = SailIpcWorkspace(cpu_group=cpu_group)
+    ws_rs = SailIpcWorkspace(cpu_group=cpu_group)
+    ws_ar = SailIpcWorkspace(cpu_group=cpu_group, max_shard_bytes=MAX_ALLREDUCE_BYTES)
+    manager = SailIpcCollectiveManager()
+    group_stub = SimpleNamespace(cpu_group=cpu_group, world_size=world_size)
+
+    try:
+        # 1. Verify dtype- & shape-agnostic AllGather (1D/2D/3D, H>8192, tiny 16B, BF16/FP16/FP32/INT8)
+        ag_cases = [
+            ((8,), torch.bfloat16),  # tiny 16-byte tensor (shard_u4 = 1 < Tiles)
+            ((1024,), torch.float32),  # 1D FP32
+            ((2, 16384), torch.bfloat16),  # wide hidden_size > 8192
+            ((4, 6144), torch.float16),  # 2D FP16
+            ((2, 4, 2048), torch.bfloat16),  # 3D BF16
+            ((16, 4096), torch.int8),  # 2D INT8
+        ]
+        for shape, dtype in ag_cases:
+            torch.manual_seed(1000 + rank * 37 + len(shape))
+            if dtype == torch.int8:
+                x = torch.randint(-120, 120, shape, dtype=dtype, device="cuda")
+            else:
+                x = torch.randn(shape, dtype=dtype, device="cuda")
+            out_shape = (world_size * shape[0],) + shape[1:]
+            ref = torch.empty(out_shape, dtype=dtype, device="cuda")
+            out = torch.empty_like(ref)
+            dist.all_gather_into_tensor(ref, x)
+            torch.cuda.synchronize()
+            dist.barrier(group=cpu_group)
+
+            ws_ag.all_gather(out, x)
+            torch.cuda.synchronize()
+            assert torch.equal(ref.view(torch.uint8), out.view(torch.uint8)), (
+                f"AllGather mismatch world={world_size} rank={rank} shape={shape} dtype={dtype}"
+            )
+
+        # 2. Verify ReduceScatter across BF16 / FP16 / FP32 and 1D / 2D / 3D shapes
+        rs_cases = [
+            ((8,), torch.bfloat16),
+            ((1, 4096), torch.bfloat16),
+            ((4, 6144), torch.float16),
+            ((2, 4096), torch.float32),
+            ((2, 16384), torch.bfloat16),
+            ((2, 2, 2048), torch.bfloat16),
+        ]
+        for local_shape, dtype in rs_cases:
+            torch.manual_seed(2000 + rank * 41 + len(local_shape))
+            in_shape = (world_size * local_shape[0],) + local_shape[1:]
+            x = torch.randn(in_shape, dtype=dtype, device="cuda") * 0.25
+            ref = torch.empty(local_shape, dtype=dtype, device="cuda")
+            out_rs = torch.empty_like(ref)
+            dist.reduce_scatter_tensor(ref, x)
+            torch.cuda.synchronize()
+            dist.barrier(group=cpu_group)
+
+            ws_rs.reduce_scatter(out_rs, x)
+            torch.cuda.synchronize()
+            expected_rs = _rank_order_reduce_scatter_ref(x, rank, world_size)
+            torch.testing.assert_close(out_rs, expected_rs, rtol=0, atol=0)
+            cos = torch.nn.functional.cosine_similarity(
+                ref.float().flatten(), out_rs.float().flatten(), dim=0
+            ).item()
+            assert cos > 0.9999, (
+                f"ReduceScatter mismatch world={world_size} rank={rank} shape={local_shape} dtype={dtype} cos={cos}"
+            )
+
+            if x.nbytes <= MAX_ALLREDUCE_BYTES:
+                out_ar = torch.empty_like(x)
+                ws_ar.all_reduce(out_ar, x)
+                torch.cuda.synchronize()
+                ar_slice = out_ar[rank * local_shape[0] : (rank + 1) * local_shape[0]]
+                assert torch.equal(
+                    out_rs.view(torch.uint8), ar_slice.view(torch.uint8)
+                ), (
+                    f"ReduceScatter vs AllReduce slice not bit-exact world={world_size} dtype={dtype}"
+                )
+
+        # 3. Verify AllReduce across BF16 / FP16 / FP32 (out-of-place, in-place, cross-rank bit-exact)
+        ar_cases = [
+            ((8,), torch.bfloat16),
+            ((1, 4096), torch.bfloat16),
+            ((8, 6144), torch.bfloat16),
+            ((16, 4096), torch.bfloat16),  # exact 128 KiB boundary
+            ((4, 6144), torch.float16),
+            ((4, 4096), torch.float32),
+            ((2, 16384), torch.bfloat16),  # H=16384
+            ((2, 2, 4096), torch.float16),  # 3D FP16
+        ]
+        for shape, dtype in ar_cases:
+            torch.manual_seed(3000 + rank * 53 + shape[0])
+            x = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
+            ref = x.clone()
+            dist.all_reduce(ref)
+            torch.cuda.synchronize()
+            dist.barrier(group=cpu_group)
+
+            out_oop = torch.empty_like(x)
+            ws_ar.all_reduce(out_oop, x)
+            torch.cuda.synchronize()
+
+            out_ip = x.clone()
+            ws_ar.all_reduce(out_ip, out_ip)
+            torch.cuda.synchronize()
+
+            assert torch.equal(out_oop.view(torch.uint8), out_ip.view(torch.uint8)), (
+                f"AllReduce in-place vs out-of-place mismatch world={world_size} shape={shape} dtype={dtype}"
+            )
+
+            expected_ar = _rank_order_sum_ref(x, world_size)
+            torch.testing.assert_close(out_oop, expected_ar, rtol=0, atol=0)
+
+            cos = torch.nn.functional.cosine_similarity(
+                ref.float().flatten(), out_oop.float().flatten(), dim=0
+            ).item()
+            assert cos > 0.9999, (
+                f"AllReduce mismatch world={world_size} shape={shape} dtype={dtype} cos={cos}"
+            )
+
+            r0 = out_oop.clone()
+            dist.broadcast(r0, src=0)
+            assert torch.equal(r0.view(torch.uint8), out_oop.view(torch.uint8)), (
+                f"AllReduce cross-rank non-deterministic world={world_size} shape={shape} dtype={dtype}"
+            )
+
+        # 4. Mixed-shape & mixed-dtype back-to-back stress test without intermediate barriers
+        stress_specs = [
+            ((1, 4096), torch.bfloat16),
+            ((16, 4096), torch.bfloat16),
+            ((4, 4096), torch.float32),
+            ((8,), torch.bfloat16),
+            ((8, 6144), torch.float16),
+            ((2, 16384), torch.bfloat16),
+        ]
+        stress_inputs, stress_refs = [], []
+        for idx, (shape, dtype) in enumerate(stress_specs):
+            torch.manual_seed(4000 + rank * 29 + idx)
+            x = torch.randn(shape, dtype=dtype, device="cuda") * 0.25
+            stress_inputs.append(x)
+            stress_refs.append(_rank_order_sum_ref(x, world_size))
+        torch.cuda.synchronize()
+        dist.barrier(group=cpu_group)
+
+        stress_outs = [torch.empty_like(x) for x in stress_inputs]
+        for x, o in zip(stress_inputs, stress_outs):
+            ws_ar.all_reduce(o, x)
+        torch.cuda.synchronize()
+        for (shape, dtype), r, o in zip(stress_specs, stress_refs, stress_outs):
+            torch.testing.assert_close(o, r, rtol=0, atol=0)
+
+        # 5. CUDA Graph capture & multi-replay safety for all 3 collectives
+        for hidden_size, local_rows in ((6144, 2), (4096, 4)):
+            torch.manual_seed(5000 + rank * 19 + local_rows)
+            ag_in = torch.randn(
+                (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
+            )
+            ag_out = torch.empty(
+                (world_size * local_rows, hidden_size),
+                dtype=torch.bfloat16,
+                device="cuda",
+            )
+            ag_ref = torch.empty_like(ag_out)
+            dist.all_gather_into_tensor(ag_ref, ag_in)
+
+            rs_in = (
+                torch.randn(
+                    (world_size * local_rows, hidden_size),
+                    dtype=torch.bfloat16,
+                    device="cuda",
+                )
+                * 0.25
+            )
+            rs_out = torch.empty(
+                (local_rows, hidden_size), dtype=torch.bfloat16, device="cuda"
+            )
+            rs_ref = torch.empty_like(rs_out)
+            dist.reduce_scatter_tensor(rs_ref, rs_in)
+
+            ar_in = (
+                torch.randn(
+                    (local_rows * 2, hidden_size), dtype=torch.bfloat16, device="cuda"
+                )
+                * 0.25
+            )
+            ar_out = torch.empty_like(ar_in)
+            ar_ref = ar_in.clone()
+            dist.all_reduce(ar_ref)
+            torch.cuda.synchronize()
+            dist.barrier(group=cpu_group)
+
+            cap_stream = torch.cuda.Stream()
+            with torch.cuda.stream(cap_stream):
+                ws_ag.all_gather(ag_out, ag_in)
+                ws_rs.reduce_scatter(rs_out, rs_in)
+                ws_ar.all_reduce(ar_out, ar_in)
+            cap_stream.synchronize()
+            dist.barrier(group=cpu_group)
+
+            g = torch.cuda.CUDAGraph()
+            with torch.cuda.graph(g, stream=cap_stream):
+                ws_ag.all_gather(ag_out, ag_in)
+                ws_rs.reduce_scatter(rs_out, rs_in)
+                ws_ar.all_reduce(ar_out, ar_in)
+
+            # Replay on a separate forward stream (matching SGLang's
+            # full_cuda_graph_backend.replay()) interleaved with eager
+            # collectives on the same forward stream.
+            fwd_stream = torch.cuda.Stream()
+            eager_ar_in = torch.empty_like(ar_in)
+            eager_ar_out = torch.empty_like(ar_out)
+            for step in range(5):
+                torch.manual_seed(5100 + rank * 23 + step * 11 + local_rows)
+                ag_in.copy_(
+                    torch.randn(ag_in.shape, dtype=ag_in.dtype, device=ag_in.device)
+                )
+                rs_in.copy_(
+                    torch.randn(rs_in.shape, dtype=rs_in.dtype, device=rs_in.device)
+                    * 0.25
+                )
+                ar_in.copy_(
+                    torch.randn(ar_in.shape, dtype=ar_in.dtype, device=ar_in.device)
+                    * 0.25
+                )
+                eager_ar_in.copy_(
+                    torch.randn(ar_in.shape, dtype=ar_in.dtype, device=ar_in.device)
+                    * 0.25
+                )
+                dist.all_gather_into_tensor(ag_ref, ag_in)
+                rs_ref = _rank_order_reduce_scatter_ref(rs_in, rank, world_size)
+                ar_ref = _rank_order_sum_ref(ar_in, world_size)
+                eager_ar_ref = _rank_order_sum_ref(eager_ar_in, world_size)
+                ag_out.zero_()
+                rs_out.zero_()
+                ar_out.zero_()
+                eager_ar_out.zero_()
+                torch.cuda.synchronize()
+                dist.barrier(group=cpu_group)
+                with torch.cuda.stream(fwd_stream):
+                    ws_ar.all_reduce(eager_ar_out, eager_ar_in)
+                    g.replay()
+                fwd_stream.synchronize()
+                torch.testing.assert_close(eager_ar_out, eager_ar_ref, rtol=0, atol=0)
+                assert torch.equal(ag_ref.view(torch.uint8), ag_out.view(torch.uint8))
+                torch.testing.assert_close(rs_out, rs_ref, rtol=0, atol=0)
+                torch.testing.assert_close(ar_out, ar_ref, rtol=0, atol=0)
+
+        # 6. SailIpcCollectiveManager dispatch (all 3 ops, dtypes, byte cutoff,
+        #    alignment, capture safety)
+        from sglang.srt.environ import envs
+
+        torch.manual_seed(6000 + rank * 13)
+        m_ar_in = torch.randn((8, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
+        m_ar_ref = _rank_order_sum_ref(m_ar_in, world_size)
+        torch.cuda.synchronize()
+        dist.barrier(group=cpu_group)
+
+        # Feature-flag override(False) must bypass cleanly
+        with envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.override(False):
+            assert manager.try_all_reduce(group_stub, m_ar_in) is None
+
+        # Default-on path (SGLANG_OPT_SAIL_IPC_COLLECTIVES defaults to True)
+        assert envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get()
+        m_ar_oop = manager.try_all_reduce(group_stub, m_ar_in)
+        assert m_ar_oop is not None
+        m_ar_ip = m_ar_in.clone()
+        assert manager.try_all_reduce(group_stub, m_ar_ip, out=m_ar_ip) is m_ar_ip
+        torch.cuda.synchronize()
+        torch.testing.assert_close(m_ar_oop, m_ar_ref, rtol=0, atol=0)
+        assert torch.equal(m_ar_oop.view(torch.uint8), m_ar_ip.view(torch.uint8))
+
+        # FP16 and FP32 via manager reuse the same byte-addressed workspace
+        for dt in (torch.float16, torch.float32):
+            t_dt = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
+            r_dt = _rank_order_sum_ref(t_dt, world_size)
+            o_dt = manager.try_all_reduce(group_stub, t_dt)
+            assert o_dt is not None
+            torch.cuda.synchronize()
+            torch.testing.assert_close(o_dt, r_dt, rtol=0, atol=0)
+
+        # Above 128 KiB cutoff must fall back cleanly to PCCL (return None)
+        m_ar_large = torch.randn((16, 6144), dtype=torch.bfloat16, device="cuda")
+        assert manager.try_all_reduce(group_stub, m_ar_large) is None
+
+        # Asymmetric non-16-byte-aligned view on rank 0 vs aligned on other ranks
+        # must stay on Sail IPC via local staging without cross-rank divergence.
+        torch.manual_seed(6100 + rank)
+        aligned_vals = (
+            torch.randn((1, 4096), dtype=torch.bfloat16, device="cuda") * 0.25
+        )
+        aligned_ref = _rank_order_sum_ref(aligned_vals, world_size)
+        torch.cuda.synchronize()
+        dist.barrier(group=cpu_group)
+        if rank == 0:
+            unaligned_buf = torch.empty(4096 + 4, dtype=torch.bfloat16, device="cuda")
+            unaligned_view = unaligned_buf[1 : 1 + 4096].view(1, 4096)
+            unaligned_view.copy_(aligned_vals)
+            assert unaligned_view.data_ptr() % 16 != 0
+            staged_in = unaligned_view
+        else:
+            staged_in = aligned_vals
+        staged_out = manager.try_all_reduce(group_stub, staged_in)
+        assert staged_out is not None
+        torch.cuda.synchronize()
+        torch.testing.assert_close(staged_out, aligned_ref, rtol=0, atol=0)
+
+        # FP16 intermediate overflow regression: [40000, 40000, -40000, ...] must
+        # accumulate in FP32 and yield finite 40000 rather than inf.
+        if world_size >= 3:
+            val = 40000.0 if rank in (0, 1) else (-40000.0 if rank == 2 else 0.0)
+            ovf_in = torch.full((1, 128), val, dtype=torch.float16, device="cuda")
+            ovf_out = manager.try_all_reduce(group_stub, ovf_in)
+            assert ovf_out is not None
+            torch.cuda.synchronize()
+            assert torch.isfinite(ovf_out).all(), "FP16 partial sum overflowed to inf"
+            assert torch.allclose(
+                ovf_out.float(), torch.full((1, 128), 40000.0, device="cuda")
+            )
+
+        # Launcher invariant checks must reject CPU/strided/invalid peers/invalid rank
+        ar_mod = load_sail_ipc_allreduce(
+            world_size, 0, DEFAULT_TILES, PRELOAD_THREADS[0]
+        )
+        good_t = torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda")
+        bad_strided = torch.zeros((2, 128), dtype=torch.bfloat16, device="cuda").t()
+        bad_cpu = torch.zeros((1, 128), dtype=torch.bfloat16, device="cpu")
+        bad_peers = torch.zeros((world_size - 1,), dtype=torch.int64, device="cuda")
+        for args in (
+            (bad_strided, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes, 30000),
+            (bad_cpu, good_t, ws_ar.peers, rank, ws_ar.slot_stride_bytes, 30000),
+            (good_t, good_t, bad_peers, rank, ws_ar.slot_stride_bytes, 30000),
+            (
+                good_t,
+                good_t,
+                ws_ar.peers,
+                world_size,
+                ws_ar.slot_stride_bytes,
+                30000,
+            ),
+        ):
+            try:
+                ar_mod.run(*args)
+                raise AssertionError("Expected launcher invariant check to fail")
+            except RuntimeError:
+                pass
+
+        # Unwarmed stream under capture must fall back cleanly
+        unwarmed_stream = torch.cuda.Stream()
+        dummy = torch.zeros(1, device="cuda")
+        g_unwarmed = torch.cuda.CUDAGraph()
+        with torch.cuda.graph(g_unwarmed, stream=unwarmed_stream):
+            fallback_res = manager.try_all_reduce(group_stub, m_ar_in)
+            dummy.add_(1)
+        assert fallback_res is None
+    except BaseException:
+        # Propagate rank-local assertion/runtime failures immediately without
+        # entering collective teardown that can hang healthy peers.
+        raise
+    else:
+        manager.close_group(group_stub)
+        ws_ag.close()
+        ws_rs.close()
+        ws_ar.close()
+        dist.destroy_process_group()
+
+
+def _worker_group_coordinator_e2e(rank: int, world_size: int, port: int):
+    from sglang.srt.distributed.parallel_state import (
+        destroy_distributed_environment,
+        init_distributed_environment,
+        init_model_parallel_group,
+    )
+    from sglang.srt.environ import envs
+    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import (
+        get_sail_ipc_collective_manager,
+    )
+    from sglang.srt.runtime_context import reset_context
+
+    torch.cuda.set_device(rank)
+    init_distributed_environment(
+        world_size=world_size,
+        rank=rank,
+        distributed_init_method=f"tcp://127.0.0.1:{port}",
+        local_rank=rank,
+    )
+    tp = init_model_parallel_group(
+        group_ranks=[list(range(world_size))],
+        local_rank=rank,
+        backend="nccl",
+        use_custom_allreduce=False,
+        group_name="tp_test",
+    )
+    mgr = get_sail_ipc_collective_manager()
+
+    try:
+        # 0. Feature-flag and deterministic-mode bypass must fall back cleanly
+        #    before any Sail IPC workspaces are initialized.
+        assert envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.get(), (
+            "SGLANG_OPT_SAIL_IPC_COLLECTIVES should default to True"
+        )
+        with envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.override(False):
+            torch.manual_seed(50 + rank)
+            x_off = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
+            ref_off = x_off.clone()
+            dist.all_reduce(ref_off, group=tp.device_group)
+            out_off_ip = tp.all_reduce(x_off.clone())
+            out_off_oop = tp._all_reduce_out_place(x_off.clone(), "pynccl")
+            ag_in_off = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
+            ag_out_off = torch.empty(
+                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+            )
+            ag_ref_off = torch.empty_like(ag_out_off)
+            dist.all_gather_into_tensor(ag_ref_off, ag_in_off, group=tp.device_group)
+            tp.all_gather_into_tensor(ag_out_off, ag_in_off)
+            rs_in_off = (
+                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
+                * 0.25
+            )
+            rs_out_off = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
+            rs_ref_off = torch.empty_like(rs_out_off)
+            dist.reduce_scatter_tensor(rs_ref_off, rs_in_off, group=tp.device_group)
+            tp.reduce_scatter_tensor(rs_out_off, rs_in_off)
+            torch.cuda.synchronize()
+            torch.testing.assert_close(out_off_ip, ref_off, rtol=2e-2, atol=2e-2)
+            torch.testing.assert_close(out_off_oop, ref_off, rtol=2e-2, atol=2e-2)
+            assert torch.equal(
+                ag_ref_off.view(torch.uint8), ag_out_off.view(torch.uint8)
+            )
+            torch.testing.assert_close(rs_out_off, rs_ref_off, rtol=2e-2, atol=2e-2)
+            assert len(mgr._workspaces) == 0, (
+                f"Expected no Sail IPC workspaces when disabled, got {mgr._workspaces}"
+            )
+
+        with envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(True):
+            torch.manual_seed(60 + rank)
+            x_det = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
+            ref_det = x_det.clone()
+            dist.all_reduce(ref_det, group=tp.device_group)
+            out_det_ip = tp.all_reduce(x_det.clone())
+            out_det_oop = tp._all_reduce_out_place(x_det.clone(), "pynccl")
+            rs_in_det = (
+                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
+                * 0.25
+            )
+            rs_out_det = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
+            rs_ref_det = torch.empty_like(rs_out_det)
+            dist.reduce_scatter_tensor(rs_ref_det, rs_in_det, group=tp.device_group)
+            tp.reduce_scatter_tensor(rs_out_det, rs_in_det)
+            torch.cuda.synchronize()
+            torch.testing.assert_close(out_det_ip, ref_det, rtol=2e-2, atol=2e-2)
+            torch.testing.assert_close(out_det_oop, ref_det, rtol=2e-2, atol=2e-2)
+            torch.testing.assert_close(rs_out_det, rs_ref_det, rtol=2e-2, atol=2e-2)
+            assert len(mgr._workspaces) == 0, (
+                f"Expected deterministic mode to bypass Sail IPC reduce ops, got {mgr._workspaces}"
+            )
+
+        # 1. AllReduce <= 128 KiB -> hits Sail IPC (BF16 + FP16 + FP32)
+        for dt in (torch.bfloat16, torch.float16, torch.float32):
+            torch.manual_seed(100 + rank)
+            x = torch.randn((4, 2048), dtype=dt, device="cuda") * 0.25
+            ref = _rank_order_sum_ref(x, world_size, group=tp.device_group)
+            out = tp.all_reduce(x.clone())
+            torch.cuda.synchronize()
+            torch.testing.assert_close(out, ref, rtol=0, atol=0)
+            r0 = out.clone()
+            dist.broadcast(r0, src=0, group=tp.device_group)
+            assert torch.equal(r0.view(torch.uint8), out.view(torch.uint8))
+        assert any(k[0] == "all_reduce" for k in mgr._workspaces), (
+            "Expected Sail IPC all_reduce workspace"
+        )
+
+        # 2. AllReduce > 128 KiB -> falls back to PCCL cleanly
+        x_big = torch.randn((32, 6144), dtype=torch.bfloat16, device="cuda") * 0.25
+        ref_big = x_big.clone()
+        dist.all_reduce(ref_big, group=tp.device_group)
+        out_big = tp.all_reduce(x_big.clone())
+        torch.cuda.synchronize()
+        torch.testing.assert_close(out_big, ref_big, rtol=2e-2, atol=2e-2)
+
+        # 3. AllGather -> hits Sail IPC
+        ag_in = torch.randn((2, 4096), dtype=torch.bfloat16, device="cuda")
+        ag_out = torch.empty(
+            (2 * world_size, 4096), dtype=torch.bfloat16, device="cuda"
+        )
+        ag_ref = torch.empty_like(ag_out)
+        dist.all_gather_into_tensor(ag_ref, ag_in, group=tp.device_group)
+        tp.all_gather_into_tensor(ag_out, ag_in)
+        torch.cuda.synchronize()
+        assert torch.equal(ag_ref.view(torch.uint8), ag_out.view(torch.uint8))
+        assert any(k[0] == "all_gather" for k in mgr._workspaces), (
+            "Expected Sail IPC all_gather workspace"
+        )
+
+        # 4. ReduceScatter -> hits Sail IPC
+        rs_in = (
+            torch.randn((2 * world_size, 4096), dtype=torch.bfloat16, device="cuda")
+            * 0.25
+        )
+        rs_out = torch.empty((2, 4096), dtype=torch.bfloat16, device="cuda")
+        rs_ref = _rank_order_reduce_scatter_ref(
+            rs_in, rank, world_size, group=tp.device_group
+        )
+        tp.reduce_scatter_tensor(rs_out, rs_in)
+        torch.cuda.synchronize()
+        torch.testing.assert_close(rs_out, rs_ref, rtol=0, atol=0)
+        assert any(k[0] == "reduce_scatter" for k in mgr._workspaces), (
+            "Expected Sail IPC reduce_scatter workspace"
+        )
+
+        # 5. Explicit outplace_all_reduce_method="pynccl" also hits Sail IPC
+        x_exp = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
+        ref_exp = _rank_order_sum_ref(x_exp, world_size, group=tp.device_group)
+        out_exp = tp._all_reduce_out_place(x_exp.clone(), "pynccl")
+        torch.cuda.synchronize()
+        torch.testing.assert_close(out_exp, ref_exp, rtol=0, atol=0)
+
+        # 6. Warmed-stream CUDA Graph capture on cap_stream (W_cap) and
+        #    cross-stream replay on fwd_stream interleaved with eager
+        #    collectives (W_fwd), matching SGLang's full/breakable CUDA
+        #    graph replay path. Includes asymmetric unaligned views on rank 0.
+        cap_stream = torch.cuda.Stream()
+        fwd_stream = torch.cuda.Stream()
+        if rank == 0:
+            g_ar_raw = torch.empty(4 * 2048 + 4, dtype=torch.bfloat16, device="cuda")
+            g_ar_buf = g_ar_raw[1 : 1 + 4 * 2048].view(4, 2048)
+            assert g_ar_buf.data_ptr() % 16 != 0
+            g_ag_out_raw = torch.empty(
+                2 * world_size * 2048 + 4, dtype=torch.bfloat16, device="cuda"
+            )
+            g_ag_out = g_ag_out_raw[1 : 1 + 2 * world_size * 2048].view(
+                2 * world_size, 2048
+            )
+            assert g_ag_out.data_ptr() % 16 != 0
+        else:
+            g_ar_buf = torch.empty((4, 2048), dtype=torch.bfloat16, device="cuda")
+            g_ag_out = torch.empty(
+                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+            )
+        g_ar_buf.zero_()
+        g_ag_in = torch.zeros((2, 2048), dtype=torch.bfloat16, device="cuda")
+        g_rs_in = torch.zeros(
+            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+        )
+        g_rs_out = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
+
+        with torch.cuda.stream(cap_stream):
+            tp.all_reduce(g_ar_buf)
+            tp.all_gather_into_tensor(g_ag_out, g_ag_in)
+            tp.reduce_scatter_tensor(g_rs_out, g_rs_in)
+        cap_stream.synchronize()
+        dist.barrier(group=tp.cpu_group)
+
+        cap_stream_id = int(cap_stream.cuda_stream)
+        fwd_stream_id = int(fwd_stream.cuda_stream)
+        assert cap_stream_id != fwd_stream_id
+        for kind in ("all_reduce", "all_gather", "reduce_scatter"):
+            assert any(
+                k[0] == kind and k[3] == cap_stream_id for k in mgr._workspaces
+            ), f"Expected warmed Sail IPC {kind} workspace on capture stream"
+
+        graph = torch.cuda.CUDAGraph()
+        with torch.cuda.graph(graph, stream=cap_stream):
+            g_ar_out = tp.all_reduce(g_ar_buf)
+            tp.all_gather_into_tensor(g_ag_out, g_ag_in)
+            tp.reduce_scatter_tensor(g_rs_out, g_rs_in)
+
+        # Warm eager workspaces (W_fwd) on fwd_stream before interleaved steps
+        e_ar_buf = torch.zeros((4, 2048), dtype=torch.bfloat16, device="cuda")
+        e_ag_in = torch.zeros((2, 2048), dtype=torch.bfloat16, device="cuda")
+        e_ag_out = torch.empty(
+            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+        )
+        e_rs_in = torch.zeros(
+            (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+        )
+        e_rs_out = torch.empty((2, 2048), dtype=torch.bfloat16, device="cuda")
+        with torch.cuda.stream(fwd_stream):
+            tp.all_reduce(e_ar_buf)
+            tp.all_gather_into_tensor(e_ag_out, e_ag_in)
+            tp.reduce_scatter_tensor(e_rs_out, e_rs_in)
+        fwd_stream.synchronize()
+        dist.barrier(group=tp.cpu_group)
+        for kind in ("all_reduce", "all_gather", "reduce_scatter"):
+            assert any(
+                k[0] == kind and k[3] == fwd_stream_id for k in mgr._workspaces
+            ), f"Expected separate Sail IPC {kind} workspace on forward stream"
+
+        # Interleave eager (W_fwd) -> graph.replay() (W_cap) -> eager (W_fwd)
+        # on fwd_stream without intermediate host syncs or CPU barriers.
+        for step in range(4):
+            torch.manual_seed(700 + rank * 31 + step * 7)
+            step_ar = torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
+            step_ar_ref = _rank_order_sum_ref(
+                step_ar, world_size, group=tp.device_group
+            )
+
+            step_ag = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
+            step_ag_ref = torch.empty(
+                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+            )
+            dist.all_gather_into_tensor(step_ag_ref, step_ag, group=tp.device_group)
+
+            step_rs = (
+                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
+                * 0.25
+            )
+            step_rs_ref = _rank_order_reduce_scatter_ref(
+                step_rs, rank, world_size, group=tp.device_group
+            )
+
+            eager_ar_1 = (
+                torch.randn((4, 2048), dtype=torch.bfloat16, device="cuda") * 0.25
+            )
+            eager_ar_1_ref = _rank_order_sum_ref(
+                eager_ar_1, world_size, group=tp.device_group
+            )
+            eager_ag = torch.randn((2, 2048), dtype=torch.bfloat16, device="cuda")
+            eager_ag_ref = torch.empty(
+                (2 * world_size, 2048), dtype=torch.bfloat16, device="cuda"
+            )
+            dist.all_gather_into_tensor(eager_ag_ref, eager_ag, group=tp.device_group)
+            eager_rs = (
+                torch.randn((2 * world_size, 2048), dtype=torch.bfloat16, device="cuda")
+                * 0.25
+            )
+            eager_rs_ref = _rank_order_reduce_scatter_ref(
+                eager_rs, rank, world_size, group=tp.device_group
+            )
+
+            g_ar_buf.copy_(step_ar)
+            g_ag_in.copy_(step_ag)
+            g_ag_out.zero_()
+            g_rs_in.copy_(step_rs)
+            g_rs_out.zero_()
+            e_ar_buf.copy_(eager_ar_1)
+            e_ag_in.copy_(eager_ag)
+            e_ag_out.zero_()
+            e_rs_in.copy_(eager_rs)
+            e_rs_out.zero_()
+            torch.cuda.synchronize()
+            dist.barrier(group=tp.cpu_group)
+
+            with torch.cuda.stream(fwd_stream):
+                e_ar_out = tp.all_reduce(e_ar_buf)
+                graph.replay()
+                tp.all_gather_into_tensor(e_ag_out, e_ag_in)
+                tp.reduce_scatter_tensor(e_rs_out, e_rs_in)
+                # Reset in-place graph input asynchronously on fwd_stream
+                # and replay again (mirrors breakable CUDA graph replay:
+                # W_fwd -> W_cap -> W_fwd -> W_cap on fwd_stream).
+                g_ar_buf.copy_(step_ar)
+                graph.replay()
+            fwd_stream.synchronize()
+
+            torch.testing.assert_close(e_ar_out, eager_ar_1_ref, rtol=0, atol=0)
+            torch.testing.assert_close(g_ar_out, step_ar_ref, rtol=0, atol=0)
+            assert torch.equal(
+                step_ag_ref.view(torch.uint8), g_ag_out.view(torch.uint8)
+            ), f"Cross-stream graph replay step={step} all_gather mismatch"
+            torch.testing.assert_close(g_rs_out, step_rs_ref, rtol=0, atol=0)
+            assert torch.equal(
+                eager_ag_ref.view(torch.uint8), e_ag_out.view(torch.uint8)
+            ), f"Interleaved eager step={step} all_gather mismatch"
+            torch.testing.assert_close(e_rs_out, eager_rs_ref, rtol=0, atol=0)
+
+        # 7. reset_context() must reject reset while Sail IPC workspaces remain open
+        try:
+            reset_context()
+            raise AssertionError(
+                "Expected reset_context() to reject open Sail IPC workspaces"
+            )
+        except RuntimeError:
+            pass
+    except BaseException:
+        # Propagate rank-local assertion/runtime failures immediately without
+        # entering collective teardown that can hang healthy peers.
+        raise
+    else:
+        tp.destroy()
+        assert len(mgr._workspaces) == 0, f"Workspaces leaked: {mgr._workspaces}"
+        reset_context()
+        assert get_sail_ipc_collective_manager() is not mgr
+        destroy_distributed_environment()
+
+
+def _worker_sync_timeout_trap(rank: int, world_size: int, port: int):
+    import time
+
+    os.environ["MASTER_ADDR"] = "127.0.0.1"
+    os.environ["MASTER_PORT"] = str(port)
+    os.environ["RANK"] = str(rank)
+    os.environ["WORLD_SIZE"] = str(world_size)
+
+    torch.cuda.set_device(rank)
+    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
+    cpu_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")
+
+    from sglang.kernels.ops.communication.sail_ipc_collectives import (
+        DEFAULT_TILES,
+        MAX_ALLREDUCE_BYTES,
+        PRELOAD_THREADS,
+        load_sail_ipc_allreduce,
+    )
+    from sglang.srt.environ import envs
+    from sglang.srt.hardware_backend.sail.sail_ipc_collectives import SailIpcWorkspace
+
+    load_sail_ipc_allreduce(world_size, 0, DEFAULT_TILES, PRELOAD_THREADS[0])
+    ws = SailIpcWorkspace(
+        cpu_group=cpu_group,
+        max_shard_bytes=MAX_ALLREDUCE_BYTES,
+    )
+
+    x = torch.ones((1, 128), dtype=torch.bfloat16, device="cuda")
+    out = torch.empty_like(x)
+    with envs.SGLANG_SAIL_IPC_SYNC_TIMEOUT_MS.override(100):
+        # Warm one symmetric step so kernel/workspace are known healthy.
+        ws.all_reduce(out, x)
+        torch.cuda.synchronize()
+        dist.barrier(group=cpu_group)
+
+        # Simulate rank divergence: only rank 0 launches while peers stay idle.
+        if rank == 0:
+            t0 = time.monotonic()
+            trapped = False
+            try:
+                ws.all_reduce(out, x)
+                torch.cuda.synchronize()
+            except RuntimeError:
+                trapped = True
+            elapsed = time.monotonic() - t0
+            assert trapped, (
+                "Expected sync_tile_peers timeout to trap on rank divergence"
+            )
+            assert elapsed < 10.0, f"Timeout trap took too long: {elapsed:.2f}s"
+
+    # Wait on CPU barrier before tearing down so peer IPC memory remains mapped
+    # while rank 0 spins to timeout.
+    dist.barrier(group=cpu_group)
+    # Mark closed without collective CUDA teardown since rank 0's CUDA context
+    # is intentionally poisoned by __trap().
+    ws.closed = True
+    dist.destroy_process_group()
+    if rank == 0:
+        os._exit(0)
+
+
+@unittest.skipUnless(
+    torch.cuda.is_available() and is_sail() and torch.cuda.device_count() >= 2,
+    "Requires >= 2 Sail/PPU devices",
+)
+class TestSailIpcCollectives(CustomTestCase):
+    def test_tp2_ipc_collectives(self):
+        mp.spawn(
+            _worker_verify,
+            args=(2, 29541),
+            nprocs=2,
+            join=True,
+        )
+
+    def test_tp2_sync_timeout_traps_on_rank_divergence(self):
+        mp.spawn(
+            _worker_sync_timeout_trap,
+            args=(2, 29548),
+            nprocs=2,
+            join=True,
+        )
+
+    @unittest.skipUnless(
+        torch.cuda.device_count() >= 3,
+        "Requires >= 3 Sail/PPU devices",
+    )
+    def test_tp3_non_pow2_ipc_collectives(self):
+        mp.spawn(
+            _worker_verify,
+            args=(3, 29542),
+            nprocs=3,
+            join=True,
+        )
+
+    @unittest.skipUnless(
+        torch.cuda.device_count() >= 4,
+        "Requires >= 4 Sail/PPU devices",
+    )
+    def test_tp4_ipc_collectives_and_cuda_graph(self):
+        mp.spawn(
+            _worker_verify,
+            args=(4, 29543),
+            nprocs=4,
+            join=True,
+        )
+
+    @unittest.skipUnless(
+        torch.cuda.device_count() >= 4,
+        "Requires >= 4 Sail/PPU devices",
+    )
+    def test_tp4_group_coordinator_dispatch(self):
+        mp.spawn(
+            _worker_group_coordinator_e2e,
+            args=(4, 29547),
+            nprocs=4,
+            join=True,
+        )
+
+
+if __name__ == "__main__":
+    unittest.main()
diff --git a/test/registered/unit/test_runtime_context.py b/test/registered/unit/test_runtime_context.py
--- a/test/registered/unit/test_runtime_context.py
+++ b/test/registered/unit/test_runtime_context.py
@@ -1175,6 +1175,33 @@ class TestResources(_IsolatedServerArgs):
         reset_context()
         self.assertIsNone(get_global_expert_location_metadata())

+    def test_sail_ipc_collective_manager_reset_guard(self):
+        from sglang.srt.runtime_context import get_resources
+
+        class _StubSailIpcManager:
+            def __init__(self, has_open: bool):
+                self._has_open = has_open
+
+            def has_open_workspaces(self) -> bool:
+                return self._has_open
+
+        reset_context()
+        self.assertIsNone(get_resources().sail_ipc_collective_manager)
+
+        open_mgr = _StubSailIpcManager(has_open=True)
+        get_resources().sail_ipc_collective_manager = open_mgr
+        try:
+            with self.assertRaises(RuntimeError):
+                reset_context()
+            # Guard must abort before mutating or clearing resources.
+            self.assertIs(get_resources().sail_ipc_collective_manager, open_mgr)
+        finally:
+            open_mgr._has_open = False
+
+        # Once workspaces are closed, reset_context() succeeds and clears the slot.
+        reset_context()
+        self.assertIsNone(get_resources().sail_ipc_collective_manager)
+

 class TestNamedStreams(_IsolatedServerArgs):
     """ctx.get_stream(name): keyed get-or-create (the persistent-buffer
diff --git a/test/run_suite.py b/test/run_suite.py
--- a/test/run_suite.py
+++ b/test/run_suite.py
@@ -148,6 +148,7 @@ PER_COMMIT_SUITES = {
     HWBackend.PPU: [
         "extra-test-1-gpu-ppu",
         "extra-test-2-gpu-ppu-sm80",
+        "extra-test-4-gpu-ppu",
     ],
     HWBackend.MLU: [
         "extra-test-1-mlu",
~~~~~~

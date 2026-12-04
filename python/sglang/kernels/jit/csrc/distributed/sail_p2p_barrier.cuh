// SPDX-License-Identifier: Apache-2.0
#ifndef SGLANG_SAIL_P2P_BARRIER_CUH_
#define SGLANG_SAIL_P2P_BARRIER_CUH_

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <vector>

namespace sglang::sail_p2p {

using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
using u64 = uint64_t;
using ull = unsigned long long;
using vi64 = std::vector<int64_t>;
using Tensor = torch::Tensor;

template <typename T>
static inline T* ptr(Tensor t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

template <int N>
struct PeerPtrs {
  uintptr_t p[N];
};

template <int N>
static PeerPtrs<N> to_peer_ptrs(const vi64& ptrs) {
  PeerPtrs<N> out;
  for (int i = 0; i < N; ++i)
    out.p[i] = static_cast<uintptr_t>(ptrs[i]);
  return out;
}

template <int N, int STRIDE>
__device__ __forceinline__ void
p2p_barrier(const PeerPtrs<N>& flags, int my_rank, int slot, u64* block_gens, ull* local_done, bool use_local_sync) {
  if constexpr (N <= 1) return;
  __shared__ u64 gen;
  int tid = threadIdx.x;
  if (tid == 0) gen = ++block_gens[slot * STRIDE + blockIdx.x];
  __syncthreads();
  if (use_local_sync) {
    __threadfence_system();
    __syncthreads();
    if (tid == 0) atomicAdd(&local_done[slot], 1ull);
  }
  if (blockIdx.x == 0 && tid == 0) {
    if (use_local_sync) {
      u64 target = gen * static_cast<u64>(gridDim.x), cur = 0;
      do {
        asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(cur) : "l"(local_done + slot) : "memory");
      } while (cur < target);
    }
    __threadfence_system();
  }
  __syncthreads();
  if (blockIdx.x == 0 && tid < N) {
    u64* pb = reinterpret_cast<u64*>(flags.p[tid]);
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(pb + slot * N + my_rank), "l"(gen) : "memory");
  }
  if (tid < N) {
    u64* mb = reinterpret_cast<u64*>(flags.p[my_rank]);
    u64 val = 0;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(mb + slot * N + tid) : "memory");
    } while (val < gen);
  }
  __syncthreads();
}

static inline int max_resident_ctas(const void* kernel_func, int block_size, int bgen_stride = 256) {
  int dev = 0, sm_count = 1, max_blocks_per_sm = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel_func, block_size, 0) != cudaSuccess ||
      max_blocks_per_sm < 1) {
    max_blocks_per_sm = 1;
  }
  int resident = max(1, max_blocks_per_sm * sm_count);
  return min(resident, bgen_stride);
}

}  // namespace sglang::sail_p2p
#endif  // SGLANG_SAIL_P2P_BARRIER_CUH_

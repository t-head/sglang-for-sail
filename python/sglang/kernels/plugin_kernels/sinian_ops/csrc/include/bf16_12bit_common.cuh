// Copyright 2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include <atomic>
#include <cstring>

namespace sinian_ops {
namespace detail {

template <typename KernelFn>
inline void ensure_max_dynamic_smem(KernelFn kernel, int smem_bytes,
                                    std::atomic<uint64_t> &device_mask) {
  int dev = 0;
  C10_CUDA_CHECK(cudaGetDevice(&dev));
  uint64_t bit = (dev >= 0 && dev < 64) ? (1ULL << dev) : 0ULL;
  if (bit != 0ULL && (device_mask.load(std::memory_order_relaxed) & bit)) {
    return;
  }
  C10_CUDA_CHECK(cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
  if (bit != 0ULL) {
    device_mask.fetch_or(bit, std::memory_order_relaxed);
  }
}

__global__ void build_tile_luts_hdr_kernel(const uint16_t *__restrict__ W,
                                           uint2 *__restrict__ tile_luts,
                                           int8_t *__restrict__ tile_maps,
                                           int total_nt, int K) {
  int nt = blockIdx.x;
  __shared__ int32_t hist[128];
  if (threadIdx.x < 128) {
    hist[threadIdx.x] = 0;
  }
  __syncthreads();

  const uint16_t *base = W + static_cast<int64_t>(nt) * 16 * K;
  int total = 16 * K;
  for (int i = threadIdx.x; i < total; i += blockDim.x) {
    atomicAdd(&hist[(base[i] >> 8) & 0x7F], 1);
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    int e_max = 0;
    for (int i = 127; i >= 0; --i) {
      if (hist[i] > 0) {
        e_max = i;
        break;
      }
    }
    int lut[8];
    int low_cnt = 0;
    int cut = max(0, e_max - 7);
    for (int i = 0; i < cut; ++i) {
      low_cnt += hist[i];
    }
    // Always reserve lut[0]=0 whenever any element falls below e_max-7
    // (including exact 0.0), so zero weights reconstruct as exact 0.0 and tiny
    // weights are never clamped upward.
    if (low_cnt > 0) {
      lut[0] = 0;
      int lo_e = max(1, e_max - 6);
      for (int i = 0; i < 7; ++i) {
        lut[1 + i] = lo_e + i;
      }
    } else {
      int lo_e = max(0, e_max - 7);
      for (int i = 0; i < 8; ++i) {
        lut[i] = lo_e + i;
      }
    }
    int8_t *tmap = tile_maps + static_cast<int64_t>(nt) * 128;
    for (int i = 0; i < 128; ++i) {
      tmap[i] = -1;
    }
    uint32_t l_lo = 0;
    uint32_t l_hi = 0;
    for (int i = 0; i < 8; ++i) {
      tmap[lut[i]] = static_cast<int8_t>(i);
      if (i < 4) {
        l_lo |= static_cast<uint32_t>(lut[i]) << (8 * i);
      } else {
        l_hi |= static_cast<uint32_t>(lut[i]) << (8 * (i - 4));
      }
    }
    tile_luts[nt] = make_uint2(l_lo, l_hi);
  }
}

__global__ void pack_plain_12bit_kernel(const uint16_t *__restrict__ W,
                                        uint8_t *__restrict__ lo_out,
                                        uint8_t *__restrict__ hi_out,
                                        const int8_t *__restrict__ tile_maps,
                                        int total_nt, int K) {
  int nt = blockIdx.x;
  int kt = blockIdx.y;
  int lane = threadIdx.x;
  int r = lane >> 2;
  int c = lane & 3;
  const int8_t *tmap = tile_maps + static_cast<int64_t>(nt) * 128;
  int num_kt = K >> 5;
  int64_t tile_idx = static_cast<int64_t>(nt) * num_kt + kt;
  const uint16_t *tile_W = W + static_cast<int64_t>(nt) * 16 * K;

  uint8_t lo_arr[16];
  uint8_t nib_arr[16];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    int ko = kt * 32 + ks * 16;
    int ns[8] = {r, r, r, r, r + 8, r + 8, r + 8, r + 8};
    int ks_idx[8] = {ko + 2 * c,     ko + 2 * c + 1, ko + 2 * c + 8,
                     ko + 2 * c + 9, ko + 2 * c,     ko + 2 * c + 1,
                     ko + 2 * c + 8, ko + 2 * c + 9};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint16_t u = tile_W[static_cast<int64_t>(ns[j]) * K + ks_idx[j]];
      int8_t idx = tmap[(u >> 8) & 0x7F];
      int p = ks * 8 + j;
      if (idx >= 0) {
        lo_arr[p] = static_cast<uint8_t>(u & 0xFFu);
        nib_arr[p] = static_cast<uint8_t>((((u >> 15) & 1u) << 3) |
                                          static_cast<uint8_t>(idx));
      } else {
        lo_arr[p] = 0;
        uint8_t sgn = (tmap[0] == 0) ? 0 : static_cast<uint8_t>((u >> 15) & 1u);
        nib_arr[p] = static_cast<uint8_t>(sgn << 3);
      }
    }
  }
  uint4 lo_v;
  std::memcpy(&lo_v, lo_arr, 16);
  reinterpret_cast<uint4 *>(lo_out)[tile_idx * 32 + lane] = lo_v;
  uint32_t hx = 0;
  uint32_t hy = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    hx |= static_cast<uint32_t>(nib_arr[j] & 0xFu) << (4 * j);
    hy |= static_cast<uint32_t>(nib_arr[8 + j] & 0xFu) << (4 * j);
  }
  reinterpret_cast<uint2 *>(hi_out)[tile_idx * 32 + lane] = make_uint2(hx, hy);
}

__global__ void unpack_plain_to_bf16_kernel(const uint4 *__restrict__ lo_in,
                                            const uint2 *__restrict__ hi_in,
                                            const uint2 *__restrict__ tile_luts,
                                            uint4 *__restrict__ W_out,
                                            int total_nt, int K) {
  const int num_kt = K >> 5;
  const int nt = blockIdx.x;
  const int kt = blockIdx.y * 4 + (threadIdx.x >> 5);
  if (kt >= num_kt) {
    return;
  }
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2;
  const int c = lane & 3;

  __shared__ uint32_t smem[4][16][16];
  const int k_vec_stride = K >> 3;

  uint2 lut = tile_luts[nt];
  int64_t in_idx = (static_cast<int64_t>(nt) * num_kt + kt) * 32 + lane;
  uint4 lo = lo_in[in_idx];
  uint2 hi = hi_in[in_idx];

  uint32_t h0 = __byte_perm(lut.x, lut.y, hi.x & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.x >> 3) & 0x1111u);
  uint32_t h1 = __byte_perm(lut.x, lut.y, (hi.x >> 16) & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.x >> 19) & 0x1111u);
  uint32_t h2 = __byte_perm(lut.x, lut.y, hi.y & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.y >> 3) & 0x1111u);
  uint32_t h3 = __byte_perm(lut.x, lut.y, (hi.y >> 16) & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.y >> 19) & 0x1111u);

  smem[wid][r][c] = __byte_perm(lo.x, h0, 0x5140u);
  smem[wid][r][c + 4] = __byte_perm(lo.x, h0, 0x7362u);
  smem[wid][r + 8][c] = __byte_perm(lo.y, h1, 0x5140u);
  smem[wid][r + 8][c + 4] = __byte_perm(lo.y, h1, 0x7362u);
  smem[wid][r][c + 8] = __byte_perm(lo.z, h2, 0x5140u);
  smem[wid][r][c + 12] = __byte_perm(lo.z, h2, 0x7362u);
  smem[wid][r + 8][c + 8] = __byte_perm(lo.w, h3, 0x5140u);
  smem[wid][r + 8][c + 12] = __byte_perm(lo.w, h3, 0x7362u);
  __syncwarp();

  int64_t row_base = static_cast<int64_t>(nt) * 16;
  const uint4 *s4 = reinterpret_cast<const uint4 *>(smem[wid]);
#pragma unroll
  for (int p = 0; p < 2; ++p) {
    int idx = p * 32 + lane;
    int rr = idx >> 2;
    int cc = idx & 3;
    W_out[(row_base + rr) * k_vec_stride + kt * 4 + cc] = s4[idx];
  }
}

} // namespace detail
} // namespace sinian_ops

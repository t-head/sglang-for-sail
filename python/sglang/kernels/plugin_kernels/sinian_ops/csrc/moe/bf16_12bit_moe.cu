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

// SAIL PPU SM89+ Generalized 12-bit PRMT-LUT8 TensorCore BF16 MoE Kernels.
//
// Model-agnostic grouped MoE execution supporting any aligned BF16 MoE shape
// (E <= 4096, H >= 256 && H % 256 == 0, I >= 128 && I % 128 == 0, any topk):
//   1. Per-16-row-tile exact-0 8-entry exponent LUT packers & fast coalesced
//      unpackers (for large-M prefill fallback without doubling VRAM).
//   2. Self-contained, CUDA-Graph-safe single-CTA token-expert block alignment
//      (handles EP masked/remote expert IDs < 0 or >= E cleanly).
//   3. 12-bit PRMT-LUT8 TensorCore G1 + fused SiLU*up kernel (BM=16 / BM=32).
//   4. 12-bit PRMT-LUT8 TensorCore AIU-DMA G2 kernel (BM=16 / BM=32).
//   5. Vectorized FP32-accumulated weighted reduce with routed_scaling_factor.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cutlass/arch/memory_ppu.h>
#include <cutlass/bfloat16.h>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue.cuh>
#include <deep_gemm/cute_free/epilogue/warp_k_reduce.cuh>
#include <deep_gemm/cute_free/mma/mma_atom.cuh>
#include <stdint.h>
#include <torch/extension.h>

#include <atomic>
#include <cstring>
#include <tuple>

namespace {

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

// ============================================================================
// 1. Per-16-row-tile HDR 8-entry exp7 LUT builder & 12-bit MMA packers
// ============================================================================
__global__ void build_tile_luts_hdr_kernel(const uint16_t *__restrict__ W,
                                           uint2 *__restrict__ tile_luts,
                                           int8_t *__restrict__ tile_maps,
                                           int total_nt, int K) {
  int nt = blockIdx.x;
  __shared__ int32_t hist[128];
  if (threadIdx.x < 128)
    hist[threadIdx.x] = 0;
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
    for (int i = 0; i < cut; ++i)
      low_cnt += hist[i];
    if (low_cnt > 0) {
      lut[0] = 0;
      int lo_e = max(1, e_max - 6);
      for (int i = 0; i < 7; ++i)
        lut[1 + i] = lo_e + i;
    } else {
      int lo_e = max(0, e_max - 7);
      for (int i = 0; i < 8; ++i)
        lut[i] = lo_e + i;
    }
    int8_t *tmap = tile_maps + static_cast<int64_t>(nt) * 128;
    for (int i = 0; i < 128; ++i)
      tmap[i] = -1;
    uint32_t l_lo = 0, l_hi = 0;
    for (int i = 0; i < 8; ++i) {
      tmap[lut[i]] = static_cast<int8_t>(i);
      if (i < 4)
        l_lo |= static_cast<uint32_t>(lut[i]) << (8 * i);
      else
        l_hi |= static_cast<uint32_t>(lut[i]) << (8 * (i - 4));
    }
    tile_luts[nt] = make_uint2(l_lo, l_hi);
  }
}

__global__ void pack_w1_interleaved_kernel(const uint16_t *__restrict__ W,
                                           uint8_t *__restrict__ lo_out,
                                           uint8_t *__restrict__ hi_out,
                                           const int8_t *__restrict__ tile_maps,
                                           const uint2 *__restrict__ raw_luts,
                                           uint2 *__restrict__ inter_luts,
                                           int E, int N_half, int K) {
  int nt_half = N_half >> 4;
  int e_nth = blockIdx.x;
  int e = e_nth / nt_half;
  int nt_g = e_nth % nt_half;
  int kt = blockIdx.y;
  int lane = threadIdx.x;
  int r = lane >> 2, c = lane & 3;
  int num_kt = K >> 5;

  if (kt == 0 && lane == 0) {
    inter_luts[e_nth * 2 + 0] =
        raw_luts[static_cast<int64_t>(e) * (2 * nt_half) + nt_g];
    inter_luts[e_nth * 2 + 1] =
        raw_luts[static_cast<int64_t>(e) * (2 * nt_half) + nt_g + nt_half];
  }

#pragma unroll
  for (int gu = 0; gu < 2; ++gu) {
    int64_t nt_full_idx =
        static_cast<int64_t>(e) * (2 * nt_half) + nt_g + gu * nt_half;
    const int8_t *tmap = tile_maps + nt_full_idx * 128;
    const uint16_t *tile_W = W + nt_full_idx * 16 * K;

    uint8_t lo_arr[16], nib_arr[16];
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
          uint8_t sgn =
              (tmap[0] == 0) ? 0 : static_cast<uint8_t>((u >> 15) & 1u);
          nib_arr[p] = static_cast<uint8_t>(sgn << 3);
        }
      }
    }
    int64_t out_idx =
        ((static_cast<int64_t>(e_nth) * num_kt + kt) * 2 + gu) * 32 + lane;
    uint4 lo_v;
    std::memcpy(&lo_v, lo_arr, 16);
    reinterpret_cast<uint4 *>(lo_out)[out_idx] = lo_v;
    uint32_t hx = 0, hy = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      hx |= (static_cast<uint32_t>(nib_arr[j] & 0xFu)) << (4 * j);
      hy |= (static_cast<uint32_t>(nib_arr[8 + j] & 0xFu)) << (4 * j);
    }
    reinterpret_cast<uint2 *>(hi_out)[out_idx] = make_uint2(hx, hy);
  }
}

__global__ void pack_plain_12bit_kernel(const uint16_t *__restrict__ W,
                                        uint8_t *__restrict__ lo_out,
                                        uint8_t *__restrict__ hi_out,
                                        const int8_t *__restrict__ tile_maps,
                                        int total_nt, int K) {
  int nt = blockIdx.x, kt = blockIdx.y, lane = threadIdx.x;
  int r = lane >> 2, c = lane & 3;
  const int8_t *tmap = tile_maps + static_cast<int64_t>(nt) * 128;
  int num_kt = K >> 5;
  int64_t tile_idx = static_cast<int64_t>(nt) * num_kt + kt;
  const uint16_t *tile_W = W + static_cast<int64_t>(nt) * 16 * K;
  uint8_t lo_arr[16], nib_arr[16];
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
  uint32_t hx = 0, hy = 0;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    hx |= (static_cast<uint32_t>(nib_arr[j] & 0xFu)) << (4 * j);
    hy |= (static_cast<uint32_t>(nib_arr[8 + j] & 0xFu)) << (4 * j);
  }
  reinterpret_cast<uint2 *>(hi_out)[tile_idx * 32 + lane] = make_uint2(hx, hy);
}

// ============================================================================
// 2. Coalesced Unpackers (for large-M prefill fallback without doubling VRAM)
// ============================================================================
__global__ void unpack_w1_inter_to_bf16_kernel(
    const uint4 *__restrict__ lo_in, const uint2 *__restrict__ hi_in,
    const uint2 *__restrict__ inter_luts, uint4 *__restrict__ W_out, int E,
    int N_half, int K) {
  const int nt_half = N_half >> 4;
  const int num_kt = K >> 5;
  const int e_nth = blockIdx.x;
  const int e = e_nth / nt_half;
  const int nt_g = e_nth % nt_half;
  const int kt = blockIdx.y * 4 + (threadIdx.x >> 5);
  if (kt >= num_kt)
    return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2, c = lane & 3;

  __shared__ uint32_t smem[4][16][16];
  const int k_vec_stride = K >> 3;

#pragma unroll
  for (int gu = 0; gu < 2; ++gu) {
    uint2 lut = inter_luts[e_nth * 2 + gu];
    int64_t in_idx =
        ((static_cast<int64_t>(e_nth) * num_kt + kt) * 2 + gu) * 32 + lane;
    uint4 lo = lo_in[in_idx];
    uint2 hi = hi_in[in_idx];

    uint32_t h0 = __byte_perm(lut.x, lut.y, (hi.x) & 0x7777u) |
                  __byte_perm(0x00008000u, 0u, (hi.x >> 3) & 0x1111u);
    uint32_t h1 = __byte_perm(lut.x, lut.y, (hi.x >> 16) & 0x7777u) |
                  __byte_perm(0x00008000u, 0u, (hi.x >> 19) & 0x1111u);
    uint32_t h2 = __byte_perm(lut.x, lut.y, (hi.y) & 0x7777u) |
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

    int64_t row_base =
        static_cast<int64_t>(e) * (2 * N_half) + (nt_g + gu * nt_half) * 16;
    const uint4 *s4 = reinterpret_cast<const uint4 *>(smem[wid]);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      int idx = p * 32 + lane;
      int rr = idx >> 2;
      int cc = idx & 3;
      W_out[(row_base + rr) * k_vec_stride + kt * 4 + cc] = s4[idx];
    }
    __syncwarp();
  }
}

__global__ void unpack_plain_to_bf16_kernel(const uint4 *__restrict__ lo_in,
                                            const uint2 *__restrict__ hi_in,
                                            const uint2 *__restrict__ tile_luts,
                                            uint4 *__restrict__ W_out,
                                            int total_nt, int K) {
  const int num_kt = K >> 5;
  const int nt = blockIdx.x;
  const int kt = blockIdx.y * 4 + (threadIdx.x >> 5);
  if (kt >= num_kt)
    return;
  const int wid = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = lane >> 2, c = lane & 3;

  __shared__ uint32_t smem[4][16][16];
  const int k_vec_stride = K >> 3;

  uint2 lut = tile_luts[nt];
  int64_t in_idx = (static_cast<int64_t>(nt) * num_kt + kt) * 32 + lane;
  uint4 lo = lo_in[in_idx];
  uint2 hi = hi_in[in_idx];

  uint32_t h0 = __byte_perm(lut.x, lut.y, (hi.x) & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.x >> 3) & 0x1111u);
  uint32_t h1 = __byte_perm(lut.x, lut.y, (hi.x >> 16) & 0x7777u) |
                __byte_perm(0x00008000u, 0u, (hi.x >> 19) & 0x1111u);
  uint32_t h2 = __byte_perm(lut.x, lut.y, (hi.y) & 0x7777u) |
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

// ============================================================================
// 3. Self-Contained Single-CTA Token-Expert Block Alignment (Parallel Scan)
// ============================================================================
__device__ __forceinline__ int warp_inclusive_scan(int val, int lane) {
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    int n = __shfl_up_sync(0xFFFFFFFFu, val, off);
    if (lane >= off)
      val += n;
  }
  return val;
}

__global__ void align_topk_blocks_kernel(const int32_t *__restrict__ topk_ids,
                                         int32_t *__restrict__ eids_cs,
                                         int32_t *__restrict__ sids,
                                         int32_t *__restrict__ aligned_blks,
                                         int32_t *__restrict__ inv_perm,
                                         int num_experts, int total_slots,
                                         int topk, int BM) {
  extern __shared__ int32_t smem[];
  int32_t *counts = smem;
  int32_t *row_off = counts + num_experts;
  int32_t *blk_off = row_off + num_experts;
  int32_t *cursor = blk_off + num_experts;

  __shared__ int32_t warp_r_totals[8];
  __shared__ int32_t warp_b_totals[8];
  __shared__ int32_t chunk_r_carry;
  __shared__ int32_t chunk_b_carry;

  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;

  for (int e = tid; e < num_experts; e += 256) {
    counts[e] = 0;
    cursor[e] = 0;
  }
  if (tid == 0) {
    chunk_r_carry = 0;
    chunk_b_carry = 0;
  }
  __syncthreads();

  for (int i = tid; i < total_slots; i += 256) {
    int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();

  // Parallel multi-warp exclusive prefix sum in chunks of 256 experts.
  for (int base = 0; base < num_experts; base += 256) {
    int e = base + tid;
    int c = (e < num_experts) ? counts[e] : 0;
    int nb = (c > 0) ? ((c + BM - 1) / BM) : 0;

    int r_inc = warp_inclusive_scan(c, lane);
    int b_inc = warp_inclusive_scan(nb, lane);
    if (lane == 31) {
      warp_r_totals[wid] = r_inc;
      warp_b_totals[wid] = b_inc;
    }
    __syncthreads();

    if (wid == 0) {
      int wr = (lane < 8) ? warp_r_totals[lane] : 0;
      int wb = (lane < 8) ? warp_b_totals[lane] : 0;
      wr = warp_inclusive_scan(wr, lane);
      wb = warp_inclusive_scan(wb, lane);
      if (lane < 8) {
        warp_r_totals[lane] = wr;
        warp_b_totals[lane] = wb;
      }
    }
    __syncthreads();

    int prev_r = chunk_r_carry + ((wid > 0) ? warp_r_totals[wid - 1] : 0);
    int prev_b = chunk_b_carry + ((wid > 0) ? warp_b_totals[wid - 1] : 0);
    if (e < num_experts) {
      row_off[e] = prev_r + (r_inc - c);
      blk_off[e] = prev_b + (b_inc - nb);
    }
    __syncthreads();
    if (tid == 0) {
      chunk_r_carry += warp_r_totals[7];
      chunk_b_carry += warp_b_totals[7];
    }
    __syncthreads();
  }

  if (tid == 0) {
    aligned_blks[0] = chunk_b_carry;
  }

  int4 *eids4 = reinterpret_cast<int4 *>(eids_cs);
  for (int e = tid; e < num_experts; e += 256) {
    int c = counts[e];
    if (c > 0) {
      int b0 = blk_off[e];
      int r0 = row_off[e];
      int nb = (c + BM - 1) / BM;
      for (int b = 0; b < nb; ++b) {
        eids4[b0 + b] = make_int4(e, c, b0, r0);
      }
      int rem = c - (nb - 1) * BM;
      int tail_base = (b0 + nb - 1) * BM;
      for (int r = rem; r < BM; ++r) {
        sids[tail_base + r] = -1;
      }
    }
  }

  for (int i = tid; i < total_slots; i += 256) {
    int e = topk_ids[i];
    if (e >= 0 && e < num_experts) {
      int pos = atomicAdd(&cursor[e], 1);
      int b_in_e = pos / BM;
      int r_in_b = pos % BM;
      sids[(blk_off[e] + b_in_e) * BM + r_in_b] = i / topk;
      inv_perm[i] = row_off[e] + pos;
    } else {
      inv_perm[i] = -1;
    }
  }
}

// ============================================================================
// 4. 12-bit PRMT-LUT8 TensorCore MoE G1 + Fused SiLU*up Kernel
// ============================================================================
template <int BM, int WARPS_N, int WARPS_K, int BK, int MIN_BLKS>
__global__ __launch_bounds__(
    WARPS_N *WARPS_K * 32,
    MIN_BLKS) void ppu_moe_12bit_g1_silu_kernel(const __nv_bfloat16
                                                    *__restrict__ A,
                                                const uint4 *__restrict__ W1_lo,
                                                const uint2 *__restrict__ W1_hi,
                                                const uint2
                                                    *__restrict__ W1_luts,
                                                cutlass::bfloat16_t
                                                    *__restrict__ out2,
                                                const int32_t
                                                    *__restrict__ eids_cs,
                                                const int32_t
                                                    *__restrict__ sids,
                                                const int32_t
                                                    *__restrict__ aligned_blks,
                                                int M, int N_half, int K) {
  const int m_blk = blockIdx.y;
  if (m_blk >= aligned_blks[0])
    return;

  int4 d = reinterpret_cast<const int4 *>(eids_cs)[m_blk];
  const int eid = d.x;
  const int m_blk_in_grp = m_blk - d.z;
  const int row_off = d.w + m_blk_in_grp * BM;
  const int valid = min(BM, d.y - m_blk_in_grp * BM);

  static constexpr int kThreads = WARPS_N * WARPS_K * 32;
  static constexpr int kMmasM = BM / 16;
  static constexpr int kRowStride = BK + 8;
  static constexpr int kStageElems = BM * kRowStride;
  static constexpr int kSmemABytes = 2 * kStageElems * 2;
  static constexpr int kReduceFloats =
      (WARPS_K > 1) ? (WARPS_K - 1) * WARPS_N * 32 * kMmasM * 2 * 8 : 0;
  static constexpr int kSmemBytes = (kSmemABytes + BM * 4 > kReduceFloats * 4)
                                        ? (kSmemABytes + BM * 4)
                                        : (kReduceFloats * 4);

  extern __shared__ __align__(128) char smem_raw[];
  uint16_t *smem_A = reinterpret_cast<uint16_t *>(smem_raw);
  int32_t *smem_tok = reinterpret_cast<int32_t *>(smem_raw + kSmemABytes);

  const int tid = threadIdx.x;
  if (tid < BM) {
    int sid = sids[m_blk * BM + tid];
    smem_tok[tid] = (tid < valid && sid >= 0 && sid < M) ? sid : -1;
  }
  const int vecs_per_row = BK >> 3;
  const int pad_rows = BM - valid;
  if (pad_rows > 0) {
    int pad_vecs = pad_rows * vecs_per_row;
    for (int v = tid; v < pad_vecs; v += kThreads) {
      int r = valid + (v / vecs_per_row);
      int c8 = (v % vecs_per_row) << 3;
      *reinterpret_cast<uint4 *>(smem_A + r * kRowStride + c8) =
          make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint4 *>(smem_A + kStageElems + r * kRowStride + c8) =
          make_uint4(0u, 0u, 0u, 0u);
    }
  }
  __syncthreads();

  const int warp_id = __shfl_sync(0xFFFFFFFFU, tid >> 5, 0);
  const int lane = tid & 31;
  const int warp_n = warp_id % WARPS_N;
  const int warp_k = warp_id / WARPS_N;

  const int nt_half = N_half >> 4;
  const int nt_g = blockIdx.x * WARPS_N + warp_n;
  const int64_t e_nth = static_cast<int64_t>(eid) * nt_half + nt_g;

  const uint2 lut_g = W1_luts[e_nth * 2 + 0];
  const uint2 lut_u = W1_luts[e_nth * 2 + 1];

  const int num_kt = K >> 5;
  const uint4 *b_lo_base = W1_lo + (e_nth * num_kt) * 64 + lane;
  const uint2 *b_hi_base = W1_hi + (e_nth * num_kt) * 64 + lane;

  float accum[kMmasM][2][8];
#pragma unroll
  for (int m = 0; m < kMmasM; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        accum[m][n][i] = 0.0f;

  static constexpr int kKPerWarp = BK / WARPS_K;
  static constexpr int kSuperTilesPerWarp = kKPerWarp / 32;
  const int num_k_stages = K / BK;
  const int t_row = lane >> 2, t_col = lane & 3;
  const int valid_vecs = valid * vecs_per_row;
  const int stride32 = kRowStride >> 1;

  for (int v = tid; v < valid_vecs; v += kThreads) {
    int r = v / vecs_per_row;
    int c8 = (v % vecs_per_row) << 3;
    int tok = smem_tok[r];
    uint4 val = (tok >= 0) ? *reinterpret_cast<const uint4 *>(
                                 A + static_cast<int64_t>(tok) * K + c8)
                           : make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint4 *>(smem_A + r * kRowStride + c8) = val;
  }
  int kt0 = warp_k * kSuperTilesPerWarp;
  uint4 cg_lo = b_lo_base[kt0 * 64], cu_lo = b_lo_base[kt0 * 64 + 32];
  uint2 cg_hi = b_hi_base[kt0 * 64], cu_hi = b_hi_base[kt0 * 64 + 32];
  __syncthreads();

  for (int ks = 0; ks < num_k_stages; ++ks) {
    int cur_s = ks & 1;
    int nxt_s = cur_s ^ 1;
    if (ks + 1 < num_k_stages) {
      int k_off_n = (ks + 1) * BK;
      uint16_t *dst_A = smem_A + nxt_s * kStageElems;
      for (int v = tid; v < valid_vecs; v += kThreads) {
        int r = v / vecs_per_row;
        int c8 = (v % vecs_per_row) << 3;
        int tok = smem_tok[r];
        uint4 val = (tok >= 0)
                        ? *reinterpret_cast<const uint4 *>(
                              A + static_cast<int64_t>(tok) * K + k_off_n + c8)
                        : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4 *>(dst_A + r * kRowStride + c8) = val;
      }
    }

    const uint32_t *sA32 =
        reinterpret_cast<const uint32_t *>(smem_A + cur_s * kStageElems);

#pragma unroll
    for (int st = 0; st < kSuperTilesPerWarp; ++st) {
      bool has_nxt = (st + 1 < kSuperTilesPerWarp) || (ks + 1 < num_k_stages);
      uint4 ng_lo, nu_lo;
      uint2 ng_hi, nu_hi;
      if (has_nxt) {
        int nxt_kt =
            (st + 1 < kSuperTilesPerWarp)
                ? (ks * (BK >> 5) + warp_k * kSuperTilesPerWarp + st + 1)
                : ((ks + 1) * (BK >> 5) + warp_k * kSuperTilesPerWarp);
        ng_lo = b_lo_base[nxt_kt * 64];
        ng_hi = b_hi_base[nxt_kt * 64];
        nu_lo = b_lo_base[nxt_kt * 64 + 32];
        nu_hi = b_hi_base[nxt_kt * 64 + 32];
      }

      int k_sub_base = (warp_k * kSuperTilesPerWarp + st) * 32;
      const int c32 = (k_sub_base >> 1) + t_col;

      uint32_t hg0 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.x) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cg_hi.x >> 3) & 0x1111u);
      uint32_t hg1 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.x >> 16) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cg_hi.x >> 19) & 0x1111u);
      uint32_t bg0[4] = {__byte_perm(cg_lo.x, hg0, 0x5140u),
                         __byte_perm(cg_lo.x, hg0, 0x7362u),
                         __byte_perm(cg_lo.y, hg1, 0x5140u),
                         __byte_perm(cg_lo.y, hg1, 0x7362u)};
      uint32_t hu0 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.x) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cu_hi.x >> 3) & 0x1111u);
      uint32_t hu1 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.x >> 16) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cu_hi.x >> 19) & 0x1111u);
      uint32_t bu0[4] = {__byte_perm(cu_lo.x, hu0, 0x5140u),
                         __byte_perm(cu_lo.x, hu0, 0x7362u),
                         __byte_perm(cu_lo.y, hu1, 0x5140u),
                         __byte_perm(cu_lo.y, hu1, 0x7362u)};
#pragma unroll
      for (int m = 0; m < kMmasM; ++m) {
        int r0 = m * 16 + t_row;
        uint32_t fa[4] = {
            sA32[r0 * stride32 + c32], sA32[(r0 + 8) * stride32 + c32],
            sA32[r0 * stride32 + c32 + 4], sA32[(r0 + 8) * stride32 + c32 + 4]};
        deep_gemm::mma::Bf16MmaAtom::mma(accum[m][0], fa, bg0, accum[m][0]);
        deep_gemm::mma::Bf16MmaAtom::mma(accum[m][1], fa, bu0, accum[m][1]);
      }

      uint32_t hg2 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.y) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cg_hi.y >> 3) & 0x1111u);
      uint32_t hg3 = __byte_perm(lut_g.x, lut_g.y, (cg_hi.y >> 16) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cg_hi.y >> 19) & 0x1111u);
      bg0[0] = __byte_perm(cg_lo.z, hg2, 0x5140u);
      bg0[1] = __byte_perm(cg_lo.z, hg2, 0x7362u);
      bg0[2] = __byte_perm(cg_lo.w, hg3, 0x5140u);
      bg0[3] = __byte_perm(cg_lo.w, hg3, 0x7362u);

      uint32_t hu2 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.y) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cu_hi.y >> 3) & 0x1111u);
      uint32_t hu3 = __byte_perm(lut_u.x, lut_u.y, (cu_hi.y >> 16) & 0x7777u) |
                     __byte_perm(0x00008000u, 0u, (cu_hi.y >> 19) & 0x1111u);
      bu0[0] = __byte_perm(cu_lo.z, hu2, 0x5140u);
      bu0[1] = __byte_perm(cu_lo.z, hu2, 0x7362u);
      bu0[2] = __byte_perm(cu_lo.w, hu3, 0x5140u);
      bu0[3] = __byte_perm(cu_lo.w, hu3, 0x7362u);

      const int c32_1 = c32 + 8;
#pragma unroll
      for (int m = 0; m < kMmasM; ++m) {
        int r0 = m * 16 + t_row;
        uint32_t fa[4] = {sA32[r0 * stride32 + c32_1],
                          sA32[(r0 + 8) * stride32 + c32_1],
                          sA32[r0 * stride32 + c32_1 + 4],
                          sA32[(r0 + 8) * stride32 + c32_1 + 4]};
        deep_gemm::mma::Bf16MmaAtom::mma(accum[m][0], fa, bg0, accum[m][0]);
        deep_gemm::mma::Bf16MmaAtom::mma(accum[m][1], fa, bu0, accum[m][1]);
      }
      if (has_nxt) {
        cg_lo = ng_lo;
        cg_hi = ng_hi;
        cu_lo = nu_lo;
        cu_hi = nu_hi;
      }
    }
    __syncthreads();
  }

  using WKR = deep_gemm::epilogue::WarpKReduce<WARPS_K, WARPS_N, kMmasM, 2, 8,
                                               kSmemBytes / 4>;
  WKR::run(accum, reinterpret_cast<float *>(smem_raw), warp_n, warp_k, lane);

  if (warp_k == 0) {
    float res[kMmasM][1][8];
#pragma unroll
    for (int m = 0; m < kMmasM; ++m) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float g = accum[m][0][i];
        float u = accum[m][1][i];
        res[m][0][i] = (g / (1.0f + __expf(-g))) * u;
      }
    }
    using EpBF16 =
        deep_gemm::epilogue::Epilogue<cutlass::bfloat16_t,
                                      deep_gemm::mma::Tc02Mma16x16x16CLayout,
                                      BM, 16, true, true>;
    EpBF16::store(row_off, blockIdx.x * (WARPS_N * 16), 0, warp_n, lane, out2,
                  N_half, row_off + valid, N_half, res);
  }
}

// ============================================================================
// 5. 12-bit PRMT-LUT8 TensorCore MoE G2 Kernel (AIU DMA + ldmatrix)
// ============================================================================
template <int BM, int WARPS_N, int N_TILES, int WARPS_K, int BK, int STAGES,
          int MIN_BLKS>
__global__ __launch_bounds__(
    WARPS_N *WARPS_K * 32,
    MIN_BLKS) void ppu_moe_12bit_g2_aiu_kernel(const cutlass::bfloat16_t
                                                   *__restrict__ A,
                                               const uint4 *__restrict__ W2_lo,
                                               const uint2 *__restrict__ W2_hi,
                                               const uint2
                                                   *__restrict__ W2_luts,
                                               cutlass::bfloat16_t
                                                   *__restrict__ out3,
                                               const int32_t
                                                   *__restrict__ eids_cs,
                                               const int32_t
                                                   *__restrict__ aligned_blks,
                                               int N2, int K2) {
  const int m_blk = blockIdx.y;
  if (m_blk >= aligned_blks[0])
    return;

  int4 d = reinterpret_cast<const int4 *>(eids_cs)[m_blk];
  const int eid = d.x;
  const int m_blk_in_grp = m_blk - d.z;
  const int row_off = d.w + m_blk_in_grp * BM;
  const int valid = min(BM, d.y - m_blk_in_grp * BM);

  static constexpr int kMmasM = BM / 16;
  static constexpr int kSmemAStageElems = BM * BK;
  static constexpr int kSmemABytes =
      STAGES * kSmemAStageElems * sizeof(cutlass::bfloat16_t);
  static constexpr int kReduceFloats =
      (WARPS_K > 1) ? (WARPS_K - 1) * WARPS_N * 32 * kMmasM * N_TILES * 8 : 0;
  static constexpr int kSmemBytes =
      (kSmemABytes > kReduceFloats * 4) ? kSmemABytes : (kReduceFloats * 4);

  extern __shared__ __align__(128) char smem_raw[];
  cutlass::bfloat16_t *smem_A =
      reinterpret_cast<cutlass::bfloat16_t *>(smem_raw);

  const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x >> 5, 0);
  const int lane = threadIdx.x & 31;
  const int warp_n = warp_id % WARPS_N;
  const int warp_k = warp_id / WARPS_N;

  const int nt_total = N2 >> 4;
  const int nt0 = (blockIdx.x * WARPS_N + warp_n) * N_TILES;
  const int num_kt = K2 >> 5;
  const int num_k_stages = K2 / BK;

  uint2 luts[N_TILES];
  const uint4 *b_lo_base[N_TILES];
  const uint2 *b_hi_base[N_TILES];
#pragma unroll
  for (int t = 0; t < N_TILES; ++t) {
    int64_t e_nt = static_cast<int64_t>(eid) * nt_total + (nt0 + t);
    luts[t] = W2_luts[e_nt];
    b_lo_base[t] = W2_lo + (e_nt * num_kt) * 32 + lane;
    b_hi_base[t] = W2_hi + (e_nt * num_kt) * 32 + lane;
  }

  float accum[kMmasM][N_TILES][8];
#pragma unroll
  for (int m = 0; m < kMmasM; ++m)
#pragma unroll
    for (int t = 0; t < N_TILES; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        accum[m][t][i] = 0.0f;

  using G2S_A = deep_gemm::copy::AiuG2SAtom<cutlass::bfloat16_t, BM, BK, 1>;
  using S2R_A = deep_gemm::copy::TsmS2RAtom<cutlass::bfloat16_t, BM, BK, false>;
  static constexpr int kRowStride16B = (BK * 2 > 128 ? 128 : BK * 2) / 16;
  static constexpr int kMmaMStride16B = 16 * kRowStride16B;

  int tsm_a_stage[STAGES];
#pragma unroll
  for (int s = 0; s < STAGES; ++s)
    tsm_a_stage[s] =
        deep_gemm::arch::smem_ptr_to_tsm_base(smem_A + s * kSmemAStageElems, 0);

  static constexpr int kKPerWarp = BK / WARPS_K;
  static constexpr int kSuperTilesPerWarp = kKPerWarp / 32;

  if (warp_id == 0) {
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
      if (s < num_k_stages)
        G2S_A::load(smem_A + s * kSmemAStageElems, A, row_off + valid, K2,
                    row_off, s * BK);
      cutlass::arch::cp_async_fence();
    }
  }

  int kt0 = warp_k * kSuperTilesPerWarp;
  uint4 cur_lo[N_TILES];
  uint2 cur_hi[N_TILES];
#pragma unroll
  for (int t = 0; t < N_TILES; ++t) {
    cur_lo[t] = b_lo_base[t][kt0 * 32];
    cur_hi[t] = b_hi_base[t][kt0 * 32];
  }

  for (int ks = 0; ks < num_k_stages; ++ks) {
    int cur_stage = ks % STAGES;
    int next_ks = ks + (STAGES - 1);
    if (warp_id == 0) {
      if (next_ks < num_k_stages)
        G2S_A::load(smem_A + (next_ks % STAGES) * kSmemAStageElems, A,
                    row_off + valid, K2, row_off, next_ks * BK);
      cutlass::arch::cp_async_fence();
      cutlass::arch::cp_async_wait<STAGES - 1>();
    }
    __syncthreads();
    int tsm_base = tsm_a_stage[cur_stage];

#pragma unroll
    for (int st = 0; st < kSuperTilesPerWarp; ++st) {
      bool has_nxt = (st + 1 < kSuperTilesPerWarp) || (ks + 1 < num_k_stages);
      uint4 nxt_lo[N_TILES];
      uint2 nxt_hi[N_TILES];
      if (has_nxt) {
        int nxt_kt =
            (st + 1 < kSuperTilesPerWarp)
                ? (ks * (BK >> 5) + warp_k * kSuperTilesPerWarp + st + 1)
                : ((ks + 1) * (BK >> 5) + warp_k * kSuperTilesPerWarp);
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          nxt_lo[t] = b_lo_base[t][nxt_kt * 32];
          nxt_hi[t] = b_hi_base[t][nxt_kt * 32];
        }
      }

      int k_step0 = (warp_k * kSuperTilesPerWarp + st) * 2;
      uint32_t b0[N_TILES][4];
#pragma unroll
      for (int t = 0; t < N_TILES; ++t) {
        uint32_t h0 =
            __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x) & 0x7777u) |
            __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 3) & 0x1111u);
        uint32_t h1 =
            __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].x >> 16) & 0x7777u) |
            __byte_perm(0x00008000u, 0u, (cur_hi[t].x >> 19) & 0x1111u);
        b0[t][0] = __byte_perm(cur_lo[t].x, h0, 0x5140u);
        b0[t][1] = __byte_perm(cur_lo[t].x, h0, 0x7362u);
        b0[t][2] = __byte_perm(cur_lo[t].y, h1, 0x5140u);
        b0[t][3] = __byte_perm(cur_lo[t].y, h1, 0x7362u);
      }
      uint32_t fa[2][4];
      S2R_A::load(tsm_base, k_step0, fa[0]);
#pragma unroll
      for (int m = 0; m < kMmasM; ++m) {
        if (m + 1 < kMmasM)
          S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0,
                      fa[(m + 1) & 1]);
#pragma unroll
        for (int t = 0; t < N_TILES; ++t)
          deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t],
                                           accum[m][t]);
      }

#pragma unroll
      for (int t = 0; t < N_TILES; ++t) {
        uint32_t h2 =
            __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y) & 0x7777u) |
            __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 3) & 0x1111u);
        uint32_t h3 =
            __byte_perm(luts[t].x, luts[t].y, (cur_hi[t].y >> 16) & 0x7777u) |
            __byte_perm(0x00008000u, 0u, (cur_hi[t].y >> 19) & 0x1111u);
        b0[t][0] = __byte_perm(cur_lo[t].z, h2, 0x5140u);
        b0[t][1] = __byte_perm(cur_lo[t].z, h2, 0x7362u);
        b0[t][2] = __byte_perm(cur_lo[t].w, h3, 0x5140u);
        b0[t][3] = __byte_perm(cur_lo[t].w, h3, 0x7362u);
      }
      S2R_A::load(tsm_base, k_step0 + 1, fa[0]);
#pragma unroll
      for (int m = 0; m < kMmasM; ++m) {
        if (m + 1 < kMmasM)
          S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0 + 1,
                      fa[(m + 1) & 1]);
#pragma unroll
        for (int t = 0; t < N_TILES; ++t)
          deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t],
                                           accum[m][t]);
      }

      if (has_nxt) {
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          cur_lo[t] = nxt_lo[t];
          cur_hi[t] = nxt_hi[t];
        }
      }
    }
    __syncthreads();
  }
  if (warp_id == 0)
    cutlass::arch::cp_async_wait<0>();
  __syncthreads();

  using WKR = deep_gemm::epilogue::WarpKReduce<WARPS_K, WARPS_N, kMmasM,
                                               N_TILES, 8, kSmemBytes / 4>;
  WKR::run(accum, reinterpret_cast<float *>(smem_raw), warp_n, warp_k, lane);

  if (warp_k == 0) {
    using EpBF16 =
        deep_gemm::epilogue::Epilogue<cutlass::bfloat16_t,
                                      deep_gemm::mma::Tc02Mma16x16x16CLayout,
                                      BM, N_TILES * 16, true, true>;
    EpBF16::store(row_off, blockIdx.x * (WARPS_N * N_TILES * 16), 0, warp_n,
                  lane, out3, N2, row_off + valid, N2, accum);
  }
}

// ============================================================================
// 6. Vectorized Weighted Reduce (gather out3 via inv_perm * topk_weights)
// ============================================================================
__global__ void moe_weighted_reduce_kernel(
    const uint4 *__restrict__ out3_v, const int32_t *__restrict__ inv_perm,
    const float *__restrict__ topk_weights, uint4 *__restrict__ output_v, int M,
    int h_vecs, int topk, float scale) {
  int tok = blockIdx.y;
  int vec = blockIdx.x * blockDim.x + threadIdx.x;
  if (tok >= M || vec >= h_vecs)
    return;

  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int base = tok * topk;
  for (int k = 0; k < topk; ++k) {
    int row = inv_perm[base + k];
    if (row >= 0) {
      float w = topk_weights[base + k] * scale;
      uint4 v = out3_v[static_cast<int64_t>(row) * h_vecs + vec];
      const __nv_bfloat162 *b2 = reinterpret_cast<const __nv_bfloat162 *>(&v);
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        float2 f2 = __bfloat1622float2(b2[p]);
        acc[2 * p + 0] += w * f2.x;
        acc[2 * p + 1] += w * f2.y;
      }
    }
  }
  uint4 out_v;
  __nv_bfloat162 *o2 = reinterpret_cast<__nv_bfloat162 *>(&out_v);
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    o2[p] = __floats2bfloat162_rn(acc[2 * p + 0], acc[2 * p + 1]);
  }
  output_v[static_cast<int64_t>(tok) * h_vecs + vec] = out_v;
}

template <int BM, int WN, int WK, int BK, int MB>
static void launch_g1(torch::Tensor A, torch::Tensor lo, torch::Tensor hi,
                      torch::Tensor luts, torch::Tensor out2,
                      torch::Tensor eids, torch::Tensor sids,
                      torch::Tensor ab) {
  static constexpr int kM = BM / 16;
  static constexpr int kSA = 2 * BM * (BK + 8) * 2 + BM * 4;
  static constexpr int kRed =
      (WK > 1) ? (WK - 1) * WN * 32 * kM * 2 * 8 * 4 : 0;
  static constexpr int kSmem = kSA > kRed ? kSA : kRed;
  static std::atomic<uint64_t> attr_set_mask{0};
  ensure_max_dynamic_smem(ppu_moe_12bit_g1_silu_kernel<BM, WN, WK, BK, MB>,
                          kSmem, attr_set_mask);
  int M = static_cast<int>(A.size(0));
  int K = static_cast<int>(A.size(1));
  int N_half = static_cast<int>(out2.size(1));
  dim3 grid(N_half / (WN * 16), static_cast<int>(eids.size(0)));
  ppu_moe_12bit_g1_silu_kernel<BM, WN, WK, BK, MB>
      <<<grid, WN * WK * 32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const __nv_bfloat16 *>(A.data_ptr()),
          reinterpret_cast<const uint4 *>(lo.data_ptr()),
          reinterpret_cast<const uint2 *>(hi.data_ptr()),
          reinterpret_cast<const uint2 *>(luts.data_ptr()),
          reinterpret_cast<cutlass::bfloat16_t *>(out2.data_ptr()),
          eids.data_ptr<int32_t>(), sids.data_ptr<int32_t>(),
          ab.data_ptr<int32_t>(), M, N_half, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM, int WN, int NT, int WK, int BK, int ST, int MB>
static void launch_g2(torch::Tensor A, torch::Tensor lo, torch::Tensor hi,
                      torch::Tensor luts, torch::Tensor out3,
                      torch::Tensor eids, torch::Tensor ab) {
  static constexpr int kM = BM / 16;
  static constexpr int kSA = ST * BM * BK * 2;
  static constexpr int kRed =
      (WK > 1) ? (WK - 1) * WN * 32 * kM * NT * 8 * 4 : 0;
  static constexpr int kSmem = kSA > kRed ? kSA : kRed;
  static std::atomic<uint64_t> attr_set_mask{0};
  ensure_max_dynamic_smem(
      ppu_moe_12bit_g2_aiu_kernel<BM, WN, NT, WK, BK, ST, MB>, kSmem,
      attr_set_mask);
  int K2 = static_cast<int>(A.size(1));
  int N2 = static_cast<int>(out3.size(1));
  dim3 grid(N2 / (WN * NT * 16), static_cast<int>(eids.size(0)));
  ppu_moe_12bit_g2_aiu_kernel<BM, WN, NT, WK, BK, ST, MB>
      <<<grid, WN * WK * 32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const cutlass::bfloat16_t *>(A.data_ptr()),
          reinterpret_cast<const uint4 *>(lo.data_ptr()),
          reinterpret_cast<const uint2 *>(hi.data_ptr()),
          reinterpret_cast<const uint2 *>(luts.data_ptr()),
          reinterpret_cast<cutlass::bfloat16_t *>(out3.data_ptr()),
          eids.data_ptr<int32_t>(), ab.data_ptr<int32_t>(), N2, K2);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
pack_moe_w1_12bit_inter_cuda(torch::Tensor W) {
  TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 &&
                  W.is_contiguous() && W.dim() == 3,
              "W13 must be contiguous 3D CUDA BF16");
  const c10::cuda::CUDAGuard device_guard(W.device());
  int64_t E64 = W.size(0);
  int64_t N64 = W.size(1);
  int64_t K64 = W.size(2);
  TORCH_CHECK(E64 > 0 && N64 > 0 && K64 > 0 && N64 % 256 == 0 &&
                  K64 % 256 == 0 && K64 / 32 <= 65535 &&
                  E64 * (N64 / 16) <= INT32_MAX,
              "W13 must satisfy E>0, (2*I)>0 (%256==0), H>0 (%256==0), and "
              "H/32<=65535");
  int E = static_cast<int>(E64);
  int N = static_cast<int>(N64);
  int K = static_cast<int>(K64);
  int num_nt = N / 16, N_half = N / 2, nt_half = N_half / 16;
  auto stream = at::cuda::getCurrentCUDAStream();
  auto raw_luts = torch::empty(
      {E, num_nt, 2},
      torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
  auto maps = torch::empty(
      {E, num_nt, 128},
      torch::TensorOptions().dtype(torch::kInt8).device(W.device()));
  build_tile_luts_hdr_kernel<<<E * num_nt, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t *>(W.data_ptr()),
      reinterpret_cast<uint2 *>(raw_luts.data_ptr()), maps.data_ptr<int8_t>(),
      E * num_nt, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto inter_luts = torch::empty(
      {E, nt_half, 2, 2},
      torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
  auto lo = torch::empty({E, nt_half, K / 32, 2, 32, 16}, opts_u8);
  auto hi = torch::empty({E, nt_half, K / 32, 2, 32, 8}, opts_u8);
  pack_w1_interleaved_kernel<<<dim3(E * nt_half, K / 32), 32, 0, stream>>>(
      reinterpret_cast<const uint16_t *>(W.data_ptr()), lo.data_ptr<uint8_t>(),
      hi.data_ptr<uint8_t>(), maps.data_ptr<int8_t>(),
      reinterpret_cast<const uint2 *>(raw_luts.data_ptr()),
      reinterpret_cast<uint2 *>(inter_luts.data_ptr()), E, N_half, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(lo, hi, inter_luts);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
pack_moe_w2_12bit_cuda(torch::Tensor W) {
  TORCH_CHECK(W.is_cuda() && W.dtype() == torch::kBFloat16 &&
                  W.is_contiguous() && W.dim() == 3,
              "W2 must be contiguous 3D CUDA BF16");
  const c10::cuda::CUDAGuard device_guard(W.device());
  int64_t E64 = W.size(0);
  int64_t N64 = W.size(1);
  int64_t K64 = W.size(2);
  TORCH_CHECK(E64 > 0 && N64 > 0 && K64 > 0 && N64 % 256 == 0 &&
                  K64 % 128 == 0 && K64 / 32 <= 65535 &&
                  E64 * (N64 / 16) <= INT32_MAX,
              "W2 must satisfy E>0, H>0 (%256==0), I>0 (%128==0), and "
              "I/32<=65535");
  int K = static_cast<int>(K64);
  int total_nt = static_cast<int>(E64 * (N64 / 16));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto luts = torch::empty(
      {total_nt, 2},
      torch::TensorOptions().dtype(torch::kUInt32).device(W.device()));
  auto maps = torch::empty(
      {total_nt, 128},
      torch::TensorOptions().dtype(torch::kInt8).device(W.device()));
  build_tile_luts_hdr_kernel<<<total_nt, 256, 0, stream>>>(
      reinterpret_cast<const uint16_t *>(W.data_ptr()),
      reinterpret_cast<uint2 *>(luts.data_ptr()), maps.data_ptr<int8_t>(),
      total_nt, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
  auto lo = torch::empty({total_nt, K / 32, 32, 16}, opts_u8);
  auto hi = torch::empty({total_nt, K / 32, 32, 8}, opts_u8);
  pack_plain_12bit_kernel<<<dim3(total_nt, K / 32), 32, 0, stream>>>(
      reinterpret_cast<const uint16_t *>(W.data_ptr()), lo.data_ptr<uint8_t>(),
      hi.data_ptr<uint8_t>(), maps.data_ptr<int8_t>(), total_nt, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(lo, hi, luts);
}

void unpack_moe_w1_inter_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi,
                                      torch::Tensor luts, torch::Tensor dst) {
  TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 &&
                  dst.is_contiguous() && dst.dim() == 3,
              "dst must be contiguous 3D CUDA BF16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0,
              "dst must be 16-byte aligned");
  TORCH_CHECK(lo.is_cuda() && hi.is_cuda() && luts.is_cuda() &&
                  lo.is_contiguous() && hi.is_contiguous() &&
                  luts.is_contiguous() && lo.dtype() == torch::kUInt8 &&
                  hi.dtype() == torch::kUInt8 && luts.dtype() == torch::kUInt32,
              "lo/hi (uint8) and luts (uint32) must be contiguous CUDA "
              "tensors");
  TORCH_CHECK(lo.device() == dst.device() && hi.device() == dst.device() &&
                  luts.device() == dst.device(),
              "All unpack_moe_w1_inter_to_bf16_cuda tensors must reside on the "
              "same CUDA device");
  const c10::cuda::CUDAGuard device_guard(dst.device());
  int64_t E64 = dst.size(0);
  int64_t N64 = dst.size(1);
  int64_t K64 = dst.size(2);
  TORCH_CHECK(E64 > 0 && N64 > 0 && K64 > 0 && N64 % 256 == 0 &&
                  K64 % 256 == 0 && (K64 / 32 + 3) / 4 <= 65535 &&
                  E64 * (N64 / 32) <= INT32_MAX,
              "dst must satisfy E>0, (2*I)%256==0, H%256==0, and valid grid "
              "dimensions");
  int E = static_cast<int>(E64);
  int N = static_cast<int>(N64);
  int K = static_cast<int>(K64);
  int N_half = N / 2, nt_half = N_half / 16, num_kt = K / 32;
  int64_t expected_lo =
      static_cast<int64_t>(E) * nt_half * num_kt * 2 * 32 * 16;
  int64_t expected_hi = static_cast<int64_t>(E) * nt_half * num_kt * 2 * 32 * 8;
  int64_t expected_luts = static_cast<int64_t>(E) * nt_half * 2 * 2;
  TORCH_CHECK(lo.numel() == expected_lo && hi.numel() == expected_hi &&
                  luts.numel() == expected_luts,
              "Packed W13 tensor sizes do not match dst shape");
  dim3 grid(E * nt_half, (num_kt + 3) / 4);
  unpack_w1_inter_to_bf16_kernel<<<grid, 128, 0,
                                   at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4 *>(lo.data_ptr()),
      reinterpret_cast<const uint2 *>(hi.data_ptr()),
      reinterpret_cast<const uint2 *>(luts.data_ptr()),
      reinterpret_cast<uint4 *>(dst.data_ptr()), E, N_half, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void unpack_moe_w2_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi,
                                torch::Tensor luts, torch::Tensor dst) {
  TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 &&
                  dst.is_contiguous() && dst.dim() == 3,
              "dst must be contiguous 3D CUDA BF16");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0,
              "dst must be 16-byte aligned");
  TORCH_CHECK(lo.is_cuda() && hi.is_cuda() && luts.is_cuda() &&
                  lo.is_contiguous() && hi.is_contiguous() &&
                  luts.is_contiguous() && lo.dtype() == torch::kUInt8 &&
                  hi.dtype() == torch::kUInt8 && luts.dtype() == torch::kUInt32,
              "lo/hi (uint8) and luts (uint32) must be contiguous CUDA "
              "tensors");
  TORCH_CHECK(lo.device() == dst.device() && hi.device() == dst.device() &&
                  luts.device() == dst.device(),
              "All unpack_moe_w2_to_bf16_cuda tensors must reside on the same "
              "CUDA device");
  const c10::cuda::CUDAGuard device_guard(dst.device());
  int64_t total_rows_64 = dst.size(0) * dst.size(1);
  int64_t K64 = dst.size(2);
  TORCH_CHECK(dst.size(0) > 0 && dst.size(1) > 0 && total_rows_64 > 0 &&
                  K64 > 0 && total_rows_64 % 16 == 0 && K64 % 32 == 0 &&
                  total_rows_64 / 16 <= INT32_MAX &&
                  (K64 / 32 + 3) / 4 <= 65535,
              "dst must satisfy total_rows>0 (%16==0), K>0 (%32==0), and "
              "valid grid dimensions");
  int total_nt = static_cast<int>(total_rows_64 / 16);
  int K = static_cast<int>(K64);
  int num_kt = K / 32;
  int64_t expected_lo = static_cast<int64_t>(total_nt) * num_kt * 32 * 16;
  int64_t expected_hi = static_cast<int64_t>(total_nt) * num_kt * 32 * 8;
  int64_t expected_luts = static_cast<int64_t>(total_nt) * 2;
  TORCH_CHECK(lo.numel() == expected_lo && hi.numel() == expected_hi &&
                  luts.numel() == expected_luts,
              "Packed W2 tensor sizes do not match dst shape");
  dim3 grid(total_nt, (num_kt + 3) / 4);
  unpack_plain_to_bf16_kernel<<<grid, 128, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4 *>(lo.data_ptr()),
      reinterpret_cast<const uint2 *>(hi.data_ptr()),
      reinterpret_cast<const uint2 *>(luts.data_ptr()),
      reinterpret_cast<uint4 *>(dst.data_ptr()), total_nt, K);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void moe_12bit_forward_cuda(torch::Tensor A, torch::Tensor w1_lo,
                            torch::Tensor w1_hi, torch::Tensor w1_luts,
                            torch::Tensor w2_lo, torch::Tensor w2_hi,
                            torch::Tensor w2_luts, torch::Tensor topk_ids,
                            torch::Tensor topk_weights, torch::Tensor output,
                            int num_experts, int inter_dim,
                            double routed_scaling_factor) {
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kBFloat16 &&
                  A.is_contiguous() && A.dim() == 2,
              "A must be contiguous 2D CUDA BF16");
  TORCH_CHECK(output.is_cuda() && output.dtype() == torch::kBFloat16 &&
                  output.is_contiguous() && output.dim() == 2 &&
                  output.size(0) == A.size(0) && output.size(1) == A.size(1),
              "output must be contiguous 2D CUDA BF16 matching A shape");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
              "A and output must be 16-byte aligned");
  TORCH_CHECK(
      w1_lo.is_cuda() && w1_hi.is_cuda() && w1_luts.is_cuda() &&
          w2_lo.is_cuda() && w2_hi.is_cuda() && w2_luts.is_cuda() &&
          w1_lo.is_contiguous() && w1_hi.is_contiguous() &&
          w1_luts.is_contiguous() && w2_lo.is_contiguous() &&
          w2_hi.is_contiguous() && w2_luts.is_contiguous() &&
          w1_lo.dtype() == torch::kUInt8 && w1_hi.dtype() == torch::kUInt8 &&
          w1_luts.dtype() == torch::kUInt32 && w2_lo.dtype() == torch::kUInt8 &&
          w2_hi.dtype() == torch::kUInt8 && w2_luts.dtype() == torch::kUInt32,
      "Packed w1/w2 tensors must be contiguous CUDA uint8/uint32");
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.dtype() == torch::kInt32 &&
                  topk_ids.is_contiguous() && topk_ids.dim() == 2,
              "topk_ids must be contiguous 2D CUDA int32");
  TORCH_CHECK(topk_weights.is_cuda() &&
                  topk_weights.dtype() == torch::kFloat32 &&
                  topk_weights.is_contiguous() && topk_weights.dim() == 2,
              "topk_weights must be contiguous 2D CUDA float32");
  TORCH_CHECK(
      w1_lo.device() == A.device() && w1_hi.device() == A.device() &&
          w1_luts.device() == A.device() && w2_lo.device() == A.device() &&
          w2_hi.device() == A.device() && w2_luts.device() == A.device() &&
          topk_ids.device() == A.device() &&
          topk_weights.device() == A.device() && output.device() == A.device(),
      "All moe_12bit_forward_cuda tensors must reside on the same CUDA device");
  const c10::cuda::CUDAGuard device_guard(A.device());
  int64_t M64 = A.size(0);
  int64_t H64 = A.size(1);
  int64_t topk64 = topk_ids.size(1);
  TORCH_CHECK(M64 >= 1 && M64 <= 65535 && H64 >= 256 && H64 % 256 == 0 &&
                  inter_dim >= 128 && inter_dim % 128 == 0 &&
                  num_experts >= 1 && num_experts <= 4096 && topk64 >= 1 &&
                  topk_ids.size(0) == M64 && topk_weights.size(0) == M64 &&
                  topk_weights.size(1) == topk64,
              "Invalid MoE shape for 12-bit kernel");
  int M = static_cast<int>(M64);
  int H = static_cast<int>(H64);
  int topk = static_cast<int>(topk64);
  int64_t nt_half = static_cast<int64_t>(inter_dim) / 16;
  int64_t num_kt1 = H64 / 32;
  int64_t total_nt2 = static_cast<int64_t>(num_experts) * (H64 / 16);
  int64_t num_kt2 = static_cast<int64_t>(inter_dim) / 32;
  TORCH_CHECK(
      w1_lo.numel() == static_cast<int64_t>(num_experts) * nt_half * num_kt1 *
                           2 * 32 * 16 &&
          w1_hi.numel() == static_cast<int64_t>(num_experts) * nt_half *
                               num_kt1 * 2 * 32 * 8 &&
          w1_luts.numel() ==
              static_cast<int64_t>(num_experts) * nt_half * 2 * 2 &&
          w2_lo.numel() == total_nt2 * num_kt2 * 32 * 16 &&
          w2_hi.numel() == total_nt2 * num_kt2 * 32 * 8 &&
          w2_luts.numel() == total_nt2 * 2,
      "Packed w1/w2 tensor sizes do not match (num_experts, inter_dim, H)");

  auto stream = at::cuda::getCurrentCUDAStream();
  int64_t total_slots_64 = M64 * topk64;
  int BM = (M <= 128) ? 16 : 32;
  int64_t max_blocks_64 = std::min<int64_t>(num_experts, total_slots_64) +
                          (total_slots_64 + BM - 1) / BM;
  TORCH_CHECK(total_slots_64 <= INT32_MAX && max_blocks_64 <= 65535 &&
                  max_blocks_64 * BM <= INT32_MAX,
              "MoE aligned block count exceeds CUDA gridDim.y limit (65535)");
  int total_slots = static_cast<int>(total_slots_64);
  int max_blocks = static_cast<int>(max_blocks_64);

  auto opts_i32 =
      torch::TensorOptions().dtype(torch::kInt32).device(A.device());
  auto opts_bf16 =
      torch::TensorOptions().dtype(torch::kBFloat16).device(A.device());
  auto eids_cs = torch::empty({max_blocks, 4}, opts_i32);
  auto sids = torch::empty({max_blocks * BM}, opts_i32);
  auto aligned_blks = torch::empty({1}, opts_i32);
  auto inv_perm = torch::empty({total_slots}, opts_i32);
  auto out2 = torch::empty({total_slots, inter_dim}, opts_bf16);
  auto out3 = torch::empty({total_slots, H}, opts_bf16);

  // Opt in up to 64 KiB dynamic shared memory once per device so E up to 4096
  // (4 * 4096 * 4 B = 65536 B) exceeds the 48 KiB default smem limit safely.
  static constexpr int kMaxAlignSmem =
      4 * 4096 * static_cast<int>(sizeof(int32_t));
  static std::atomic<uint64_t> align_attr_mask{0};
  ensure_max_dynamic_smem(align_topk_blocks_kernel, kMaxAlignSmem,
                          align_attr_mask);
  size_t align_smem = static_cast<size_t>(4 * num_experts) * sizeof(int32_t);
  align_topk_blocks_kernel<<<1, 256, align_smem, stream>>>(
      topk_ids.data_ptr<int32_t>(), eids_cs.data_ptr<int32_t>(),
      sids.data_ptr<int32_t>(), aligned_blks.data_ptr<int32_t>(),
      inv_perm.data_ptr<int32_t>(), num_experts, total_slots, topk, BM);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  if (BM == 16) {
    if (M <= 2) {
      if (H >= 4096) {
        launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs,
                                    sids, aligned_blks);
      } else {
        launch_g1<16, 2, 2, 128, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs,
                                    sids, aligned_blks);
      }
      launch_g2<16, 8, 1, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3,
                                        eids_cs, aligned_blks);
    } else if (M <= 4) {
      if (H >= 4096) {
        launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs,
                                    sids, aligned_blks);
      } else {
        launch_g1<16, 4, 1, 64, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs,
                                   sids, aligned_blks);
      }
      launch_g2<16, 8, 1, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3,
                                        eids_cs, aligned_blks);
    } else if (M <= 12) {
      launch_g1<16, 8, 1, 128, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs, sids,
                                  aligned_blks);
      launch_g2<16, 4, 1, 1, 128, 3, 2>(out2, w2_lo, w2_hi, w2_luts, out3,
                                        eids_cs, aligned_blks);
    } else if (M <= 24) {
      launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs, sids,
                                  aligned_blks);
      launch_g2<16, 4, 1, 1, 128, 2, 2>(out2, w2_lo, w2_hi, w2_luts, out3,
                                        eids_cs, aligned_blks);
    } else {
      launch_g1<16, 2, 2, 256, 1>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs, sids,
                                  aligned_blks);
      launch_g2<16, 4, 2, 1, 128, 2, 1>(out2, w2_lo, w2_hi, w2_luts, out3,
                                        eids_cs, aligned_blks);
    }
  } else {
    launch_g1<32, 4, 1, 128, 2>(A, w1_lo, w1_hi, w1_luts, out2, eids_cs, sids,
                                aligned_blks);
    launch_g2<32, 4, 1, 1, 128, 2, 2>(out2, w2_lo, w2_hi, w2_luts, out3,
                                      eids_cs, aligned_blks);
  }

  int h_vecs = H >> 3;
  dim3 red_grid((h_vecs + 127) / 128, M);
  moe_weighted_reduce_kernel<<<red_grid, 128, 0, stream>>>(
      reinterpret_cast<const uint4 *>(out3.data_ptr()),
      inv_perm.data_ptr<int32_t>(), topk_weights.data_ptr<float>(),
      reinterpret_cast<uint4 *>(output.data_ptr()), M, h_vecs, topk,
      static_cast<float>(routed_scaling_factor));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_moe_w1_12bit_inter_cuda", &pack_moe_w1_12bit_inter_cuda,
        "Pack MoE W13 [E, 2*I, H] BF16 weights into gate/up interleaved 12-bit "
        "PRMT-LUT8");
  m.def("pack_moe_w2_12bit_cuda", &pack_moe_w2_12bit_cuda,
        "Pack MoE W2 [E, H, I] BF16 weights into 12-bit PRMT-LUT8");
  m.def("unpack_moe_w1_inter_to_bf16_cuda", &unpack_moe_w1_inter_to_bf16_cuda,
        "Unpack 12-bit MoE W13 back to BF16 for large-M prefill fallback");
  m.def("unpack_moe_w2_to_bf16_cuda", &unpack_moe_w2_to_bf16_cuda,
        "Unpack 12-bit MoE W2 back to BF16 for large-M prefill fallback");
  m.def("moe_12bit_forward_cuda", &moe_12bit_forward_cuda,
        "Generalized 12-bit PRMT-LUT8 TensorCore BF16 MoE forward (align + "
        "G1_SiLU + G2 + reduce)");
}

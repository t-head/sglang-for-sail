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

// SAIL PPU SM89+ 12-bit PRMT-LUT8 TensorCore BF16 Dense Weight Compression.
//
// Compresses BF16 weights from 16 bits/weight to 12 bits/weight (25% HBM
// bandwidth reduction) using a per-16-row-tile 8-entry exponent LUT
// ([e_max-7..e_max], or [0x00, e_max-6..e_max] whenever any weight falls below
// e_max-7 so exact zeros remain 0.0 and sub-range tails are never clamped up).
// Weights are decompressed directly into MMA registers via hardware __byte_perm
// (PRMT) with zero branches and zero shared-memory weight staging.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cutlass/arch/memory_ppu.h>
#include <cutlass/bfloat16.h>
#include <deep_gemm/cute_free/copy/aiu_g2s_atom.cuh>
#include <deep_gemm/cute_free/copy/tsm_s2r_atom.cuh>
#include <deep_gemm/cute_free/epilogue/epilogue.cuh>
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

template <int BM, int WARPS_N, int N_TILES, int BK, int STAGES, int MIN_BLKS,
          bool SPLIT_K>
__global__
__launch_bounds__(WARPS_N * 32, MIN_BLKS) void sail_dense_12bit_gen_kernel(
    const cutlass::bfloat16_t *__restrict__ A, const uint4 *__restrict__ B_lo,
    const uint2 *__restrict__ B_hi, const uint2 *__restrict__ tile_luts,
    void *__restrict__ D_raw, int M, int N, int K, int sk_chunks) {
  static constexpr int BN = WARPS_N * N_TILES * 16;
  static constexpr int kMmasM = BM / 16;
  static constexpr int kSmemAStageElems = BM * BK;
  extern __shared__ __align__(128) char smem_raw[];
  cutlass::bfloat16_t *smem_A =
      reinterpret_cast<cutlass::bfloat16_t *>(smem_raw);

  const int num_n_tiles = N / BN;
  int bid = blockIdx.x;
  int sk_id = 0;
  if constexpr (SPLIT_K) {
    sk_id = bid % sk_chunks;
    bid /= sk_chunks;
  }
  const int m_off = (bid / num_n_tiles) * BM;
  const int n_off = (bid % num_n_tiles) * BN;

  const int warp_id = __shfl_sync(0xFFFFFFFFU, threadIdx.x >> 5, 0);
  const int lane = threadIdx.x & 31;
  const int nt0 = (n_off >> 4) + warp_id * N_TILES;
  const int num_kt = K >> 5;
  const int total_k_stages = K / BK;

  int ks_start = 0;
  int ks_end = total_k_stages;
  if constexpr (SPLIT_K) {
    int base = total_k_stages / sk_chunks;
    int rem = total_k_stages % sk_chunks;
    ks_start = sk_id * base + (sk_id < rem ? sk_id : rem);
    ks_end = ks_start + base + (sk_id < rem ? 1 : 0);
  }

  uint2 luts[N_TILES];
  const uint4 *b_lo_base[N_TILES];
  const uint2 *b_hi_base[N_TILES];
#pragma unroll
  for (int t = 0; t < N_TILES; ++t) {
    luts[t] = tile_luts[nt0 + t];
    b_lo_base[t] = B_lo + (static_cast<int64_t>(nt0 + t) * num_kt) * 32 + lane;
    b_hi_base[t] = B_hi + (static_cast<int64_t>(nt0 + t) * num_kt) * 32 + lane;
  }

  float accum[kMmasM][N_TILES][8];
#pragma unroll
  for (int m = 0; m < kMmasM; ++m) {
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        accum[m][t][i] = 0.0f;
      }
    }
  }

  using G2S_A = deep_gemm::copy::AiuG2SAtom<cutlass::bfloat16_t, BM, BK, 1>;
  using S2R_A = deep_gemm::copy::TsmS2RAtom<cutlass::bfloat16_t, BM, BK, false>;
  static constexpr int kRowStride16B = (BK * 2 > 128 ? 128 : BK * 2) / 16;
  static constexpr int kMmaMStride16B = 16 * kRowStride16B;

  int tsm_a_stage[STAGES];
#pragma unroll
  for (int s = 0; s < STAGES; ++s) {
    tsm_a_stage[s] =
        deep_gemm::arch::smem_ptr_to_tsm_base(smem_A + s * kSmemAStageElems, 0);
  }

  static constexpr int kSuperTiles = BK / 32;

  int n_iter = ks_end - ks_start;
  if (n_iter > 0) {
    if (warp_id == 0) {
#pragma unroll
      for (int s = 0; s < STAGES - 1; ++s) {
        if (ks_start + s < ks_end) {
          G2S_A::load(smem_A + s * kSmemAStageElems, A, M, K, m_off,
                      (ks_start + s) * BK);
        }
        cutlass::arch::cp_async_fence();
      }
    }

    int kt0 = ks_start * kSuperTiles;
    uint4 cur_lo[N_TILES];
    uint2 cur_hi[N_TILES];
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
      cur_lo[t] = __ldcs(b_lo_base[t] + kt0 * 32);
      cur_hi[t] = __ldcs(b_hi_base[t] + kt0 * 32);
    }

    for (int it = 0; it < n_iter; ++it) {
      int ks = ks_start + it;
      int cur_stage = it % STAGES;
      int next_it = it + (STAGES - 1);
      if (warp_id == 0) {
        if (next_it < n_iter) {
          G2S_A::load(smem_A + (next_it % STAGES) * kSmemAStageElems, A, M, K,
                      m_off, (ks_start + next_it) * BK);
        }
        cutlass::arch::cp_async_fence();
        cutlass::arch::cp_async_wait<STAGES - 1>();
      }
      __syncthreads();
      int tsm_base = tsm_a_stage[cur_stage];

#pragma unroll
      for (int st = 0; st < kSuperTiles; ++st) {
        bool has_nxt = (st + 1 < kSuperTiles) || (it + 1 < n_iter);
        uint4 nxt_lo[N_TILES];
        uint2 nxt_hi[N_TILES];
        if (has_nxt) {
          int nxt_kt = ks * kSuperTiles + st + 1;
#pragma unroll
          for (int t = 0; t < N_TILES; ++t) {
            nxt_lo[t] = __ldcs(b_lo_base[t] + nxt_kt * 32);
            nxt_hi[t] = __ldcs(b_hi_base[t] + nxt_kt * 32);
          }
        }
        int k_step0 = st * 2;
        uint32_t b0[N_TILES][4];
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          uint32_t h0 =
              __byte_perm(luts[t].x, luts[t].y, cur_hi[t].x & 0x7777u) |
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
          if (m + 1 < kMmasM) {
            S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0,
                        fa[(m + 1) & 1]);
          }
#pragma unroll
          for (int t = 0; t < N_TILES; ++t) {
            deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t],
                                             accum[m][t]);
          }
        }
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          uint32_t h2 =
              __byte_perm(luts[t].x, luts[t].y, cur_hi[t].y & 0x7777u) |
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
          if (m + 1 < kMmasM) {
            S2R_A::load(tsm_base + (m + 1) * kMmaMStride16B, k_step0 + 1,
                        fa[(m + 1) & 1]);
          }
#pragma unroll
          for (int t = 0; t < N_TILES; ++t) {
            deep_gemm::mma::Bf16MmaAtom::mma(accum[m][t], fa[m & 1], b0[t],
                                             accum[m][t]);
          }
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
    if (warp_id == 0) {
      cutlass::arch::cp_async_wait<0>();
    }
  }

  if constexpr (!SPLIT_K) {
    using EpBF16 =
        deep_gemm::epilogue::Epilogue<cutlass::bfloat16_t,
                                      deep_gemm::mma::Tc02Mma16x16x16CLayout,
                                      BM, N_TILES * 16, true, true>;
    EpBF16::store(m_off, n_off, 0, warp_id, lane,
                  reinterpret_cast<cutlass::bfloat16_t *>(D_raw), N, M, N,
                  accum);
  } else {
    float *part =
        reinterpret_cast<float *>(D_raw) + static_cast<int64_t>(sk_id) * M * N;
    using EpF32 =
        deep_gemm::epilogue::Epilogue<float,
                                      deep_gemm::mma::Tc02Mma16x16x16CLayout,
                                      BM, N_TILES * 16, true, true>;
    EpF32::store(m_off, n_off, 0, warp_id, lane, part, N, M, N, accum);
  }
}

__global__ void reduce_sk_to_bf16_kernel(const float *__restrict__ part,
                                         __nv_bfloat16 *__restrict__ out,
                                         int64_t total, int sk) {
  int64_t idx =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (idx + 3 >= total) {
    return;
  }
  float s0 = 0.0f;
  float s1 = 0.0f;
  float s2 = 0.0f;
  float s3 = 0.0f;
  for (int k = 0; k < sk; ++k) {
    float4 v = *reinterpret_cast<const float4 *>(
        part + static_cast<int64_t>(k) * total + idx);
    s0 += v.x;
    s1 += v.y;
    s2 += v.z;
    s3 += v.w;
  }
  __nv_bfloat162 b0 = __floats2bfloat162_rn(s0, s1);
  __nv_bfloat162 b1 = __floats2bfloat162_rn(s2, s3);
  uint2 u;
  std::memcpy(&u.x, &b0, 4);
  std::memcpy(&u.y, &b1, 4);
  *reinterpret_cast<uint2 *>(out + idx) = u;
}

template <int BM, int WN, int NT, int BK, int ST, int MB>
void launch_dense_gen_nosk(torch::Tensor A, torch::Tensor lo, torch::Tensor hi,
                           torch::Tensor luts, torch::Tensor D) {
  static constexpr int BN = WN * NT * 16;
  static constexpr int kSmem = ST * BM * BK * 2;
  static std::atomic<uint64_t> attr_set_mask{0};
  ensure_max_dynamic_smem(
      sail_dense_12bit_gen_kernel<BM, WN, NT, BK, ST, MB, false>, kSmem,
      attr_set_mask);
  int M = static_cast<int>(A.size(0));
  int K = static_cast<int>(A.size(1));
  int N = static_cast<int>(D.size(1));
  int grid = ((M + BM - 1) / BM) * (N / BN);
  sail_dense_12bit_gen_kernel<BM, WN, NT, BK, ST, MB, false>
      <<<grid, WN * 32, kSmem, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<const cutlass::bfloat16_t *>(A.data_ptr()),
          reinterpret_cast<const uint4 *>(lo.data_ptr()),
          reinterpret_cast<const uint2 *>(hi.data_ptr()),
          reinterpret_cast<const uint2 *>(luts.data_ptr()), D.data_ptr(), M, N,
          K, 1);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <int BM, int WN, int NT, int BK, int ST, int MB>
void launch_dense_gen_sk(torch::Tensor A, torch::Tensor lo, torch::Tensor hi,
                         torch::Tensor luts, torch::Tensor part,
                         torch::Tensor D, int sk) {
  static constexpr int BN = WN * NT * 16;
  static constexpr int kSmem = ST * BM * BK * 2;
  static std::atomic<uint64_t> attr_set_mask{0};
  ensure_max_dynamic_smem(
      sail_dense_12bit_gen_kernel<BM, WN, NT, BK, ST, MB, true>, kSmem,
      attr_set_mask);
  int M = static_cast<int>(A.size(0));
  int K = static_cast<int>(A.size(1));
  int N = static_cast<int>(D.size(1));
  int grid = ((M + BM - 1) / BM) * (N / BN) * sk;
  auto st = at::cuda::getCurrentCUDAStream();
  sail_dense_12bit_gen_kernel<BM, WN, NT, BK, ST, MB, true>
      <<<grid, WN * 32, kSmem, st>>>(
          reinterpret_cast<const cutlass::bfloat16_t *>(A.data_ptr()),
          reinterpret_cast<const uint4 *>(lo.data_ptr()),
          reinterpret_cast<const uint2 *>(hi.data_ptr()),
          reinterpret_cast<const uint2 *>(luts.data_ptr()), part.data_ptr(), M,
          N, K, sk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  int64_t tot = static_cast<int64_t>(M) * N;
  int64_t blocks = (tot / 4 + 255) / 256;
  reduce_sk_to_bf16_kernel<<<static_cast<unsigned int>(blocks), 256, 0, st>>>(
      reinterpret_cast<const float *>(part.data_ptr()),
      reinterpret_cast<__nv_bfloat16 *>(D.data_ptr()), tot, sk);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
pack_plain_12bit_cuda(torch::Tensor W) {
  TORCH_CHECK(
      W.is_cuda() && W.dtype() == torch::kBFloat16 && W.is_contiguous() &&
          (W.dim() == 2 || W.dim() == 3),
      "pack_plain_12bit_cuda expects contiguous CUDA BF16 2D/3D tensor");
  const c10::cuda::CUDAGuard device_guard(W.device());
  int64_t total_rows = (W.dim() == 3) ? (W.size(0) * W.size(1)) : W.size(0);
  int64_t K = W.size(W.dim() - 1);
  TORCH_CHECK(total_rows > 0 && K > 0 && total_rows % 16 == 0 && K % 32 == 0,
              "rows must be >0 and %16==0, and K must be >0 and %32==0");
  int total_nt = static_cast<int>(total_rows / 16);
  int num_kt = static_cast<int>(K / 32);
  TORCH_CHECK(num_kt <= 65535, "K / 32 exceeds CUDA gridDim.y limit (65535)");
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
      total_nt, static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  auto opts_u8 = torch::TensorOptions().dtype(torch::kUInt8).device(W.device());
  auto lo = torch::empty({total_nt, num_kt, 32, 16}, opts_u8);
  auto hi = torch::empty({total_nt, num_kt, 32, 8}, opts_u8);
  pack_plain_12bit_kernel<<<dim3(total_nt, num_kt), 32, 0, stream>>>(
      reinterpret_cast<const uint16_t *>(W.data_ptr()), lo.data_ptr<uint8_t>(),
      hi.data_ptr<uint8_t>(), maps.data_ptr<int8_t>(), total_nt,
      static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return std::make_tuple(lo, hi, luts);
}

void unpack_plain_to_bf16_cuda(torch::Tensor lo, torch::Tensor hi,
                               torch::Tensor luts, torch::Tensor dst) {
  TORCH_CHECK(dst.is_cuda() && dst.dtype() == torch::kBFloat16 &&
                  dst.is_contiguous() && (dst.dim() == 2 || dst.dim() == 3),
              "dst must be contiguous 2D/3D CUDA BF16");
  TORCH_CHECK(lo.is_cuda() && hi.is_cuda() && luts.is_cuda() &&
                  lo.is_contiguous() && hi.is_contiguous() &&
                  luts.is_contiguous(),
              "lo, hi, and luts must be contiguous CUDA tensors");
  TORCH_CHECK(lo.dtype() == torch::kUInt8 && hi.dtype() == torch::kUInt8 &&
                  luts.dtype() == torch::kUInt32,
              "lo/hi must be uint8 and luts must be uint32");
  TORCH_CHECK(lo.device() == dst.device() && hi.device() == dst.device() &&
                  luts.device() == dst.device(),
              "All unpack_plain_to_bf16_cuda tensors must reside on the same "
              "CUDA device");
  const c10::cuda::CUDAGuard device_guard(dst.device());
  int64_t total_rows =
      (dst.dim() == 3) ? (dst.size(0) * dst.size(1)) : dst.size(0);
  int64_t K = dst.size(dst.dim() - 1);
  TORCH_CHECK(total_rows > 0 && K > 0 && total_rows % 16 == 0 && K % 32 == 0,
              "rows must be >0 and %16==0, and K must be >0 and %32==0");
  int total_nt = static_cast<int>(total_rows / 16);
  int num_kt = static_cast<int>(K / 32);
  int64_t expected_lo = static_cast<int64_t>(total_nt) * num_kt * 32 * 16;
  int64_t expected_hi = static_cast<int64_t>(total_nt) * num_kt * 32 * 8;
  int64_t expected_luts = static_cast<int64_t>(total_nt) * 2;
  TORCH_CHECK(lo.numel() == expected_lo && hi.numel() == expected_hi &&
                  luts.numel() == expected_luts,
              "Packed tensor sizes do not match dst shape");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(lo.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(dst.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(hi.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(luts.data_ptr()) % 8 == 0,
              "unpack_plain_to_bf16_cuda requires 16-byte aligned lo/dst and "
              "8-byte aligned hi/luts");
  TORCH_CHECK((num_kt + 3) / 4 <= 65535,
              "(K / 32 + 3) / 4 exceeds CUDA gridDim.y limit (65535)");
  dim3 grid(total_nt, (num_kt + 3) / 4);
  unpack_plain_to_bf16_kernel<<<grid, 128, 0,
                                at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const uint4 *>(lo.data_ptr()),
      reinterpret_cast<const uint2 *>(hi.data_ptr()),
      reinterpret_cast<const uint2 *>(luts.data_ptr()),
      reinterpret_cast<uint4 *>(dst.data_ptr()), total_nt, static_cast<int>(K));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dense_12bit_generic_cuda(torch::Tensor A, torch::Tensor lo,
                              torch::Tensor hi, torch::Tensor luts,
                              torch::Tensor part, torch::Tensor D, int sk) {
  TORCH_CHECK(A.is_cuda() && A.dtype() == torch::kBFloat16 &&
                  A.is_contiguous() && A.dim() == 2,
              "A must be contiguous 2D CUDA BF16");
  TORCH_CHECK(D.is_cuda() && D.dtype() == torch::kBFloat16 &&
                  D.is_contiguous() && D.dim() == 2,
              "D must be contiguous 2D CUDA BF16");
  TORCH_CHECK(lo.is_cuda() && hi.is_cuda() && luts.is_cuda() &&
                  lo.is_contiguous() && hi.is_contiguous() &&
                  luts.is_contiguous(),
              "lo, hi, and luts must be contiguous CUDA tensors");
  TORCH_CHECK(lo.dtype() == torch::kUInt8 && hi.dtype() == torch::kUInt8 &&
                  luts.dtype() == torch::kUInt32,
              "lo/hi must be uint8 and luts must be uint32");
  TORCH_CHECK(sk >= 1, "sk must be >= 1");
  TORCH_CHECK(lo.device() == A.device() && hi.device() == A.device() &&
                  luts.device() == A.device() && D.device() == A.device() &&
                  (sk <= 1 || part.device() == A.device()),
              "All dense_12bit_generic_cuda tensors must reside on the same "
              "CUDA device");
  const c10::cuda::CUDAGuard device_guard(A.device());
  int64_t M = A.size(0);
  int64_t K = A.size(1);
  int64_t N = D.size(1);
  TORCH_CHECK(M > 0 && K > 0 && N > 0 && D.size(0) == M && K % 128 == 0 &&
                  N % 64 == 0,
              "Invalid shape for 12-bit dense GEMM");
  int64_t total_nt = N / 16;
  int64_t num_kt = K / 32;
  TORCH_CHECK(lo.numel() == total_nt * num_kt * 32 * 16 &&
                  hi.numel() == total_nt * num_kt * 32 * 8 &&
                  luts.numel() == total_nt * 2,
              "Packed tensor sizes do not match (N, K)");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(A.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(D.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(lo.data_ptr()) % 16 == 0 &&
                  reinterpret_cast<uintptr_t>(hi.data_ptr()) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(luts.data_ptr()) % 8 == 0,
              "dense_12bit_generic_cuda requires 16-byte aligned A/D/lo and "
              "8-byte aligned hi/luts");
  const bool k256 = (K % 256 == 0);
  if (sk > 1) {
    int64_t total_k_stages = k256 ? (K / 256) : (K / 128);
    TORCH_CHECK(sk <= total_k_stages,
                "Split-K chunks must not exceed total K stages");
    TORCH_CHECK(part.is_cuda() && part.is_contiguous() &&
                    part.dtype() == torch::kFloat32 &&
                    part.numel() >= static_cast<int64_t>(sk) * M * N &&
                    reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0,
                "Split-K scratch buffer must be 16-byte aligned contiguous "
                "FP32 and large enough");
    if (k256) {
      if (M <= 16) {
        launch_dense_gen_sk<16, 2, 1, 256, 2, 4>(A, lo, hi, luts, part, D, sk);
      } else {
        launch_dense_gen_sk<32, 4, 1, 256, 2, 2>(A, lo, hi, luts, part, D, sk);
      }
    } else {
      if (M <= 16) {
        launch_dense_gen_sk<16, 2, 1, 128, 2, 4>(A, lo, hi, luts, part, D, sk);
      } else {
        launch_dense_gen_sk<32, 4, 1, 128, 2, 2>(A, lo, hi, luts, part, D, sk);
      }
    }
    return;
  }
  if (M <= 16) {
    if (k256) {
      launch_dense_gen_nosk<16, 4, 1, 256, 2, 3>(A, lo, hi, luts, D);
    } else {
      launch_dense_gen_nosk<16, 4, 1, 128, 2, 3>(A, lo, hi, luts, D);
    }
  } else if (M <= 32) {
    if ((N & 127) == 0 && N >= 16384) {
      if (k256) {
        launch_dense_gen_nosk<32, 8, 1, 256, 2, 1>(A, lo, hi, luts, D);
      } else {
        launch_dense_gen_nosk<32, 8, 1, 128, 2, 1>(A, lo, hi, luts, D);
      }
    } else {
      if (k256) {
        launch_dense_gen_nosk<32, 4, 1, 256, 2, 2>(A, lo, hi, luts, D);
      } else {
        launch_dense_gen_nosk<32, 4, 1, 128, 2, 2>(A, lo, hi, luts, D);
      }
    }
  } else {
    TORCH_CHECK(N % 128 == 0, "M > 32 tile requires N % 128 == 0");
    launch_dense_gen_nosk<64, 4, 2, 128, 2, 2>(A, lo, hi, luts, D);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_plain_12bit_cuda", &pack_plain_12bit_cuda,
        "Pack BF16 weights to 12-bit PRMT-LUT8");
  m.def("unpack_plain_to_bf16_cuda", &unpack_plain_to_bf16_cuda,
        "Unpack 12-bit PRMT-LUT8 weights back to BF16");
  m.def("dense_12bit_generic_cuda", &dense_12bit_generic_cuda,
        "12-bit PRMT-LUT8 TensorCore BF16 Dense GEMM");
}

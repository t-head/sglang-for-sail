// SPDX-License-Identifier: Apache-2.0
// PPU SM89 Tier-1B Sparse-q Exact Speculative Verification &
// Single-Pass Coalesced CDF Residual/Bonus Sampling CUDA JIT Kernel.
//
// Exploits |supp(q)| <= K_q (e.g. K_q = 32 for DFlash2 CandidateSelector) via
// the exact algebraic identity:
//   sum_{v=0}^{V-1} max(p(v) - q(v), 0) = 1 - sum_{u in supp(q)} min(p(u), q(u))
//
// Key properties:
//   1. Eliminates dense [cap, gamma, V] FP32 draft_probs buffer (335-1007 MB)
//      and both scatter_ calls completely.
//   2. ZERO HBM writes to target_probs (strictly read-only const float*).
//   3. Single-pass coalesced float4 scan (256 threads = 8 warps, 1024 cols/tile)
//      using warp-shuffle + double-buffered 8-float SMEM block-prefix-sum
//      (1 __syncthreads() per tile).
//   4. Handles arbitrary K_q <= 256 (including duplicate candidate_ids via SMEM
//      sort + coalesce), arbitrary block_size >= 2, arbitrary V >= 1, mixed
//      greedy (temp=0 / top_k=1) + stochastic rows, non-probability q guards
//      (NaN / <0 / >1 / +-inf), and near-zero/zero residual norm_sum <= 1e-4
//      via exact FP64 Pass-1 fallback inside the CTA.
//   5. Compiler/portability rule: NEVER uses __match_any_sync.

#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace sglang::ppu_sparse_q_spec_sample {

constexpr int kThreads = 256;
constexpr int kWarps = 8;
constexpr int kTileElems = kThreads * 4;  // 1024 consecutive vocab IDs per tile
constexpr int kMaxKq = 256;
constexpr float kExactPass1Threshold = 1e-4f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, d);
  }
  return v;
}

__device__ __forceinline__ double warp_sum_f64(double v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits), d);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(bits >> 32), d);
    const uint64_t other_bits = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    v += __longlong_as_double(static_cast<long long>(other_bits));
  }
  return v;
}

__device__ __forceinline__ int32_t warp_max_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int32_t o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o > v) v = o;
  }
  return v;
}

__device__ __forceinline__ int32_t warp_min_i32(int32_t v) {
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) {
    const int32_t o = __shfl_xor_sync(0xffffffffu, v, d);
    if (o < v) v = o;
  }
  return v;
}

// Bitonic sort ascending by key (int32_t id), carrying float value.
// Power-of-two size N in {32, 64, 128, 256} executed by all 256 threads
// (only threads with tid < N/2 swap, all 256 participate in __syncthreads).
__device__ __forceinline__ void bitonic_sort_asc_id(int32_t* sm_id, float* sm_val, int N) {
  const int tid = static_cast<int>(threadIdx.x);
  const int half = N >> 1;
  for (int k = 2; k <= N; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < half) {
        const int i0 = ((tid & ~(j - 1)) << 1) | (tid & (j - 1));
        const int i1 = i0 + j;
        const bool asc = ((i0 & k) == 0);
        const int32_t id0 = sm_id[i0];
        const int32_t id1 = sm_id[i1];
        const bool do_swap = asc ? (id0 > id1) : (id0 < id1);
        if (do_swap) {
          const float v0 = sm_val[i0];
          const float v1 = sm_val[i1];
          sm_id[i0] = id1;
          sm_id[i1] = id0;
          sm_val[i0] = v1;
          sm_val[i1] = v0;
        }
      }
      __syncthreads();
    }
  }
}

struct SparseQSmem {
  int32_t q_id[kMaxKq];
  float q_val[kMaxKq];
  float warp_sum[2][kWarps];
  double warp_dsum[kWarps];
  int32_t warp_last_nz[2][kWarps];
  int32_t warp_hit[kWarps];
  int32_t num_accept;
  int32_t unique_q_len;
  int32_t use_pure_p;
  float norm_sum;
  int64_t last_acc_gid;
};

struct SparseQParams {
  const int64_t* __restrict__ candidates;     // [B, block_size]
  const float* __restrict__ target_probs;     // [B, block_size, V]
  const int64_t* __restrict__ candidate_ids;  // [B, gamma, K_q]
  const float* __restrict__ q_rows;           // [B, gamma, K_q]
  const float* __restrict__ uniform_samples;  // [B, gamma]
  const float* __restrict__ uniform_final;    // [B]
  int32_t* __restrict__ accept_len_out;       // [B]
  int64_t* __restrict__ bonus_out;            // [B]
  // Optional classic chain outputs (null when write_chain_out == false)
  const int64_t* __restrict__ retrive_index;  // [B, block_size]
  int32_t* __restrict__ predicts_out;         // [B * block_size]
  int32_t* __restrict__ accept_index_out;     // [B, block_size]
  // Strides
  int64_t stride_cand_b;
  int64_t stride_cand_s;
  int64_t stride_tp_b;
  int64_t stride_tp_s;
  int64_t stride_tp_v;
  int64_t stride_cid_b;
  int64_t stride_cid_s;
  int64_t stride_cid_k;
  int64_t stride_q_b;
  int64_t stride_q_s;
  int64_t stride_q_k;
  int64_t stride_u_b;
  int64_t stride_u_s;
  int64_t stride_uf_b;
  int64_t stride_ri_b;
  int64_t stride_ri_s;
  int64_t stride_ai_b;
  int64_t stride_ai_s;
  // Dimensions
  int32_t B;
  int32_t block_size;
  int32_t vocab_size;
  int32_t K_q;
};

template <bool kWriteChainOut>
__global__ __launch_bounds__(kThreads) void sparse_q_spec_sample_kernel(SparseQParams p) {
  const int b = static_cast<int>(blockIdx.x);
  if (b >= p.B) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int gamma = p.block_size - 1;
  const int V = p.vocab_size;

  __shared__ SparseQSmem smem;

  // -------------------------------------------------------------------------
  // Phase 1: Verification loop on Warp 0 (parallel scan over K_q per step)
  // -------------------------------------------------------------------------
  if (wid == 0) {
    int32_t num_accept = 0;
    int64_t last_acc_gid = 0;
    if constexpr (kWriteChainOut) {
      if (lane == 0) {
        last_acc_gid = p.retrive_index[b * p.stride_ri_b];
        p.accept_index_out[b * p.stride_ai_b] = static_cast<int32_t>(last_acc_gid);
      }
    }

    bool alive = true;
    for (int step = 1; step < p.block_size && alive; ++step) {
      const int s = step - 1;
      const int64_t draft_tok = p.candidates[b * p.stride_cand_b + step * p.stride_cand_s];

      float lane_q = 0.0f;
      int lane_bad = 0;
      const int64_t cid_row_off = b * p.stride_cid_b + s * p.stride_cid_s;
      const int64_t q_row_off = b * p.stride_q_b + s * p.stride_q_s;
      for (int k = lane; k < p.K_q; k += 32) {
        const int64_t cid = p.candidate_ids[cid_row_off + k * p.stride_cid_k];
        if (cid == draft_tok) {
          const float qv = p.q_rows[q_row_off + k * p.stride_q_k];
          // Reject NaN, +-inf, negative, or > 1 (matches reject_sampling.py:77).
          if (qv >= 0.0f && qv <= 1.0f) {
            lane_q += qv;
          } else {
            lane_bad = 1;
          }
        }
      }
      const float q_val = warp_sum_f32(lane_q);
      const bool any_bad = (__ballot_sync(0xffffffffu, lane_bad != 0) != 0);

      const float p_val = (draft_tok >= 0 && draft_tok < V)
                              ? p.target_probs[b * p.stride_tp_b + s * p.stride_tp_s + draft_tok * p.stride_tp_v]
                              : 0.0f;
      const float coin = p.uniform_samples[b * p.stride_u_b + s * p.stride_u_s];
      const bool q_is_prob = (!any_bad) && (q_val > 0.0f) && (q_val <= 1.0f);
      const bool accept = q_is_prob && (coin * q_val < p_val);

      if (accept) {
        num_accept += 1;
        if constexpr (kWriteChainOut) {
          if (lane == 0) {
            p.predicts_out[last_acc_gid] = static_cast<int32_t>(draft_tok);
            const int64_t curr_gid = p.retrive_index[b * p.stride_ri_b + step * p.stride_ri_s];
            p.accept_index_out[b * p.stride_ai_b + num_accept * p.stride_ai_s] = static_cast<int32_t>(curr_gid);
            last_acc_gid = curr_gid;
          }
        }
      } else {
        alive = false;
      }
    }

    if (lane == 0) {
      smem.num_accept = num_accept;
      smem.last_acc_gid = last_acc_gid;
      p.accept_len_out[b] = num_accept;
    }
  }
  __syncthreads();

  const int num_accept = smem.num_accept;
  const int cur_row = num_accept;
  const bool all_accepted = (num_accept == gamma);
  const float* __restrict__ tp_row = p.target_probs + b * p.stride_tp_b + cur_row * p.stride_tp_s;

  // -------------------------------------------------------------------------
  // Phase 2: Deduplicate & sort sparse q in SMEM, compute exact norm_sum
  // -------------------------------------------------------------------------
  if (all_accepted) {
    if (tid == 0) {
      smem.unique_q_len = 0;
      smem.use_pure_p = 1;
      smem.norm_sum = 1.0f;
    }
    __syncthreads();
  } else {
    // Round K_q up to power of 2 in {32, 64, 128, 256}.
    int sort_n = 32;
    if (p.K_q > 128) {
      sort_n = 256;
    } else if (p.K_q > 64) {
      sort_n = 128;
    } else if (p.K_q > 32) {
      sort_n = 64;
    }

    const int64_t cid_row_off = b * p.stride_cid_b + cur_row * p.stride_cid_s;
    const int64_t q_row_off = b * p.stride_q_b + cur_row * p.stride_q_s;
    if (tid < sort_n) {
      int32_t cid_out = INT_MAX;
      float q_out = 0.0f;
      if (tid < p.K_q) {
        const int64_t raw_cid = p.candidate_ids[cid_row_off + tid * p.stride_cid_k];
        const float raw_q = p.q_rows[q_row_off + tid * p.stride_q_k];
        // Treat non-probability q (NaN, +-inf, negative, >1) as 0 (matches reject_sampling.py:125).
        if (raw_cid >= 0 && raw_cid < V && raw_q > 0.0f && raw_q <= 1.0f) {
          cid_out = static_cast<int32_t>(raw_cid);
          q_out = raw_q;
        }
      }
      smem.q_id[tid] = cid_out;
      smem.q_val[tid] = q_out;
    }
    __syncthreads();

    bitonic_sort_asc_id(smem.q_id, smem.q_val, sort_n);

    // Coalesce duplicate IDs (no-op when distinct; exact probability sum if duplicates exist).
    if (tid == 0) {
      int u = 0;
      for (int i = 0; i < sort_n; ++i) {
        const int32_t cid = smem.q_id[i];
        const float qv = smem.q_val[i];
        if (cid == INT_MAX || qv <= 0.0f) break;
        if (u > 0 && smem.q_id[u - 1] == cid) {
          smem.q_val[u - 1] += qv;
        } else {
          smem.q_id[u] = cid;
          smem.q_val[u] = qv;
          ++u;
        }
      }
      smem.unique_q_len = u;
    }
    __syncthreads();

    // Compute exact overlap = sum_{u} min(p(c_u), q_u) in FP64 on Warp 0.
    const int U = smem.unique_q_len;
    if (wid == 0) {
      double lane_overlap = 0.0;
      for (int i = lane; i < U; i += 32) {
        const int32_t cid = smem.q_id[i];
        const float pv = tp_row[static_cast<int64_t>(cid) * p.stride_tp_v];
        const float qv = smem.q_val[i];
        lane_overlap += static_cast<double>(fminf(pv, qv));
      }
      const double overlap = warp_sum_f64(lane_overlap);
      if (lane == 0) {
        const double est_norm = 1.0 - overlap;
        if (est_norm > static_cast<double>(kExactPass1Threshold)) {
          smem.norm_sum = static_cast<float>(est_norm);
          smem.use_pure_p = 0;
        } else {
          // Near-zero or degenerate residual: request exact Pass-1 sum below.
          smem.norm_sum = -1.0f;
          smem.use_pure_p = 0;
        }
      }
    }
    __syncthreads();
  }

  const bool vec4_ok = (p.stride_tp_v == 1) && ((reinterpret_cast<uintptr_t>(tp_row) & 15u) == 0u);

  // -------------------------------------------------------------------------
  // Rare exact Pass-1 guard (<0.01% of rejections when 1 - overlap <= 1e-4)
  // Eliminates any FP32 cancellation error near norm_sum == 0.
  // -------------------------------------------------------------------------
  if (smem.norm_sum < 0.0f) {
    const int U = smem.unique_q_len;
    double t_dsum = 0.0;
    int q_cursor = 0;
    for (int v_base = 0; v_base < V; v_base += kTileElems) {
      const int v_end = (v_base + kTileElems < V) ? (v_base + kTileElems) : V;
      while (q_cursor < U && smem.q_id[q_cursor] < v_base)
        ++q_cursor;
      int q_end = q_cursor;
      while (q_end < U && smem.q_id[q_end] < v_end)
        ++q_end;
      const bool tile_has_q = (q_end > q_cursor);

      const int v0 = v_base + tid * 4;
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      if (vec4_ok && (v0 + 4 <= V)) {
        const float4 fv = *reinterpret_cast<const float4*>(tp_row + v0);
        p0 = fv.x;
        p1 = fv.y;
        p2 = fv.z;
        p3 = fv.w;
      } else {
        if (v0 < V) p0 = tp_row[static_cast<int64_t>(v0) * p.stride_tp_v];
        if (v0 + 1 < V) p1 = tp_row[static_cast<int64_t>(v0 + 1) * p.stride_tp_v];
        if (v0 + 2 < V) p2 = tp_row[static_cast<int64_t>(v0 + 2) * p.stride_tp_v];
        if (v0 + 3 < V) p3 = tp_row[static_cast<int64_t>(v0 + 3) * p.stride_tp_v];
      }
      if (tile_has_q) {
        for (int j = q_cursor; j < q_end; ++j) {
          const int32_t cid = smem.q_id[j];
          const float qv = smem.q_val[j];
          if (cid == v0)
            p0 = fmaxf(p0 - qv, 0.0f);
          else if (cid == v0 + 1)
            p1 = fmaxf(p1 - qv, 0.0f);
          else if (cid == v0 + 2)
            p2 = fmaxf(p2 - qv, 0.0f);
          else if (cid == v0 + 3)
            p3 = fmaxf(p3 - qv, 0.0f);
        }
      }
      t_dsum += static_cast<double>(p0) + static_cast<double>(p1) + static_cast<double>(p2) + static_cast<double>(p3);
      q_cursor = q_end;
    }

    const double w_dsum = warp_sum_f64(t_dsum);
    if (lane == 0) smem.warp_dsum[wid] = w_dsum;
    __syncthreads();
    if (tid == 0) {
      double exact_norm = 0.0;
#pragma unroll
      for (int w = 0; w < kWarps; ++w)
        exact_norm += smem.warp_dsum[w];
      if (exact_norm > 1e-12) {
        smem.norm_sum = static_cast<float>(exact_norm);
        smem.use_pure_p = 0;
      } else {
        // Degenerate p == q everywhere (zero residual): sample directly from p.
        smem.norm_sum = 1.0f;
        smem.use_pure_p = 1;
      }
    }
    __syncthreads();
  }

  // -------------------------------------------------------------------------
  // Phase 3: Single-Pass Coalesced float4 CDF Sampling (0 HBM writes to p)
  // -------------------------------------------------------------------------
  const bool use_pure_p = (smem.use_pure_p != 0);
  const int U = use_pure_p ? 0 : smem.unique_q_len;
  const float norm_sum = smem.norm_sum;
  const float coin_final = p.uniform_final[b * p.stride_uf_b];
  const float target_u = coin_final * norm_sum;

  float cum_sum = 0.0f;
  int32_t running_last_nz = -1;
  int32_t final_token = -1;
  __shared__ int32_t sm_found_hit;
  int q_cursor = 0;
  int buf = 0;

  for (int v_base = 0; v_base < V; v_base += kTileElems) {
    const int v_end = (v_base + kTileElems < V) ? (v_base + kTileElems) : V;
    while (q_cursor < U && smem.q_id[q_cursor] < v_base)
      ++q_cursor;
    int q_end = q_cursor;
    while (q_end < U && smem.q_id[q_end] < v_end)
      ++q_end;
    const bool tile_has_q = (q_end > q_cursor);

    const int v0 = v_base + tid * 4;
    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    if (vec4_ok && (v0 + 4 <= V)) {
      const float4 fv = *reinterpret_cast<const float4*>(tp_row + v0);
      p0 = fv.x;
      p1 = fv.y;
      p2 = fv.z;
      p3 = fv.w;
    } else {
      if (v0 < V) p0 = tp_row[static_cast<int64_t>(v0) * p.stride_tp_v];
      if (v0 + 1 < V) p1 = tp_row[static_cast<int64_t>(v0 + 1) * p.stride_tp_v];
      if (v0 + 2 < V) p2 = tp_row[static_cast<int64_t>(v0 + 2) * p.stride_tp_v];
      if (v0 + 3 < V) p3 = tp_row[static_cast<int64_t>(v0 + 3) * p.stride_tp_v];
    }

    if (tile_has_q) {
      for (int j = q_cursor; j < q_end; ++j) {
        const int32_t cid = smem.q_id[j];
        const float qv = smem.q_val[j];
        if (cid == v0)
          p0 = fmaxf(p0 - qv, 0.0f);
        else if (cid == v0 + 1)
          p1 = fmaxf(p1 - qv, 0.0f);
        else if (cid == v0 + 2)
          p2 = fmaxf(p2 - qv, 0.0f);
        else if (cid == v0 + 3)
          p3 = fmaxf(p3 - qv, 0.0f);
      }
    }

    const float s0 = p0;
    const float s1 = s0 + p1;
    const float s2 = s1 + p2;
    const float s3 = s2 + p3;

    int32_t t_last_nz = -1;
    if (p0 > 0.0f) t_last_nz = v0;
    if (p1 > 0.0f) t_last_nz = v0 + 1;
    if (p2 > 0.0f) t_last_nz = v0 + 2;
    if (p3 > 0.0f) t_last_nz = v0 + 3;

    // Warp inclusive prefix sum of s3 (strictly monotonic; exclusive via shfl_up).
    float w_inc = s3;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
      const float n = __shfl_up_sync(0xffffffffu, w_inc, offset);
      if (lane >= offset) w_inc += n;
    }
    const float prev_lane = __shfl_up_sync(0xffffffffu, w_inc, 1);
    const float w_exc = (lane == 0) ? 0.0f : prev_lane;
    const int32_t w_last_nz = warp_max_i32(t_last_nz);

    if (lane == 31) {
      smem.warp_sum[buf][wid] = w_inc;
      smem.warp_last_nz[buf][wid] = w_last_nz;
    }
    __syncthreads();

    float warp_base = 0.0f;
    float tile_total = 0.0f;
    int32_t tile_last_nz = -1;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      const float ws = smem.warp_sum[buf][w];
      if (w < wid) warp_base += ws;
      tile_total += ws;
      const int32_t wnz = smem.warp_last_nz[buf][w];
      if (wnz > tile_last_nz) tile_last_nz = wnz;
    }
    if (tile_last_nz > running_last_nz) running_last_nz = tile_last_nz;

    if (cum_sum + tile_total > target_u) {
      const float base = cum_sum + warp_base + w_exc;
      int32_t hit = V;
      if (v0 < V && (base + s3 > target_u)) {
        if (p0 > 0.0f && (base + s0 > target_u))
          hit = v0;
        else if (v0 + 1 < V && p1 > 0.0f && (base + s1 > target_u))
          hit = v0 + 1;
        else if (v0 + 2 < V && p2 > 0.0f && (base + s2 > target_u))
          hit = v0 + 2;
        else if (v0 + 3 < V && p3 > 0.0f)
          hit = v0 + 3;
      }
      const int32_t w_hit = warp_min_i32(hit);
      if (lane == 0) smem.warp_hit[wid] = w_hit;
      __syncthreads();
      if (tid == 0) {
        int32_t best = V;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
          if (smem.warp_hit[w] < best) best = smem.warp_hit[w];
        }
        if (best < V) {
          final_token = best;
          sm_found_hit = 1;
        } else {
          sm_found_hit = 0;
        }
      }
      __syncthreads();
      if (sm_found_hit != 0) break;
    }

    cum_sum += tile_total;
    q_cursor = q_end;
    buf ^= 1;
  }

  if (tid == 0) {
    if (final_token < 0 || final_token >= V) {
      final_token = (running_last_nz >= 0) ? running_last_nz : (V - 1);
    }
    p.bonus_out[b] = static_cast<int64_t>(final_token);
    if constexpr (kWriteChainOut) {
      p.predicts_out[smem.last_acc_gid] = static_cast<int32_t>(final_token);
    }
  }
}

void sparse_q_spec_sample(
    const tvm::ffi::TensorView candidates,
    const tvm::ffi::TensorView target_probs,
    const tvm::ffi::TensorView candidate_ids,
    const tvm::ffi::TensorView q_rows,
    const tvm::ffi::TensorView uniform_samples,
    const tvm::ffi::TensorView uniform_final,
    const tvm::ffi::TensorView accept_len_out,
    const tvm::ffi::TensorView bonus_out,
    const tvm::ffi::TensorView retrive_index,
    const tvm::ffi::TensorView predicts_out,
    const tvm::ffi::TensorView accept_index_out,
    bool write_chain_out) {
  using namespace host;

  RuntimeCheck(
      candidates.ndim() == 2 && target_probs.ndim() == 3 && candidate_ids.ndim() == 3 && q_rows.ndim() == 3 &&
          uniform_samples.ndim() == 2 && uniform_final.ndim() == 1 && accept_len_out.ndim() == 1 &&
          bonus_out.ndim() == 1,
      "sparse_q_spec_sample: invalid tensor ranks");

  const auto dev = target_probs.device();
  RuntimeCheck(
      dev.device_type == kDLCUDA && candidates.device().device_type == kDLCUDA &&
          candidate_ids.device().device_type == kDLCUDA && q_rows.device().device_type == kDLCUDA &&
          uniform_samples.device().device_type == kDLCUDA && uniform_final.device().device_type == kDLCUDA &&
          accept_len_out.device().device_type == kDLCUDA && bonus_out.device().device_type == kDLCUDA &&
          candidates.device().device_id == dev.device_id && candidate_ids.device().device_id == dev.device_id &&
          q_rows.device().device_id == dev.device_id && uniform_samples.device().device_id == dev.device_id &&
          uniform_final.device().device_id == dev.device_id && accept_len_out.device().device_id == dev.device_id &&
          bonus_out.device().device_id == dev.device_id,
      "sparse_q_spec_sample: all tensors must be on the same CUDA device");

  const int64_t B64 = candidates.size(0);
  RuntimeCheck(B64 >= 0 && B64 <= INT_MAX, "sparse_q_spec_sample: invalid batch size");
  const int32_t B = static_cast<int32_t>(B64);
  if (B == 0) return;

  const int64_t block_size64 = candidates.size(1);
  const int64_t V64 = target_probs.size(2);
  const int64_t K_q64 = candidate_ids.size(2);
  RuntimeCheck(
      block_size64 >= 2 && block_size64 <= INT_MAX, "sparse_q_spec_sample: block_size must be in [2, INT_MAX]");
  RuntimeCheck(V64 >= 1 && V64 <= INT_MAX, "sparse_q_spec_sample: vocab_size must be in [1, INT_MAX]");
  RuntimeCheck(K_q64 >= 1 && K_q64 <= kMaxKq, "sparse_q_spec_sample: K_q must be in [1, 256]");
  const int32_t block_size = static_cast<int32_t>(block_size64);
  const int32_t gamma = block_size - 1;
  const int32_t V = static_cast<int32_t>(V64);
  const int32_t K_q = static_cast<int32_t>(K_q64);
  RuntimeCheck(
      target_probs.size(0) == B && target_probs.size(1) == block_size,
      "sparse_q_spec_sample: target_probs shape mismatch");
  RuntimeCheck(
      candidate_ids.size(0) == B && candidate_ids.size(1) == gamma,
      "sparse_q_spec_sample: candidate_ids shape mismatch");
  RuntimeCheck(
      q_rows.size(0) == B && q_rows.size(1) == gamma && q_rows.size(2) == K_q,
      "sparse_q_spec_sample: q_rows shape mismatch");
  RuntimeCheck(
      uniform_samples.size(0) == B && uniform_samples.size(1) >= gamma,
      "sparse_q_spec_sample: uniform_samples shape mismatch");
  RuntimeCheck(uniform_final.size(0) == B, "sparse_q_spec_sample: uniform_final shape mismatch");
  RuntimeCheck(accept_len_out.size(0) == B && bonus_out.size(0) == B, "sparse_q_spec_sample: output shape mismatch");
  RuntimeCheck(
      accept_len_out.stride(0) == 1 && bonus_out.stride(0) == 1,
      "sparse_q_spec_sample: accept_len_out and bonus_out must be contiguous");
  RuntimeCheck(is_type<int64_t>(candidates.dtype()), "candidates must be int64");
  RuntimeCheck(is_type<float>(target_probs.dtype()), "target_probs must be float32");
  RuntimeCheck(is_type<int64_t>(candidate_ids.dtype()), "candidate_ids must be int64");
  RuntimeCheck(is_type<float>(q_rows.dtype()), "q_rows must be float32");
  RuntimeCheck(is_type<float>(uniform_samples.dtype()), "uniform_samples must be float32");
  RuntimeCheck(is_type<float>(uniform_final.dtype()), "uniform_final must be float32");
  RuntimeCheck(is_type<int32_t>(accept_len_out.dtype()), "accept_len_out must be int32");
  RuntimeCheck(is_type<int64_t>(bonus_out.dtype()), "bonus_out must be int64");

  if (write_chain_out) {
    RuntimeCheck(
        retrive_index.ndim() == 2 && predicts_out.ndim() == 1 && accept_index_out.ndim() == 2,
        "sparse_q_spec_sample: invalid chain output tensor ranks");
    RuntimeCheck(
        retrive_index.device().device_type == kDLCUDA && predicts_out.device().device_type == kDLCUDA &&
            accept_index_out.device().device_type == kDLCUDA && retrive_index.device().device_id == dev.device_id &&
            predicts_out.device().device_id == dev.device_id && accept_index_out.device().device_id == dev.device_id,
        "sparse_q_spec_sample: chain outputs must be on same CUDA device");
    RuntimeCheck(
        retrive_index.size(0) == B && retrive_index.size(1) == block_size && accept_index_out.size(0) == B &&
            accept_index_out.size(1) == block_size && predicts_out.size(0) >= static_cast<int64_t>(B) * block_size &&
            predicts_out.stride(0) == 1,
        "sparse_q_spec_sample: chain output shape or stride mismatch");
    RuntimeCheck(is_type<int64_t>(retrive_index.dtype()), "retrive_index must be int64");
    RuntimeCheck(is_type<int32_t>(predicts_out.dtype()), "predicts_out must be int32");
    RuntimeCheck(is_type<int32_t>(accept_index_out.dtype()), "accept_index_out must be int32");
  }

  SparseQParams p{};
  p.candidates = static_cast<const int64_t*>(candidates.data_ptr());
  p.target_probs = static_cast<const float*>(target_probs.data_ptr());
  p.candidate_ids = static_cast<const int64_t*>(candidate_ids.data_ptr());
  p.q_rows = static_cast<const float*>(q_rows.data_ptr());
  p.uniform_samples = static_cast<const float*>(uniform_samples.data_ptr());
  p.uniform_final = static_cast<const float*>(uniform_final.data_ptr());
  p.accept_len_out = static_cast<int32_t*>(accept_len_out.data_ptr());
  p.bonus_out = static_cast<int64_t*>(bonus_out.data_ptr());
  p.retrive_index = write_chain_out ? static_cast<const int64_t*>(retrive_index.data_ptr()) : nullptr;
  p.predicts_out = write_chain_out ? static_cast<int32_t*>(predicts_out.data_ptr()) : nullptr;
  p.accept_index_out = write_chain_out ? static_cast<int32_t*>(accept_index_out.data_ptr()) : nullptr;

  p.stride_cand_b = candidates.stride(0);
  p.stride_cand_s = candidates.stride(1);
  p.stride_tp_b = target_probs.stride(0);
  p.stride_tp_s = target_probs.stride(1);
  p.stride_tp_v = target_probs.stride(2);
  p.stride_cid_b = candidate_ids.stride(0);
  p.stride_cid_s = candidate_ids.stride(1);
  p.stride_cid_k = candidate_ids.stride(2);
  p.stride_q_b = q_rows.stride(0);
  p.stride_q_s = q_rows.stride(1);
  p.stride_q_k = q_rows.stride(2);
  p.stride_u_b = uniform_samples.stride(0);
  p.stride_u_s = uniform_samples.stride(1);
  p.stride_uf_b = uniform_final.stride(0);
  p.stride_ri_b = write_chain_out ? retrive_index.stride(0) : 0;
  p.stride_ri_s = write_chain_out ? retrive_index.stride(1) : 0;
  p.stride_ai_b = write_chain_out ? accept_index_out.stride(0) : 0;
  p.stride_ai_s = write_chain_out ? accept_index_out.stride(1) : 0;

  p.B = B;
  p.block_size = block_size;
  p.vocab_size = V;
  p.K_q = K_q;

  if (write_chain_out) {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(sparse_q_spec_sample_kernel<true>, p);
  } else {
    LaunchKernel(static_cast<uint32_t>(B), static_cast<uint32_t>(kThreads), dev)(sparse_q_spec_sample_kernel<false>, p);
  }
}

}  // namespace sglang::ppu_sparse_q_spec_sample

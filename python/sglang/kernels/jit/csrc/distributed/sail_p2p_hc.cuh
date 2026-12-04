// SPDX-License-Identifier: Apache-2.0
#ifndef SGLANG_SAIL_P2P_HC_CUH_
#define SGLANG_SAIL_P2P_HC_CUH_

#include "sail_p2p_barrier.cuh"

#ifndef SAIL_P2P_N_LOCAL
#define SAIL_P2P_N_LOCAL 8
#endif
#ifndef SAIL_P2P_N_NODES
#define SAIL_P2P_N_NODES 2
#endif
#ifndef SAIL_P2P_H
#define SAIL_P2P_H 8192
#endif
#ifndef SAIL_P2P_HC
#define SAIL_P2P_HC 4
#endif
#ifndef SAIL_P2P_R
#define SAIL_P2P_R 1024
#endif

namespace sglang::sail_p2p {

constexpr int kNLocal = SAIL_P2P_N_LOCAL;
constexpr int kNNodes = SAIL_P2P_N_NODES;
constexpr int kH = SAIL_P2P_H;
constexpr int kHC = SAIL_P2P_HC;
constexpr int kR = SAIL_P2P_R;

constexpr int kHU4 = kH / 8;
constexpr int kHF4 = kH / 4;
constexpr int kHCHU4 = kHC * kHU4;
constexpr int kShardU4 = kHU4 / kNLocal;
constexpr int kSliceU4 = kHC * kShardU4;
constexpr int kHShard = kH / kNLocal;
constexpr int kHShardU2 = kHShard / 4;
constexpr int kRF4 = kR / 4;
constexpr int kRsChunks = kHU4 / 256;
constexpr int kGateIters = kHCHU4 / 256;
constexpr int kNormIters = kHU4 / 256;
constexpr float kInvHC = 1.0f / static_cast<float>(kHC);
constexpr float kInvH = 1.0f / static_cast<float>(kH);

static_assert(kNLocal >= 2 && kNLocal <= 8, "kNLocal must be in [2, 8]");
static_assert(kNNodes >= 1 && kNNodes <= 8, "kNNodes must be in [1, 8]");
static_assert(kH % 2048 == 0, "kH must be divisible by 2048");
static_assert(kHU4 % kNLocal == 0, "kH / 8 must be divisible by kNLocal");
static_assert(kHC >= 2, "kHC must be >= 2");
static_assert(kR % 4 == 0, "kR must be divisible by 4");
static_assert(kHShard % 4 == 0, "kHShard must be divisible by 4");

using LocalPeers = PeerPtrs<kNLocal>;
using InterPeers = PeerPtrs<kNNodes>;

__device__ __forceinline__ void sum_local_bf16_u4(const LocalPeers& peers, int64_t src_off, float acc[8]) {
#pragma unroll
  for (int k = 0; k < 8; ++k)
    acc[k] = 0.f;
#pragma unroll
  for (int p = 0; p < kNLocal; ++p) {
    uint4 v = reinterpret_cast<const uint4*>(peers.p[p])[src_off];
    const bf162* b2 = reinterpret_cast<const bf162*>(&v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 f = __bfloat1622float2(b2[k]);
      acc[2 * k] += f.x;
      acc[2 * k + 1] += f.y;
    }
  }
}

__global__ __launch_bounds__(256, 4) void reduce_scatter_intra_fp32_kernel(
    LocalPeers flags,
    int my_rank,
    int slot,
    u64* block_gens,
    ull* local_done,
    LocalPeers peers_in,
    float* __restrict__ out_fp32,
    int m_local) {
  p2p_barrier<kNLocal, 256>(flags, my_rank, slot, block_gens, local_done, false);
  int tid = threadIdx.x;
  int total_work = kNNodes * m_local * kRsChunks;
  for (int w = blockIdx.x; w < total_work; w += gridDim.x) {
    int out_row = w / kRsChunks;
    int chunk = w - out_row * kRsChunks;
    int vec = chunk * 256 + tid;
    int dst_node = out_row / m_local;
    int r_in_node = out_row - dst_node * m_local;
    int src_row = (dst_node * kNLocal + my_rank) * m_local + r_in_node;
    float acc[8];
    sum_local_bf16_u4(peers_in, static_cast<int64_t>(src_row) * kHU4 + vec, acc);
    float4* dst = reinterpret_cast<float4*>(out_fp32) + static_cast<int64_t>(out_row) * kHF4 + vec * 2;
    dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  }
}

inline void reduce_scatter_intra_fp32(
    const vi64& fptrs,
    int my_rank,
    int slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& ptrs,
    Tensor out_fp32,
    int max_cta) {
  int m_local = static_cast<int>(out_fp32.size(0)) / kNNodes;
  int grid = min(min(kNNodes * m_local * kRsChunks, max_cta), 256);
  reduce_scatter_intra_fp32_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(ptrs),
      ptr<float>(out_fp32),
      m_local);
}

template <bool USE_RS>
__global__ __launch_bounds__(256, 2) void hc_combine_apply_norm_tmpl(
    InterPeers inter_flags,
    int node_rank,
    int inter_slot,
    u64* inter_bgens,
    ull* inter_ldone,
    InterPeers inter_in,
    int row_offset,
    LocalPeers flags,
    int my_rank,
    int slot,
    u64* block_gens,
    ull* local_done,
    LocalPeers peers_x,
    const bf16* __restrict__ block_out,
    const bf16* __restrict__ residual,
    const bf16* __restrict__ normed_in,
    const bf16* __restrict__ inject_weight,
    const bf16* __restrict__ weight,
    bf16* __restrict__ out_combined,
    bf16* __restrict__ out_slice,
    float eps,
    int m_local) {
  int bid = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  if constexpr (USE_RS && kNNodes > 1) {
    p2p_barrier<kNNodes, 256>(inter_flags, node_rank, inter_slot, inter_bgens, inter_ldone, false);
  }
  __shared__ float smem[8];
  int total_rows_hc = kHC * m_local;
  for (int w = bid; w < total_rows_hc; w += gridDim.x) {
    int row = w / kHC, branch = w - row * kHC;
    const uint4* x_ptr = reinterpret_cast<const uint4*>(normed_in) + static_cast<int64_t>(row) * kHCHU4;
    const uint4* iw_ptr = reinterpret_cast<const uint4*>(inject_weight) + static_cast<int64_t>(branch) * kHCHU4;
    float g_acc = 0.0f;
#pragma unroll
    for (int k = 0; k < kGateIters; ++k) {
      int idx = tid + k * 256;
      uint4 xv = x_ptr[idx], wv = iw_ptr[idx];
      const bf162* xb = reinterpret_cast<const bf162*>(&xv);
      const bf162* wb = reinterpret_cast<const bf162*>(&wv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 xf = __bfloat1622float2(xb[j]), wf = __bfloat1622float2(wb[j]);
        g_acc += xf.x * wf.x + xf.y * wf.y;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      g_acc += __shfl_xor_sync(0xffffffff, g_acc, off);
    if (lane == 0) smem[wid] = g_acc;
    __syncthreads();
    if (wid == 0 && lane == 0) {
      float s = 0.0f;
#pragma unroll
      for (int sp = 0; sp < 8; ++sp)
        s += smem[sp];
      smem[0] = s;
    }
    __syncthreads();
    float total = smem[0];
    __syncthreads();
    float gate = 2.0f / (1.0f + expf(-total * kInvHC)), ss = 0.0f;
    const uint4* r_ptr = reinterpret_cast<const uint4*>(residual) + (static_cast<int64_t>(row) * kHC + branch) * kHU4;
    const uint4* b_ptr =
        USE_RS ? nullptr : (reinterpret_cast<const uint4*>(block_out) + static_cast<int64_t>(row) * kHU4);
    int64_t rs_row_off = static_cast<int64_t>(row_offset + row) * kHF4;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(weight) + static_cast<int64_t>(branch) * kHU4;
    uint4* c_ptr = reinterpret_cast<uint4*>(out_combined) + (static_cast<int64_t>(row) * kHC + branch) * kHU4;
    uint4* n_ptr = reinterpret_cast<uint4*>(peers_x.p[my_rank]) + (static_cast<int64_t>(row) * kHC + branch) * kHU4;
    uint4 c_vec[kNormIters], w_vec[kNormIters];
#pragma unroll
    for (int k = 0; k < kNormIters; ++k) {
      int idx = tid + k * 256;
      uint4 rv = r_ptr[idx], bv;
      w_vec[k] = w_ptr[idx];
      bf162 bb_arr[4];
      const bf162* bb = bb_arr;
      if constexpr (USE_RS) {
        float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 s1 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int n = 0; n < kNNodes; ++n) {
          const float4* pf4 = reinterpret_cast<const float4*>(inter_in.p[n]) + rs_row_off;
          float4 v0 = pf4[idx * 2], v1 = pf4[idx * 2 + 1];
          s0.x += v0.x;
          s0.y += v0.y;
          s0.z += v0.z;
          s0.w += v0.w;
          s1.x += v1.x;
          s1.y += v1.y;
          s1.z += v1.z;
          s1.w += v1.w;
        }
        bb_arr[0] = __floats2bfloat162_rn(s0.x, s0.y);
        bb_arr[1] = __floats2bfloat162_rn(s0.z, s0.w);
        bb_arr[2] = __floats2bfloat162_rn(s1.x, s1.y);
        bb_arr[3] = __floats2bfloat162_rn(s1.z, s1.w);
      } else {
        bv = b_ptr[idx];
        bb = reinterpret_cast<const bf162*>(&bv);
      }
      const bf162* rb = reinterpret_cast<const bf162*>(&rv);
      bf162* cb = reinterpret_cast<bf162*>(&c_vec[k]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 rf = __bfloat1622float2(rb[j]), bf = __bfloat1622float2(bb[j]);
        bf162 c2 = __halves2bfloat162(__float2bfloat16(rf.x + gate * bf.x), __float2bfloat16(rf.y + gate * bf.y));
        cb[j] = c2;
        float2 cf = __bfloat1622float2(c2);
        ss += cf.x * cf.x + cf.y * cf.y;
      }
      c_ptr[idx] = c_vec[k];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      ss += __shfl_xor_sync(0xffffffff, ss, off);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
      float s = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
      for (int off = 4; off > 0; off >>= 1)
        s += __shfl_xor_sync(0xffffffff, s, off);
      if (lane == 0) smem[0] = rsqrtf(s * kInvH + eps);
    }
    __syncthreads();
    float rrms = smem[0];
#pragma unroll
    for (int k = 0; k < kNormIters; ++k) {
      const bf162 *cb = reinterpret_cast<const bf162*>(&c_vec[k]), *wb = reinterpret_cast<const bf162*>(&w_vec[k]);
      uint4 nv;
      bf162* nb = reinterpret_cast<bf162*>(&nv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float2 cf = __bfloat1622float2(cb[j]), wf = __bfloat1622float2(wb[j]);
        nb[j] = __halves2bfloat162(
            __float2bfloat16(cf.x * rrms * (1.0f + wf.x)), __float2bfloat16(cf.y * rrms * (1.0f + wf.y)));
      }
      n_ptr[tid + k * 256] = nv;
    }
    if (w + static_cast<int>(gridDim.x) < total_rows_hc) __syncthreads();
  }
  __syncthreads();
  p2p_barrier<kNLocal, 256>(flags, my_rank, slot, block_gens, local_done, true);
  int total_a2a = kNLocal * m_local;
  for (int w = bid; w < total_a2a; w += gridDim.x) {
    int peer = w / m_local, row_local = w - peer * m_local;
    const uint4* src_base = reinterpret_cast<const uint4*>(peers_x.p[peer]) + static_cast<int64_t>(row_local) * kHCHU4;
    uint4* dst_s = reinterpret_cast<uint4*>(out_slice) + static_cast<int64_t>(w) * kSliceU4;
    for (int idx = tid; idx < kSliceU4; idx += 256) {
      int b = idx / kShardU4;
      int c = idx - b * kShardU4;
      dst_s[idx] = src_base[b * kHU4 + my_rank * kShardU4 + c];
    }
  }
}

inline void hc_combine_apply_norm_alltoall(
    const vi64& fptrs,
    int my_rank,
    int slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& xptrs,
    Tensor block_out,
    Tensor residual,
    Tensor normed_in,
    Tensor inject_weight,
    Tensor weight,
    Tensor out_combined,
    Tensor out_slice,
    float eps,
    int max_cta) {
  int m_local = static_cast<int>(block_out.size(0));
  InterPeers dummy_inter{};
  int grid =
      min(min(kNLocal * m_local, max_cta),
          max_resident_ctas(reinterpret_cast<const void*>(hc_combine_apply_norm_tmpl<false>), 256, 256));
  hc_combine_apply_norm_tmpl<false><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      dummy_inter,
      0,
      0,
      nullptr,
      nullptr,
      dummy_inter,
      0,
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(xptrs),
      ptr<bf16>(block_out),
      ptr<bf16>(residual),
      ptr<bf16>(normed_in),
      ptr<bf16>(inject_weight),
      ptr<bf16>(weight),
      ptr<bf16>(out_combined),
      ptr<bf16>(out_slice),
      eps,
      m_local);
}

inline void rs_hc_combine_apply_norm_alltoall(
    const vi64& inter_fptrs,
    int node_rank,
    int inter_slot,
    Tensor inter_bgens,
    Tensor inter_ldone,
    const vi64& inter_ptrs,
    int row_offset,
    const vi64& fptrs,
    int my_rank,
    int hc_slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& xptrs,
    Tensor residual,
    Tensor normed_in,
    Tensor inject_weight,
    Tensor weight,
    Tensor out_combined,
    Tensor out_slice,
    float eps,
    int max_cta) {
  int m_local = static_cast<int>(residual.size(0));
  int grid =
      min(min(kNLocal * m_local, max_cta),
          max_resident_ctas(reinterpret_cast<const void*>(hc_combine_apply_norm_tmpl<true>), 256, 256));
  hc_combine_apply_norm_tmpl<true><<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      to_peer_ptrs<kNNodes>(inter_fptrs),
      node_rank,
      inter_slot,
      ptr<u64>(inter_bgens),
      ptr<ull>(inter_ldone),
      to_peer_ptrs<kNNodes>(inter_ptrs),
      row_offset,
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      hc_slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(xptrs),
      nullptr,
      ptr<bf16>(residual),
      ptr<bf16>(normed_in),
      ptr<bf16>(inject_weight),
      ptr<bf16>(weight),
      ptr<bf16>(out_combined),
      ptr<bf16>(out_slice),
      eps,
      m_local);
}

__global__ __launch_bounds__(256, 2) void hc_alltoall_kernel(
    LocalPeers flags,
    int my_rank,
    int slot,
    u64* block_gens,
    ull* local_done,
    LocalPeers peers_x,
    const bf16* __restrict__ x_in,
    bf16* __restrict__ out_slice,
    int nocopy,
    int m_local) {
  int tid = threadIdx.x, total_w = kNLocal * m_local;
  if (!nocopy) {
    for (int w = blockIdx.x; w < total_w; w += gridDim.x) {
      const uint4* src = reinterpret_cast<const uint4*>(x_in) + static_cast<int64_t>(w) * kSliceU4;
      uint4* dst = reinterpret_cast<uint4*>(peers_x.p[my_rank]) + static_cast<int64_t>(w) * kSliceU4;
      for (int idx = tid; idx < kSliceU4; idx += 256)
        dst[idx] = src[idx];
    }
    __syncthreads();
  }
  p2p_barrier<kNLocal, 256>(flags, my_rank, slot, block_gens, local_done, true);
  for (int rg = blockIdx.x; rg < total_w; rg += gridDim.x) {
    int sr = rg / m_local, srow = rg - sr * m_local;
    const uint4* sb = reinterpret_cast<const uint4*>(peers_x.p[sr]) + static_cast<int64_t>(srow) * kHCHU4;
    uint4* db = reinterpret_cast<uint4*>(out_slice) + static_cast<int64_t>(rg) * kSliceU4;
    for (int idx = tid; idx < kSliceU4; idx += 256) {
      int b = idx / kShardU4;
      int c = idx - b * kShardU4;
      db[idx] = sb[b * kHU4 + my_rank * kShardU4 + c];
    }
  }
}

inline void hc_alltoall(
    const vi64& fptrs,
    int my_rank,
    int slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& xptrs,
    Tensor x_in,
    Tensor out_slice,
    int nocopy,
    int max_cta) {
  int m_local = static_cast<int>(x_in.size(0));
  int grid = min(
      min(kNLocal * m_local, max_cta), max_resident_ctas(reinterpret_cast<const void*>(hc_alltoall_kernel), 256, 256));
  hc_alltoall_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(xptrs),
      ptr<bf16>(x_in),
      ptr<bf16>(out_slice),
      nocopy,
      m_local);
}

__global__ __launch_bounds__(256, 4) void hc_reduce_silu_kernel(
    LocalPeers flags,
    int my_rank,
    int slot,
    u64* block_gens,
    ull* local_done,
    LocalPeers peers_p_fp32,
    bf16* __restrict__ out_bf16,
    int num_rows) {
  p2p_barrier<kNLocal, 256>(flags, my_rank, slot, block_gens, local_done, false);
  for (int row = blockIdx.x; row < num_rows; row += gridDim.x) {
    for (int col = threadIdx.x; col < kRF4; col += 256) {
      int64_t off = static_cast<int64_t>(row) * kRF4 + col;
      float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < kNLocal; ++r) {
        float4 v = reinterpret_cast<const float4*>(peers_p_fp32.p[r])[off];
        acc.x += v.x;
        acc.y += v.y;
        acc.z += v.z;
        acc.w += v.w;
      }
      auto sq = [](float s) {
        float a = s * kInvHC;
        return a / (1.0f + expf(-a));
      };
      uint2 ov;
      bf162* o2 = reinterpret_cast<bf162*>(&ov);
      o2[0] = __floats2bfloat162_rn(sq(acc.x), sq(acc.y));
      o2[1] = __floats2bfloat162_rn(sq(acc.z), sq(acc.w));
      reinterpret_cast<uint2*>(out_bf16)[off] = ov;
    }
  }
}

inline void hc_reduce_silu(
    const vi64& fptrs,
    int my_rank,
    int slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& pptrs,
    Tensor out_bf16,
    int max_cta) {
  int num_rows = static_cast<int>(out_bf16.size(0));
  int grid = min(min(num_rows, max_cta), 256);
  hc_reduce_silu_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(pptrs),
      ptr<bf16>(out_bf16),
      num_rows);
}

__global__ __launch_bounds__(256, 2) void hc_mix_epilogue_gather_kernel(
    LocalPeers flags,
    int my_rank,
    int slot,
    u64* block_gens,
    ull* local_done,
    LocalPeers peers_out,
    const float* __restrict__ gates_fp32,
    const bf16* __restrict__ x_slice,
    bf16* __restrict__ out_bf16,
    int m_local) {
  int tid = threadIdx.x;
  int total_rows = kNLocal * m_local;
  for (int row = blockIdx.x; row < total_rows; row += gridDim.x) {
    const float4* g4 = reinterpret_cast<const float4*>(gates_fp32 + static_cast<int64_t>(row) * kHC * kHShard);
    const uint2* x2 = reinterpret_cast<const uint2*>(x_slice + static_cast<int64_t>(row) * kHC * kHShard);
    uint2* dst_p =
        reinterpret_cast<uint2*>(reinterpret_cast<bf16*>(peers_out.p[my_rank]) + static_cast<int64_t>(row) * kHShard);
    for (int col = tid; col < kHShardU2; col += 256) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int b = 0; b < kHC; ++b) {
        int off = b * kHShardU2 + col;
        float4 gv = g4[off];
        uint2 xv = x2[off];
        const bf162* xb = reinterpret_cast<const bf162*>(&xv);
        float2 xf0 = __bfloat1622float2(xb[0]), xf1 = __bfloat1622float2(xb[1]);
        acc[0] += (1.0f / (1.0f + expf(-gv.x))) * xf0.x;
        acc[1] += (1.0f / (1.0f + expf(-gv.y))) * xf0.y;
        acc[2] += (1.0f / (1.0f + expf(-gv.z))) * xf1.x;
        acc[3] += (1.0f / (1.0f + expf(-gv.w))) * xf1.y;
      }
      uint2 ov;
      bf162* o2 = reinterpret_cast<bf162*>(&ov);
      o2[0] = __floats2bfloat162_rn(acc[0] * kInvHC, acc[1] * kInvHC);
      o2[1] = __floats2bfloat162_rn(acc[2] * kInvHC, acc[3] * kInvHC);
      dst_p[col] = ov;
    }
  }
  __syncthreads();
  p2p_barrier<kNLocal, 256>(flags, my_rank, slot, block_gens, local_done, true);
  for (int rl = blockIdx.x; rl < m_local; rl += gridDim.x) {
    uint4* dst = reinterpret_cast<uint4*>(out_bf16) + static_cast<int64_t>(rl) * kHU4;
    for (int idx = tid; idx < kHU4; idx += 256) {
      int p = idx / kShardU4;
      int c = idx - p * kShardU4;
      const uint4* src =
          reinterpret_cast<const uint4*>(peers_out.p[p]) + static_cast<int64_t>(my_rank * m_local + rl) * kShardU4;
      dst[idx] = src[c];
    }
  }
}

inline void hc_mix_epilogue_gather(
    const vi64& fptrs,
    int my_rank,
    int slot,
    Tensor bgens,
    Tensor ldone,
    const vi64& optrs,
    Tensor gates_fp32,
    Tensor x_slice,
    Tensor out_bf16,
    int max_cta) {
  int m_local = static_cast<int>(out_bf16.size(0));
  int grid =
      min(min(kNLocal * m_local, max_cta),
          max_resident_ctas(reinterpret_cast<const void*>(hc_mix_epilogue_gather_kernel), 256, 256));
  hc_mix_epilogue_gather_kernel<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      to_peer_ptrs<kNLocal>(fptrs),
      my_rank,
      slot,
      ptr<u64>(bgens),
      ptr<ull>(ldone),
      to_peer_ptrs<kNLocal>(optrs),
      ptr<float>(gates_fp32),
      ptr<bf16>(x_slice),
      ptr<bf16>(out_bf16),
      m_local);
}

}  // namespace sglang::sail_p2p
#endif  // SGLANG_SAIL_P2P_HC_CUH_

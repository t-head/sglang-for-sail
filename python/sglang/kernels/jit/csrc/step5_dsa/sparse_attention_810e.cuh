// SPDX-License-Identifier: Apache-2.0
// Adapted from vllm-project/vllm-sail #562, e67fc37d, step5_dsa_attention_sm80.hg.
// TC01 fragments are specific to ZW810E. SGLang supplies separate K/V planes
// and already resolved physical regions, including the current causal region.
#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cmath>
#include <cstdint>

namespace sglang::step5_810e {
using Bf = __ppu_bfloat16;
struct Args {
  const Bf *q, *k, *v, *gate;
  Bf* out;
  const int64_t* packed;
  const int32_t *counts, *lengths, *valid_rows;
  float *partial, *stats, *lse;
  int rows, heads, slots, regions, splits;
  int64_t qs, os;
  float scale;
  int* shared_tiles;
  static constexpr int kt = 192, qh = 192, oh = 192;
};

struct Operand {
  unsigned x[4];
};
struct Acc {
  float x[8];
};
__device__ __forceinline__ void mma(Acc& c, const Operand& a, const Operand& b) {
  asm volatile(
      "ppu.tc01.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7},{%8,%9,%10,%11},{%12,%13,%14,%15},"
      "{%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3]), "+f"(c.x[4]), "+f"(c.x[5]), "+f"(c.x[6]), "+f"(c.x[7])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x[0]), "r"(b.x[1]), "r"(b.x[2]), "r"(b.x[3]));
}
__device__ __forceinline__ unsigned pack(Bf a, Bf b) {
  return unsigned(__bfloat16_as_ushort(a)) | (unsigned(__bfloat16_as_ushort(b)) << 16);
}

__device__ __forceinline__ void copy8(Bf* dst, const Bf* src, int stride, int height, int width, int cube_h = 8) {
  unsigned sm = unsigned(__cvta_generic_to_shared(dst));
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.padz.swzl.2d.b16 [%0], [%1], {%2,%3,%4,%5,%6,%7}, "
      "{%8,%9,%10,%11};" ::"r"(sm),
      "l"(src),
      "r"(1),
      "r"(height),
      "r"(stride),
      "r"(0),
      "r"(0),
      "r"(0),
      "r"(1),
      "r"(cube_h),
      "r"(width),
      "r"(1)
      : "memory");
}
template <bool Trans>
__device__ __forceinline__ void matrix(unsigned* x, Bf* src, int height, int byte) {
  auto sm = static_cast<unsigned long long>(__cvta_generic_to_shared(src));
#define OP(s)                                                                    \
  asm volatile(s " {%0,%1,%2,%3}, [%4], {%5,%6,%7,%8,%9,%10};"                   \
               : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3])                  \
               : "l"(sm), "r"(0), "r"(0), "r"(1), "r"(height), "r"(1), "r"(byte) \
               : "memory")
  if constexpr (Trans) {
    OP("ppu.tc01.ldmatrix.sync.aligned.m16n16.x1.swzl.trans.shared.b16");
  } else {
    OP("ppu.tc01.ldmatrix.sync.aligned.m8n8.x4.swzl.shared.b16");
  }
#undef OP
}

__device__ __forceinline__ unsigned load_pair(const Bf* p) {
  return pack(p[0], p[1]);
}
__device__ __forceinline__ unsigned as_operand(unsigned x, unsigned lane) {
  // Map score columns from the tc01 accumulator layout to packed BF16 operand pairs.
  int from = (lane & ~3u) + ((2 * lane) & 3u);
  unsigned lo = __shfl_sync(0xffffffffu, x, from);
  unsigned hi = __shfl_sync(0xffffffffu, x, from + 1);
  return __byte_perm(lo, hi, (lane & 2u) ? 0x7632 : 0x5410);
}
template <bool TwoRows = false, int Frags>
__device__ __forceinline__ void update_softmax(
    Acc (&score)[Frags],
    Operand (&weights)[Frags],
    Acc (&acc)[12],
    const uint64_t (&entries)[2 * Frags],
    int shift,
    int lane,
    float scale,
    float (&maximum)[2],
    float (&denom)[2]) {
  // A warp only needs the head-wise max reduction when a running bound is exceeded.
  float peaks[2];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float mx = maximum[half];
#pragma unroll
    for (int t = 0; t < Frags; ++t) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int tok = lane % 4 + 4 * j, valid = (entries[t * 2 + tok / 8] >> (shift + (TwoRows ? 4 * half : 0))) & 15;
        float& s = score[t].x[half * 4 + j];
        s = tok % 8 < valid ? s * (scale * 1.4426950408889634f) : -INFINITY;
        mx = fmaxf(mx, s);
      }
    }
    peaks[half] = mx;
  }
  if (__any_sync(0xffffffffu, peaks[0] > maximum[0] || peaks[1] > maximum[1])) {
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      float mx = peaks[half];
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
      if (mx > maximum[half] && maximum[half] != -INFINITY) mx = ceilf(mx * 0.125f) * 8.f;
      float alpha = maximum[half] == mx ? 1.f : __exp2f(maximum[half] - mx);
      denom[half] *= alpha;
#pragma unroll
      for (int k = 0; k < 12; ++k) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
          acc[k].x[4 * half + j] *= alpha;
      }
      maximum[half] = mx;
    }
  }
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    float pivot = maximum[half] == -INFINITY ? 0.f : maximum[half];
#pragma unroll
    for (int t = 0; t < Frags; ++t) {
      Bf w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float x = score[t].x[4 * half + j];
        float v = __exp2f(x - pivot);
        w[j] = __float2bfloat16_rn(v);
        denom[half] += v;
      }
      unsigned lo = pack(w[0], w[1]), hi = pack(w[2], w[3]);
      weights[t].x[2 * half] = as_operand(lo, lane);
      weights[t].x[2 * half + 1] = as_operand(hi, lane);
    }
  }
}
template <bool TwoRows = false>
__device__ __forceinline__ void write_result(
    const Args& p,
    int row,
    int split,
    int lane,
    const Acc (&acc)[12],
    const float (&maximum)[2],
    const float (&denom)[2],
    int end = 0) {
  const int head = lane / 4;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    int h = TwoRows ? head % p.heads : head + half * 8;
    int output_row = row + (TwoRows ? half : 0);
    // Each four-lane subgroup owns a head. Four-head decode only
    // exports the first half warp, but all lanes must participate in shuffles.
    float sum = denom[half];
    sum += __shfl_xor_sync(0xffffffffu, sum, 1);
    sum += __shfl_xor_sync(0xffffffffu, sum, 2);
    if ((TwoRows && output_row >= end) || h >= p.heads) continue;
    // Fragment partials keep their numerator and both softmax statistics until the merge.
    if (p.splits > 1) {
      int64_t idx = (int64_t(output_row) * p.splits + split) * p.heads + h;
      if (!(lane & 3)) {
        p.stats[2 * idx] = maximum[half];
        p.stats[2 * idx + 1] = sum;
      }
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        int64_t off =
            ((int64_t(output_row) * p.splits + split) * p.heads * 192) + ((k * p.heads + h) * 4 + lane % 4) * 4;
        auto z =
            make_float4(acc[k].x[4 * half], acc[k].x[4 * half + 1], acc[k].x[4 * half + 2], acc[k].x[4 * half + 3]);
        *reinterpret_cast<float4*>(p.partial + off) = z;
      }
      continue;
    }
    if (!(lane & 3))
      p.lse[output_row * p.heads + h] = sum > 0 ? (maximum[half] + log2f(sum)) * 0.69314718056f : -INFINITY;
    float inv = sum > 0 ? 1.f / sum : 0.f;
    float gate = 1.f;
    if (p.gate) {
      float v = __bfloat162float(p.gate[output_row * p.heads + h]);
      gate = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + __expf(-v))));
    }
#pragma unroll
    for (int k = 0; k < 12; ++k) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int d = 16 * k + lane % 4 + 4 * j;
        float val = acc[k].x[4 * half + j] * inv;
        p.out[int64_t(output_row) * p.os + h * p.oh + d] =
            __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(val)) * gate);
      }
    }
  }
}
// Match the AIU 16x64 TSM swizzle when the two physical regions are discontiguous.
__device__ __forceinline__ void copy_region(Bf* dst, const Bf* src, int64_t stride, int region, int lane, int live) {
#pragma unroll
  for (int band = 0; band < 6; ++band) {
    int token = lane / 4;
    int vec = band * 4 + lane % 4;
    int slice = (vec / 2) & 3, rot = (slice % 2 * 2 + slice / 2) * 2;
    int index =
        (vec / 2) * 256 + region * 128 + (token / 4) * 64 + ((((token % 4 * 2 + vec % 2) ^ (token / 4)) + rot) & 7) * 8;
    unsigned sm = unsigned(__cvta_generic_to_shared(dst + index));
    asm volatile("ppu.cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sm),
                 "l"(src + token * stride + vec * 8),
                 "r"(token < live ? 16 : 0)
                 : "memory");
  }
}
template <bool Trans>
__device__ __forceinline__ void load_fragment(Operand& b, Bf* stage, int k) {
  matrix<Trans>(b.x, stage + (k / 4) * 1024, 16, (k % 4) * 32);
}

// For short prefill use the decode split pipeline with inclusive positions.
// Large prefill tiles with unequal selections also take this independent path.
template <bool Prefill>
__global__ void paged_attention(Args p) {
  __shared__ __align__(128) Bf buf[2][3][16 * 192 + 128];
  constexpr int Warps = 2, Lead = 4;
  int lane = threadIdx.x & 31, warp = __builtin_ppu_to_uniform_b32(threadIdx.x >> 5);
  int work = blockIdx.x * Warps + warp;
  int row = work % p.rows, split = work / p.rows;
  if (split >= p.splits) return;
  if constexpr (Prefill) {
    if (p.shared_tiles && p.shared_tiles[row / (64 / p.heads)]) return;
  }
  int64_t pos = int64_t(p.lengths[row]) - (Prefill ? 0 : 1);
  int live = (Prefill || row < p.valid_rows[0]) && pos >= 0 ? min(p.slots, max(0, p.counts[row])) : 0;
  int ntiles = (live + 1) / 2;
  int begin = 2 * (split * ntiles / p.splits);
  int stop = min(live, 2 * ((split + 1) * ntiles / p.splits));
  const int head = lane / 4, col = 2 * (lane % 4);
  Operand q[12];
  Acc acc[12]{};
  float maximum[2] = {-INFINITY, -INFINITY}, denom[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < 12; ++k) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int h = head + 8 * (i / 2);
      q[k].x[i] = 0;
      if (h < p.heads) {
        const Bf* src = p.q + int64_t(row) * p.qs + h * p.qh + 16 * k + col + 8 * (i % 2);
        q[k].x[i] = load_pair(src);
      }
    }
  }

  uint64_t lane_offset = 0;
  unsigned lane_count = 0;
  int lens[2][2];
  int64_t off[2][2];
  auto resolve = [&](int base, int st) {
    int slot = base - begin;
    if ((slot & 31) == 0) {
      int index = base + lane;
      int64_t entry = index < stop ? p.packed[int64_t(row) * p.slots + index] : -1;
      int region = int(entry >> 32);
      int64_t start = uint32_t(entry);
      bool valid = unsigned(region) < unsigned(p.regions) && start <= pos;
      lane_count = valid ? int(min(int64_t(8), pos - start + 1)) : 0;
      lane_offset = valid ? int64_t(region) * 8 * p.kt : 0;
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int source = (slot & 31) + r;
      unsigned lo = __builtin_ppu_to_uniform_b32(__shfl_sync(~0u, unsigned(lane_offset), source));
      unsigned hi = __builtin_ppu_to_uniform_b32(__shfl_sync(~0u, unsigned(lane_offset >> 32), source));
      lens[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(~0u, lane_count, source));
      off[st][r] = (uint64_t(hi) << 32) | lo;
    }
  };
  auto copy = [&](bool val, int st) {
    bool pair = lens[st][1] == 0 || (lens[st][0] == 8 && off[st][1] == off[st][0] + 8 * p.kt);
    if (pair) {
#pragma unroll
      for (int d = 0; d < 3; ++d)
        copy8(
            buf[warp][val ? 2 : st] + d * 1024,
            (val ? p.v : p.k) + off[st][0] + d * 64,
            int(p.kt),
            lens[st][0] + lens[st][1],
            64,
            16);
    } else {
#pragma unroll
      for (int r = 0; r < 2; ++r)
        copy_region(buf[warp][val ? 2 : st], (val ? p.v : p.k) + off[st][r], p.kt, r, lane, lens[st][r]);
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };
  if (begin < stop) {
    resolve(begin, 0);
    copy(false, 0);
    copy(true, 0);
  }
  for (int base = begin; base < stop; base += 2) {
    int st = ((base - begin) / 2) & 1;
    bool next = base + 2 < stop;
    asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
    Acc score[1]{};
    {
      Operand pipe[Lead];
      auto read = [&](Operand& f, int k) { load_fragment<false>(f, buf[warp][st], k); };
#pragma unroll
      for (int k = 0; k < Lead; ++k)
        read(pipe[k], k);
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        auto f = pipe[k % Lead];
        if (k + Lead < 12) read(pipe[k % Lead], k + Lead);
        mma(score[0], q[k], f);
      }
    }
    uint64_t limit[2] = {unsigned(lens[st][0]), unsigned(lens[st][1])};
    if (next) {
      resolve(base + 2, st ^ 1);
      copy(false, st ^ 1);
    }
    Operand weights[1];
    update_softmax(score, weights, acc, limit, 0, lane, p.scale, maximum, denom);
    if (next) {
      asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    } else {
      asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    }
    __syncwarp();
    {
      Operand pipe[Lead];
      auto read = [&](Operand& f, int k) { load_fragment<true>(f, buf[warp][2], k); };
#pragma unroll
      for (int k = 0; k < Lead; ++k)
        read(pipe[k], k);
#pragma unroll
      for (int k = 0; k < 12; ++k) {
        auto f = pipe[k % Lead];
        if (k + Lead < 12) read(pipe[k % Lead], k + Lead);
        mma(acc[k], weights[0], f);
      }
    }
    __syncwarp();
    if (next) copy(true, st ^ 1);
  }
  write_result(p, row, split, lane, acc, maximum, denom);
}

// One CTA verifies an ordered selection and stages it for four TC01 warps.
// Each half of the 16-row MMA covers eight heads. Paired queries retain
// independent causal limits even when the last region is only partly visible.
template <int Heads>
__global__ void tiled_prefill(Args p) {
  constexpr bool TwoRows = Heads <= 8;
  constexpr int Tile = 64 / Heads;
  p.heads = Heads;
  int first = blockIdx.x * Tile;
  int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  int live = min(p.slots, max(0, p.counts[first]));
  if (first + Tile > p.rows) {
    if (!tid) p.shared_tiles[blockIdx.x] = 0;
    return;
  }

  // The first row defines a common list. A differing slot clears its
  // membership bit and contributes a private entry for the corresponding
  // query. A bounded list avoids building an unbounded union in shared memory.
  constexpr int MaxExtra = 64;
  __shared__ int64_t words[513 + MaxExtra];
  __shared__ unsigned members[513 + MaxExtra];
  __shared__ int extra[MaxExtra], size;
  // Never stage uninitialized tail slots. Multiplying a masked score by a
  // stale NaN in V would still poison an otherwise valid output.
  int64_t last = -1;
#pragma unroll
  for (int i = 0; i < Tile; ++i)
    last = max(last, int64_t(p.lengths[first + i]));
  if (!tid) size = 0;
  __syncthreads();
  bool mismatch = tid < Tile && p.counts[first + tid] != live;
  for (int col = tid; col < live; col += 128) {
    int64_t word = p.packed[int64_t(first) * p.slots + col];
    unsigned mask = 1;
#pragma unroll
    for (int i = 1; i < Tile; ++i) {
      if (word == p.packed[int64_t(first + i) * p.slots + col]) {
        mask |= 1u << i;
      } else {
        int index = atomicAdd(&size, 1);
        if (index < MaxExtra) extra[index] = i * p.slots + col;
      }
    }
    words[col] = word;
    members[col] = mask;
  }
  int unequal_counts = __syncthreads_or(mismatch);
  bool shared = !unequal_counts && size <= MaxExtra;
  if (!tid) p.shared_tiles[blockIdx.x] = shared;
  if (!shared) return;
  if (size) {
    // Restore deterministic order after atomic append. Every source slot
    // has a distinct index, including repeated selections of one region.
    if (tid < size) {
      int index = extra[tid], rank = 0;
      for (int j = 0; j < size; ++j)
        rank += extra[j] < index;
      words[live + rank] = p.packed[int64_t(first) * p.slots + index];
      members[live + rank] = 1u << (index / p.slots);
    }
    __syncthreads();
    live += size;
  }

  // At TP16 each half warp handles its own pair of four-head queries.
  // Lane groups keep their own membership masks and softmax reductions.
  int row = first + warp * (16 / Heads) + (Heads == 4 ? 2 * (lane / 16) : 0);
  Operand q[12];
  Acc acc[12]{};
  float maximum[2] = {-INFINITY, -INFINITY}, denom[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < 12; ++k) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int qr = row + (TwoRows ? i / 2 : 0);
      int h = (lane / 4) % Heads + (TwoRows ? 0 : 8 * (i / 2));
      q[k].x[i] = load_pair(p.q + int64_t(qr) * p.qs + h * 192 + 16 * k + 2 * (lane % 4) + 8 * (i % 2));
    }
  }
  __shared__ __align__(128) Bf stage[2][2][16 * 192];
  uint64_t limits[2][2];
  auto load = [&](int base, int st) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int64_t entry = base + r < live ? words[base + r] : -1;
      unsigned member = base + r < live ? members[base + r] : 0;
      int region = int(entry >> 32);
      int64_t start = uint32_t(entry);
      bool valid = unsigned(region) < unsigned(p.regions);
      uint64_t mask = 0;
#pragma unroll
      for (int j = 0; j < (TwoRows ? 2 : 1); ++j) {
        int64_t pos = p.lengths[row + j];
        bool visible = valid && (member & (1u << (row + j - first))) && start <= pos;
        int count = visible ? int(min(int64_t(8), pos - start + 1)) : 0;
        mask |= uint64_t(count) << (4 * j);
      }
      limits[st][r] = mask;
      if ((warp & 1) == r) {
        int64_t off = valid ? int64_t(region) * 8 * 192 : 0;
        int tokens = valid && start <= last ? int(min(int64_t(8), last - start + 1)) : 0;
        copy_region(stage[st][warp / 2], (warp < 2 ? p.k : p.v) + off, 192, r, lane, tokens);
      }
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };
  if (live) load(0, 0);
  for (int base = 0; base < live; base += 2) {
    int st = (base / 2) & 1;
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (base + 2 < live) load(base + 2, st ^ 1);
    Acc score[1]{};
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      Operand f;
      load_fragment<false>(f, stage[st][0], k);
      mma(score[0], q[k], f);
    }
    Operand weights[1];
    update_softmax<TwoRows>(score, weights, acc, limits[st], 0, lane, p.scale, maximum, denom);
#pragma unroll
    for (int k = 0; k < 12; ++k) {
      Operand f;
      load_fragment<true>(f, stage[st][1], k);
      mma(acc[k], weights[0], f);
    }
  }
  write_result<TwoRows>(p, row, 0, lane, acc, maximum, denom, first + Tile);
}

template <int S, int N = 3>
__global__ void merge_fragments(Args p) {
  int row = blockIdx.x, half = blockIdx.y;
  int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, group = lane >> 2;
  // For four heads, adjacent half warps merge adjacent fragment bands.
  int k0 = (p.heads == 4 ? 2 * warp + lane / 16 : warp) * N;
  if (k0 >= 12) return;
  int h = half * 8 + (p.heads == 4 ? group % 4 : group);
  constexpr int parts = S;
  int slot = lane & 3;
  constexpr int Bands = (S + 3) / 4;
  float2 stats[Bands];
  float factor[Bands];
  float m = -INFINITY, den = 0;
#pragma unroll
  for (int b = 0; b < Bands; ++b) {
    int i = b * 4 + slot;
    stats[b] = make_float2(-INFINITY, 0);
    if (i < parts) {
      auto ix = (int64_t(row) * S + i) * p.heads + h;
      stats[b] = reinterpret_cast<const float2*>(p.stats)[ix];
      if (stats[b].y > 0) m = fmaxf(m, stats[b].x);
    }
  }
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
  m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
#pragma unroll
  for (int b = 0; b < Bands; ++b) {
    auto st = stats[b];
    factor[b] = st.y > 0 ? (m == st.x ? 1.f : __exp2f(st.x - m)) : 0.f;
    den += factor[b] * st.y;
  }
  den += __shfl_xor_sync(~0u, den, 1);
  den += __shfl_xor_sync(~0u, den, 2);
  float inv = den > 0 ? 1.f / den : 0.f;
  if (!slot && !k0) p.lse[row * p.heads + h] = den > 0 ? (m + log2f(den)) * 0.69314718056f : -INFINITY;
  float gate = 1.f;
  if (p.gate) {
    float x = __bfloat162float(p.gate[row * p.heads + h]);
    gate = __bfloat162float(__float2bfloat16_rn(1.f / (1.f + __expf(-x))));
  }
  float4 ans[N]{};
#pragma unroll
  for (int sp = 0; sp < S; ++sp) {
    float w = __shfl_sync(~0u, factor[sp / 4], (lane & ~3) + sp % 4);
#pragma unroll
    for (int j = 0; j < N; ++j) {
      int k = k0 + j;
      int64_t off = (int64_t(row) * S + sp) * p.heads * 48 + ((k * p.heads + h) * 4 + slot);
      float4 v = reinterpret_cast<const float4*>(p.partial)[off];
      ans[j].x = fmaf(w, v.x, ans[j].x);
      ans[j].y = fmaf(w, v.y, ans[j].y);
      ans[j].z = fmaf(w, v.z, ans[j].z);
      ans[j].w = fmaf(w, v.w, ans[j].w);
    }
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    float v[4] = {ans[j].x, ans[j].y, ans[j].z, ans[j].w};
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      Bf value = __float2bfloat16_rn(v[l] * inv);
      p.out[int64_t(row) * p.os + h * p.oh + 16 * (k0 + j) + slot + 4 * l] =
          p.gate ? __float2bfloat16_rn(__bfloat162float(value) * gate) : value;
    }
  }
}

using tvm::ffi::TensorView;

inline void
run(TensorView q,
    TensorView k,
    TensorView v,
    TensorView packed,
    TensorView counts,
    TensorView lengths,
    TensorView valid,
    TensorView partial,
    TensorView stats,
    TensorView out,
    TensorView lse,
    TensorView gate,
    bool gated,
    double scale,
    bool prefill) {
  using namespace host;
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  auto rows = SymbolicSize{"rows"}, heads = SymbolicSize{"heads"}, tokens = SymbolicSize{"tokens"};
  auto slots = SymbolicSize{"slots"}, splits = SymbolicSize{"splits"};
  TensorMatcher({rows, heads, 192}).with_dtype<Bf>().with_device(device).ensure_alignment(16).verify(q).verify(out);
  TensorMatcher({tokens, 1, 192}).with_dtype<Bf>().with_device(device).ensure_alignment(16).verify(k).verify(v);
  TensorMatcher({rows, slots}).with_dtype<int64_t>().with_device(device).verify(packed);
  TensorMatcher({rows}).with_dtype<int32_t>().with_device(device).verify(counts).verify(lengths);
  if (prefill) {
    TensorMatcher({rows, slots}).with_dtype<int32_t>().with_device(device).verify(valid);
    CHECK_HOST(!gated);
  } else {
    TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(valid);
  }
  TensorMatcher({rows, heads}).with_dtype<float>().with_device(device).verify(lse);
  if (gated) TensorMatcher({rows, heads}).with_dtype<Bf>().with_device(device).verify(gate);
  TensorMatcher({-1, splits, heads, 192}).with_dtype<float>().with_device(device).ensure_alignment(16).verify(partial);
  const auto n = rows.unwrap(), h = heads.unwrap(), t = tokens.unwrap(), s = splits.unwrap();
  CHECK_HOST(std::isfinite(scale) && scale > 0);
  CHECK_HOST(n > 0 && n <= INT32_MAX / 32 && (h == 4 || h == 8 || h == 16));
  CHECK_HOST(t > 0 && t % 8 == 0 && t / 8 <= INT32_MAX && slots.unwrap() > 0 && slots.unwrap() <= 513);
  CHECK_HOST(s > 0 && s <= 32 && !(s & (s - 1)) && partial.size(0) == (s > 1 ? n : 0));
  TensorMatcher({s > 1 ? n : 0, splits, heads, 2}).with_dtype<float>().with_device(device).verify(stats);
  Args p{
      static_cast<const Bf*>(q.data_ptr()),
      static_cast<const Bf*>(k.data_ptr()),
      static_cast<const Bf*>(v.data_ptr()),
      gated ? static_cast<const Bf*>(gate.data_ptr()) : nullptr,
      static_cast<Bf*>(out.data_ptr()),
      static_cast<const int64_t*>(packed.data_ptr()),
      static_cast<const int32_t*>(counts.data_ptr()),
      static_cast<const int32_t*>(lengths.data_ptr()),
      static_cast<const int32_t*>(valid.data_ptr()),
      static_cast<float*>(partial.data_ptr()),
      static_cast<float*>(stats.data_ptr()),
      static_cast<float*>(lse.data_ptr()),
      int(n),
      int(h),
      int(slots.unwrap()),
      int(t / 8),
      int(s),
      h * 192,
      h * 192,
      float(scale),
      nullptr};
  auto target = device.unwrap();
  if (prefill) {
    if (s == 1 && n > 32) {
      p.shared_tiles = static_cast<int*>(valid.data_ptr());
      if (h == 4)
        LaunchKernel((n + 15) / 16, 128, target)(tiled_prefill<4>, p);
      else if (h == 8)
        LaunchKernel((n + 7) / 8, 128, target)(tiled_prefill<8>, p);
      else
        LaunchKernel((n + 3) / 4, 128, target)(tiled_prefill<16>, p);
    }
    LaunchKernel((n * s + 1) / 2, 64, target)(paged_attention<true>, p);
  } else {
    LaunchKernel((n * s + 1) / 2, 64, target)(paged_attention<false>, p);
  }
  if (s == 1) return;
  auto merge = LaunchKernel(dim3(n, (h + 7) / 8), h == 4 ? 64 : 128, target);
  switch (s) {
    case 2:
      merge(merge_fragments<2>, p);
      break;
    case 4:
      merge(merge_fragments<4>, p);
      break;
    case 8:
      merge(merge_fragments<8>, p);
      break;
    case 16:
      merge(merge_fragments<16>, p);
      break;
    case 32:
      merge(merge_fragments<32>, p);
      break;
  }
}
}  // namespace sglang::step5_810e

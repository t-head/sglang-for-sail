// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Adapted from vllm-sail PR 393 for separate, contiguous K and V planes.
// Included by sparse_decode_890p.cuh inside sglang::step5_decode.
constexpr int kStreamSplits = 7;

__global__ __launch_bounds__(128) void stream_attention(Decode p) {
#if __HGGC_ARCH__ >= 150
  constexpr int Heads = 16, Halves = 2, Warps = 4, TG = 2, NT = 1;
  const int warp = __builtin_ppu_to_uniform_b32(threadIdx.x / 32);
  const int work = blockIdx.x * Warps + warp;
  const int row = work % p.rows, split = work / p.rows;
  const int64_t pos = int64_t(p.lengths[row]) - 1;
  const int live = row < p.valid_rows[0] && pos >= 0 ? min(p.slots, p.counts[row]) : 0;
  const int tiles = (live + TG - 1) / TG;
  const int begin = (split * tiles / kStreamSplits) * TG;
  const int end = min(live, ((split + 1) * tiles / kStreamSplits) * TG);
  const int width = end - begin;
  const int lane = threadIdx.x & 31, t0 = lane & 3, lr = lane & 7, lu = lane >> 3;
  const int head = lane >> 2, a_col = 8 * (lu >> 1), b_col = 8 * (lu & 1);
  const int64_t* regions = p.packed + int64_t(row) * p.packed_stride;
  __shared__ __align__(128) __ppu_bfloat16 staged_kv[Warps][3][TG][3][8][64];
  MmaOperand qfrag[kHeadMmaTiles];
  MmaAccumulator output[kHeadMmaTiles];
  auto load_query = [&]<int Begin, int End>() {
#pragma unroll
    for (int d = Begin; d < End; ++d) {
      clear_fragment(qfrag[d]);
      clear_fragment(output[d]);
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const auto* src = p.q + (int64_t(row) * Heads + head + tau * 8) * kHeadDim;
        qfrag[d].x[tau] = *reinterpret_cast<const uint32_t*>(src + 16 * d + 2 * t0);
        qfrag[d].x[tau + 2] = *reinterpret_cast<const uint32_t*>(src + 16 * d + 2 * t0 + 8);
      }
    }
  };
  float maximum[Halves], denom[Halves];
#pragma unroll
  for (int tau = 0; tau < Halves; ++tau) {
    maximum[tau] = -FLT_MAX;
    denom[tau] = 0.f;
  }
  const float scale2 = p.scale * 1.4426950408889634f;
  uint32_t region = 0;
  int visible = 0;
  int tokens[2][TG], physical[2][TG];
  auto resolve = [&](int off, int st) {
    if ((off & 31) == 0) {
      const int index = begin + off + lane;
      const int64_t raw = off + lane < width ? regions[index] : -1;
      const int id = int(raw >> 32);
      const uint32_t start = uint32_t(raw);
      const bool valid = id >= 0 && id < p.physical_regions && start <= pos;
      region = valid ? id : 0;
      visible = valid ? min(int64_t(kRegionTokens), pos - start + 1) : 0;
    }
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      const int source = (off & 31) + r;
      tokens[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, visible, source));
      physical[st][r] = __builtin_ppu_to_uniform_b32(__shfl_sync(0xffffffffu, region, source));
    }
  };
  auto copy_plane = [&]<bool Value>(int st) {
#pragma unroll
    for (int r = 0; r < TG; r++) {
      int n = tokens[st][r], start = n ? 0 : kRegionTokens;
      const auto* src = (Value ? p.v : p.k) + int64_t(physical[st][r]) * kRegionTokens * kHeadDim;
      aiu_copy_group(&staged_kv[warp][Value ? 2 : st][r][0][0][0], src,
                     n + start, start, kRegionTokens);
    }
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  };
  load_query.template operator()<0, 1>();
  if (width > 0) {
    resolve(0, 0);
    copy_plane.template operator()<false>(0);
  }
  if (width > 0) copy_plane.template operator()<true>(0);
  load_query.template operator()<1, 6>();
  if (width > TG) {
    resolve(TG, 1);
    copy_plane.template operator()<false>(1);
  }
  load_query.template operator()<6, 12>();
  for (int base = 0; base < width; base += TG) {
    int counts[TG];
    bool full = true;
    const int stage = (base / TG) & 1;
    const bool next = base + TG < width;
    // K for the following tile may already be in flight behind this tile's V.
    if (next)
      asm volatile("ppu.cp.async.wait_group 2;" ::: "memory");
    else
      asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    __syncwarp();
#pragma unroll
    for (int r = 0; r < TG; ++r) {
      counts[r] = tokens[stage][r];
      full &= counts[r] == kRegionTokens;
    }
    MmaAccumulator scores[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) clear_fragment(scores[t]);
#pragma unroll
    for (int d = 0; d < kHeadMmaTiles; ++d) {
      const int chunk = (((d % 4) * 16 + b_col) >> 3) ^ lr;
      MmaOperand key[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t)
        ldm_x4(key[t], &staged_kv[warp][stage][2 * t + (lu >> 1)][d / 4][lr][chunk * 8]);
#pragma unroll
      for (int t = 0; t < NT; ++t) mma_bf16(scores[t], qfrag[d], key[t], scores[t]);
    }
    __syncwarp();
    float peak[Halves];
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) peak[tau] = -INFINITY;
    if (full) {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    } else {
#pragma unroll
      for (int t = 0; t < NT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          const bool valid = 2 * t0 + (i & 1) < counts[2 * t + (i >> 2)];
          scores[t].x[i] = valid ? scores[t].x[i] : -INFINITY;
          peak[tau] = fmaxf(peak[tau], scores[t].x[i]);
        }
      }
    }
    bool increase = false;
#pragma unroll
    for (int tau = 0; tau < Halves; ++tau) increase |= peak[tau] * scale2 > maximum[tau];
    if (__any_sync(0xffffffffu, increase)) {
      float rescale[Halves];
#pragma unroll
      for (int tau = 0; tau < Halves; ++tau) {
        const float local = head_max(peak[tau]) * scale2;
        const float bound = maximum[tau] == -FLT_MAX ? local : ceilf(local * 0.125f) * 8.f;
        const float next = local > maximum[tau] ? bound : maximum[tau];
        rescale[tau] = __exp2f(maximum[tau] - next);
        denom[tau] *= rescale[tau];
        maximum[tau] = next;
      }
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int tau = (i >> 1) & 1;
          output[d].x[i] *= rescale[tau];
        }
      }
    }
    MmaOperand prob[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int tau = (i >> 1) & 1;
        const float a = __exp2f(fmaf(scores[t].x[i], scale2, -maximum[tau]));
        const float b = __exp2f(fmaf(scores[t].x[i + 1], scale2, -maximum[tau]));
        denom[tau] += a + b;
        *reinterpret_cast<__ppu_bfloat162*>(&prob[t].x[i / 2]) = __floats2bfloat162_rn(a, b);
      }
    }
    if (next)
      asm volatile("ppu.cp.async.wait_group 1;" ::: "memory");
    else
      asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncwarp();
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int d = 0; d < kHeadMmaTiles; ++d) {
        MmaOperand value;
        const int chunk = (((d % 4) * 16 + a_col) >> 3) ^ lr;
        ldm_x4_trans(value, &staged_kv[warp][2][2 * t + (lu & 1)][d / 4][lr][chunk * 8]);
        mma_bf16(output[d], prob[t], value, output[d]);
      }
    }
    __syncwarp();
    if (next) copy_plane.template operator()<true>(stage ^ 1);
    if (base + 2 * TG < width) {
      resolve(base + 2 * TG, stage);
      copy_plane.template operator()<false>(stage);
    }
  }
  // Normalize each fragment and keep its log2 LSE in the existing split scratch.
  const int row_split = row * kStreamSplits + split;
  float inv[Halves];
#pragma unroll
  for (int part = 0; part < Halves; ++part) {
    const float norm = head_sum(denom[part]);
    inv[part] = norm > 0.f ? 1.f / norm : 0.f;
    if (t0 == 0)
      p.partial_lse[row_split * Heads + 8 * part + head] =
          norm > 0.f ? maximum[part] + __log2f(norm) : -INFINITY;
  }
#pragma unroll
  for (int d = 0; d < kHeadMmaTiles; ++d) {
    const int tile = (row * kHeadMmaTiles + d) * kStreamSplits + split;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float* v = &output[d].x[half * 4];
      reinterpret_cast<float4*>(p.partial)[(tile * 2 + half) * 32 + lane] =
          make_float4(v[0] * inv[0], v[1] * inv[0], v[2] * inv[1], v[3] * inv[1]);
    }
  }
#endif
}

__global__ void merge_attention_fragments(Decode p) {
#if __HGGC_ARCH__ >= 150
  constexpr int kHeads = 16;
  constexpr int kGroup = 8;  // Seven split lanes and one padding lane.
  constexpr int kTiles = kHeadMmaTiles / kMergeWarps;
  static_assert(kStreamSplits == kGroup - 1 && kHeads * kGroup == kMergeWarps * 32);
  const int row = blockIdx.x / kTiles;
  const int d = (blockIdx.x % kTiles) * kMergeWarps + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  const int split = threadIdx.x % kGroup;
  const int split_head = threadIdx.x / kGroup;
  __shared__ float weights[kStreamSplits][kHeads];
  float lse = -INFINITY;
  if (split < kStreamSplits) {
    const int index = (row * kStreamSplits + split) * kHeads + split_head;
    lse = p.partial_lse[index];
  }
  float peak = lse;
#pragma unroll
  for (int offset = 1; offset < kGroup; offset *= 2)
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, offset, kGroup));
  const float weight = peak > -INFINITY ? __exp2f(lse - peak) : 0.f;
  float norm = weight;
#pragma unroll
  for (int offset = 1; offset < kGroup; offset *= 2)
    norm += __shfl_xor_sync(0xffffffffu, norm, offset, kGroup);
  if (split < kStreamSplits) weights[split][split_head] = norm > 0.f ? weight / norm : 0.f;
  if (split == 0 && blockIdx.x % kTiles == 0)
    p.lse[row * kHeads + split_head] =
        norm > 0.f ? (peak + __log2f(norm)) * 0.6931471805599453f : -INFINITY;
  __syncthreads();

  const int head = lane / 4;
  const auto* partial = reinterpret_cast<const float4*>(p.partial);
  float4 values[kStreamSplits][2], result[2] = {};
#pragma unroll
  for (int s = 0; s < kStreamSplits; ++s) {
    const int tile = (row * kHeadMmaTiles + d) * kStreamSplits + s;
#pragma unroll
    for (int half = 0; half < 2; ++half) values[s][half] = partial[(tile * 2 + half) * 32 + lane];
  }
  auto combine = [&]<bool SkipZero>() {
    result[0] = result[1] = {};
#pragma unroll
    for (int s = 0; s < kStreamSplits; ++s) {
      const float w0 = weights[s][head], w1 = weights[s][8 + head];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const float4 v = values[s][half];
        float4& r = result[half];
        if (!SkipZero || w0 != 0.f) {
          r.x = fmaf(w0, v.x, r.x);
          r.y = fmaf(w0, v.y, r.y);
        }
        if (!SkipZero || w1 != 0.f) {
          r.z = fmaf(w1, v.z, r.z);
          r.w = fmaf(w1, v.w, r.w);
        }
      }
    }
  };
  combine.template operator()<false>();
  // Recheck nonfinite results so a zero-weight split cannot propagate NaN.
  const float4 a = result[0], b = result[1];
  if (!isfinite((a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w)))
    combine.template operator()<true>();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int dim = d * 16 + half * 8 + 2 * (lane & 3);
    auto* dst = p.out + (int64_t(row) * kHeads + head) * kHeadDim + dim;
    const float4 r = result[half];
    *reinterpret_cast<__ppu_bfloat162*>(dst) = __floats2bfloat162_rn(r.x, r.y);
    *reinterpret_cast<__ppu_bfloat162*>(dst + 8 * kHeadDim) = __floats2bfloat162_rn(r.z, r.w);
  }
#endif
}

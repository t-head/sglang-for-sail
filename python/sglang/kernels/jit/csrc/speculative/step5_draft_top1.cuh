// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <stdint.h>

namespace sglang::step5_draft {
namespace {
constexpr int kVocab = 128815, kTiles = 32;
static_assert((kVocab + 4095) / 4096 == kTiles);
struct Tile {
  float m;
  int indices, invalid;
  float pad;
};
__device__ float warp_max(float v) {
  for (int d = 16; d; d /= 2)
    v = fmaxf(v, __shfl_down_sync(~0u, v, d));
  return v;
}
__device__ int warp_min(int v) {
  for (int d = 16; d; d /= 2)
    v = min(v, __shfl_down_sync(~0u, v, d));
  return v;
}
__device__ float warp_sum(float v) {
  for (int d = 16; d; d /= 2)
    v += __shfl_down_sync(~0u, v, d);
  return v;
}
__global__ void find_tile_maxima(const float *logits, Tile *tiles) {
  int row = blockIdx.y, thread = threadIdx.x, j = blockIdx.x,
      b = j * 4096, end = min(kVocab, b + 4096);
  logits += row * kVocab;
  float m = -INFINITY;
  int id = INT_MAX, invalid = 0;
  for (int k = b + thread; k < end; k += blockDim.x) {
    float v = logits[k];
    invalid |= isnan(v) || v == INFINITY;
    if (v > m || (v == m && k < id)) {
      m = v;
      id = k;
    }
  }
  __shared__ float ms[8];
  __shared__ int ids[8], invalids[8];
  float a = __shfl_sync(~0u, warp_max(m), 0);
  int i = warp_min(m == a ? id : INT_MAX);
  int f = __any_sync(~0u, invalid);
  if (!(thread % 32)) {
    ms[thread / 32] = a;
    ids[thread / 32] = i;
    invalids[thread / 32] = f;
  }
  __syncthreads();
  if (thread < 32) {
    float v = thread < 8 ? ms[thread] : -INFINITY;
    float row_max = __shfl_sync(~0u, warp_max(v), 0);
    int index = warp_min(thread < 8 && v == row_max ? ids[thread] : INT_MAX);
    int invalid = __any_sync(~0u, thread < 8 && invalids[thread]);
    if (!thread)
      tiles[row * kTiles + j] = {row_max, index, invalid, 0};
  }
}
__global__ void sum_softmax_warps(const float *logits, const Tile *tiles,
                                  float *warp_sums) {
  int row = blockIdx.y, thread = threadIdx.x, lane = thread % 32,
      warp = blockIdx.x, logical_thread = warp * 32 + lane;
  float row_max = __shfl_sync(~0u, warp_max(tiles[row * kTiles + lane].m), 0);
  logits += row * kVocab;
  int shift = (uintptr_t(logits) % 16) / 4;
  // Match the scalar prefix, aligned float4 body and scalar tail of ATen's FP32
  // softmax.
  float v = 0;
  int prefix = shift ? 1024 - shift : 0;
  if (shift && logical_thread >= shift)
    v = expf(logits[logical_thread - shift] - row_max);
  int vector_elements = (kVocab - prefix) / 4096 * 4096;
  const float4 *ptr = (const float4 *)(logits + prefix);
  for (int j = logical_thread; j < vector_elements / 4; j += 1024) {
    float4 a = ptr[j];
    v += expf(a.x - row_max);
    v += expf(a.y - row_max);
    v += expf(a.z - row_max);
    v += expf(a.w - row_max);
  }
  for (int i = prefix + vector_elements + logical_thread; i < kVocab; i += 1024)
    v += expf(logits[i] - row_max);
  float s = warp_sum(v);
  if (lane == 0)
    warp_sums[row * kTiles + warp] = s;
}
__global__ void write_top1(const float *logits, const Tile *tiles,
                           const float *warp_sums, float *prob,
                           int64_t *indices, int64_t *tokens, const int *starts,
                           const int *lengths, const int64_t *selected) {
  int row = blockIdx.x, thread = threadIdx.x, lane = thread % 32;
  Tile tile = tiles[row * kTiles + lane];
  float row_max = __shfl_sync(~0u, warp_max(tile.m), 0);
  float denominator =
      __shfl_sync(~0u, warp_sum(warp_sums[row * kTiles + lane]), 0);
  bool invalid = __any_sync(~0u, tile.invalid) || row_max == -INFINITY;
  float p = 1.f / denominator;
  int i =
      __shfl_sync(~0u, warp_min(tile.m == row_max ? tile.indices : INT_MAX), 0);
  __shared__ int found;
  if (!thread)
    found = i;
  __syncthreads();
  // Only close FP32 logits can become tied after exp and normalization.
  // At magnitudes above 4, adjacent floats are already too far apart.
  if (!invalid && fabsf(row_max) < 4.1f) {
    for (int j = 0; j < kTiles; j++) {
      if (row_max - tiles[row * kTiles + j].m < 2.4e-7f) {
        int best = INT_MAX;
        for (int k = j * 4096 + thread; k < min(kVocab, (j + 1) * 4096);
             k += blockDim.x) {
          if (expf(logits[row * kVocab + k] - row_max) / denominator == p)
            best = min(k, best);
        }
        best = warp_min(best);
        if (lane == 0)
          atomicMin(&found, best);
      }
    }
  }
  __syncthreads();
  int result = invalid ? 0 : found;
  if (!thread) {
    indices[row] = result;
    prob[row] = invalid ? NAN : p;
  }
  if (tokens && thread < 32) {
    int s = starts[row], n = lengths[row];
    int64_t v = 0;
    if (thread + 1 < n)
      v = tokens[s + thread + 1];
    __syncwarp();
    if (thread + 1 < n)
      tokens[s + thread] = v;
    __syncwarp();
    if (!thread && n > 0)
      tokens[selected[row]] = result;
  }
}
} // namespace
/// Compute the greedy token and its FP32 probability. The optional rotation
/// uses the runner's fixed request windows.
void run(tvm::ffi::TensorView logits, tvm::ffi::TensorView scratch,
         tvm::ffi::TensorView sums, tvm::ffi::TensorView probs,
         tvm::ffi::TensorView ids, tvm::ffi::TensorView tokens,
         tvm::ffi::TensorView starts, tvm::ffi::TensorView lengths,
         tvm::ffi::TensorView selected, bool rotate) {
  using namespace host;
  auto rows = SymbolicSize{"rows"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({rows, kVocab})
      .with_dtype<float>()
      .with_device(device)
      .verify(logits);
  TensorMatcher({rows, kTiles, 4})
      .with_dtype<float>()
      .with_device(device)
      .verify(scratch);
  TensorMatcher({rows, kTiles})
      .with_dtype<float>()
      .with_device(device)
      .verify(sums);
  TensorMatcher({rows, 1}).with_dtype<float>().with_device(device).verify(
      probs);
  TensorMatcher({rows, 1}).with_dtype<int64_t>().with_device(device).verify(
      ids);
  CHECK_HOST(rows.unwrap() > 0 && rows.unwrap() <= 8);
  if (rotate) {
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device).verify(
        tokens);
    TensorMatcher({rows})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(starts)
        .verify(lengths);
    TensorMatcher({rows}).with_dtype<int64_t>().with_device(device).verify(
        selected);
  }
  auto stream = LaunchKernel::resolve_device(logits.device());
  auto grid = dim3(kTiles, rows.unwrap());
  auto scores = static_cast<const float *>(logits.data_ptr());
  auto tiles = static_cast<Tile *>(scratch.data_ptr());
  auto partial = static_cast<float *>(sums.data_ptr());
  find_tile_maxima<<<grid, 256, 0, stream>>>(scores, tiles);
  sum_softmax_warps<<<grid, 32, 0, stream>>>(scores, tiles, partial);
  write_top1<<<rows.unwrap(), 128, 0, stream>>>(
      scores, tiles, partial, static_cast<float *>(probs.data_ptr()),
      static_cast<int64_t *>(ids.data_ptr()),
      rotate ? static_cast<int64_t *>(tokens.data_ptr()) : nullptr,
      static_cast<const int *>(starts.data_ptr()),
      static_cast<const int *>(lengths.data_ptr()),
      static_cast<const int64_t *>(selected.data_ptr()));
  CHECK_HOST(cudaGetLastError() == cudaSuccess);
}
} // namespace sglang::step5_draft

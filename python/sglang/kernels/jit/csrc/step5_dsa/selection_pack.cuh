/*
MIT License

Copyright (c) 2022-2026 T-Head (Shanghai) Semiconductor Co., Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

Copyright (c) 2025 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#pragma once
#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <cub/block/block_radix_sort.cuh>

#include <cassert>
#include <cuda_runtime.h>

namespace sglang::step5_dsa {
namespace bounded_pack {
struct Args {
  const uint32_t* scores;
  const int* history;
  const void *pos, *req, *map;
  int *ids, *counts, *lengths;
  void* packed;
  uint64_t* partial;
  int64_t map_stride, plane_stride;
  int width, parts, segment, packed_width;
  bool pos64, req64, map64, planar;
};

__device__ inline int64_t read_int(const void* p, int64_t i, bool wide) {
  return wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int*>(p)[i];
}

template <uint32_t SHIFT, uint32_t MASK, uint32_t PAIR = 0>
__device__ __forceinline__ void transpose_stage(uint32_t (&values)[32]) {
  constexpr uint32_t low = (PAIR / SHIFT) * (2 * SHIFT) + PAIR % SHIFT;
  uint32_t t = ((values[low] >> SHIFT) ^ values[low + SHIFT]) & MASK;
  values[low] ^= t << SHIFT;
  values[low + SHIFT] ^= t;
  if constexpr (PAIR < 15) transpose_stage<SHIFT, MASK, PAIR + 1>(values);
}

__device__ __forceinline__ void transpose_radix_keys(uint32_t (&values)[32]) {
  transpose_stage<16, 0x0000ffffu>(values);
  transpose_stage<8, 0x00ff00ffu>(values);
  transpose_stage<4, 0x0f0f0f0fu>(values);
  transpose_stage<2, 0x33333333u>(values);
  transpose_stage<1, 0x55555555u>(values);
}

// Fixed two-bit radix selection. The 512th tie is resolved in the same
// thread-major, register-minor order used by bounded_topk_kernel.
template <int THREADS, int ITEMS, bool PARTIAL, bool MERGE>
__global__ __launch_bounds__(THREADS) void select_pack(Args a) {
  constexpr int WARPS = THREADS / 32;
  constexpr int CAP = THREADS * ITEMS;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int row = blockIdx.x, part = blockIdx.y;
  const int64_t row64 = row;
  int length = a.history[row];
  if (length < 0 || length > a.width) {
    assert(false && "invalid Step5 history length");
    return;
  }
  int start = PARTIAL ? part * a.segment : 0;
  int n = PARTIAL ? min(a.segment, length - start) : length;
  uint64_t* partial = nullptr;
  if constexpr (PARTIAL || MERGE) partial = a.partial + (row64 * a.parts + part) * 512;
  __shared__ uint2 sums[WARPS];
  __shared__ int ids[512];
  __shared__ uint32_t selected_words[PARTIAL || MERGE ? 1 : CAP / 32];
  using Sort = cub::BlockRadixSort<int, THREADS, 512 / THREADS>;
  __shared__ typename Sort::TempStorage temp;
  bool sequential = n <= 512;
  if constexpr (PARTIAL) {
    if (n <= 0) return;
  }
  if constexpr (MERGE) {
    if (length > 512 && length <= a.segment) {
      sequential = int(uint32_t(partial[0])) == -2;
      for (int j = tid; j < 512; j += THREADS)
        ids[j] = int(uint32_t(partial[j]));
    }
  }
  if constexpr (!PARTIAL) {
    if (sequential) {
      for (int i = tid; i < 512; i += THREADS)
        ids[i] = i;
    }
  }
  if (PARTIAL || (!sequential && (!MERGE || length > a.segment))) {
    constexpr uint64_t missing = uint32_t(-1);
    uint32_t keys[32]{}, candidates = 0;
    bool nan = false;
#pragma unroll
    for (int j = 0; j < ITEMS; ++j) {
      const int i = j * THREADS + tid;
      uint32_t bits = 0;
      bool valid;
      if constexpr (MERGE) {
        const uint64_t pair = (i / 512) * a.segment < length ? partial[i] : missing;
        bits = uint32_t(pair >> 32);
        valid = (i / 512) * a.segment < length && int(uint32_t(pair)) >= 0;
        nan |= (i / 512) * a.segment < length && int(uint32_t(pair)) == -2;
      } else {
        valid = i < n;
        if (valid) bits = a.scores[row64 * a.width + start + i];
      }
      nan |= valid && (bits & 0x7fffffff) > 0x7f800000u;
      if ((bits & 0x7fffffff) == 0) bits = 0;
      keys[j] = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
      candidates |= uint32_t(valid) << j;
    }
    if (__syncthreads_or(nan)) {
      for (int i = tid; i < 512; i += THREADS) {
        if constexpr (PARTIAL)
          partial[i] = uint32_t(-2);
        else
          ids[i] = i;
      }
      if constexpr (PARTIAL) return;
    } else if (PARTIAL && n <= 512) {
      for (int i = tid; i < 512; i += THREADS)
        partial[i] = i < n ? (uint64_t(a.scores[row64 * a.width + start + i]) << 32) | (start + i) : missing;
      return;
    } else {
      transpose_radix_keys(keys);
      uint32_t accepted = 0, remaining = 512;
#pragma unroll
      for (int bit = 30; bit >= 0; bit -= 2) {
        uint32_t hi = keys[bit + 1], lo = keys[bit];
        uint32_t three = candidates & hi & lo, two = candidates & hi & ~lo, one = candidates & ~hi & lo;
        uint32_t sum32 = __reduce_add_sync(0xffffffffu, __popc(three) | (__popc(two) << 16));
        uint32_t sum1 = __reduce_add_sync(0xffffffffu, __popc(one));
        if (!lane) sums[warp] = {sum32, sum1};
        __syncthreads();
        uint2 v = lane < WARPS ? sums[lane] : uint2{0, 0};
        sum32 = __reduce_add_sync(0xffffffffu, v.x);
        sum1 = __reduce_add_sync(0xffffffffu, v.y);
        __syncthreads();
        const uint32_t c3 = sum32 & 65535, c2 = sum32 >> 16;
        if (remaining <= c3)
          candidates = three;
        else if (remaining <= c3 + c2) {
          accepted |= three;
          candidates = two;
          remaining -= c3;
        } else if (remaining <= c3 + c2 + sum1) {
          accepted |= three | two;
          candidates = one;
          remaining -= c3 + c2;
        } else {
          accepted |= three | two | one;
          candidates &= ~hi & ~lo;
          remaining -= c3 + c2 + sum1;
        }
      }
      uint32_t count = (__popc(accepted) << 16) | __popc(candidates);
      uint32_t prefix = count;
#pragma unroll
      for (int i = 1; i < 32; i *= 2) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, prefix, i);
        if (lane >= i) prefix += prev;
      }
      if (lane == 31) sums[warp].x = prefix;
      __syncthreads();
      prefix = prefix - count + __reduce_add_sync(0xffffffffu, lane < warp ? sums[lane].x : 0u);
      int keep = min(int(__popc(candidates)), max(0, int(remaining) - int(prefix & 65535)));
      uint32_t mask = accepted;
      for (int j = 0; j < keep; ++j) {
        mask |= candidates & -candidates;
        candidates &= candidates - 1;
      }
      int dest = (prefix >> 16) + min(remaining, prefix & 65535);
      if constexpr (!PARTIAL && !MERGE) {
        // Re-emit selected columns in logical order. One warp owns
        // each consecutive group of 32 input columns.
#pragma unroll
        for (int j = 0; j < ITEMS; ++j) {
          uint32_t word = __ballot_sync(0xffffffffu, (mask >> j) & 1u);
          if (lane == 0) selected_words[j * WARPS + warp] = word;
        }
        __syncthreads();
        // ITEMS <= 32, so CAP/32 <= THREADS.
        const uint32_t word = tid < CAP / 32 ? selected_words[tid] : 0;
        uint32_t scan = __popc(word);
#pragma unroll
        for (int i = 1; i < 32; i *= 2) {
          uint32_t prev = __shfl_up_sync(0xffffffffu, scan, i);
          if (lane >= i) scan += prev;
        }
        if (lane == 31) sums[warp].x = scan;
        __syncthreads();
        int slot = scan - __popc(word) + __reduce_add_sync(0xffffffffu, lane < warp ? sums[lane].x : 0u);
        for (uint32_t w = word; w; w &= w - 1)
          ids[slot++] = tid * 32 + __ffs(w) - 1;
      } else {
        while (mask) {
          int i = (__ffs(mask) - 1) * THREADS + tid;
          mask &= mask - 1;
          if constexpr (PARTIAL)
            partial[dest++] = (uint64_t(a.scores[row64 * a.width + start + i]) << 32) | (start + i);
          else
            ids[dest++] = int(uint32_t(partial[i]));
        }
      }
    }
  }
  if constexpr (!PARTIAL) {
    __syncthreads();
    if (MERGE && !sequential) {
      int values[512 / THREADS];
#pragma unroll
      for (int j = 0; j < 512 / THREADS; ++j)
        values[j] = ids[tid * (512 / THREADS) + j];
      Sort(temp).Sort(values);
#pragma unroll
      for (int j = 0; j < 512 / THREADS; ++j)
        ids[tid * (512 / THREADS) + j] = values[j];
      __syncthreads();
    }
    const int pos = read_int(a.pos, row, a.pos64);
    const int64_t req = read_int(a.req, row, a.req64);
    const int current = pos / 8, count = min(current, 512);
    if (!tid) {
      a.counts[row] = req > 0 ? count + 1 : 0;
      if (a.packed_width) a.lengths[row] = req > 0 ? pos + 1 : 0;
    }
    for (int i = tid; i < max(513, a.packed_width); i += THREADS) {
      const int id = req <= 0 || i > count ? -1 : i == count ? current : ids[i];
      if (i < 513) a.ids[row64 * 513 + i] = id;
      if (i < a.packed_width) {
        int logical = id >= 0 ? id * 8 : -1;
        int64_t phys = id >= 0 ? read_int(a.map, req * a.map_stride + logical, a.map64) / 8 : -1;
        int64_t slot = row64 * a.packed_width + i;
        if (a.planar) {
          static_cast<int*>(a.packed)[slot] = phys;
          static_cast<int*>(a.packed)[a.plane_stride + slot] = logical;
        } else
          static_cast<int64_t*>(a.packed)[slot] = id >= 0 ? (uint64_t(phys) << 32) | uint32_t(logical) : -1;
      }
    }
  }
}
}  // namespace bounded_pack

using tvm::ffi::TensorView;
void select_and_pack(
    TensorView scores,
    TensorView history,
    TensorView pos,
    TensorView req,
    TensorView ids,
    TensorView counts,
    TensorView mapping,
    TensorView packed,
    TensorView lengths,
    TensorView scratch,
    int64_t parts,
    int64_t segment,
    int64_t width_out) {
  using namespace bounded_pack;
  using namespace host;
  auto r = SymbolicSize{"rows"}, w = SymbolicSize{"width"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({r, w}).with_dtype<float>().with_device(device).verify(scores);
  TensorMatcher({r}).with_dtype<int32_t>().with_device(device).verify(history).verify(counts);
  TensorMatcher({r}).with_dtype<int32_t, int64_t>().with_device(device).verify(pos);
  TensorMatcher({r}).with_dtype<int32_t, int64_t>().with_device(device).verify(req);
  TensorMatcher({r, 513}).with_dtype<int32_t>().with_device(device).verify(ids);
  CHECK_HOST(parts == 1 || parts == 2 || parts == 4 || parts == 8 || parts == 16);
  CHECK_HOST(r.unwrap() > 0 && r.unwrap() <= INT32_MAX && w.unwrap() > 512 && w.unwrap() <= 131072);
  if (parts > 1) {
    TensorMatcher({r, parts, 512}).with_dtype<int64_t>().with_device(device).verify(scratch);
    CHECK_HOST(segment > 0 && segment <= 16384 && segment * parts >= w.unwrap());
  } else {
    CHECK_HOST(w.unwrap() == 1024 || w.unwrap() == 2048 || w.unwrap() == 4096);
  }
  if (width_out) {
    CHECK_HOST(width_out == 513 || width_out == 514 || width_out == 516);
    auto slots = SymbolicSize{"slots"}, context = SymbolicSize{"context"};
    TensorMatcher({slots, context})
        .with_dtype<int32_t, int64_t>()
        .with_device(device)
        .with_strides({-1, 1})
        .verify(mapping);
    TensorMatcher({r}).with_dtype<int32_t>().with_device(device).verify(lengths);
    if (packed.ndim() == 3) {
      CHECK_HOST(width_out == 513 && packed.stride(0) >= r.unwrap() * 513);
      TensorMatcher({2, r, 513}).with_dtype<int32_t>().with_device(device).with_strides({-1, 513, 1}).verify(packed);
    } else {
      TensorMatcher({r, width_out}).with_dtype<int64_t>().with_device(device).verify(packed);
    }
  }
  auto stream = host::LaunchKernel::resolve_device(scores.device());
  int rows = scores.size(0), width = scores.size(1);
  bool planar = width_out && packed.ndim() == 3;
  Args a{
      static_cast<const uint32_t*>(scores.data_ptr()),
      static_cast<const int*>(history.data_ptr()),
      pos.data_ptr(),
      req.data_ptr(),
      mapping.data_ptr(),
      static_cast<int*>(ids.data_ptr()),
      static_cast<int*>(counts.data_ptr()),
      static_cast<int*>(lengths.data_ptr()),
      packed.data_ptr(),
      static_cast<uint64_t*>(scratch.data_ptr()),
      width_out ? mapping.stride(0) : 0,
      planar ? packed.stride(0) : 0,
      width,
      int(parts),
      int(segment),
      int(width_out),
      pos.dtype().bits == 64,
      req.dtype().bits == 64,
      mapping.dtype().bits == 64,
      planar};
  if (parts > 1) {
    dim3 grid(rows, parts);
    if (segment <= 4096)
      select_pack<256, 16, true, false><<<grid, 256, 0, stream>>>(a);
    else if (segment <= 8192)
      select_pack<256, 32, true, false><<<grid, 256, 0, stream>>>(a);
    else
      select_pack<512, 32, true, false><<<grid, 512, 0, stream>>>(a);
    grid = dim3(rows, 1);
    if (parts == 2)
      select_pack<64, 16, false, true><<<grid, 64, 0, stream>>>(a);
    else if (parts == 4)
      select_pack<128, 16, false, true><<<grid, 128, 0, stream>>>(a);
    else if (parts == 8)
      select_pack<256, 16, false, true><<<grid, 256, 0, stream>>>(a);
    else
      select_pack<256, 32, false, true><<<grid, 256, 0, stream>>>(a);
  } else {
    dim3 grid(rows, 1);
    if (width == 1024)
      select_pack<64, 16, false, false><<<grid, 64, 0, stream>>>(a);
    else if (width == 2048)
      select_pack<128, 16, false, false><<<grid, 128, 0, stream>>>(a);
    else
      select_pack<256, 16, false, false><<<grid, 256, 0, stream>>>(a);
  }
  CHECK_CUDA(cudaGetLastError()) << "Step5 fused region selection failed";
}
}  // namespace sglang::step5_dsa

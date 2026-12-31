/*
 * Copyright (c) 2026 by SGLang team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace sglang {
namespace {

__global__ void ppu_tree_speculative_sampling_target_only_kernel(
    int32_t* __restrict__ predicts,
    int32_t* __restrict__ accept_index,
    int32_t* __restrict__ accept_token_num,
    const int64_t* __restrict__ candidates,
    const int64_t* __restrict__ retrive_index,
    const int64_t* __restrict__ retrive_next_token,
    const int64_t* __restrict__ retrive_next_sibling,
    const float* __restrict__ uniform_samples,
    const float* __restrict__ uniform_samples_for_final_sampling,
    const float* __restrict__ target_probs,
    float* __restrict__ draft_probs,
    uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens,
    uint32_t d,
    float threshold_single,
    float threshold_acc) {
  constexpr uint32_t kBlockThreads = 1024;
  constexpr uint32_t kVec = 4;
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane = tx & 31u;
  const uint32_t warp_id = tx >> 5;

  __shared__ uint64_t s_cur_prob_offset;
  __shared__ int64_t s_last_accepted_retrive_idx;
  __shared__ uint32_t s_num_accepted_tokens;
  __shared__ float s_warp[32];
  __shared__ float s_total_sum;
  __shared__ int32_t s_sampled_id;
  __shared__ int32_t s_last_valid_id;

  // Step 1: Exact sequential draft tree verification (matches TreeSpeculativeSamplingTargetOnly)
  if (tx == 0) {
    float prob_acc = 0.0f;
    uint64_t cur_prob_offset = static_cast<uint64_t>(bx) * num_draft_tokens * d;
    float coin = uniform_samples[static_cast<uint64_t>(bx) * num_draft_tokens];
    int64_t last_accepted_retrive_idx = retrive_index[static_cast<uint64_t>(bx) * num_draft_tokens];
    accept_index[static_cast<uint64_t>(bx) * num_speculative_tokens] = static_cast<int32_t>(last_accepted_retrive_idx);
    uint32_t num_accepted_tokens = 0;
    int64_t cur_index = 0;

    for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
      cur_index = retrive_next_token[static_cast<uint64_t>(bx) * num_draft_tokens + cur_index];
      while (cur_index != -1) {
        int64_t draft_index = retrive_index[static_cast<uint64_t>(bx) * num_draft_tokens + cur_index];
        int64_t draft_token_id = candidates[static_cast<uint64_t>(bx) * num_draft_tokens + cur_index];
        float target_prob_single = target_probs[cur_prob_offset + static_cast<uint64_t>(draft_token_id)];
        prob_acc += target_prob_single;

        const bool has_target_mass = target_prob_single > 0.0f;
        if (has_target_mass && (coin < prob_acc / threshold_acc || target_prob_single >= threshold_single)) {
          prob_acc = 0.0f;
          cur_prob_offset = (static_cast<uint64_t>(bx) * num_draft_tokens + static_cast<uint64_t>(cur_index)) * d;
          coin = uniform_samples[static_cast<uint64_t>(bx) * num_draft_tokens + cur_index];
          predicts[last_accepted_retrive_idx] = static_cast<int32_t>(draft_token_id);
          ++num_accepted_tokens;
          accept_index[static_cast<uint64_t>(bx) * num_speculative_tokens + num_accepted_tokens] =
              static_cast<int32_t>(draft_index);
          last_accepted_retrive_idx = draft_index;
          break;
        } else {
          draft_probs[cur_prob_offset + static_cast<uint64_t>(draft_token_id)] = target_prob_single;
          cur_index = retrive_next_sibling[static_cast<uint64_t>(bx) * num_draft_tokens + cur_index];
        }
      }
      if (cur_index == -1) break;
    }
    accept_token_num[bx] = static_cast<int32_t>(num_accepted_tokens);
    s_cur_prob_offset = cur_prob_offset;
    s_last_accepted_retrive_idx = last_accepted_retrive_idx;
    s_num_accepted_tokens = num_accepted_tokens;
    s_sampled_id = static_cast<int32_t>(d);
    s_last_valid_id = -1;
  }
  __syncthreads();

  const float* q_row = target_probs + s_cur_prob_offset;
  const float* p_row = draft_probs + s_cur_prob_offset;
  const bool use_draft = (s_num_accepted_tokens != num_speculative_tokens - 1);
  const bool vec_aligned =
      (((reinterpret_cast<uintptr_t>(q_row) & 15u) == 0u) &&
       (!use_draft || ((reinterpret_cast<uintptr_t>(p_row) & 15u) == 0u)));

  // Step 2: Pass 1 - sum_relu_q_minus_p
  float local_sum = 0.0f;
  const uint32_t stride = kBlockThreads * kVec;
  for (uint32_t chunk_base = 0; chunk_base < d; chunk_base += stride) {
    uint32_t idx0 = chunk_base + tx * kVec;
    if (vec_aligned && idx0 + 4u <= d) {
      float4 qv = *reinterpret_cast<const float4*>(q_row + idx0);
      float4 pv = use_draft ? *reinterpret_cast<const float4*>(p_row + idx0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      local_sum +=
          fmaxf(qv.x - pv.x, 0.0f) + fmaxf(qv.y - pv.y, 0.0f) + fmaxf(qv.z - pv.z, 0.0f) + fmaxf(qv.w - pv.w, 0.0f);
    } else {
#pragma unroll
      for (uint32_t k = 0; k < kVec; ++k) {
        uint32_t idx = idx0 + k;
        if (idx < d) {
          float qv = q_row[idx];
          float pv = use_draft ? p_row[idx] : 0.0f;
          local_sum += fmaxf(qv - pv, 0.0f);
        }
      }
    }
  }

  // Block sum reduction (1024 threads = 32 warps)
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
  }
  if (lane == 0) s_warp[warp_id] = local_sum;
  __syncthreads();
  if (warp_id == 0) {
    float v = s_warp[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xffffffffu, v, off);
    }
    if (lane == 0) s_total_sum = v;
  }
  __syncthreads();

  const float u = uniform_samples_for_final_sampling[bx] * s_total_sum;

  // Step 3: Pass 2 - Deterministic prefix-sum sampling from relu(q - p)
  float aggregate = 0.0f;
  int32_t local_last_valid = -1;
  for (uint32_t chunk_base = 0; chunk_base < d; chunk_base += stride) {
    uint32_t idx0 = chunk_base + tx * kVec;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (vec_aligned && idx0 + 4u <= d) {
      float4 qv = *reinterpret_cast<const float4*>(q_row + idx0);
      float4 pv = use_draft ? *reinterpret_cast<const float4*>(p_row + idx0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      v[0] = fmaxf(qv.x - pv.x, 0.0f);
      v[1] = fmaxf(qv.y - pv.y, 0.0f);
      v[2] = fmaxf(qv.z - pv.z, 0.0f);
      v[3] = fmaxf(qv.w - pv.w, 0.0f);
    } else {
#pragma unroll
      for (uint32_t k = 0; k < kVec; ++k) {
        uint32_t idx = idx0 + k;
        if (idx < d) {
          float qv = q_row[idx];
          float pv = use_draft ? p_row[idx] : 0.0f;
          v[k] = fmaxf(qv - pv, 0.0f);
        }
      }
    }
    const float tsum = v[0] + v[1] + v[2] + v[3];

    // Warp-level inclusive scan
    float wscan = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      float prev = __shfl_up_sync(0xffffffffu, wscan, off);
      if (lane >= static_cast<uint32_t>(off)) wscan += prev;
    }
    if (lane == 31) s_warp[warp_id] = wscan;
    __syncthreads();
    if (warp_id == 0) {
      float wt = s_warp[lane];
#pragma unroll
      for (int off = 1; off < 32; off <<= 1) {
        float prev = __shfl_up_sync(0xffffffffu, wt, off);
        if (lane >= static_cast<uint32_t>(off)) wt += prev;
      }
      s_warp[lane] = wt;
    }
    __syncthreads();

    const float warp_prefix = (warp_id > 0) ? s_warp[warp_id - 1] : 0.0f;
    const float chunk_total = s_warp[31];
    float running = aggregate + warp_prefix + (wscan - tsum);

#pragma unroll
    for (uint32_t k = 0; k < kVec; ++k) {
      uint32_t idx = idx0 + k;
      if (idx < d && v[k] > 0.0f) {
        local_last_valid = static_cast<int32_t>(idx);
        running += v[k];
        if (running > u) {
          atomicMin(&s_sampled_id, static_cast<int32_t>(idx));
        }
      }
    }
    aggregate += chunk_total;
    __syncthreads();
    if (s_sampled_id < static_cast<int32_t>(d)) {
      break;
    }
  }

  if (s_sampled_id == static_cast<int32_t>(d)) {
    if (local_last_valid >= 0) {
      atomicMax(&s_last_valid_id, local_last_valid);
    }
    __syncthreads();
  }

  if (tx == 0) {
    int32_t sid = s_sampled_id;
    if (sid == static_cast<int32_t>(d)) {
      sid = (s_last_valid_id == -1) ? static_cast<int32_t>(d - 1u) : s_last_valid_id;
    }
    predicts[s_last_accepted_retrive_idx] = sid;
  }
}

struct PpuSpecSampling {
  static void tree_speculative_sampling_target_only(
      tvm::ffi::TensorView predicts,
      tvm::ffi::TensorView accept_index,
      tvm::ffi::TensorView accept_token_num,
      tvm::ffi::TensorView candidates,
      tvm::ffi::TensorView retrive_index,
      tvm::ffi::TensorView retrive_next_token,
      tvm::ffi::TensorView retrive_next_sibling,
      tvm::ffi::TensorView uniform_samples,
      tvm::ffi::TensorView uniform_samples_for_final_sampling,
      tvm::ffi::TensorView target_probs,
      tvm::ffi::TensorView draft_probs,
      double threshold_single,
      double threshold_acc) {
    using namespace host;
    SymbolicSize batch_size{"batch_size"}, draft_tokens{"draft_tokens"}, spec_tokens{"spec_tokens"},
        vocab_size{"vocab_size"};
    SymbolicDevice device;
    TensorMatcher({batch_size, draft_tokens})
        .with_dtype<int64_t>()
        .with_device<kDLCUDA>(device)
        .verify(candidates)
        .verify(retrive_index)
        .verify(retrive_next_token)
        .verify(retrive_next_sibling);
    TensorMatcher({batch_size, spec_tokens}).with_dtype<int32_t>().with_device(device).verify(accept_index);
    TensorMatcher({batch_size}).with_dtype<int32_t>().with_device(device).verify(accept_token_num);
    TensorMatcher({batch_size.unwrap() * draft_tokens.unwrap()})
        .with_dtype<int32_t>()
        .with_device(device)
        .verify(predicts);
    TensorMatcher({batch_size, draft_tokens}).with_dtype<float>().with_device(device).verify(uniform_samples);
    TensorMatcher({batch_size}).with_dtype<float>().with_device(device).verify(uniform_samples_for_final_sampling);
    TensorMatcher({batch_size, draft_tokens, vocab_size})
        .with_dtype<float>()
        .with_device(device)
        .verify(target_probs)
        .verify(draft_probs);
    CHECK_HOST(
        draft_tokens.unwrap() > 0 && spec_tokens.unwrap() > 0 && vocab_size.unwrap() > 0 &&
        vocab_size.unwrap() <= INT32_MAX);
    CHECK_HOST(threshold_single >= 0 && threshold_single <= 1);
    CHECK_HOST(threshold_acc >= 0 && threshold_acc <= 1);
    if (batch_size.unwrap() == 0) return;
    LaunchKernel(static_cast<uint32_t>(batch_size.unwrap()), 1024, device.unwrap())(
        ppu_tree_speculative_sampling_target_only_kernel,
        static_cast<int32_t*>(predicts.data_ptr()),
        static_cast<int32_t*>(accept_index.data_ptr()),
        static_cast<int32_t*>(accept_token_num.data_ptr()),
        static_cast<const int64_t*>(candidates.data_ptr()),
        static_cast<const int64_t*>(retrive_index.data_ptr()),
        static_cast<const int64_t*>(retrive_next_token.data_ptr()),
        static_cast<const int64_t*>(retrive_next_sibling.data_ptr()),
        static_cast<const float*>(uniform_samples.data_ptr()),
        static_cast<const float*>(uniform_samples_for_final_sampling.data_ptr()),
        static_cast<const float*>(target_probs.data_ptr()),
        static_cast<float*>(draft_probs.data_ptr()),
        static_cast<uint32_t>(spec_tokens.unwrap()),
        static_cast<uint32_t>(draft_tokens.unwrap()),
        static_cast<uint32_t>(vocab_size.unwrap()),
        static_cast<float>(threshold_single),
        std::max(static_cast<float>(threshold_acc), 1e-9f));
  }
};

}  // namespace
}  // namespace sglang

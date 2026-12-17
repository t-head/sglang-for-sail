// SPDX-License-Identifier: Apache-2.0

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>

namespace sglang {
namespace {

constexpr int32_t kDraft = 3;
constexpr int32_t kVerify = kDraft + 1;
constexpr int32_t kTopK = 1024;
constexpr int32_t kHashSize = 4096;
constexpr int32_t kThreads = 256;
static_assert(kHashSize > kTopK && (kHashSize & (kHashSize - 1)) == 0);

__device__ inline uint32_t hash_slot(int32_t id) {
  return (static_cast<uint32_t>(id) * 2654435769u) >> 20;
}

__device__ inline float lookup_prob(int64_t id, const int32_t* keys, const uint32_t* bits) {
  if (id < 0 || id >= std::numeric_limits<int32_t>::max()) return 0.0f;
  auto slot = hash_slot(static_cast<int32_t>(id));
  // At most kTopK slots are occupied, so every lookup terminates.
  for (;;) {
    const auto key = keys[slot];
    if (key == id) return __uint_as_float(bits[slot]);
    if (key == -1) return 0.0f;
    slot = (slot + 1) & (kHashSize - 1);
  }
}

__global__ void align_compact_kernel(
    const int32_t* draft_ids,
    const float* draft_probs,
    const int32_t* target_ids,
    const float* target_probs,
    const int64_t* candidates,
    int64_t* slots,
    float* p,
    float* q) {
  __shared__ int32_t keys[kHashSize];
  __shared__ uint32_t bits[kHashSize];
  __shared__ int32_t hit;
  const int32_t draft_row = blockIdx.x;
  const int32_t step = draft_row % kDraft;
  const int32_t verify_row = draft_row + draft_row / kDraft;
  const auto proposal = candidates[verify_row + 1];
  const int32_t tid = threadIdx.x;
  for (int32_t i = tid; i < kHashSize; i += kThreads) {
    keys[i] = -1;
    bits[i] = 0xffffffffu;
  }
  if (tid == 0) hit = kTopK;
  __syncthreads();

  for (int32_t i = tid; i < kTopK; i += kThreads) {
    const int32_t token = draft_ids[draft_row * kTopK + i];
    if (token >= 0) {
      auto slot = hash_slot(token);
      for (;;) {
        const int32_t previous = atomicCAS(keys + slot, -1, token);
        if (previous == -1 || previous == token) break;
        slot = (slot + 1) & (kHashSize - 1);
      }
      // Top-K IDs are unique, but match the fallback's packed sort for any
      // duplicate ID: it resolves to the lowest probability bit pattern.
      atomicMin(bits + slot, __float_as_uint(draft_probs[draft_row * kTopK + i]));
    }
    if (target_ids[verify_row * kTopK + i] == proposal) atomicMin(&hit, i);
    p[verify_row * (kTopK + 1) + i] = target_probs[verify_row * kTopK + i];
    if (step == kDraft - 1) {
      p[(verify_row + 1) * (kTopK + 1) + i] = target_probs[(verify_row + 1) * kTopK + i];
    }
  }
  __syncthreads();

  for (int32_t i = tid; i < kTopK; i += kThreads) {
    q[draft_row * (kTopK + 1) + i] = lookup_prob(target_ids[verify_row * kTopK + i], keys, bits);
  }
  if (tid == 0) {
    slots[verify_row + 1] = hit;
    if (step == 0) slots[verify_row] = 0;
    p[verify_row * (kTopK + 1) + kTopK] = 0.0f;
    if (step == kDraft - 1) p[(verify_row + 1) * (kTopK + 1) + kTopK] = 0.0f;
    // An out-of-support proposal must reject with its original q(y).
    q[draft_row * (kTopK + 1) + kTopK] = hit == kTopK ? lookup_prob(proposal, keys, bits) : 0.0f;
  }
}
}  // namespace

void align_compact(
    tvm::ffi::TensorView draft_ids,
    tvm::ffi::TensorView draft_probs,
    tvm::ffi::TensorView target_ids,
    tvm::ffi::TensorView target_probs,
    tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView slots,
    tvm::ffi::TensorView p,
    tvm::ffi::TensorView q) {
  using namespace host;
  const int64_t batch = candidates.size(0);
  CHECK_HOST(batch >= 8 && batch <= 256 && !(batch & (batch - 1))) << "Expected power-of-two batch 8..256";
  SymbolicDevice dev;
  TensorMatcher({batch, kDraft, kTopK}).with_device<kDLGPU>(dev).with_dtype<int32_t>().verify(draft_ids);
  TensorMatcher({batch, kDraft, kTopK}).with_device<kDLGPU>(dev).with_dtype<float>().verify(draft_probs);
  TensorMatcher({batch, kVerify, kTopK}).with_device<kDLGPU>(dev).with_dtype<int32_t>().verify(target_ids);
  TensorMatcher({batch, kVerify, kTopK}).with_device<kDLGPU>(dev).with_dtype<float>().verify(target_probs);
  TensorMatcher({batch, kVerify}).with_device<kDLGPU>(dev).with_dtype<int64_t>().verify(candidates).verify(slots);
  TensorMatcher({batch, kVerify, kTopK + 1}).with_device<kDLGPU>(dev).with_dtype<float>().verify(p);
  TensorMatcher({batch, kDraft, kTopK + 1}).with_device<kDLGPU>(dev).with_dtype<float>().verify(q);
  LaunchKernel(batch * kDraft, kThreads, dev.unwrap())(
      align_compact_kernel,
      static_cast<const int32_t*>(draft_ids.data_ptr()),
      static_cast<const float*>(draft_probs.data_ptr()),
      static_cast<const int32_t*>(target_ids.data_ptr()),
      static_cast<const float*>(target_probs.data_ptr()),
      static_cast<const int64_t*>(candidates.data_ptr()),
      static_cast<int64_t*>(slots.data_ptr()),
      static_cast<float*>(p.data_ptr()),
      static_cast<float*>(q.data_ptr()));
}
}  // namespace sglang

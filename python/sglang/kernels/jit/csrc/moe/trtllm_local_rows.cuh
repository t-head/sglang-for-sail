/*
 * Copyright (c) 2022-2024, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Adapted from FlashInfer 0.7.3/0.7.4: visit contiguous permuted rows with 8-lane
// 16B vectorized loads/stores (32 subwarps/CTA) while preserving bit-exact FP8 arithmetic.
namespace sglang {

namespace activation = ::moe::dev::activation;

constexpr int kLocalRowsActThreads = 256;
constexpr int kLocalRowsActSubwarpSize = 8;
constexpr int kLocalRowsActSubwarps = kLocalRowsActThreads / kLocalRowsActSubwarpSize;

template <typename KernelParams>
__global__ void activationDeepSeekLocalRowsKernel(KernelParams params) {
  using Type = typename KernelParams::Type;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if constexpr (KernelParams::UsePdl) {
    cudaTriggerProgrammaticLaunchCompletion();
    cudaGridDependencySynchronize();
  }
#endif

  float constexpr E4m3MaxVal{448.f};
  int32_t const totalNumPaddedTokens = params.totalNumPaddedTokens[0];
  int32_t const halfInner = params.innerDim / 2;
  int32_t const numScaleBlocks = (halfInner + 127) / 128;
  int32_t const halfScaleBlocks = halfInner / 128;
  int32_t const subwarpId = threadIdx.x >> 3;
  int32_t const sublane = threadIdx.x & 7;
  bool const alignedVec = (sizeof(Type) == 1) && (halfInner % 16 == 0) &&
                          ((reinterpret_cast<uintptr_t>(params.inPtr) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(params.outPtr) & 15u) == 0u);

  for (int32_t tokenCtaIdx = blockIdx.y * kLocalRowsActSubwarps; tokenCtaIdx < totalNumPaddedTokens;
       tokenCtaIdx += gridDim.y * kLocalRowsActSubwarps) {
    int32_t const permutedIdx = tokenCtaIdx + subwarpId;
    bool const validRow = permutedIdx < totalNumPaddedTokens;

    for (int32_t blockIdx128 = blockIdx.x; blockIdx128 < numScaleBlocks; blockIdx128 += gridDim.x) {
      int32_t const hiddenBase = blockIdx128 * 128 + sublane * 16;
      int64_t const scale1Idx = (int64_t)permutedIdx + (int64_t)totalNumPaddedTokens * blockIdx128;
      int64_t const scale2Idx = (int64_t)permutedIdx + (int64_t)totalNumPaddedTokens * (blockIdx128 + halfScaleBlocks);

      float outVals[16];
      float localMax = 0.0f;

      if (validRow) {
        float const scale1 = params.inDqSfsPtr[scale1Idx];
        float const scale2 = params.inDqSfsPtr[scale2Idx];
        if (alignedVec && hiddenBase + 16 <= halfInner) {
          if constexpr (sizeof(Type) == 1) {
            int64_t const baseIdx = (int64_t)permutedIdx * params.innerDim + hiddenBase;
            uint4 const raw1 = *reinterpret_cast<uint4 const*>(params.inPtr + baseIdx);
            uint4 const raw2 = *reinterpret_cast<uint4 const*>(params.inPtr + baseIdx + halfInner);
            Type const* v1 = reinterpret_cast<Type const*>(&raw1);
            Type const* v2 = reinterpret_cast<Type const*>(&raw2);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              float const x1 = scale1 * static_cast<float>(v1[i]);
              float const x2 = scale2 * static_cast<float>(v2[i]);
              float const o = activation::gatedSilu(params, permutedIdx, x1, x2);
              outVals[i] = o;
              localMax = fmaxf(localMax, fabsf(o));
            }
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            int32_t const h = hiddenBase + i;
            if (h < halfInner) {
              int64_t const baseIdx = (int64_t)permutedIdx * params.innerDim + h;
              float const x1 = scale1 * static_cast<float>(params.inPtr[baseIdx]);
              float const x2 = scale2 * static_cast<float>(params.inPtr[baseIdx + halfInner]);
              float const o = activation::gatedSilu(params, permutedIdx, x1, x2);
              outVals[i] = o;
              localMax = fmaxf(localMax, fabsf(o));
            } else {
              outVals[i] = 0.0f;
            }
          }
        }
      }

#pragma unroll
      for (int offset = kLocalRowsActSubwarpSize / 2; offset > 0; offset >>= 1) {
        localMax = fmaxf(localMax, __shfl_xor_sync(0xffffffffu, localMax, offset));
      }

      if (validRow) {
        float const scaleOut = fmaxf(localMax / E4m3MaxVal, std::numeric_limits<float>::min());
        if (sublane == 0) {
          params.outDqSfsPtr[scale1Idx] = scaleOut;
        }

        if (alignedVec && hiddenBase + 16 <= halfInner) {
          if constexpr (sizeof(Type) == 1) {
            uint4 outPacked;
            Type* vo = reinterpret_cast<Type*>(&outPacked);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
              vo[i] = static_cast<Type>(outVals[i] / scaleOut);
            }
            int64_t const outIdx = (int64_t)permutedIdx * halfInner + hiddenBase;
            *reinterpret_cast<uint4*>(params.outPtr + outIdx) = outPacked;
          }
        } else {
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            int32_t const h = hiddenBase + i;
            if (h < halfInner) {
              int64_t const outIdx = (int64_t)permutedIdx * halfInner + h;
              params.outPtr[outIdx] = static_cast<Type>(outVals[i] / scaleOut);
            }
          }
        }
      }
    }
  }
}

}  // namespace sglang

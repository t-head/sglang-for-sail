
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>

using namespace deep_gemm;
using Normal = std::integral_constant<GemmType, GemmType::Normal>;
using Stock = BF16GemmCuteFreeKernel<256, 320, 64, 64, 80, 64, 3,
                                    true, false, true, true, Normal, float, 3, false>;

template <int GroupRows, bool StoreLogits, bool Dynamic = false>
struct PartialTop1 : Stock::Epilogue {
    using Base = Stock::Epilogue;
    static __device__ __forceinline__ void store(
        int m_offset, int n_offset, int warp_row, int warp_col, int lane,
        float* output, int leading_dim, int rows, int columns,
        const float (&accum)[kMmasPerWarpM][kMmasPerWarpN][kAccumPerThread]) {
        const int64_t dense_count = int64_t(rows) * leading_dim;
        const int64_t partial_count = int64_t(rows) * (columns / 80);
        if constexpr (Dynamic) {
            const auto* omit = reinterpret_cast<const int*>(output + dense_count + 2 * partial_count);
            if (__ldg(omit) == 0) {
                Base::store(m_offset, n_offset, warp_row, warp_col, lane, output,
                            leading_dim, rows, columns, accum);
                return;
            }
        }
        if constexpr (StoreLogits)
            Base::store(m_offset, n_offset, warp_row, warp_col, lane, output,
                        leading_dim, rows, columns, accum);
        const int row = m_offset + warp_row * 64 + lane / kThreadsCol;
        const int col = n_offset + warp_col * 80 + (lane % kThreadsCol) * kColsPerThread;
        const int partial = (n_offset + warp_col * 80) / 80;
        auto* parts = reinterpret_cast<uint64_t*>(output + (StoreLogits || Dynamic ? dense_count : 0));
        #pragma unroll
        for (int mi = 0; mi < kMmasPerWarpM; ++mi) {
            #pragma unroll
            for (int half_m = 0; half_m < 2; ++half_m) {
                float best = -__builtin_inff();
                int index = col;
                int first_nan = columns;
                #pragma unroll
                for (int ni = 0; ni < kMmasPerWarpN; ++ni) {
                    #pragma unroll
                    for (int half_n = 0; half_n < 2; ++half_n) {
                        #pragma unroll
                        for (int pair = 0; pair < 2; ++pair) {
                            const float value = accum[mi][ni][2 * half_m + 4 * half_n + pair];
                            const int candidate = col + ni * kMmaN + half_n * kHalfMmaN + pair;
                            if constexpr (Dynamic) {
                                if ((__float_as_uint(value) << 1) > 0xff000000u)
                                    first_nan = min(first_nan, candidate);
                            }
                            if (value > best) {
                                best = value;
                                index = candidate;
                            }
                        }
                    }
                }
                #pragma unroll
                for (int delta = kThreadsCol / 2; delta; delta /= 2) {
                    const float other = __shfl_xor_sync(0xffffffffu, best, delta, kThreadsCol);
                    const int other_index = __shfl_xor_sync(0xffffffffu, index, delta, kThreadsCol);
                    if constexpr (Dynamic)
                        first_nan = min(first_nan, __shfl_xor_sync(
                            0xffffffffu, first_nan, delta, kThreadsCol));
                    if (other > best || (other == best && other_index < index)) {
                        best = other;
                        index = other_index;
                    }
                }
                if (lane % kThreadsCol == 0) {
                    const uint32_t bits = best == 0.0f ? 0 : __float_as_uint(best);
                    const uint32_t ordered = (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
                    uint32_t payload = ~uint32_t(index);
                    if constexpr (Dynamic) {
                        const int base = partial * 80;
                        const uint32_t nan = first_nan < columns ? first_nan - base : 255;
                        payload = (nan << 8) | uint32_t(index - base);
                    }
                    const uint64_t key = (uint64_t(ordered) << 32) | payload;
                    const int target_row = row + mi * kMmaM + half_m * kHalfMmaM;
                    const int64_t group_offset = int64_t(target_row / GroupRows) * (columns / 80) * GroupRows;
                    parts[group_offset + partial * GroupRows + target_row % GroupRows] = key;
                }
            }
        }
    }
};

template <int GroupRows, bool StoreLogits, bool Dynamic = false>
using Fused = kernel::GemmKernel<
    Stock::Element, Stock::G2SAtomA, Stock::G2SAtomB, Stock::S2RAtomA, Stock::S2RAtomB,
    Stock::MmaAtom, PartialTop1<GroupRows, StoreLogits, Dynamic>, 256, 320, 64, 64, 80, 64, 3, true, false, Normal>;

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_argmax(typename Fused<1, true>::Params params) {
    extern __shared__ char smem[];
    Fused<1, true>{}(params, smem);
}

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_argmax_group8(typename Fused<8, true>::Params params) {
    extern __shared__ char smem[];
    Fused<8, true>{}(params, smem);
}

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_argmax_only(typename Fused<1, false>::Params params) {
    extern __shared__ char smem[];
    Fused<1, false>{}(params, smem);
}

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_argmax_only_group8(typename Fused<8, false>::Params params) {
    extern __shared__ char smem[];
    Fused<8, false>{}(params, smem);
}

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_dynamic_top1(typename Fused<1, false, true>::Params params) {
    extern __shared__ char smem[];
    Fused<1, false, true>{}(params, smem);
}

extern "C" __global__ __launch_bounds__(512, 1)
void verify_head_stock(typename Stock::Params params) {
    extern __shared__ char smem[];
    Stock{}(params, smem);
}

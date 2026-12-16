
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>
using namespace deep_gemm;
using Normal = std::integral_constant<GemmType, GemmType::Normal>;
using Dense = BF16GemmCuteFreeKernel<256, 240, 64, 32, 80, 64, 4, true,
                                    false, false, true, Normal, cutlass::bfloat16_t, 3, false>;
using Compact = BF16GemmCuteFreeKernel<32, 736, 64, 32, 32, 64, 2, true,
                                      false, false, true, Normal, cutlass::bfloat16_t, 3, true>;

extern "C" __global__
__launch_bounds__(Dense::MaxThreadsPerBlock, Dense::MinBlocksPerMultiprocessor)
void engram_dense_miss(typename Dense::Params params, const int* miss) {
    if (*miss <= 32) return;
    extern __shared__ char shared[];
    Dense{}(params, shared);
}

extern "C" __global__
__launch_bounds__(Compact::MaxThreadsPerBlock, Compact::MinBlocksPerMultiprocessor)
void engram_compact_miss(typename Compact::Params params, const int* miss) {
    const int count = *miss;
    if (count == 0 || count > 32) return;
    extern __shared__ char shared[];
    Compact{}(params, shared);
}

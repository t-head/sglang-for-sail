
#include <deep_gemm/impls/bf16_gemm_cute_free.cuh>
using namespace deep_gemm;
using Normal = std::integral_constant<GemmType, GemmType::Normal>;
using W2 = BF16GemmCuteFreeKernel<64, 928, 64, 64, 32, 64, 2, true, true,
                                 false, true, Normal, cutlass::bfloat16_t, 3, false>;

extern "C" __global__ __launch_bounds__(928, 1)
void markov_cache_w2(typename W2::Params params, const int* miss) {
    if (*miss == 0) return;
    extern __shared__ char smem[];
    W2{}(params, smem);
}

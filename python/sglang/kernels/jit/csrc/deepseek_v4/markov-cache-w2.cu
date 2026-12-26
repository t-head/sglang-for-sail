#include <deep_gemm/impls/ppu0015_bf16_gemm_cute_free.cuh>
using namespace deep_gemm;
using Normal = std::integral_constant<GemmType, GemmType::Normal>;
using W2 = BF16GemmCuteFreeKernel<64, 928, 64, 64, 32, 64, 2, true, true,
                                 false, true, Normal, cutlass::bfloat16_t, 3, false>;
static_assert(W2::MaxThreadsPerBlock == 928);
static_assert(sizeof(W2::SharedStorage) == 253952);

extern "C" __global__ __launch_bounds__(928, 1)
void markov_cache_w2_rows(const cutlass::bfloat16_t* activation,
                          const cutlass::bfloat16_t* weight,
                          cutlass::bfloat16_t* output, const int* miss) {
    if (*miss == 0) return;
    constexpr int rows = 64, vocab = 129280, hidden = 256;
    // Keep the library's internal Params ABI on the device side.
    const W2::Params params{
        activation, weight, output, rows, vocab, hidden, hidden, hidden, vocab,
        {rows, vocab, hidden}};
    extern __shared__ char smem[];
    W2{}(params, smem);
}

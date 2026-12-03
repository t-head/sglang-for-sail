// Block-scaled FP8 x FP8 GEMM on the SM10x tensor cores, bit-identical to the Triton W8A8 block-FP8 kernel
// (ops/gemm/fp8_kernel.py, _w8a8_block_fp8_matmul): e4m3 tokens with one fp32 scale per 128 K, e4m3 weights with one
// fp32 scale per 128 x 128 block, bf16 out.
//
//   out[m][n] = bf16(acc_T),  acc_0 = 0,  acc_{t+1} = fma(w_scale[n / 128][t], x_scale[m][t] * dot_t(m, n), acc_t)
//   dot_t(m, n) = sum over k in [128 t, 128 t + 128) of x[m][k] * w[n][k]: four chained kind::f8f6f4 MMAs of K 32
//
// That is the Triton kernel's arithmetic, instruction for instruction: the same four accumulating MMAs per K tile,
// one fp32 multiply by the token scale, one fused multiply-add by the weight scale, K tiles in order. Only the route
// the operands take differs. The weights are the MMA's M axis (128 rows a tile, whole rows by TMA) and the tokens its
// N axis (kTok columns), where the Triton kernel puts 64 token rows on M and copies both operands into shared memory
// a byte per thread. Each product pairs the same two values either way; that the tensor core then sums them to the
// same bits was measured (SM103, all served shapes, wide-dynamic-range inputs), not assumed.
//
// One CTA per (128 weight rows, kTok tokens). Warps (192 threads): 0-3 the four TMEM lane quadrants (32 weight rows
// each: read a K tile's dot products, scale, accumulate, store), 4 the TMA producer, 5 the MMA issuer. A stage holds
// one K tile: a weight box, a token box and kTok TMEM columns. `free` hands all three back to the producer once the
// four quadrants hold the tile in registers.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/ptx/async.cuh>
#include <sgl_kernel/ptx/barrier.cuh>
#include <sgl_kernel/ptx/tcgen05.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cuda.h>

namespace sglang {

namespace device::fp8_block_gemm {

using tcgen05 = ptx::TCGen05<1>;
using Desc = ptx::TCGen05Common;

inline constexpr uint32_t kBlock = 128;      // the scale block: weight rows per tile and K per tile
inline constexpr uint32_t kMmaK = 32;        // K of one f8f6f4 MMA, as the Triton kernel splits a tile
inline constexpr uint32_t kMaxKTiles = 128;  // K <= 16384: the shared-memory scale tables
inline constexpr uint32_t kThreads = 192;
enum Warp : uint32_t { WARP_TMA = 4, WARP_MMA = 5 };

struct Params {
  const float* x_scale;  // [num_tokens, num_k_tiles], rows x_scale_stride floats apart
  const float* w_scale;  // [ceil(num_out / 128), num_k_tiles], rows w_scale_stride floats apart
  bf16_t* out;           // [num_tokens, num_out], rows out_stride elements apart
  uint32_t num_tokens;
  uint32_t num_out;
  uint32_t num_k_tiles;
  uint32_t x_scale_stride;
  uint32_t w_scale_stride;
  uint32_t out_stride;
};

template <uint32_t N>
struct Ring {
  uint32_t stage = 0, phase = 0;
  SGL_DEVICE void advance() {
    if (++stage == N) {
      stage = 0;
      phase ^= 1;
    }
  }
};

template <uint32_t kWRows, uint32_t kTok, uint32_t kStages>
struct Smem {
  alignas(1024) uint8_t w[kStages][kWRows * kBlock];  // K-major, 128 B swizzle
  alignas(1024) uint8_t x[kStages][kTok * kBlock];    // K-major, 128 B swizzle
  alignas(16) float x_scale[kMaxKTiles][kTok];        // by K tile, then token
  alignas(16) float w_scale[kMaxKTiles];
  alignas(8) uint64_t full[kStages];  // the stage's boxes have landed
  uint64_t done[kStages];             // its MMAs have completed
  uint64_t free[kStages];             // the four quadrants hold its result
  uint32_t tmem_base;
};

template <uint32_t kWRows, uint32_t kTok, uint32_t kStages, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1) fp8_block_gemm_kernel(
    const __grid_constant__ CUtensorMap w_map, const __grid_constant__ CUtensorMap x_map, const Params p) {
  // a 64-row tile halves a CTA's weight stream and doubles the CTAs on short batches; both MMA shapes sum a
  // product pair to the same bits (measured, as for the 128-row one)
  static_assert(kWRows == 64 || kWRows == 128);
  // MMA N is a multiple of 16 at M 128; a quadrant thread keeps one register per token and one per dot product
  static_assert(kTok == 16 || kTok == 32 || kTok == 64);
  static_assert(kStages >= 2 && kStages * kTok <= 512, "one TMEM slot of kTok columns per stage");
  using S = Smem<kWRows, kTok, kStages>;
  constexpr uint32_t kTmemCols = get_tmem_cols(kStages * kTok);
  constexpr uint32_t kStageTx = kWRows * kBlock + kTok * kBlock;
  // weight rows per TMEM lane quadrant: at M 64 the MMA writes lanes [0, 16) of each quadrant
  constexpr uint32_t kQuadRows = kWRows / 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  // offset from the shared array itself (not through an integer), so smem accesses stay LDS / STS
  S& smem = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t w_tile = blockIdx.x;
  const uint32_t tok0 = blockIdx.y * kTok;
  const uint32_t num_k_tiles = p.num_k_tiles;

  // prologue: nothing here reads what the preceding kernel wrote, so it runs ahead of the PDL wait
  const auto w_row = static_cast<int32_t>(w_tile * kWRows);
  if (warp_id == WARP_MMA) {
    tcgen05::alloc(&smem.tmem_base, kTmemCols);
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == WARP_TMA && lane_id == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
      ptx::mbar_init(&smem.done[s], 1);
      ptx::mbar_init(&smem.free[s], 4);
    }
    ptx::fence_barrier_init();
    ptx::prefetch_tensormap(&w_map);
    ptx::prefetch_tensormap(&x_map);
    // the weights are not the preceding kernel's output: the first stages' boxes stream during the PDL wait,
    // and each stage completes once its token box follows
    for (uint32_t t = 0; t < kStages && t < num_k_tiles; ++t) {
      ptx::mbar_arrive_expect_tx(&smem.full[t], kStageTx);
      ptx::cp_async_bulk_tensor_2d(
          ptx::to_shared(smem.w[t]), &w_map, static_cast<int32_t>(t * kBlock), w_row, &smem.full[t]);
    }
  }
  const float* w_scale_row = p.w_scale + size_t(w_tile * kWRows / kBlock) * p.w_scale_stride;
  for (uint32_t t = threadIdx.x; t < num_k_tiles; t += kThreads) {
    smem.w_scale[t] = w_scale_row[t];
  }

  // the token operand and its scales are the preceding kernel's output
  PDLWaitPrimary<kUsePDL>();
#pragma unroll 4
  for (uint32_t j = 0; j < kTok; ++j) {
    const uint32_t m = tok0 + j;
    const float* x_scale_row = p.x_scale + size_t(m) * p.x_scale_stride;
    for (uint32_t t = threadIdx.x; t < num_k_tiles; t += kThreads) {
      smem.x_scale[t][j] = m < p.num_tokens ? x_scale_row[t] : 0.0f;
    }
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;

  if (warp_id == WARP_TMA) {
    // producer (one lane): a weight box and a token box per K tile. Rows past the last weight row or token are
    // out of bounds for the map and arrive as zeros.
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      const auto x_row = static_cast<int32_t>(tok0);
      for (uint32_t t = 0; t < num_k_tiles; ++t) {
        uint64_t* bar = &smem.full[ring.stage];
        const auto k0 = static_cast<int32_t>(t * kBlock);
        if (t >= kStages) {  // the first kStages weight boxes went out in the prologue
          ptx::mbar_wait_parity(&smem.free[ring.stage], ring.phase ^ 1);
          ptx::mbar_arrive_expect_tx(bar, kStageTx);
          ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.w[ring.stage]), &w_map, k0, w_row, bar);
        }
        ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.x[ring.stage]), &x_map, k0, x_row, bar);
        ring.advance();
      }
    }
    PDLTriggerSecondary<kUsePDL>();
  } else if (warp_id == WARP_MMA) {
    // MMA issuer: converged waits, one elected lane issues. Each K tile overwrites its stage's TMEM slot with four
    // accumulating MMAs of K 32, the split and the order the Triton kernel's tl.dot lowers to.
    Ring<kStages> ring;
    const auto idesc = Desc::make_instr_desc_f8<kWRows, kTok>();
    for (uint32_t t = 0; t < num_k_tiles; ++t) {
      ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
      tcgen05::fence_after_thread_sync();
      if (warp::elect_one_lane()) {
        const auto a0 = Desc::make_desc_kmajor_sw128(smem.w[ring.stage]);
        const auto b0 = Desc::make_desc_kmajor_sw128(smem.x[ring.stage]);
        const uint32_t taddr = tmem_base + ring.stage * kTok;
#pragma unroll
        for (uint32_t kk = 0; kk < kBlock / kMmaK; ++kk) {
          tcgen05::mma_f8_ss(
              taddr, a0.advance_bytes(kk * kMmaK).bits, b0.advance_bytes(kk * kMmaK).bits, idesc.bits, kk != 0);
        }
        tcgen05::commit(&smem.done[ring.stage]);
      }
      ring.advance();
    }
    PDLTriggerSecondary<kUsePDL>();
  } else {
    // quadrant warp_id: lane l < kQuadRows holds weight row (output column) n of this tile, one fp32 per token
    const uint32_t n = w_tile * kWRows + warp_id * kQuadRows + lane_id;
    const bool holds_row = lane_id < kQuadRows && n < p.num_out;
    float acc[kTok];
#pragma unroll
    for (uint32_t j = 0; j < kTok; ++j) {
      acc[j] = 0.0f;
    }
    Ring<kStages> ring;
    for (uint32_t t = 0; t < num_k_tiles; ++t) {
      ptx::mbar_wait_parity(&smem.done[ring.stage], ring.phase);
      tcgen05::fence_after_thread_sync();
      float d[kTok];
      tcgen05::ld_32x32b<kTok>(tmem_base + ring.stage * kTok + ((warp_id * 32) << 16), d);
      tcgen05::wait_ld();
      tcgen05::fence_before_thread_sync();
      if (lane_id == 0) ptx::mbar_arrive(&smem.free[ring.stage]);
      const float ws = smem.w_scale[t];
      const float* xs = smem.x_scale[t];
      // the Triton kernel's two instructions: mul.f32 by the token scale, fma.rn.f32 by the weight scale
#pragma unroll
      for (uint32_t j = 0; j < kTok; ++j) {
        acc[j] = __fmaf_rn(ws, __fmul_rn(xs[j], d[j]), acc[j]);
      }
      ring.advance();
    }
    PDLTriggerSecondary<kUsePDL>();
    if (holds_row) {
#pragma unroll
      for (uint32_t j = 0; j < kTok; ++j) {
        const uint32_t m = tok0 + j;
        if (m < p.num_tokens) p.out[size_t(m) * p.out_stride + n] = cast<bf16_t, fp32_t>(acc[j]);
      }
    }
  }

  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kTmemCols);
  }
}

}  // namespace device::fp8_block_gemm

/**
 * \brief out = (x * x_scale) @ (w * w_scale)^T for block-scaled e4m3 operands, as the Triton W8A8 block-FP8 kernel
 *        computes it, bit for bit.
 *
 * \tparam kWRows  Weight rows per CTA (the MMA M): 128, or 64 to spread a short batch over twice the CTAs.
 * \tparam kTok    Tokens per CTA (the MMA N): 16, 32 or 64. A batch larger than kTok spreads over ceil(M / kTok) CTAs
 *                 that each stream the same weight rows; on B300 16 wins (more CTAs beat larger tiles).
 * \tparam kStages K tiles a CTA keeps in flight (weight box + token box + TMEM slot each).
 * \tparam kUsePDL Whether to launch with PDL and emit the wait / trigger pair.
 * \param out      [M, N] bf16.
 * \param x        [M, K] e4m3, contiguous, 16-byte aligned; K a multiple of 128, at most 16384.
 * \param x_scale  [M, K / 128] fp32, one scale per token and 128 K.
 * \param w        [N, K] e4m3, contiguous, 16-byte aligned.
 * \param w_scale  [ceil(N / 128), K / 128] fp32, one scale per 128 x 128 block.
 */
template <uint32_t kWRows, uint32_t kTok, uint32_t kStages, bool kUsePDL>
void fp8_block_gemm(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView w_scale) {
  using namespace host;
  using namespace device::fp8_block_gemm;

  auto M = SymbolicSize{"num_tokens"};
  auto N = SymbolicSize{"num_out"};
  auto K = SymbolicSize{"k"};
  auto T = SymbolicSize{"num_k_tiles"};
  auto NB = SymbolicSize{"num_weight_tiles"};
  auto ld_xs = SymbolicSize{"x_scale_stride"};
  auto ld_ws = SymbolicSize{"w_scale_stride"};
  auto ld_out = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  // TMA takes 16-byte aligned bases; rows K apart keep every box aligned
  TensorMatcher({M, K})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x);
  TensorMatcher({N, K})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w);
  TensorMatcher({M, T})  //
      .with_strides({ld_xs, 1})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(x_scale);
  TensorMatcher({NB, T})  //
      .with_strides({ld_ws, 1})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(w_scale);
  TensorMatcher({M, N})  //
      .with_strides({ld_out, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(out);

  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap(), t = T.unwrap();
  CHECK_HOST(m >= 1 && n >= 1) << "empty GEMM: M " << m << ", N " << n;
  CHECK_HOST(k % kBlock == 0 && t == k / kBlock && t <= kMaxKTiles)
      << "K " << k << " with " << t << " scale groups: K must be a multiple of 128, at most " << kMaxKTiles * kBlock;
  CHECK_HOST(NB.unwrap() == div_ceil(n, int64_t{kBlock})) << "w_scale has " << NB.unwrap() << " rows for N " << n;
  const DLDevice dev = device.unwrap();

  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto uk = static_cast<uint64_t>(k);
  const auto w_map = tma::make_map(
      w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(n)}, {uk}, {kBlock, kWRows}, sw128);
  const auto x_map = tma::make_map(
      x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(m)}, {uk}, {kBlock, kTok}, sw128);

  const Params params{
      .x_scale = static_cast<const float*>(x_scale.data_ptr()),
      .w_scale = static_cast<const float*>(w_scale.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .num_tokens = static_cast<uint32_t>(m),
      .num_out = static_cast<uint32_t>(n),
      .num_k_tiles = static_cast<uint32_t>(t),
      .x_scale_stride = static_cast<uint32_t>(ld_xs.unwrap()),
      .w_scale_stride = static_cast<uint32_t>(ld_ws.unwrap()),
      .out_stride = static_cast<uint32_t>(ld_out.unwrap()),
  };

  constexpr uint32_t kSmem = sizeof(Smem<kWRows, kTok, kStages>) + 1024;  // + the runtime alignment
  constexpr auto kernel = fp8_block_gemm_kernel<kWRows, kTok, kStages, kUsePDL>;
  runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);
  const dim3 grid(
      static_cast<uint32_t>(div_ceil(n, int64_t{kWRows})), static_cast<uint32_t>(div_ceil(m, int64_t{kTok})));
  LaunchKernel(grid, kThreads, dev, kSmem).enable_pdl(kUsePDL)(kernel, w_map, x_map, params);
}

// Large-batch variant: the same arithmetic per output element, tokens on the MMA M axis. A persistent CTA per SM walks
// 128 x 128 output tiles (token tile major, weight tile minor). Warps (320 threads): 0-7 the epilogue, two per TMEM
// lane quadrant (64 output columns each), 8 the TMA producer, 9 the MMA issuer. A K tile's dot products land in one of
// four 128-column TMEM slots; the epilogue folds the slot into fp32 registers and frees it, so the MMAs run up to four
// K tiles ahead and the next output tile's MMAs start while the epilogue stores the last one.
namespace device::fp8_block_gemm_large {

using fp8_block_gemm::Desc;
using fp8_block_gemm::kBlock;
using fp8_block_gemm::kMmaK;
using fp8_block_gemm::Ring;
using fp8_block_gemm::tcgen05;

inline constexpr uint32_t kBM = 128;        // tokens per tile, the MMA M
inline constexpr uint32_t kBN = 128;        // weight rows per tile, the MMA N: one weight scale block
inline constexpr uint32_t kSlots = 4;       // TMEM slots of kBN columns: all 512
inline constexpr uint32_t kEpiWarps = 8;    // two per lane quadrant
inline constexpr uint32_t kCols = kBN / 2;  // output columns per epilogue thread
inline constexpr uint32_t kThreads = (kEpiWarps + 2) * 32;
enum Warp : uint32_t { WARP_TMA = kEpiWarps, WARP_MMA = kEpiWarps + 1 };

struct Params {
  const float* x_scale;  // [num_tokens, num_k_tiles], rows x_scale_stride floats apart
  const float* w_scale;  // [num_n_tiles, num_k_tiles], rows w_scale_stride floats apart
  bf16_t* out;           // [num_tokens, num_out], rows out_stride elements apart
  uint32_t num_tokens;
  uint32_t num_out;
  uint32_t num_k_tiles;
  uint32_t x_scale_stride;
  uint32_t w_scale_stride;
  uint32_t out_stride;
  uint32_t num_n_tiles;
  uint32_t num_tiles;
};

template <uint32_t kStages>
struct Smem {
  alignas(1024) uint8_t x[kStages][kBM * kBlock];  // K-major, 128 B swizzle
  alignas(1024) uint8_t w[kStages][kBN * kBlock];  // K-major, 128 B swizzle
  alignas(8) uint64_t full[kStages];               // the stage's boxes have landed
  uint64_t empty[kStages];                         // its MMAs have read it
  uint64_t tmem_full[kSlots];                      // the slot holds a K tile's dot products
  uint64_t tmem_empty[kSlots];                     // all epilogue warps hold them in registers
  uint32_t tmem_base;
};

template <uint32_t kStages, bool kUsePDL>
__global__ void __launch_bounds__(kThreads, 1) fp8_block_gemm_large_kernel(
    const __grid_constant__ CUtensorMap x_map, const __grid_constant__ CUtensorMap w_map, const Params p) {
  static_assert(kSlots * kBN == 512, "the slots take all of TMEM: one CTA per SM");
  static_assert(kEpiWarps == 8 && kCols % 2 == 0);
  using S = Smem<kStages>;
  constexpr uint32_t kStageTx = (kBM + kBN) * kBlock;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  S& smem = *reinterpret_cast<S*>(smem_raw + ((1024u - (ptx::to_shared(smem_raw) & 1023u)) & 1023u));
  const uint32_t warp_id = __shfl_sync(warp::kFullMask, threadIdx.x / 32, 0);
  const uint32_t lane_id = get_lane_id();
  const uint32_t num_k_tiles = p.num_k_tiles;

  if (warp_id == WARP_MMA) {
    tcgen05::alloc(&smem.tmem_base, kSlots * kBN);
    tcgen05::fence_before_thread_sync();
  } else if (warp_id == WARP_TMA && lane_id == 0) {
    for (uint32_t s = 0; s < kStages; ++s) {
      ptx::mbar_init(&smem.full[s], 1);
      ptx::mbar_init(&smem.empty[s], 1);
    }
    for (uint32_t s = 0; s < kSlots; ++s) {
      ptx::mbar_init(&smem.tmem_full[s], 1);
      ptx::mbar_init(&smem.tmem_empty[s], kEpiWarps);
    }
    ptx::fence_barrier_init();
    ptx::prefetch_tensormap(&x_map);
    ptx::prefetch_tensormap(&w_map);
    // the weights are not the preceding kernel's output: the first tile's first stages stream during the PDL
    // wait, and each stage completes once its token box follows
    if (blockIdx.x < p.num_tiles) {
      const auto n0 = static_cast<int32_t>(blockIdx.x % p.num_n_tiles * kBN);
      for (uint32_t t = 0; t < kStages && t < num_k_tiles; ++t) {
        ptx::mbar_arrive_expect_tx(&smem.full[t], kStageTx);
        ptx::cp_async_bulk_tensor_2d(
            ptx::to_shared(smem.w[t]), &w_map, static_cast<int32_t>(t * kBlock), n0, &smem.full[t]);
      }
    }
  }
  __syncthreads();
  tcgen05::fence_after_thread_sync();
  const uint32_t tmem_base = smem.tmem_base;
  // the token operand and its scales are the preceding kernel's output
  PDLWaitPrimary<kUsePDL>();

  if (warp_id == WARP_TMA) {
    if (warp::elect_one_lane()) {
      Ring<kStages> ring;
      const uint32_t prefetched = std::min(kStages, num_k_tiles);  // weight boxes the prologue sent
      uint32_t issued = 0;  // K tiles loaded so far, over all of this CTA's output tiles
      for (uint32_t tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
        const auto m0 = static_cast<int32_t>(tile / p.num_n_tiles * kBM);
        const auto n0 = static_cast<int32_t>(tile % p.num_n_tiles * kBN);
        for (uint32_t t = 0; t < num_k_tiles; ++t, ++issued) {
          uint64_t* bar = &smem.full[ring.stage];
          const auto k0 = static_cast<int32_t>(t * kBlock);
          if (issued >= prefetched) {
            ptx::mbar_wait_parity(&smem.empty[ring.stage], ring.phase ^ 1);
            ptx::mbar_arrive_expect_tx(bar, kStageTx);
            ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.w[ring.stage]), &w_map, k0, n0, bar);
          }
          ptx::cp_async_bulk_tensor_2d(ptx::to_shared(smem.x[ring.stage]), &x_map, k0, m0, bar);
          ring.advance();
        }
      }
    }
  } else if (warp_id == WARP_MMA) {
    // a K tile's four MMAs of K 32 overwrite their slot, the split and order of the Triton kernel's tl.dot
    Ring<kStages> ring;
    Ring<kSlots> slot;
    const auto idesc = Desc::make_instr_desc_f8<kBM, kBN>();
    for (uint32_t tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
      for (uint32_t t = 0; t < num_k_tiles; ++t) {
        ptx::mbar_wait_parity(&smem.tmem_empty[slot.stage], slot.phase ^ 1);
        ptx::mbar_wait_parity(&smem.full[ring.stage], ring.phase);
        tcgen05::fence_after_thread_sync();
        if (warp::elect_one_lane()) {
          const auto a0 = Desc::make_desc_kmajor_sw128(smem.x[ring.stage]);
          const auto b0 = Desc::make_desc_kmajor_sw128(smem.w[ring.stage]);
          const uint32_t taddr = tmem_base + slot.stage * kBN;
#pragma unroll
          for (uint32_t kk = 0; kk < kBlock / kMmaK; ++kk) {
            tcgen05::mma_f8_ss(
                taddr, a0.advance_bytes(kk * kMmaK).bits, b0.advance_bytes(kk * kMmaK).bits, idesc.bits, kk != 0);
          }
          tcgen05::commit(&smem.empty[ring.stage]);
          tcgen05::commit(&smem.tmem_full[slot.stage]);
        }
        __syncwarp();
        ring.advance();
        slot.advance();
      }
    }
  } else {
    // epilogue warp: lane l holds token row 32 (warp_id % 4) + l of the tile, columns [c0, c0 + kCols)
    const uint32_t quad = warp_id % 4;
    const uint32_t c0 = warp_id / 4 * kCols;
    const uint32_t lane_taddr = (quad * 32) << 16;
    Ring<kSlots> slot;
    for (uint32_t tile = blockIdx.x; tile < p.num_tiles; tile += gridDim.x) {
      const uint32_t n_tile = tile % p.num_n_tiles;
      const uint32_t m = tile / p.num_n_tiles * kBM + quad * 32 + lane_id;
      const uint32_t n0 = n_tile * kBN + c0;
      // rows past the last token read the last token's scales; their results are never stored
      const float* xs_row = p.x_scale + size_t(min(m, p.num_tokens - 1)) * p.x_scale_stride;
      const float* ws_row = p.w_scale + size_t(n_tile) * p.w_scale_stride;
      fp32x2_t acc[kCols / 2];
#pragma unroll
      for (uint32_t j = 0; j < kCols / 2; ++j) {
        acc[j] = fp32x2_t{0.0f, 0.0f};
      }
      float xs_next = xs_row[0];
      float ws_next = ws_row[0];
      for (uint32_t t = 0; t < num_k_tiles; ++t) {
        const fp32x2_t xs = {xs_next, xs_next};
        const fp32x2_t ws = {ws_next, ws_next};
        if (t + 1 < num_k_tiles) {
          xs_next = xs_row[t + 1];
          ws_next = ws_row[t + 1];
        }
        ptx::mbar_wait_parity(&smem.tmem_full[slot.stage], slot.phase);
        tcgen05::fence_after_thread_sync();
        fp32x2_t d[kCols / 2];
        tcgen05::ld_32x32b<kCols>(tmem_base + slot.stage * kBN + c0 + lane_taddr, d);
        tcgen05::wait_ld();
        tcgen05::fence_before_thread_sync();
        if (lane_id == 0) ptx::mbar_arrive(&smem.tmem_empty[slot.stage]);
        // the Triton kernel's two instructions: mul.f32 by the token scale, fma.rn.f32 by the weight scale
#pragma unroll
        for (uint32_t j = 0; j < kCols / 2; ++j) {
          acc[j] = math::fma_f32x2(math::mul_f32x2(d[j], xs), ws, acc[j]);
        }
        slot.advance();
      }
      if (m < p.num_tokens) {
        bf16_t* out_row = p.out + size_t(m) * p.out_stride + n0;
        if (n0 + kCols <= p.num_out && (reinterpret_cast<uintptr_t>(out_row) & 15) == 0) {
#pragma unroll
          for (uint32_t j = 0; j < kCols / 2; j += 4) {
            const bf16x2_t q[4] = {
                cast<bf16x2_t>(acc[j]),
                cast<bf16x2_t>(acc[j + 1]),
                cast<bf16x2_t>(acc[j + 2]),
                cast<bf16x2_t>(acc[j + 3])};
            store_as<uint4>(out_row + 2 * j, *reinterpret_cast<const uint4*>(q));
          }
        } else {
#pragma unroll
          for (uint32_t j = 0; j < kCols / 2; ++j) {
            if (n0 + 2 * j < p.num_out) out_row[2 * j] = cast<bf16_t>(acc[j].x);
            if (n0 + 2 * j + 1 < p.num_out) out_row[2 * j + 1] = cast<bf16_t>(acc[j].y);
          }
        }
      }
    }
  }

  PDLTriggerSecondary<kUsePDL>();
  __syncthreads();
  if (warp_id == WARP_MMA) {
    tcgen05::fence_after_thread_sync();
    tcgen05::dealloc(tmem_base, kSlots * kBN);
  }
}

}  // namespace device::fp8_block_gemm_large

/**
 * \brief The large-batch form of fp8_block_gemm: the same bits, 128 x 128 output tiles with the tokens on the MMA M
 *        axis, one persistent CTA per SM.
 *
 * \tparam kStages K tiles of both operands in flight (32 KB of shared memory each).
 * \tparam kUsePDL Whether to launch with PDL and emit the wait / trigger pair.
 * \param out      [M, N] bf16.
 * \param x        [M, K] e4m3, contiguous, 16-byte aligned; K a multiple of 128, at most 16384.
 * \param x_scale  [M, K / 128] fp32, one scale per token and 128 K.
 * \param w        [N, K] e4m3, contiguous, 16-byte aligned.
 * \param w_scale  [ceil(N / 128), K / 128] fp32, one scale per 128 x 128 block.
 */
template <uint32_t kStages, bool kUsePDL>
void fp8_block_gemm_large(
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView x_scale,
    tvm::ffi::TensorView w,
    tvm::ffi::TensorView w_scale) {
  using namespace host;
  using namespace device::fp8_block_gemm;
  using device::fp8_block_gemm_large::kBM;
  using device::fp8_block_gemm_large::kBN;
  using device::fp8_block_gemm_large::kThreads;
  using LargeParams = device::fp8_block_gemm_large::Params;

  auto M = SymbolicSize{"num_tokens"};
  auto N = SymbolicSize{"num_out"};
  auto K = SymbolicSize{"k"};
  auto T = SymbolicSize{"num_k_tiles"};
  auto NB = SymbolicSize{"num_weight_tiles"};
  auto ld_xs = SymbolicSize{"x_scale_stride"};
  auto ld_ws = SymbolicSize{"w_scale_stride"};
  auto ld_out = SymbolicSize{"out_stride"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();
  TensorMatcher({M, K})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(x);
  TensorMatcher({N, K})  //
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .ensure_alignment(16)
      .verify(w);
  TensorMatcher({M, T})  //
      .with_strides({ld_xs, 1})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(x_scale);
  TensorMatcher({NB, T})  //
      .with_strides({ld_ws, 1})
      .with_dtype<fp32_t>()
      .with_device(device)
      .verify(w_scale);
  TensorMatcher({M, N})  //
      .with_strides({ld_out, 1})
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(out);

  const int64_t m = M.unwrap(), n = N.unwrap(), k = K.unwrap(), t = T.unwrap();
  CHECK_HOST(m >= 1 && n >= 1) << "empty GEMM: M " << m << ", N " << n;
  CHECK_HOST(k % kBlock == 0 && t == k / kBlock && t <= kMaxKTiles)
      << "K " << k << " with " << t << " scale groups: K must be a multiple of 128, at most " << kMaxKTiles * kBlock;
  CHECK_HOST(NB.unwrap() == div_ceil(n, int64_t{kBN})) << "w_scale has " << NB.unwrap() << " rows for N " << n;
  const DLDevice dev = device.unwrap();

  const tma::TensorMapParams sw128{.swizzle = CU_TENSOR_MAP_SWIZZLE_128B};
  const auto uk = static_cast<uint64_t>(k);
  const auto x_map = tma::make_map(
      x.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(m)}, {uk}, {kBlock, kBM}, sw128);
  const auto w_map = tma::make_map(
      w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, {uk, static_cast<uint64_t>(n)}, {uk}, {kBlock, kBN}, sw128);

  const auto num_n_tiles = static_cast<uint32_t>(div_ceil(n, int64_t{kBN}));
  const auto num_tiles = static_cast<uint32_t>(div_ceil(m, int64_t{kBM})) * num_n_tiles;
  const LargeParams params{
      .x_scale = static_cast<const float*>(x_scale.data_ptr()),
      .w_scale = static_cast<const float*>(w_scale.data_ptr()),
      .out = static_cast<bf16_t*>(out.data_ptr()),
      .num_tokens = static_cast<uint32_t>(m),
      .num_out = static_cast<uint32_t>(n),
      .num_k_tiles = static_cast<uint32_t>(t),
      .x_scale_stride = static_cast<uint32_t>(ld_xs.unwrap()),
      .w_scale_stride = static_cast<uint32_t>(ld_ws.unwrap()),
      .out_stride = static_cast<uint32_t>(ld_out.unwrap()),
      .num_n_tiles = num_n_tiles,
      .num_tiles = num_tiles,
  };

  constexpr uint32_t kSmem = sizeof(device::fp8_block_gemm_large::Smem<kStages>) + 1024;  // + the runtime alignment
  constexpr auto kernel = device::fp8_block_gemm_large::fp8_block_gemm_large_kernel<kStages, kUsePDL>;
  runtime::set_max_dynamic_smem_per_device<kernel>(dev, kSmem);
  const uint32_t grid = std::min(num_tiles, runtime::get_sm_count(dev.device_id));
  LaunchKernel(grid, kThreads, dev, kSmem).enable_pdl(kUsePDL)(kernel, x_map, w_map, params);
}

}  // namespace sglang

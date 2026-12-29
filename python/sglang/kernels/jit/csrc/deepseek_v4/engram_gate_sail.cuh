#pragma once

#include <sgl_kernel/once.h>
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <algorithm>
#include <cstdint>

// Fused FP32 Engram gate for SAIL PPU sm89+: one CTA per token. It reads each
// token's shared value row once, caches the hc copies of x in dynamic shared
// memory across the two reduction/write passes, and writes all hc outputs.
// Only SAIL SM89+ compiles this route; other platforms keep the Triton kernel.

#if defined(SGL_SAIL) && defined(SGL_DSV4_ENGRAM_GATE_SAIL) && SGL_CUDA_ARCH >= 890
#define SGL_DSV4_ENGRAM_GATE_SAIL_FAST_PATH 1
#endif

#if defined(SGL_DSV4_ENGRAM_GATE_SAIL_FAST_PATH)
namespace sglang::engram_gate_sail {

using device::AlignedVector;
using vec_t = AlignedVector<bf16_t, 8>;

struct Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ kv;
  const bf16_t* __restrict__ qw;
  const bf16_t* __restrict__ kw;
  bf16_t* __restrict__ out;
  const void* __restrict__ ids;
  int64_t image_id;
  int64_t dim;
  int64_t hc;
  float eps;
  float clamp_value;
  int32_t has_ids;
  int32_t ids_i64;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  return v;
}

template <int kBlockThreads>
__global__ __launch_bounds__(kBlockThreads) void engram_gate_kernel(const __grid_constant__ Params p) {
  using namespace device;
  const int64_t token = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kWarps = kBlockThreads / 32;
  const int64_t dim = p.dim;
  const int hc = static_cast<int>(p.hc);

  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16_t* x_smem = reinterpret_cast<bf16_t*>(smem_raw);
  const int64_t x_bytes = ((dim * p.hc * static_cast<int64_t>(sizeof(bf16_t)) + 15) / 16) * 16;
  float* red = reinterpret_cast<float*>(smem_raw + x_bytes);  // [3][hc][kWarps]
  float* gates = red + 3 * static_cast<size_t>(hc) * kWarps;  // [hc]

  const int64_t base_x = token * p.hc * dim;
  const int64_t base_kv = token * (p.hc + 1) * dim;
  const bool keep_x = p.has_ids && (p.ids_i64 ? (static_cast<const int64_t*>(p.ids)[token] == p.image_id)
                                              : (static_cast<const int32_t*>(p.ids)[token] == p.image_id));

  // Pass 1: read x (cache it), key, and the two weights; accumulate sums per hc.
  for (int h = 0; h < hc; ++h) {
    const bf16_t* xp = p.x + base_x + static_cast<int64_t>(h) * dim;
    const bf16_t* kp = p.kv + base_kv + static_cast<int64_t>(h) * dim;
    const bf16_t* qp = p.qw + static_cast<int64_t>(h) * dim;
    const bf16_t* wp = p.kw + static_cast<int64_t>(h) * dim;
    bf16_t* xs = x_smem + static_cast<int64_t>(h) * dim;
    float sxx = 0.f, skk = 0.f, sdot = 0.f;
    for (int64_t d = static_cast<int64_t>(tid) * 8; d < dim; d += static_cast<int64_t>(kBlockThreads) * 8) {
      vec_t xv, kvv, qv, wv;
      xv.load(xp + d);
      xv.store(xs + d);
      kvv.load(kp + d);
      qv.load(qp + d);
      wv.load(wp + d);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float xf = cast<float>(xv[i]);
        const float kf = cast<float>(kvv[i]);
        const float qf = cast<float>(qv[i]);
        const float wf = cast<float>(wv[i]);
        // Non-contracted rounding matches the Triton gate (enable_fp_fusion=False);
        // FMA contraction here drifts the BF16 output under cancellation.
        const float wgt = __fmul_rn(qf, wf);
        sxx = __fadd_rn(sxx, __fmul_rn(xf, xf));
        skk = __fadd_rn(skk, __fmul_rn(kf, kf));
        sdot = __fadd_rn(sdot, __fmul_rn(__fmul_rn(xf, wgt), kf));
      }
    }
    sxx = warp_sum(sxx);
    skk = warp_sum(skk);
    sdot = warp_sum(sdot);
    if (lane == 0) {
      red[(0 * hc + h) * kWarps + warp] = sxx;
      red[(1 * hc + h) * kWarps + warp] = skk;
      red[(2 * hc + h) * kWarps + warp] = sdot;
    }
  }
  __syncthreads();

  // Compute one gate scalar per hc copy.
  if (tid < hc) {
    const int h = tid;
    float sxx = 0.f, skk = 0.f, sdot = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sxx += red[(0 * hc + h) * kWarps + w];
      skk += red[(1 * hc + h) * kWarps + w];
      sdot += red[(2 * hc + h) * kWarps + w];
    }
    const float inv_d = 1.0f / static_cast<float>(dim);
    const float rstd =
        rsqrtf(__fadd_rn(__fmul_rn(sxx, inv_d), p.eps)) * rsqrtf(__fadd_rn(__fmul_rn(skk, inv_d), p.eps));
    const float dot = sdot * rstd * rsqrtf(static_cast<float>(dim));
    // fmaxf(NaN, clamp) returns the clamp, turning a NaN key/weight on an
    // unmasked row into a finite gate; keep NaN like the torch reference.
    const float abs_dot = fabsf(dot);
    const float mag = sqrtf(isnan(abs_dot) ? abs_dot : fmaxf(abs_dot, p.clamp_value));
    const float signed_mag = copysignf(mag, dot);
    gates[h] = 1.0f / (1.0f + expf(-signed_mag));
  }
  __syncthreads();

  // Pass 2: read the shared value row once, add gate * value to every hc copy.
  const bf16_t* vp = p.kv + base_kv + p.hc * dim;
  for (int64_t d = static_cast<int64_t>(tid) * 8; d < dim; d += static_cast<int64_t>(kBlockThreads) * 8) {
    vec_t vv;
    vv.load(vp + d);
    float vf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      vf[i] = cast<float>(vv[i]);
    for (int h = 0; h < hc; ++h) {
      const bf16_t* xs = x_smem + static_cast<int64_t>(h) * dim + d;
      bf16_t* op = p.out + base_x + static_cast<int64_t>(h) * dim + d;
      vec_t xv, ov;
      xv.load(xs);
      if (keep_x) {
        ov = xv;
      } else {
        const float g = gates[h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          ov[i] = cast<bf16_t>(__fadd_rn(cast<float>(xv[i]), __fmul_rn(g, vf[i])));
        }
      }
      ov.store(op);
    }
  }
}

}  // namespace sglang::engram_gate_sail
#endif

namespace sglang {

struct EngramGateSail {
  using Tensor = tvm::ffi::TensorView;
  static void
  run(Tensor x,
      Tensor kv,
      Tensor qw,
      Tensor kw,
      Tensor ids,
      Tensor out,
      const double eps,
      const double clamp_value,
      const int64_t image_token_id) {
#if defined(SGL_DSV4_ENGRAM_GATE_SAIL_FAST_PATH)
    static_assert(SGL_CUDA_ARCH >= 890, "EngramGateSail targets SAIL sm89+");
    using namespace host;
    using namespace engram_gate_sail;
    auto T = SymbolicSize{"tokens"};
    auto HC = SymbolicSize{"hc"};
    auto D = SymbolicSize{"dim"};
    auto Xt = SymbolicSize{"x_t"};
    auto Xh = SymbolicSize{"x_h"};
    auto Kdim = SymbolicSize{"kv_dim"};
    auto Kt = SymbolicSize{"kv_t"};
    auto Qhc = SymbolicSize{"q_hc"};
    auto Qd = SymbolicSize{"q_d"};
    auto Qs = SymbolicSize{"q_s"};
    auto O_t = SymbolicSize{"o_t"};
    auto Oh = SymbolicSize{"o_h"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLGPU>();
    TensorMatcher({T, HC, D})
        .with_strides({Xt, Xh, 1})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(x);
    TensorMatcher({T, Kdim}).with_strides({Kt, 1}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(
        kv);
    TensorMatcher({Qhc, Qd}).with_strides({Qs, 1}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(
        qw);
    TensorMatcher({Qhc, Qd}).with_strides({Qs, 1}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(
        kw);
    TensorMatcher({T, HC, D})
        .with_strides({O_t, Oh, 1})
        .with_dtype<bf16_t>()
        .with_device(dev)
        .ensure_alignment(16)
        .verify(out);
    const int64_t tokens = T.unwrap();
    const int64_t hc = HC.unwrap();
    const int64_t dim = D.unwrap();
    RuntimeCheck(tokens >= 0 && hc > 0 && dim > 0 && dim % 8 == 0, "engram gate invalid shape");
    // Contiguity like torch's: a singleton dimension's stride is irrelevant
    // (e.g. a contiguous [1, hc, dim] slice may carry a larger leading stride).
    RuntimeCheck(
        (hc == 1 || Xh.unwrap() == dim) && (tokens == 1 || Xt.unwrap() == hc * dim),
        "engram gate x must be contiguous [T, hc, dim]");
    RuntimeCheck(
        Kdim.unwrap() == (hc + 1) * dim && (tokens == 1 || Kt.unwrap() == Kdim.unwrap()),
        "engram gate kv must be contiguous [T, (hc + 1) * dim]");
    RuntimeCheck(
        Qhc.unwrap() == hc && Qd.unwrap() == dim && (hc == 1 || Qs.unwrap() == dim),
        "engram gate weights must be contiguous [hc, dim]");
    RuntimeCheck(
        (hc == 1 || Oh.unwrap() == dim) && (tokens == 1 || O_t.unwrap() == hc * dim),
        "engram gate out must be contiguous [T, hc, dim]");
    RuntimeCheck(hc <= 32, "engram gate supports at most 32 hc copies");
    const bool have_ids = ids.numel() > 0;
    int64_t ids_i64 = 0;
    if (have_ids) {
      auto IdT = SymbolicDType{};
      TensorMatcher({T}).with_dtype<int32_t, int64_t>(IdT).with_device(dev).verify(ids);
      ids_i64 = IdT.is_type<int64_t>() ? 1 : 0;
    }
    if (tokens == 0) return;

    constexpr int kBlockThreads = 256;
    constexpr std::size_t kMaxSmemBytes = 240 * 1024;
    const auto max_dynamic_smem =
        std::min<std::size_t>(runtime::get_max_smem_per_block(dev.unwrap().device_id), kMaxSmemBytes);
    const auto x_bytes = ((hc * dim * 2 + 15) / 16) * 16;
    const auto smem_bytes =
        static_cast<size_t>(x_bytes) + static_cast<size_t>(3 * hc * (kBlockThreads / 32) + hc) * sizeof(float);
    RuntimeCheck(smem_bytes <= max_dynamic_smem, "engram gate shared memory budget exceeded");
    const auto params = Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .kv = static_cast<const bf16_t*>(kv.data_ptr()),
        .qw = static_cast<const bf16_t*>(qw.data_ptr()),
        .kw = static_cast<const bf16_t*>(kw.data_ptr()),
        .out = static_cast<bf16_t*>(out.data_ptr()),
        .ids = have_ids ? ids.data_ptr() : nullptr,
        .image_id = image_token_id,
        .dim = dim,
        .hc = hc,
        .eps = static_cast<float>(eps),
        .clamp_value = static_cast<float>(clamp_value),
        .has_ids = have_ids ? 1 : 0,
        .ids_i64 = static_cast<int32_t>(ids_i64),
    };
    if (smem_bytes > 48 * 1024) {
      runtime::set_max_dynamic_smem_per_device<engram_gate_kernel<kBlockThreads>>(dev.unwrap(), max_dynamic_smem);
    }
    LaunchKernel(static_cast<uint32_t>(tokens), kBlockThreads, dev.unwrap(), smem_bytes)(
        engram_gate_kernel<kBlockThreads>, params);
#else
    (void)x;
    (void)kv;
    (void)qw;
    (void)kw;
    (void)ids;
    (void)out;
    (void)eps;
    (void)clamp_value;
    (void)image_token_id;
    host::RuntimeCheck(false, "EngramGateSail requires SAIL SM89+");
#endif
  }
};

}  // namespace sglang

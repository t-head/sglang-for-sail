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

// Fused mHC post (plus optional deferred shared-expert add) and FP32 Engram
// gate for SAIL PPU sm89+: one CTA per token. It computes the bf16 post
// residual in shared memory, then runs the same two-pass gate as
// EngramGateSail, so the post residual is never written to and re-read from
// HBM. Only SAIL SM89+ compiles this route; other platforms keep the separate
// mHC post and Triton gate.

#if defined(SGL_SAIL) && defined(SGL_DSV4_ENGRAM_POST_GATE_SAIL) && SGL_CUDA_ARCH >= 890
#define SGL_DSV4_ENGRAM_POST_GATE_SAIL_FAST_PATH 1
#endif

#if defined(SGL_DSV4_ENGRAM_POST_GATE_SAIL_FAST_PATH)
namespace sglang::engram_post_gate_sail {

using device::AlignedVector;
using vec_t = AlignedVector<bf16_t, 8>;

struct Params {
  const bf16_t* __restrict__ x;
  const bf16_t* __restrict__ y;
  const bf16_t* __restrict__ shared;
  const float* __restrict__ post;
  const float* __restrict__ comb;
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

template <int kBlockThreads, int kHC>
__global__ __launch_bounds__(kBlockThreads) void engram_post_gate_kernel(const __grid_constant__ Params p) {
  using namespace device;
  static_assert(kHC >= 1 && kHC <= 8, "fused Engram post-gate supports up to 8 hc streams");
  const int64_t token = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  constexpr int kWarps = kBlockThreads / 32;
  const int64_t dim = p.dim;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16_t* x_smem = reinterpret_cast<bf16_t*>(smem_raw);
  const int64_t x_bytes = ((dim * kHC * static_cast<int64_t>(sizeof(bf16_t)) + 15) / 16) * 16;
  float* red = reinterpret_cast<float*>(smem_raw + x_bytes);   // [3][kHC][kWarps]
  float* gates = red + 3 * static_cast<size_t>(kHC) * kWarps;  // [kHC]
  float* post_s = gates + kHC;                                 // [kHC]
  float* comb_s = post_s + kHC;                                // [kHC][kHC]

  if (tid < kHC) {
    post_s[tid] = p.post[token * kHC + tid];
  }
  for (int i = tid; i < kHC * kHC; i += kBlockThreads) {
    comb_s[i] = p.comb[token * (kHC * kHC) + i];
  }
  __syncthreads();

  const int64_t base_x = token * static_cast<int64_t>(kHC) * dim;
  const int64_t base_y = token * dim;
  const bool keep_x = p.has_ids && (p.ids_i64 ? (static_cast<const int64_t*>(p.ids)[token] == p.image_id)
                                              : (static_cast<const int32_t*>(p.ids)[token] == p.image_id));

  // Phase 0: compute R' = post * y + sum_j comb[j, h] * R[j] in bf16 and cache
  // it in shared memory. Rounds exactly like mhc_post_tilelang before the gate
  // reads the bf16 residual.
  for (int64_t d = static_cast<int64_t>(tid) * 8; d < dim; d += static_cast<int64_t>(kBlockThreads) * 8) {
    vec_t yv;
    yv.load(p.y + base_y + d);
    float yf[8];
    if (p.shared != nullptr) {
      vec_t sv;
      sv.load(p.shared + base_y + d);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float sum = cast<float>(yv[i]) + cast<float>(sv[i]);
        yf[i] = cast<float>(cast<bf16_t>(sum));
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        yf[i] = cast<float>(yv[i]);
      }
    }
    vec_t rv[kHC];
#pragma unroll
    for (int j = 0; j < kHC; ++j) {
      rv[j].load(p.x + base_x + static_cast<int64_t>(j) * dim + d);
    }
    float acc[kHC][8];
#pragma unroll
    for (int h = 0; h < kHC; ++h) {
      const float post_h = post_s[h];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        acc[h][i] = post_h * yf[i];
      }
#pragma unroll
      for (int j = 0; j < kHC; ++j) {
        const float comb_jh = comb_s[j * kHC + h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          acc[h][i] += comb_jh * cast<float>(rv[j][i]);
        }
      }
    }
#pragma unroll
    for (int h = 0; h < kHC; ++h) {
      vec_t ov;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        ov[i] = cast<bf16_t>(acc[h][i]);
      }
      ov.store(x_smem + static_cast<int64_t>(h) * dim + d);
    }
  }
  __syncthreads();

  // Pass 1: read the cached post residual and key/weights, accumulate sums.
  for (int h = 0; h < kHC; ++h) {
    const bf16_t* xs = x_smem + static_cast<int64_t>(h) * dim;
    const bf16_t* kp = p.kv + token * (kHC + 1) * dim + static_cast<int64_t>(h) * dim;
    const bf16_t* qp = p.qw + static_cast<int64_t>(h) * dim;
    const bf16_t* wp = p.kw + static_cast<int64_t>(h) * dim;
    float sxx = 0.f, skk = 0.f, sdot = 0.f;
    for (int64_t d = static_cast<int64_t>(tid) * 8; d < dim; d += static_cast<int64_t>(kBlockThreads) * 8) {
      vec_t xv, kvv, qv, wv;
      xv.load(xs + d);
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
      red[(0 * kHC + h) * kWarps + warp] = sxx;
      red[(1 * kHC + h) * kWarps + warp] = skk;
      red[(2 * kHC + h) * kWarps + warp] = sdot;
    }
  }
  __syncthreads();

  if (tid < kHC) {
    const int h = tid;
    float sxx = 0.f, skk = 0.f, sdot = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
      sxx += red[(0 * kHC + h) * kWarps + w];
      skk += red[(1 * kHC + h) * kWarps + w];
      sdot += red[(2 * kHC + h) * kWarps + w];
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

  // Pass 2: read the shared value row once and write x' + gate * value.
  const bf16_t* vp = p.kv + token * (kHC + 1) * dim + static_cast<int64_t>(kHC) * dim;
  for (int64_t d = static_cast<int64_t>(tid) * 8; d < dim; d += static_cast<int64_t>(kBlockThreads) * 8) {
    vec_t vv;
    vv.load(vp + d);
    float vf[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      vf[i] = cast<float>(vv[i]);
    for (int h = 0; h < kHC; ++h) {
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

}  // namespace sglang::engram_post_gate_sail
#endif

namespace sglang {

struct EngramPostGateSail {
  using Tensor = tvm::ffi::TensorView;

  static void
  run(Tensor x,
      Tensor y,
      Tensor shared,
      Tensor post,
      Tensor comb,
      Tensor kv,
      Tensor qw,
      Tensor kw,
      Tensor ids,
      Tensor out,
      const double eps,
      const double clamp_value,
      const int64_t image_token_id) {
#if defined(SGL_DSV4_ENGRAM_POST_GATE_SAIL_FAST_PATH)
    static_assert(SGL_CUDA_ARCH >= 890, "EngramPostGateSail targets SAIL sm89+");
    using namespace host;
    using namespace engram_post_gate_sail;
    auto T = SymbolicSize{"tokens"};
    auto HC = SymbolicSize{"hc"};
    auto D = SymbolicSize{"dim"};
    auto Xt = SymbolicSize{"x_t"};
    auto Xh = SymbolicSize{"x_h"};
    auto Yt = SymbolicSize{"y_t"};
    auto Kdim = SymbolicSize{"kv_dim"};
    auto Kt = SymbolicSize{"kv_t"};
    auto Qhc = SymbolicSize{"q_hc"};
    auto Qd = SymbolicSize{"q_d"};
    auto Qs = SymbolicSize{"q_s"};
    auto Pt = SymbolicSize{"p_t"};
    auto Ph = SymbolicSize{"p_h"};
    auto Cp = SymbolicSize{"c_p"};
    auto Cj = SymbolicSize{"c_j"};
    auto Ch = SymbolicSize{"c_h"};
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
    TensorMatcher({T, D}).with_strides({Yt, 1}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(y);
    const bool have_shared = shared.numel() > 0;
    if (have_shared) {
      TensorMatcher({T, D}).with_strides({Yt, 1}).with_dtype<bf16_t>().with_device(dev).ensure_alignment(16).verify(
          shared);
    }
    TensorMatcher({T, HC}).with_strides({Pt, Ph}).with_dtype<float>().with_device(dev).verify(post);
    TensorMatcher({T, HC, HC}).with_strides({Cp, Cj, Ch}).with_dtype<float>().with_device(dev).verify(comb);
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
    RuntimeCheck(tokens >= 0 && hc > 0 && dim > 0 && dim % 8 == 0, "engram post gate invalid shape");
    RuntimeCheck(hc <= 8, "fused engram post gate supports at most 8 hc streams");
    // Contiguity like torch's: a singleton dimension's stride is irrelevant
    // (e.g. a contiguous [1, hc, dim] slice may carry a larger leading stride).
    RuntimeCheck(
        (hc == 1 || Xh.unwrap() == dim) && (tokens == 1 || Xt.unwrap() == hc * dim),
        "engram post gate x must be contiguous [T, hc, dim]");
    RuntimeCheck(tokens == 1 || Yt.unwrap() == dim, "engram post gate y must be contiguous [T, dim]");
    RuntimeCheck(
        (hc == 1 || Ph.unwrap() == 1) && (tokens == 1 || Pt.unwrap() == hc),
        "engram post gate post must be contiguous [T, hc]");
    RuntimeCheck(
        (hc == 1 || (Ch.unwrap() == 1 && Cj.unwrap() == hc)) && (tokens == 1 || Cp.unwrap() == hc * hc),
        "engram post gate comb must be contiguous [T, hc, hc]");
    RuntimeCheck(
        Kdim.unwrap() == (hc + 1) * dim && (tokens == 1 || Kt.unwrap() == Kdim.unwrap()),
        "engram post gate kv must be contiguous [T, (hc + 1) * dim]");
    RuntimeCheck(
        Qhc.unwrap() == hc && Qd.unwrap() == dim && (hc == 1 || Qs.unwrap() == dim),
        "engram post gate weights must be contiguous [hc, dim]");
    RuntimeCheck(
        (hc == 1 || Oh.unwrap() == dim) && (tokens == 1 || O_t.unwrap() == hc * dim),
        "engram post gate out must be contiguous [T, hc, dim]");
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
    const auto smem_bytes = static_cast<size_t>(x_bytes) +
                            static_cast<size_t>(3 * hc * (kBlockThreads / 32) + hc + hc + hc * hc) * sizeof(float);
    RuntimeCheck(smem_bytes <= max_dynamic_smem, "engram post gate shared memory budget exceeded");
    const auto params = Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .y = static_cast<const bf16_t*>(y.data_ptr()),
        .shared = have_shared ? static_cast<const bf16_t*>(shared.data_ptr()) : nullptr,
        .post = static_cast<const float*>(post.data_ptr()),
        .comb = static_cast<const float*>(comb.data_ptr()),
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
    auto launch = [&](auto kernel) {
      LaunchKernel(static_cast<uint32_t>(tokens), kBlockThreads, dev.unwrap(), smem_bytes)(kernel, params);
    };
    switch (hc) {
      case 1:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 1>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 1>);
        break;
      case 2:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 2>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 2>);
        break;
      case 3:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 3>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 3>);
        break;
      case 4:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 4>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 4>);
        break;
      case 5:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 5>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 5>);
        break;
      case 6:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 6>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 6>);
        break;
      case 7:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 7>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 7>);
        break;
      case 8:
        if (smem_bytes > 48 * 1024)
          runtime::set_max_dynamic_smem_per_device<engram_post_gate_kernel<kBlockThreads, 8>>(
              dev.unwrap(), max_dynamic_smem);
        launch(engram_post_gate_kernel<kBlockThreads, 8>);
        break;
      default:
        RuntimeCheck(false, "unsupported hc for fused engram post gate");
        return;
    }
#else
    (void)x;
    (void)y;
    (void)shared;
    (void)post;
    (void)comb;
    (void)kv;
    (void)qw;
    (void)kw;
    (void)ids;
    (void)out;
    (void)eps;
    (void)clamp_value;
    (void)image_token_id;
    host::RuntimeCheck(false, "EngramPostGateSail requires SAIL SM89+");
#endif
  }
};

}  // namespace sglang

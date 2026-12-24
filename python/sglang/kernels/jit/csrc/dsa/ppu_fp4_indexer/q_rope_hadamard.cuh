#pragma once
// Fused Q RoPE, Hadamard, BF16 rounding and MXFP4 conversion.
//
// Bit-exact replication of the installed path:
//   * hadamard: per-thread butterflies (strides 1,2,4) on 8 consecutive
//     elements, then 16-lane xor-butterflies (masks 1,2,4,8) with
//     x = sign*x + other, then bf16(x * scale)   (fast_hadamard_transform)
//   * downcast: per 32-group amax, dequant = amax / 6 (IEEE),
//     exp = (bits + 0x7FFFFF) & 0x7F800000, q = x * (exp ? 1/2^e : 0),
//     cvt.rn.satfinite.e2m1x2 (hi = odd, lo = even), scales packed 4 bytes LE.
//
// Layout: KG_QLANES lanes per 128-element row (default 4 -> 32 elems/lane),
// 256-thread blocks.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda_bf16.h>

#ifndef KG_QSIGN
#define KG_QSIGN 1
#endif
#ifndef KG_QBF2
#define KG_QBF2 1
#endif

#ifndef KG_ROPE_VARIANT
#define KG_ROPE_VARIANT 0
#endif

namespace sglang {
namespace {
namespace kgq {

constexpr int kThreads = 256;

__device__ __forceinline__ uint32_t e2m1x2(float hi, float lo) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("{\n .reg .b8 r;\n cvt.rn.satfinite.e2m1x2.f32 r, %1, %2;\n mov.b32 %0, {r, r, r, r};\n}\n"
      : "=r"(out)
      : "f"(hi), "f"(lo));
  return out & 0xFFu;
#else
  auto sw = [](float v) -> uint32_t {
    const uint32_t u = __float_as_uint(v);
    uint32_t exponents = (u >> 23) & 0xFF;
    const uint32_t mant_orig = u & 0x7FFFFF;
    const bool is_sub = exponents < 127;
    const uint32_t adj = 127 - (exponents + 1);
    const uint32_t mant_pre = 0x400000 | (mant_orig >> 1);
    const uint32_t mant = is_sub ? (adj >= 32 ? 0u : (mant_pre >> adj)) : mant_orig;
    exponents = (exponents > 126 ? exponents : 126) - 126;
    const uint32_t m2 = mant >> 21;
    const uint32_t lsb = (m2 >> 1) & 1;
    const uint32_t guard = m2 & 1;
    const uint32_t sticky = (mant & 0x1FFFFF) != 0;
    const uint32_t inc = guard & (sticky | lsb);
    uint32_t t = (((exponents << 2) | m2) + inc) >> 1;
    t = t < 7 ? t : 7;
    return ((u >> 28) & 0x8) | t;
  };
  return sw(lo) | (sw(hi) << 4);
#endif
}


#ifndef KG_QE4
#define KG_QE4 1
#endif

// v012: four e2m1x2 conversions packed into one 32-bit word (byte k = pair k).
__device__ __forceinline__ uint32_t e2m1x8(float h0, float l0, float h1, float l1, float h2, float l2, float h3, float l3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  uint32_t out;
  asm("{\n .reg .b8 r0, r1, r2, r3;\n"
      " cvt.rn.satfinite.e2m1x2.f32 r0, %1, %2;\n"
      " cvt.rn.satfinite.e2m1x2.f32 r1, %3, %4;\n"
      " cvt.rn.satfinite.e2m1x2.f32 r2, %5, %6;\n"
      " cvt.rn.satfinite.e2m1x2.f32 r3, %7, %8;\n"
      " mov.b32 %0, {r0, r1, r2, r3};\n}\n"
      : "=r"(out)
      : "f"(h0), "f"(l0), "f"(h1), "f"(l1), "f"(h2), "f"(l2), "f"(h3), "f"(l3));
  return out;
#else
  return e2m1x2(h0, l0) | (e2m1x2(h1, l1) << 8) | (e2m1x2(h2, l2) << 16) | (e2m1x2(h3, l3) << 24);
#endif
}

// ---------------------------------------------------------------------------
// v007: RoPE(neox, 64 dims, fp32 cos/sin cache) -> bf16 -> Hadamard(128) ->
// bf16 -> MXFP4.  4 lanes per row; lane l owns element bits {3,4} (= l),
// in-thread j (0..31) owns bits {0,1,2 (j&7), 5,6 (j>>3)}: thread chunk g
// (0..3) holds elements 32g + 8l .. +7 (one 16-byte load each).  Every neox
// pair (i, i+32), i < 32, is (chunk 0, chunk 1) of one thread, so all lanes do
// 8 rope pairs without divergence.  Butterfly stage order stays bit 0 -> 6.
// ---------------------------------------------------------------------------
template <typename PosT>
__global__ void __launch_bounds__(kThreads) kg_q_rope_had_mxfp4_kernel(
    const uint16_t* __restrict__ in, int64_t in_stride, uint32_t heads, const PosT* __restrict__ positions,
    const float* __restrict__ cos_sin, uint32_t* __restrict__ packed, int32_t* __restrict__ scales,
    uint32_t n_rows, float hscale) {
  const uint32_t gtid = blockIdx.x * kThreads + threadIdx.x;
  uint32_t row = gtid >> 2;
  const int l = threadIdx.x & 3;
  const bool valid = row < n_rows;
  if (!valid) row = n_rows - 1;

  const uint32_t tok = row / heads;
  const int64_t pos = static_cast<int64_t>(positions[tok]);
  float x[32];
  {
    const uint4* rp = reinterpret_cast<const uint4*>(in + static_cast<int64_t>(row) * in_stride + l * 8);
    uint4 v[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) v[g] = rp[4 * g];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const uint32_t w[4] = {v[c].x, v[c].y, v[c].z, v[c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        x[c * 8 + 2 * i] = __uint_as_float(w[i] << 16);
        x[c * 8 + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      }
    }
  }
#if KG_ROPE_VARIANT != 9 && KG_ROPE_VARIANT != 8
  {
    const float4* cp = reinterpret_cast<const float4*>(cos_sin + pos * 64 + l * 8);
    const float4* sp = reinterpret_cast<const float4*>(cos_sin + pos * 64 + 32 + l * 8);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      const float4 ca = cp[q];
      const float4 sa = sp[q];
      const float cs[4] = {ca.x, ca.y, ca.z, ca.w};
      const float sn[4] = {sa.x, sa.y, sa.z, sa.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int j = 4 * q + u;
        const float x0 = x[j];
        const float y0 = x[j + 8];
        const float cos_0 = cs[u];
        const float sin_0 = sn[u];
        const float out_x0 = x0 * cos_0 - y0 * sin_0;
        const float out_y0 = x0 * sin_0 + y0 * cos_0;
#if KG_QBF2
        const __nv_bfloat162 h = __floats2bfloat162_rn(out_x0, out_y0);
        const uint32_t hu = *reinterpret_cast<const uint32_t*>(&h);
        x[j] = __uint_as_float(hu << 16);
        x[j + 8] = __uint_as_float(hu & 0xFFFF0000u);
#else
        x[j] = __bfloat162float(__float2bfloat16_rn(out_x0));
        x[j + 8] = __bfloat162float(__float2bfloat16_rn(out_y0));
#endif
      }
    }
  }
#endif
#if KG_ROPE_VARIANT != 8
  // bits 0..2: in-thread strides 1,2,4 within each 8-chunk
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    const int stride = 1 << s;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int lo = j & (stride - 1);
      const int idx = (j - lo) * 2 + lo;
      const float a = x[idx];
      const float b = x[idx + stride];
      x[idx] = __fadd_rn(a, b);
      x[idx + stride] = __fsub_rn(a, b);
    }
  }
  // bits 3,4: lane xor 1, 2
#pragma unroll
  for (int m = 1; m < 4; m <<= 1) {
#if KG_QSIGN
    // v012: sign*x + o as one FFMA (sign = +-1 exact; single rounding == fadd_rn(+-x, o)).
    const float sgn = (l & m) != 0 ? -1.0f : 1.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, x[i], m);
      x[i] = __fmaf_rn(sgn, x[i], o);
    }
#else
    const bool neg = (l & m) != 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float o = __shfl_xor_sync(0xFFFFFFFFu, x[i], m);
      x[i] = __fadd_rn(neg ? -x[i] : x[i], o);
    }
#endif
  }
  // bits 5,6: in-thread strides 8,16
#pragma unroll
  for (int s = 3; s < 5; ++s) {
    const int stride = 1 << s;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int lo = j & (stride - 1);
      const int idx = (j - lo) * 2 + lo;
      const float a = x[idx];
      const float b = x[idx + stride];
      x[idx] = __fadd_rn(a, b);
      x[idx + stride] = __fsub_rn(a, b);
    }
  }
#endif
  float amax[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
#if KG_QBF2
  // v012: paired bf16 rounding (cvt.rn.bf16x2.f32), same rounding per element.
  for (int i = 0; i < 32; i += 2) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(__fmul_rn(x[i], hscale), __fmul_rn(x[i + 1], hscale));
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
    x[i] = __uint_as_float(u << 16);
    x[i + 1] = __uint_as_float(u & 0xFFFF0000u);
    amax[i >> 3] = fmaxf(amax[i >> 3], fmaxf(fabsf(x[i]), fabsf(x[i + 1])));
  }
#else
  for (int i = 0; i < 32; ++i) {
    const float y = __fmul_rn(x[i], hscale);
    x[i] = __bfloat162float(__float2bfloat16_rn(y));
    amax[i >> 3] = fmaxf(amax[i >> 3], fabsf(x[i]));
  }
#endif
  uint32_t sc = 0;
  float qs[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    float a = amax[g];
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, 2));
    const float dq = __fdiv_rn(a, 6.0f);
    const uint32_t e = (__float_as_uint(dq) + 0x007FFFFFu) & 0x7F800000u;
    qs[g] = (e == 0u) ? 0.f : __frcp_rn(__uint_as_float(e));
    sc |= (e >> 23) << (8 * g);
  }
  uint32_t words[4];
#pragma unroll
  for (int g = 0; g < 4; ++g) {
#if KG_QE4
    const int i = g * 8;
    const float q = qs[g];
    words[g] = e2m1x8(__fmul_rn(x[i + 1], q), __fmul_rn(x[i], q), __fmul_rn(x[i + 3], q), __fmul_rn(x[i + 2], q),
                      __fmul_rn(x[i + 5], q), __fmul_rn(x[i + 4], q), __fmul_rn(x[i + 7], q), __fmul_rn(x[i + 6], q));
#else
    uint32_t word = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = g * 8 + 2 * k;
      word |= e2m1x2(__fmul_rn(x[i + 1], qs[g]), __fmul_rn(x[i], qs[g])) << (8 * k);
    }
    words[g] = word;
#endif
  }
  if (valid) {
    // chunk g: elements 32g + 8l .. +7 -> bytes 16g + 4l .. +3 -> word 4g + l
    uint32_t* dst = packed + static_cast<int64_t>(row) * 16 + l;
#pragma unroll
    for (int g = 0; g < 4; ++g) dst[4 * g] = words[g];
    if (l == 0) scales[row] = static_cast<int32_t>(sc);
  }
}

}  // namespace kgq

struct KgQRopeHadMxfp4 {
  static void run(
      const tvm::ffi::TensorView x,          // [N, 128] bf16, row stride R (rows = tokens*heads)
      const tvm::ffi::TensorView positions,  // [T] int64/int32
      const tvm::ffi::TensorView cos_sin,    // [P, 64] fp32
      const tvm::ffi::TensorView packed,     // [N, 64] uint8 contiguous
      const tvm::ffi::TensorView scale,      // [N] int32
      int64_t heads, float hscale) {
    using namespace host;
    auto N = SymbolicSize{"n_rows"};
    auto R = SymbolicSize{"row_stride"};
    auto T = SymbolicSize{"n_tokens"};
    auto device_ = SymbolicDevice{};
    auto id_type = SymbolicDType{};
    device_.set_options<kDLCUDA>();
    TensorMatcher({N, 128}).with_strides({R, 1}).with_dtype<bf16_t>().with_device(device_).ensure_alignment(16).verify(x);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(id_type).with_device(device_).verify(positions);
    TensorMatcher({-1, 64}).with_strides({64, 1}).with_dtype<float>().with_device(device_).ensure_alignment(16).verify(cos_sin);
    TensorMatcher({N, 64}).with_dtype<uint8_t>().with_device(device_).verify(packed);
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(scale);
    const int64_t n = N.unwrap();
    if (n == 0) return;
    RuntimeCheck(heads > 0 && n == T.unwrap() * heads, "rows must be tokens*heads");
    RuntimeCheck(n * 4 < (int64_t(1) << 31), "too many rows");
    const int64_t blocks = (n * 4 + kgq::kThreads - 1) / kgq::kThreads;
    if (id_type.is_type<int64_t>()) {
      LaunchKernel(static_cast<uint32_t>(blocks), kgq::kThreads, device_.unwrap())(
          kgq::kg_q_rope_had_mxfp4_kernel<int64_t>, static_cast<const uint16_t*>(x.data_ptr()),
          static_cast<int64_t>(R.unwrap()), static_cast<uint32_t>(heads), static_cast<const int64_t*>(positions.data_ptr()),
          static_cast<const float*>(cos_sin.data_ptr()), static_cast<uint32_t*>(packed.data_ptr()),
          static_cast<int32_t*>(scale.data_ptr()), static_cast<uint32_t>(n), hscale);
    } else {
      LaunchKernel(static_cast<uint32_t>(blocks), kgq::kThreads, device_.unwrap())(
          kgq::kg_q_rope_had_mxfp4_kernel<int32_t>, static_cast<const uint16_t*>(x.data_ptr()),
          static_cast<int64_t>(R.unwrap()), static_cast<uint32_t>(heads), static_cast<const int32_t*>(positions.data_ptr()),
          static_cast<const float*>(cos_sin.data_ptr()), static_cast<uint32_t*>(packed.data_ptr()),
          static_cast<int32_t*>(scale.data_ptr()), static_cast<uint32_t>(n), hscale);
    }
  }
};

}  // namespace
}  // namespace sglang

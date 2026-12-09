/// \file
/// Fused per-token-group (32) FP8 quantization that writes DeepGEMM's PPU
/// packed-UE8M0 scale-factor layout for the activation side (SFA) directly,
/// replacing per_token_group_quant_8bit_v2 followed by
/// deep_gemm::ppu_reshape_permute_and_pack_ue8m0.
///
/// Packed word layout (must match DeepGEMM host_permute_pack_ue8m0):
///   word(outer, pack, tile, inner) =
///       (outer * packed_sf_k + pack) * 128 + tile * 4 + inner
/// where a token t = outer * 128 + inner * 32 + tile, pack = group / 4, and
/// the four bytes of a word (little endian) are the UE8M0 exponents of groups
/// [pack * 4, pack * 4 + 4). Rows in [num_rows, align(num_rows, 128)) are
/// zero-filled so the launch covers the whole packed tensor.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <limits>

namespace sglang {

namespace {

/// Elements per quantization group.
constexpr uint32_t kGroupSize = 32;
/// Lanes cooperating on one group; each lane handles 16 elements (32 bytes).
constexpr uint32_t kLanesPerGroup = kGroupSize / 16;
constexpr uint32_t kElemsPerLane = kGroupSize / kLanesPerGroup;
/// Group exponents packed into one int32 of the scale tensor.
constexpr uint32_t kGroupsPerWord = 4;
/// DeepGEMM packs scales in 128-token tiles: t = outer * 128 + inner * 32 + tile.
constexpr uint32_t kTokenTile = 128;
constexpr uint32_t kTokensPerInner = 32;
/// Sub-group work items per thread block.
constexpr uint32_t kSubwarpsPerBlock = 16;
/// Absmax floor, equal to the v2 kernel's default eps.
constexpr float kAbsMaxFloor = 1e-10f;

/// \brief Max over the kLanesPerGroup contiguous lanes of one quantization group.
SGL_DEVICE float group_reduce_max(float val) {
  constexpr device::warp::mask_t kSub = (device::warp::mask_t{1} << kLanesPerGroup) - 1;
  const device::warp::mask_t mask = kSub << (kLanesPerGroup * ((threadIdx.x % 32) / kLanesPerGroup));
  return device::warp::reduce_max<kLanesPerGroup>(val, mask);
}

/// \brief Quantize one token to FP8-E4M3 with power-of-two UE8M0 scales.
///
/// One subwarp (kLanesPerGroup threads) owns one (token, group) pair. The grid
/// covers align(num_rows, 128) tokens; tokens past \p num_rows only contribute
/// zero scale bytes.
///
/// \tparam T 16-bit activation type (bf16 or fp16).
template <typename T, bool GroupedInput>
__global__ void per_token_group_quant_packed_sfa_kernel(
    const T* __restrict__ input,
    fp8_e4m3_t* __restrict__ output_q,
    uint32_t* __restrict__ output_s,
    const uint32_t num_rows,
    const uint32_t num_groups,
    const uint32_t packed_sf_k) {
  static_assert(sizeof(T) == 2, "only 16-bit input dtypes are supported");
  static_assert(kElemsPerLane * sizeof(T) == 32, "each lane must load 32 bytes");

  const uint32_t subwarp_id = blockIdx.x * kSubwarpsPerBlock + threadIdx.x / kLanesPerGroup;
  const uint32_t lane_id = threadIdx.x % kLanesPerGroup;
  const uint32_t token_idx = subwarp_id / num_groups;
  const uint32_t group_idx = subwarp_id - token_idx * num_groups;

  const uint64_t word =
      (static_cast<uint64_t>(token_idx / kTokenTile) * packed_sf_k + group_idx / kGroupsPerWord) * kTokenTile +
      (token_idx % kTokensPerInner) * kGroupsPerWord + (token_idx / kTokensPerInner) % kGroupsPerWord;
  const uint32_t pack_idx = group_idx % kGroupsPerWord;
  uint8_t* scale_byte = reinterpret_cast<uint8_t*>(output_s) + word * sizeof(uint32_t) + pack_idx;

  if (lane_id == 0) {
    // Unconditional zero first: covers the pad rows and the unused tail bytes
    // of the last word, and is overwritten below for real rows. Returning
    // early on the pad path instead makes the PPU compiler slow the whole
    // kernel down ~6x, so the store stays unconditional.
    *scale_byte = 0;
    if (group_idx + 1 == num_groups) {
      for (uint32_t b = pack_idx + 1; b < kGroupsPerWord; ++b)
        *(scale_byte + (b - pack_idx)) = 0;
    }
  }
  if (token_idx >= num_rows) return;

  const uint32_t group_offset = (token_idx * num_groups + group_idx) * kGroupSize;
  const uint32_t lane_offset = group_offset + lane_id * kElemsPerLane;

  constexpr uint32_t kInputInt4s = kElemsPerLane * sizeof(T) / sizeof(int4);
  int4 input_buf[kInputInt4s];
  T* input_vec = reinterpret_cast<T*>(input_buf);
  // WO_A stores [8, M, 1024]. Read its group directly while keeping the
  // destination token-major for WO_B. Each 32-element group stays contiguous.
  uint32_t input_offset = lane_offset;
  if constexpr (GroupedInput) {
    constexpr uint32_t width = 1024;
    const uint32_t col = group_idx * kGroupSize + lane_id * kElemsPerLane;
    input_offset = ((col / width) * num_rows + token_idx) * width + col % width;
  }
  const auto* input_int4 = reinterpret_cast<const int4*>(input + input_offset);
#pragma unroll
  for (uint32_t j = 0; j < kInputInt4s; ++j)
    input_buf[j] = input_int4[j];

  float local_absmax = kAbsMaxFloor;
#pragma unroll
  for (uint32_t j = 0; j < kElemsPerLane; ++j) {
    local_absmax = fmaxf(local_absmax, fabsf(static_cast<float>(input_vec[j])));
  }
  local_absmax = group_reduce_max(local_absmax);

  // Round the scale up to a power of two (UE8M0) and quantize with that
  // rounded scale, exactly like the v2 SCALE_UE8M0 path.
  const int32_t scale_exp = deepseek_v4::fp8::cast_to_ue8m0(local_absmax * (1.0f / 448.0f));
  const float quant_scale = deepseek_v4::fp8::inv_scale_ue8m0(scale_exp);
  if (lane_id == 0) *scale_byte = static_cast<uint8_t>(scale_exp);

  int4 output_buf;
  static_assert(kElemsPerLane == sizeof(int4), "one lane must store exactly one int4");
  auto* output_pairs = reinterpret_cast<__nv_fp8x2_storage_t*>(&output_buf);
#pragma unroll
  for (uint32_t j = 0; j < kElemsPerLane; j += 2) {
    float2 values = {
        static_cast<float>(input_vec[j]) * quant_scale,
        static_cast<float>(input_vec[j + 1]) * quant_scale,
    };
    values.x = fminf(fmaxf(values.x, -448.0f), 448.0f);
    values.y = fminf(fmaxf(values.y, -448.0f), 448.0f);
    output_pairs[j / 2] = __nv_cvt_float2_to_fp8x2(values, __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<int4*>(output_q + lane_offset) = output_buf;
}

}  // namespace

/// \brief Fused per-token-group FP8 quantization into packed UE8M0 scales.
///
/// Quantizes every group of 32 activation elements to FP8-E4M3 and stores the
/// per-group UE8M0 exponents in DeepGEMM's PPU packed SFA layout, which is what
/// ppu_reshape_permute_and_pack_ue8m0 produces after per_token_group_quant.
///
/// \param input    (mn, k) 16-bit activations, contiguous, k a multiple of 32.
/// \param output_q (mn, k) FP8-E4M3 quantized activations.
/// \param output_s (align(mn, 128), ceil(ceil(k / 32) / 4)) int32 packed scales;
///                 rows in [mn, align(mn, 128)) are written as zero.
template <typename T, bool GroupedInput>
void per_token_group_quant_fp8_packed_ue8m0(
    tvm::ffi::TensorView input, tvm::ffi::TensorView output_q, tvm::ffi::TensorView output_s) {
  using namespace host;

  auto mn = SymbolicSize{"mn"};
  auto k = SymbolicSize{"k"};
  auto device = SymbolicDevice{};
  device.set_options<kDLCUDA>();

  TensorMatcher({mn, k}).with_dtype<T>().with_device(device).ensure_alignment(16).verify(input);
  const int64_t num_rows = mn.unwrap();
  const int64_t hidden = k.unwrap();
  CHECK_HOST(hidden % kGroupSize == 0)  //
      << "k must be a multiple of " << kGroupSize << ", got " << hidden;

  if constexpr (GroupedInput) {
    CHECK_HOST(hidden == 8192 && num_rows <= 192) << "Unexpected WO_A layout";
  }
  const int64_t num_groups = hidden / kGroupSize;
  const int64_t packed_sf_k = div_ceil(num_groups, static_cast<int64_t>(kGroupsPerWord));
  const int64_t aligned_rows = div_ceil(num_rows, static_cast<int64_t>(kTokenTile)) * kTokenTile;

  TensorMatcher({num_rows, hidden}).with_dtype<fp8_e4m3_t>().with_device(device).verify(output_q);
  TensorMatcher({aligned_rows, packed_sf_k}).with_dtype<int32_t>().with_device(device).verify(output_s);

  if (num_rows == 0) return;

  const int64_t total_subwarps = aligned_rows * num_groups;
  const int64_t num_blocks = div_ceil(total_subwarps, static_cast<int64_t>(kSubwarpsPerBlock));
  CHECK_HOST(num_blocks <= std::numeric_limits<uint32_t>::max())  //
      << "grid too large: " << num_blocks << " blocks";

  LaunchKernel(static_cast<uint32_t>(num_blocks), kSubwarpsPerBlock * kLanesPerGroup, device.unwrap())(
      per_token_group_quant_packed_sfa_kernel<T, GroupedInput>,
      static_cast<const T*>(input.data_ptr()),
      static_cast<fp8_e4m3_t*>(output_q.data_ptr()),
      reinterpret_cast<uint32_t*>(output_s.data_ptr()),
      static_cast<uint32_t>(num_rows),
      static_cast<uint32_t>(num_groups),
      static_cast<uint32_t>(packed_sf_k));
}

}  // namespace sglang

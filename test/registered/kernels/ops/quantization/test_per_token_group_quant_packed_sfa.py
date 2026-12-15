"""Tests for the fused group-32 FP8 quant that emits DeepGEMM packed UE8M0 scales."""

import pytest
import torch

from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
    sglang_per_token_group_quant_fp8_packed_ue8m0,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

dev = "cuda"
GROUP = 32


@pytest.fixture(autouse=True)
def _require_ppu_sm90():
    from sglang.srt.utils import get_device_sm, is_sail

    if not is_sail() or get_device_sm() != 90:
        pytest.skip("PPU SM90 packed UE8M0 SFA only")


def _reference(x):
    import deep_gemm

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    mn, k = x.shape
    x_q, x_sf = sglang_per_token_group_quant_fp8(x, GROUP, scale_ue8m0=True)
    return x_q, deep_gemm.transform_sf_into_required_layout(x_sf, mn, k, (1, GROUP))


@pytest.mark.parametrize(
    "mn,k",
    [(1, 5120), (60, 576), (60, 5120), (128, 2048), (777, 1280)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_matches_quant_plus_deepgemm_pack(mn, k, dtype):
    import deep_gemm

    torch.manual_seed(mn * 1000 + k)
    x = torch.randn(mn, k, device=dev, dtype=dtype)

    x_q, x_s = sglang_per_token_group_quant_fp8_packed_ue8m0(x)
    ref_q, ref_s = _reference(x)

    packed_sf_k = (k // GROUP + 3) // 4
    assert x_q.shape == (mn, k) and x_q.dtype == torch.float8_e4m3fn
    assert x_s.shape == ((mn + 127) // 128 * 128, packed_sf_k)
    assert x_s.dtype == torch.int32 and x_s.is_contiguous()

    assert torch.equal(x_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(x_s, ref_s.contiguous())
    # The GEMM side must take the passthrough, not repack.
    assert deep_gemm.transform_sf_into_required_layout(x_s, mn, k, (1, GROUP)) is x_s


@pytest.mark.parametrize(
    "mn,n,k", [(60, 1152, 5120), (60, 5120, 576), (128, 5120, 2048)]
)
def test_gemm_matches_float_scale_path(mn, n, k):
    """Packed int32 As must give the same GEMM as the fp32-scale production path."""
    import deep_gemm

    from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_deepgemm
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    torch.manual_seed(mn * 1000 + n + k)
    x = torch.randn(mn, k, device=dev, dtype=torch.bfloat16)
    w_q = torch.randn(n, k, device=dev, dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    # DeepGEMM shifts the fp32 exponent to cast scales to UE8M0, so weight
    # scales must be exact powers of two (the prepack path asserts this too).
    w_sf = torch.exp2(
        torch.randint(-8, 0, (n // GROUP, k // GROUP), device=dev).float()
    )
    w_packed = deep_gemm.transform_sf_into_required_layout(
        w_sf, n, k, (1, GROUP, GROUP), is_sfa=False
    )

    x_q, x_s = sglang_per_token_group_quant_fp8_packed_ue8m0(x)
    ref_q, ref_sf = sglang_per_token_group_quant_fp8(x, GROUP, scale_ue8m0=True)

    out_fused = w8a8_block_fp8_matmul_deepgemm(
        x_q, w_q, x_s, w_packed, [GROUP, GROUP], torch.bfloat16
    )
    out_ref = w8a8_block_fp8_matmul_deepgemm(
        ref_q, w_q, ref_sf, w_packed, [GROUP, GROUP], torch.bfloat16
    )
    torch.testing.assert_close(out_fused, out_ref, rtol=0, atol=0)


def test_empty_input():
    x = torch.empty(0, 5120, device=dev, dtype=torch.bfloat16)
    x_q, x_s = sglang_per_token_group_quant_fp8_packed_ue8m0(x)
    assert x_q.shape == (0, 5120)
    assert x_s.shape == (0, 40)

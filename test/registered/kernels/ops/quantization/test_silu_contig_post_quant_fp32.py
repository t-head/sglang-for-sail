"""FP32 column-major scale & NaN parity tests for silu_and_mul_contig_post_quant."""

import sys

import pytest
import torch

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.activation.silu_and_mul_clamp import (
    silu_and_mul_contig_post_quant,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
    fp8_dtype,
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_ppu_ci(est_time=30, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or get_device_sm() < 89,
    reason="Test requires CUDA SM 89 or higher",
)

_GROUP_SIZE = 128


@pytest.mark.parametrize("hidden", [256, 512, 2048])
@pytest.mark.parametrize("num_tokens", [0, 1, 7, 16, 257])
@pytest.mark.parametrize("swiglu_limit", [None, 10.0])
@pytest.mark.parametrize("scale_tma_aligned", [False, True])
def test_silu_contig_post_quant_fp32_col_major(
    hidden, num_tokens, swiglu_limit, scale_tma_aligned
):
    """Transposed (col-major) FP32 scales match row-major bit-for-bit."""
    torch.manual_seed(303 + hidden + num_tokens)
    x = torch.randn(num_tokens, hidden * 2, device="cuda", dtype=torch.bfloat16) * 4.0
    if num_tokens > 0:
        x[0].zero_()

    q_cm = torch.empty(num_tokens, hidden, device="cuda", dtype=fp8_dtype)
    s_cm = create_per_token_group_quant_fp8_output_scale(
        x_shape=(num_tokens, hidden),
        device="cuda",
        group_size=_GROUP_SIZE,
        column_major_scales=True,
        scale_tma_aligned=scale_tma_aligned,
        scale_ue8m0=False,
    )
    silu_and_mul_contig_post_quant(
        x,
        q_cm,
        s_cm,
        quant_group_size=_GROUP_SIZE,
        scale_ue8m0=False,
        transposed=True,
        swiglu_limit=swiglu_limit,
    )

    q_rm = torch.empty_like(q_cm)
    s_rm = torch.empty(
        num_tokens, hidden // _GROUP_SIZE, device="cuda", dtype=torch.float32
    )
    silu_and_mul_contig_post_quant(
        x,
        q_rm,
        s_rm,
        quant_group_size=_GROUP_SIZE,
        scale_ue8m0=False,
        transposed=False,
        swiglu_limit=swiglu_limit,
    )
    torch.cuda.synchronize()

    assert s_cm.dtype == torch.float32
    assert s_cm.shape == (num_tokens, hidden // _GROUP_SIZE)
    assert s_cm.stride(0) == 1
    assert torch.equal(q_cm.view(torch.uint8), q_rm.view(torch.uint8))
    assert torch.equal(s_cm, s_rm)


@pytest.mark.parametrize("transposed", [False, True])
def test_silu_contig_post_quant_fp32_unclamped_preserves_nan(transposed):
    """Unclamped FP32-scale fused SiLU+quant preserves NaNs like the unfused path."""
    torch.manual_seed(404)
    num_tokens, hidden = 9, 512
    x = torch.randn(num_tokens, hidden * 2, device="cuda", dtype=torch.bfloat16) * 2.0
    # All-NaN group, single NaN in gate, single NaN in up, and NaN in last element.
    x[0, :_GROUP_SIZE] = float("nan")
    x[2, 130] = float("nan")
    x[4, hidden + 260] = float("nan")
    x[8, -1] = float("nan")

    unfused_act = silu_and_mul(x)
    q_ref, _ = sglang_per_token_group_quant_fp8(
        unfused_act,
        _GROUP_SIZE,
        column_major_scales=transposed,
        scale_tma_aligned=False,
        scale_ue8m0=False,
    )

    q_fused = torch.empty(num_tokens, hidden, device="cuda", dtype=fp8_dtype)
    if transposed:
        s_fused = create_per_token_group_quant_fp8_output_scale(
            x_shape=(num_tokens, hidden),
            device="cuda",
            group_size=_GROUP_SIZE,
            column_major_scales=True,
            scale_tma_aligned=False,
            scale_ue8m0=False,
        )
    else:
        s_fused = torch.empty(
            num_tokens, hidden // _GROUP_SIZE, device="cuda", dtype=torch.float32
        )

    silu_and_mul_contig_post_quant(
        x,
        q_fused,
        s_fused,
        quant_group_size=_GROUP_SIZE,
        scale_ue8m0=False,
        transposed=transposed,
        swiglu_limit=None,
    )
    torch.cuda.synchronize()

    expected_nan = torch.isnan(q_ref.float())
    assert expected_nan.any(), "unfused reference must contain NaNs"
    assert torch.equal(torch.isnan(q_fused.float()), expected_nan), (
        "unclamped FP32-scale fused SiLU+quant NaN positions differ from unfused path"
    )
    assert not torch.isnan(s_fused).any(), "FP32 scales must remain finite"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))

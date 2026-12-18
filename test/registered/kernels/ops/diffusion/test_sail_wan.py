# SPDX-License-Identifier: Apache-2.0
"""Check the rounding and layout contracts of Wan's PPU fast paths."""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion import merge_ring_pair, sail_bf16_linear
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@pytest.mark.parametrize("seq,heads", [(17, 5), (189, 20)])
def test_merge_ring_pair(seq, heads):
    # Unequal sequence/head strides, non-contiguous outputs, partial final tile.
    torch.manual_seed(123)
    a, b = [
        torch.randn(2, heads, seq, 128, device="cuda", dtype=torch.bfloat16).transpose(
            1, 2
        )
        for _ in range(2)
    ]
    la, lb = [torch.randn(2, heads, seq, device="cuda") * 8 for _ in range(2)]
    w = torch.sigmoid(lb - la).transpose(1, 2).unsqueeze(-1)
    expected = (a.float() - w * (a.float() - b.float())).bfloat16()
    actual = merge_ring_pair(a, la, b, lb)
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not is_sail(), reason="Requires PPU DeepGEMM")
def test_wan_linear_bias_rounding():
    torch.manual_seed(42)
    x = torch.randn(1, 1025, 5120, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(5120, 5120, device="cuda", dtype=x.dtype)
    bias = torch.randn(5120, device="cuda", dtype=x.dtype)
    # An intermediate BF16 rounding before adding the bias changes these values.
    expected = F.linear(x, weight, bias)
    torch.testing.assert_close(
        sail_bf16_linear(x, weight, bias), expected, rtol=0, atol=0
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

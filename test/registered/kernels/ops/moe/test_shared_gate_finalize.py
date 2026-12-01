"""Shared-expert sigmoid/gate/add preserves eager BF16 rounding."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci, register_ppu_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")
# backend-specific: PPU Triton BF16 sigmoid/product rounding in MegaMoE finalization.
register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@cuda
@pytest.mark.parametrize("rows", [0, 1, 2, 8, 21, 32, 64])
def test_shared_gate_finalize_bf16_rounding(rows):
    from sglang.kernels.ops.moe.shared_gate_finalize import sigmoid_gate_mul_add_bf16

    main, shared = [
        torch.randn(rows, 2560, device="cuda", dtype=torch.bfloat16) for _ in range(2)
    ]
    gate = torch.randn(rows, 1, device="cuda", dtype=torch.bfloat16)
    ref = main + torch.sigmoid(gate) * shared
    actual = sigmoid_gate_mul_add_bf16(main.clone(), shared, gate)
    torch.testing.assert_close(actual, ref, rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

"""Warmup memory and masked return contracts for the upstream SAIL API."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.sail.deep_gemm import entrypoint
from sglang.srt.hardware_backend.sail.deep_gemm.kernel_types import (
    SailDeepGemmKernelType,
)
from sglang.srt.hardware_backend.sail.deep_gemm.memory import sail_memory_requirement
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestWarmupMemory(CustomTestCase):
    def test_budget_covers_sail_kernels(self):
        for kernel in SailDeepGemmKernelType:
            with self.subTest(kernel=kernel):
                small = sail_memory_requirement(kernel, 9, 192, 256, 3)
                large = sail_memory_requirement(kernel, 16384, 4096, 7168, 32)
                self.assertGreater(small, 0)
                self.assertGreater(large, small)

    def test_fp4_budget_includes_rhs_scale_preprocessing(self):
        # The packed K dimension is counted in bytes. Both copies of the
        # RHS scale tensor must fit during preprocessing.
        m, n, k, groups = 2048, 4096, 7168, 32
        kernel = SailDeepGemmKernelType.GROUPED_GEMM_NT_F4F4BF16_FUSED
        budget = sail_memory_requirement(kernel, m, n, k, groups) * (1 << 30)
        packed = (m + groups * n) * k
        scales = (m + 2 * groups * n) * (k // 32) * 2
        self.assertGreaterEqual(budget, packed + scales)

    def test_masked_wrapper_returns_overlap_metadata(self):
        # The upstream SAIL masked INT8 API takes INT8 weights.
        lhs = (torch.empty(2, 3, 8, dtype=torch.int8), torch.empty(2, 3, 1))
        rhs = (torch.empty(2, 16, 8, dtype=torch.int8), torch.empty(2, 16, 1))
        out = torch.empty(2, 3, 16, dtype=torch.bfloat16)
        masked_m = torch.zeros(2, dtype=torch.int32)
        kernel = Mock(return_value=(64, 7))
        with (
            patch.object(entrypoint, "_is_sail", True),
            patch.object(
                entrypoint,
                "deep_gemm",
                SimpleNamespace(m_grouped_gemm_int8_int8_bf16_nt_masked=kernel),
                create=True,
            ),
            patch.object(
                entrypoint.compile_utils,
                "deep_gemm_execution_hook",
                return_value=nullcontext(),
            ),
        ):
            result = entrypoint.grouped_gemm_nt_i8i8bf16_masked(
                lhs, rhs, out, masked_m, expected_m=3
            )
        self.assertEqual(result, (64, 7))


if __name__ == "__main__":
    unittest.main()

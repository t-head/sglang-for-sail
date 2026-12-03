"""CPU guard tests for the fast paged DSA dequant entry.

Owner-approved review fix (same as the v1.0.0 migration line): the fast
entry must reject wrong dtype, non-128 group sizes, and out tensors on
a foreign device before any kernel launch, mirroring the checks the
sibling entries already have.

No GPU work is launched: every assertion trips before the Triton kernel
call.
"""

import unittest

import torch

from sglang.kernels.ops.attention.dsa import dequant_k_cache as dkc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


def _contiguous_cache():
    return torch.zeros((2, 3, 512), dtype=FP8)


class TestFastEntryGuards(CustomTestCase):
    def test_uint8_cache_rejected_before_any_load(self):
        cache = torch.zeros((2, 3, 512), dtype=torch.uint8)
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(cache, torch.arange(6))

    def test_non_128_group_size_rejected(self):
        cache = _contiguous_cache()
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(
                cache, torch.arange(6), group_size=256
            )

    def test_out_on_foreign_device_rejected(self):
        cache = torch.zeros((2, 3, 512), dtype=FP8, device="meta")
        page_table = torch.zeros((6,), dtype=torch.int64, device="meta")
        out = torch.zeros((6, 512), dtype=torch.bfloat16)
        with self.assertRaises(AssertionError):
            dkc.dequantize_k_cache_paged_fast_dsa(cache, page_table, out=out)


if __name__ == "__main__":
    unittest.main(verbosity=2)

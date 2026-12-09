"""Numerical and bank-write checks for the SAIL SM8x attention residual."""

import unittest

import torch

from sglang.kernels.ops.attention.attn_res_sail import attn_res_fused_sm8x
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


class TestSailAttentionResidual(CustomTestCase):
    def test_prefix_rounding_and_bank_snapshot(self):
        eps = 1e-6
        gen = torch.Generator(device="cuda").manual_seed(17)

        def bf16(*shape):
            return torch.randn(shape, generator=gen, device="cuda").bfloat16()

        cw = bf16(7168) * 7168**-0.5
        weight = 1 + bf16(7168) * 0.1
        for rows, nvb, add, write in (
            (1, 0, False, True),
            (17, 4, True, True),
            (17, 4, False, False),
            (257, 8, True, False),
        ):
            with self.subTest(rows=rows, nvb=nvb, add=add, write=write):
                prefix = bf16(rows, 7168)
                prefix_before = prefix.clone()
                delta = bf16(rows, 7168) if add else None
                bank = bf16(rows, 9, 7168)
                bank_before = bank.clone()
                actual, updated = attn_res_fused_sm8x(
                    prefix, bank, nvb, cw, weight, eps, delta, write
                )
                expected_prefix = prefix + delta if add else prefix
                values = torch.cat(
                    [bank_before[:, :nvb], expected_prefix[:, None, :]], dim=1
                ).float()
                scores = (values * cw.float()).sum(-1) * torch.rsqrt(
                    values.square().mean(-1) + eps
                )
                mixed = (scores.softmax(-1)[..., None] * values).sum(1)
                expected = (
                    mixed
                    * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + eps)
                    * weight.float()
                )
                torch.testing.assert_close(
                    actual.float(), expected, rtol=2e-2, atol=4e-2
                )
                torch.testing.assert_close(updated, expected_prefix, rtol=0, atol=0)
                torch.testing.assert_close(prefix, prefix_before, rtol=0, atol=0)
                if not add:
                    self.assertIs(updated, prefix)
                if write:
                    bank_before[:, nvb].copy_(expected_prefix)
                torch.testing.assert_close(bank, bank_before, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

"""Check BF16 MoE routes and output around the optional 8192-row boundary."""

import unittest
from unittest.mock import patch

import torch
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=180, suite="stage-a-test-1-gpu-ppu")


@unittest.skipUnless(
    torch.cuda.is_available() and is_sail() and get_device_sm() == 89,
    "requires an M890 PPU with DeepGEMM",
)
class TestPpuDeepGemmBf16Exact8192(CustomTestCase):
    def test_bf16_boundary_dispatch_and_output(self):
        from sglang.srt.environ import envs
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils
        from sglang.srt.layers.moe.moe_runner import ppu_deepgemm_moe as moe

        torch.manual_seed(470)
        experts, hidden_size, intermediate_size = 8, 256, 256
        with (
            torch.inference_mode(),
            patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False),
            envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
        ):
            w1 = (
                torch.randn(
                    (experts, 2 * intermediate_size, hidden_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                / hidden_size**0.5
            )
            w2 = (
                torch.randn(
                    (experts, hidden_size, intermediate_size),
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                / intermediate_size**0.5
            )

            for rows in (8191, 8192, 8193):
                with self.subTest(rows=rows):
                    hidden = torch.randn(
                        (rows, hidden_size), device="cuda", dtype=torch.bfloat16
                    )
                    topk_ids = (
                        torch.arange(rows * 2, device="cuda", dtype=torch.int32)
                        .reshape(rows, 2)
                        .remainder(experts)
                    )
                    topk_weights = torch.full(
                        (rows, 2), 0.5, device="cuda", dtype=torch.float32
                    )
                    outputs = []
                    for guard in (False, True):
                        output = torch.empty_like(hidden)
                        with (
                            envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED_BF16_8192_ONLY.override(
                                guard
                            ),
                            patch.object(
                                moe,
                                "grouped_gemm_nt_bf16bf16bf16_fused",
                                wraps=moe.grouped_gemm_nt_bf16bf16bf16_fused,
                            ) as fused,
                            patch.object(
                                moe,
                                "deepgemm_moe_permute",
                                wraps=moe.deepgemm_moe_permute,
                            ) as permute,
                        ):
                            moe.deep_moe_impl_fused(
                                hidden,
                                w1,
                                w2,
                                None,
                                None,
                                topk_weights,
                                topk_ids,
                                out_hidden_states=output,
                            )
                            self.assertEqual(
                                fused.call_count, int(not guard or rows == 8192)
                            )
                            self.assertEqual(
                                permute.call_count, int(guard and rows != 8192)
                            )
                        outputs.append(output)

                    reference, actual = outputs
                    self.assertTrue(torch.isfinite(actual).all().item())
                    delta = (actual.float() - reference.float()).norm()
                    relative_l2 = delta / reference.float().norm().clamp_min(1e-12)
                    self.assertLess(relative_l2.item(), 0.005)


if __name__ == "__main__":
    unittest.main()

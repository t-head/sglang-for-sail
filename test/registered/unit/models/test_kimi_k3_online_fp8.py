"""Unit tests for Kimi K3 fused-path interactions with online channel-wise FP8."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.models.kimi_k3 import KimiK3DeltaAttention, KimiK3MoE
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestKimiK3OnlineFp8Fusions(CustomTestCase):
    def test_moe_merge_front_weights_skips_fp8_shared_projections(self):
        for fp8_gate_up, fp8_down in ((True, False), (False, True)):
            with self.subTest(fp8_gate_up=fp8_gate_up, fp8_down=fp8_down):
                moe = SimpleNamespace(
                    use_latent_moe=True,
                    shared_experts=SimpleNamespace(
                        gate_up_proj=SimpleNamespace(
                            quant_method=SimpleNamespace(
                                is_online_channelwise_fp8=fp8_gate_up
                            ),
                            weight=torch.zeros((4, 4), dtype=torch.bfloat16),
                        ),
                        down_proj=SimpleNamespace(
                            quant_method=SimpleNamespace(
                                is_online_channelwise_fp8=fp8_down
                            ),
                            weight=torch.zeros((4, 4), dtype=torch.bfloat16),
                        ),
                    ),
                    gate=SimpleNamespace(
                        weight=torch.zeros((4, 4), dtype=torch.bfloat16)
                    ),
                    routed_expert_down_proj=SimpleNamespace(
                        weight=torch.zeros((4, 4), dtype=torch.bfloat16)
                    ),
                    _front_w=None,
                )
                with (
                    override_platform(is_cuda=True, is_sail=True),
                    patch(
                        "sglang.srt.models.kimi_k3.get_moe_a2a_backend",
                        return_value=SimpleNamespace(is_none=lambda: True),
                    ),
                    patch(
                        "sglang.srt.models.kimi_k3._merge_weights_as_views"
                    ) as merge_mock,
                ):
                    KimiK3MoE._merge_front_weights(moe)
                    merge_mock.assert_not_called()
                    self.assertIsNone(moe._front_w)

    def test_delta_attn_merge_bfa_keeps_fa_b_merged_when_qkvg_is_online_fp8(self):
        attn = SimpleNamespace(
            use_full_rank_gate=True,
            use_fused_input_projection=True,
            _bfa_uses_block_fp8=False,
            _bfa_uses_mxfp8=False,
            fused_qkvg_proj=SimpleNamespace(
                quant_method=SimpleNamespace(is_online_channelwise_fp8=True),
                weight=nn.Parameter(torch.zeros((64, 16), dtype=torch.float8_e4m3fn)),
            ),
            f_a_proj=SimpleNamespace(
                weight=nn.Parameter(torch.randn((8, 16), dtype=torch.bfloat16))
            ),
            b_proj=SimpleNamespace(
                weight=nn.Parameter(torch.randn((4, 16), dtype=torch.bfloat16))
            ),
            f_b_proj=SimpleNamespace(
                weight=nn.Parameter(torch.randn((8, 8), dtype=torch.bfloat16))
            ),
            _bfa_w=None,
            _bfa_f_b_w=None,
            _bfa_fa_size=0,
            _bfa_b_size=0,
            _bfa_includes_qkvg=True,
            _merge_scaled_bfa_weights=lambda: (_ for _ in ()).throw(
                AssertionError("should not call _merge_scaled_bfa_weights")
            ),
        )
        with (
            patch("sglang.srt.models.kimi_k3._is_npu", False),
            patch("sglang.srt.models.kimi_k3._is_hip", False),
            override_platform(device_sm=90, is_sail=True),
        ):
            KimiK3DeltaAttention._merge_bfa_weights(attn)

        self.assertFalse(attn._bfa_includes_qkvg)
        self.assertIsNotNone(attn._bfa_w)
        # f_a (8) + b (4) = 12, padded to multiple of 8 -> 16 rows.
        self.assertEqual(tuple(attn._bfa_w.shape), (16, 16))
        self.assertEqual(attn._bfa_fa_size, 8)
        self.assertEqual(attn._bfa_b_size, 4)
        self.assertIs(attn._bfa_f_b_w, attn.f_b_proj.weight)


if __name__ == "__main__":
    unittest.main()

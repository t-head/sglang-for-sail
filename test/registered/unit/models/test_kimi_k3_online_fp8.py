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

    def test_latent_norm_up_proj_fuses_online_fp8_and_falls_back_cleanly(self):
        norm_weight = torch.ones(32, dtype=torch.bfloat16)

        class _Norm(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(norm_weight.clone())
                self.variance_epsilon = 1e-6

            def forward(self, x):
                xf = x.float()
                inv = torch.rsqrt(
                    (xf * xf).mean(dim=-1, keepdim=True) + self.variance_epsilon
                )
                return (xf * inv * self.weight.float()).to(x.dtype)

        norm = _Norm()
        w_bf16 = torch.randn(64, 32, dtype=torch.bfloat16) * 0.05
        bias_t = torch.randn(64, dtype=torch.bfloat16) * 0.01

        captured = {}

        class _FakeOnlineFp8Method:
            is_online_channelwise_fp8 = True

            def apply_prequantized(self, layer, q, scale, out_shape, bias=None):
                captured["q_shape"] = tuple(q.shape)
                captured["scale_shape"] = tuple(scale.shape)
                captured["out_shape"] = out_shape
                captured["bias"] = bias
                dequant = (q.float() * scale).to(torch.bfloat16)
                out = torch.nn.functional.linear(dequant, w_bf16, bias)
                return out.view(out_shape)

        def _fake_fused_only(x, w, eps):
            captured["input_contiguous"] = x.stride(-1) == 1
            xf = x.float()
            inv = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
            y = (xf * inv * w.float()).to(x.dtype)
            scale = y.float().abs().amax(dim=-1, keepdim=True) / 448.0
            q = (
                (y.float() / scale.clamp_min(1e-30))
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
            return q, scale

        up_proj = SimpleNamespace(
            weight=torch.empty((64, 32), dtype=torch.float8_e4m3fn),
            bias=bias_t,
            skip_bias_add=False,
            quant_method=_FakeOnlineFp8Method(),
        )
        moe = SimpleNamespace(
            routed_expert_norm=norm,
            routed_expert_up_proj=up_proj,
            _latent_norm=lambda x: KimiK3MoE._latent_norm(moe, x),
        )
        # Non-contiguous (transposed) input must be made contiguous before quant.
        raw = torch.randn(32, 8, dtype=torch.bfloat16).t()
        self.assertFalse(raw.is_contiguous())
        with patch(
            "sglang.kernels.ops.layernorm.rmsnorm_per_token_quant.fused_rmsnorm_per_token_quant_fp8_only",
            side_effect=_fake_fused_only,
        ):
            fused_out = KimiK3MoE._latent_norm_up_proj(moe, raw)

        ref_y = norm(raw)
        ref_s = ref_y.float().abs().amax(dim=-1, keepdim=True) / 448.0
        ref_q = (
            (ref_y.float() / ref_s.clamp_min(1e-30))
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        ref_out = torch.nn.functional.linear(
            (ref_q.float() * ref_s).to(torch.bfloat16), w_bf16, bias_t
        )
        torch.testing.assert_close(fused_out, ref_out, rtol=0, atol=0)
        self.assertEqual(captured["q_shape"], (8, 32))
        self.assertEqual(captured["out_shape"], (8, 64))
        self.assertIs(captured["bias"], bias_t)
        self.assertTrue(captured["input_contiguous"])

        up_proj.skip_bias_add = True
        with patch(
            "sglang.kernels.ops.layernorm.rmsnorm_per_token_quant.fused_rmsnorm_per_token_quant_fp8_only",
            side_effect=_fake_fused_only,
        ):
            KimiK3MoE._latent_norm_up_proj(moe, raw.contiguous())
        self.assertIsNone(captured["bias"])

        # Fallbacks: routed_expert_norm is None OR non-FP8 up_proj.
        for norm_obj, qm in (
            (None, _FakeOnlineFp8Method()),
            (norm, SimpleNamespace(is_online_channelwise_fp8=False)),
        ):
            called = []

            class _CallableUp:
                def __init__(self, method):
                    self.quant_method = method

                def __call__(self, x):
                    called.append(tuple(x.shape))
                    return torch.nn.functional.linear(x, w_bf16), None

            moe_fb = SimpleNamespace(
                routed_expert_norm=norm_obj,
                routed_expert_up_proj=_CallableUp(qm),
            )
            moe_fb._latent_norm = lambda x, m=moe_fb: KimiK3MoE._latent_norm(m, x)
            out_fb = KimiK3MoE._latent_norm_up_proj(moe_fb, raw.contiguous())
            self.assertEqual(called, [(8, 32)])
            expected_fb = torch.nn.functional.linear(
                raw.contiguous() if norm_obj is None else norm(raw.contiguous()),
                w_bf16,
            )
            torch.testing.assert_close(out_fb, expected_fb, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()

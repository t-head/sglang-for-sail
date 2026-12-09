"""Per-channel K3 KDA projection layout and reload contract on SAIL."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.kda_inproj import prepare_kda_fp8_inproj
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSailKimiK3KdaInproj(CustomTestCase):
    def test_fused_projection_and_reloaded_scale_views(self):
        method = W8A8Fp8LinearMethod(W8A8Fp8Config(is_checkpoint_fp8_serialized=True))

        def projection(width, offset):
            weight = (torch.arange(width * 4).reshape(width, 4) + offset).float()
            return SimpleNamespace(
                quant_method=method,
                weight=weight.to(torch.float8_e4m3fn).t(),
                weight_scale=torch.arange(1, width + 1).float().view(-1, 1),
            )

        mods = (projection(4, 0), projection(2, 4), projection(1, 8))
        layer = SimpleNamespace(
            _qkvg_gate_float_shard=False,
            _kda_dwdp=False,
            fused_qkvg_proj=mods[0],
            f_a_proj=mods[1],
            b_proj=mods[2],
            split_sizes=[3, 1],
            f_b_proj=lambda x: (x * 2, None),
        )
        x = torch.tensor([[0, 1, 2, 3]], dtype=torch.bfloat16)

        def gemm(lhs, rhs, out):
            lhs_q, lhs_scale = lhs
            rhs_q, rhs_scale = rhs
            out.copy_((lhs_q.float() * lhs_scale) @ (rhs_q.float() * rhs_scale).T)

        with (
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            patch(
                "sglang.srt.runtime_context.get_platform",
                return_value=SimpleNamespace(device_sm=89),
            ),
            patch("sglang.srt.layers.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM", True),
            patch(
                "sglang.srt.layers.deep_gemm_wrapper.gemm_nt_f8f8bf16", side_effect=gemm
            ),
            patch(
                "sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8",
                side_effect=lambda x: (x.to(torch.float8_e4m3fn), torch.ones((1, 1))),
            ),
        ):
            packed = prepare_kda_fp8_inproj(layer, None)
            self.assertEqual(packed.weight.shape, (128, 4))
            previous_weight, previous_scale = packed.weight, packed.weight_scale
            for index in range(2):
                wide, f_a, beta = [
                    (x.float() @ (mod.weight.float() * mod.weight_scale.T)).bfloat16()
                    for mod in mods
                ]
                actual = packed.forward(layer, x, defer_f_b=bool(index))
                expected = (wide[:, :3], beta, f_a if index else f_a * 2, wide[:, 3:])
                for observed, expected_slice in zip(actual, expected):
                    torch.testing.assert_close(observed, expected_slice, rtol=0, atol=0)
                mods[1].weight_scale = mods[1].weight_scale + 1
                packed = prepare_kda_fp8_inproj(layer, packed)
                self.assertIs(packed.weight, previous_weight)
                self.assertIs(packed.weight_scale, previous_scale)


if __name__ == "__main__":
    unittest.main()

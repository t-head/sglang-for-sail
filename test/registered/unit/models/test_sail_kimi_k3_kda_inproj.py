"""Per-channel K3 KDA projection layout and reload contract on SAIL."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.kda_inproj import (
    prepare_kda_fp8_inproj,
    prepare_kda_inproj,
)
from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8Config, W8A8Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class TestSailKimiK3KdaInproj(CustomTestCase):
    def test_try_forward_owns_sail_input_eligibility(self):
        from sglang.srt.hardware_backend.sail.attention.kda_inproj import KdaInproj

        packed = object.__new__(KdaInproj)
        packed.forward = lambda *args: "prepared"
        owner = SimpleNamespace()
        for x, expected in (
            (torch.ones((0, 4), dtype=torch.bfloat16), None),
            (torch.ones((1, 4), dtype=torch.float32), None),
            (torch.ones((2, 4), dtype=torch.bfloat16).t(), None),
            (torch.ones((1, 4), dtype=torch.bfloat16), "prepared"),
        ):
            with self.subTest(
                shape=x.shape, dtype=x.dtype, contiguous=x.is_contiguous()
            ):
                self.assertEqual(packed.try_forward(owner, x, False), expected)

    def test_dense_fusion_and_reload_for_bf16_and_block_fp8(self):
        from sglang.srt.models.kimi_k3 import (
            _get_k3_dense_weight,
            _merge_weights_as_views,
        )

        x = torch.tensor([[0, 1, 2, 3]], dtype=torch.bfloat16)
        for block_fp8 in (False, True):
            with self.subTest(block_fp8=block_fp8):
                modules = []
                for rows, cols in ((4, 4), (2, 4), (1, 4), (2, 2)):
                    weight = torch.arange(rows * cols).reshape(rows, cols)
                    mod = SimpleNamespace(
                        weight=weight.to(
                            torch.float8_e4m3fn if block_fp8 else torch.bfloat16
                        ),
                        quant_method=SimpleNamespace(weight_block_size=[2, 2]),
                        params_dtype=torch.bfloat16,
                    )
                    if block_fp8:
                        mod.weight_scale_inv = torch.arange(
                            1, ((rows + 1) // 2) * (cols // 2) + 1, dtype=torch.float32
                        ).reshape((rows + 1) // 2, cols // 2)
                    modules.append(mod)

                layer = SimpleNamespace(
                    _qkvg_gate_float_shard=False,
                    _dense_dwdp=False,
                    _bfa_uses_block_fp8=block_fp8,
                    fused_qkvg_proj=modules[0],
                    f_a_proj=modules[1],
                    b_proj=modules[2],
                    f_b_proj=modules[3],
                    split_sizes=[3, 1],
                )
                original_weights = [mod.weight.data_ptr() for mod in modules]
                packed = None
                with (
                    patch(
                        "sglang.srt.runtime_context.get_platform",
                        return_value=SimpleNamespace(device_sm=80),
                    ),
                    patch(
                        "sglang.kernels.ops.gemm.kimi_k3_tiny_gemm",
                        side_effect=torch.nn.functional.linear,
                    ) as gemm,
                ):
                    for defer_f_b in (False, True):
                        old = packed
                        packed = prepare_kda_inproj(
                            layer,
                            old,
                            get_dense_weight=_get_k3_dense_weight,
                            merge_weights_as_views=_merge_weights_as_views,
                        )
                        if old is not None:
                            self.assertIs(packed.weight, old.weight)
                            self.assertIs(packed.f_b_weight, old.f_b_weight)
                        self.assertEqual(packed.weight.shape, (16, 4))
                        if block_fp8:
                            self.assertEqual(
                                [mod.weight.data_ptr() for mod in modules],
                                original_weights,
                            )
                        expected_weights = [_get_k3_dense_weight(m) for m in modules]
                        qkvg, f_a, beta = [
                            torch.nn.functional.linear(x, w)
                            for w in expected_weights[:3]
                        ]
                        expected_gate = (
                            f_a
                            if defer_f_b
                            else torch.nn.functional.linear(f_a, expected_weights[3])
                        )
                        gemm.reset_mock()
                        actual = packed.forward(layer, x, defer_f_b=defer_f_b)
                        for got, want in zip(
                            actual, (qkvg[:, :3], beta, expected_gate, qkvg[:, 3:])
                        ):
                            torch.testing.assert_close(got, want, rtol=0, atol=0)
                        self.assertEqual(gemm.call_count, 1 if defer_f_b else 2)
                        if block_fp8:
                            modules[1].weight_scale_inv.add_(1)
                            modules[3].weight_scale_inv.add_(1)
                        else:
                            modules[1].weight.add_(1)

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
            _dense_dwdp=False,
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

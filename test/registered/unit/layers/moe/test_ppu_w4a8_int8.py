"""CPU contract checks for the PPU W4A8-Int8 (INT8 x packed INT4) MoE path."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import w4a8_int8 as w4a8_module
from sglang.srt.layers.quantization.w4a8_int8 import (
    W4A8Int8Config,
    W4A8Int8MoEMethod,
)
from sglang.srt.runtime_context import get_context
from sglang.test.test_utils import CustomTestCase

_E = 2
_K = 256
_INTER2 = 256  # 2 * intermediate_size_per_partition, w13 output columns
_INTER = 128  # intermediate_size_per_partition, w2 output rows


def _runtime_override():
    return get_context().override_server_args(model_path="dummy")


def _method():
    with patch.object(w4a8_module, "_is_sail", True):
        return W4A8Int8MoEMethod(W4A8Int8Config({}))


class TestW4A8Int8Path(CustomTestCase):
    def setUp(self):
        self._ctx = _runtime_override()
        self._ctx.__enter__()

    def tearDown(self):
        self._ctx.__exit__(None, None, None)

    # ---- Config ----

    def test_config_name_and_pack_factor(self):
        config = W4A8Int8Config({"ignore": ["mlp.gate"]})
        self.assertEqual(config.get_name(), "w4a8_int8")
        self.assertEqual(config.weight_bits, 4)
        self.assertEqual(config.pack_factor, 2)
        self.assertIs(config.can_fuse_shared_expert(), False)

    def test_get_quant_method_dispatch(self):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization.unquant import (
            UnquantizedFusedMoEMethod,
            UnquantizedLinearMethod,
        )
        from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8LinearMethod

        # Only the gate is ignored; listing "mlp.experts" here would make
        # should_ignore_layer drop the MoE under test back to unquantized.
        config = W4A8Int8Config({"ignore": ["mlp.gate"]})
        with patch.object(w4a8_module, "_is_sail", True):
            linear = config.get_quant_method(MagicMock(spec=LinearBase), "model.dense")
            moe = config.get_quant_method(MagicMock(spec=FusedMoE), "mlp.experts")
            ignored_linear = config.get_quant_method(
                MagicMock(spec=LinearBase), "mlp.gate"
            )
            ignored_moe = config.get_quant_method(MagicMock(spec=FusedMoE), "mlp.gate")
            other = config.get_quant_method(torch.nn.Linear(1, 1), "other")

        self.assertIsInstance(linear, W8A8Int8LinearMethod)
        self.assertIsInstance(moe, W4A8Int8MoEMethod)
        self.assertIsInstance(ignored_linear, UnquantizedLinearMethod)
        self.assertIsInstance(ignored_moe, UnquantizedFusedMoEMethod)
        self.assertIsNone(other)

    # ---- create_weights ----

    def test_create_weights_shapes_and_scales(self):
        method = _method()
        layer = torch.nn.Module()
        loader = Mock()
        method.create_weights(
            layer,
            num_experts=_E,
            hidden_size=_K,
            intermediate_size_per_partition=_INTER,
            params_dtype=torch.bfloat16,
            weight_loader=loader,
        )
        self.assertEqual(layer.w13_weight.shape, (_E, _INTER2, _K // 2))
        self.assertEqual(layer.w13_weight.dtype, torch.uint8)
        self.assertEqual(layer.w2_weight.shape, (_E, _K, _INTER // 2))
        self.assertEqual(layer.w2_weight.dtype, torch.uint8)
        self.assertEqual(layer.w13_weight_scale.shape, (_E, _INTER2, 1))
        self.assertEqual(layer.w2_weight_scale.shape, (_E, _K, 1))
        self.assertIsNone(layer.w13_input_scale)
        self.assertIsNone(layer.w2_input_scale)
        # Scale params must carry the CHANNEL loader binding.
        self.assertIs(layer.w13_weight_scale.weight_loader, loader)

    def test_create_weights_rejects_bias(self):
        method = _method()
        layer = torch.nn.Module()
        with self.assertRaises(ValueError) as cm:
            method.create_weights(
                layer,
                num_experts=_E,
                hidden_size=_K,
                intermediate_size_per_partition=_INTER,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        self.assertIn("bias", str(cm.exception))

    # ---- process_weights_after_loading ----

    def test_process_weights_after_loading_repacks_both(self):
        calls = []

        def fake_preprocess(weight):
            calls.append(tuple(weight.shape))
            return weight

        fake_dg = SimpleNamespace(preprocess_a8w4_weight=fake_preprocess)
        layer = torch.nn.Module()
        layer.register_parameter(
            "w13_weight",
            torch.nn.Parameter(
                torch.zeros((_E, _INTER2, _K // 2), dtype=torch.uint8),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight",
            torch.nn.Parameter(
                torch.zeros((_E, _K, _INTER // 2), dtype=torch.uint8),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w13_weight_scale",
            torch.nn.Parameter(
                torch.ones((_E, _INTER2, 1), dtype=torch.float32),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            torch.nn.Parameter(
                torch.ones((_E, _K, 1), dtype=torch.float32), requires_grad=False
            ),
        )
        method = _method()
        with patch.dict("sys.modules", {"deep_gemm": fake_dg}):
            W4A8Int8MoEMethod.process_weights_after_loading(method, layer)

        self.assertEqual(calls, [(_E, _INTER2, _K // 2), (_E, _K, _INTER // 2)])
        self.assertEqual(layer.w13_weight.dtype, torch.uint8)
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)

    # ---- create_moe_runner guard ----

    def test_create_moe_runner_requires_deepgemm(self):
        method = _method()
        with patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", False):
            with self.assertRaises(AssertionError) as cm:
                method.create_moe_runner(
                    torch.nn.Module(), MoeRunnerConfig(activation="silu")
                )
        self.assertIn("JIT DeepGEMM", str(cm.exception))

    # ---- apply() ----

    def test_apply_builds_int4_quant_info(self):
        method = _method()
        method.runner = Mock()
        dispatch_output = SimpleNamespace(hidden_states=torch.zeros((1, _K)))
        layer = SimpleNamespace(
            w13_weight=torch.empty((_E, _INTER2, _K // 2), dtype=torch.uint8),
            w2_weight=torch.empty((_E, _K, _INTER // 2), dtype=torch.uint8),
            w13_weight_scale=torch.empty((_E, _INTER2, 1)),
            w2_weight_scale=torch.empty((_E, _K, 1)),
        )
        with patch.object(w4a8_module, "DeepGemmMoeQuantInfo", SimpleNamespace):
            W4A8Int8MoEMethod.apply(method, layer, dispatch_output)

        runner_output, quant_info = method.runner.run.call_args.args
        self.assertIs(runner_output, dispatch_output)
        self.assertIs(quant_info.use_int4_w4a8, True)
        self.assertIs(quant_info.per_channel_quant, True)
        self.assertIsNone(quant_info.block_shape)
        self.assertIs(quant_info.w13_scale, layer.w13_weight_scale)
        self.assertIs(quant_info.w2_scale, layer.w2_weight_scale)

    def test_upstream_runner_requires_packed_w4a8_support(self):
        with (
            patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            self.assertRaisesRegex(NotImplementedError, "W4A8-INT8"),
        ):
            _method().create_moe_runner(
                torch.nn.Module(), MoeRunnerConfig(activation="silu")
            )


if __name__ == "__main__":
    unittest.main()

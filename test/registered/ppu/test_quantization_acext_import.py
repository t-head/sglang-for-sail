import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.quantization.w8a8_int8 import (
    W8A8Int8Config,
    W8A8Int8LinearMethod,
)
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


class TestQuantizationAcExtImport(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not (torch.cuda.is_available() and is_sail()):
            raise unittest.SkipTest("Requires a SAIL PPU device")

    def run_isolated(self, code, extra_env=None):
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_unrelated_quantization_imports_without_acext(self):
        self.run_isolated(
            """
            import sys
            sys.modules["acext"] = None
            from sglang.srt.layers import quantization
            assert "mixed_precision_w4" not in quantization.QUANTIZATION_METHODS
            assert not hasattr(quantization, "MixedPrecisionW4Config")
            assert quantization.get_quantization_config("w8a8_int8").get_name() == "w8a8_int8"
            assert quantization.get_quantization_config("w4a8_int8").get_name() == "w4a8_int8"
            assert sys.modules["acext"] is None
            """
        )

    def test_http_entrypoint_and_models_import_without_acext(self):
        self.run_isolated(
            """
            import sys
            sys.modules["acext"] = None
            import sglang.srt.entrypoints.http_server
            import sglang.srt.models.deepseek_v2
            import sglang.srt.models.deepseek_v4
            import sglang.srt.models.kimi_k25
            import sglang.srt.multimodal.processors.kimi_k25
            import sglang.srt.multimodal.processors.kimi_k3
            assert sys.modules["acext"] is None
            """
        )

    def test_kimi_k25_passes_language_model_prefix_for_w4a8_int8(self):
        self.run_isolated(
            """
            import sys
            from types import SimpleNamespace
            from unittest.mock import patch

            import torch

            sys.modules["acext"] = None
            from sglang.srt.layers.linear import LinearBase
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
            from sglang.srt.layers.quantization.w4a8_int8 import W4A8Int8Config
            from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8LinearMethod
            from sglang.srt.models import kimi_k25

            ignored_layers = [
                "language_model.model.layers.0.self_attn.kv_b_proj",
                "language_model.model.layers.0.self_attn.o_proj",
                "language_model.model.layers.0.mlp.down_proj",
            ]
            quant_config = W4A8Int8Config({"ignore": ignored_layers})

            captured = {}

            def fake_deepseek_lm(text_config, qcfg, prefix=""):
                captured["prefix"] = prefix
                return torch.nn.Module()

            dummy_cfg = SimpleNamespace(
                vision_config=SimpleNamespace(),
                text_config=SimpleNamespace(),
                encoder_only=False,
            )
            with (
                patch.object(
                    kimi_k25,
                    "get_mm",
                    return_value=SimpleNamespace(mm_enable_dp_encoder=False),
                ),
                patch.object(
                    kimi_k25, "MoonViT3dPretrainedModel", return_value=torch.nn.Module()
                ),
                patch.object(
                    kimi_k25, "K2VLMultiModalProjector", return_value=torch.nn.Module()
                ),
                patch.object(kimi_k25, "DeepseekV3ForCausalLM", side_effect=fake_deepseek_lm),
            ):
                kimi_k25.KimiK25ForConditionalGeneration(
                    dummy_cfg, quant_config=quant_config, prefix=""
                )

            assert captured["prefix"] == "language_model", captured

            dummy_linear = LinearBase.__new__(LinearBase)
            for layer_name in ignored_layers:
                method = quant_config.get_quant_method(dummy_linear, layer_name)
                assert isinstance(method, UnquantizedLinearMethod), (layer_name, method)

            non_ignored = "language_model.model.layers.0.self_attn.q_a_proj"
            method = quant_config.get_quant_method(dummy_linear, non_ignored)
            assert isinstance(method, W8A8Int8LinearMethod), method
            assert sys.modules["acext"] is None
            """
        )

    def test_removed_mixed_precision_w4_reports_migration_error(self):
        self.run_isolated(
            """
            import argparse
            import sys
            import unittest
            from tempfile import TemporaryDirectory
            from types import SimpleNamespace

            sys.modules["acext"] = None
            from sglang.srt.configs.model_config import ModelConfig
            from sglang.srt.layers.moe.utils import MoeRunnerBackend
            from sglang.srt.layers.quantization import get_quantization_config
            from sglang.srt.server_args import ServerArgs

            method = "mixed_precision_w4"
            message = (
                "mixed_precision_w4.*removed.*exported.*w4a8_int8.*"
                "does not convert"
            )
            check = unittest.TestCase()
            assert not hasattr(MoeRunnerBackend, "ACEXT")
            with check.assertRaisesRegex(ValueError, message):
                get_quantization_config(method)
            with check.assertRaisesRegex(ValueError, message):
                get_quantization_config(method.upper())

            # Validate normalized request and checkpoint method before overrides
            # and mismatch reconciliation.
            with TemporaryDirectory() as path:
                for requested_quant, ckpt_cfg in (
                    (None, {"quant_method": method}),
                    ("w4a8_int8", {"quant_method": method}),
                    ("humming", {"quant_method": method}),
                    (method.upper(), None),
                ):
                    config = ModelConfig.__new__(ModelConfig)
                    config.model_path = path
                    config.is_draft_model = False
                    config.quantization = requested_quant
                    config.hf_config = SimpleNamespace(
                        architectures=["LlamaForCausalLM"], quantization_config=ckpt_cfg
                    )
                    with check.assertRaisesRegex(ValueError, message):
                        config._verify_quantization()

            # Removed quantization methods must not stay advertised in CLI choices.
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            with check.assertRaises(SystemExit):
                parser.parse_args(["--model-path", "dummy", "--quantization", method])
            """
        )

    def test_deprecated_acext_env_vars_warn_without_failing(self):
        self.run_isolated(
            """
            import sys
            import warnings

            sys.modules["acext"] = None
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                from sglang.srt.environ import Envs, _DEPRECATED_ENVS

            messages = [str(w.message) for w in caught]
            for name in ("SGLANG_SAIL_USE_ACEXT_CUDA", "SGLANG_SAIL_ACEXT_MOE_DEBUG"):
                assert name in _DEPRECATED_ENVS, name
                assert not hasattr(Envs, name), name
                assert any(name in msg and "deprecated" in msg for msg in messages), messages
            assert sys.modules["acext"] is None
            """,
            extra_env={
                "SGLANG_SAIL_USE_ACEXT_CUDA": "1",
                "SGLANG_SAIL_ACEXT_MOE_DEBUG": "1",
            },
        )

    def test_w8a8_int8_dense_bias_routing_fp16_cancellation_and_sail_guard(self):
        self.run_isolated(
            """
            import sys
            import unittest
            from types import SimpleNamespace
            from unittest.mock import patch

            import torch

            sys.modules["acext"] = None
            from sglang.srt.environ import envs
            from sglang.srt.layers.quantization import w8a8_int8

            check = unittest.TestCase()
            fill_value = 2.0

            def fake_gemm(a, a_scale, b, b_scale, out):
                out.fill_(fill_value)

            layer = SimpleNamespace(
                weight=torch.zeros((4, 3), dtype=torch.int8),
                weight_scale=torch.ones((3, 1), dtype=torch.float32),
            )
            x_q = torch.zeros((2, 4), dtype=torch.int8)
            x_scale = torch.ones((2, 1), dtype=torch.float32)
            bias_bf16 = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)

            method = w8a8_int8.W8A8Int8LinearMethod(w8a8_int8.W8A8Int8Config({}))

            with (
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                patch.object(w8a8_int8, "_is_sail", True),
                patch.object(w8a8_int8, "_is_cpu_arm64", False),
                patch.object(w8a8_int8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch(
                    "sglang.srt.hardware_backend.sail.deep_gemm.sail_fused_deepgemm_ops.gemm_nt_i8i8bf16",
                    side_effect=fake_gemm,
                ) as gemm,
            ):
                out_no_bias = method.apply(layer, (x_q, x_scale, torch.bfloat16), bias=None)
                out_with_bias = method.apply(
                    layer, (x_q, x_scale, torch.bfloat16), bias=bias_bf16
                )

                # FP16 bias cancellation: 65536 (BF16) + (-32768) (FP16) must stay finite 32768.
                fill_value = 65536.0
                bias_fp16 = torch.full((3,), -32768.0, dtype=torch.float16)
                out_fp16 = method.apply(
                    layer, (x_q, x_scale, torch.float16), bias=bias_fp16
                )

            assert gemm.call_count == 3
            assert torch.equal(out_no_bias, torch.full((2, 3), 2.0, dtype=torch.bfloat16))
            expected_bias = torch.tensor([[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]], dtype=torch.bfloat16)
            assert torch.equal(out_with_bias, expected_bias)
            assert out_fp16.dtype == torch.float16
            assert torch.isfinite(out_fp16).all(), out_fp16
            assert torch.equal(out_fp16, torch.full((2, 3), 32768.0, dtype=torch.float16))

            # On SAIL, disabling dense DeepGEMM or JIT DeepGEMM must fail fast
            # with actionable guidance rather than falling through to int8_scaled_mm.
            for dense_enabled, jit_enabled in ((False, True), (True, False)):
                init_layer = SimpleNamespace(
                    weight=torch.zeros((3, 4), dtype=torch.int8),
                    weight_scale=torch.ones((3, 1), dtype=torch.float32),
                )
                with (
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense_enabled),
                    patch.object(w8a8_int8, "_is_cpu", False),
                    patch.object(w8a8_int8, "_is_sail", True),
                patch.object(w8a8_int8, "_is_cpu_arm64", False),
                    patch.object(
                        w8a8_int8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit_enabled
                    ),
                ):
                    with check.assertRaisesRegex(
                        RuntimeError, "SAIL requires DeepGEMM dense GEMM"
                    ):
                        method.process_weights_after_loading(init_layer)
                    with check.assertRaisesRegex(
                        RuntimeError, "SAIL requires DeepGEMM dense GEMM"
                    ):
                        method.apply(layer, (x_q, x_scale, torch.bfloat16), bias=None)

            assert sys.modules["acext"] is None
            """
        )

    def test_w8a8_int8_dense_deepgemm_numerics_with_bias(self):
        """Real PPU DeepGEMM numerical check for BF16/FP16 with and without bias."""
        if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            self.skipTest("Requires JIT DeepGEMM enabled on SAIL PPU")

        generator = torch.Generator(device="cuda").manual_seed(42)
        method = W8A8Int8LinearMethod(W8A8Int8Config({}))

        for m, n, k in ((1, 256, 512), (16, 256, 1280)):
            w_int8 = torch.randint(
                -127, 128, (n, k), generator=generator, device="cuda", dtype=torch.int8
            )
            w_scale = (
                torch.rand(
                    (n, 1), generator=generator, device="cuda", dtype=torch.float32
                )
                * 0.02
                + 0.005
            )
            layer = torch.nn.Module()
            layer.register_parameter(
                "weight", torch.nn.Parameter(w_int8.clone(), requires_grad=False)
            )
            layer.register_parameter(
                "weight_scale", torch.nn.Parameter(w_scale.clone(), requires_grad=False)
            )

            with (
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                patch.object(compile_utils, "_ENABLE_JIT_DEEPGEMM_PRECOMPILE", False),
            ):
                method.process_weights_after_loading(layer)

                x_q = torch.randint(
                    -127,
                    128,
                    (m, k),
                    generator=generator,
                    device="cuda",
                    dtype=torch.int8,
                )
                x_scale = (
                    torch.rand(
                        (m, 1), generator=generator, device="cuda", dtype=torch.float32
                    )
                    * 0.02
                    + 0.005
                )

                base_ref = (
                    torch.matmul(x_q.to(torch.float32), w_int8.t().to(torch.float32))
                    * x_scale
                    * w_scale.view(1, -1)
                )

                for out_dtype in (torch.bfloat16, torch.float16):
                    for with_bias in (False, True):
                        bias = (
                            (
                                torch.randn(
                                    (n,),
                                    generator=generator,
                                    device="cuda",
                                    dtype=out_dtype,
                                )
                                * 2.0
                            )
                            if with_bias
                            else None
                        )
                        with self.subTest(
                            shape=(m, n, k), out_dtype=out_dtype, with_bias=with_bias
                        ):
                            out = method.apply(
                                layer, (x_q, x_scale, out_dtype), bias=bias
                            )
                            ref = (
                                base_ref + bias.to(torch.float32)
                                if bias is not None
                                else base_ref
                            ).to(out_dtype)
                            self.assertEqual(out.dtype, out_dtype)
                            self.assertEqual(out.shape, (m, n))
                            torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    unittest.main()

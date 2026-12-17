import os
import subprocess
import sys
import textwrap
import unittest

import torch

from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=65, suite="extra-test-1-gpu-ppu")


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
            message = "mixed_precision_w4.*removed.*w4a8_int8"
            check = unittest.TestCase()
            assert not hasattr(MoeRunnerBackend, "ACEXT")
            with check.assertRaisesRegex(ValueError, message):
                get_quantization_config(method)

            # Checkpoint selection must report the migration error to w4a8_int8.
            with TemporaryDirectory() as path:
                config = ModelConfig.__new__(ModelConfig)
                config.model_path = path
                config.is_draft_model = False
                config.quantization = None
                config.hf_config = SimpleNamespace(
                    quantization_config={"quant_method": method}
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

    def test_w8a8_int8_dense_bias_uses_deepgemm_without_acext(self):
        self.run_isolated(
            """
            import sys
            from types import SimpleNamespace
            from unittest.mock import patch

            import torch

            sys.modules["acext"] = None
            from sglang.srt.environ import envs
            from sglang.srt.layers.quantization import w8a8_int8

            def fake_gemm(a, a_scale, b, b_scale, out):
                out.fill_(2.0)

            layer = SimpleNamespace(
                weight=torch.zeros((4, 3), dtype=torch.int8),
                weight_scale=torch.ones((3, 1), dtype=torch.float32),
            )
            x_q = torch.zeros((2, 4), dtype=torch.int8)
            x_scale = torch.ones((2, 1), dtype=torch.float32)
            bias = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)

            with (
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                patch.object(w8a8_int8, "_is_sail", True),
                patch.object(w8a8_int8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                patch.object(w8a8_int8, "gemm_nt_i8i8bf16", side_effect=fake_gemm) as gemm,
            ):
                method = w8a8_int8.W8A8Int8LinearMethod(w8a8_int8.W8A8Int8Config({}))
                out_no_bias = method.apply(layer, (x_q, x_scale, torch.bfloat16), bias=None)
                out_with_bias = method.apply(layer, (x_q, x_scale, torch.bfloat16), bias=bias)

            assert gemm.call_count == 2
            assert torch.equal(out_no_bias, torch.full((2, 3), 2.0, dtype=torch.bfloat16))
            expected_bias = torch.tensor([[3.0, 4.0, 5.0], [3.0, 4.0, 5.0]], dtype=torch.bfloat16)
            assert torch.equal(out_with_bias, expected_bias)
            assert sys.modules["acext"] is None
            """
        )


if __name__ == "__main__":
    unittest.main()

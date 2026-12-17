import subprocess
import sys
import textwrap
import unittest

import torch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=65, suite="extra-test-1-gpu-ppu")


class TestQuantizationAcExtImport(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not (
            torch.cuda.is_available()
            and "ZW" in torch.cuda.get_device_name()
            and torch.cuda.get_device_capability() == (8, 9)
        ):
            raise unittest.SkipTest("Requires a PPU M890 device")

    def run_isolated(self, code):
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            capture_output=True,
            text=True,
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
            assert quantization.get_quantization_config("w8a8_int8").get_name() == "w8a8_int8"
            assert quantization.get_quantization_config("w4a8_int8").get_name() == "w4a8_int8"
            assert quantization.MixedPrecisionW4Config.__name__ == "MixedPrecisionW4Config"
            assert sys.modules["acext"] is None
            """
        )

    def test_http_entrypoint_imports_without_acext(self):
        self.run_isolated(
            """
            import sys
            sys.modules["acext"] = None
            import sglang.srt.entrypoints.http_server
            """
        )

    def test_acext_quantization_has_explicit_platform_error(self):
        self.run_isolated(
            """
            import argparse
            import sys
            import unittest
            from tempfile import TemporaryDirectory
            from types import SimpleNamespace

            sys.modules["acext"] = None
            from sglang.srt.configs.model_config import ModelConfig
            from sglang.srt.layers.quantization import get_quantization_config
            from sglang.srt.server_args import ServerArgs

            method = "mixed_precision_w4"
            message = "acext.*mixed_precision_w4.*PPU SM89"
            check = unittest.TestCase()
            with check.assertRaisesRegex(ValueError, message):
                get_quantization_config(method)

            # Both CLI and checkpoint selection must reach the platform error.
            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            with TemporaryDirectory() as path:
                args = parser.parse_args(["--model-path", path, "--quantization", method])
                for explicit, checkpoint in (
                    (args.quantization, None),
                    (None, {"quant_method": method}),
                ):
                    config = ModelConfig.__new__(ModelConfig)
                    config.model_path = path
                    config.is_draft_model = False
                    config.quantization = explicit
                    config.hf_config = SimpleNamespace(quantization_config=checkpoint)
                    with check.assertRaisesRegex(ValueError, message):
                        config._verify_quantization()
            """
        )

    def test_model_imports_keep_quantization_type_exports(self):
        self.run_isolated(
            """
            import sys
            sys.modules["acext"] = None
            import sglang.srt.models.kimi_k25
            import sglang.srt.multimodal.processors.kimi_k25
            import sglang.srt.multimodal.processors.kimi_k3
            from sglang.srt.layers.quantization.mixed_precision_w4 import W4AInt8MoEMethod
            try:
                W4AInt8MoEMethod(None)
            except ValueError as error:
                assert "acext" in str(error) and "PPU SM89" in str(error), str(error)
            else:
                raise AssertionError("Unsupported acext MoE method was accepted")
            """
        )

    def test_legacy_ppu_import_registry_and_moe_construction(self):
        for sm in (75, 80):
            with self.subTest(sm=sm):
                self.run_isolated(
                    f"""
                    import importlib
                    import sys
                    import types
                    from unittest.mock import patch
                    sys.modules["acext"] = None
                    from sglang.srt.layers import quantization
                    from sglang.srt import utils
                    from sglang.srt.layers.quantization import mixed_precision_w4 as w4
                    from sglang.srt.utils import device

                    acext = types.ModuleType("acext")
                    sys.modules["acext"] = acext
                    # W4 imports from device directly, the registry uses the re-export.
                    with (
                        patch.object(device, "get_device_sm", return_value={sm}),
                        patch.object(utils, "get_device_sm", return_value={sm}),
                    ):
                        importlib.reload(w4)
                        importlib.reload(quantization)
                        assert w4.acext is acext
                        config_cls = quantization.get_quantization_config("mixed_precision_w4")
                        assert config_cls is w4.MixedPrecisionW4Config
                        w4.W4AInt8MoEMethod(config_cls())
                    """
                )


if __name__ == "__main__":
    unittest.main()

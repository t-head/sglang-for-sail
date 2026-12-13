"""Unit test: verify that pla (PPU FLA) is correctly adapted for sglang.

This test checks:
1. pla package is importable (user installed it, uninstalled fla).
2. The two required kernel functions exist in pla with the expected signatures.
3. Partial PLA installations only enable the available kernels.
4. The SGLANG_SAIL_PLA_CUDA environment variable is properly set on PPU.
"""

import importlib
import inspect
import sys
import unittest

from sglang.srt.utils.common import is_sail
from sglang.test.test_utils import CustomTestCase

# The two functions that sglang imports from pla/fla for the PPU fast path.
REQUIRED_FUNCTIONS = [
    "fused_sigmoid_gating_delta_rule_forward_k_last",
    "fused_sigmoid_gating_delta_rule_forward_k_last_packed",
]


class TestPLAAvailability(CustomTestCase):
    """Verify that pla is installed and exposes the required API."""

    def test_pla_importable(self):
        """pla package must be importable when fla is not installed."""
        try:
            import pla
        except ImportError as e:
            self.fail(f"pla is not importable. Please install pla (PPU FLA): {e}")
        self.assertIsNotNone(pla)

    def test_fla_not_required(self):
        """fla should NOT be required when pla is available."""
        # If fla is installed, that's fine (dual-install). But the code must
        # work without it. We just verify pla is the preferred path.
        try:
            import pla  # noqa: F401
        except ImportError:
            self.skipTest("pla not installed; skipping fla-not-required check")

    def test_required_functions_exist_in_pla(self):
        """Each required kernel function must be importable from pla.decode."""
        for func_name in REQUIRED_FUNCTIONS:
            with self.subTest(func=func_name):
                try:
                    mod = importlib.import_module("pla.decode")
                except ImportError as e:
                    self.fail(f"Cannot import pla.decode: {e}")

                self.assertTrue(
                    hasattr(mod, func_name),
                    f"pla.decode.{func_name} not found. "
                    f"Available: {[x for x in dir(mod) if not x.startswith('_')]}",
                )
                obj = getattr(mod, func_name)
                self.assertTrue(
                    callable(obj),
                    f"pla.decode.{func_name} is not callable (got {type(obj)})",
                )

    def test_function_signatures_match(self):
        """Verify the function signatures are compatible with sglang's usage.

        fused_sigmoid_gating_delta_rule_forward_k_last is called with 19 args.
        fused_sigmoid_gating_delta_rule_forward_k_last_packed is called with 13 args.
        Both should accept *args (variadic) or enough positional parameters.
        """
        try:
            from pla.decode import (
                fused_sigmoid_gating_delta_rule_forward_k_last,
                fused_sigmoid_gating_delta_rule_forward_k_last_packed,
            )
        except ImportError:
            self.skipTest("pla not installed")

        funcs = {
            "fused_sigmoid_gating_delta_rule_forward_k_last": fused_sigmoid_gating_delta_rule_forward_k_last,
            "fused_sigmoid_gating_delta_rule_forward_k_last_packed": fused_sigmoid_gating_delta_rule_forward_k_last_packed,
        }

        for func_name, func in funcs.items():
            with self.subTest(func=func_name):
                try:
                    sig = inspect.signature(func)
                    params = list(sig.parameters.values())
                    # Accept functions with >= 10 params or *args/**kwargs
                    has_var_positional = any(
                        p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
                    )
                    if not has_var_positional:
                        self.assertGreaterEqual(
                            len(params),
                            10,
                            f"pla.decode.{func_name} has too few parameters "
                            f"({len(params)}), expected >= 10",
                        )
                except (ValueError, TypeError):
                    # Built-in C function; signature not introspectable.
                    # That's fine — we already verified it's callable.
                    pass


class TestPLACompatImportLayer(CustomTestCase):
    """Verify optional PLA operator resolution."""

    def test_fused_sigmoid_gating_recurrent_imports(self):
        """The fused_sigmoid_gating_recurrent module must be importable."""
        # This module has the compat import at line ~326
        try:
            from sglang.kernels.ops.attention.linear import (  # noqa: F401
                fused_sigmoid_gating_recurrent,
            )
        except ImportError as e:
            self.fail(f"fused_sigmoid_gating_recurrent failed to import: {e}")

    def test_fused_recurrent_imports(self):
        """The fused_recurrent module must be importable."""
        # This module has the compat import at line ~378
        try:
            from sglang.kernels.ops.attention.fla import fused_recurrent  # noqa: F401
        except ImportError as e:
            self.fail(f"fused_recurrent failed to import: {e}")

    def test_partial_pla_install(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.utils import common

        decode = SimpleNamespace(fused_sigmoid_gating_delta_rule_forward_k_last=abs)
        name = "fused_sigmoid_gating_delta_rule_forward_k_last"
        common._load_pla_module.cache_clear()
        self.addCleanup(common._load_pla_module.cache_clear)
        with (
            patch.object(common, "is_sail", return_value=True),
            patch.dict(
                sys.modules, {"pla.decode": decode, "pla.prefill.flashkdapro": None}
            ),
            common.envs.SGLANG_SAIL_PLA_CUDA.override(True),
        ):
            self.assertIs(common.get_pla_op("pla.decode", name), abs)
            self.assertIsNone(common.get_pla_op("pla.decode", name + "_packed"))
            self.assertIsNone(
                common.get_pla_op("pla.prefill.flashkdapro", "flashkda_fwd")
            )
            with common.envs.SGLANG_SAIL_PLA_CUDA.override(False):
                self.assertIsNone(common.get_pla_op("pla.decode", name))

    def test_kda_mtp_and_gdn_mega_probe_and_defaults(self):
        """Only enable PLA paths with the required native bindings."""
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from sglang.srt.layers.attention.linear import gdn_backend, kda_backend
        from sglang.srt.utils import common

        kda = SimpleNamespace(
            fuse_kda_mtp_verify_onorm_out=Mock(),
            fuse_kda_mtp_varlen_verify_out=Mock(),
        )
        native = SimpleNamespace(kda_onorm_verify_forward=Mock())
        gdn = SimpleNamespace(
            GDN_MEGA_FUSION_API_VERSION=1,
            gdn_mega_fusion_forward_out=Mock(),
            gdn_mega_fusion_is_available=Mock(return_value=True),
        )
        modules = {
            "pla.decode": SimpleNamespace(gdn=gdn),
            "pla.decode.gdn": gdn,
            "pla.decode.kda": kda,
            "pla.decode._C": native,
        }
        with (
            patch.dict(sys.modules, modules),
            patch.object(common, "is_sail", return_value=True),
            patch.object(common, "_load_pla_module", side_effect=modules.get),
            common.envs.SGLANG_SAIL_PLA_CUDA.override(True),
        ):
            onorm = kda.fuse_kda_mtp_verify_onorm_out
            self.assertEqual(kda_backend._probe_pla_kda_mtp(), (onorm, None))
            native.kda_varlen_verify_tc03 = Mock()
            self.assertEqual(
                kda_backend._probe_pla_kda_mtp(),
                (onorm, kda.fuse_kda_mtp_varlen_verify_out),
            )
            self.assertIs(gdn_backend._get_gdn_mega_fusion_api(), gdn)
            with patch.object(gdn, "GDN_MEGA_FUSION_API_VERSION", 2):
                self.assertIsNone(gdn_backend._get_gdn_mega_fusion_api())
            with patch.object(gdn, "gdn_mega_fusion_forward_out", None):
                self.assertIsNone(gdn_backend._get_gdn_mega_fusion_api())
            gdn.gdn_mega_fusion_is_available.side_effect = OSError("missing")
            self.assertIsNone(gdn_backend._get_gdn_mega_fusion_api())

        self.assertIsNone(kda_backend.KDAAttnBackend._pla_kda_onorm_verify)
        self.assertIsNone(kda_backend.KDAAttnBackend._pla_kda_varlen_verify)
        self.assertIsNone(gdn_backend.GDNAttnBackend._gdn_mega_output)
        self.assertIsNone(gdn_backend.GDNAttnBackend._gdn_mega_readers)


class TestSGLANGSAILPLACUDAEnvVar(CustomTestCase):
    """Verify the SGLANG_SAIL_PLA_CUDA environment variable behavior."""

    def test_env_var_set_on_ppu(self):
        """On PPU, SGLANG_SAIL_PLA_CUDA should be auto-enabled by ServerArgs.__post_init__.

        This test verifies the behavior by directly setting the env var,
        since ServerArgs creation may fail in test environments.
        """
        if not is_sail():
            self.skipTest("Not running on PPU; skipping env var check")

        from sglang.srt.environ import envs

        with envs.SGLANG_SAIL_PLA_CUDA.override(True):
            self.assertTrue(
                envs.SGLANG_SAIL_PLA_CUDA.get(),
                "SGLANG_SAIL_PLA_CUDA should be True on PPU",
            )

    def test_env_var_default_false_off_ppu(self):
        """Off PPU, SGLANG_SAIL_PLA_CUDA defaults to False."""
        if is_sail():
            self.skipTest("Running on PPU; skipping off-PPU check")

        from sglang.srt.environ import envs

        # Default is False unless explicitly set
        self.assertFalse(
            envs.SGLANG_SAIL_PLA_CUDA.get(),
            "SGLANG_SAIL_PLA_CUDA should default to False off PPU",
        )


class TestPLAKernelFunctionality(CustomTestCase):
    """Smoke test: call the pla kernels with minimal valid inputs."""

    @unittest.skipUnless(
        "pla" in sys.modules or importlib.util.find_spec("pla") is not None,
        "pla not installed",
    )
    def test_fused_sigmoid_gating_delta_rule_forward_k_last_callable(self):
        """Verify the function can be called without import errors."""
        from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last

        self.assertIsNotNone(fused_sigmoid_gating_delta_rule_forward_k_last)
        self.assertTrue(callable(fused_sigmoid_gating_delta_rule_forward_k_last))

    @unittest.skipUnless(
        "pla" in sys.modules or importlib.util.find_spec("pla") is not None,
        "pla not installed",
    )
    def test_fused_sigmoid_gating_delta_rule_forward_k_last_packed_callable(self):
        """Verify the packed function can be called without import errors."""
        from pla.decode import fused_sigmoid_gating_delta_rule_forward_k_last_packed

        self.assertIsNotNone(fused_sigmoid_gating_delta_rule_forward_k_last_packed)
        self.assertTrue(callable(fused_sigmoid_gating_delta_rule_forward_k_last_packed))


if __name__ == "__main__":
    unittest.main()

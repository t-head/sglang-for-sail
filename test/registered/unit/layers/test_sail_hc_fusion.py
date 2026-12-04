"""CPU unit tests for SAIL P2P HC/RS fusion configuration, lifecycle, and fallback."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.distributed.device_communicators import sail_symm_workspace
from sglang.srt.environ import envs
from sglang.srt.layers.communication import sail_hc_fusion
from sglang.srt.runtime_context import get_resources, reset_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailHcFusion(CustomTestCase):
    def setUp(self) -> None:
        reset_context()
        self.addCleanup(reset_context)

    def test_kill_switch_and_mnnvl_env_defaults(self) -> None:
        self.assertTrue(envs.SGLANG_ENABLE_SAIL_P2P_HC_FUSION.get())
        self.assertTrue(envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.get())
        with envs.SGLANG_ENABLE_SAIL_P2P_HC_FUSION.override(False):
            self.assertFalse(envs.SGLANG_ENABLE_SAIL_P2P_HC_FUSION.get())
        with envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.override(False):
            self.assertFalse(envs.SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED.get())

    def test_enabled_respects_kill_switch(self) -> None:
        with mock.patch.object(
            sail_hc_fusion, "is_sail_p2p_supported", return_value=True
        ):
            self.assertTrue(sail_hc_fusion.enabled())
            with envs.SGLANG_ENABLE_SAIL_P2P_HC_FUSION.override(False):
                self.assertFalse(sail_hc_fusion.enabled())

    def test_reset_context_clears_cached_workspace_and_ops(self) -> None:
        buffers = get_resources().buffers
        buffers[sail_symm_workspace._WS_KEY] = object()
        buffers[sail_symm_workspace._WS_DISABLED_KEY] = True
        buffers[sail_hc_fusion._OPS_KEY] = object()
        buffers[sail_hc_fusion._OPS_DISABLED_KEY] = True

        reset_context()

        fresh_buffers = get_resources().buffers
        self.assertNotIn(sail_symm_workspace._WS_KEY, fresh_buffers)
        self.assertNotIn(sail_symm_workspace._WS_DISABLED_KEY, fresh_buffers)
        self.assertNotIn(sail_hc_fusion._OPS_KEY, fresh_buffers)
        self.assertNotIn(sail_hc_fusion._OPS_DISABLED_KEY, fresh_buffers)

    def test_init_failure_triggers_coordinated_fallback(self) -> None:
        fake_ws = SimpleNamespace(n_local=8, all_agree=lambda ok: bool(ok))
        with (
            mock.patch.object(sail_hc_fusion, "enabled", return_value=True),
            mock.patch.object(
                sail_hc_fusion, "get_sail_symm_workspace", return_value=fake_ws
            ),
            mock.patch.object(
                sail_hc_fusion,
                "SailP2PHcOps",
                side_effect=RuntimeError("jit build failed"),
            ),
        ):
            ops = sail_hc_fusion._get_or_init_ops(8192, 4, 1024)
            self.assertIsNone(ops)
            self.assertTrue(
                get_resources().buffers.get(sail_hc_fusion._OPS_DISABLED_KEY, False)
            )
            self.assertIsNone(sail_hc_fusion._get_or_init_ops(8192, 4, 1024))

    def test_try_o_proj_noop_when_uninitialized(self) -> None:
        x = torch.empty((16, 1024), dtype=torch.bfloat16)
        self.assertIsNone(sail_hc_fusion.try_o_proj(x, object()))

    def test_deep_gemm_disable_flag_passed_to_ops(self) -> None:
        fake_ws = SimpleNamespace(n_local=8, all_agree=lambda ok: bool(ok))
        fake_ops = SimpleNamespace(hidden_size=8192, hc_count=4, hc_lowrank=1024)
        with (
            mock.patch.object(sail_hc_fusion, "enabled", return_value=True),
            mock.patch.object(
                sail_hc_fusion, "get_sail_symm_workspace", return_value=fake_ws
            ),
            mock.patch.object(
                sail_hc_fusion, "SailP2PHcOps", return_value=fake_ops
            ) as mock_cls,
            envs.SGLANG_ENABLE_JIT_DEEPGEMM.override(False),
        ):
            ops = sail_hc_fusion._get_or_init_ops(8192, 4, 1024)
            self.assertIs(ops, fake_ops)
            mock_cls.assert_called_once_with(
                fake_ws, 8192, 4, 1024, enable_deep_gemm=False
            )


if __name__ == "__main__":
    unittest.main()

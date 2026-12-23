import unittest
from unittest.mock import patch

from sglang.srt.layers.moe.moe_runner import deep_gemm
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeBackends,
    MoeRunnerBackend,
    current_moe_backends,
)
from sglang.srt.models.step5 import _step5_expert_backend_scope
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestStep5MoeBackends(CustomTestCase):
    def test_bf16_experts_keep_clamp_under_megamoe(self):
        model = MoeBackends(
            a2a_backend=MoeA2ABackend.MEGAMOE,
            runner_backend=MoeRunnerBackend.DEEP_GEMM,
            enable_w4a4_mxfp4_megamoe=True,
        )
        config = MoeRunnerConfig(gemm1_clamp_limit=7.0, silu_clamp_mode="post")
        with (
            get_context().override_server_args(model_path="dummy"),
            get_model().override(moe_backends=model),
            patch.object(deep_gemm.deep_gemm_sm120, "use_swizzle", return_value=True),
        ):
            with _step5_expert_backend_scope(True):
                runner = deep_gemm.DeepGemmRunnerCore(config)
                self.assertFalse(runner.use_swizzle)
                self.assertEqual(runner.config.gemm1_clamp_limit, 7.0)
                self.assertFalse(current_moe_backends().enable_w4a4_mxfp4_megamoe)
            self.assertIs(current_moe_backends(), model)
            with _step5_expert_backend_scope(False):
                self.assertIs(current_moe_backends(), model)

    def test_standard_dispatch_is_unchanged(self):
        model = MoeBackends(
            a2a_backend=MoeA2ABackend.NONE, runner_backend=MoeRunnerBackend.DEEP_GEMM
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            get_model().override(moe_backends=model),
            _step5_expert_backend_scope(True),
        ):
            self.assertIs(current_moe_backends(), model)


if __name__ == "__main__":
    unittest.main()

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.speculative_hook import (
    _handle_dspark,
)
from sglang.srt.configs.ernie55 import ERNIE5_5_MOE_ARCH
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_HOOK = "sglang.srt.arg_groups.speculative_hook"
_BUNDLED_MODEL_PATH = "deepseek-ai/DeepSeek-V4-Flash-DSpark"
_PLAIN_MODEL_PATH = "deepseek-ai/DeepSeek-V4-Flash"


def _bundled_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        dspark_block_size=5,
        dspark_markov_rank=256,
        dspark_target_layer_ids=[40, 41, 42],
        dspark_noise_token_id=128799,
    )


def _plain_hf_config() -> SimpleNamespace:
    return SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])


def _make_dspark_server_args(
    *, model_path: str, hf_config: SimpleNamespace
) -> ServerArgs:
    server_args = ServerArgs(model_path="dummy")
    server_args.model_path = model_path
    server_args.device = "cuda"
    server_args.speculative_algorithm = "DSPARK"
    server_args.speculative_draft_model_path = None
    server_args.speculative_dspark_block_size = 5
    server_args._model_config = SimpleNamespace(hf_config=hf_config)
    return server_args


class TestDsparkDpAttentionMoeA2aGate(CustomTestCase):
    """Gate contract for DSpark + dp attention + MoE all-to-all backends."""

    def _dp_server_args(
        self, *, moe_a2a_backend: str, arch: str = "DeepseekV4ForCausalLM"
    ) -> ServerArgs:
        hf_config = _bundled_hf_config()
        hf_config.architectures = [arch]
        server_args = _make_dspark_server_args(
            model_path=_BUNDLED_MODEL_PATH, hf_config=hf_config
        )
        server_args.enable_dp_lm_head = True
        server_args.attn_dp_size = 8
        server_args.tp_size = 8
        server_args.moe_a2a_backend = moe_a2a_backend
        return server_args

    def test_a2a_backends_are_admitted_under_static_verify(self):
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            for backend in ("none", "deepep", "megamoe"):
                with self.subTest(backend=backend):
                    _handle_dspark(self._dp_server_args(moe_a2a_backend=backend))

    def test_ernie55_static_verify_checks_registered_backends(self):
        # Hardware and MXFP4 constraints are applied by the ERNIE model override.
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            for backend in ("deepep", "megamoe"):
                with self.subTest(backend=backend):
                    _handle_dspark(
                        self._dp_server_args(
                            moe_a2a_backend=backend, arch=ERNIE5_5_MOE_ARCH
                        )
                    )
            with self.assertRaisesRegex(ValueError, "mori"):
                _handle_dspark(
                    self._dp_server_args(moe_a2a_backend="mori", arch=ERNIE5_5_MOE_ARCH)
                )

    def test_other_a2a_backends_are_rejected_by_name(self):
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            for backend in ("pplx", "flashinfer", "mooncake"):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(ValueError, backend):
                        _handle_dspark(self._dp_server_args(moe_a2a_backend=backend))

    def test_a2a_backend_warns_for_non_static_ragged_verify(self):
        for mode in ("compact", "cap-accept"):
            with envs.SGLANG_RAGGED_VERIFY_MODE.override(mode):
                for backend in ("deepep", "megamoe"):
                    with self.subTest(mode=mode, backend=backend):
                        with self.assertLogs(
                            "sglang.srt.arg_groups.speculative_hook", level="WARNING"
                        ) as logs:
                            _handle_dspark(
                                self._dp_server_args(moe_a2a_backend=backend)
                            )
                        warning = "\n".join(logs.output)
                        self.assertIn("may fail", warning)
                        self.assertIn(f"SGLANG_RAGGED_VERIFY_MODE={mode}", warning)
                        self.assertIn("SGLANG_RAGGED_VERIFY_MODE=static", warning)

    def test_tp_moe_keeps_tolerating_compact_ragged_verify(self):
        """Negative control: TP MoE continues to accept compact verify."""
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            _handle_dspark(self._dp_server_args(moe_a2a_backend="none"))

    def test_prefill_coordination_requires_static_verify(self):
        with envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(True):
            for mode in ("compact", "cap-accept"):
                with self.subTest(mode=mode):
                    with envs.SGLANG_RAGGED_VERIFY_MODE.override(mode):
                        with self.assertRaisesRegex(
                            ValueError, "coordination.*requires"
                        ):
                            _handle_dspark(self._dp_server_args(moe_a2a_backend="none"))
            with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
                _handle_dspark(self._dp_server_args(moe_a2a_backend="none"))

    def test_single_dp_rank_keeps_cp_exemption(self):
        server_args = self._dp_server_args(moe_a2a_backend="deepep")
        server_args.attn_dp_size = 1
        server_args.enable_dp_lm_head = False
        server_args.attn_cp_size = 2
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            _handle_dspark(server_args)

    def test_npu_keeps_backend_exemption(self):
        server_args = self._dp_server_args(moe_a2a_backend="ascend_fuseep")
        server_args.device = "npu"
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            _handle_dspark(server_args)

    def test_deepep_rejects_mismatched_draft_backend(self):
        server_args = self._dp_server_args(moe_a2a_backend="deepep")
        server_args.speculative_moe_a2a_backend = "none"
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("static"):
            with self.assertRaisesRegex(ValueError, "must match"):
                _handle_dspark(server_args)


if __name__ == "__main__":
    unittest.main()

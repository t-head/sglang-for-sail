"""Check that Kimi-K3 never sends a vendor W4A8 payload to the upstream runner."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.environ import envs
from sglang.srt.layers.quantization import mxfp4
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()


@pytest.mark.parametrize("sail", [True, False])
@pytest.mark.parametrize("w4a8", [True, False])
def test_w4a8_opt_in_does_not_change_other_paths(sail, w4a8):
    with (
        patch.object(mxfp4, "_is_sail", sail),
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8.override(w4a8),
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
    ):
        method = mxfp4.Mxfp4MoEMethod
        if sail and w4a8:
            with pytest.raises(ValueError, match="W4A8"):
                method._sail_w4a16_modes()
        else:
            assert method._sail_w4a16_modes() == (False, False)
        for use_deep_gemm in (False, True):
            config = SimpleNamespace(use_deep_gemm=use_deep_gemm)
            assert method.use_deep_gemm_w4a8.fget(config) == (
                use_deep_gemm and not sail
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Check Draft WQ-A/WKV dispatch without allocating device weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.models import deepseek_v4_dspark as ds
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize("cu", [36, 39, 40])
@pytest.mark.parametrize("rows", [24, 48, 96, 192, 384, 768, 385])
@pytest.mark.parametrize(
    ("uniform_fp8", "layout", "supports_layout"),
    [
        (True, ds.KVLayout.V4, True),
        (False, ds.KVLayout.V4, True),
        (False, ds.KVLayout.V41_NEW, True),
        (False, ds.KVLayout.V41_FP4_NEW, False),
    ],
)
def test_joint_qkva_dispatch(cu, rows, uniform_fp8, layout, supports_layout):
    activation = Mock(shape=(rows, 5120), dtype=torch.bfloat16, is_cuda=True, ndim=2)
    activation.new_empty.side_effect = lambda shape: torch.empty(shape, device="meta")
    layer = SimpleNamespace(_joint_qkva_enabled=True, _joint_qkva_weight=object())
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    pool = SimpleNamespace(uniform_fp8=uniform_fp8, kv_layout=layout)
    gemm = Mock()
    props = SimpleNamespace(multi_processor_count=cu)
    with (
        patch.object(ds, "is_unified_kv_triton", return_value=False),
        patch.object(ds, "ENABLE_JIT_DEEPGEMM", True),
        patch.object(ds.envs.SGLANG_SAIL_DEEPGEMM_DENSE, "get", return_value=True),
        patch.object(torch.cuda, "get_device_properties", return_value=props),
        patch.dict(sys.modules, {"deep_gemm": gemm}),
        patch("sglang.kernels.ops.quantization.fp8_kernel.sglang_per_token_quant_fp8"),
    ):
        result = ds.DSparkAttention._joint_qkva(layer, activation, batch, pool)
    if supports_layout and (
        (cu == 39 and rows in (96, 192, 384, 768)) or (cu == 36 and rows == 192)
    ):
        gemm.fp8_gemm_nt.assert_called_once()
        assert ("configs" in gemm.fp8_gemm_nt.call_args.kwargs) == (rows == 192)
        assert [tuple(x.shape) for x in result] == [(rows, 1280), (rows, 512)]
    else:
        gemm.fp8_gemm_nt.assert_not_called()
        assert result is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

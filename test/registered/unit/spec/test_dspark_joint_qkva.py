"""Check Draft WQ-A/WKV dispatch without allocating device weights."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.models import deepseek_v4_dspark as ds
from sglang.srt.model_executor import forward_context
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


@pytest.mark.parametrize("use_mega", [False, True])
def test_joint_q_feed_preserves_attention_layout(monkeypatch, use_mega):
    x = torch.empty(4, 8, dtype=torch.bfloat16)
    pos = torch.arange(4)
    q_a, kv = object(), object()
    q = torch.empty(4, 2, 4, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    mode = SimpleNamespace(
        is_idle=lambda: False, is_target_verify=lambda: True, is_decode=lambda: False
    )
    batch = SimpleNamespace(forward_mode=mode)
    pool = SimpleNamespace(
        uniform_fp8=False,
        get_swa_key_layout=lambda: SimpleNamespace(is_interleaved=True),
    )
    backend = SimpleNamespace(mega_attn=use_mega, forward=Mock(return_value=q))
    attn = SimpleNamespace(
        _mega_decode_active=lambda: use_mega,
        _use_draft_fp8_projection_tiles=lambda *_: False,
        mega_cos_sin_cache=object(),
        mega_wo_a=torch.empty(2, 2, 4),
        alt_streams=None,
        q_head_norm=False,
        n_local_heads=2,
        head_dim=4,
        rope_head_dim=2,
        freqs_cis=None,
        attn_sink=None,
        attn=None,
        n_local_groups=2,
        o_lora_rank=2,
        is_dsv41=True,
        wo_a=SimpleNamespace(weight=torch.empty(2, 2, 4)),
        wo_b=Mock(return_value=(out, None)),
        _joint_qkva=Mock(return_value=(q_a, kv)),
        _compute_q=Mock(return_value=q),
        _store_block_kv=Mock(),
        kv_proj_only=Mock(),
    )
    monkeypatch.setattr(ds, "_is_sail", True)
    monkeypatch.setattr(ds, "_is_npu", False)
    monkeypatch.setattr(ds, "_resolve_dspark_pool", lambda: pool)
    rope = Mock()
    monkeypatch.setattr(ds, "fused_rope_inplace", rope)
    monkeypatch.setattr(
        ds, "_apply_wo_a_bf16_matmul", Mock(return_value=torch.empty(4, 2, 2))
    )
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)

    assert ds.DSparkAttention.forward(attn, pos, x, batch) is out
    attn._compute_q.assert_called_once_with(
        x, pos, q_out=None, mega=use_mega, projected_q=q_a, tune_gemms=False
    )
    attn.kv_proj_only.assert_not_called()
    assert attn._store_block_kv.call_args.kwargs["kv"] is kv
    assert backend.forward.call_args.kwargs["k"] is kv
    assert backend.forward.call_args.kwargs.get("mega_bf16_output", False) is use_mega
    assert rope.call_count == (0 if use_mega else 1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

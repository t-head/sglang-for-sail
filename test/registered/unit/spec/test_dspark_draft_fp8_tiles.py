"""CPU dispatch checks for the Draft projection tile overrides."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.quantization import fp8_kernel
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.model_executor import forward_context
from sglang.srt.models import deepseek_v4_dspark as ds
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "cu,rows,uniform,capture,enabled,eligible",
    [
        (36, 192, True, True, True, True),
        (39, 192, True, True, True, False),
        (36, 96, True, True, True, False),
        (36, 192, False, True, True, False),
        (36, 192, True, False, True, False),
        (36, 192, True, True, False, False),
    ],
)
def test_tile_dispatch(monkeypatch, cu, rows, uniform, capture, enabled, eligible):
    attn = SimpleNamespace(is_dsv41=True, attn_tp_size=1)
    activations = SimpleNamespace(
        shape=(rows, 5120), is_cuda=True, device=torch.device("cuda")
    )
    batch = SimpleNamespace(forward_mode=SimpleNamespace(is_target_verify=lambda: True))
    pool = SimpleNamespace(uniform_fp8=uniform)
    monkeypatch.setattr(ds, "_is_sail", True)
    monkeypatch.setattr(ds, "ENABLE_JIT_DEEPGEMM", True)
    monkeypatch.setattr(ds, "get_is_capture_mode", lambda: capture)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _: SimpleNamespace(multi_processor_count=cu),
    )
    with (
        ds.envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
        ds.envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_ATTN_FP8_TILES.override(enabled),
    ):
        assert (
            ds.DSparkAttention._use_draft_fp8_projection_tiles(
                attn, activations, batch, pool
            )
            is eligible
        )


@pytest.mark.parametrize(
    "width,inner,tile",
    [
        (32768, 1280, (192, 256, 128, 48, 64, 3)),
        (5120, 8192, (192, 160, 128, 48, 32, 3)),
    ],
)
def test_tuned_gemm_contract(monkeypatch, width, inner, tile):
    activation = Mock(shape=(192, inner), dtype=torch.bfloat16, is_cuda=True)
    activation.is_contiguous.return_value = True
    activation.new_empty.side_effect = lambda shape: torch.empty(shape, device="meta")
    linear = SimpleNamespace(
        weight=torch.empty(
            (width, inner), device="meta", dtype=torch.float8_e4m3fn
        ).t(),
        weight_scale=object(),
        bias=None,
    )
    gemm = Mock()
    quantize = Mock()
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=gemm))
    monkeypatch.setattr(fp8_kernel, "sglang_per_token_quant_fp8", quantize)
    monkeypatch.setattr(fp8_utils, "is_per_token_fp8_linear", lambda _: True)
    run = ds.DSparkAttention._run_draft_fp8_projection
    value = run(None, linear, activation, (width, inner), tile)
    quantize.assert_called_once_with(activation)
    args, kwargs = gemm.call_args
    assert args[0] is quantize.return_value
    assert args[1][0].shape == (width, inner)
    assert args[1][1] is linear.weight_scale
    assert args[2] is value
    assert value.shape == (192, width)
    assert kwargs["configs"] == (36, *tile, (0, 0, 0))
    gemm.reset_mock()
    linear.weight = linear.weight.contiguous()
    assert run(None, linear, activation, (width, inner), tile) is None
    linear.weight = linear.weight.t().contiguous().t()
    linear.gather_output = True
    assert run(None, linear, activation, (width, inner), tile) is None
    gemm.assert_not_called()


@pytest.mark.parametrize("tiles_hit", [False, True])
def test_joint_projection_feeds_tiles_without_changing_kv(monkeypatch, tiles_hit):
    rows = 192
    hidden = torch.empty(rows, 8, dtype=torch.bfloat16)
    q_a = torch.empty(rows, 2, dtype=torch.bfloat16)
    kv = object()
    q_b = torch.empty(rows, 8, dtype=torch.bfloat16)
    output = torch.empty(rows, 8, dtype=torch.bfloat16)
    fallback = torch.empty_like(output)
    pos = torch.arange(rows)
    mode = SimpleNamespace(
        is_idle=lambda: False, is_decode=lambda: False, is_target_verify=lambda: True
    )
    batch = SimpleNamespace(forward_mode=mode)
    pool = SimpleNamespace(uniform_fp8=True)
    backend = SimpleNamespace(forward=Mock(return_value=q_b.view(rows, 2, 4)))
    attn = SimpleNamespace(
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
        attn_tp_size=1,
        wo_a=SimpleNamespace(weight=torch.empty(2, 2, 4)),
        wq_a=Mock(),
        q_norm=lambda x: x,
        wq_b=Mock(return_value=(q_b, None)),
        wo_b=Mock(return_value=(fallback, None)),
        _mega_decode_active=lambda: False,
        _use_draft_fp8_projection_tiles=lambda *_: True,
        _joint_qkva=Mock(return_value=(q_a, kv)),
        _run_draft_fp8_projection=Mock(
            side_effect=[q_b, output] if tiles_hit else [None, None]
        ),
        _store_block_kv=Mock(),
        kv_proj_only=Mock(),
    )
    attn._compute_q = ds.DSparkAttention._compute_q.__get__(attn)
    monkeypatch.setattr(ds, "_is_sail", True)
    monkeypatch.setattr(ds, "_is_npu", False)
    monkeypatch.setattr(ds, "_resolve_dspark_pool", lambda: pool)
    monkeypatch.setattr(ds, "fused_rope_inplace", Mock())
    monkeypatch.setattr(
        ds, "_apply_wo_a_bf16_matmul", Mock(return_value=torch.empty(rows, 2, 2))
    )
    monkeypatch.setattr(forward_context, "get_attn_backend", lambda: backend)

    result = ds.DSparkAttention.forward(attn, pos, hidden, batch, defer_all_reduce=True)

    assert result is (output if tiles_hit else fallback)
    attn._joint_qkva.assert_called_once_with(hidden, batch, pool)
    attn.wq_a.assert_not_called()
    attn.kv_proj_only.assert_not_called()
    assert attn._store_block_kv.call_args.kwargs["kv"] is kv
    assert backend.forward.call_args.kwargs["k"] is kv
    q_call, o_call = attn._run_draft_fp8_projection.call_args_list
    assert q_call.args[:2] == (attn.wq_b, q_a)
    assert q_call.args[2:] == ((32768, 1280), (192, 256, 128, 48, 64, 3))
    assert o_call.args[0] is attn.wo_b
    assert o_call.args[2:] == ((5120, 8192), (192, 160, 128, 48, 32, 3))
    if tiles_hit:
        attn.wq_b.assert_not_called()
        attn.wo_b.assert_not_called()
    else:
        attn.wq_b.assert_called_once_with(q_a)
        assert attn.wo_b.call_args.kwargs["skip_all_reduce"]

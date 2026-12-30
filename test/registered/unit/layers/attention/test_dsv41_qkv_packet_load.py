"""CPU regression for the DeepGEMM packet Q-B load and dispatch contracts."""

import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from sglang.kernels.ops.attention import flash_mla_interface
from sglang.srt.layers import ppu_dsv41_qkv as qkv
from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DSV4AttnMetadata,
    DSV4Metadata,
)
from sglang.srt.layers.quantization import w8a8_fp8
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader import loader
from sglang.srt.models import deepseek_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _linear(rows, cols, start=0):
    layer = nn.Module()
    layer.bias = None
    layer.input_scale = None
    layer.params_dtype = torch.bfloat16
    layer.quant_method = w8a8_fp8.W8A8Fp8LinearMethod(
        w8a8_fp8.W8A8Fp8Config(is_checkpoint_fp8_serialized=True)
    )
    layer.weight = nn.Parameter(
        torch.empty((rows, cols), dtype=torch.float8_e4m3fn), requires_grad=False
    )
    scales = torch.arange(start, start + rows, dtype=torch.float32).add_(1)
    layer.weight.data.view(torch.uint8).copy_((scales.to(torch.int32) % 119)[:, None])
    layer.weight_scale = nn.Parameter(scales[:, None], requires_grad=False)
    return layer


def test_projected_weights_reuse_and_reload(monkeypatch):
    monkeypatch.setattr(qkv, "get_uniform_qkv", lambda **kwargs: object())
    main = _linear(32768, 1280)
    index = _linear(4096, 1280)
    monkeypatch.setattr(qkv, "_checkpoint_pair", lambda _: (main, index))
    attn = SimpleNamespace(_v41f_qkv_weights=None)
    qkv.preserve_projected_q_b(attn)
    w, sf = attn._projected_joint_q_b
    main.weight.data.view(torch.uint8).fill_(5)
    index.weight_scale.data.fill_(7)
    qkv.preserve_projected_q_b(attn)
    assert attn._projected_joint_q_b[0] is w
    assert attn._projected_joint_q_b[1] is sf
    assert torch.all(w[:32768, 0].view(torch.uint8) == 5)
    assert torch.all(sf[32768:] == 7)

    # Reuse the pre-existing fused projection instead of cloning it again.
    attn._v41f_qkv_weights = (None, None, w, sf, None, None)
    del attn._projected_joint_q_b
    qkv.preserve_projected_q_b(attn)
    assert attn._projected_joint_q_b[0] is w
    assert attn._projected_joint_q_b[1] is sf


def test_packet_weight_load_order_and_verify_dispatch(monkeypatch):
    # Real checkpoint tensors and W8A8 postprocessing; only hardware calls
    # and the unrelated WO-A setup are replaced.
    monkeypatch.setattr(deepseek_v4, "_is_sail", True)
    monkeypatch.setattr(
        flash_mla_interface, "supports_native_fp8_rotated_query", lambda: True
    )
    monkeypatch.setattr(w8a8_fp8, "_is_fp8_fnuz", False)
    monkeypatch.setattr(loader, "is_cuda_alike", lambda: False)
    monkeypatch.setattr(
        mega, "prepare_sail_wo_a", lambda *_: (torch.empty(1, 1, 1), torch.empty(1))
    )
    monkeypatch.setattr(
        qkv,
        "sglang_per_token_quant_fp8",
        lambda x: (x.to(torch.float8_e4m3fn), torch.ones(x.shape[0], 1)),
    )

    model = nn.Module()
    model.wq_b = _linear(32768, 1280)
    model.index_q_b = _linear(4096, 1280, start=32768)
    model.wqkv_a = _linear(1792, 5120)
    standalone_q_b = Mock()
    packet, projected = Mock(), Mock()
    monkeypatch.setattr(deepseek_v4, "get_device_sm", lambda: 89)

    def prepare(weight, scale):
        assert not qkv._adjacent(weight, model.index_q_b.weight)
        return weight.view(torch.uint8).flip(0).view(weight.dtype), scale.flip(0)

    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(
            experimental=SimpleNamespace(
                v41f_qkv_lora_uniform_fp8_packet_q_b=packet,
                v41f_qkv_lora_uniform_fp8=projected,
            ),
            prepare_q_b_packet_weights=prepare,
            fp8_gemm_nt_q_b=standalone_q_b,
        ),
    )
    attn = SimpleNamespace(
        use_mega_attention=True,
        fuse_wqa_wkv=True,
        q_head_norm=False,
        qk_rope_head_dim=64,
        _v41f_qkv_weights=None,
        attn_tp_size=1,
        n_local_heads=64,
        n_local_groups=1,
        head_dim=512,
        o_lora_rank=1024,
        compress_ratio=1,
        layer_id=0,
        eps=1e-6,
        wq_b=model.wq_b,
        wqkv_a=model.wqkv_a,
        indexer=SimpleNamespace(
            wq_b=model.index_q_b,
            use_int8=False,
            n_local_heads=32,
            n_heads=32,
            index_head_dim=128,
        ),
        wo_a=SimpleNamespace(weight=torch.empty(1)),
        mega_wo_a=None,
        q_norm=SimpleNamespace(weight=torch.ones(1280, dtype=torch.bfloat16)),
        kv_norm=SimpleNamespace(weight=torch.ones(512, dtype=torch.bfloat16)),
        mega_cos_sin_cache=torch.zeros(8, 64),
        _wq_b_uses_flashinfer_mxfp8=lambda: False,
        _prepare_v41f_projections=Mock(),
    )
    attn._wq_b_is_ppu_per_channel_fp8 = partial(
        deepseek_v4.MQALayer._wq_b_is_ppu_per_channel_fp8, attn
    )
    for name in ("_prepare_native_q_projection", "_preserve_v41f_q_b_weights"):
        setattr(attn, name, partial(getattr(deepseek_v4.MQALayer, name), attn))
    expected_main = mega.interleave_query_rows(model.wq_b.weight_scale, 64)
    expected_index = model.index_q_b.weight_scale.detach().clone()

    def load_weights(_):
        assert model.wq_b.weight.shape == (32768, 1280)
        assert model.index_q_b.weight.shape == (4096, 1280)
        deepseek_v4.MQALayer.setup_mega_attention(attn)
        assert qkv._adjacent(model.wq_b.weight, model.index_q_b.weight)
        assert qkv._adjacent(model.wq_b.weight_scale, model.index_q_b.weight_scale)

    model.load_weights = load_weights
    with (
        qkv.envs.SGLANG_OPT_PPU_DSV41_DEEPGEMM_QKV.override(True),
        qkv.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
    ):
        loader.DefaultModelLoader.load_weights_and_postprocess(
            model, (), torch.device("cpu")
        )
    attn._prepare_v41f_projections.assert_called_once_with()
    assert model.wq_b.mega_q_b_project is standalone_q_b

    assert model.wq_b.weight.shape == (1280, 32768)
    assert model.index_q_b.weight.shape == (1280, 4096)
    weight, scale = qkv._combined_q_b(attn)
    assert weight.shape == (36864, 1280) and weight.is_contiguous()
    assert scale.shape == (36864, 1) and scale.is_contiguous()
    assert weight.data_ptr() == model.wq_b.weight.data_ptr()
    assert weight[32768:].data_ptr() == model.index_q_b.weight.data_ptr()
    torch.testing.assert_close(scale[:32768], expected_main.flip(0), rtol=0, atol=0)
    torch.testing.assert_close(scale[32768:], expected_index, rtol=0, atol=0)
    assert torch.equal(weight[:, 0].view(torch.uint8), (scale[:, 0].int() % 119).byte())

    pw, ps = attn._projected_joint_q_b
    assert torch.equal(ps[:32768], expected_main)
    assert torch.equal(ps[32768:], expected_index)
    assert torch.equal(pw[:, 0].view(torch.uint8), (ps[:, 0].int() % 119).byte())

    cache = torch.empty((32, 64 * 512), dtype=torch.float8_e4m3fn)
    pool = SimpleNamespace(
        uniform_fp8=True,
        request_window=None,
        get_swa_raw_buffer=lambda _: cache,
        get_swa_key_buffer_radix=lambda _: cache,
        get_swa_key_page_size=lambda: 64,
        get_swa_key_bytes_per_token=lambda: 512,
        get_extra_key_buffer=lambda _: cache,
        get_extra_key_page_size=lambda _: 64,
        get_extra_key_bytes_per_token=lambda _: 512,
    )
    core = Mock(spec=DSV4AttnMetadata)
    metadata = Mock(spec=DSV4Metadata)
    metadata.core_attn_metadata = core
    metadata.late_layer_tail = None
    backend = SimpleNamespace(
        native_fp8=True,
        trtllm_attn=False,
        is_dspark_draft=False,
        forward_metadata=metadata,
        token_to_kv_pool=pool,
        get_swa_out_cache_loc=lambda batch: batch.slots,
    )
    backend.q_projection_plan = partial(
        mega.DeepseekV4MegaAttnBackend.q_projection_plan, backend
    )
    backend.native_q_projection_positions = partial(
        mega.DeepseekV4MegaAttnBackend.native_q_projection_positions, backend
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    for rows, ragged, expected_dtype in (
        (128, False, torch.float8_e4m3fn),
        (128, True, torch.bfloat16),
        (256, False, torch.float8_e4m3fn),
        (256, True, torch.bfloat16),
        (512, False, torch.float8_e4m3fn),
        (512, True, torch.bfloat16),
        (1024, False, None),
        (1024, True, None),
    ):
        positions = torch.arange(rows, dtype=torch.int64) % 8
        core.positions = positions.int()
        core.swa_page_indices = torch.empty((rows, 128), dtype=torch.int32)
        core.sparse_page_indices.return_value = core.swa_page_indices
        batch.ragged_verify_layout = object() if ragged else None
        batch.slots = torch.arange(rows, dtype=torch.int64)
        packet.reset_mock()
        projected.reset_mock()
        with qkv.envs.SGLANG_EXPERIMENT_PPU_DSV41_FUSED_QKV_Q8.override(True):
            result = qkv.try_project(
                attn,
                torch.zeros((rows, 5120), dtype=torch.bfloat16),
                None,
                positions,
                batch,
                backend,
                pool,
            )
        if rows == 1024:
            projected.assert_not_called()
            assert result is None
            packet.assert_not_called()
            assert (
                backend.native_q_projection_positions(batch, 0, 1, rows)
                is core.positions
            )
            standalone_q_b.reset_mock()
            native_q = deepseek_v4.MQALayer._compute_q_b(
                attn,
                (
                    torch.empty(rows, 1280, dtype=torch.float8_e4m3fn),
                    torch.ones(rows, 1),
                ),
                positions,
                forward_batch=batch,
                attn_backend=backend,
            )
            standalone_q_b.assert_called_once()
            native_args, _ = standalone_q_b.call_args
            assert native_args[1][0].shape == (32768, 1280)
            assert native_args[1][0].data_ptr() == weight.data_ptr()
            assert native_args[3] is core.positions
            assert native_q.shape == (rows, 64, 512)
            assert native_q.dtype == torch.float8_e4m3fn
            continue
        q, index_q = result
        assert q.shape == (rows, 64, 512) and q.dtype == expected_dtype
        assert index_q.shape == (rows, 4096) and index_q.dtype == torch.bfloat16
        if ragged:
            projected.assert_called_once()
            packet.assert_not_called()
            args, kwargs = projected.call_args
            assert args[2][0] is pw and args[2][1] is ps
        else:
            packet.assert_called_once()
            projected.assert_not_called()
            args, kwargs = packet.call_args
            assert args[2][0].data_ptr() == weight.data_ptr()
            assert args[2][1].data_ptr() == scale.data_ptr()
        assert len(args) == 11
        assert args[5].dtype == torch.int32
        assert (args[5] is core.positions) is not ragged
        assert args[7].dtype == torch.int32
        assert args[8].data_ptr() == q.data_ptr()
        if ragged and rows != 256:
            assert args[8].shape == (rows, 36864)
            assert index_q.data_ptr() == args[8][:, 32768:].data_ptr()
            assert q.stride(0) == index_q.stride(0) == 36864
            assert kwargs == {"skip_slot_zero": True}
            continue
        assert args[8].shape == (rows, 32768)
        assert args[9].shape == (32, 64, 1, 512) and args[9].dtype == cache.dtype
        assert kwargs.keys() == {"skip_slot_zero", "index_q"}
        assert kwargs["skip_slot_zero"] is True and kwargs["index_q"] is index_q

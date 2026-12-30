from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("prefill_supported", [False, True])
def test_mega_fp8_dispatch(monkeypatch, enabled, prefill_supported):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_backend as base
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setattr(base, "is_cp_active", lambda _: False)
    monkeypatch.setattr(base, "get_platform", lambda: SimpleNamespace(is_sm120=False))
    monkeypatch.setattr(
        mega, "get_platform", lambda: SimpleNamespace(is_sail=True, device_sm=89)
    )
    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.is_dsv41 = True
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=enabled, get_extra_key_bytes_per_token=lambda _: 288
    )
    backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
    backend.trtllm_attn = False
    backend.softmax_scale = 1.0
    backend._swa_interleaved = True

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND, seq_lens_cpu=torch.tensor([65536])
    )
    args = dict(
        q=torch.empty(1, 64, 512),
        swa_k_cache=torch.empty(1, 1, 1, 512 if enabled else 528),
        swa_page_indices=None,
        positions=None,
        cos_sin_cache=None,
        attn_sink=None,
        swa_topk_lengths=None,
        extra_k_cache=None,
        extra_indices=None,
        extra_topk_lengths=None,
        forward_batch=batch,
        compress_ratio=0,
    )
    with (
        base.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(enabled),
        base.envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        api.supports_native_fp8_prefill.return_value = prefill_supported
        assert backend._can_use_native_fp8_prefill(64, 640) is (
            enabled and prefill_supported
        )
        assert backend._use_sparse_prefill(batch, num_qo_tokens=1) is enabled
        if enabled:
            # Even if a compressed layer makes paged Prefill profitable, the
            # 512-byte cache must remain on the sparse gather path.
            assert not backend._mega_paged_prefill(
                batch, num_qo_tokens=128, layer_id=0, compress_ratio=1, num_heads=64
            )
            with pytest.raises(NotImplementedError, match="requires sparse Prefill"):
                backend._forward_mega_decode(**args)
            api.flash_mla_mega_decode.assert_not_called()

        api.flash_mla_mega_decode.return_value = (None, None, None)
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            batch.forward_mode = mode
            assert not backend._use_sparse_prefill(batch, num_qo_tokens=1)
            backend._forward_mega_decode(**args)
            assert (
                api.flash_mla_mega_decode.call_args.kwargs["use_fp8_compute"] is enabled
            )

        if enabled:
            batch.forward_mode = ForwardMode.EXTEND
            backend.token_to_kv_pool.uniform_fp8 = False
            args["swa_k_cache"] = torch.empty(1, 1, 1, 528)
            backend._forward_mega_decode(**args)
            assert not api.flash_mla_mega_decode.call_args.kwargs["use_fp8_compute"]


@pytest.mark.parametrize(
    "enabled,mode",
    [
        (True, "auto"),
        (True, "uniform_fp8"),
        (True, "v4"),
        (False, "auto"),
        (False, "v41_new"),
        (False, "v4"),
    ],
)
def test_dspark_draft_keeps_flashmla_pages(monkeypatch, enabled, mode):
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool
    from sglang.srt.models import deepseek_v4_dspark as dspark

    kernel = SimpleNamespace(dsv4_attn_backend="flashmla_mega")
    monkeypatch.setattr(pool, "get_exec", lambda: SimpleNamespace(kernel=kernel))
    monkeypatch.setattr(pool, "is_sail", lambda: True)
    monkeypatch.setattr(pool, "get_platform", lambda: SimpleNamespace(device_sm=89))
    monkeypatch.setattr(pool, "flashmla_supports_v41_kv_layouts", lambda: True)
    monkeypatch.setattr(dspark, "_is_sail", True)
    monkeypatch.setattr(dspark, "get_exec", pool.get_exec)
    monkeypatch.setattr(
        dspark,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=1, enable_cp_decode_attn_tp=False),
    )
    config = SimpleNamespace(
        model_type="deepseek_v41",
        q_head_norm=False,
        num_attention_heads=64,
        o_groups=8,
        head_dim=512,
        qk_rope_head_dim=64,
    )
    model = SimpleNamespace(config=config)
    direct_error = dspark.DeepseekV4ForCausalLMDSpark._direct_weight_update_error.fget
    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.is_dspark_draft = True
    with (
        pool.envs.SGLANG_DSV4_KV_LAYOUT.override(mode),
        pool.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"),
        pool.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(enabled),
    ):
        target, _ = pool.select_dsv4_kv_layout()
        draft, _ = pool.select_dsv4_kv_layout(is_dspark_draft=True)
        assert target is (pool.KVLayout.UNIFORM_FP8 if enabled else draft)
        assert draft is (pool.KVLayout.V4 if mode == "v4" else pool.KVLayout.V41_NEW)
        backend.token_to_kv_pool = SimpleNamespace(uniform_fp8=False)
        assert not backend.native_fp8

        assert pool.dsv4_swa_layout_interleaved() is draft.is_interleaved
        for gate in (False, True):
            with pool.envs.SGLANG_SAIL_DSPARK_MEGA_ATTN.override(gate):
                assert bool(direct_error(model)) is (gate and draft.is_interleaved)


@pytest.mark.parametrize("enabled", [False, True])
def test_dspark_mega_bf16_preserves_query_and_output(monkeypatch, enabled):
    from sglang.kernels.ops.attention import flash_mla_interface
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    q = torch.zeros(6, 64, 512, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    decode = mock.Mock(return_value=(out, None, None))
    monkeypatch.setattr(sail, "_load_mega", lambda: SimpleNamespace(decode=decode))
    monkeypatch.setattr(
        flash_mla_interface, "flash_mla_mega_decode", sail.flash_mla_mega_decode
    )
    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.trtllm_attn = False
    backend.is_dspark_draft = backend._swa_interleaved = True
    backend.softmax_scale = 512**-0.5
    positions = torch.arange(6, dtype=torch.int32)
    with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(enabled):
        backend.token_to_kv_pool = SimpleNamespace(uniform_fp8=False)
        for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DECODE):
            batch = SimpleNamespace(forward_mode=mode)
            assert backend.native_q_projection_positions(batch, 0, 0, 1024) is None
            result = backend._forward_mega_decode(
                forward_batch=batch,
                q=q,
                swa_k_cache=torch.empty(1, 256, 1, 528, dtype=torch.uint8),
                swa_page_indices=torch.zeros(6, 192, dtype=torch.int32),
                positions=positions,
                cos_sin_cache=torch.empty(6, 64),
                attn_sink=None,
                swa_topk_lengths=None,
                extra_k_cache=None,
                extra_indices=None,
                extra_topk_lengths=None,
                bf16_output=True,
            )
            assert result is out
            args = decode.call_args.kwargs
            assert args["q"] is q and args["token_positions"] is positions
            assert args["num_per_channels"] == 0 and "use_fp8_compute" not in args
            assert "sparse_rows" not in args
    assert sail._SAIL_MEGA_FIXED_PARAMS["num_per_channels"] == 4096


@pytest.mark.parametrize("role", ["prefill", "decode", "null"])
def test_mega_fp8_kv_layout(role, monkeypatch):
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool

    monkeypatch.setattr(pool, "is_sail", lambda: True)
    monkeypatch.setattr(pool, "_is_hip", False)
    monkeypatch.setattr(pool, "get_platform", lambda: SimpleNamespace(device_sm=89))
    monkeypatch.setattr(pool, "flashmla_supports_v41_kv_layouts", lambda: True)
    monkeypatch.setattr(
        pool, "get_disagg", lambda: SimpleNamespace(disaggregation_mode=role)
    )
    kernel = SimpleNamespace(dsv4_attn_backend="flashmla_mega")
    monkeypatch.setattr(pool, "get_exec", lambda: SimpleNamespace(kernel=kernel))
    with (
        pool.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        pool.envs.SGLANG_DSV4_KV_LAYOUT.override("v4"),
        pool.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"),
    ):
        assert pool.uses_native_fp8_uniform_kv()
        assert pool.select_dsv4_kv_layout() == (pool.KVLayout.UNIFORM_FP8, "fp8")
        for layout, option in (("v41_new", "fp8"), ("v41_new", "fp4"), ("auto", "fp4")):
            with (
                pool.envs.SGLANG_DSV4_KV_LAYOUT.override(layout),
                pool.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override(option),
            ):
                if role == "prefill":
                    assert not pool.uses_native_fp8_uniform_kv()
                    assert pool.select_dsv4_kv_layout() == (
                        pool.KVLayout.V41_NEW,
                        option,
                    )
                else:
                    with pytest.raises(ValueError, match="uniform FP8"):
                        pool.select_dsv4_kv_layout()


@pytest.mark.parametrize("rows,ratio", [(1, 0), (131, 1), (4097, 2), (32769, 2)])
def test_rotated_prefill_uses_consumer_metadata(rows, ratio):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.trtllm_attn = backend.is_dspark_draft = False
    backend.is_dsv41 = True
    core = object.__new__(mega.DSV4AttnMetadata)
    core.positions_casual = torch.arange(17, 17 + rows + 3, dtype=torch.int32)
    raw = torch.empty((rows, 512), dtype=torch.int32, device="meta")
    core.c1_sparse_raw_indices = core.c2_sparse_raw_indices = raw
    backend.forward_metadata = SimpleNamespace(core_attn_metadata=core)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    positions = backend.native_q_projection_positions
    with (
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        mock.patch.object(
            mega,
            "get_platform",
            return_value=SimpleNamespace(is_sail=True, device_sm=89),
        ),
        mock.patch.object(backend, "_use_sparse_prefill", return_value=True) as sparse,
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        pos = positions(batch, 0, ratio, rows)
        assert pos.data_ptr() == core.positions.data_ptr()
        assert torch.equal(pos, core.positions[:rows])
        api.supports_native_fp8_rotated_prefill.assert_called_once_with(
            640 if ratio else 128
        )
        backend.token_to_kv_pool = SimpleNamespace(uniform_fp8=True)
        batch.ragged_verify_layout = None
        plan = backend.q_projection_plan(batch, 0, ratio, rows, fused_qkv=True)
        assert (plan is not None) == (rows >= 4096 and ratio in (1, 2))
        sparse.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        sparse.return_value = True
        api.supports_native_fp8_rotated_prefill.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        if plan is not None:
            assert plan[1] == torch.float8_e4m3fn
            bf16 = backend.q_projection_plan(batch, 0, ratio, rows, fused_qkv=True)
            assert bf16[1] == torch.bfloat16
            assert torch.equal(bf16[0], pos)
        api.supports_native_fp8_rotated_prefill.return_value = True
        with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False):
            assert positions(batch, 0, ratio, rows) is None
        core.c1_sparse_raw_indices = torch.empty((rows, 2049), device="meta")
        assert positions(batch, 0, 1, rows) is None
        core.c1_sparse_raw_indices = None
        assert positions(batch, 0, 1, rows) is None
        core.positions_casual = core.positions.long()
        assert positions(batch, 0, 0, rows) is None


def test_sail_prefill_passes_rotated_query_as_a_view():
    from sglang.srt.hardware_backend.sail.attention import flash_mla

    q = torch.empty((17, 64, 512), dtype=torch.float8_e4m3fn)
    with mock.patch.object(flash_mla, "_load_mega") as load:
        mega = load.return_value
        args = (q, q[:, :1], None, None, None, 1.0)
        flash_mla.flash_mla_mega_prefill(*args, fp8_compute=True)
        kwargs = mega.prefill.call_args.kwargs
        assert kwargs["q"].shape == (17, 32, 64, 16)
        assert kwargs["q"].data_ptr() == q.data_ptr()
        assert kwargs["n_wv_group"] == 8
        mega.NATIVE_FP8_ROTATED_PREFILL = False
        with pytest.raises(ValueError, match="Rotated Q"):
            flash_mla.flash_mla_mega_prefill(*args, fp8_compute=True)
        flash_mla.flash_mla_mega_prefill(q.bfloat16(), *args[1:], fp8_compute=True)
        assert mega.prefill.call_args.kwargs["q"].shape == (17, 64, 512)


@pytest.mark.parametrize(
    "interleave, q8, tail, window",
    [
        (True, False, False, False),
        (False, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, False, False, True),
    ],
)
def test_uniform_cp_guard(monkeypatch, interleave, q8, tail, window):
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.layers.attention.dsa import utils

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.enable_decoder_swa_bounded_replay = tail
    backend.dsv4_prefill_backend = "flashmla_sparse_q8" if q8 else "auto"
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=True, request_window=object() if window else None
    )
    parallel = SimpleNamespace(attn_cp_size=4)
    monkeypatch.setattr(mega, "get_parallel", lambda: parallel)
    monkeypatch.setattr(utils, "is_dsa_prefill_cp_interleave", lambda: interleave)
    with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
        if interleave and not (q8 or tail or window):
            backend._validate_native_fp8_cp()
        else:
            with pytest.raises(ValueError, match="512-byte KV with CP"):
                backend._validate_native_fp8_cp()
        parallel.attn_cp_size = 1
        backend._validate_native_fp8_cp()
        parallel.attn_cp_size = 4
        backend.token_to_kv_pool.uniform_fp8 = False
        backend._validate_native_fp8_cp()


def test_uniform_reserved_pages(monkeypatch):
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        DSV41_INDEX_PAGE_SIZE as page,
    )
    from sglang.srt.model_executor import pool_configurator as pools

    kernel = SimpleNamespace(dsv4_attn_backend="flashmla_mega")
    monkeypatch.setattr(pools, "get_exec", lambda: SimpleNamespace(kernel=kernel))
    monkeypatch.setattr(pools, "uses_native_fp8_uniform_kv", lambda: True)
    cfg = object.__new__(pools.DSV4PoolConfigurator)
    cfg._unified = False
    cfg.kv_bytes = 512
    cfg.page_size = 256
    cfg.low_ratio_index_bytes = 68
    cfg.num_layers = lambda ratio: ratio
    size = 4096
    expected = 0
    for ratio in (1, 2):
        slots = (size + 256) // ratio
        reserved = ((slots + page - 1) // page + 1) * page - size // ratio
        expected += ratio * (256 * 512 + reserved * 68)
    assert cfg._get_low_ratio_kv_padding_bytes(size) == expected


def test_ernie_gated_query_contract():
    from sglang.srt.models.ernie55 import Ernie5_5HcaAttention

    layer = mock.Mock()
    q, pos, out = object(), object(), object()
    assert (
        Ernie5_5HcaAttention._compute_q_b(layer, q, pos, out, object(), object())
        is layer._gated_q_norm_rope.return_value
    )
    layer._gated_q_norm_rope.assert_called_once_with(q, pos, out)


@pytest.mark.parametrize("rows", [0, 3])
@pytest.mark.parametrize("prequantized", [None, "scalar", "row"])
@pytest.mark.parametrize("rotated", [False, True])
def test_mega_q_dispatch(monkeypatch, rows, prequantized, rotated):
    from sglang.srt.layers.quantization import w8a8_fp8 as quant

    method = object.__new__(quant.W8A8Fp8LinearMethod)
    q = torch.empty((1, rows, 16), dtype=torch.float16)
    layer = SimpleNamespace(
        weight=torch.empty(16, 32),
        weight_scale=torch.ones(32, 1),
        mega_q_b_project=mock.Mock(),
    )
    data = q.to(torch.float8_e4m3fn)
    scales = torch.ones(1 if prequantized == "scalar" else rows, 1)
    quantize = mock.Mock(return_value=(data.reshape(rows, 16), scales))
    monkeypatch.setattr(quant, "sglang_per_token_quant_fp8", quantize)
    x = (data, scales, q.dtype) if prequantized else q
    if rotated:
        pos, angles = torch.arange(rows), torch.empty(rows, 32)
        out = method.project_mega_q(layer, x, pos, angles)
    else:
        pos = angles = None
        out = method.apply(layer, x)
    assert out.shape == (1, rows, 32)
    assert out.dtype == (torch.float8_e4m3fn if rotated else q.dtype)
    assert quantize.call_count == int(rows > 0 and not prequantized)
    if rows:
        (values, sf), (w, ws), dst, p, a = layer.mega_q_b_project.call_args.args
        assert values.shape == (rows, 16) and values.dtype == torch.float8_e4m3fn
        assert sf.shape == (rows, 1) and torch.equal(sf, scales.expand(rows, 1))
        assert w.shape == (32, 16) and ws is layer.weight_scale
        assert dst.dtype == (torch.float8_e4m3fn if rotated else torch.bfloat16)
        assert p is pos and a is angles
    else:
        layer.mega_q_b_project.assert_not_called()


@pytest.mark.parametrize(
    "change",
    [
        "source",
        "gap",
        "capture",
        "stream",
        "batch",
        "metadata",
        "pointer",
        "shape",
        "ratio",
    ],
)
def test_snapshot_boundaries(monkeypatch, change):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.token_to_kv_pool = SimpleNamespace(uniform_fp8=True)
    backend.forward_metadata = object()
    config = SimpleNamespace(index_source_layer_ids=[0])
    backend.model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config)
    )
    stream = SimpleNamespace(cuda_stream=7)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: stream)
    q = torch.empty(32, 64, 512)
    args = dict(
        q=q,
        forward_batch=SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY),
        compress_ratio=1,
        swa_cache=torch.empty(1, 128, 512),
        extra_cache=torch.empty(1, 128, 512),
        swa_indices=torch.zeros(32, 128),
        extra_indices=torch.zeros(32, 512),
        swa_lengths=torch.ones(32),
        extra_lengths=torch.ones(32),
    )
    get = backend._native_verify_sparse_rows
    with (
        mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        api.native_fp8_row_capture.return_value = (1, object)
        first = get(layer_id=0, **args)
        assert first is not None and get(layer_id=1, **args) is first
        if change == "source":
            config.index_source_layer_ids.append(2)
        elif change == "capture":
            api.native_fp8_row_capture.return_value = (2, object)
        elif change == "stream":
            stream.cuda_stream += 1
        elif change == "batch":
            args["forward_batch"] = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY
            )
        elif change == "metadata":
            backend.forward_metadata = object()
        elif change == "pointer":
            args["extra_indices"] = args["extra_indices"].clone()
        elif change == "shape":
            args["q"] = q[:24]
        elif change == "ratio":
            args["compress_ratio"] = 2
        fresh = get(layer_id=3 if change == "gap" else 2, **args)
        assert fresh is not None and fresh is not first


def test_no_silent_legacy_layout(monkeypatch):
    # Load the CUDA wrapper directly, outside the platform's SAIL replacement.
    import importlib.util
    from pathlib import Path

    pytest.importorskip("flash_mla")
    path = (
        Path(__file__).resolve().parents[5]
        / "python/sglang/kernels/ops/attention/flash_mla_interface.py"
    )
    spec = importlib.util.spec_from_file_location("_cuda_mla", path)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    monkeypatch.setattr(api.flash_mla, "flash_mla_with_kvcache", lambda q: None)
    monkeypatch.setattr(api, "FlashMLASchedMeta", SimpleNamespace)
    with pytest.raises(TypeError, match="use_legacy=False"):
        api.flash_mla_with_kvcache(
            torch.empty(1, 512),
            None,
            None,
            None,
            512,
            SimpleNamespace(),
            use_legacy=False,
        )


def test_paged_zero_lifetime():
    from sglang.srt import runtime_context
    from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import _cached_zeros

    context = runtime_context.RuntimeContext(parallel=runtime_context.ParallelContext())
    with runtime_context.use_context(context):
        first = _cached_zeros(torch.device("cpu"))
        assert first is _cached_zeros(torch.device("cpu"))
        runtime_context.reset_context()
        assert first is not _cached_zeros(torch.device("cpu"))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

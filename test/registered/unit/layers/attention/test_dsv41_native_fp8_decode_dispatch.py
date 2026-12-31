from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


def test_mega_fp8_requires_uniform_cache(monkeypatch):
    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pool

    kernel = SimpleNamespace(dsv4_attn_backend="flashmla_mega")
    monkeypatch.setattr(pool, "get_exec", lambda: SimpleNamespace(kernel=kernel))
    monkeypatch.setattr(pool, "is_sail", lambda: True)
    monkeypatch.setattr(pool, "get_platform", lambda: SimpleNamespace(device_sm=89))
    monkeypatch.setattr(pool, "flashmla_supports_v41_kv_layouts", lambda: True)
    with (
        pool.envs.SGLANG_DSV4_KV_LAYOUT.override("auto"),
        pool.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("fp4"),
        pool.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False),
    ):
        assert pool.select_dsv4_kv_layout() == (pool.KVLayout.V41_NEW, "fp4")
        with pool.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True):
            with pytest.raises(ValueError, match="uniform FP8"):
                pool.select_dsv4_kv_layout()
            with pool.envs.SGLANG_DSV4_COMPRESSED_KV_LAYOUT.override("auto"):
                assert pool.select_dsv4_kv_layout() == (
                    pool.KVLayout.UNIFORM_FP8,
                    "fp8",
                )


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("prefill_supported", [False, True])
def test_mega_fp8_dispatch_checks_prefill_capability(
    monkeypatch, enabled, prefill_supported
):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_backend as base
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setattr(
        mega, "get_platform", lambda: SimpleNamespace(is_sail=True, device_sm=89)
    )
    monkeypatch.setattr(base, "is_cp_active", lambda _: False)
    monkeypatch.setattr(base, "get_platform", lambda: SimpleNamespace(is_sm120=False))
    backend = object.__new__(mega.DeepseekV4MegaAttnBackend)
    backend.is_dsv41 = True
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=enabled,
        get_extra_key_bytes_per_token=lambda _: 512 if enabled else 288,
    )
    backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
    backend.trtllm_attn = backend.is_dspark_draft = False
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
        backend._init_native_fp8()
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
        backend._init_native_fp8()
        pos = positions(batch, 0, ratio, rows)
        assert pos.data_ptr() == core.positions.data_ptr()
        assert torch.equal(pos, core.positions[:rows])
        api.supports_native_fp8_rotated_prefill.assert_called_once_with(
            640 if ratio else 128
        )
        sparse.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        sparse.return_value = True
        api.supports_native_fp8_rotated_prefill.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        api.supports_native_fp8_rotated_prefill.return_value = True
        with mega.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False):
            backend._init_native_fp8()
            assert positions(batch, 0, ratio, rows) is None
        backend._init_native_fp8()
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
        flash_mla.flash_mla_mega_prefill(*args, use_fp8_compute=True)
        kwargs = mega.prefill.call_args.kwargs
        assert kwargs["q"].shape == (17, 32, 64, 16)
        assert kwargs["q"].data_ptr() == q.data_ptr()
        assert kwargs["n_wv_group"] == 8
        mega.NATIVE_FP8_ROTATED_PREFILL = False
        with pytest.raises(ValueError, match="Rotated Q"):
            flash_mla.flash_mla_mega_prefill(*args, use_fp8_compute=True)
        flash_mla.flash_mla_mega_prefill(q.bfloat16(), *args[1:], use_fp8_compute=True)
        assert mega.prefill.call_args.kwargs["q"].shape == (17, 64, 512)


def test_ernie_hca_keeps_gated_query_with_batch_context():
    from sglang.srt.models.ernie55 import Ernie5_5HcaAttention

    layer = object.__new__(Ernie5_5HcaAttention)
    torch.nn.Module.__init__(layer)
    q, positions, out = object(), object(), object()
    with mock.patch.object(layer, "_gated_q_norm_rope", return_value=out) as compute:
        assert layer._compute_q_b(q, positions, out, object(), object()) is out
        compute.assert_called_once_with(q, positions, out)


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
        backend._init_native_fp8()
        assert not backend.native_fp8 and not backend._native_prefill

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
        backend._init_native_fp8()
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


@pytest.mark.parametrize(
    "setting,match",
    [
        ("cp_q8", "CP"),
        ("cp_env", "CP"),
        ("bf16_source", "BF16_KV_QUANT_SOURCE"),
        ("online_c128", "ONLINE_COMPRESS"),
    ],
)
def test_native_rejects_incompatible_writers(monkeypatch, setting, match):
    from sglang.srt.arg_groups import deepseek_v4_hook as hook
    from sglang.srt.utils import device

    cfg = SimpleNamespace(
        dsv4_attn_backend="flashmla_mega",
        dsv4_prefill_backend=(
            "flashmla_sparse_q8" if setting == "cp_q8" else "flashmla_sparse"
        ),
        enable_encoder_swa_bounded_replay=False,
        enable_decoder_swa_bounded_replay=False,
        attn_cp_size=2 if setting.startswith("cp") else 1,
        enable_prefill_cp=setting.startswith("cp"),
        speculative_algorithm="DSPARK",
        enable_hisparse=False,
        enable_two_batch_overlap=False,
        pp_size=1,
        disaggregation_mode="null",
        attn_dp_size=1,
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=hook.Backend.DISABLED)
        ),
        cp_strategy="interleave",
        dp_size=1,
        tp_size=2,
        moe_a2a_backend="megamoe",
    )
    model = SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41"),
        compress_ratios=[1, 2, 128],
    )
    monkeypatch.setattr(hook, "model_config_of", lambda _: model)
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    monkeypatch.setattr(device, "is_sail", lambda: True)
    monkeypatch.setattr(hook, "attn_dp_enabled_of", lambda _: False)
    monkeypatch.delenv("SGLANG_DSV4_Q8KV8_PREFILL", raising=False)
    if setting == "cp_env":
        monkeypatch.setenv("SGLANG_DSV4_Q8KV8_PREFILL", "1")
    with (
        hook.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        hook.envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.override(
            setting == "bf16_source"
        ),
        hook.envs.SGLANG_OPT_USE_ONLINE_COMPRESS.override(setting == "online_c128"),
    ):
        with pytest.raises(ValueError, match=match):
            hook.validate_deepseek_v41_features(cfg)
        with hook.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(False):
            hook.validate_deepseek_v41_features(cfg)
        if setting.startswith("cp"):
            with hook.envs.SGLANG_DSV4_Q8KV8_PREFILL.override(False):
                hook.validate_deepseek_v41_features(cfg)
        elif setting == "online_c128":
            model.compress_ratios = [1, 2]
            hook.validate_deepseek_v41_features(cfg)


@pytest.mark.parametrize(
    "encoder,cp_size,prefill_cp",
    [(True, 1, False), (False, 2, False), (False, 1, True)],
)
def test_reject_unsupported_uniform_swa_replay(
    monkeypatch, encoder, cp_size, prefill_cp
):
    from sglang.srt.arg_groups import deepseek_v4_hook as hook

    cfg = SimpleNamespace(
        dsv4_attn_backend="flashmla_mega",
        enable_encoder_swa_bounded_replay=encoder,
        enable_decoder_swa_bounded_replay=not encoder,
        attn_cp_size=cp_size,
        enable_prefill_cp=prefill_cp,
    )
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"))
    monkeypatch.setattr(hook, "model_config_of", lambda _: model)
    monkeypatch.setattr(hook, "resolving_view", lambda _: cfg)
    mode = "encoder" if encoder else "decoder"
    with (
        hook.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(True),
        pytest.raises(ValueError, match=f"{mode}-swa-bounded-replay"),
    ):
        hook.validate_deepseek_v41_features(cfg)


@pytest.mark.parametrize("rows", [32, 256, 1024])
def test_verify_snapshot_lifetime(rows):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_mega_backend as mega
    from sglang.srt.model_executor.forward_mode import ForwardMode

    b = object.__new__(mega.DeepseekV4MegaAttnBackend)
    b.native_fp8 = True
    b.model_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_source_layer_ids=[0, 2])
        )
    )
    b.forward_metadata = SimpleNamespace()
    fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    q = torch.empty(rows, 64, 512, dtype=torch.bfloat16)
    cache = torch.empty(2, 128, 1, 512, dtype=torch.float8_e4m3fn)
    sw = torch.empty(rows, 128, dtype=torch.int32)
    ids = torch.empty(rows, 512, dtype=torch.int32)
    lens = torch.ones(rows, dtype=torch.int32)

    def call(i):
        return b._native_verify_sparse_rows(
            q, i, fb, 2, cache, cache, sw, ids, lens, lens
        )

    with (
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
        mock.patch.object(
            torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=7)
        ) as stream,
    ):
        api.native_fp8_row_capture.return_value = (123, object)
        assert call(0) is None
        api.native_fp8_row_capture.assert_not_called()
        q = torch.empty_like(q, dtype=torch.float8_e4m3fn)
        r0, r1, r2, r3 = [call(i) for i in range(4)]
        assert r0 is not None and r0 is r1 and r1 is not r2 and r2 is r3
        ids = ids.clone()
        r4 = call(4)
        assert r4 is not r3
        api.native_fp8_row_capture.return_value = (124, object)
        r5 = call(5)
        assert r5 is not r4 and call(7) is not r5
        r8 = call(8)
        stream.return_value.cuda_stream = 8
        assert call(9) is not r8
        api.native_fp8_row_capture.return_value = (0, None)
        assert call(10) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

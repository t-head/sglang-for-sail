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
        sparse.return_value = False
        assert positions(batch, 0, ratio, rows) is None
        sparse.return_value = True
        api.supports_native_fp8_rotated_prefill.return_value = False
        assert positions(batch, 0, ratio, rows) is None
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

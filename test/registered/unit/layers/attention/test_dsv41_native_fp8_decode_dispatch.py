from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize("decode_fp8", [False, True])
@pytest.mark.parametrize("prefill_fp8", [False, True])
def test_mega_decode_fp8_dispatch_is_independent(monkeypatch, decode_fp8, prefill_fp8):
    from sglang.kernels.ops import attention
    from sglang.srt.layers.attention import deepseek_v4_backend as base
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        DeepseekV4MegaAttnBackend,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setenv("SGLANG_OPT_DSV41_MEGA_FP8_PREFILL", str(int(prefill_fp8)))
    monkeypatch.setattr(base, "is_cp_active", lambda _: False)
    monkeypatch.setattr(base, "get_platform", lambda: SimpleNamespace(is_sm120=False))
    backend = object.__new__(DeepseekV4MegaAttnBackend)
    backend.token_to_kv_pool = SimpleNamespace(
        uniform_fp8=decode_fp8, get_extra_key_bytes_per_token=lambda _: 288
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
        swa_k_cache=torch.empty(1, 1, 1, 512 if decode_fp8 else 528),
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
        base.envs.SGLANG_OPT_DSV41_MEGA_FP8.override(decode_fp8),
        base.envs.SGLANG_OPT_FLASHMLA_SPARSE_PREFILL.override(False),
        mock.patch.object(attention, "flash_mla_interface", create=True) as api,
    ):
        assert backend._use_sparse_prefill(batch, num_qo_tokens=1) is decode_fp8
        if decode_fp8:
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
                api.flash_mla_mega_decode.call_args.kwargs["use_fp8_compute"]
                is decode_fp8
            )

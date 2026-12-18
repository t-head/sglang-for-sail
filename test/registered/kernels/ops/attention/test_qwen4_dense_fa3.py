"""SAIL dense FA3 causal bounds with BF16 and FP8 paged KV."""

import pytest
import torch

from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=35, suite="extra-test-1-gpu-ppu")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_sail(), reason="requires SAIL FA3"
)

FA3_KV_DTYPES = [
    torch.bfloat16,
    pytest.param(
        torch.float8_e4m3fn,
        marks=pytest.mark.skipif(
            torch.cuda.is_available() and is_sail() and get_device_sm() == 80,
            reason="810E dense FA3 supports FP16/BF16 only, not FP8",
        ),
    ),
]


@pytest.mark.parametrize("draft_backend", [None, "fa3"])
def test_dense_draft_uses_normal_fa3_factory(draft_backend):
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
        SailFlashAttentionBackend,
        SailFlashAttentionMultiStepBackend,
    )
    from sglang.srt.runtime_context import get_context
    from sglang.srt.speculative.draft_utils import DraftBackendFactory

    config = SimpleNamespace()
    runner = SimpleNamespace(
        draft_attention_backend=draft_backend,
        model_config=SimpleNamespace(hf_config=config, hf_text_config=config),
        runner_ids=object(),
    )
    with (
        envs.SGLANG_SAIL_QSA_FA3_DENSE_ATTN.override(True),
        patch.object(SailFlashAttentionBackend, "__init__", return_value=None),
        get_context().override_server_args(
            attention_backend="fa3",
            speculative_attention_mode="prefill",
        ),
    ):
        factory = DraftBackendFactory(runner, 1, 3, qsa_profile=SimpleNamespace())
        assert factory.qsa_profile is None
        extend = factory.create_draft_extend_backend()
        decode = factory.create_decode_backend()
        assert isinstance(extend, SailFlashAttentionBackend)
        assert isinstance(decode, SailFlashAttentionMultiStepBackend)
        assert len(decode.attn_backends) == 2
        for backend in [extend, decode, *decode.attn_backends]:
            assert backend.prefill_attention_backend_str == "fa3"
            assert backend.decode_attention_backend_str == "fa3"


@pytest.mark.parametrize("dtype", FA3_KV_DTYPES)
@pytest.mark.parametrize(
    "batch,length,prefix", [(1, 128, 0), (2, 257, 63), (1, 2049, 0), (1, 4096, 0)]
)
def test_causal_paged_dense_matches_reference(dtype, batch, length, prefix):
    from sglang.srt.hardware_backend.sail.attention.flash_attention import (
        flash_attn_with_kvcache,
    )

    torch.manual_seed(1234)
    heads, kvheads, dim, page = 12, 1, 256, 64
    total = ((length + page - 1) // page) * page
    k = torch.randn(
        batch * total, kvheads, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    v = torch.randn_like(k.to(torch.bfloat16)).to(dtype)
    q = torch.randn(
        batch * (length - prefix), heads, dim, device="cuda", dtype=torch.bfloat16
    ).to(dtype)
    cu = torch.arange(batch + 1, device="cuda", dtype=torch.int32) * (length - prefix)
    # Scramble physical pages so a contiguous-cache assumption cannot pass.
    perm = torch.randperm(batch * total // page, device="cuda")
    physical_k, physical_v = torch.empty_like(k), torch.empty_like(v)
    physical_k.view(-1, page, kvheads, dim)[perm] = k.view(-1, page, kvheads, dim)
    physical_v.view(-1, page, kvheads, dim)[perm] = v.view(-1, page, kvheads, dim)
    out = flash_attn_with_kvcache(
        q=q,
        k_cache=physical_k.view(-1, page, kvheads, dim),
        v_cache=physical_v.view(-1, page, kvheads, dim),
        cache_seqlens=torch.full((batch,), length, device="cuda", dtype=torch.int32),
        page_table=perm.int().view(batch, -1),
        cu_seqlens_q=cu,
        max_seqlen_q=length - prefix,
        causal=True,
        softmax_scale=dim**-0.5,
    )
    assert torch.isfinite(out).all()
    selected = torch.linspace(0, length - prefix - 1, 16, device="cuda").long().unique()
    for b in range(batch):
        qq = (
            q[b * (length - prefix) : (b + 1) * (length - prefix)][selected]
            .float()
            .transpose(0, 1)
        )
        kk = (
            k[b * total : b * total + length]
            .float()
            .transpose(0, 1)
            .expand(heads, -1, -1)
        )
        vv = (
            v[b * total : b * total + length]
            .float()
            .transpose(0, 1)
            .expand(heads, -1, -1)
        )
        logits = qq @ kk.transpose(-1, -2) * dim**-0.5
        mask = (
            torch.arange(length, device="cuda")[None, :] > (selected + prefix)[:, None]
        )
        logits.masked_fill_(mask, float("-inf"))
        ref = (logits.softmax(-1) @ vv).transpose(0, 1)
        actual = out[b * (length - prefix) : (b + 1) * (length - prefix)][
            selected
        ].float()
        # FP8 FA3 also quantizes intermediate attention probabilities.
        tolerance = 0.05 if dtype == torch.float8_e4m3fn else 0.005
        torch.testing.assert_close(actual, ref, rtol=tolerance, atol=tolerance)
        relative_l2 = (actual - ref).norm() / ref.norm().clamp_min(1e-6)
        assert relative_l2 < (0.025 if dtype == torch.float8_e4m3fn else 0.005)


@pytest.mark.parametrize("dtype", FA3_KV_DTYPES)
def test_one_token_decode_writes_qsa_pool_and_matches_reference(dtype):
    from types import SimpleNamespace

    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
        SailFlashAttentionBackend,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import get_context

    torch.manual_seed(761)
    heads, dim, page, prefix = 12, 256, 64, 129
    length = prefix + 1
    with get_context().override_server_args(attention_backend="fa3"):
        pool = QSATokenToKVPool(
            size=256,
            dtype=dtype,
            page_size=page,
            head_num=1,
            head_dim=dim,
            full_attention_layer_ids=[0],
            device="cuda",
            mamba_pool=None,
            qsa_index_kv_heads=1,
            qsa_index_head_dim=128,
            qsa_compress_ratio=4,
            qsa_token_topk=2048,
            num_request_slots=2,
        )
        # Reserve page zero and scramble all three physical pages.
        pages = torch.tensor([3, 1, 2], device="cuda", dtype=torch.int32)
        slots = (pages[:, None] * page + torch.arange(page, device="cuda")).flatten()[
            :length
        ]
        req_to_token = torch.zeros(2, 512, dtype=torch.int32, device="cuda")
        req_to_token[1, :length] = slots
        req_pool = SimpleNamespace(
            req_to_token=req_to_token, row_width=req_to_token.shape[1], size=1
        )
        runner = SimpleNamespace(
            sliding_window_size=None,
            model_config=SimpleNamespace(
                is_encoder_decoder=False,
                context_len=512,
                attention_arch=AttentionArch.MHA,
                is_local_attention_model=False,
                head_dim=dim,
                hf_text_config=SimpleNamespace(num_attention_heads=heads),
                get_num_kv_heads=lambda _: 1,
            ),
            device="cuda",
            req_to_token_pool=req_pool,
            token_to_kv_pool=pool,
            kv_cache_dtype=dtype,
            kv_cache_dtype_str="auto" if dtype == torch.bfloat16 else "fp8_e4m3",
            page_size=page,
            is_draft_worker=False,
            runner_ids=RunnerIds(
                req_to_token=req_to_token,
                token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
                token_to_kv_pool=pool,
                page_size=page,
                device="cuda",
            ),
        )
        backend = SailFlashAttentionBackend(runner)
        layer = RadixAttention(heads, dim, dim**-0.5, num_kv_heads=1, layer_id=0)
        q = torch.randn(1, heads, dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(length, 1, dim, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        key_cache = pool.get_key_buffer(0)
        value_cache = pool.get_value_buffer(0)
        key_cache.fill_(8)
        value_cache.fill_(-6)
        key_cache[slots[:-1]] = k[:-1].to(dtype)
        value_cache[slots[:-1]] = v[:-1].to(dtype)
        expected_k, expected_v = key_cache.float().clone(), value_cache.float().clone()
        expected_k[slots[-1:]] = k[-1:].to(dtype).float()
        expected_v[slots[-1:]] = v[-1:].to(dtype).float()
        index_buffers = [
            *pool.qsa_key_state_buffer_pool,
            *pool.qsa_compressed_k_buffer_pool,
        ]
        for buffer in index_buffers:
            buffer.fill_(0.25)
        index_snapshots = [buffer.clone() for buffer in index_buffers]
        batch = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=1,
            input_ids=torch.zeros(1, dtype=torch.int64, device="cuda"),
            req_pool_indices=torch.ones(1, dtype=torch.int64, device="cuda"),
            seq_lens=torch.tensor([length], device="cuda"),
            seq_lens_cpu=torch.tensor([length]),
            seq_lens_sum=length,
            out_cache_loc=slots[-1:],
        )
        backend.init_forward_metadata(batch)
        actual = backend.forward_decode(q, k[-1:], v[-1:], layer, batch).view_as(q)
        torch.testing.assert_close(key_cache.float(), expected_k, rtol=0, atol=0)
        torch.testing.assert_close(value_cache.float(), expected_v, rtol=0, atol=0)
        for buffer, snapshot in zip(index_buffers, index_snapshots):
            torch.testing.assert_close(buffer, snapshot, rtol=0, atol=0)
        # FA3 casts Q to the cache dtype for ordinary FP8 decode.
        qq = q.to(dtype).float().transpose(0, 1)
        kk = k.to(dtype).float().transpose(0, 1).expand(heads, -1, -1)
        vv = v.to(dtype).float().transpose(0, 1).expand(heads, -1, -1)
        reference = ((qq @ kk.transpose(-1, -2)) * dim**-0.5).softmax(-1) @ vv
        reference = reference.transpose(0, 1)
        tolerance = 0.05 if dtype == torch.float8_e4m3fn else 0.005
        torch.testing.assert_close(
            actual.float(), reference, rtol=tolerance, atol=tolerance
        )
        assert (actual.float() - reference).norm() / reference.norm().clamp_min(
            1e-6
        ) < (0.025 if dtype == torch.float8_e4m3fn else 0.005)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

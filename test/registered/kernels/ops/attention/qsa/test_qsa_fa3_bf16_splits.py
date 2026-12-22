"""Unit tests for BF16 _prepare_qsa reuse and adaptive num_splits on SAIL FA3 QSA."""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.qsa_flashattn import recommended_num_splits
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


def test_recommended_num_splits_bf16_sm39():
    # TP=1 (Hkv=2): 5 * 39 = 195 CTAs, floor(195 / base) when splits >= 3
    # (avoids tail-wave spill at base_ctas in {20, 28, 40}), capped by width // 64
    expected_hkv2 = {
        1: 32,
        2: 32,
        4: 24,
        8: 12,
        10: 9,
        12: 8,
        14: 6,
        16: 6,
        20: 4,
        24: 4,
        32: 3,
        48: 2,
        64: 2,
        96: 1,
        128: 1,
        256: 1,
    }
    for rows, exp in expected_hkv2.items():
        got = recommended_num_splits(rows, 2, 2048, sm_count=39, fp8=False)
        assert got == exp, f"Hkv=2 rows={rows}: got {got}, expected {exp}"

    # TP=2/4/8 (Hkv=1), including base_ctas in {20, 28, 40, 64, 96, 128}
    expected_hkv1 = {
        8: 24,
        16: 12,
        20: 9,
        28: 6,
        32: 6,
        40: 4,
        64: 3,
        96: 2,
        128: 2,
        256: 1,
    }
    for rows, exp in expected_hkv1.items():
        got = recommended_num_splits(rows, 1, 2048, sm_count=39, fp8=False)
        assert got == exp, f"Hkv=1 rows={rows}: got {got}, expected {exp}"


def test_recommended_num_splits_bounds_and_short_k():
    assert recommended_num_splits(0, 2, 2048, sm_count=39) == 1
    assert recommended_num_splits(8, 0, 2048, sm_count=39) == 1
    assert recommended_num_splits(8, 2, 0, sm_count=39) == 1
    assert recommended_num_splits(8, 2, 64, sm_count=39) == 1
    assert recommended_num_splits(8, 2, 128, sm_count=39) == 2
    assert recommended_num_splits(1, 2, 2048, sm_count=39) == 32
    assert recommended_num_splits(1, 1, 8192, sm_count=39) == 64


@pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89, reason="requires SAIL FA3 on 890P"
)
@pytest.mark.parametrize("graph_mode", [False, True])
def test_bf16_paged_attention_uses_prepare_qsa_and_adaptive_splits(
    monkeypatch, graph_mode
):
    native = qsa._resolve_ppu_fa3_qsa_with_kvcache()
    assert native is not None, "SAIL FlashAttention must be built with QSA"
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    torch.manual_seed(29)
    calls = []

    def traced_attention(q_query, k_cache, v_cache, **kwargs):
        calls.append(dict(q=q_query, k_cache=k_cache, v_cache=v_cache, **kwargs))
        return native(q_query, k_cache, v_cache, **kwargs)

    monkeypatch.setattr(
        qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: traced_attention
    )

    def i32(data):
        return torch.tensor(data, dtype=torch.int32, device="cuda")

    rows_n, hq, hkv, d, width = 8, 24, 2, 256, 256
    q = torch.randn(rows_n, hq, d, dtype=torch.bfloat16, device="cuda") * 0.5
    k = torch.randn(512, hkv, d, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(512, hkv, d, dtype=torch.bfloat16, device="cuda") * 0.5
    table = torch.randint(0, 512, (rows_n, 300), dtype=torch.int32, device="cuda")
    indices = torch.randint(0, 300, (rows_n, width), dtype=torch.int32, device="cuda")
    indices[0, 5::10] = -1
    indices[2, :] = 999
    row_to_batch = i32(list(range(rows_n)))
    request_ids = i32([(i * 3) % rows_n for i in range(rows_n)])
    lengths = i32([300, 128, 0, 64, 200, 17, 1, 299])
    cache = SimpleNamespace(
        view=SimpleNamespace(), key=lambda: k, value=lambda: v, kv=lambda: (k, v)
    )
    backend = qsa.QwenSparseAttnBackend()
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: cache)
    )
    backend.forward_metadata = SimpleNamespace(
        token_to_batch_idx=row_to_batch,
        sequence_lengths=lengths,
        token_slot_table=table,
        row_req_pool_indices=request_ids,
        req_to_token=table,
        is_cuda_graph=graph_mode,
        fa2_cu_seqlens_q=i32(list(range(rows_n + 1))),
    )
    monkeypatch.setattr(backend, "_expand_block_indices", lambda idx, _: idx)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=hq, head_dim=d, scaling=d**-0.5)

    def check_ref(out, call, req_map):
        assert call["q"].dtype == torch.bfloat16
        assert (
            call["k_cache"].shape[1] == 64
        )  # confirms sparse_qsa_flashattn / _prepare_qsa path
        assert call["k_cache"].data_ptr() == k.data_ptr()
        assert call["v_cache"].data_ptr() == v.data_ptr()
        assert call["num_splits"] == recommended_num_splits(
            rows_n, hkv, width, device=q.device, fp8=False
        )
        assert call["q_descale"] is None
        k32, v32 = k.float(), v.float()
        g = hq // hkv
        expected = torch.zeros_like(q, dtype=torch.float32)
        for r in range(rows_n):
            req = int(req_map[r].item())
            ln = int(lengths[r].item())
            sel = indices[r].long()
            sel = sel[(sel >= 0) & (sel < min(ln, table.shape[1]))]
            slots = table[req, sel].long()
            slots = slots[(slots >= 0) & (slots < k.shape[0])]
            assert call["cache_seqlens"][r].item() == slots.numel()
            if slots.numel():
                for hk in range(hkv):
                    qh = q[r, hk * g : (hk + 1) * g].float()
                    kh = k32[slots, hk]
                    vh = v32[slots, hk]
                    p = ((qh @ kh.T) * layer.scaling).softmax(dim=-1)
                    expected[r, hk * g : (hk + 1) * g] = p @ vh
        torch.testing.assert_close(
            out.float(), expected.flatten(1), rtol=0.02, atol=0.01
        )

    def forward():
        return backend._forward_paged_attention(q, layer, None, indices)

    res = forward()
    assert len(calls) == 1
    req_map = request_ids if graph_mode else row_to_batch
    check_ref(res, calls[-1], req_map)

    if graph_mode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            res = forward()
        for shift in (5, 13):
            q.mul_(0.8)
            request_ids.copy_(request_ids.roll(1))
            table.copy_((table + shift).remainder(k.shape[0]))
            lengths.copy_(lengths.roll(1))
            indices.copy_(indices.roll(1, 0))
            graph.replay()
            check_ref(res, calls[-1], req_map)


@pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89, reason="requires SAIL FA3 on 890P"
)
def test_bf16_non_page64_falls_back_to_page1_with_adaptive_splits(monkeypatch):
    native = qsa._resolve_ppu_fa3_qsa_with_kvcache()
    assert native is not None
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    torch.manual_seed(31)
    calls = []

    def traced(q, k_cache, v_cache, **kwargs):
        calls.append(dict(q=q, k_cache=k_cache, v_cache=v_cache, **kwargs))
        return native(q=q, k_cache=k_cache, v_cache=v_cache, **kwargs)

    monkeypatch.setattr(qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: traced)
    rows_n, hq, hkv, d, width = 8, 24, 2, 256, 256
    q = torch.randn(rows_n, hq, d, dtype=torch.bfloat16, device="cuda") * 0.5
    # 130 slots is not divisible by 64 -> must fall back to _forward_fa3_qsa_sparse (page_size=1)
    k = torch.randn(130, hkv, d, dtype=torch.bfloat16, device="cuda") * 0.5
    v = torch.randn(130, hkv, d, dtype=torch.bfloat16, device="cuda") * 0.5
    table = torch.randint(0, 130, (rows_n, 200), dtype=torch.int32, device="cuda")
    indices = torch.full((rows_n, width), -1, dtype=torch.int32, device="cuda")
    indices[:, :128] = torch.randint(
        0, 128, (rows_n, 128), dtype=torch.int32, device="cuda"
    )
    lengths = torch.full((rows_n,), 128, dtype=torch.int32, device="cuda")
    cache = SimpleNamespace(
        view=SimpleNamespace(), key=lambda: k, value=lambda: v, kv=lambda: (k, v)
    )
    backend = qsa.QwenSparseAttnBackend()
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: cache)
    )
    backend.forward_metadata = SimpleNamespace(
        token_to_batch_idx=torch.arange(rows_n, dtype=torch.int32, device="cuda"),
        sequence_lengths=lengths,
        token_slot_table=table,
        row_req_pool_indices=None,
        req_to_token=None,
        is_cuda_graph=False,
        fa2_cu_seqlens_q=None,
    )
    monkeypatch.setattr(backend, "_expand_block_indices", lambda idx, _: idx)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=hq, head_dim=d, scaling=d**-0.5)
    out = backend._forward_paged_attention(q, layer, None, indices)
    assert out.shape == (rows_n, hq * d)
    assert len(calls) == 1
    assert calls[0]["k_cache"].shape[1] == 1
    expected_splits = recommended_num_splits(
        rows_n, hkv, width, device=q.device, fp8=False
    )
    assert expected_splits > 1
    assert calls[0]["num_splits"] == expected_splits

    k32, v32 = k.float(), v.float()
    g = hq // hkv
    expected = torch.zeros_like(q, dtype=torch.float32)
    for r in range(rows_n):
        sel = indices[r, :128].long()
        slots = table[r, sel].long()
        for hk in range(hkv):
            qh = q[r, hk * g : (hk + 1) * g].float()
            kh = k32[slots, hk]
            vh = v32[slots, hk]
            p = ((qh @ kh.T) * layer.scaling).softmax(dim=-1)
            expected[r, hk * g : (hk + 1) * g] = p @ vh
    torch.testing.assert_close(out.float(), expected.flatten(1), rtol=0.02, atol=0.01)


def test_forward_fa3_qsa_sparse_explicit_num_splits(monkeypatch):
    recorded = []

    def fake_attention(q, k_cache, v_cache, **kwargs):
        recorded.append(kwargs["num_splits"])
        return torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2]), dtype=q.dtype, device=q.device
        )

    monkeypatch.setattr(
        qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: fake_attention
    )
    rows_n, hq, hkv, d, width = 2, 24, 2, 256, 256
    q = torch.zeros(rows_n, hq, d, dtype=torch.bfloat16)
    k = torch.zeros(64, hkv, d, dtype=torch.bfloat16)
    v = torch.zeros(64, hkv, d, dtype=torch.bfloat16)
    table = torch.zeros((rows_n, 256), dtype=torch.int32)
    indices = torch.zeros((rows_n, width), dtype=torch.int32)
    lengths = torch.full((rows_n,), 64, dtype=torch.int32)
    backend = qsa.QwenSparseAttnBackend()
    metadata = SimpleNamespace(
        token_to_batch_idx=torch.arange(rows_n, dtype=torch.int32),
        sequence_lengths=lengths,
        token_slot_table=table,
        row_req_pool_indices=None,
        req_to_token=None,
        is_cuda_graph=False,
    )
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=hq, head_dim=d, scaling=d**-0.5)

    # Single-token extend calls pass max_seqlen_q=1 without num_splits and must stay at 0.
    backend._forward_fa3_qsa_sparse(q, k, v, layer, metadata, indices, max_seqlen_q=1)
    assert recorded[-1] == 0

    backend._forward_fa3_qsa_sparse(
        q, k, v, layer, metadata, indices, max_seqlen_q=1, num_splits=7
    )
    assert recorded[-1] == 7


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA device")
def test_paged_attention_fallback_keeps_zero_splits_off_sm89(monkeypatch):
    recorded = []

    def fake_attention(q, k_cache, v_cache, **kwargs):
        recorded.append(kwargs["num_splits"])
        return torch.zeros(
            (q.shape[0], q.shape[1], q.shape[2]), dtype=q.dtype, device=q.device
        )

    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    monkeypatch.setattr(qsa, "_is_npu", False)
    monkeypatch.setattr(
        qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: fake_attention
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _=None: (8, 0))

    rows_n, hq, hkv, d, width = 8, 24, 2, 256, 256
    q = torch.zeros(rows_n, hq, d, dtype=torch.bfloat16, device="cuda")
    k = torch.zeros(128, hkv, d, dtype=torch.bfloat16, device="cuda")
    v = torch.zeros(128, hkv, d, dtype=torch.bfloat16, device="cuda")
    table = torch.zeros((rows_n, 256), dtype=torch.int32, device="cuda")
    indices = torch.zeros((rows_n, width), dtype=torch.int32, device="cuda")
    lengths = torch.full((rows_n,), 128, dtype=torch.int32, device="cuda")
    cache = SimpleNamespace(
        view=SimpleNamespace(), key=lambda: k, value=lambda: v, kv=lambda: (k, v)
    )
    backend = qsa.QwenSparseAttnBackend()
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: cache)
    )
    backend.forward_metadata = SimpleNamespace(
        token_to_batch_idx=torch.arange(rows_n, dtype=torch.int32, device="cuda"),
        sequence_lengths=lengths,
        token_slot_table=table,
        row_req_pool_indices=None,
        req_to_token=None,
        is_cuda_graph=False,
        fa2_cu_seqlens_q=None,
    )
    monkeypatch.setattr(backend, "_expand_block_indices", lambda idx, _: idx)
    monkeypatch.setattr(backend, "_fa3_qsa_supported", lambda *a, **kw: True)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=hq, head_dim=d, scaling=d**-0.5)

    out = backend._forward_paged_attention(q, layer, None, indices)
    assert out.shape == (rows_n, hq * d)
    assert recorded == [0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

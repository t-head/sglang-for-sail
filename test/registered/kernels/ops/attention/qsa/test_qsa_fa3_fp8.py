"""Native E4M3 QSA Decode/VERIFY with dynamic Q scaling on SAIL."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")

pytestmark = pytest.mark.skipif(
    not is_sail() or get_device_sm() != 89, reason="requires SAIL FA3 on 890P"
)


def _check_output(result, call, q, k, v, table, lengths, indices, request_rows):
    kv_heads = k.shape[1]
    group = q.shape[1] // kv_heads
    q_heads = q.float().reshape(q.shape[0], kv_heads, group, q.shape[2])
    descale = (q_heads.abs().amax((2, 3)) / 448).clamp_min(1e-12)
    assert call["q"].dtype == call["k_cache"].dtype == call["v_cache"].dtype
    assert call["q"].dtype == torch.float8_e4m3fn
    assert call["k_cache"].data_ptr() == k.data_ptr()
    assert call["v_cache"].data_ptr() == v.data_ptr()
    torch.testing.assert_close(call["q_descale"], descale)
    torch.testing.assert_close(call["k_descale"], torch.ones_like(descale))
    torch.testing.assert_close(call["v_descale"], torch.ones_like(descale))

    k_fp32, v_fp32 = k.float(), v.float()
    dequant_q = call["q"].float().reshape_as(q_heads) * descale[:, :, None, None]
    expected = torch.zeros_like(q_heads)
    counts = []
    for row, (request, length) in enumerate(
        zip(request_rows.tolist(), lengths.tolist())
    ):
        selected = indices[row].long()
        selected = selected[(selected >= 0) & (selected < min(length, table.shape[1]))]
        slots = table[request, selected].long()
        slots = slots[(slots >= 0) & (slots < k.shape[0])]
        counts.append(slots.numel())
        torch.testing.assert_close(
            call["page_table"][row, 0, : slots.numel()].long(), slots
        )
        if slots.numel():
            logits = torch.einsum("hgd,shd->hgs", dequant_q[row], k_fp32[slots])
            probs = (logits * q.shape[-1] ** -0.5).softmax(dim=-1)
            expected[row] = torch.einsum("hgs,shd->hgd", probs, v_fp32[slots])
    assert call["cache_seqlens"].tolist() == counts
    torch.testing.assert_close(
        result.float(), expected.flatten(1), rtol=0.03, atol=0.02
    )


@pytest.mark.parametrize("graph_mode", [False, True])
def test_fp8_paged_attention_scales_compaction_and_live_replay(monkeypatch, graph_mode):
    native = qsa._resolve_ppu_fa3_qsa_with_kvcache()
    assert native is not None, "SAIL FlashAttention must be built with QSA"
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", "1")
    torch.manual_seed(19)
    calls = []

    def traced_attention(q_query, k_cache, v_cache, **kwargs):
        calls.append(dict(q=q_query, k_cache=k_cache, v_cache=v_cache, **kwargs))
        return native(q_query, k_cache, v_cache, **kwargs)

    monkeypatch.setattr(
        qsa, "_resolve_ppu_fa3_qsa_with_kvcache", lambda: traced_attention
    )

    def i32(data):
        return torch.tensor(data, dtype=torch.int32, device="cuda")

    q = torch.randn(3, 4, 512, dtype=torch.bfloat16, device="cuda")[..., ::2]
    q[0].zero_()
    q[1:, :2].mul_(0.125)
    k, v = [
        torch.randn(128, 2, 256, device="cuda", dtype=torch.bfloat16)
        .mul_(0.25)
        .to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    indices = i32([[0, -1, 2, 8, 1], [2, 1, 0, -1, 5], [0, 1, 2, 3, 4]])
    table = i32([[1, 5, 4, 2], [66, -1, 74, 81], [12, 7, 3, 2]])
    rows = i32([0, 1, 2])
    request_ids = i32([1, 0, 2])
    lengths = i32([4, 3, 0])
    cache = SimpleNamespace(
        view=SimpleNamespace(quant_method=None), key=lambda: k, value=lambda: v
    )
    backend = qsa.QwenSparseAttnBackend()
    backend.token_to_kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(read=lambda _: cache)
    )
    backend.forward_metadata = SimpleNamespace(
        token_to_batch_idx=rows,
        sequence_lengths=lengths,
        token_slot_table=table,
        row_req_pool_indices=request_ids,
        req_to_token=table,
        is_cuda_graph=graph_mode,
        fa2_cu_seqlens_q=i32([0, 1, 2, 3]),
    )
    monkeypatch.setattr(backend, "_expand_block_indices", lambda idx, _: idx)
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=256, scaling=0.0625)

    def forward():
        return backend._forward_paged_attention(q, layer, None, indices)

    result = forward()
    assert len(calls) == 1
    mapping = request_ids if graph_mode else rows
    _check_output(result, calls[-1], q, k, v, table, lengths, indices, mapping)
    if graph_mode:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = forward()
        for change in (3, 11):
            q.mul_(0.5)
            request_ids.copy_(request_ids.roll(1))
            table.copy_((table + change).remainder(k.shape[0]))
            lengths.copy_(lengths.roll(1))
            indices.copy_(indices.roll(1, 0))
            graph.replay()
            _check_output(result, calls[-1], q, k, v, table, lengths, indices, mapping)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

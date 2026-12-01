"""CPU checks for QSA context parallel entrypoints."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend
from sglang.srt.layers.attention.qsa import qsa_indexer
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.cp import base as cp_base
from sglang.srt.layers.cp import zigzag
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import routed

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "strategy",
    [
        None,
        SimpleNamespace(
            name="unsupported", kind=cp_base.ContextParallelStrategyKind.NONE
        ),
    ],
)
@pytest.mark.parametrize("entrypoint", ["indexer", "attention"])
def test_qsa_cp_rejects_unsupported_strategy_before_metadata_or_collectives(
    monkeypatch, strategy, entrypoint
):
    module = qsa_indexer if entrypoint == "indexer" else qwen_sparse_attn_backend
    monkeypatch.setattr(module, "get_cp_strategy", lambda: strategy)
    gather = Mock(side_effect=AssertionError("unsupported CP must not communicate"))
    monkeypatch.setattr(module, "cp_materialize_global_token_order", gather)
    # None metadata and tensors ensure rejection precedes CP-specific access.
    with pytest.raises(NotImplementedError, match="Unsupported QSA prefill CP"):
        if entrypoint == "indexer":
            qsa_indexer.QSAIndexer.forward_cuda_cp(None, None, None, None, None, None)
        else:
            QwenSparseAttnBackend._forward_extend_cp(
                None, None, None, None, None, None, None, False
            )
    gather.assert_not_called()


def _cpu_sparse_chunk_attention(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale, q_stride=1
):
    """CPU oracle for the chunk kernel's packed K/V and causal conventions."""
    output = torch.empty_like(q)
    for entry in range(kv_lens.numel()):
        start, end = int(cu_q[entry]), int(cu_q[entry + 1])
        for row in range(start, end):
            visible = int(kv_lens[entry]) - (end - 1 - row) * q_stride
            selected = indices[row]
            selected = selected[selected >= 0].long()
            assert (selected < visible).all()
            selected = selected + int(cu_k[entry])
            keys = k.index_select(0, selected).repeat_interleave(
                q.shape[1] // k.shape[1], dim=1
            )
            values = v.index_select(0, selected).repeat_interleave(
                q.shape[1] // v.shape[1], dim=1
            )
            scores = torch.einsum("hd,nhd->hn", q[row], keys) * scale
            output[row] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
    return output


@pytest.mark.parametrize("prefix_lens", [(4, 8), (0, 4), (0, 0)])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("save_kv_cache", [True, False])
@pytest.mark.parametrize(
    "query_dtype,cache_dtype",
    [(torch.float32, torch.float32), (torch.bfloat16, torch.float8_e4m3fn)],
)
@pytest.mark.parametrize("prefetched", [False, True])
@pytest.mark.parametrize("sharded", [False, True])
def test_qsa_cp_cached_prefix_matches_full_context_attention(
    monkeypatch,
    prefix_lens,
    rank,
    save_kv_cache,
    query_dtype,
    cache_dtype,
    prefetched,
    sharded,
):
    # Unequal request lengths exercise both zigzag halves and uneven rank sizes.
    extend_lens = [8, 5]
    seq_lens = [prefix + length for prefix, length in zip(prefix_lens, extend_lens)]
    monkeypatch.setattr(
        cp_base, "get_parallel", lambda: SimpleNamespace(attn_cp_rank=rank)
    )
    monkeypatch.setattr(zigzag, "get_device", lambda: SimpleNamespace(device="cpu"))
    strategy = zigzag.ZigzagCPStrategy(cp_size=2)
    meta = strategy.build_metadata(sum(extend_lens), seq_lens, extend_lens)
    meta.per_rank_logical_token = meta.per_rank_actual_token
    meta.per_rank_actual_token = [8, 8]
    meta.max_rank_len = [8, 8]
    monkeypatch.setattr(qwen_sparse_attn_backend, "get_cp_strategy", lambda: strategy)

    generator = torch.Generator().manual_seed(42)
    keys = [
        torch.randn(length, 1, 4, generator=generator).to(query_dtype)
        for length in seq_lens
    ]
    values = [
        torch.randn(length, 1, 4, generator=generator).to(query_dtype)
        for length in seq_lens
    ]
    # Cached prefixes have already incurred the KV pool's storage rounding.
    for key, value, prefix in zip(keys, values, prefix_lens):
        key[:prefix] = key[:prefix].to(cache_dtype).to(query_dtype)
        value[:prefix] = value[:prefix].to(cache_dtype).to(query_dtype)
    queries = torch.randn(sum(extend_lens), 2, 4, generator=generator).to(query_dtype)
    new_k = torch.cat([key[prefix:] for key, prefix in zip(keys, prefix_lens)])
    new_v = torch.cat([value[prefix:] for value, prefix in zip(values, prefix_lens)])

    # Request IDs and physical token slots deliberately differ from packed order.
    req_indices = [4, 1]
    req_to_token = torch.zeros(5, max(seq_lens), dtype=torch.int32)
    slots = torch.randperm(80, generator=generator)[: sum(seq_lens)] + 1
    k_cache = torch.full((81, 1, 4), float("nan"), dtype=cache_dtype)
    v_cache = torch.full_like(k_cache, float("nan"))
    out_cache_locs = []
    offset = 0
    for i, (length, prefix) in enumerate(zip(seq_lens, prefix_lens)):
        request_slots = slots[offset : offset + length]
        offset += length
        req_to_token[req_indices[i], :length] = request_slots.to(torch.int32)
        k_cache[request_slots[:prefix]] = keys[i][:prefix].to(cache_dtype)
        v_cache[request_slots[:prefix]] = values[i][:prefix].to(cache_dtype)
        out_cache_locs.append(request_slots[prefix:])
    out_cache_loc = torch.cat(out_cache_locs)
    initial_k, initial_v = k_cache.clone(), v_cache.clone()

    events = []

    def store_kv(layer, locations, k, v):
        events.append("store")
        k_cache[locations.long()] = k.to(cache_dtype)
        v_cache[locations.long()] = v.to(cache_dtype)

    pool = SimpleNamespace(
        set_kv_buffer=Mock(side_effect=store_kv),
        get_key_buffer=Mock(return_value=k_cache),
        get_value_buffer=Mock(return_value=v_cache),
    )
    if not any(prefix_lens):
        pool.get_key_buffer.side_effect = AssertionError(
            "zero prefix needs no cache read"
        )
        pool.get_value_buffer.side_effect = AssertionError(
            "zero prefix needs no cache read"
        )
    backend = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        kv_layers=pool.layer_router,
        _kv_shard_pool=object() if sharded else None,
        _pad_extend_output=QwenSparseAttnBackend._pad_extend_output,
        # Per-forward metadata: row i of the slot table is request i's row.
        _resolve_metadata=lambda forward_batch: SimpleNamespace(
            # Logical slots differ from the scratch addresses when sharded.
            token_slot_table=req_to_token[req_indices] + (81 if sharded else 0),
            kv_shard_slot_table=req_to_token[req_indices] if sharded else None,
            sequence_lengths=torch.tensor(seq_lens, dtype=torch.int32),
        ),
        _cp_kv_pending=None,
    )
    # No req_pool_indices: reading them on the host would sync every layer.
    batch = SimpleNamespace(
        attn_cp_metadata=meta,
        seq_lens_cpu=seq_lens,
        extend_seq_lens_cpu=extend_lens,
        extend_prefix_lens_cpu=list(prefix_lens),
        out_cache_loc=out_cache_loc,
    )
    local_q = strategy.shard_hidden_states(queries, batch)
    local_k = strategy.shard_hidden_states(new_k, batch)
    local_v = strategy.shard_hidden_states(new_v, batch)
    num_local = meta.total_q_prev_tokens + meta.total_q_next_tokens
    local_rows = strategy.shard_hidden_states(torch.arange(sum(extend_lens)), batch)[
        :num_local
    ]
    logical_positions = torch.cat(
        [torch.arange(prefix, length) for prefix, length in zip(prefix_lens, seq_lens)]
    )
    local_positions = logical_positions.index_select(0, local_rows)

    def gather_new_kv(local_kv, forward_batch):
        events.append("gather")
        assert forward_batch is batch
        torch.testing.assert_close(
            local_kv, torch.cat([local_k.flatten(1), local_v.flatten(1)], dim=-1)
        )
        return torch.cat([new_k.flatten(1), new_v.flatten(1)], dim=-1)

    monkeypatch.setattr(
        qwen_sparse_attn_backend, "cp_materialize_global_token_order", gather_new_kv
    )

    def sparse_chunk_attention(
        q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q, q_stride=1
    ):
        # The last local query in each block identifies its absolute causal end.
        expected_ends = local_positions[cu_q[1:].long() - 1] + 1
        torch.testing.assert_close(kv_lens.long(), expected_ends)
        assert k.dtype == v.dtype == q.dtype
        # The host max_q sizes the kernel grid; a short one would skip query rows.
        assert max_q == int((cu_q[1:] - cu_q[:-1]).max())
        events.append("attention")
        return _cpu_sparse_chunk_attention(
            q, k, v, indices, cu_q, cu_k, kv_lens, scale, q_stride=q_stride
        )

    monkeypatch.setattr(
        qwen_sparse_attn_backend,
        "sparse_gqa_fwd_interface_triton_ck",
        sparse_chunk_attention,
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=2,
        tp_k_head_num=1,
        tp_v_head_num=1,
        head_dim=4,
        qk_head_dim=4,
        v_head_dim=4,
        scaling=0.5,
    )
    # The indexer supplies causal logical positions and marks other slots invalid.
    candidates = torch.arange(max(seq_lens), dtype=torch.int32).expand(num_local, -1)
    topk = torch.where(candidates <= local_positions[:, None], candidates, -1)
    side, main = Mock(), Mock()
    side.wait_stream.side_effect = lambda stream: events.append(("side_waits", stream))
    main.wait_stream.side_effect = lambda stream: events.append(("main_waits", stream))

    @contextmanager
    def on_stream(stream):
        events.append(("enter", stream))
        yield
        events.append(("exit", stream))

    monkeypatch.setattr(qwen_sparse_attn_backend, "get_stream", lambda name: side)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: main)
    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    if prefetched:
        QwenSparseAttnBackend.prefetch_cp_kv(backend, layer, local_k, local_v, batch)
    actual = QwenSparseAttnBackend._forward_extend_cp(
        backend, local_q, local_k, local_v, layer, batch, topk, save_kv_cache
    )
    assert backend._cp_kv_pending is None
    store = ["store"] if save_kv_cache else []
    if prefetched:
        # The side stream starts after the main stream's prior work (the key
        # gather); the main stream joins before using the gathered K/V; the
        # side stream, which owns their memory, then waits for those reads.
        assert events == [
            ("side_waits", main),
            ("enter", side),
            "gather",
            ("exit", side),
            ("main_waits", side),
            *store,
            "attention",
            ("side_waits", main),
        ]
    else:
        assert events == ["gather", *store, "attention"]

    expected = []
    row = 0
    for i, (length, prefix) in enumerate(zip(extend_lens, prefix_lens)):
        for position in range(prefix, prefix + length):
            visible_keys = keys[i][: position + 1, 0]
            visible_values = values[i][: position + 1, 0]
            scores = queries[row] @ visible_keys.T * layer.scaling
            expected.append(scores.softmax(-1) @ visible_values)
            row += 1
    expected = torch.stack(expected).index_select(0, local_rows).flatten(1)
    torch.testing.assert_close(actual[:num_local], expected)
    assert actual.shape == (8, 8)
    torch.testing.assert_close(actual[num_local:], torch.zeros_like(actual[num_local:]))
    if save_kv_cache:
        pool.set_kv_buffer.assert_called_once()
        initial_k[out_cache_loc] = new_k.to(cache_dtype)
        initial_v[out_cache_loc] = new_v.to(cache_dtype)
    else:
        pool.set_kv_buffer.assert_not_called()
    torch.testing.assert_close(k_cache.float(), initial_k.float(), equal_nan=True)
    torch.testing.assert_close(v_cache.float(), initial_v.float(), equal_nan=True)


@pytest.mark.parametrize("fa3_enabled", [False, True])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens",
    [
        ([16, 32], [1, 2]),
        ([16, 32], [5, 6]),
        ([0, 0], [5, 6]),
    ],
)
def test_fp8_prefill_without_active_cp_uses_triton(
    monkeypatch, fa3_enabled, prefix_lens, extend_lens
):
    monkeypatch.setenv("SGLANG_SAIL_QSA_FA3_SPARSE_ATTN", str(int(fa3_enabled)))
    monkeypatch.setattr(qwen_sparse_attn_backend, "is_sail", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    resolve_fa3 = Mock(return_value=Mock())
    monkeypatch.setattr(
        qwen_sparse_attn_backend, "_resolve_ppu_fa3_qsa_with_kvcache", resolve_fa3
    )
    rows = sum(extend_lens)
    q = torch.zeros((rows, 4, 256), dtype=torch.bfloat16)
    k = torch.empty((rows, 1, 256), dtype=q.dtype)
    v = torch.empty_like(k)
    k_cache = torch.empty((128, 1, 256), dtype=torch.float8_e4m3fn)
    v_cache = torch.empty_like(k_cache)
    paged = Mock(return_value=q)
    packed = Mock(return_value=q)
    pack_kv = Mock(side_effect=AssertionError("cached prefill must read the KV pool"))
    monkeypatch.setattr(
        qwen_sparse_attn_backend, "sparse_gqa_paged_prefill_triton", paged
    )
    monkeypatch.setattr(
        qwen_sparse_attn_backend, "sparse_gqa_fwd_interface_triton", packed
    )
    monkeypatch.setattr(qwen_sparse_attn_backend, "pack_qsa_prefill_kv", pack_kv)
    pool = SimpleNamespace(
        get_kv_buffer=lambda _: (k_cache, v_cache),
        get_key_buffer=lambda _: k_cache,
        get_value_buffer=lambda _: v_cache,
        set_kv_buffer=Mock(),
    )

    class _PrefillBackend(SimpleNamespace):
        _forward_extend = QwenSparseAttnBackend._forward_extend
        _fa3_qsa_supported = QwenSparseAttnBackend._fa3_qsa_supported
        _finish_output = staticmethod(QwenSparseAttnBackend._finish_output)
        _pad_extend_output = staticmethod(QwenSparseAttnBackend._pad_extend_output)
        _is_speculative_paged_mode = staticmethod(
            QwenSparseAttnBackend._is_speculative_paged_mode
        )

    backend = _PrefillBackend(qsa_profile=None, _fp4_kv=lambda _: None)
    backend.token_to_kv_pool = routed(pool)
    backend.kv_layers = pool.layer_router
    backend._kv_shard_pool = None
    backend._try_fused_kv_attention = Mock(return_value=None)
    backend._resolve_metadata = Mock(
        return_value=SimpleNamespace(
            token_slot_table=torch.arange(128, dtype=torch.int32).reshape(2, 64),
            is_cuda_graph=False,
        )
    )
    batch = SimpleNamespace(
        attn_cp_metadata=None,
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens_cpu=extend_lens,
        seq_lens_cpu=[p + n for p, n in zip(prefix_lens, extend_lens)],
        extend_seq_lens=torch.tensor(extend_lens),
        out_cache_loc=torch.arange(rows),
    )
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=4, head_dim=256, scaling=0.0625)
    topk = torch.zeros((rows, 1), dtype=torch.int32)

    backend.forward_metadata = backend._resolve_metadata(batch)
    result = QwenSparseAttnBackend.forward_extend(
        backend, q, k, v, layer, batch, topk_indices=topk
    )

    torch.testing.assert_close(result, q.flatten(1))
    resolve_fa3.assert_not_called()
    pack_kv.assert_not_called()
    if any(prefix_lens):
        packed.assert_not_called()
        paged.assert_called_once()
        assert paged.call_args.args[1] is k_cache
        assert paged.call_args.args[2] is v_cache
    else:
        paged.assert_not_called()
        packed.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))

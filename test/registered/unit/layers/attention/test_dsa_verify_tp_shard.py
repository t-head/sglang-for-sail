"""CPU contract tests for SAIL DSA TARGET_VERIFY request sharding across attention TP."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.indexer_request_sharding import (
    IndexerRequestShardMetadata,
    map_logical_topk_to_physical,
)
from sglang.srt.layers.attention.mqa_logits_utils import SailPagedMQAMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _VerifyIndexer(dsa_indexer.Indexer):
    def __init__(self):
        torch.nn.Module.__init__(self)


class _VerifyBackend(dsa_backend.DeepseekSparseAttnBackend):
    def __init__(self, enabled):
        self.indexer_request_sharding_enabled = enabled


def _make_stub_backend(
    *,
    enabled: bool = True,
    tp_size: int = 8,
    tp_rank: int = 0,
    cp_size: int = 1,
    dcp_size: int = 1,
    use_fp4: bool = True,
    kpool: int = 1,
    use_fused_topk: bool = True,
    is_sgl_kernel: bool = True,
    use_topk_v2: bool = False,
    page_size: int = 64,
    next_n: int = 5,
    index_topk: int = 2048,
    deterministic: bool = False,
):
    backend = _VerifyBackend(enabled)
    backend.speculative_num_draft_tokens = next_n
    backend.dsa_index_topk = index_topk
    backend.dsa_index_kpool = kpool
    backend.use_fused_topk = use_fused_topk
    backend.dsa_packed_extend_topk = False
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size = dcp_size
    backend.dsa_topk_backend = SimpleNamespace(
        is_sgl_kernel=lambda: is_sgl_kernel,
        should_use_topk_v2=lambda: use_topk_v2,
    )
    backend.physical_page_size = page_size
    backend.hisparse_coordinator = None
    backend.token_to_kv_pool = SimpleNamespace(use_fp4_indexer=use_fp4)
    backend.req_to_token = torch.zeros((32, 1024), dtype=torch.int32)
    backend.indexer_n_heads = 64
    backend.indexer_head_dim = 128
    parallel = SimpleNamespace(
        attn_tp_size=tp_size,
        attn_tp_rank=tp_rank,
        attn_cp_size=cp_size,
        attn_dcp_size=dcp_size,
    )
    exec_cfg = SimpleNamespace(
        kernel=SimpleNamespace(dsa_paged_mqa_logits_backend="auto"),
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
    )
    return backend, parallel, exec_cfg


def test_env_flag_defaults_to_false():
    assert envs.SGLANG_SAIL_DSA_VERIFY_TP_SHARD.default is False


def test_shard_metadata_geometry_and_validation():
    ctx = torch.ones((4, 5), dtype=torch.int32)
    req_ids = torch.arange(20, dtype=torch.int32) // 5
    shard = IndexerRequestShardMetadata(
        full_batch_size=32,
        next_n=5,
        tp_rank=3,
        tp_size=8,
        ctx_lens_2d=ctx,
        request_indices=req_ids,
    )
    assert shard.local_batch_size == 4
    assert shard.local_query_rows == 20
    assert shard.query_start == 60
    assert shard.query_end == 80

    with pytest.raises(ValueError):
        IndexerRequestShardMetadata(
            full_batch_size=30,
            next_n=5,
            tp_rank=0,
            tp_size=8,
            ctx_lens_2d=ctx,
            request_indices=req_ids,
        )
    with pytest.raises(ValueError):
        IndexerRequestShardMetadata(
            full_batch_size=32,
            next_n=5,
            tp_rank=0,
            tp_size=8,
            ctx_lens_2d=ctx,
            request_indices=req_ids[:10],
        )


def test_static_gate_accepts_verify_and_rejects_unsupported_geometries():
    backend, parallel, exec_cfg = _make_stub_backend()
    with (
        patch.object(dsa_backend, "_is_sail", True),
        patch.object(dsa_backend, "get_parallel", return_value=parallel),
        patch.object(dsa_backend, "get_exec", return_value=exec_cfg),
        envs.SGLANG_SAIL_BF16_INDEXER.override(False),
    ):
        assert backend._use_indexer_request_sharding(ForwardMode.TARGET_VERIFY, 32)
        assert backend._use_indexer_request_sharding(ForwardMode.TARGET_VERIFY, 16)
        assert not backend._use_indexer_request_sharding(ForwardMode.DECODE, 32)
        assert not backend._use_indexer_request_sharding(ForwardMode.IDLE, 32)
        assert not backend._use_indexer_request_sharding(ForwardMode.EXTEND, 32)
        assert not backend._use_indexer_request_sharding(ForwardMode.TARGET_VERIFY, 30)
        assert not backend._use_indexer_request_sharding(ForwardMode.TARGET_VERIFY, 4)

    for kwargs in [
        dict(enabled=False),
        dict(tp_size=1),
        dict(cp_size=2),
        dict(dcp_size=2),
        dict(use_fp4=False),
        dict(kpool=2),
        dict(use_fused_topk=False),
        dict(is_sgl_kernel=False),
        dict(use_topk_v2=True),
        dict(page_size=32),
        dict(deterministic=True),
    ]:
        bad_backend, bad_parallel, bad_exec = _make_stub_backend(**kwargs)
        with (
            patch.object(dsa_backend, "_is_sail", True),
            patch.object(dsa_backend, "get_parallel", return_value=bad_parallel),
            patch.object(dsa_backend, "get_exec", return_value=bad_exec),
            envs.SGLANG_SAIL_BF16_INDEXER.override(False),
        ):
            assert not bad_backend._use_indexer_request_sharding(
                ForwardMode.TARGET_VERIFY, 32
            ), f"Gate should reject {kwargs}"

    # Sharding is independent of SGLANG_DSA_USE_DSV4_BF16_TOPK so non-sharded
    # paths can stay on fast_topk_transform_fused when it is disabled.
    with (
        patch.object(dsa_backend, "_is_sail", True),
        patch.object(dsa_backend, "get_parallel", return_value=parallel),
        patch.object(dsa_backend, "get_exec", return_value=exec_cfg),
        envs.SGLANG_SAIL_BF16_INDEXER.override(False),
        envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.override(False),
    ):
        assert backend._use_indexer_request_sharding(ForwardMode.TARGET_VERIFY, 32)

    # Disabled / non-SAIL / non-verify backends must return False without
    # accessing RuntimeContext config bags (get_exec).
    disabled_backend, _, _ = _make_stub_backend(enabled=False)
    with (
        patch.object(dsa_backend, "_is_sail", True),
        patch.object(
            dsa_backend,
            "get_exec",
            side_effect=ValueError("config namespace 'exec' not published"),
        ),
    ):
        assert not disabled_backend._use_indexer_request_sharding(
            ForwardMode.TARGET_VERIFY, 32
        )
        assert not backend._use_indexer_request_sharding(ForwardMode.DECODE, 32)


def test_refresh_preserves_pointers_zeros_padding_and_skips_non_verify():
    backend, parallel, exec_cfg = _make_stub_backend(tp_size=8, tp_rank=2, next_n=5)

    def fake_schedule(seqlens_2d, request_indices=None):
        assert seqlens_2d.shape == (20, 1)
        assert request_indices is not None and request_indices.shape == (20,)
        # Encode the sum of local lengths into a fixed-shape schedule tensor.
        sched_tensor = torch.full(
            (17, 2), int(seqlens_2d.sum().item()), dtype=torch.int32
        )
        dummy_ids = torch.arange(-1, -21, -1, dtype=torch.int32)
        eff_indices = torch.where(seqlens_2d[:, 0] == 0, dummy_ids, request_indices)
        return SailPagedMQAMetadata(
            sched_tensor,
            (20, 64, 64, 128, torch.int8, 16),
            eff_indices,
        )

    seqlens_expanded = torch.arange(1, 161, dtype=torch.int32)
    with (
        patch.object(dsa_backend, "_is_sail", True),
        patch.object(dsa_backend, "get_parallel", return_value=parallel),
        patch.object(dsa_backend, "get_exec", return_value=exec_cfg),
        envs.SGLANG_SAIL_BF16_INDEXER.override(False),
        patch.object(
            backend, "_build_paged_mqa_schedule_metadata", side_effect=fake_schedule
        ) as sched_mock,
    ):
        shard = backend._build_indexer_request_shard(
            ForwardMode.TARGET_VERIFY, 32, seqlens_expanded, in_capture=True
        )
        assert shard is not None
        ctx_ptr = shard.ctx_lens_2d.data_ptr()
        sched_ptr = shard.schedule_metadata.tensor.data_ptr()
        idx_ptr = shard.schedule_metadata.indices.data_ptr()

        # Non-TARGET_VERIFY modes sharing the same bs bucket (e.g. IDLE under DP
        # attention) must not refresh or touch the TARGET_VERIFY request shard.
        idle_meta = SimpleNamespace(
            indexer_request_shard=shard,
            dsa_seqlens_expanded=torch.ones(32, dtype=torch.int32),
        )
        calls_before = sched_mock.call_count
        backend._refresh_indexer_request_shard(
            idle_meta, ForwardMode.IDLE, num_padding=0
        )
        backend._refresh_indexer_request_shard(
            idle_meta, ForwardMode.DECODE, num_padding=0
        )
        assert sched_mock.call_count == calls_before

        # Rank 2 owns requests [8, 9, 10, 11]. With num_padding=22, real_bs=10,
        # so requests 8 and 9 are valid and requests 10 and 11 must be zeroed.
        new_seqlens = torch.arange(101, 261, dtype=torch.int32)
        metadata = SimpleNamespace(
            indexer_request_shard=shard, dsa_seqlens_expanded=new_seqlens
        )
        backend._refresh_indexer_request_shard(
            metadata, ForwardMode.TARGET_VERIFY, num_padding=22
        )

        assert shard.ctx_lens_2d.data_ptr() == ctx_ptr
        assert shard.schedule_metadata.tensor.data_ptr() == sched_ptr
        assert shard.schedule_metadata.indices.data_ptr() == idx_ptr
        assert torch.equal(shard.ctx_lens_2d[:2], new_seqlens[40:50].view(2, 5))
        assert torch.equal(
            shard.ctx_lens_2d[2:], torch.zeros((2, 5), dtype=torch.int32)
        )
        assert torch.equal(
            shard.schedule_metadata.indices[:10],
            torch.tensor([0] * 5 + [1] * 5, dtype=torch.int32),
        )
        assert torch.all(shard.schedule_metadata.indices[10:] < 0)

        # All-padding rank (real_bs=4 -> num_padding=28 -> rank 2 has 0 valid reqs)
        backend._refresh_indexer_request_shard(
            metadata, ForwardMode.TARGET_VERIFY, num_padding=28
        )
        assert torch.equal(shard.ctx_lens_2d, torch.zeros((4, 5), dtype=torch.int32))
        assert torch.all(shard.schedule_metadata.indices < 0)


def test_get_indexer_metadata_guards_forward_mode_and_force_unfused():
    backend, _, _ = _make_stub_backend(use_fused_topk=True)
    shard = IndexerRequestShardMetadata(
        full_batch_size=8,
        next_n=5,
        tp_rank=0,
        tp_size=8,
        ctx_lens_2d=torch.ones((1, 5), dtype=torch.int32),
        request_indices=torch.zeros((5,), dtype=torch.int32),
    )
    backend.forward_metadata = SimpleNamespace(
        dcp_gathered_prefill=False,
        indexer_page_table=None,
        paged_mqa_schedule_metadata=None,
        paged_mqa_ctx_lens_2d=None,
        indexer_request_shard=shard,
    )
    with patch.object(backend, "get_topk_transform_method", return_value=None):
        verify_meta = backend.get_indexer_metadata(
            0, SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        )
        assert verify_meta.indexer_request_shard is shard
        assert not verify_meta.force_unfused_topk

        # Cross-forward_mode reuse on the same graph bs bucket must strip shard.
        for mode in (ForwardMode.IDLE, ForwardMode.DECODE, ForwardMode.EXTEND):
            meta = backend.get_indexer_metadata(0, SimpleNamespace(forward_mode=mode))
            assert meta.indexer_request_shard is None

        # Forced unfused TopK must also strip shard to match _get_topk_paged assert.
        backend.use_fused_topk = False
        unfused_meta = backend.get_indexer_metadata(
            0, SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        )
        assert unfused_meta.force_unfused_topk
        assert unfused_meta.indexer_request_shard is None


def test_map_logical_topk_to_physical_is_rank_independent_and_sanitizes():
    logical = torch.tensor(
        [
            [0, 63, 64, 129, -1, 9999],
            [65, -1, 1, 128, 191, -5],
        ],
        dtype=torch.int32,
    )
    # Two TP ranks holding different physical KV pages, including negative (-1)
    # unallocated page entries that must sanitize to -1.
    rank0_table = torch.tensor([[10, -1, 30], [5, 15, -3]], dtype=torch.int32)
    rank1_table = torch.tensor([[40, 2, -1], [-1, 1, 3]], dtype=torch.int32)

    phys0 = map_logical_topk_to_physical(logical, rank0_table, page_size=64)
    phys1 = map_logical_topk_to_physical(logical, rank1_table, page_size=64)

    expected0 = torch.tensor(
        [
            [10 * 64 + 0, 10 * 64 + 63, -1, 30 * 64 + 1, -1, -1],
            [15 * 64 + 1, -1, 5 * 64 + 1, -1, -1, -1],
        ],
        dtype=torch.int32,
    )
    expected1 = torch.tensor(
        [
            [40 * 64 + 0, 40 * 64 + 63, 2 * 64 + 0, -1, -1, -1],
            [1 * 64 + 1, -1, -1, 3 * 64 + 0, 3 * 64 + 63, -1],
        ],
        dtype=torch.int32,
    )
    assert torch.equal(phys0, expected0)
    assert torch.equal(phys1, expected1)


def test_get_topk_paged_tp_sharded_gathers_logical_and_maps_locally():
    full_bs, next_n, tp_size, topk, page_size = 4, 2, 2, 4, 64
    q_offset = full_bs * next_n  # 8 rows; 4 rows per rank
    max_seq_len = 128

    # Construct distinct BF16 logits per row so top-k logical indices are deterministic.
    full_logits = torch.zeros((q_offset, max_seq_len), dtype=torch.bfloat16)
    expected_logical = torch.empty((q_offset, topk), dtype=torch.int32)
    for row in range(q_offset):
        chosen = [row * 10 + 1, row * 10 + 3, row * 10 + 5, row * 10 + 7]
        expected_logical[row] = torch.tensor(chosen, dtype=torch.int32)
        for rank_idx, col in enumerate(chosen):
            full_logits[row, col] = float(100 - rank_idx)

    # Different physical page tables on rank 0 vs rank 1.
    page_tables = [
        torch.arange(q_offset * 2, dtype=torch.int32).view(q_offset, 2) + 10,
        torch.arange(q_offset * 2, dtype=torch.int32).view(q_offset, 2) + 100,
    ]
    full_lengths = torch.full((full_bs, next_n), max_seq_len, dtype=torch.int32)

    local_results = []
    gathered_store = {}

    # Pass 1: compute each rank's local logical top-k first so mock all_gather can assemble.
    per_rank_outputs = {}
    for rank in range(tp_size):
        start, end = rank * 4, (rank + 1) * 4
        per_rank_outputs[rank] = expected_logical[start:end]

    for rank in range(tp_size):
        start, end = rank * 4, (rank + 1) * 4
        shard = IndexerRequestShardMetadata(
            full_batch_size=full_bs,
            next_n=next_n,
            tp_rank=rank,
            tp_size=tp_size,
            ctx_lens_2d=full_lengths[rank * 2 : (rank + 1) * 2].clone(),
            request_indices=torch.arange(4, dtype=torch.int32) // next_n,
            schedule_metadata=None,
        )

        idx = _VerifyIndexer()
        idx.index_topk = topk
        idx.num_init_tokens = 0
        idx.num_local_tokens = 0
        idx.use_fp4 = True

        def fake_dispatch(
            q_for_call,
            kv_cache,
            row_weights,
            ctx_lens,
            local_pt,
            sched,
            max_len,
            clean_logits=False,
            indices=None,
        ):
            assert q_for_call[0].shape == (4, 1, 32, 64)
            assert row_weights.shape == (4, 32)
            assert ctx_lens.shape == (4, 1)
            assert local_pt.shape == (4, 2)
            assert torch.equal(indices, torch.tensor([0, 0, 1, 1], dtype=torch.int32))
            return full_logits[start:end]

        def fake_select(logits, lengths, local_pt, k, ps):
            assert logits.shape == (4, max_seq_len)
            assert ps == page_size
            return torch.topk(logits.float(), k, dim=-1).indices.to(torch.int32)

        def fake_all_gather(dst, src):
            gathered_store[rank] = src.clone()
            for r in range(tp_size):
                if r == rank:
                    dst[r * 4 : (r + 1) * 4].copy_(src)
                else:
                    dst[r * 4 : (r + 1) * 4].copy_(per_rank_outputs[r])

        fake_group = SimpleNamespace(
            world_size=tp_size,
            rank_in_group=rank,
            all_gather_into_tensor=fake_all_gather,
        )
        q_packed = torch.zeros((4, 16, 64), dtype=torch.uint8)
        q_sf = torch.zeros((4, 16, 4), dtype=torch.int32)
        weights = torch.zeros((4, 16), dtype=torch.float32)

        with (
            patch.object(
                dsa_indexer,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_group=fake_group),
            ),
            patch.object(
                idx, "_get_paged_mqa_logits_dispatch", side_effect=fake_dispatch
            ),
            patch.object(idx, "_select_local_logical_topk", side_effect=fake_select),
        ):
            # Include DP padding (full_query_rows=10 > q_offset=8) to verify -1 tail restoration.
            out = idx._get_topk_paged_tp_sharded(
                (q_packed, q_sf),
                torch.empty((1, 64, 1, 68), dtype=torch.uint8),
                weights,
                page_tables[rank],
                shard,
                full_query_rows=10,
                max_seq_len=max_seq_len,
                page_size=page_size,
            )
        local_results.append(out)

    for rank in range(tp_size):
        assert torch.equal(
            gathered_store[rank], expected_logical[rank * 4 : (rank + 1) * 4]
        )
        out = local_results[rank]
        assert out.shape == (10, topk)
        expected_phys = map_logical_topk_to_physical(
            expected_logical, page_tables[rank], page_size
        )
        assert torch.equal(out[:q_offset], expected_phys)
        assert torch.equal(out[q_offset:], torch.full((2, topk), -1, dtype=torch.int32))
    assert not torch.equal(local_results[0][:q_offset], local_results[1][:q_offset])


def test_verify_projection_shard_gate():
    shard = IndexerRequestShardMetadata(
        full_batch_size=8,
        next_n=5,
        tp_rank=3,
        tp_size=8,
        ctx_lens_2d=torch.ones((1, 5), dtype=torch.int32),
        request_indices=torch.zeros((5,), dtype=torch.int32),
    )
    # shard.query_start == 15, shard.query_end == 20
    idx = _VerifyIndexer()
    idx.use_fp4 = True
    idx.skip_rope = True
    idx.use_dsa_indexer_fusion = False
    idx.wq_b = SimpleNamespace(set_lora=False)
    idx.weights_proj = SimpleNamespace(set_lora=False)

    fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY, attn_cp_metadata=None)
    meta = SimpleNamespace(indexer_request_shard=shard, force_unfused_topk=False)
    x = torch.zeros((40, 16), dtype=torch.bfloat16)
    q_lora = torch.zeros((40, 16), dtype=torch.bfloat16)

    assert idx._get_verify_projection_shard(fb, meta, x, q_lora) is shard

    # Piecewise / breakable CUDA graph and short q_lora / x must be rejected.
    assert (
        idx._get_verify_projection_shard(
            fb, meta, x, q_lora, in_piecewise_or_breakable_cuda_graph=True
        )
        is None
    )
    assert idx._get_verify_projection_shard(fb, meta, x, q_lora[:19]) is None
    assert idx._get_verify_projection_shard(fb, meta, x[:19], q_lora) is None

    unfused_meta = SimpleNamespace(indexer_request_shard=shard, force_unfused_topk=True)
    assert idx._get_verify_projection_shard(fb, unfused_meta, x, q_lora) is None

    idx.skip_rope = False
    assert idx._get_verify_projection_shard(fb, meta, x, q_lora) is None
    idx.skip_rope = True

    idx.use_dsa_indexer_fusion = True
    assert idx._get_verify_projection_shard(fb, meta, x, q_lora) is None
    idx.use_dsa_indexer_fusion = False

    assert idx._get_verify_projection_shard(fb, meta, (x, x), q_lora) is None
    fb_decode = SimpleNamespace(forward_mode=ForwardMode.DECODE, attn_cp_metadata=None)
    assert idx._get_verify_projection_shard(fb_decode, meta, x, q_lora) is None


def test_get_topk_paged_tp_sharded_slices_full_fp4_inputs_when_not_locally_projected():
    full_bs, next_n, tp_size, topk, page_size = 4, 2, 2, 4, 64
    q_offset = full_bs * next_n
    max_seq_len = 128

    shard = IndexerRequestShardMetadata(
        full_batch_size=full_bs,
        next_n=next_n,
        tp_rank=1,
        tp_size=tp_size,
        ctx_lens_2d=torch.full((2, 2), max_seq_len, dtype=torch.int32),
        request_indices=torch.arange(4, dtype=torch.int32) // next_n,
        schedule_metadata=None,
    )
    idx = _VerifyIndexer()
    idx.index_topk = topk
    idx.num_init_tokens = 0
    idx.num_local_tokens = 0
    idx.use_fp4 = True

    full_q_packed = torch.arange(q_offset * 64 * 64, dtype=torch.uint8).view(
        q_offset, 64, 64
    )
    full_q_sf = torch.arange(q_offset * 64, dtype=torch.int32).view(q_offset, 64)
    full_weights = torch.arange(q_offset * 64, dtype=torch.float32).view(q_offset, 64)
    page_table = torch.arange(q_offset * 2, dtype=torch.int32).view(q_offset, 2)

    def fake_dispatch(
        q_for_call,
        kv_cache,
        row_weights,
        ctx_lens,
        local_pt,
        sched,
        max_len,
        clean_logits=False,
        indices=None,
    ):
        assert torch.equal(q_for_call[0].squeeze(1), full_q_packed[4:8])
        assert torch.equal(q_for_call[1].squeeze(1), full_q_sf[4:8])
        assert torch.equal(row_weights, full_weights[4:8])
        return torch.zeros((4, max_seq_len), dtype=torch.bfloat16)

    def fake_select(logits, lengths, local_pt, k, ps):
        return torch.zeros((4, k), dtype=torch.int32)

    def fake_all_gather(dst, src):
        dst.zero_()

    fake_group = SimpleNamespace(
        world_size=tp_size,
        rank_in_group=1,
        all_gather_into_tensor=fake_all_gather,
    )

    with (
        patch.object(
            dsa_indexer,
            "get_parallel",
            return_value=SimpleNamespace(attn_tp_group=fake_group),
        ),
        patch.object(idx, "_get_paged_mqa_logits_dispatch", side_effect=fake_dispatch),
        patch.object(idx, "_select_local_logical_topk", side_effect=fake_select),
    ):
        out = idx._get_topk_paged_tp_sharded(
            (full_q_packed, full_q_sf),
            torch.empty((1, 64, 1, 68), dtype=torch.uint8),
            full_weights,
            page_table,
            shard,
            full_query_rows=None,
            max_seq_len=max_seq_len,
            page_size=page_size,
        )
    assert out.shape == (q_offset, topk)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))

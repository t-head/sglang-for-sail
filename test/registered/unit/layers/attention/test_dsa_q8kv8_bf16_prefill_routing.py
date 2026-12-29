import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa import dsa_metadata_manager
from sglang.srt.layers.attention.dsa.dsa_backend_kpool import (
    DeepseekSparseAttnBackendKPoolMixin,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    _needs_ppu_eager_draft_cpu_seq_lens,
    _normalize_inactive_q8_impl_for_role,
    _scope_dsa_impls_for_role,
    _validate_flashmla_sparse_q8_backend,
    _validate_ppu_native_q8_geometry,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

RAGGED = TopkTransformMethod.RAGGED
PAGED = TopkTransformMethod.PAGED


def _make_backend(prefill_impl: str, *, fp8_kv_cache: bool):
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend.dsa_kv_cache_store_fp8 = fp8_kv_cache
    backend.dsa_prefill_impl = prefill_impl
    return backend


def _make_graph_backend(dcp_size, dcp_rank, *, query_rows=2, context_capacity=65536):
    backend = _make_backend("fa3", fp8_kv_cache=False)
    backend.device = torch.device("cpu")
    backend.attn_dcp_size = dcp_size
    backend.dsa_shards_index_k = dcp_size > 1
    backend.attn_dcp_rank = dcp_rank
    backend.physical_page_size = 64
    backend.real_page_span = 64 * dcp_size
    backend.dsa_index_topk = 2048
    backend.dsa_index_kpool = 1
    backend.speculative_num_draft_tokens = 2
    backend.dsa_drop_wide_page_table = False
    backend.dsa_decode_impl = "fa3"
    backend.enable_auto_select_prefill_impl = False
    backend._is_in_breakable_cuda_graph = lambda: False
    backend._is_in_tc_piecewise_cuda_graph = lambda: False
    backend._get_device_sm = lambda: 100
    backend._is_blackwell = lambda: True
    backend.dsa_topk_backend = dsa_backend.DSATopKBackend.TORCH
    backend.req_to_token = torch.zeros((2, context_capacity), dtype=torch.int32)
    backend._arange_buf = torch.arange(query_rows + 1, dtype=torch.int32)
    backend.decode_cuda_graph_metadata = {
        "page_table": torch.zeros((query_rows, context_capacity), dtype=torch.int32),
        "cu_seqlens_q": backend._arange_buf,
    }
    return backend


@pytest.mark.parametrize(
    "dcp_size,dcp_rank,expected",
    [(1, 0, [65536, 65536]), (8, 0, [1, 1025]), (8, 7, [0, 1024])],
)
def test_capture_keeps_dcp_visible_lengths(monkeypatch, dcp_size, dcp_rank, expected):
    """Schedule capacity must not become the local TopK's visible key count."""
    backend = _make_graph_backend(dcp_size, dcp_rank)
    # Isolate the external DeepGEMM scheduler; metadata construction stays real.
    backend._build_paged_mqa_schedule_metadata = lambda lengths, request_indices=None: (
        lengths.clone()
    )
    monkeypatch.setattr(dsa_backend, "is_cuda", lambda: True)
    seq = torch.tensor([1, 8193], dtype=torch.int32)
    backend._build_forward_metadata_cuda_graph(
        2, None, torch.arange(2), seq, seq, ForwardMode.DECODE, None
    )

    metadata = backend.forward_metadata
    torch.testing.assert_close(
        metadata.paged_mqa_ctx_lens_2d,
        torch.tensor(expected, dtype=torch.int32)[:, None],
    )
    torch.testing.assert_close(
        metadata.paged_mqa_schedule_metadata,
        torch.full((2, 1), 65536, dtype=torch.int32),
    )


@pytest.mark.parametrize(
    "dcp_size,dcp_rank,capture_lengths,replay_lengths",
    [
        (1, 0, [64, 64, 64, 64], ([7, 8, 0, 0], [0, 0, 19, 20])),
        (8, 0, [1, 1, 2, 2], ([1, 1, 0, 0], [0, 0, 3, 3])),
        (8, 7, [0, 1, 1, 1], ([0, 1, 0, 0], [0, 0, 2, 2])),
    ],
)
def test_ppu_fp4_verify_graph_mqa_schedule(
    monkeypatch, dcp_size, dcp_rank, capture_lengths, replay_lengths
):
    """The captured DCP schedule must match the shard and stay reusable on replay."""
    backend = _make_graph_backend(dcp_size, dcp_rank, query_rows=4, context_capacity=64)
    backend.token_to_kv_pool = SimpleNamespace(use_fp4_indexer=True)
    backend.num_indexer_heads = 32
    backend.indexer_head_dim = 128
    monkeypatch.setattr(dsa_backend, "is_cuda", lambda: True)
    monkeypatch.setattr(dsa_backend, "_is_sail", True)
    monkeypatch.setenv("SGLANG_SAIL_BF16_INDEXER", "0")
    monkeypatch.setattr(
        dsa_backend, "get_platform", lambda: SimpleNamespace(is_sm100=False)
    )
    # Use the tensor copy fallback for precomputed metadata on CPU.
    monkeypatch.setattr(dsa_metadata_manager, "_is_hip", True)
    monkeypatch.setitem(
        sys.modules,
        "deep_gemm",
        SimpleNamespace(
            get_num_sms=lambda: 39,
            get_paged_mqa_logits_metadata=lambda lengths, *args, **kwargs: (
                lengths.clone()
            ),
        ),
    )

    mode = ForwardMode.TARGET_VERIFY
    reqs = torch.arange(2)
    seq = torch.tensor([6, 10], dtype=torch.int32)
    backend._build_forward_metadata_cuda_graph(2, 4, reqs, seq, seq, mode, None)
    metadata = backend.forward_metadata
    schedule = metadata.paged_mqa_schedule_metadata
    assert isinstance(schedule, dsa_backend.SailPagedMQAMetadata)
    owners = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    dummy_owners = torch.tensor([-1, -2, -3, -4], dtype=torch.int32)
    capture_ctx = torch.tensor(capture_lengths, dtype=torch.int32)
    torch.testing.assert_close(schedule.tensor, capture_ctx[:, None])
    torch.testing.assert_close(metadata.paged_mqa_ctx_lens_2d, capture_ctx[:, None])
    torch.testing.assert_close(
        schedule.indices, torch.where(capture_ctx > 0, owners, dummy_owners)
    )
    addresses = schedule.tensor.data_ptr(), schedule.indices.data_ptr()

    for lengths, expected_lengths in zip(
        ([7, 8, 0, 0], [0, 0, 19, 20]), replay_lengths, strict=True
    ):
        expanded = torch.tensor(lengths, dtype=torch.int32)
        cache_seqlens = expanded[1::2].contiguous()
        replay = dsa_backend.PrecomputedMetadata(
            cache_seqlens=cache_seqlens,
            cu_seqlens_k=dsa_backend.compute_cu_seqlens(cache_seqlens),
            req_pool_indices=reqs,
            page_indices=torch.zeros((4, 20), dtype=torch.int32),
            real_page_table=None,
            seqlens_expanded=expanded,
            dsa_cache_seqlens=expanded,
            dsa_cu_seqlens_k=dsa_backend.compute_cu_seqlens(expanded),
            seqlens_expanded_size=4,
            max_len=20,
            max_seqlen_k=20,
        )
        backend.init_forward_metadata_replay_cuda_graph_from_precomputed(
            2, replay, mode
        )
        assert backend.forward_metadata.paged_mqa_schedule_metadata is schedule
        assert (schedule.tensor.data_ptr(), schedule.indices.data_ptr()) == addresses
        replay_ctx = torch.tensor(expected_lengths, dtype=torch.int32)
        torch.testing.assert_close(schedule.tensor, replay_ctx[:, None])
        torch.testing.assert_close(metadata.paged_mqa_ctx_lens_2d, replay_ctx[:, None])
        torch.testing.assert_close(
            schedule.indices, torch.where(replay_ctx > 0, owners, dummy_owners)
        )
        torch.testing.assert_close(metadata.token_to_batch_idx, owners)


@pytest.mark.parametrize(
    "prefill_impl,fp8_kv_cache,forward_mode,expected",
    [
        # The q8 helper only exists on the RAGGED route, whatever the pool dtype.
        ("flashmla_sparse_q8", False, ForwardMode.EXTEND, RAGGED),
        ("flashmla_sparse_q8", True, ForwardMode.EXTEND, RAGGED),
        # bf16 flashmla_sparse reads the pool directly through PAGED slot ids.
        ("flashmla_sparse", False, ForwardMode.EXTEND, PAGED),
        ("flashmla_sparse", True, ForwardMode.EXTEND, RAGGED),
        ("flashmla_sparse_q8", False, ForwardMode.DECODE, PAGED),
        ("flashmla_sparse_q8", False, ForwardMode.TARGET_VERIFY, PAGED),
        ("flashmla_sparse_q8", False, ForwardMode.DRAFT_EXTEND_V2, PAGED),
        # --enable-mixed-chunk batches: MIXED answers like EXTEND.
        ("flashmla_sparse", True, ForwardMode.MIXED, RAGGED),
        ("flashmla_sparse", False, ForwardMode.MIXED, PAGED),
        ("flashmla_sparse_q8", False, ForwardMode.MIXED, RAGGED),
        ("triton_sparse_mla", True, ForwardMode.MIXED, RAGGED),
        ("flashmla_kv", True, ForwardMode.MIXED, PAGED),
    ],
)
def test_topk_transform_method(prefill_impl, fp8_kv_cache, forward_mode, expected):
    backend = _make_backend(prefill_impl, fp8_kv_cache=fp8_kv_cache)
    assert backend.get_topk_transform_method(forward_mode) == expected


def test_ppu_native_q8_uses_absolute_paged_ids():
    backend = _make_backend("flashmla_sparse_q8", fp8_kv_cache=False)
    backend._ppu_native_flat_fp8 = True
    assert (
        backend.get_topk_transform_method(ForwardMode.EXTEND)
        == TopkTransformMethod.PAGED
    )


def test_ppu_native_q8_empty_batch_accepts_none_rope_and_preserves_dtype():
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    q_nope = torch.empty((0, 2, 512), dtype=torch.float32)

    output = backend._forward_ppu_native_q8(
        q_nope=q_nope,
        q_rope=None,
        kv_cache=None,
        page_table_1=None,
        sm_scale=1.0,
        v_head_dim=512,
        topk_length=None,
    )

    assert output.shape == (0, 2, 512)
    assert output.dtype == q_nope.dtype


def test_ppu_native_q8_eager_buffers_are_cached_without_graph_capacity():
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend._ppu_q8_max_num_tokens = 0
    backend._ppu_q8_buffers = {}
    backend._ppu_q8_buffers_eager = {}

    first = backend._acquire_ppu_q8_buffer(
        ("query", 2), (2, 4, 3), torch.float32, torch.device("cpu"), True, fill=0
    )
    second = backend._acquire_ppu_q8_buffer(
        ("query", 2), (1, 4, 3), torch.float32, torch.device("cpu"), True, fill=0
    )

    assert second.data_ptr() == first.data_ptr()
    assert backend._ppu_q8_buffers == {}
    assert torch.equal(second, torch.zeros_like(second))


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("prefill", ("flashmla_sparse_q8", None)),
        ("decode", (None, "flashmla_kv")),
        ("null", ("flashmla_sparse_q8", "flashmla_kv")),
    ],
)
def test_pd_backend_scope_ignores_the_inactive_role(mode, expected):
    assert (
        _scope_dsa_impls_for_role("flashmla_sparse_q8", "flashmla_kv", mode) == expected
    )


@pytest.mark.parametrize(
    "mode,prefill,decode,expected",
    [
        (
            "prefill",
            "flashmla_sparse",
            "flashmla_sparse_q8",
            ("flashmla_sparse", "flashmla_sparse"),
        ),
        (
            "decode",
            "flashmla_sparse_q8",
            "flashmla_sparse",
            ("flashmla_sparse", "flashmla_sparse"),
        ),
        (
            "prefill",
            "flashmla_sparse_q8",
            "flashmla_sparse",
            ("flashmla_sparse_q8", "flashmla_sparse"),
        ),
        (
            "null",
            "flashmla_sparse",
            "flashmla_sparse_q8",
            ("flashmla_sparse", "flashmla_sparse_q8"),
        ),
    ],
)
def test_inactive_pd_q8_impl_cannot_reach_local_graph_capture(
    mode, prefill, decode, expected
):
    assert _normalize_inactive_q8_impl_for_role(prefill, decode, mode) == expected


@pytest.mark.parametrize(
    "disable_draft,graph_disabled,expected",
    [
        (False, False, False),
        (True, False, True),
        (False, True, True),
    ],
)
def test_ppu_eager_draft_cpu_lengths_follow_graph_disable(
    monkeypatch, disable_draft, graph_disabled, expected
):
    runner = SimpleNamespace(
        is_draft_worker=True,
        spec_algorithm=SimpleNamespace(is_eagle=lambda: True),
    )
    graph_checks = []

    def check_graph_backend(phase, backend):
        graph_checks.append((phase, backend))
        return graph_disabled

    monkeypatch.setattr(dsa_backend, "check_cuda_graph_backend", check_graph_backend)
    with dsa_backend.envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.override(
        disable_draft
    ):
        assert _needs_ppu_eager_draft_cpu_seq_lens(runner, True) is expected
        assert _needs_ppu_eager_draft_cpu_seq_lens(runner, False) is False
    if disable_draft:
        assert graph_checks == []
    else:
        assert graph_checks == [(Phase.DECODE, Backend.DISABLED)]


def test_inactive_pd_q8_backend_is_not_locally_validated():
    prefill_impl, decode_impl = _scope_dsa_impls_for_role(
        "flashmla_sparse_q8", "flashmla_kv", "decode"
    )
    _validate_flashmla_sparse_q8_backend(
        prefill_impl=prefill_impl,
        decode_impl=decode_impl,
        kv_cache_dtype=torch.float16,
        kv_cache_store_fp8=False,
        qk_rope_head_dim=64,
        device_sm_major=8,
    )


@pytest.mark.parametrize("kv_cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_q8_validator_accepts_bf16_and_fp8_kv_on_sm90(kv_cache_dtype):
    _validate_flashmla_sparse_q8_backend(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="tilelang",
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_store_fp8=kv_cache_dtype == torch.float8_e4m3fn,
        qk_rope_head_dim=64,
        device_sm_major=9,
    )


@pytest.mark.parametrize(
    "prefill_impl,decode_impl,kv_cache_dtype,store_fp8,rope,device_sm_major",
    [
        ("flashmla_sparse_q8", "tilelang", torch.float16, False, 64, 9),
        ("flashmla_sparse_q8", "trtllm", torch.bfloat16, False, 64, 10),
        ("tilelang", "flashmla_sparse_q8", torch.bfloat16, False, 64, 9),
        # An fp8 pool on a NoPE model is not supported yet.
        ("flashmla_sparse_q8", "flashmla_kv", torch.float8_e4m3fn, True, 0, 9),
    ],
)
def test_q8_validator_rejects_unsupported_configs(
    monkeypatch,
    prefill_impl,
    decode_impl,
    kv_cache_dtype,
    store_fp8,
    rope,
    device_sm_major,
):
    monkeypatch.setattr(dsa_backend, "_is_sail", False)
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(
            prefill_impl=prefill_impl,
            decode_impl=decode_impl,
            kv_cache_dtype=kv_cache_dtype,
            kv_cache_store_fp8=store_fp8,
            qk_rope_head_dim=rope,
            device_sm_major=device_sm_major,
        )


def test_q8_validator_rejects_hisparse():
    """Used to surface only once a batch of the wrong shape was formed, as an
    UnboundLocalError hours into serving; the launch flag is visible at
    construction."""
    kwargs = dict(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="tilelang",
        kv_cache_dtype=torch.bfloat16,
        kv_cache_store_fp8=False,
        qk_rope_head_dim=0,
        device_sm_major=9,
        hisparse_enabled=True,
    )
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(**kwargs)


def test_q8_validator_rejects_an_unpacked_fp8_pool():
    """An fp8 dtype whose pool is not stored packed stays in the raw 576-dim
    layout that the bf16 prefix gather cannot read; it previously surfaced as a
    message-less assert on the first prefix extend."""
    with pytest.raises(ValueError):
        _validate_flashmla_sparse_q8_backend(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="tilelang",
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
            qk_rope_head_dim=64,
            device_sm_major=9,
        )


def test_ppu_native_q8_geometry_accepts_only_raw_e4m3_nope_512():
    valid = dict(
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        kv_cache_dtype=torch.float8_e4m3fn,
        pool_dtype=torch.float8_e4m3fn,
        kv_cache_dim=512,
        packed_fp8=False,
    )
    _validate_ppu_native_q8_geometry(**valid)
    for field, value in (
        ("kv_lora_rank", 576),
        ("qk_rope_head_dim", 64),
        ("kv_cache_dtype", torch.bfloat16),
        ("pool_dtype", torch.bfloat16),
        ("kv_cache_dim", 528),
        ("packed_fp8", True),
    ):
        invalid = valid | {field: value}
        with pytest.raises(ValueError):
            _validate_ppu_native_q8_geometry(**invalid)


def _make_padder():
    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_shards_index_k = False
    backend.attn_dcp_size, backend.attn_dcp_rank = 1, 0
    backend._q8kv8_topk_pad_buf = None
    backend._q8kv8_topk_pad_width = None
    return backend


def test_pad_topk_width_pads_kpool_width_with_minus_one():
    indices = torch.arange(2 * 2051, dtype=torch.int32).view(2, 2051)
    padded = _make_padder()._pad_topk_width_buffered(indices, multiple=128)
    assert padded.shape == (2, 2176) and padded.is_contiguous()
    assert torch.equal(padded[:, :2051], indices)
    assert (padded[:, 2051:] == -1).all()


@pytest.mark.parametrize("width", [2048, 2176])
def test_pad_topk_width_is_zero_copy_on_aligned_widths(width):
    indices = torch.zeros((3, width), dtype=torch.int32)
    assert _make_padder()._pad_topk_width_buffered(indices, multiple=128) is indices


def test_pad_topk_width_rounds_64_aligned_width_to_128():
    """The SM90 kernel walks top-k in pairs of 64-wide blocks; a width that is
    only a multiple of 64 (tilelang's padding) is still rejected."""
    indices = torch.zeros((1, 2112), dtype=torch.int32)
    padded = _make_padder()._pad_topk_width_buffered(indices, multiple=128)
    assert padded.shape == (1, 2176)


def test_pad_topk_width_reuses_the_buffer_without_leaking_stale_ids():
    """The pad columns are -1-filled once at allocation and never rewritten, so a
    later call with fewer rows must still read -1 there rather than ids left by
    an earlier, larger call."""
    padder = _make_padder()
    first = padder._pad_topk_width_buffered(
        torch.full((4, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert (first[:, 2051:] == -1).all()
    buf = padder._q8kv8_topk_pad_buf
    second = padder._pad_topk_width_buffered(
        torch.full((2, 2051), 9, dtype=torch.int32), multiple=128
    )
    assert padder._q8kv8_topk_pad_buf is buf, "fewer rows must not reallocate"
    assert (second[:, :2051] == 9).all()
    assert (second[:, 2051:] == -1).all()


def test_pad_topk_width_does_not_share_a_buffer_across_different_real_widths():
    """Two different real widths can pad to the same total: 2051 and 2100 both
    round to 2176 at multiple=128. Reusing the buffer across them would leave the
    wider call's real ids in columns the narrower call must read as padding, and
    the SM90 kernel's -1 clamp would consume them as genuine top-k indices."""
    padder = _make_padder()
    wide = padder._pad_topk_width_buffered(
        torch.arange(1, 2100 + 1, dtype=torch.int32).unsqueeze(0), multiple=128
    )
    assert wide.shape == (1, 2176)
    narrow = padder._pad_topk_width_buffered(
        torch.full((1, 2051), 7, dtype=torch.int32), multiple=128
    )
    assert narrow.shape == (1, 2176)
    assert (narrow[:, :2051] == 7).all()
    assert (narrow[:, 2051:] == -1).all(), (
        "stale ids from the wider call leaked into the pad band"
    )


def test_kpool_tail_guard_admits_q8_for_prefill_only(monkeypatch):
    from sglang.srt.layers.attention.dsa import dsa_backend_kpool

    monkeypatch.setattr(dsa_backend_kpool, "is_sail", lambda: False)
    backend = SimpleNamespace(
        dsa_index_kpool=4, device_sm_major=9, dsa_kv_cache_store_fp8=False
    )
    indices = torch.full((2, 2051), -1, dtype=torch.int32)
    mixin = DeepseekSparseAttnBackendKPoolMixin
    assert (
        mixin._resolve_kpool_tail_backend(backend, indices, "flashmla_sparse_q8")
        == "flashmla_sparse_q8"
    )
    assert (
        mixin._resolve_kpool_tail_backend(backend, indices, "flashmla_sparse") == "fa3"
    )
    mixin._check_kpool_tail_backend(backend, indices, "flashmla_sparse_q8", "prefill")
    with pytest.raises(NotImplementedError):
        mixin._check_kpool_tail_backend(
            backend, indices, "flashmla_sparse_q8", "decode"
        )
    with pytest.raises(NotImplementedError):
        mixin._check_kpool_tail_backend(backend, indices, "flashmla_kv", "prefill")


def test_kpool_tail_guard_still_rejects_q8_over_a_packed_fp8_pool():
    """Gathering packed fp8 rows through kpool tail columns is untested, so the
    guard must stay in force there even though q8 prefill is admitted on bf16."""
    backend = SimpleNamespace(
        dsa_index_kpool=4, device_sm_major=9, dsa_kv_cache_store_fp8=True
    )
    indices = torch.full((2, 2051), -1, dtype=torch.int32)
    with pytest.raises(NotImplementedError):
        DeepseekSparseAttnBackendKPoolMixin._check_kpool_tail_backend(
            backend, indices, "flashmla_sparse_q8", "prefill"
        )


def test_ppu_native_q8_geometry_accepts_512_and_576():
    from sglang.srt.layers.attention.dsa_backend import _validate_ppu_native_q8_geometry

    for rope_dim, kv_dim in ((0, 512), (64, 576)):
        _validate_ppu_native_q8_geometry(
            kv_lora_rank=512,
            qk_rope_head_dim=rope_dim,
            kv_cache_dtype=torch.float8_e4m3fn,
            pool_dtype=torch.float8_e4m3fn,
            kv_cache_dim=kv_dim,
            packed_fp8=False,
        )
    with pytest.raises(ValueError):
        _validate_ppu_native_q8_geometry(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dtype=torch.float8_e4m3fn,
            pool_dtype=torch.float8_e4m3fn,
            kv_cache_dim=656,
            packed_fp8=True,
        )


def test_ppu_native_q8_role_switch_keeps_both_phases_active():
    from sglang.srt.layers.attention.dsa_backend import (
        _normalize_inactive_q8_impl_for_role,
        _scope_dsa_impls_for_role,
    )

    assert _scope_dsa_impls_for_role(
        "flashmla_sparse_q8", "flashmla_kv", "prefill", enable_pd_role_switch=True
    ) == ("flashmla_sparse_q8", "flashmla_kv")
    assert _normalize_inactive_q8_impl_for_role(
        "flashmla_sparse_q8", "flashmla_kv", "decode", enable_pd_role_switch=True
    ) == ("flashmla_sparse_q8", "flashmla_kv")


def test_ppu_flash_mla_startup_validation_checks_sail_signatures_and_decode(
    monkeypatch,
):
    from sglang.kernels.ops.attention import ppu_flash_mla

    class _GoodCfg:
        def __init__(self, *, q_scale, kv_scale):
            self.q_scale = q_scale
            self.kv_scale = kv_scale

    def _good_fwd(
        q,
        kv,
        indices,
        sm_scale,
        *,
        quantization,
        d_v,
        attn_sink,
        topk_length,
        out,
        compute_aux,
    ):
        return q, None, None

    def _good_decode(
        q, kv, indices, sm_scale, *, quantization, d_v, attn_sink, topk_length, out
    ):
        return q, None

    def _reset():
        monkeypatch.setattr(ppu_flash_mla, "_validated", False)
        monkeypatch.setattr(ppu_flash_mla, "_validated_decode", False)
        monkeypatch.setattr(ppu_flash_mla, "_import_error", None)
        monkeypatch.setattr(ppu_flash_mla, "_is_sail_runtime", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))

    # Accepts valid SAIL build + valid fwd/decode exports.
    _reset()
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
            flash_mla_sparse_quantized_decode_fwd=_good_decode,
        ),
    )
    ppu_flash_mla.require_sparse_fp8_attention(require_decode=True)

    # Rejects missing decode export when 576-wide decode is required.
    _reset()
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
        ),
    )
    ppu_flash_mla.require_sparse_fp8_attention(require_decode=False)
    with pytest.raises(RuntimeError, match="flash_mla_sparse_quantized_decode_fwd"):
        ppu_flash_mla.require_sparse_fp8_attention(require_decode=True)

    # Rejects incompatible forward signature.
    _reset()
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=lambda q, kv, indices, sm_scale: None,
        ),
    )
    with pytest.raises(RuntimeError, match="compatible flash_mla_sparse_quantized_fwd"):
        ppu_flash_mla.require_sparse_fp8_attention()

    # Rejects incompatible QuantizedAttentionConfig constructor.
    _reset()
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=lambda: None,
            flash_mla_sparse_quantized_fwd=_good_fwd,
        ),
    )
    with pytest.raises(RuntimeError, match="QuantizedAttentionConfig"):
        ppu_flash_mla.require_sparse_fp8_attention()

    # Rejects an export whose signature cannot be inspected.
    _reset()
    monkeypatch.setattr(
        ppu_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
        ),
    )
    monkeypatch.setattr(
        ppu_flash_mla.inspect,
        "signature",
        lambda _fn: (_ for _ in ()).throw(ValueError("no signature")),
    )
    with pytest.raises(
        RuntimeError, match="inspectable flash_mla_sparse_quantized_fwd"
    ):
        ppu_flash_mla.require_sparse_fp8_attention()


def test_ppu_native_q8_propagates_and_pads_attn_sink(monkeypatch):
    from sglang.kernels.ops import attention as attn_ops
    from sglang.srt.layers.attention import dsa_backend
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    recorded = {}

    def _fake_q_pad(dst, q_nope, q_rope, heads):
        dst.zero_()

    def _fake_fwd(q, kv, indices, sm_scale, d_v, topk_length, attn_sink=None):
        recorded["fwd_sink"] = attn_sink
        return torch.zeros((q.shape[0], q.shape[1], d_v), dtype=torch.bfloat16)

    def _fake_decode(q, kv, indices, sm_scale, d_v, topk_length, attn_sink=None):
        recorded["decode_sink"] = attn_sink
        return torch.zeros((q.shape[0], q.shape[1], d_v), dtype=torch.bfloat16)

    monkeypatch.setattr(dsa_backend, "concat_and_cast_q_fp8_pad", _fake_q_pad)
    monkeypatch.setattr(attn_ops, "flash_mla_sparse_quantized_fwd", _fake_fwd)
    monkeypatch.setattr(attn_ops, "flash_mla_sparse_quantized_decode_fwd", _fake_decode)

    backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
    backend.dsa_index_kpool = 1
    backend.flashmla_padding = 64
    backend._ppu_q8_topk_capacity = 2048
    backend._ppu_q8_max_num_tokens = 0
    backend._ppu_q8_buffers = {}
    backend._ppu_q8_buffers_eager = {}

    # 512+0 with 8 heads -> padded to 64 heads; sink must be padded with -inf.
    sink8 = torch.linspace(-1.0, 1.0, 8)
    out = backend._forward_ppu_native_q8(
        q_nope=torch.zeros((2, 8, 512), dtype=torch.bfloat16),
        q_rope=torch.zeros((2, 8, 0), dtype=torch.bfloat16),
        kv_cache=torch.zeros((64, 1, 512), dtype=torch.float8_e4m3fn),
        page_table_1=torch.zeros((2, 64), dtype=torch.int32),
        sm_scale=0.1,
        v_head_dim=512,
        topk_length=None,
        attn_sink=sink8,
        reuse_buffers=False,
    )
    assert out.shape == (2, 8, 512)
    assert recorded["fwd_sink"].shape == (64,)
    assert torch.equal(recorded["fwd_sink"][:8], sink8)
    assert torch.isneginf(recorded["fwd_sink"][8:]).all()

    # 512+64 decode with <=2048 columns -> routes to decode wrapper with exact sink.
    sink16 = torch.linspace(-2.0, 2.0, 16)
    out_dec = backend._forward_ppu_native_q8(
        q_nope=torch.zeros((2, 16, 512), dtype=torch.bfloat16),
        q_rope=torch.zeros((2, 16, 64), dtype=torch.bfloat16),
        kv_cache=torch.zeros((64, 1, 576), dtype=torch.float8_e4m3fn),
        page_table_1=torch.zeros((2, 64), dtype=torch.int32),
        sm_scale=0.1,
        v_head_dim=512,
        topk_length=None,
        attn_sink=sink16,
        reuse_buffers=True,
    )
    assert out_dec.shape == (2, 16, 512)
    assert torch.equal(recorded["decode_sink"], sink16)


def test_ppu_pd_layout_and_fp8_fallback_symmetry(monkeypatch):
    from sglang.srt.arg_groups import platform_hook
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.mem_cache import kv_cache_configurator
    from sglang.srt.runtime_context import (
        get_context,
        get_server_args,
        override_platform,
    )

    model_cfg = SimpleNamespace(
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        hf_config=SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            architectures=["GlmMoeDsaForCausalLM"],
            index_topk=2048,
        ),
    )
    monkeypatch.setattr(
        kv_cache_configurator,
        "current_platform",
        SimpleNamespace(is_sail=lambda: True),
    )

    def _row_dim(mode, prefill_be, decode_be, role_switch=False):
        with (
            override_platform(is_sail=True, device_sm=89),
            get_context().override_server_args(
                _model_config=model_cfg,
                kv_cache_dtype="fp8_e4m3",
                attention_backend="dsa",
                dsa_prefill_backend=prefill_be,
                dsa_decode_backend=decode_be,
                disaggregation_mode=mode,
                enable_pd_role_switch=role_switch,
            ),
        ):
            return kv_cache_configurator.calculate_mla_kv_cache_dim(
                model_config=model_cfg,
                kv_cache_dtype=torch.float8_e4m3fn,
            )

    # 1) Decode-only Q8 keeps raw 576 bytes regardless of inactive prefill setting.
    assert _row_dim("decode", "flashmla_sparse", "flashmla_sparse_q8") == 576
    assert _row_dim("decode", "flashmla_sparse_q8", "flashmla_sparse_q8") == 576
    # 2) Paired mixed Q8 prefill + flashmla_kv decode shares packed 656 bytes.
    assert _row_dim("prefill", "flashmla_sparse_q8", "flashmla_kv") == 656
    assert _row_dim("decode", "flashmla_sparse_q8", "flashmla_kv") == 656
    assert _row_dim("null", "flashmla_sparse_q8", "flashmla_kv") == 656
    # 3) Paired Q8 prefill + Q8 decode uses raw 576 bytes on both workers.
    assert _row_dim("prefill", "flashmla_sparse_q8", "flashmla_sparse_q8") == 576

    def _fallback(extra, mode):
        fields = {
            "_model_config": model_cfg,
            "kv_cache_dtype": "fp8_e4m3",
            "attention_backend": "dsa",
            "dsa_prefill_backend": "flashmla_sparse_q8",
            "dsa_decode_backend": "flashmla_kv",
            "disaggregation_mode": mode,
            "enable_pd_role_switch": False,
            "enable_mixed_chunk": False,
            "enable_hisparse": False,
            "speculative_draft_attention_backend": None,
        }
        fields.update(extra)
        with (
            override_platform(is_sail=True, device_sm=89),
            get_context().override_server_args(**fields),
        ):
            view = resolving_view(get_server_args())
            return platform_hook._sail_flashmla_fp8_kv_cache_fallback(view)

    # 4) Mixed Q8 prefill + flashmla_kv decode resolves identical KV dtype on both PD workers.
    for extra, expected in (
        ({}, {}),
        (
            {"speculative_draft_attention_backend": "flashmla"},
            {"kv_cache_dtype": "auto"},
        ),
        ({"enable_mixed_chunk": True}, {"kv_cache_dtype": "auto"}),
        ({"enable_hisparse": True}, {"kv_cache_dtype": "auto"}),
    ):
        for mode in ("prefill", "decode"):
            assert _fallback(extra, mode) == expected

    # 5) All mixed and homogeneous PD backend pairs resolve identical KV dtypes
    # across prefill and decode workers (both directions).
    for prefill_be, decode_be, expected in (
        ("flashmla_sparse_q8", "flashmla_sparse_q8", {}),
        ("flashmla_sparse_q8", "flashmla_kv", {}),
        ("flashmla_sparse", "flashmla_sparse_q8", {"kv_cache_dtype": "auto"}),
        ("flashmla_kv", "flashmla_sparse_q8", {"kv_cache_dtype": "auto"}),
        ("flashmla_sparse_q8", "flashmla_sparse", {"kv_cache_dtype": "auto"}),
    ):
        results = {}
        for mode in ("prefill", "decode", "null"):
            results[mode] = _fallback(
                {"dsa_prefill_backend": prefill_be, "dsa_decode_backend": decode_be},
                mode,
            )
        assert results == {"prefill": expected, "decode": expected, "null": expected}


def test_sail_q8_prefill_pads_kpool_width_and_clears_topk_length_for_mixed_nope(
    monkeypatch,
):
    from sglang.srt.arg_groups import platform_hook
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_flash_mla

    nope_cfg = SimpleNamespace(
        kv_lora_rank=512,
        qk_rope_head_dim=0,
        hf_config=SimpleNamespace(
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            architectures=["Glm5NextForConditionalGeneration"],
            index_topk=2048,
        ),
    )
    monkeypatch.setattr(
        platform_hook,
        "get_platform",
        lambda: SimpleNamespace(is_sail=True, device_sm=89),
    )
    monkeypatch.setattr(platform_hook, "model_config_of", lambda _v: nope_cfg)

    fake_flashmla = SimpleNamespace(
        flash_mla_sparse_quantized_fwd=lambda q, kv, indices, sm_scale, *, quantization, d_v, attn_sink, topk_length, out, compute_aux: (
            None
        ),
        flash_mla_sparse_quantized_decode_fwd=lambda q, kv, indices, sm_scale, *, quantization, d_v, attn_sink, topk_length, out: (
            None
        ),
        QuantizedAttentionConfig=lambda *, q_scale, kv_scale: SimpleNamespace(
            q_scale=q_scale, kv_scale=kv_scale
        ),
    )
    monkeypatch.setattr(sail_flash_mla, "_import_error", None)
    monkeypatch.setattr(sail_flash_mla, "_flashmla", fake_flashmla)

    for decode_be in ("flashmla_kv", "flashmla_sparse"):
        for mode in ("prefill", "decode"):
            view = SimpleNamespace(
                kv_cache_dtype="fp8_e4m3",
                attention_backend="dsa",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                dsa_prefill_backend="flashmla_sparse_q8",
                dsa_decode_backend=decode_be,
                disaggregation_mode=mode,
                enable_pd_role_switch=False,
                enable_mixed_chunk=False,
                enable_hisparse=False,
                enable_pdmux=False,
                speculative_draft_attention_backend=None,
            )
            assert platform_hook._sail_flashmla_fp8_kv_cache_fallback(view) == {
                "kv_cache_dtype": "auto"
            }
        sail_flash_mla.validate_sail_flashmla_sparse_q8(
            prefill_impl="flashmla_sparse_q8",
            decode_impl=decode_be,
            device_capability=(8, 9),
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_store_fp8=False,
            dsa_index_topk=2048,
            dsa_index_kpool=4,
        )

    recorded = {}

    def _fake_quant_fwd(**kwargs):
        recorded["indices"] = kwargs["indices"].clone()
        recorded["topk_length"] = kwargs["topk_length"]
        return torch.zeros((2, 16, 512), dtype=torch.bfloat16), None, None

    monkeypatch.setattr(
        sail_flash_mla, "flash_mla_sparse_quantized_fwd", _fake_quant_fwd
    )

    page_table = torch.full((2, 2051), -1, dtype=torch.int32)
    page_table[:, :8] = torch.arange(8, dtype=torch.int32)
    page_table[:, 2048:2051] = torch.tensor([100, 101, 102], dtype=torch.int32)
    out = sail_flash_mla.forward_sail_flashmla_sparse_q8_prefill(
        q_all=torch.zeros((2, 16, 512), dtype=torch.bfloat16),
        kv_cache=torch.zeros((128, 1, 512), dtype=torch.bfloat16),
        page_table_1=page_table,
        kv_dim=512,
        sm_scale=0.1,
        v_head_dim=512,
        topk_length=torch.tensor([8, 8], dtype=torch.int32),
        has_kpool=True,
    )
    assert out.shape == (2, 16, 512)
    assert recorded["indices"].shape == (2, 1, 2176)
    assert recorded["topk_length"] is None
    assert torch.equal(recorded["indices"][:, 0, :2051], page_table)
    assert torch.all(recorded["indices"][:, 0, 2051:] == -1)


def test_sail_q8_width_validation_and_interface_compatibility(monkeypatch):
    from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_flash_mla

    class _GoodCfg:
        def __init__(self, *, q_scale: float, kv_scale: float):
            self.q_scale = q_scale
            self.kv_scale = kv_scale

    def _good_fwd(
        q,
        kv,
        indices,
        sm_scale,
        *,
        quantization,
        d_v,
        attn_sink,
        topk_length,
        out,
        compute_aux,
    ):
        return q, None, None

    def _good_decode(
        q,
        kv,
        indices,
        sm_scale,
        *,
        quantization,
        d_v,
        attn_sink,
        topk_length,
        out,
    ):
        return q, None

    monkeypatch.setattr(sail_flash_mla, "_import_error", None)
    monkeypatch.setattr(
        sail_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
            flash_mla_sparse_quantized_decode_fwd=_good_decode,
        ),
    )

    with pytest.raises(ValueError, match="dsa_index_kpool >= 1"):
        sail_flash_mla.validate_sail_flashmla_sparse_q8(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_sparse_q8",
            device_capability=(8, 9),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
            dsa_index_topk=2048,
            dsa_index_kpool=0,
        )

    # Incompatible QuantizedAttentionConfig constructor is rejected.
    monkeypatch.setattr(
        sail_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=lambda: None,
            flash_mla_sparse_quantized_fwd=_good_fwd,
            flash_mla_sparse_quantized_decode_fwd=_good_decode,
        ),
    )
    with pytest.raises(RuntimeError, match="QuantizedAttentionConfig"):
        sail_flash_mla.validate_sail_flashmla_sparse_q8(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_kv",
            device_capability=(8, 9),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_store_fp8=False,
        )

    # Missing attn_sink/out/compute_aux in forward signature is rejected.
    monkeypatch.setattr(
        sail_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=lambda q, kv, indices, sm_scale: None,
            flash_mla_sparse_quantized_decode_fwd=_good_decode,
        ),
    )
    with pytest.raises(RuntimeError, match="flash_mla_sparse_quantized_fwd"):
        sail_flash_mla.validate_sail_flashmla_sparse_q8(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_kv",
            device_capability=(8, 9),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_store_fp8=False,
        )

    # Missing kwargs in decode signature is rejected when decode uses Q8.
    monkeypatch.setattr(
        sail_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
            flash_mla_sparse_quantized_decode_fwd=lambda q, kv, indices, sm_scale: None,
        ),
    )
    with pytest.raises(RuntimeError, match="flash_mla_sparse_quantized_decode_fwd"):
        sail_flash_mla.validate_sail_flashmla_sparse_q8(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_sparse_q8",
            device_capability=(8, 9),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dtype=torch.float8_e4m3fn,
            kv_cache_store_fp8=False,
        )

    # Prefill and decode runtime width/dtype guards reject malformed tables.
    q = torch.zeros((2, 16, 512), dtype=torch.bfloat16)
    kv = torch.zeros((16, 1, 512), dtype=torch.bfloat16)
    for bad_table in (
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2, 64), dtype=torch.int64),
        torch.zeros((2, 0), dtype=torch.int32),
        torch.zeros((2, 2240), dtype=torch.int32),
        torch.zeros((2, 4103), dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="page_table_1|2176"):
            sail_flash_mla.forward_sail_flashmla_sparse_q8_prefill(
                q_all=q,
                kv_cache=kv,
                page_table_1=bad_table,
                kv_dim=512,
                sm_scale=0.1,
                v_head_dim=512,
            )

    # Boundary vs oversized widths for both mixed NoPE decode pairs at startup.
    monkeypatch.setattr(
        sail_flash_mla,
        "_flashmla",
        SimpleNamespace(
            QuantizedAttentionConfig=_GoodCfg,
            flash_mla_sparse_quantized_fwd=_good_fwd,
            flash_mla_sparse_quantized_decode_fwd=_good_decode,
        ),
    )
    for decode_be in ("flashmla_kv", "flashmla_sparse"):
        for topk, kpool in ((2048, 4), (2176, 1)):
            sail_flash_mla.validate_sail_flashmla_sparse_q8(
                prefill_impl="flashmla_sparse_q8",
                decode_impl=decode_be,
                device_capability=(8, 9),
                kv_lora_rank=512,
                qk_rope_head_dim=0,
                kv_cache_dtype=torch.bfloat16,
                kv_cache_store_fp8=False,
                dsa_index_topk=topk,
                dsa_index_kpool=kpool,
            )
        for topk, kpool in ((2240, 1), (4096, 8)):
            with pytest.raises(ValueError, match="2176"):
                sail_flash_mla.validate_sail_flashmla_sparse_q8(
                    prefill_impl="flashmla_sparse_q8",
                    decode_impl=decode_be,
                    device_capability=(8, 9),
                    kv_lora_rank=512,
                    qk_rope_head_dim=0,
                    kv_cache_dtype=torch.bfloat16,
                    kv_cache_store_fp8=False,
                    dsa_index_topk=topk,
                    dsa_index_kpool=kpool,
                )

    # Positional constructor compatibility for PlatformInfo and CapabilityRequirement.
    from sglang.kernels.spec import CapabilityRequirement, DeviceType, PlatformInfo

    info = PlatformInfo("cuda", 8, 9, "ZW-M890P", 120)
    assert info.cuda_device_name == "ZW-M890P"
    assert info.cuda_sm_count == 120
    assert info.is_sail is False
    req = CapabilityRequirement(DeviceType.CUDA, (8, 9), (8, 9), "ZW-M890P", 120)
    assert req.cuda_name_contains == "ZW-M890P"
    assert req.cuda_sm_count == 120
    assert req.require_sail is False
    assert req.is_satisfied_by(info) is True
    for bad_table in (
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2, 64), dtype=torch.int64),
        torch.zeros((2, 0), dtype=torch.int32),
        torch.zeros((2, 2051), dtype=torch.int32),
        torch.zeros((2, 2112), dtype=torch.int32),
    ):
        with pytest.raises(ValueError, match="page_table_1"):
            sail_flash_mla.forward_sail_flashmla_sparse_q8_decode(
                q_all=q,
                kv_cache=kv,
                page_table_1=bad_table,
                kv_dim=512,
                sm_scale=0.1,
                v_head_dim=512,
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

"""Speculative Mamba slot mapping, lifecycle, PLE and radix state isolation."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.runtime_context import get_context, get_disagg, get_memory
from sglang.test.ci.ci_register import (
    register_cpu_ci,
    register_cuda_ci,
    register_ppu_ci,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=40, stage="base-b", runner_config="1-gpu-small")
# backend-specific: PPU model gating and PLA GDN state-slot lifecycle.
register_ppu_ci(est_time=40, suite="extra-test-1-gpu-ppu")

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU")


@pytest.fixture(autouse=True)
def runtime_context():
    with get_context().override_server_args(
        model_path="dummy", disable_radix_cache=False
    ):
        yield


def _pool(temporal=(2, 4, 4), *, indirect=True):
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

    cfg = NS(
        shape=NS(
            conv=[(8, 3)],
            temporal=temporal,
            conv_kernel=4,
            disable_conv_window_dedup=False,
        ),
        dtype=NS(conv=torch.bfloat16, temporal=torch.float32),
        is_kda=False,
    )
    return HybridReqToTokenPool(
        size=4,
        mamba_size=16,
        mamba_spec_state_size=4,
        max_context_len=64,
        device="cuda",
        enable_slot_indirection=indirect,
        enable_memory_saver=False,
        cache_params=cfg,
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=True,
        speculative_num_draft_tokens=3,
        speculative_eagle_topk=1,
        short_conv_layer_ids=[1],
        short_conv_state_shape=(8, 3),
        ngram_context_len=3,
    )


@pytest.mark.parametrize("tracking", [False, True])
@pytest.mark.parametrize("admission", ["retained", "mixed", "reused_row", "new_state"])
def test_acquire_preserves_live_alias_unless_row_or_state_is_new(tracking, admission):
    from sglang.srt.managers.schedule_batch import ReqKvInfo
    from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
    from sglang.srt.mem_cache.kv.state_storage import StateStorage
    from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool, ReqToTokenPool
    from sglang.srt.mem_cache.static_kv_storage import acquire_rows

    class Table(ReqToTokenPool):
        mamba_slot_indirection = True
        _publish_mamba_index_mapping = HybridReqToTokenPool._publish_mamba_index_mapping
        get_mamba_ping_pong_other_idx = (
            HybridReqToTokenPool.get_mamba_ping_pong_other_idx
        )

    table = Table(size=4, max_context_len=16, device="cpu", enable_memory_saver=False)
    table.enable_mamba_extra_buffer = tracking
    table.enable_mamba_extra_buffer_lazy = False
    table.mamba_ping_pong_track_buffer_size = 2
    table.mamba_initial_tracking_slots = 2
    table.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.zeros(5, 2).long()
    table.req_index_to_mamba_index_mapping = torch.tensor([0, 21, 0, 0, 0]).int()
    table._persistent_mamba_indices = torch.tensor([0, 5, 0, 0, 0]).int()
    table.mamba_slot_generations = torch.tensor([0, 7, 0, 0, 0]).long()
    table.mamba_mapping_stream = table.mamba_mapping_dependency = None
    table.free_slots.remove(1)
    state = StateStorage(
        sub_pool="mamba",
        pool=NS(size=32, replayssm_write_pos=None),
        slots=MambaSlotAllocator(32, "cpu"),
        layer_map={},
        short_conv_pool=None,
        ngram_pool=None,
    )
    state.slots.alloc(10)  # Reserve the existing persistent/tracking slots.
    req = NS(
        kv=ReqKvInfo(
            req_pool_idx=1,
            kv_allocated_len=8,
            mamba_pool_idx=torch.tensor(5).int(),
            mamba_ping_pong_track_buffer=torch.tensor([8, 9]),
        )
    )
    reqs = [req]
    if admission == "mixed":
        reqs.append(NS(kv=ReqKvInfo()))
    elif admission == "reused_row":
        table.free(req)
        reqs = [NS(kv=ReqKvInfo(mamba_pool_idx=torch.tensor(6).int()))]
    elif admission == "new_state":
        req.kv.mamba_pool_idx = None

    rows = acquire_rows(table, state, reqs)
    if admission in ("retained", "mixed"):
        assert table.req_index_to_mamba_index_mapping[1].item() == 21
        assert table._persistent_mamba_indices[1].item() == 5
        assert table.mamba_slot_generations[1].item() == 7
    else:
        assert rows[0] == 1
        assert table.req_index_to_mamba_index_mapping[1] == reqs[0].kv.mamba_pool_idx
        assert table._persistent_mamba_indices[1] == reqs[0].kv.mamba_pool_idx
        assert table.mamba_slot_generations[1].item() == 8
    if admission == "mixed":
        row = rows[1]
        assert table.req_index_to_mamba_index_mapping[row] == reqs[1].kv.mamba_pool_idx
        assert table.mamba_slot_generations[row].item() == 1
    if tracking:
        for req, row in zip(reqs, rows):
            torch.testing.assert_close(
                table.req_index_to_mamba_ping_pong_track_buffer_mapping[row],
                req.kv.mamba_ping_pong_track_buffer,
            )


@cuda
def test_alias_commit_radix_checkpoint_and_separate_ple():
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        scatter_mamba_states_after_mtp_verify,
    )
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    pool = _pool()
    m = pool.mamba_pool
    assert m.slot_indirection
    assert m.get_kv_size_bytes() == m.mem_usage_bytes_unique()
    c = m.mamba_cache
    assert (
        c.intermediate_ssm.untyped_storage().data_ptr()
        == c.temporal.untyped_storage().data_ptr()
    )
    assert (
        c.intermediate_conv_window[0].untyped_storage().data_ptr()
        == c.conv[0].untyped_storage().data_ptr()
    )
    rows = torch.tensor([1, 3], device="cuda")
    persistent = torch.tensor([2, 4], dtype=torch.int32, device="cuda")
    pool._publish_mamba_index_mapping([1, 3], persistent)
    c.intermediate_ssm.normal_()
    c.intermediate_conv_window[0].normal_()
    steps = torch.tensor([0, 2], device="cuda")
    track, track_steps = (
        torch.tensor([5, 6], device="cuda"),
        torch.tensor([1, -1], device="cuda"),
    )
    before = c.temporal[:, persistent.long()].clone()
    accepted = c.intermediate_ssm[:, rows, steps].clone()
    checkpoint = c.intermediate_ssm[:, rows[0], 1].clone()
    scatter_mamba_states_after_mtp_verify(
        c,
        persistent,
        steps,
        track,
        track_steps,
        src_indices_raw=rows,
        commit_persistent_state=False,
    )
    pool.commit_mamba_accept_steps(rows, steps)
    torch.testing.assert_close(c.temporal[:, persistent.long()], before, rtol=0, atol=0)
    torch.testing.assert_close(
        c.temporal[:, pool.get_mamba_indices(rows).long()], accepted, rtol=0, atol=0
    )
    torch.testing.assert_close(c.temporal[:, 5], checkpoint, rtol=0, atol=0)
    assert pool.get_ple_state_indices(rows).tolist() == [2, 4]

    # Exercise the integration method with resolved forward slots. PLE scratch
    # is batch-indexed, and its persistent destinations differ from SSM rows.
    backend = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    backend.linear_attn_backend = NS(
        state_pool=m, req_to_token_pool=pool, accept_lens_pool=None
    )
    calls = []
    backend._update_ple_state_after_mtp_verify = lambda *a: calls.append(a)
    slots = ForwardStateSlots(
        pool.get_mamba_indices(rows),
        track,
        None,
        rows,
        persistent,
        pool.mamba_slot_generations[rows].clone(),
    )
    backend.update_mamba_state_after_mtp_verify(
        steps, track, track_steps, None, req_pool_indices=rows, state_slots=slots
    )
    assert calls[0][0].tolist() == [2, 4]
    assert calls[0][-1] is None  # independent batch-position PLE scratch


@cuda
def test_state_host_roundtrip_and_row_reuse():
    pool = _pool()
    m = pool.mamba_pool
    rows = torch.tensor([1], device="cuda")
    pool._publish_mamba_index_mapping(
        [1], torch.tensor([2], device="cuda", dtype=torch.int32)
    )
    m.mamba_cache.intermediate_ssm[:, 1, 2].fill_(7)
    m.mamba_cache.intermediate_conv_window[0][:, 1, 2].fill_(11)
    pool.short_conv_pool.conv_state[:, 2].fill_(13)
    pool.ngram_pool.context[2].fill_(17)
    pool.commit_mamba_accept_steps(rows, torch.tensor([2], device="cuda"))
    pool.materialize_mamba_state(1, torch.tensor([2], device="cuda"))
    assert (m.mamba_cache.temporal[:, 2] == 7).all()
    assert (pool.short_conv_pool.conv_state[:, 2] == 13).all()
    assert (pool.ngram_pool.context[2] == 17).all()
    backup = m.get_cpu_copy(
        pool.get_mamba_indices_for_backup(1),
        sibling_indices=torch.tensor([2], device="cuda"),
    )
    target = torch.tensor([4], device="cuda")
    m.load_cpu_copy(backup, target)
    assert (m.mamba_cache.temporal[:, 4] == 7).all()
    assert (m.mamba_cache.conv[0][:, 4] == 11).all()
    assert (pool.short_conv_pool.conv_state[:, 4] == 13).all()
    assert (pool.ngram_pool.context[4] == 17).all()
    pool._publish_mamba_index_mapping([1], target.int())
    assert pool.get_mamba_indices(rows).tolist() == [4]
    assert pool.get_ple_state_indices(rows).tolist() == [4]


@cuda
def test_request_retraction_backs_up_live_state_and_persistent_ple():
    from sglang.srt.managers.schedule_batch import Req

    pool = _pool()
    m = pool.mamba_pool
    row = torch.tensor([1], device="cuda")
    pool._publish_mamba_index_mapping(
        row, torch.tensor([2], device="cuda", dtype=torch.int32)
    )
    m.mamba_cache.intermediate_ssm[:, 1, 2].fill_(7)
    pool.ngram_pool.context[2].fill_(17)
    pool.commit_mamba_accept_steps(row, torch.tensor([2], device="cuda"))
    args = []
    allocator = NS(
        cpu_copy_carries_mamba=True,
        state=NS(pool=m),
        get_cpu_copy=lambda *a, **kw: args.append(kw),
        load_cpu_copy=lambda *a, **kw: None,
    )
    req = NS(
        seqlen=4,
        kv=NS(
            req_pool_idx=1,
            mamba_pool_idx=torch.tensor(2, device="cuda"),
            holds_mamba=True,
            retraction_backup=None,
        ),
    )
    req._mamba_pool_needing_backup = lambda table, alloc: (
        Req._mamba_pool_needing_backup(req, table, alloc)
    )
    Req.offload_kv_cache(req, pool, allocator)
    assert args[0]["mamba_indices"] is None  # avoid a duplicate/stale state snapshot
    req.kv.mamba_pool_idx = torch.tensor(4, device="cuda")
    Req.load_kv_cache(req, pool, allocator)
    assert (m.mamba_cache.temporal[:, 4] == 7).all()
    assert (pool.ngram_pool.context[4] == 17).all()


def test_post_verify_stages_indirect_and_ple_slots():
    from sglang.srt.speculative.eagle_post_verify_graphs import (
        EaglePostVerifyGraphs,
        _post_verify_inputs,
    )

    rows = torch.tensor([1, 3])
    slots = ForwardStateSlots(
        torch.tensor([19, 22]),
        None,
        None,
        rows,
        torch.tensor([2, 4]),
        torch.tensor([7, 9]),
    )
    batch = NS(
        sampling_info=NS(is_all_greedy=True),
        seq_lens=torch.tensor([20, 30]),
        req_pool_indices=rows,
        mamba_track_indices=None,
    )
    verify = NS(
        draft_token=torch.zeros(6),
        retrieve_index=torch.zeros(2, 3),
        retrieve_next_token=torch.zeros(2, 3),
        retrieve_next_sibling=torch.zeros(2, 3),
    )
    staged = _post_verify_inputs(batch, verify, slots)
    obj = EaglePostVerifyGraphs.__new__(EaglePostVerifyGraphs)
    obj._target_worker = NS()
    slot = NS(staged=staged, forward_mode=None, tree_cache=None, tokens_per_request=3)
    with patch(
        "sglang.srt.speculative.spec_utils.commit_mamba_states_after_verify"
    ) as commit:
        obj._commit(slot, (None,) * 7)
    actual = commit.call_args.kwargs["state_slots"]
    for x, y in zip(slots, actual):
        assert x is y


@cuda
def test_delayed_commit_cannot_overwrite_reassigned_request_row():
    pool = _pool()
    rows = torch.tensor([1], device="cuda")
    pool.register_forward_stream(torch.cuda.Stream())
    pool._publish_mamba_index_mapping(
        [1], torch.tensor([2], device="cuda", dtype=torch.int32)
    )
    torch.cuda.current_stream().wait_stream(pool.mamba_mapping_stream)
    generation = pool.mamba_slot_generations[rows].clone()
    # Reassign the row before the previous forward's delayed commit arrives.
    pool._publish_mamba_index_mapping(
        [1], torch.tensor([4], device="cuda", dtype=torch.int32)
    )
    pool.commit_mamba_accept_steps(rows, torch.tensor([2], device="cuda"), generation)
    torch.cuda.current_stream().wait_stream(pool.mamba_mapping_stream)
    assert pool.get_mamba_indices(rows).tolist() == [4]
    assert pool.get_ple_state_indices(rows).tolist() == [4]
    current_generation = pool.mamba_slot_generations[rows].clone()
    pool.commit_mamba_accept_steps(
        rows, torch.tensor([1], device="cuda"), current_generation
    )
    torch.cuda.current_stream().wait_stream(pool.mamba_mapping_stream)
    assert (
        pool.get_mamba_indices(rows).tolist()
        == (pool.mamba_pool.spec_row_base + rows * 3 + 1).tolist()
    )


@cuda
def test_recurrent_draft_keeps_persistent_indices():
    pool = _pool()
    rows = torch.tensor([1], device="cuda")
    pool._publish_mamba_index_mapping(
        rows, torch.tensor([2], device="cuda", dtype=torch.int32)
    )
    pool.commit_mamba_accept_steps(rows, torch.tensor([2], device="cuda"))
    cfg = NS(
        shape=NS(
            conv=[(8, 3)],
            temporal=(2, 4, 4),
            disable_conv_window_dedup=False,
            conv_kernel=4,
        ),
        dtype=NS(conv=torch.bfloat16, temporal=torch.float32),
        is_kda=False,
    )
    clone = pool.clone_with_new_mamba(
        mamba_size=16,
        mamba_spec_state_size=4,
        cache_params=cfg,
        device="cuda",
        enable_mamba_extra_buffer=False,
        draft_model_idx=0,
        speculative_num_draft_tokens=3,
        speculative_eagle_topk=1,
    )
    assert not clone.mamba_slot_indirection
    assert clone.get_mamba_indices(rows).tolist() == [2]
    assert pool.get_mamba_indices(rows).tolist() != [2]
    pool._publish_mamba_index_mapping(
        rows, torch.tensor([4], device="cuda", dtype=torch.int32)
    )
    assert clone.get_mamba_indices(rows).tolist() == [4]


@cuda
def test_side_stream_graph_commit_and_reuse_dependency():
    pool = _pool()
    owner, side = torch.cuda.Stream(), torch.cuda.Stream()
    pool.register_forward_stream(owner)
    rows = torch.tensor([1], device="cuda")
    initial = torch.tensor([2], device="cuda", dtype=torch.int32)
    steps = torch.tensor([1], device="cuda")
    pool._publish_mamba_index_mapping(rows, initial)
    torch.cuda.current_stream().wait_stream(owner)
    generation = pool.mamba_slot_generations[rows].clone()
    # Warm the exact operation before capturing the fork/join to the writer.
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        pool.commit_mamba_accept_steps(rows, steps, generation)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=side):
        pool.commit_mamba_accept_steps(rows, steps, generation)
    with torch.cuda.stream(side):
        graph.replay()
    done = torch.cuda.Event()
    done.record(side)
    pool.mamba_mapping_dependency = done
    # The pending graph cannot later overwrite this new row's initial mapping.
    pool._publish_mamba_index_mapping(
        rows, torch.tensor([4], device="cuda", dtype=torch.int32)
    )
    torch.cuda.current_stream().wait_stream(owner)
    assert pool.get_mamba_indices(rows).tolist() == [4]


@cuda
def test_padding_cannot_overwrite_live_request_zero():
    pool = _pool()
    pool._publish_mamba_index_mapping(
        [0, 2], torch.tensor([2, 4], device="cuda", dtype=torch.int32)
    )
    req = torch.tensor([0, 0, 2, 2], device="cuda")
    groups = torch.tensor([0, -1, 2, -1], device="cuda", dtype=torch.int32)
    steps = torch.tensor([1, 2, 0, 2], device="cuda")
    generation = pool.mamba_slot_generations[req].clone()
    expected = pool.mamba_pool.spec_row_base + torch.tensor([1, 6], device="cuda")
    for _ in range(32):
        pool.commit_mamba_accept_steps(req, steps, generation, source_groups=groups)
        assert (
            pool.get_mamba_indices(torch.tensor([0, 2], device="cuda")).tolist()
            == expected.tolist()
        )


@cuda
@pytest.mark.parametrize("pla", [False, True])
def test_gdn_verify_reuses_accepted_alias_across_rounds(pla):
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

    torch.manual_seed(721)
    pool = _pool(temporal=(2, 128, 128))
    state = pool.mamba_pool.mamba_cache.temporal[0]
    scratch = pool.mamba_pool.mamba_cache.intermediate_ssm[0]
    state.normal_(std=0.01)
    reference = state.clone()
    ref_scratch = scratch.clone()
    rows = torch.tensor([1, 3], device="cuda")
    persistent = torch.tensor([2, 4], device="cuda", dtype=torch.int32)
    pool._publish_mamba_index_mapping(rows, persistent)
    cu = torch.tensor([0, 3, 6], device="cuda", dtype=torch.int32)
    A_log = torch.zeros(2, device="cuda", dtype=torch.float32)
    dt_bias = torch.zeros(2, device="cuda", dtype=torch.bfloat16)
    with envs.SGLANG_SAIL_PLA_CUDA.override(pla):
        for round_id in range(4):
            q, k = [
                torch.randn(1, 6, 1, 128, device="cuda", dtype=torch.bfloat16)
                for _ in range(2)
            ]
            v = torch.randn(1, 6, 2, 128, device="cuda", dtype=torch.bfloat16)
            a, b = [
                torch.randn(6, 2, device="cuda", dtype=torch.bfloat16) for _ in range(2)
            ]
            kwargs = {
                "A_log": A_log,
                "a": a,
                "dt_bias": dt_bias,
                "softplus_beta": 1.0,
                "softplus_threshold": 20.0,
                "q": q,
                "k": k,
                "v": v,
                "b": b,
                "use_qk_l2norm_in_kernel": True,
                "cu_seqlens": cu,
                "disable_state_update": True,
                "intermediate_state_indices": rows.int(),
                "cache_steps": 3,
            }
            expected = fused_sigmoid_gating_delta_rule_update(
                **kwargs,
                initial_state_source=reference,
                initial_state_indices=persistent,
                intermediate_states_buffer=ref_scratch,
            )
            actual = fused_sigmoid_gating_delta_rule_update(
                **kwargs,
                initial_state_source=state,
                initial_state_indices=pool.get_mamba_indices(rows),
                intermediate_states_buffer=scratch,
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            steps = torch.tensor([round_id % 3, (round_id + 1) % 3], device="cuda")
            reference[persistent.long()] = ref_scratch[rows, steps]
            pool.commit_mamba_accept_steps(rows, steps)
            torch.testing.assert_close(
                state[pool.get_mamba_indices(rows).long()],
                reference[persistent.long()],
                rtol=0,
                atol=0,
            )


@pytest.mark.parametrize(
    "arch,ppu,draft,gdn,role,unified,expected",
    [
        ("Qwen4ExpForConditionalGeneration", True, False, True, "decode", False, True),
        ("Qwen4ExpForCausalLMMTP", True, True, True, "decode", False, False),
        ("Qwen3NextForCausalLM", True, False, True, "decode", False, False),
        ("BailingMoeForCausalLM", True, False, False, "decode", False, False),
        ("NemotronHForCausalLM", True, False, False, "decode", False, False),
        (
            "Qwen4ExpForConditionalGeneration",
            False,
            False,
            True,
            "decode",
            False,
            False,
        ),
        (
            "Qwen4ExpForConditionalGeneration",
            True,
            False,
            False,
            "decode",
            False,
            False,
        ),
        (
            "Qwen4ExpForConditionalGeneration",
            True,
            False,
            True,
            "prefill",
            False,
            False,
        ),
        ("Qwen4ExpForConditionalGeneration", True, False, True, "null", False, False),
        ("Qwen4ExpForConditionalGeneration", True, False, True, "decode", True, False),
    ],
)
def test_slot_mapping_model_and_runtime_scope(
    arch, ppu, draft, gdn, role, unified, expected
):
    from sglang.srt.mem_cache import kv_cache_configurator as k

    owner = NS(
        model_config=NS(hf_config=NS(architectures=[arch])),
        is_draft_worker=draft,
        hybrid_gdn_config=NS() if gdn else None,
    )
    with (
        envs.SGLANG_ENABLE_MAMBA_SLOT_INDIRECTION.override(True),
        patch.object(k, "is_sail", return_value=ppu),
        get_disagg().override(disaggregation_mode=role),
        get_memory().override(enable_unified_memory=unified),
    ):
        assert k.KVCacheConfigurator._use_mamba_slot_indirection(owner) is expected


def test_slot_mapping_switch_off_does_not_inspect_model():
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    with envs.SGLANG_ENABLE_MAMBA_SLOT_INDIRECTION.override(False):
        assert not KVCacheConfigurator._use_mamba_slot_indirection(NS())


@cuda
def test_pool_without_model_opt_in_retains_original_state_copy():
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        scatter_mamba_states_after_mtp_verify,
    )

    pool = _pool(indirect=False)  # global switch is set, but this model did not opt in
    assert not pool.mamba_slot_indirection
    assert pool.mamba_slot_generations is None
    assert pool.req_index_to_ple_index_mapping is None
    state = pool.mamba_pool.mamba_cache
    assert (
        state.temporal.untyped_storage().data_ptr()
        != state.intermediate_ssm.untyped_storage().data_ptr()
    )
    state.intermediate_ssm.fill_(7)
    state.intermediate_conv_window[0].fill_(11)
    slots = torch.tensor([2, 4], dtype=torch.int32, device="cuda")
    steps = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    scatter_mamba_states_after_mtp_verify(state, slots, steps, None, None)
    assert (state.temporal[:, slots.long()] == 7).all()
    assert (state.conv[0][:, slots.long()] == 11).all()


@cuda
def test_strided_checkpoint_source_requires_explicit_opt_in():
    from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
        fused_mamba_state_scatter_with_mask,
    )

    pool = _pool()
    source = pool.mamba_pool.mamba_cache.intermediate_ssm
    source.normal_()
    assert not source.is_contiguous()
    dest = torch.zeros_like(pool.mamba_pool.mamba_cache.temporal)
    slots = torch.tensor([2, 4], dtype=torch.int32, device="cuda")
    steps = torch.tensor([0, 2], dtype=torch.int32, device="cuda")
    rows = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    with pytest.raises(ValueError, match="src tensor must be contiguous"):
        fused_mamba_state_scatter_with_mask(dest, source, slots, steps, rows)
    fused_mamba_state_scatter_with_mask(
        dest, source, slots, steps, rows, allow_strided_src=True
    )
    assert torch.equal(dest[:, slots.long()], source[:, rows.long(), steps.long()])
    with pytest.raises(ValueError, match="entry dims"):
        fused_mamba_state_scatter_with_mask(
            dest, source.transpose(-1, -2), slots, steps, rows, allow_strided_src=True
        )


@cuda
@pytest.mark.parametrize("indirect", [False, True])
def test_checkpoint_descriptor_excludes_speculative_work_space(indirect):
    """HiCache requires PLE and main/draft checkpoint capacities to match."""
    pool = _pool(indirect=indirect)
    info = pool.mamba_pool.get_device_pool_infos()[0].buffer_info
    info.validate()
    assert info.temporal.shape[1] == pool.mamba_pool.persistent_rows
    assert all(
        x.shape[0] == info.temporal.shape[1] for x in info.extra_checkpoint_buffers
    )
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

    host = MambaPoolHost(
        info,
        2,
        0,
        device_capacity=pool.mamba_pool.size,
        pin_memory=False,
        layout="page_first",
    )
    assert host.buffer_info.temporal.data_ptr() == info.temporal.data_ptr()


@cuda
def test_mapping_publication_joins_the_allocating_stream():
    """Allocation completion must include the writer before PD reads its slot."""
    pool = _pool()
    writer, caller = torch.cuda.Stream(), torch.cuda.Stream()
    pool.register_forward_stream(writer)
    rows = torch.tensor([1], device="cuda")
    slots = torch.tensor([2], device="cuda", dtype=torch.int32)
    pool._publish_mamba_index_mapping(rows, slots)
    torch.cuda.synchronize()
    slots.fill_(4)
    caller.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=caller):
        pool._publish_mamba_index_mapping(rows, slots)
        # This read runs on the allocating stream, not on the forward writer.
        observed = pool.get_mamba_indices(rows).clone()
    graph.replay()
    caller.synchronize()
    assert observed.tolist() == [4]


@cuda
def test_replay_validator_accepts_indirect_working_slots():
    """Accepted aliases lie beyond the persistent checkpoint allocation."""
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as h
    from sglang.srt.model_executor.forward_mode import ForwardMode

    pool = _pool()
    rows = torch.tensor([1], device="cuda")
    pool._publish_mamba_index_mapping(
        rows, torch.tensor([2], device="cuda", dtype=torch.int32)
    )
    pool.commit_mamba_accept_steps(rows, torch.tensor([2], device="cuda"))
    backend = h.MambaAttnBackendBase.__new__(h.MambaAttnBackendBase)
    backend.req_to_token_pool = pool
    backend.state_pool = pool.mamba_pool
    backend._state_ids = NS(ids=lambda indices: indices)
    backend.mamba_slot_indirection = True
    backend._fused_state_indices_ok = False
    backend.replayssm_write_pos_list = None
    backend.replayssm_ring_indices_list = None
    backend.pad_slot_id = -1
    backend.topk = 1
    backend.state_indices_list = [torch.empty(1, device="cuda", dtype=torch.int32)]
    backend.intermediate_indices_list = [torch.empty_like(rows)]
    backend.ple_indices_list = [torch.empty_like(rows)]
    backend.slot_generation_list = [torch.empty_like(rows)]
    backend.query_start_loc_list = [torch.empty(2, device="cuda", dtype=torch.int32)]
    backend.cached_cuda_graph_verify_query_start_loc = torch.tensor(
        [0, 3], device="cuda", dtype=torch.int32
    )
    with patch.object(h, "_validate_mamba_replay_state_indices", True):
        metadata = backend._replay_metadata(
            bs=1,
            req_pool_indices=rows,
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=NS(draft_token_num=3),
            seq_lens_cpu=None,
            num_padding=0,
        )
    assert (
        metadata.mamba_cache_indices.tolist() == pool.get_mamba_indices(rows).tolist()
    )
    assert metadata.mamba_cache_indices.item() >= pool.mamba_pool.persistent_rows


@cuda
def test_nonindirect_pp_commit_allows_missing_request_rows():
    """Optional request rows must remain optional in the original PLE path."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

    pool = _pool(indirect=False)
    pool.short_conv_pool.intermediate_conv_state[:, 0, 1].fill_(7)
    pool.ngram_pool.intermediate_context[0, 1].fill_(11)
    parts = {SHORT_CONV_PART: pool.short_conv_pool, NGRAM_PART: pool.ngram_pool}
    backend = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
    backend.linear_attn_backend = NS(
        state_pool=pool.mamba_pool,
        req_to_token_pool=pool,
        accept_lens_pool=None,
        token_to_kv_pool=NS(layer_router=NS(part_view=parts.get)),
    )
    slots = ForwardStateSlots(torch.tensor([2], device="cuda"), None, None)
    with envs.SGLANG_ENABLE_PP_SPEC.override(True):
        backend.update_mamba_state_after_mtp_verify(
            torch.tensor([1], device="cuda"),
            None,
            None,
            None,
            req_pool_indices=None,
            state_slots=slots,
        )
    assert (pool.short_conv_pool.conv_state[:, 2] == 7).all()
    assert (pool.ngram_pool.context[2] == 11).all()


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))

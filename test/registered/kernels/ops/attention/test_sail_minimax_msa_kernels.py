# SPDX-License-Identifier: Apache-2.0
"""SAIL MiniMax MSA planning, metadata kernels and packed page-table bounds."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.hardware_backend.sail.attention.msa import (
    _aligned_max_k_tiles,
    _allocate_eager_plan_workspace,
    _decode_layer,
    _PpuMsaForwardState,
    _PpuMsaSharedState,
    msa_ppu_forward_decode,
    msa_ppu_forward_extend,
    ppu_msa_available,
)
from sglang.srt.hardware_backend.sail.kernels.msa_metadata import (
    _force_init_local_scores_into,
    _pack_len_meta_into,
)
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.kernels.sail_msa import make_sail_msa_backend
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

PAGE = 128
HEAD_DIM = 128
HAS_GPU = torch.cuda.is_available()


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail/CUDA unavailable",
)
class TestPlanWorkspaceIsolation(CustomTestCase):
    def test_verify_graph_replay_crosses_page_boundary(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        device = torch.device("cuda")
        backend = make_sail_msa_backend(device)
        self.assertTrue(backend.use_msa_ppu)
        backend._ppu_msa_shared = _PpuMsaSharedState(backend)
        state = backend._ppu_msa_ver = _PpuMsaForwardState(
            backend, device, torch.bfloat16, qo_len=4
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            seq_lens=torch.tensor([10], dtype=torch.int32, device=device),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )

        backend._ppu_msa_idx_scale = HEAD_DIM**-0.5
        q = torch.randn(4, 64, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn_like(q[:, :4])
        idx_k = torch.randn(4 * PAGE, 1, HEAD_DIM, dtype=q.dtype, device=device)
        k = torch.randn(4 * PAGE, 4, HEAD_DIM, dtype=q.dtype, device=device)
        v = torch.randn_like(k)

        def run_verify():
            backend.init_forward_metadata_in_graph(batch)
            return msa_ppu_forward_decode(
                backend, q, idx_q, idx_k, k, v, batch, verify_meta=backend._verify_meta
            )[1]

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run_verify()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = run_verify()
        for prefix, expected in [(126, [1, 1, 2, 2]), (255, [2, 3, 3, 3])]:
            batch.seq_lens.fill_(prefix)
            graph.replay()
            self.assertEqual(state.kv_buf.tolist(), [prefix + 4])
            self.assertEqual(state.tok_pages_tok.tolist(), expected)
            self.assertEqual(
                state.kv_indices[: expected[-1]].tolist(), list(range(expected[-1]))
            )
            state.need_build = True
            torch.testing.assert_close(output, run_verify(), rtol=0, atol=0)

    def test_dedicated_workspaces_preserve_plan_metadata(self):
        from msa_for_sail import allocate_graph_workspace, fmha_sail_plan

        indexer_workspace = allocate_graph_workspace(
            1,
            4,
            num_kv_heads=1,
            max_qo_len=186,
            page_size=PAGE,
            num_kv_splits=-1,
            device="cuda",
            output_maxscore=True,
        )
        indexer_plan = fmha_sail_plan(
            torch.tensor([186], dtype=torch.int32),
            torch.tensor([186], dtype=torch.int32),
            4,
            num_kv_heads=1,
            page_size=PAGE,
            num_kv_splits=-1,
            output_maxscore=True,
            causal=True,
            given_workspace=indexer_workspace,
        )
        before = indexer_plan[3]["qo_segment_lens"].cpu().tolist()

        attend_workspace = allocate_graph_workspace(
            1,
            4,
            num_kv_heads=4,
            max_qo_len=16,
            page_size=PAGE,
            kv_block_num=16,
            num_kv_splits=-1,
            device="cuda",
        )
        fmha_sail_plan(
            torch.tensor([16], dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            4,
            num_kv_heads=4,
            page_size=PAGE,
            kv_block_num=16,
            num_kv_splits=-1,
            causal=True,
            given_workspace=attend_workspace,
        )

        self.assertEqual(before, [186])
        self.assertEqual(indexer_plan[3]["qo_segment_lens"].cpu().tolist(), [186])

    def test_exact_workspace_handles_skewed_prefill_batch(self):
        from msa_for_sail import fmha_sail_plan

        qo_lens = torch.tensor([1024] + [1] * 63, dtype=torch.int32)
        kv_lens = qo_lens + 4096
        indexer_workspace = _allocate_eager_plan_workspace(
            qo_lens,
            4,
            num_kv_heads=1,
            page_size=PAGE,
            kv_block_num=-1,
            num_kv_splits=-1,
            output_maxscore=True,
            use_fp8_kvcache=False,
            device=torch.device("cuda"),
        )
        indexer_plan = fmha_sail_plan(
            qo_lens,
            kv_lens,
            4,
            num_kv_heads=1,
            page_size=PAGE,
            num_kv_splits=-1,
            output_maxscore=True,
            causal=True,
            given_workspace=indexer_workspace,
        )
        self.assertEqual(
            indexer_plan[3]["qo_segment_lens"].cpu().tolist(), qo_lens.tolist()
        )

        attend_workspace = _allocate_eager_plan_workspace(
            qo_lens,
            8,
            num_kv_heads=8,
            page_size=PAGE,
            kv_block_num=16,
            num_kv_splits=-1,
            output_maxscore=False,
            use_fp8_kvcache=False,
            device=torch.device("cuda"),
        )
        attend_plan = fmha_sail_plan(
            qo_lens,
            kv_lens,
            8,
            num_kv_heads=8,
            page_size=PAGE,
            kv_block_num=16,
            num_kv_splits=-1,
            causal=True,
            given_workspace=attend_workspace,
        )
        self.assertEqual(
            attend_plan[3]["qo_segment_lens"].sum().item(), qo_lens.sum().item()
        )


@unittest.skipUnless(HAS_GPU, "CUDA/PPU device unavailable")
class TestGpuMetadataKernels(CustomTestCase):
    def test_pack_len_meta_matches_reference(self):
        page_counts = [2, 3]
        seq_lens = torch.tensor(
            [PAGE + 1, 2 * PAGE + 1], dtype=torch.int32, device="cuda"
        )
        req_to_token = torch.zeros(2, 3 * PAGE, dtype=torch.int64, device="cuda")
        physical_pages = [[4, 1], [2, 5, 3]]
        for request, pages in enumerate(physical_pages):
            for logical_page, physical_page in enumerate(pages):
                tokens = torch.arange(
                    physical_page * PAGE,
                    (physical_page + 1) * PAGE,
                    dtype=torch.int64,
                    device="cuda",
                )
                req_to_token[
                    request, logical_page * PAGE : (logical_page + 1) * PAGE
                ] = tokens

        out = torch.full((sum(page_counts),), -1, dtype=torch.int32, device="cuda")
        kv_lens = torch.empty(2, dtype=torch.int32, device="cuda")
        tok_pages = torch.empty(2, dtype=torch.int32, device="cuda")
        page_starts = torch.empty(2, dtype=torch.int32, device="cuda")
        _pack_len_meta_into(
            out,
            req_to_token,
            torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
            seq_lens,
            kv_lens,
            tok_pages,
            page_starts,
            len(page_counts),
            max(page_counts),
            8,
        )
        torch.cuda.synchronize()

        self.assertEqual(out.cpu().tolist(), [4, 1, 2, 5, 3])
        self.assertEqual(kv_lens.cpu().tolist(), [PAGE + 1, 2 * PAGE + 1])
        self.assertEqual(tok_pages.cpu().tolist(), page_counts)
        self.assertEqual(page_starts.cpu().tolist(), [0, 2])

        # Page ids past the end of the pool clamp to the last physical page.
        out.fill_(-1)
        _pack_len_meta_into(
            out,
            req_to_token,
            torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
            seq_lens,
            kv_lens,
            tok_pages,
            page_starts,
            len(page_counts),
            max(page_counts),
            4,
        )
        torch.cuda.synchronize()
        self.assertEqual(out.cpu().tolist(), [3, 1, 2, 3, 3])

    def test_force_init_local_scores_matches_reference(self):
        pages = [0, 1, 5, 40, 1024, 1025, 12160]
        tok_pages = torch.tensor(pages, dtype=torch.int32, device="cuda")
        for dtype in (torch.float32, torch.bfloat16):
            for init, local in ((2, 3), (1025, 1), (2, 1025), (12160, 1 << 24)):
                with self.subTest(dtype=dtype, init=init, local=local):
                    expected = torch.full(
                        (2, max(pages), len(pages)), -torch.inf, dtype=dtype
                    )
                    scores = expected.cuda()
                    _force_init_local_scores_into(scores, tok_pages, init, local)
                    for token, count in enumerate(pages):
                        expected[:, : min(init, count), token] = 1.0e30
                        expected[:, max(count - local, 0) : count, token] = 1.0e29
                    self.assertTrue(torch.equal(scores.cpu(), expected))


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail, or CUDA/PPU device unavailable",
)
class TestDecodeFp8AttendStaging(CustomTestCase):
    def test_direct_attend_stages_bf16_q_to_fixed_fp8_buffer(self):
        import msa_for_sail

        device = torch.device("cuda")
        bs, max_bs, pages, h_idx, h_q, h_kv = 2, 4, 2, 4, 8, 4
        backend = SimpleNamespace(
            _ppu_msa_max_bs=max_bs,
            max_kv_len=pages * PAGE,
            kv_pool=SimpleNamespace(main_pool=SimpleNamespace(size=pages * PAGE)),
            _ppu_msa_num_idx_heads=h_idx,
            _ppu_msa_num_q_heads=h_q,
            topk_blocks=16,
            init_blocks=1,
            local_blocks=1,
            _ppu_msa_score_dtype=torch.float32,
            _ppu_msa_indexer_fp8=False,
            _ppu_msa_attend=True,
            _ppu_msa_use_fp8_kvcache=True,
            idx_head_dim=HEAD_DIM,
            _ppu_msa_idx_scale=HEAD_DIM**-0.5,
            _ppu_msa_scale=HEAD_DIM**-0.5,
        )
        state = _PpuMsaForwardState(backend, device, torch.bfloat16)
        state.indexer_plan = object()
        state.attend_plan = object()
        state.max_score_active = torch.full(
            (h_idx, state.k_tiles, bs),
            -float("inf"),
            dtype=backend._ppu_msa_score_dtype,
            device=device,
        )
        q = torch.randn(bs, h_q, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn(bs, h_idx, HEAD_DIM, dtype=torch.bfloat16, device=device)
        idx_k = torch.randn(
            pages * PAGE, 1, HEAD_DIM, dtype=torch.bfloat16, device=device
        )
        k_cache = torch.randn(
            pages * PAGE, h_kv, HEAD_DIM, dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        v_cache = torch.randn(
            pages * PAGE, h_kv, HEAD_DIM, dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        run_mock = mock.MagicMock(return_value=(None, None))
        with (
            mock.patch.object(msa_for_sail, "fmha_sail", run_mock),
            mock.patch.object(msa_for_sail, "sparse_topk_select", mock.MagicMock()),
            mock.patch(
                "sglang.srt.hardware_backend.sail.attention.msa"
                "._force_init_local_scores_into"
            ),
        ):
            out = _decode_layer(backend, state, bs, q, idx_q, idx_k, k_cache, v_cache)

        self.assertEqual(run_mock.call_count, 2)
        self.assertIs(run_mock.call_args_list[0].args[0], idx_q)
        attend_call = run_mock.call_args_list[1]
        attend_q = attend_call.args[0]
        self.assertEqual(attend_q.dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_q.data_ptr(), state.attend_q_fp8.data_ptr())
        self.assertTrue(torch.equal(attend_q, q.to(torch.float8_e4m3fn)))
        self.assertEqual(attend_call.args[1].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.args[2].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.kwargs["out"].dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail/CUDA unavailable",
)
class TestPrefillPlanReuse(CustomTestCase):
    """All sparse layers of one prefill forward share one set of plans.

    Simulates a multi-layer forward: each layer calls ``msa_ppu_forward_extend``
    with the same forward batch but a freshly allocated ``cu_seqlens`` (what
    ``MiniMaxSparseAttnBackend.forward_extend`` does). Only the indexer chunk
    plans and the whole-batch attend plan may run ``fmha_sail_plan`` — once
    per forward, never per layer.
    """

    def test_fmha_sail_plan_runs_once_per_forward_not_per_layer(self):
        import msa_for_sail

        device = torch.device("cuda")
        h_idx, h_q, h_kv, topk = 4, 8, 4, 16
        total_q, kv_len, pages = 64, 2 * PAGE, 4

        backend = SimpleNamespace(
            _ppu_msa_state=None,
            _ppu_msa_attend=True,
            _ppu_msa_use_fp8_kvcache=False,
            _ppu_msa_indexer_fp8=False,
            _ppu_msa_score_dtype=torch.float32,
            _ppu_msa_num_idx_heads=h_idx,
            _ppu_msa_num_q_heads=h_q,
            num_kv_heads=h_kv,
            topk_blocks=topk,
            max_kv_len=pages * PAGE,
            init_blocks=1,
            local_blocks=2,
            req_to_token=torch.arange(
                pages * PAGE, dtype=torch.int64, device=device
            ).unsqueeze(0),
            kv_pool=SimpleNamespace(main_pool=SimpleNamespace(size=pages * PAGE)),
            _ppu_msa_idx_scale=128**-0.5,
            _ppu_msa_scale=128**-0.5,
        )
        forward_batch = SimpleNamespace(
            seq_lens=torch.tensor([kv_len], dtype=torch.int32, device=device),
            seq_lens_cpu=torch.tensor([kv_len], dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )
        q = torch.randn(total_q, h_q, 128, dtype=torch.bfloat16, device=device)
        idx_q = torch.randn(total_q, h_idx, 128, dtype=torch.bfloat16, device=device)
        idx_k_cache = torch.randn(
            pages * PAGE, 1, 128, dtype=torch.bfloat16, device=device
        )
        k_cache = torch.randn(
            pages * PAGE, h_kv, 128, dtype=torch.bfloat16, device=device
        )
        v_cache = torch.randn_like(k_cache)
        extend_seq_lens = torch.tensor([total_q], dtype=torch.int32, device=device)
        prefix_lens = torch.tensor([kv_len - total_q], dtype=torch.int32, device=device)

        plan_mock = mock.MagicMock(return_value=None)
        run_mock = mock.MagicMock(return_value=(None, None))
        select_mock = mock.MagicMock(return_value=None)
        with (
            mock.patch.object(msa_for_sail, "fmha_sail_plan", plan_mock),
            mock.patch.object(msa_for_sail, "fmha_sail", run_mock),
            mock.patch.object(msa_for_sail, "sparse_topk_select", select_mock),
        ):
            for _ in range(3):
                # Fresh offsets must not invalidate a plan for the same batch.
                cu_seqlens = torch.tensor(
                    [0, total_q], dtype=torch.int32, device=device
                )
                msa_ppu_forward_extend(
                    backend,
                    q,
                    idx_q,
                    idx_k_cache,
                    k_cache,
                    v_cache,
                    forward_batch,
                    cu_seqlens,
                    forward_batch.seq_lens,
                    prefix_lens,
                    extend_seq_lens,
                    [total_q],
                    max_seqlen_q=total_q,
                )

        # 1 indexer chunk plan + 1 whole-batch attend plan, shared by 3 layers.
        self.assertEqual(plan_mock.call_count, 2)
        self.assertNotIn("use_fp8_kvcache", plan_mock.call_args_list[0].kwargs)
        self.assertFalse(plan_mock.call_args_list[1].kwargs["use_fp8_kvcache"])
        self.assertGreaterEqual(
            run_mock.call_count, 3 * 2
        )  # indexer + attend per layer
        self.assertIsNotNone(backend._ppu_msa_state)
        self.assertNotIn("attend_q_fp8", backend._ppu_msa_state)

        # A new forward (init_forward_metadata_out_graph clears the state and a
        # new ForwardBatch arrives) rebuilds: plan count grows again.
        forward_batch2 = SimpleNamespace(
            seq_lens=torch.tensor([kv_len + PAGE], dtype=torch.int32, device=device),
            seq_lens_cpu=torch.tensor([kv_len + PAGE], dtype=torch.int64),
            req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        )
        backend._ppu_msa_state = None
        backend._ppu_msa_use_fp8_kvcache = True
        k_cache_fp8 = k_cache.to(torch.float8_e4m3fn)
        v_cache_fp8 = v_cache.to(torch.float8_e4m3fn)
        with (
            mock.patch.object(msa_for_sail, "fmha_sail_plan", plan_mock),
            mock.patch.object(msa_for_sail, "fmha_sail", run_mock),
            mock.patch.object(msa_for_sail, "sparse_topk_select", select_mock),
        ):
            cu_seqlens = torch.tensor([0, total_q], dtype=torch.int32, device=device)
            msa_ppu_forward_extend(
                backend,
                q,
                idx_q,
                idx_k_cache,
                k_cache_fp8,
                v_cache_fp8,
                forward_batch2,
                cu_seqlens,
                forward_batch2.seq_lens,
                prefix_lens,
                extend_seq_lens,
                [total_q],
                max_seqlen_q=total_q,
            )
        self.assertEqual(plan_mock.call_count, 4)
        self.assertNotIn("use_fp8_kvcache", plan_mock.call_args_list[-2].kwargs)
        self.assertTrue(plan_mock.call_args_list[-1].kwargs["use_fp8_kvcache"])
        indexer_call, attend_call = run_mock.call_args_list[-2:]
        self.assertTrue(torch.equal(indexer_call.args[0], idx_q))
        attend_q = attend_call.args[0]
        self.assertEqual(attend_q.dtype, torch.float8_e4m3fn)
        self.assertEqual(
            attend_q.data_ptr(), backend._ppu_msa_state["attend_q_fp8"].data_ptr()
        )
        self.assertTrue(torch.equal(attend_q, q.to(torch.float8_e4m3fn)))
        self.assertEqual(attend_call.args[1].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.args[2].dtype, torch.float8_e4m3fn)
        self.assertEqual(attend_call.kwargs["out"].dtype, torch.bfloat16)


def _table_capacity(bs: int, max_ctx: int) -> int:
    return (bs - 1) * ((max_ctx + PAGE - 1) // PAGE) + _aligned_max_k_tiles(max_ctx)


def _run_mixed_length_extend(lens, exts, max_ctx):
    """Run msa_ppu_forward_extend on a mixed-length batch; return (out, state, pages, sum_pages, capacity)."""
    device = torch.device("cuda")
    h_idx, h_q, h_kv, topk = 2, 32, 2, 16

    pages = [(kv + PAGE - 1) // PAGE for kv in lens]
    page_starts = [sum(pages[:i]) for i in range(len(pages))]
    sum_pages = sum(pages)
    pool_slots = sum_pages * PAGE
    req_to_token = torch.zeros(len(lens), max_ctx, dtype=torch.int64, device=device)
    for i, n in enumerate(pages):
        req_to_token[i, : n * PAGE] = (
            torch.arange(n * PAGE, dtype=torch.int64, device=device)
            + page_starts[i] * PAGE
        )

    # Poison the size class the capacity-sized page table is allocated from
    # so an undersized or uninitialized table would hand back stale non-zero
    # page ids, as a long-lived server allocator does.
    capacity = _table_capacity(len(lens), max_ctx)
    poison = [
        torch.empty(capacity, dtype=torch.int32, device=device) for _ in range(16)
    ]
    for buf in poison:
        buf.fill_(0x7FFFFFFF)
    del poison

    backend = SimpleNamespace(
        _ppu_msa_state=None,
        _ppu_msa_attend=True,
        _ppu_msa_use_fp8_kvcache=False,
        _ppu_msa_indexer_fp8=True,
        _ppu_msa_score_dtype=torch.bfloat16,
        _ppu_msa_num_idx_heads=h_idx,
        _ppu_msa_num_q_heads=h_q,
        num_kv_heads=h_kv,
        topk_blocks=topk,
        max_kv_len=max_ctx,
        init_blocks=0,
        local_blocks=1,
        req_to_token=req_to_token,
        kv_pool=SimpleNamespace(main_pool=SimpleNamespace(size=pool_slots)),
        _ppu_msa_idx_scale=HEAD_DIM**-0.5,
        _ppu_msa_scale=HEAD_DIM**-0.5,
    )
    total_q = sum(exts)
    forward_batch = SimpleNamespace(
        seq_lens=torch.tensor(lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(lens, dtype=torch.int64),
        req_pool_indices=torch.arange(len(lens), dtype=torch.int64, device=device),
    )
    q = torch.randn(total_q, h_q, HEAD_DIM, dtype=torch.bfloat16, device=device)
    idx_q = torch.randn(total_q, h_idx, HEAD_DIM, dtype=torch.bfloat16, device=device)
    idx_k_cache = torch.randn(
        pool_slots, 1, HEAD_DIM, dtype=torch.bfloat16, device=device
    ).to(torch.float8_e4m3fn)
    k_cache = torch.randn(
        pool_slots, h_kv, HEAD_DIM, dtype=torch.bfloat16, device=device
    )
    v_cache = torch.randn_like(k_cache)
    cu_seqlens = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(exts), 0).tolist()),
        dtype=torch.int32,
        device=device,
    )
    prefix_lens = torch.tensor(
        [kv - e for kv, e in zip(lens, exts)], dtype=torch.int32, device=device
    )

    _, out = msa_ppu_forward_extend(
        backend,
        q,
        idx_q,
        idx_k_cache,
        k_cache,
        v_cache,
        forward_batch,
        cu_seqlens,
        forward_batch.seq_lens,
        prefix_lens,
        torch.tensor(exts, dtype=torch.int32, device=device),
        exts,
        max_seqlen_q=max(exts),
    )
    torch.cuda.synchronize()
    return out, backend._ppu_msa_state, pages, sum_pages, capacity


@unittest.skipUnless(
    HAS_GPU and ppu_msa_available(),
    "msa_for_sail, or CUDA/PPU device unavailable",
)
class TestPrefillPackedPageTableTail(CustomTestCase):
    def test_mixed_length_batch_resolves_padding_pages_to_page_zero(self):
        out, state, pages, sum_pages, capacity = _run_mixed_length_extend(
            [8192, 1536], [512, 1536], 1 << 20
        )
        self.assertTrue(torch.isfinite(out.float()).all())
        # Premise: the short request really selected padding tiles past its
        # own page count, i.e. the tail of the table is reachable.
        short_rows = state["topk_buf"][512:]
        self.assertGreaterEqual(int(short_rows.max()), pages[1])
        # The unwritten tail must read as physical page 0, not stale garbage.
        table = state["kv_indices"]
        self.assertEqual(table.numel(), capacity)
        self.assertEqual(int(table[sum_pages:].abs().max()), 0)

    def test_small_context_aligned_candidates_stay_in_table(self):
        # One 1024-token request: 8 pages, but the selector window is the
        # aligned tile count (128), so padding ids far exceed the request's
        # page count. The table must be sized and zero-filled for that.
        out, state, pages, sum_pages, capacity = _run_mixed_length_extend(
            [1024], [1024], 1024
        )
        self.assertTrue(torch.isfinite(out.float()).all())
        topk_rows = state["topk_buf"]
        self.assertGreaterEqual(int(topk_rows.max()), pages[0])
        table = state["kv_indices"]
        self.assertEqual(table.numel(), capacity)
        self.assertEqual(int(table[sum_pages:].abs().max()), 0)


if __name__ == "__main__":
    unittest.main()

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _resolve_dflash_draft_kv_ring
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.platforms import current_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    compute_draft_kv_ring_tail_plan,
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_pool_rows,
    draft_kv_ring_rows_per_req,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=7, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
SWITCH = envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING
SWA_MLA_DRAFT = {
    "num_hidden_layers": 5,
    "dflash_config": {"attention_mode": "mla"},
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 1024,
}
SWA_MHA_DRAFT = {
    "num_hidden_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 2048,
}


@contextlib.contextmanager
def _switch(value=True):
    """``value=None`` leaves the switch unset, so its default applies."""
    with SWITCH.override(True if value is None else value):
        if value is None:
            SWITCH.clear()
        yield


def _args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        speculative_algorithm="DFLASH",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        speculative_draft_attention_backend="cutedsl_mla",
        dcp_size=8,
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


class TestResolveDraftKVRing(CustomTestCase):
    def _resolve(self, args, draft_cfg=SWA_MLA_DRAFT) -> bool:
        """``draft_cfg=None``: the decision must not load the draft config."""
        load = patch(
            f"{HOOK_MODULE}._load_draft_hf_config",
            return_value=draft_cfg,
            side_effect=None if draft_cfg else AssertionError("draft config loaded"),
        )
        with load:
            _resolve_dflash_draft_kv_ring(args)
        return resolution_result(args, "speculative_dflash_draft_kv_ring")

    def _assert_rejected(self, args, draft_cfg=SWA_MLA_DRAFT):
        with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1"):
            self._resolve(args, draft_cfg=draft_cfg)

    def test_on_for_a_sliding_mla_draft(self):
        for backend in ("cutedsl_mla", "trtllm_mla"):
            with self.subTest(backend=backend), _switch():
                args = _args(speculative_draft_attention_backend=backend)
                self.assertTrue(self._resolve(args))

    def test_on_under_pd(self):
        for backend in ("mooncake", "nixl"):
            with self.subTest(backend=backend), _switch():
                args = _args(
                    disaggregation_mode="decode",
                    disaggregation_transfer_backend=backend,
                )
                self.assertTrue(self._resolve(args))

    def test_rejected_by_launch_flags_without_loading_the_draft(self):
        cases = {
            "prefill over mori": _args(
                disaggregation_mode="prefill", disaggregation_transfer_backend="mori"
            ),
            "decode host receive": _args(
                disaggregation_mode="decode",
                disaggregation_decode_host_receive_threshold=0.5,
            ),
            "unified": _args(enable_unified_memory=True),
            "flashinfer": _args(speculative_draft_attention_backend="flashinfer"),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(args, draft_cfg=None)

    def test_rejected_for_drafts_it_does_not_fit(self):
        cases = {
            "mixed": dict(
                SWA_MLA_DRAFT,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
            ),
            "not mla": dict(SWA_MLA_DRAFT, dflash_config={}),
        }
        for name, draft_cfg in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(_args(), draft_cfg=draft_cfg)

    def test_rejected_under_dcp_when_the_draft_does_not_run_dcp(self):
        # Ascend drafts run without DCP, so their rows are not DCP-collapsed.
        with (
            _switch(),
            patch("sglang.srt.configs.model_config.is_npu", return_value=True),
        ):
            self._assert_rejected(_args(dcp_size=8))
            self.assertTrue(self._resolve(_args(dcp_size=1)))


def _mha_args(**overrides) -> ServerArgs:
    kwargs = dict(speculative_draft_attention_backend="trtllm_mha", dcp_size=1)
    kwargs.update(overrides)
    return _args(**kwargs)


class TestResolveMHADraftKVRing(CustomTestCase):
    def _resolve(self, args, draft_cfg=SWA_MHA_DRAFT, cuda=True) -> bool:
        with patch.object(current_platform, "is_cuda", return_value=cuda):
            return TestResolveDraftKVRing._resolve(self, args, draft_cfg=draft_cfg)

    def _assert_rejected(self, args, draft_cfg=SWA_MHA_DRAFT, cuda=True):
        with self.assertRaisesRegex(ValueError, "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1"):
            self._resolve(args, draft_cfg=draft_cfg, cuda=cuda)

    def test_on_for_a_sliding_mha_draft(self):
        cases = {
            "trtllm_mha": _mha_args(),
            "fa3": _mha_args(speculative_draft_attention_backend="fa3"),
            "fa4": _mha_args(speculative_draft_attention_backend="fa4"),
            "fa3 prefill over nixl": _mha_args(
                speculative_draft_attention_backend="fa3",
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="nixl",
            ),
            "fa3 decode over nixl": _mha_args(
                speculative_draft_attention_backend="fa3",
                disaggregation_mode="decode",
                disaggregation_transfer_backend="nixl",
            ),
            "pd prefill over mooncake": _mha_args(
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="mooncake",
            ),
            "pd decode over mooncake": _mha_args(
                disaggregation_mode="decode",
                disaggregation_transfer_backend="mooncake",
            ),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self.assertTrue(self._resolve(args))

    def test_mha_rejected_by_launch_flags_without_loading_the_draft(self):
        cases = {
            "dcp": _mha_args(dcp_size=8),
            "attn cp": _mha_args(attn_cp_size=2),
            "dp attention": _mha_args(attn_dp_size=2),
            "draft window": _mha_args(speculative_draft_window_size=512),
        }
        for name, args in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(args, draft_cfg=None)
        with self.subTest("not cuda"), _switch():
            self._assert_rejected(_mha_args(), draft_cfg=None, cuda=False)

    def test_mha_rejected_for_drafts_it_does_not_fit(self):
        cases = {
            "mixed": dict(
                SWA_MHA_DRAFT,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
            ),
            "mla": SWA_MLA_DRAFT,
        }
        for name, draft_cfg in cases.items():
            with self.subTest(name), _switch():
                self._assert_rejected(_mha_args(), draft_cfg=draft_cfg)


WINDOW_LEFT = 1023
BLOCK = 8
_NO_MEM_POOL = SimpleNamespace(maybe_get_custom_mem_pool=lambda: None)


def _ring(dcp, req_to_token_rows=4, dcp_rank=0, pool=_NO_MEM_POOL):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, dcp_size=dcp
        ),
        dcp_size=dcp,
        req_to_token_rows=req_to_token_rows,
        device="cpu",
        window_left=WINDOW_LEFT,
        dcp_rank=dcp_rank,
        pool=pool,
    )


class TestDraftKVRingLayout(CustomTestCase):
    def test_window_and_block_never_share_a_row(self):
        for dcp in (1, 8):
            with self.subTest(dcp=dcp):
                ring = _ring(dcp)
                p = 123457
                # The block's rows and every row a query in that block can read.
                keys = torch.arange(p - WINDOW_LEFT, p + BLOCK)
                locs = ring.locs(torch.full_like(keys, 2), keys)
                self.assertEqual(locs.unique().numel(), keys.numel())

    def test_extend_keeps_only_the_readable_tail(self):
        ring = _ring(8)
        lens = torch.tensor([3000, 40])
        prefix = torch.tensor([0, 100])
        positions = torch.cat(
            [torch.arange(int(a), int(a + n)) for a, n in zip(prefix, lens)]
        )
        locs = ring.extend_locs(
            req_pool_indices=torch.tensor([1, 2]),
            positions=positions,
            extend_lens=lens,
            seq_ends=prefix + lens,
        )
        first, second = locs[:3000], locs[3000:]
        kept = first != 0
        self.assertEqual(int(kept.sum()), ring.span)
        self.assertTrue(bool(kept[-ring.span :].all()))
        self.assertEqual(first[kept].unique().numel(), ring.span)
        self.assertTrue(bool((second != 0).all()))

    def test_the_floor_resets_when_the_slot_is_allocated_again(self):
        pool = ReqToTokenPool(
            size=3, row_width=8, device="cpu", enable_memory_saver=False
        )
        ring = _ring(1)
        slot = pool.alloc_rows(1)[0]
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=slot))
        ring.record_floors([req], [100], pool.req_generation)
        ring.record_floors([req], [3000], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 100)
        # The same request gets the same slot back, as after a retraction.
        pool.free_rows([slot])
        self.assertEqual(pool.alloc_rows(1), [slot])
        ring.record_floors([req], [5], pool.req_generation)
        self.assertEqual(int(ring.min_pos[slot]), 5)


PAGE = 64
MHA_WINDOW_LEFT = 2047


def _paged_ring(req_to_token_rows=4, block=BLOCK):
    return DFlashDraftKVRing(
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=MHA_WINDOW_LEFT, block_size=block, page_size=PAGE
        ),
        dcp_size=1,
        req_to_token_rows=req_to_token_rows,
        device="cpu",
        window_left=MHA_WINDOW_LEFT,
        dcp_rank=0,
        pool=_NO_MEM_POOL,
        page_size=PAGE,
    )


class TestPagedDraftKVRing(CustomTestCase):
    def test_geometry_is_whole_pages(self):
        for block in (1, 8, 16):
            rows = draft_kv_ring_paged_rows_per_req(
                window_left=MHA_WINDOW_LEFT, block_size=block, page_size=PAGE
            )
            self.assertEqual(rows % PAGE, 0)
            self.assertGreaterEqual(rows, MHA_WINDOW_LEFT + 1 + block + PAGE)
        # The pool's sink is one page, so the last request's last row still fits.
        ring = _paged_ring(req_to_token_rows=6)
        pool_rows = draft_kv_ring_pool_rows(
            req_to_token_rows=6, rows_per_req=ring.rows_per_req, page_size=PAGE
        )
        self.assertEqual(pool_rows, PAGE + 6 * ring.rows_per_req)
        last = ring.locs(torch.tensor([5]), torch.tensor([ring.rows_per_req - 1]))
        self.assertEqual(int(last), pool_rows - 1)

    def test_page_table_reads_the_rows_locs_write(self):
        ring = _paged_ring()
        width = 200
        cols = (torch.arange(width) % ring.pages_per_req).to(torch.int32)
        reqs = torch.tensor([3, 0, 2])
        table = torch.empty((3, width), dtype=torch.int32)
        ring.fill_page_table(reqs, cols, table)
        ring.min_pos[reqs] = torch.tensor([0, 777, 5000], dtype=torch.int32)
        for i, (req, floor) in enumerate(zip(reqs.tolist(), [0, 777, 5000])):
            for end in (floor + 1, floor + 2100, floor + 9000):
                keys = torch.arange(max(floor, end - MHA_WINDOW_LEFT - BLOCK), end)
                locs = ring.locs(torch.full_like(keys, req), keys)
                rel = keys - floor
                self.assertTrue(
                    torch.equal(locs // PAGE, table[i, rel // PAGE].to(torch.int64))
                )
                self.assertTrue(torch.equal(locs % PAGE, rel % PAGE))

    def test_window_and_block_never_share_a_page(self):
        ring = _paged_ring()
        req = torch.tensor([1])
        for floor in (0, 13, 64):
            ring.min_pos[req] = floor
            for prefix in range(floor, floor + 3 * PAGE + 5, 7):
                prefix += 10_000
                keys = torch.arange(
                    max(floor, prefix - MHA_WINDOW_LEFT), prefix + BLOCK
                )
                locs = ring.locs(req.expand_as(keys), keys)
                logical = (keys - floor) // PAGE
                physical = locs // PAGE
                self.assertEqual(logical.unique().numel(), physical.unique().numel())
                self.assertEqual(locs.unique().numel(), keys.numel())
                # Page 0 is the sink, no request row lands there.
                self.assertTrue(bool((physical >= 1).all()))

    def test_relative_seq_lens_floor_and_clamp(self):
        ring = _paged_ring()
        ring.min_pos[torch.tensor([1, 2])] = torch.tensor([100, 9], dtype=torch.int32)
        seq_lens = torch.tensor([150, 5, 40], dtype=torch.int64)
        rel = ring.relative_seq_lens(torch.tensor([1, 2, 0]), seq_lens)
        self.assertEqual(rel.tolist(), [50, 0, 40])
        self.assertEqual(rel.dtype, torch.int64)

    def test_extend_starts_at_the_floor(self):
        ring = _paged_ring()
        reqs = torch.tensor([2])
        prefix, n = 1000, 300
        ring.min_pos[reqs] = prefix
        positions = torch.arange(prefix, prefix + n)
        locs = ring.extend_locs(
            req_pool_indices=reqs,
            positions=positions,
            extend_lens=torch.tensor([n]),
            seq_ends=torch.tensor([prefix + n]),
        )
        base = PAGE + 2 * ring.rows_per_req
        self.assertEqual(locs.tolist(), list(range(base, base + n)))

    def test_mla_ring_keeps_its_layout(self):
        for dcp in (1, 8):
            ring = _ring(dcp)
            self.assertFalse(ring.paged)
            ring.min_pos.fill_(500)
            req = torch.tensor([3] * 40)
            pos = torch.arange(4000, 4040)
            expected = (
                1 + 3 * ring.rows_per_req + (pos // dcp) % ring.rows_per_req
            ) * dcp + pos % dcp
            self.assertTrue(torch.equal(ring.locs(req, pos), expected))

    def test_paged_ring_rejects_dcp_and_partial_pages(self):
        for rows, dcp in ((PAGE * 3 + 1, 1), (PAGE * 3, 2)):
            with self.subTest(rows=rows, dcp=dcp), self.assertRaises(ValueError):
                DFlashDraftKVRing(
                    rows_per_req=rows,
                    dcp_size=dcp,
                    req_to_token_rows=2,
                    device="cpu",
                    window_left=MHA_WINDOW_LEFT,
                    dcp_rank=0,
                    pool=_NO_MEM_POOL,
                    page_size=PAGE,
                )


class TestDraftKVRingPDTransfer(CustomTestCase):
    def _received(self, prefill_dcp, decode_dcp, seq_len):
        received = {}
        for rank in range(decode_dcp):
            src_rank = rank if prefill_dcp == decode_dcp else 0
            prefill = _ring(prefill_dcp, req_to_token_rows=8, dcp_rank=src_rank)
            decode = _ring(decode_dcp, req_to_token_rows=8, dcp_rank=rank)
            src, dst = draft_kv_ring_row_pairs(
                prefill.transfer_rows(3, seq_len).tolist(),
                decode.transfer_rows(5, seq_len).tolist(),
            )
            first = max(0, seq_len - WINDOW_LEFT - 1)
            positions = [p for p in range(first, seq_len) if p % decode_dcp == rank]
            received[rank] = (positions, src, dst, prefill, decode)
        return received

    def test_each_decode_rank_gets_the_window_positions_it_owns(self):
        for prefill_dcp, decode_dcp in ((1, 8), (8, 8)):
            for seq_len in (5, WINDOW_LEFT + 1, 5000):
                with self.subTest(prefill=prefill_dcp, decode=decode_dcp, L=seq_len):
                    received = self._received(prefill_dcp, decode_dcp, seq_len)
                    for positions, src, dst, prefill, decode in received.values():
                        pos = torch.tensor(positions, dtype=torch.int64)
                        # The rows each side's own locs give those positions.
                        self.assertEqual(
                            src,
                            (
                                prefill.locs(torch.full_like(pos, 3), pos)
                                // prefill_dcp
                            ).tolist(),
                        )
                        self.assertEqual(
                            dst,
                            (
                                decode.locs(torch.full_like(pos, 5), pos) // decode_dcp
                            ).tolist(),
                        )


class TestPagedDraftKVRingPDTransfer(CustomTestCase):
    def test_decode_reads_what_prefill_wrote(self):
        page, window_left, block = 4, 15, 4
        rows = draft_kv_ring_paged_rows_per_req(
            window_left=window_left, block_size=block, page_size=page
        )

        def ring():
            return DFlashDraftKVRing(
                rows_per_req=rows,
                dcp_size=1,
                req_to_token_rows=8,
                device="cpu",
                window_left=window_left,
                dcp_rank=0,
                pool=_NO_MEM_POOL,
                page_size=page,
            )

        for floor, seq_len in ((0, 7), (0, 40), (13, 14), (13, 50), (6, 300)):
            with self.subTest(floor=floor, seq_len=seq_len):
                prefill, decode = ring(), ring()
                pool_rows = page + 8 * rows
                src_pool = torch.full((pool_rows,), -1, dtype=torch.int64)
                dst_pool = torch.full((pool_rows,), -2, dtype=torch.int64)
                prefill.min_pos[3] = floor
                decode.min_pos[5] = 999
                positions = torch.arange(floor, seq_len)
                src_pool[prefill.locs(torch.full_like(positions, 3), positions)] = (
                    positions
                )
                src, dst = draft_kv_ring_row_pairs(
                    prefill.transfer_rows(3, seq_len).tolist(),
                    decode.transfer_rows(5, seq_len).tolist(),
                )
                self.assertEqual(len(src), rows)
                dst_pool[dst] = src_pool[src]
                decode.min_pos[5] = prefill.min_pos[3]
                keys = torch.arange(max(floor, seq_len - window_left), seq_len)
                got = dst_pool[decode.locs(torch.full_like(keys, 5), keys)]
                self.assertTrue(torch.equal(got, keys))
                cols = (torch.arange(128) % decode.pages_per_req).to(torch.int32)
                table = torch.empty((1, 128), dtype=torch.int32)
                decode.fill_page_table(torch.tensor([5]), cols, table)
                rel = keys - floor
                read = table[0, rel // page].to(torch.int64) * page + rel % page
                self.assertTrue(torch.equal(dst_pool[read], keys))


class TestDraftKVRingTailOnlyPlan(CustomTestCase):
    def test_non_final_chunk_fully_overwritten_skips_draft(self):
        reqs = [SimpleNamespace(full_untruncated_fill_ids=[0] * 50000)]
        skip, keep = compute_draft_kv_ring_tail_plan(
            reqs, prefix_lens=[0], extend_lens=[16384], span=1028
        )
        self.assertTrue(skip)
        self.assertIsNone(keep)

    def test_partial_chunk_keeps_only_surviving_tail_indices(self):
        reqs = [SimpleNamespace(full_untruncated_fill_ids=[0] * 50000)]
        # Chunk spans [32768, 49152); surviving window starts at 50000 - 1028 = 48972.
        skip, keep = compute_draft_kv_ring_tail_plan(
            reqs, prefix_lens=[32768], extend_lens=[16384], span=1028
        )
        self.assertFalse(skip)
        self.assertEqual(keep, list(range(48972 - 32768, 16384)))

    def test_short_or_final_chunk_keeps_all_tokens(self):
        reqs = [SimpleNamespace(full_untruncated_fill_ids=[0] * 50000)]
        skip, keep = compute_draft_kv_ring_tail_plan(
            reqs, prefix_lens=[49152], extend_lens=[848], span=1028
        )
        self.assertFalse(skip)
        self.assertIsNone(keep)

        short_reqs = [SimpleNamespace(full_untruncated_fill_ids=[0] * 800)]
        skip_short, keep_short = compute_draft_kv_ring_tail_plan(
            short_reqs, prefix_lens=[0], extend_lens=[800], span=1028
        )
        self.assertFalse(skip_short)
        self.assertIsNone(keep_short)

    def test_mixed_batch_keeps_active_request_tokens_only(self):
        reqs = [
            SimpleNamespace(full_untruncated_fill_ids=[0] * 50000),
            SimpleNamespace(full_untruncated_fill_ids=[0] * 500),
        ]
        skip, keep = compute_draft_kv_ring_tail_plan(
            reqs, prefix_lens=[0, 0], extend_lens=[16384, 500], span=1028
        )
        self.assertFalse(skip)
        self.assertEqual(keep, list(range(16384, 16884)))

    def test_missing_full_fill_ids_falls_back_safely_to_chunk_end(self):
        reqs = [SimpleNamespace()]
        skip, keep = compute_draft_kv_ring_tail_plan(
            reqs, prefix_lens=[0], extend_lens=[4096], span=1028
        )
        self.assertFalse(skip)
        self.assertEqual(keep, list(range(4096 - 1028, 4096)))

    def test_empty_batch_does_not_skip(self):
        skip, keep = compute_draft_kv_ring_tail_plan(
            [], prefix_lens=[], extend_lens=[], span=1028
        )
        self.assertFalse(skip)
        self.assertIsNone(keep)

    def test_worker_ring_tail_only_plan_honors_env_and_idle_guards(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        reqs = [SimpleNamespace(full_untruncated_fill_ids=[0] * 50000)]
        batch = SimpleNamespace(
            reqs=reqs,
            prefix_lens=[0],
            extend_lens=[16384],
            forward_mode=SimpleNamespace(is_idle=lambda: False),
        )
        with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True):
            self.assertEqual(worker._ring_tail_only_plan(batch, 1028), (True, None))
        with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(False):
            self.assertEqual(worker._ring_tail_only_plan(batch, 1028), (False, None))

        idle_batch = SimpleNamespace(
            reqs=reqs,
            prefix_lens=[0],
            extend_lens=[16384],
            forward_mode=SimpleNamespace(is_idle=lambda: True),
        )
        with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True):
            self.assertEqual(
                worker._ring_tail_only_plan(idle_batch, 1028), (False, None)
            )

    def _make_hosting_worker(self, *, ring, prefill_runner=None, lilicorr=None):
        from unittest.mock import Mock

        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        pool = ReqToTokenPool(
            size=4, row_width=8, device="cpu", enable_memory_saver=False
        )
        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker._hosts_draft = True
        worker.draft_kv_ring = ring
        worker.corrector = None
        worker.lilicorr = lilicorr
        worker._is_domino = False
        worker.device = torch.device("cpu")
        worker._validate_phase1_sampling_support = Mock()
        worker._join_aux = Mock()
        worker._note_non_decode_step = Mock()
        worker._wait_for_fused_hicache_load = Mock()
        worker._tp_sync = Mock()
        worker._after_target_prefill = DFlashWorkerV2._after_target_prefill.__get__(
            worker, DFlashWorkerV2
        )
        worker._split_target_hidden = lambda h: (h, None)
        worker._append_target_hidden_to_draft_kv_by_loc = Mock()
        worker._make_next_draft_input_prefill = (
            lambda bonus_tokens, seq_lens: SimpleNamespace(
                bonus_tokens=bonus_tokens, seq_lens=seq_lens
            )
        )
        worker._target_worker = Mock()
        worker.model_runner = SimpleNamespace(
            prefill_cuda_graph_runner=prefill_runner,
            prefill_attention_backend_str="flashinfer",
            req_to_token_pool=pool,
        )
        return worker, pool

    def _extend_batch(self, slots, full_lens, prefix_lens, extend_lens):
        return SimpleNamespace(
            reqs=[
                SimpleNamespace(
                    full_untruncated_fill_ids=[0] * full_len,
                    kv=SimpleNamespace(req_pool_idx=slot),
                )
                for slot, full_len in zip(slots, full_lens)
            ],
            prefix_lens=list(prefix_lens),
            extend_lens=list(extend_lens),
            req_pool_indices=torch.tensor(slots, dtype=torch.int64),
            out_cache_loc=torch.arange(sum(extend_lens), dtype=torch.int64),
            seq_lens=torch.tensor(
                [p + e for p, e in zip(prefix_lens, extend_lens)], dtype=torch.int64
            ),
            forward_mode=SimpleNamespace(is_extend=lambda: True, is_idle=lambda: False),
            is_extend_in_batch=True,
        )

    def test_worker_flow_skips_overwritten_chunk_and_matches_full_ring(self):
        from unittest.mock import patch

        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        # 1. Skipped first chunk: early return, records floors, avoids KV append.
        ring_skip = _ring(1)
        worker, pool = self._make_hosting_worker(
            ring=ring_skip, prefill_runner=EagerRunner.__new__(EagerRunner)
        )
        slot = pool.alloc_rows(1)[0]
        batch1 = self._extend_batch([slot], [3000], [0], [1500])
        hidden1 = torch.randn(1500, 4)
        out1 = SimpleNamespace(
            logits_output=SimpleNamespace(hidden_states=hidden1, mm_input_embeds=None),
            next_token_ids=torch.tensor([11]),
            iteration_ids=None,
            new_seq_lens=None,
            next_draft_input=None,
        )
        worker._target_worker.forward_batch_generation.return_value = out1
        with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True):
            res1 = worker.forward_batch_generation(batch1)
        self.assertEqual(
            worker._target_worker.forward_batch_generation.call_args.kwargs[
                "capture_hidden_mode"
            ],
            CaptureHiddenMode.NULL,
        )
        worker._append_target_hidden_to_draft_kv_by_loc.assert_not_called()
        self.assertIsNone(res1.logits_output.hidden_states)
        self.assertEqual(int(ring_skip.min_pos[slot]), 0)
        self.assertEqual(res1.next_draft_input.bonus_tokens.tolist(), [11])

        # 2. Graph-backed runner keeps CaptureHiddenMode.FULL even when skipping draft.
        worker_graph, pool_graph = self._make_hosting_worker(
            ring=_ring(1), prefill_runner=object()
        )
        slot_g = pool_graph.alloc_rows(1)[0]
        batch_g = self._extend_batch([slot_g], [3000], [0], [1500])
        worker_graph._target_worker.forward_batch_generation.return_value = (
            SimpleNamespace(
                logits_output=SimpleNamespace(
                    hidden_states=torch.randn(1500, 4), mm_input_embeds=None
                ),
                next_token_ids=torch.tensor([12]),
                iteration_ids=None,
                new_seq_lens=None,
                next_draft_input=None,
            )
        )
        with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True):
            worker_graph.forward_batch_generation(batch_g)
        self.assertEqual(
            worker_graph._target_worker.forward_batch_generation.call_args.kwargs[
                "capture_hidden_mode"
            ],
            CaptureHiddenMode.FULL,
        )
        worker_graph._append_target_hidden_to_draft_kv_by_loc.assert_not_called()

        # 3. Partial chunk + final chunk + mixed batch: surviving ring values
        # match full materialization after the prompt completes.
        def _run_sequence(tail_only: bool, full_lens, steps):
            ring = _ring(1)
            w, p = self._make_hosting_worker(ring=ring, prefill_runner=None)
            slots = p.alloc_rows(len(full_lens))
            store = torch.full((1 + 4 * ring.rows_per_req, 4), -1.0)
            written_counts = []

            def _capture_append(
                *, target_hidden, cache_loc, swa_cache_loc, positions, **_kwargs
            ):
                written_counts.append(int(target_hidden.shape[0]))
                store[cache_loc] = target_hidden

            w._append_target_hidden_to_draft_kv_by_loc.side_effect = _capture_append
            with (
                envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(tail_only),
                patch(
                    "sglang.srt.speculative.dflash_worker_v2.async_h2d",
                    side_effect=lambda x, dtype, device: torch.tensor(
                        x, dtype=dtype, device=device
                    ),
                ),
            ):
                for req_idxs, prefix_lens, extend_lens, hidden in steps:
                    batch_slots = [slots[i] for i in req_idxs]
                    batch_full = [full_lens[i] for i in req_idxs]
                    batch = self._extend_batch(
                        batch_slots, batch_full, prefix_lens, extend_lens
                    )
                    w._target_worker.forward_batch_generation.return_value = (
                        SimpleNamespace(
                            logits_output=SimpleNamespace(
                                hidden_states=hidden.clone(), mm_input_embeds=None
                            ),
                            next_token_ids=torch.arange(len(req_idxs)),
                            iteration_ids=None,
                            new_seq_lens=None,
                            next_draft_input=None,
                        )
                    )
                    positions = torch.cat(
                        [
                            torch.arange(pr, pr + ex, dtype=torch.int64)
                            for pr, ex in zip(prefix_lens, extend_lens)
                        ]
                    )
                    with patch(
                        "sglang.srt.speculative.dflash_worker_v2.compute_position",
                        return_value=(positions, None),
                    ):
                        w.forward_batch_generation(batch)
            return ring, slots, store, written_counts

        gen = torch.Generator().manual_seed(0)
        full_lens = [3000, 100]
        steps = [
            ([0], [0], [1500], torch.randn(1500, 4, generator=gen)),
            ([0, 1], [1500, 0], [1200, 100], torch.randn(1300, 4, generator=gen)),
            ([0], [2700], [300], torch.randn(300, 4, generator=gen)),
        ]
        ring_on, slots_on, store_on, counts_on = _run_sequence(True, full_lens, steps)
        ring_off, slots_off, store_off, counts_off = _run_sequence(
            False, full_lens, steps
        )
        self.assertTrue(
            torch.equal(ring_on.min_pos[slots_on], ring_off.min_pos[slots_off])
        )
        # First chunk skipped entirely; partial mixed chunk sliced; final kept.
        self.assertEqual(len(counts_on), 2)
        self.assertLess(counts_on[0], 1300)
        self.assertEqual(counts_on[1], 300)
        self.assertEqual(counts_off, [1500, 1300, 300])
        for i, full_len in enumerate(full_lens):
            start = max(0, full_len - ring_on.span)
            pos = torch.arange(start, full_len, dtype=torch.int64)
            locs_on = ring_on.locs(torch.full_like(pos, slots_on[i]), pos)
            locs_off = ring_off.locs(torch.full_like(pos, slots_off[i]), pos)
            self.assertTrue(torch.equal(store_on[locs_on], store_off[locs_off]))

        # 4. Excluded variant (lilicorr) keeps FULL capture and full append.
        ring_lc = _ring(1)
        w_lc, p_lc = self._make_hosting_worker(
            ring=ring_lc, prefill_runner=None, lilicorr=object()
        )
        slot_lc = p_lc.alloc_rows(1)[0]
        batch_lc = self._extend_batch([slot_lc], [3000], [0], [1500])
        hidden_lc = torch.randn(1500, 4)
        w_lc._target_worker.forward_batch_generation.return_value = SimpleNamespace(
            logits_output=SimpleNamespace(
                hidden_states=hidden_lc, mm_input_embeds=None
            ),
            next_token_ids=torch.tensor([1]),
            iteration_ids=None,
            new_seq_lens=None,
            next_draft_input=None,
        )
        with (
            envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True),
            patch(
                "sglang.srt.speculative.dflash_worker_v2.compute_position",
                return_value=(torch.arange(1500, dtype=torch.int64), None),
            ),
            patch(
                "sglang.srt.speculative.dflash_worker_v2.async_h2d",
                side_effect=lambda x, dtype, device: torch.tensor(
                    x, dtype=dtype, device=device
                ),
            ),
        ):
            w_lc.forward_batch_generation(batch_lc)
        self.assertEqual(
            w_lc._target_worker.forward_batch_generation.call_args.kwargs[
                "capture_hidden_mode"
            ],
            CaptureHiddenMode.FULL,
        )
        self.assertEqual(
            w_lc._append_target_hidden_to_draft_kv_by_loc.call_args.kwargs[
                "target_hidden"
            ].shape[0],
            1500,
        )

    def test_earlier_pipeline_stage_guards_capture_and_excludes_lilicorr(self):
        from unittest.mock import Mock, patch

        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        def _make_stage(span, runner):
            worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
            worker._hosts_draft = False
            worker._pp_draft_ring_span = span
            worker._target_worker = Mock()
            worker._target_worker.forward_batch_generation.return_value = (
                SimpleNamespace(new_seq_lens=None)
            )
            worker.model_runner = SimpleNamespace(prefill_cuda_graph_runner=runner)
            return worker

        batch = self._extend_batch([1], [3000], [0], [1500])
        for runner, expected in (
            (None, CaptureHiddenMode.NULL),
            (EagerRunner.__new__(EagerRunner), CaptureHiddenMode.NULL),
            (object(), CaptureHiddenMode.FULL),
        ):
            w = _make_stage(1028, runner)
            with envs.SGLANG_OPT_DFLASH_RING_TAIL_ONLY.override(True):
                w.forward_batch_generation(batch)
            self.assertEqual(
                w._target_worker.forward_batch_generation.call_args.kwargs[
                    "capture_hidden_mode"
                ],
                expected,
            )

        # Excluded variants (LiLiCorrDraftModel, lilicorr_config, domino) leave
        # _pp_draft_ring_span as None so earlier stages keep CaptureHiddenMode.FULL.
        with (
            patch(
                "sglang.srt.speculative.dflash_worker_v2.get_spec",
                return_value=SimpleNamespace(speculative_dflash_draft_kv_ring=True),
            ),
            patch(
                "sglang.srt.speculative.dflash_worker_v2.get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=1),
            ),
            patch(
                "sglang.srt.speculative.dflash_worker_v2.draft_kv_ring_rows_per_req_from_config",
                return_value=1028,
            ),
        ):
            with patch(
                "sglang.srt.speculative.dflash_worker_v2.parse_dflash_draft_config",
                return_value=SimpleNamespace(is_domino=False),
            ):
                self.assertIsNone(
                    DFlashWorkerV2._resolve_pp_draft_ring_span(
                        SimpleNamespace(architectures=["LiLiCorrDraftModel"]),
                        has_corrector=False,
                        after_target_prefill_is_default=True,
                    )
                )
                self.assertIsNone(
                    DFlashWorkerV2._resolve_pp_draft_ring_span(
                        SimpleNamespace(architectures=["DFlashDraftModel"], lilicorr_config={}),
                        has_corrector=False,
                        after_target_prefill_is_default=True,
                    )
                )
                self.assertEqual(
                    DFlashWorkerV2._resolve_pp_draft_ring_span(
                        SimpleNamespace(architectures=["DFlashDraftModel"]),
                        has_corrector=False,
                        after_target_prefill_is_default=True,
                    ),
                    1028,
                )
            with patch(
                "sglang.srt.speculative.dflash_worker_v2.parse_dflash_draft_config",
                return_value=SimpleNamespace(is_domino=True),
            ):
                self.assertIsNone(
                    DFlashWorkerV2._resolve_pp_draft_ring_span(
                        SimpleNamespace(architectures=["DFlashDraftModel"]),
                        has_corrector=False,
                        after_target_prefill_is_default=True,
                    )
                )


if __name__ == "__main__":
    unittest.main()

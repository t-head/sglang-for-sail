"""PPU1.5 numerical regression tests for TileLang multi-query QSA kernels."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace as NS
import unittest

import torch

from sglang.kernels.ops.attention.qsa.tilelang import (
    is_available,
    sparse_qsa_tilelang,
)
from sglang.srt.layers.attention.qsa.qsa_tilelang import (
    SplitWorkspace,
    clear_split_workspaces,
    forward_tilelang_qsa_sparse,
)
from sglang.srt.utils.device import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

# PPU SM89 TileLang QSA kernels do not run in NVIDIA CI.
register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

BF16_TOL = dict(rtol=3e-2, atol=3e-2)
FP8_ELEM_TOL = dict(rtol=3e-2, atol=3e-2)
FP8_BAD_MAX = 0.005
FP8_COS_MIN = 0.999


def _expected_physical_slots_per_query(
    indices: torch.Tensor,
    token_to_batch: torch.Tensor,
    req_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    num_slots: int,
    *,
    seq_lens: torch.Tensor | None = None,
) -> list[list[int]]:
    idx_cpu = indices.cpu().tolist()
    t2b_cpu = token_to_batch.cpu().tolist()
    req_pool_cpu = req_pool.cpu().tolist()
    table_cpu = req_to_token.cpu().tolist()
    seq_lens_cpu = seq_lens.cpu().tolist() if seq_lens is not None else None
    batches = len(req_pool_cpu)
    max_req_num = len(table_cpu)
    max_ctx_len = len(table_cpu[0]) if max_req_num else 0

    out: list[list[int]] = []
    for q_idx, row in enumerate(idx_cpu):
        b = t2b_cpu[q_idx]
        if b < 0 or b >= batches:
            out.append([])
            continue
        req = req_pool_cpu[b]
        if req < 0 or req >= max_req_num:
            out.append([])
            continue
        bound = min(max_ctx_len, seq_lens_cpu[b]) if seq_lens_cpu is not None else max_ctx_len
        slots = []
        for logical in row:
            if 0 <= logical < bound:
                phys = table_cpu[req][logical]
                if 0 <= phys < num_slots:
                    slots.append(phys)
        out.append(slots)
    return out


def _reference_sparse_qsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    token_to_batch: torch.Tensor,
    req_pool: torch.Tensor,
    req_to_token: torch.Tensor,
    sm_scale: float,
    *,
    seq_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 sparse GQA reference preserving duplicate slot multiplicity."""
    num_queries, num_q_heads, head_dim = q.shape
    num_slots, num_kv_heads, _ = k.shape
    q_per_kv = num_q_heads // num_kv_heads

    # When KV is FP8 and Q is BF16, the kernel casts Q to FP8 E4M3FN on load.
    q_eff = (
        q.to(torch.float8_e4m3fn).float()
        if k.dtype == torch.float8_e4m3fn and q.dtype == torch.bfloat16
        else q.float()
    )
    k_f = k.float()
    v_f = v.float()
    per_q_slots = _expected_physical_slots_per_query(
        indices, token_to_batch, req_pool, req_to_token, num_slots, seq_lens=seq_lens
    )

    outputs = torch.zeros(
        (num_queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=q.device
    )
    for q_idx, slots_list in enumerate(per_q_slots):
        if not slots_list:
            continue
        slots = torch.tensor(slots_list, dtype=torch.long, device=q.device)
        k_sel = k_f.index_select(0, slots).repeat_interleave(q_per_kv, dim=1)
        v_sel = v_f.index_select(0, slots).repeat_interleave(q_per_kv, dim=1)
        scores = torch.einsum("hd,shd->hs", q_eff[q_idx], k_sel) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        outputs[q_idx] = torch.einsum("hs,shd->hd", probs, v_sel).to(torch.bfloat16)
    return outputs


def _assert_attention_close(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    is_fp8: bool,
    msg: str = "",
) -> None:
    assert actual.shape == expected.shape, msg
    assert actual.dtype == torch.bfloat16, msg
    assert torch.isfinite(actual).all(), f"non-finite outputs: {msg}"
    if is_fp8:
        diff = (actual.float() - expected.float()).abs()
        limit = FP8_ELEM_TOL["atol"] + FP8_ELEM_TOL["rtol"] * expected.float().abs()
        bad = (diff > limit).float().mean().item()
        x = actual.float().flatten().double()
        y = expected.float().flatten().double()
        if y.norm().item() == 0:
            assert x.norm().item() == 0, msg
        else:
            cos = float((x * y).sum() / (x.norm() * y.norm()))
            assert bad < FP8_BAD_MAX, f"{msg}: fp8 bad fraction {bad:.6f}"
            assert cos >= FP8_COS_MIN, f"{msg}: fp8 cosine {cos:.6f}"
    else:
        torch.testing.assert_close(actual.float(), expected.float(), **BF16_TOL)


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_sail()
    and get_device_sm() == 89
    and is_available(),
    "requires PPU1.5 (ZW-M890P) with TileLang",
)
class TestQSATileLangPPU(CustomTestCase):
    def setUp(self):
        super().setUp()
        clear_split_workspaces()

    def tearDown(self):
        clear_split_workspaces()
        super().tearDown()

    def _verify_prepared_groups(
        self,
        unioned_slots: torch.Tensor,
        unioned_masks: torch.Tensor,
        valid_counts: torch.Tensor,
        expected_per_query: list[list[int]],
        block_q: int,
    ) -> None:
        num_queries = len(expected_per_query)
        num_groups = (num_queries + block_q - 1) // block_q
        self.assertEqual(tuple(valid_counts.shape), (num_groups,))

        slots_cpu = unioned_slots.cpu().tolist()
        masks_cpu = unioned_masks.cpu().tolist()
        counts_cpu = valid_counts.cpu().tolist()

        for g in range(num_groups):
            cnt = counts_cpu[g]
            q_start = g * block_q
            q_end = min(q_start + block_q, num_queries)
            if block_q == 1:
                self.assertEqual(slots_cpu[g][:cnt], expected_per_query[q_start])
                if cnt > 0:
                    valid_set = set(expected_per_query[q_start])
                    for pad_s in slots_cpu[g][cnt:]:
                        self.assertIn(pad_s, valid_set)
                continue

            # Every query's exact slot multiset (including duplicates) must match.
            expected_union_set: set[int] = set()
            for local_q in range(q_end - q_start):
                bit = 1 << local_q
                got_slots = [
                    slots_cpu[g][i]
                    for i in range(cnt)
                    if (masks_cpu[g][i] & bit) != 0
                ]
                exp_slots = expected_per_query[q_start + local_q]
                self.assertEqual(Counter(got_slots), Counter(exp_slots))
                expected_union_set.update(exp_slots)

            # Out-of-group bits must stay clear on valid entries.
            valid_bits_mask = (1 << (q_end - q_start)) - 1
            for i in range(cnt):
                self.assertEqual(masks_cpu[g][i] & ~valid_bits_mask, 0)

            # 8-element cp.async padding tail uses a valid slot in the group's
            # union set (never unused slot 0) and zero mask.
            pad_end = max(((cnt + 7) // 8) * 8, 8)
            for i in range(cnt, pad_end):
                self.assertEqual(masks_cpu[g][i], 0)
                if cnt > 0:
                    self.assertIn(slots_cpu[g][i], expected_union_set)
                else:
                    self.assertEqual(slots_cpu[g][i], 0)

    def test_prepare_indices_single_multi_duplicates_empty_and_side_mask(self):
        from sglang.kernels.ops.attention.qsa.tilelang import prepare_indices
        from sglang.kernels.ops.attention.qsa.tilelang.prepare_kernel import (
            _prepare_indices_kernel,
        )

        device = torch.device("cuda")
        num_slots = 4096
        batches = 3
        max_ctx = 64
        topk = 32
        # Avoid slot 0 in mapped physical slots so padding checks catch any slot-0 fallback.
        req_to_token = torch.arange(
            10, 10 + batches * max_ctx, dtype=torch.int32, device=device
        ).reshape(batches, max_ctx)
        req_pool = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([16, 24, 12], dtype=torch.int32, device=device)

        # 10 queries (partial last group for block_q=4):
        # - q0..q3: overlapping, disjoint, and per-query duplicate slots + holes (-1)
        # - q4..q7: completely empty group (all -1 / out-of-bounds beyond seq_lens)
        # - q8..q9: partial final group with duplicates and seq_lens truncation
        num_queries = 10
        token_to_batch = torch.tensor(
            [0, 0, 1, 2, 0, 1, 2, 0, 1, 1], dtype=torch.int32, device=device
        )
        indices = torch.full((num_queries, topk), -1, dtype=torch.int32, device=device)
        # q0: duplicate slot 2 (x3) and slot 5 (x2), contiguous prefix
        indices[0, :6] = torch.tensor([2, 2, 5, 2, 5, 7], dtype=torch.int32)
        # q1: overlaps q0 on 2, 5, plus hole before 9
        indices[1, :5] = torch.tensor([2, 5, -1, 9, 9], dtype=torch.int32)
        # q2: disjoint batch 1
        indices[2, :4] = torch.tensor([0, 3, 3, 20], dtype=torch.int32)
        # q3: batch 2 (seq_len=12), 15 is out-of-range by seq_lens
        indices[3, :4] = torch.tensor([1, 11, 15, 1], dtype=torch.int32)
        # q4..q7: empty group (indices >= seq_lens or -1)
        indices[4, 0] = 20  # >= seq_lens[0]=16
        # q8, q9: partial group on batch 1
        indices[8, :3] = torch.tensor([4, 4, 8], dtype=torch.int32)
        indices[9, :3] = torch.tensor([4, 8, 10], dtype=torch.int32)

        expected = _expected_physical_slots_per_query(
            indices, token_to_batch, req_pool, req_to_token, num_slots, seq_lens=seq_lens
        )

        # block_q == 1 (covers both contiguous-prefix fast path and hole-compaction slow path)
        slots_1, masks_1, counts_1 = prepare_indices(
            indices, token_to_batch, req_pool, req_to_token, num_slots, 1, seq_lens=seq_lens
        )
        self._verify_prepared_groups(slots_1, masks_1, counts_1, expected, block_q=1)

        # block_q == 4 (packed-mask path via public prepare_indices)
        slots_4, masks_4, counts_4 = prepare_indices(
            indices, token_to_batch, req_pool, req_to_token, num_slots, 4, seq_lens=seq_lens
        )
        self._verify_prepared_groups(slots_4, masks_4, counts_4, expected, block_q=4)

        # block_q == 4 (explicit side-mask path with pack_mask=False)
        groups = (num_queries + 3) // 4
        capacity = ((4 * topk + 31) // 32) * 32
        side_slots = torch.empty((groups, capacity), dtype=torch.int32, device=device)
        side_masks = torch.empty((groups, capacity), dtype=torch.int16, device=device)
        side_counts = torch.empty((groups,), dtype=torch.int32, device=device)
        side_kernel = _prepare_indices_kernel(
            topk, 4, 256, 256, "split", False, has_seq_lens=True
        )
        side_kernel(
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            side_slots,
            side_counts,
            num_slots,
            side_masks,
            side_masks,
            seq_lens,
        )
        self._verify_prepared_groups(
            side_slots, side_masks, side_counts, expected, block_q=4
        )

    def test_duplicate_slot_multiplicity_attention(self):
        """Repeated slots within a query preserve multiplicity (5/3 vs 2 with equal scores)."""
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 4, 24, 2, 256
        topk = 16
        num_slots = 64

        q = torch.zeros(
            (num_queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k = torch.zeros(
            (num_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v = torch.zeros(
            (num_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        # Equal scores (0) across slots 1 and 2, with values 1.0 and 3.0.
        v[1] = 1.0
        v[2] = 3.0
        # Inject NaN in unused slot 0 as well.
        k[0] = float("nan")
        v[0] = float("nan")

        req_to_token = torch.arange(1, 33, dtype=torch.int32, device=device).unsqueeze(0)
        req_pool = torch.zeros((1,), dtype=torch.int32, device=device)
        token_to_batch = torch.zeros((num_queries,), dtype=torch.int32, device=device)
        indices = torch.full((num_queries, topk), -1, dtype=torch.int32, device=device)
        # q0: logical [0, 0, 1] -> physical [1, 1, 2] -> expected (1 + 1 + 3) / 3 = 5/3
        indices[0, :3] = torch.tensor([0, 0, 1], dtype=torch.int32)
        # q1: logical [0, 1] -> physical [1, 2] -> expected (1 + 3) / 2 = 2.0
        indices[1, :2] = torch.tensor([0, 1], dtype=torch.int32)
        # q2: logical [1, 1, 1, 0] -> physical [2, 2, 2, 1] -> expected (3*3 + 1) / 4 = 2.5
        indices[2, :4] = torch.tensor([1, 1, 1, 0], dtype=torch.int32)
        # q3: empty -> expected 0.0

        # queries_per_req=4 forces block_q > 1 (multi-query union path).
        actual = sparse_qsa_tilelang(
            q,
            k,
            v,
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            head_dim**-0.5,
            queries_per_req=4,
        )
        expected = _reference_sparse_qsa(
            q, k, v, indices, token_to_batch, req_pool, req_to_token, head_dim**-0.5
        )
        _assert_attention_close(actual, expected, is_fp8=False, msg="duplicate multiplicity")
        torch.testing.assert_close(
            actual[0].float(),
            torch.full((num_q_heads, head_dim), 5.0 / 3.0, device=device),
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(
            actual[1].float(),
            torch.full((num_q_heads, head_dim), 2.0, device=device),
            rtol=2e-2,
            atol=2e-2,
        )
        torch.testing.assert_close(
            actual[2].float(),
            torch.full((num_q_heads, head_dim), 2.5, device=device),
            rtol=2e-2,
            atol=2e-2,
        )
        self.assertTrue((actual[3] == 0).all())

    def test_tail_nan_slot_zero_isolation(self):
        """NaN/Inf in unused KV slot 0 must never contaminate tail-padded tiles."""
        torch.manual_seed(123)
        device = torch.device("cuda")
        num_q_heads, num_kv_heads, head_dim, topk = 24, 2, 256, 256
        num_slots = 4096
        scale = head_dim**-0.5

        for kv_dtype, q_dtype in (
            (torch.bfloat16, torch.bfloat16),
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.bfloat16),
        ):
            is_fp8 = kv_dtype == torch.float8_e4m3fn
            for name, num_queries, batches, qpr in (
                ("decode_splitk", 2, 2, 1),
                ("verify_multi_q", 12, 3, 4),
            ):
                q = (
                    torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
                ).to(q_dtype)
                k = (
                    torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
                ).to(kv_dtype)
                v = (
                    torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
                ).to(kv_dtype)
                # Contaminate unused slot 0.
                k[0] = float("nan")
                v[0] = float("nan")

                req_to_token = torch.arange(
                    1, 1 + batches * 256, dtype=torch.int32, device=device
                ).reshape(batches, 256)
                req_pool = torch.arange(batches, dtype=torch.int32, device=device)
                token_to_batch = (
                    torch.arange(num_queries, dtype=torch.int32, device=device) * batches
                ) // num_queries
                # Mix empty, tiny, and non-block_n-aligned valid counts.
                indices = torch.full(
                    (num_queries, topk), -1, dtype=torch.int32, device=device
                )
                valid_lens = [0, 1, 7, 77]
                for row in range(num_queries):
                    vc = valid_lens[row % len(valid_lens)]
                    if vc > 0:
                        indices[row, :vc] = torch.arange(
                            vc, dtype=torch.int32, device=device
                        )

                actual = sparse_qsa_tilelang(
                    q,
                    k,
                    v,
                    indices,
                    token_to_batch,
                    req_pool,
                    req_to_token,
                    scale,
                    queries_per_req=qpr,
                )
                expected = _reference_sparse_qsa(
                    q, k, v, indices, token_to_batch, req_pool, req_to_token, scale
                )
                _assert_attention_close(
                    actual,
                    expected,
                    is_fp8=is_fp8,
                    msg=f"nan-slot-0 {name} q={q_dtype} kv={kv_dtype}",
                )

    def test_bf16_and_fp8_attention_parity(self):
        """Numerical parity across BF16, FP8 native Q, and FP8 fused BF16-Q-cast."""
        torch.manual_seed(2026)
        device = torch.device("cuda")
        num_q_heads, num_kv_heads, head_dim, topk = 24, 2, 256, 256
        scale = head_dim**-0.5

        scenarios = [
            # Single-query decode with Split-K (kv_queries = 8 <= 32)
            ("decode_splitk", 4, 4, 1, 128),
            # Multi-query verify with overlapping/disjoint requests & partial group
            ("verify_partial", 14, 4, 4, 192),
            # Prefill above 512 with partial last group (523 % 5 == 3)
            ("prefill_partial", 523, 2, 261, 256),
        ]
        for kv_dtype, q_dtype in (
            (torch.bfloat16, torch.bfloat16),
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.bfloat16),
        ):
            is_fp8 = kv_dtype == torch.float8_e4m3fn
            for name, num_queries, batches, qpr, ctx_len in scenarios:
                num_slots = batches * ctx_len + 64
                q = (
                    torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
                ).to(q_dtype)
                k = (
                    torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
                ).to(kv_dtype)
                v = (
                    torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
                ).to(kv_dtype)
                req_to_token = torch.arange(
                    16, 16 + batches * ctx_len, dtype=torch.int32, device=device
                ).reshape(batches, ctx_len)
                req_pool = torch.arange(batches, dtype=torch.int32, device=device)
                token_to_batch = (
                    torch.arange(num_queries, dtype=torch.int32, device=device) * batches
                ) // num_queries
                seq_lens = torch.tensor(
                    [max(8, ctx_len - 17 * b) for b in range(batches)],
                    dtype=torch.int32,
                    device=device,
                )
                indices = torch.full(
                    (num_queries, topk), -1, dtype=torch.int32, device=device
                )
                for row in range(num_queries):
                    b = int(token_to_batch[row].item())
                    slen = int(seq_lens[b].item())
                    # Leave one row empty to exercise empty-row handling too.
                    if row == num_queries - 1 and name == "verify_partial":
                        continue
                    vc = min(topk, slen)
                    perm = torch.randperm(slen, device=device, dtype=torch.int32)[:vc]
                    indices[row, :vc] = perm

                actual = sparse_qsa_tilelang(
                    q,
                    k,
                    v,
                    indices,
                    token_to_batch,
                    req_pool,
                    req_to_token,
                    scale,
                    queries_per_req=qpr,
                    seq_lens=seq_lens,
                )
                expected = _reference_sparse_qsa(
                    q,
                    k,
                    v,
                    indices,
                    token_to_batch,
                    req_pool,
                    req_to_token,
                    scale,
                    seq_lens=seq_lens,
                )
                _assert_attention_close(
                    actual,
                    expected,
                    is_fp8=is_fp8,
                    msg=f"parity {name} q={q_dtype} kv={kv_dtype}",
                )

    def test_large_head_dim_retiled_decode_parity(self):
        """head_dim=768 BF16/FP8 decode retiles within PPU1.5 256 KiB SMEM and stays accurate."""
        torch.manual_seed(909)
        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim, topk = 2, 12, 1, 768, 128
        num_slots = 512
        scale = head_dim**-0.5

        for kv_dtype in (torch.bfloat16, torch.float8_e4m3fn):
            is_fp8 = kv_dtype == torch.float8_e4m3fn
            q = (
                torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.25
            ).to(torch.bfloat16)
            k = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.25
            ).to(kv_dtype)
            v = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.25
            ).to(kv_dtype)
            req_to_token = torch.arange(
                16, 16 + num_queries * 128, dtype=torch.int32, device=device
            ).reshape(num_queries, 128)
            req_pool = torch.arange(num_queries, dtype=torch.int32, device=device)
            token_to_batch = torch.arange(num_queries, dtype=torch.int32, device=device)
            indices = torch.full(
                (num_queries, topk), -1, dtype=torch.int32, device=device
            )
            for row, vc in enumerate((96, 73)):
                indices[row, :vc] = torch.randperm(
                    vc, dtype=torch.int32, device=device
                )

            actual = sparse_qsa_tilelang(
                q,
                k,
                v,
                indices,
                token_to_batch,
                req_pool,
                req_to_token,
                scale,
                queries_per_req=1,
            )
            expected = _reference_sparse_qsa(
                q, k, v, indices, token_to_batch, req_pool, req_to_token, scale
            )
            _assert_attention_close(
                actual,
                expected,
                is_fp8=is_fp8,
                msg=f"head_dim=768 decode kv={kv_dtype}",
            )

    def test_cuda_graph_replay_with_changed_mappings(self):
        """Captured Split-K graph replays accurately when mappings & seq_lens change."""
        torch.manual_seed(777)
        device = torch.device("cuda")
        num_queries, batches = 4, 4  # kv_queries=8 -> Split-K num_splits=4
        num_q_heads, num_kv_heads, head_dim, topk = 24, 2, 256, 128
        max_ctx = 128
        num_slots = batches * max_ctx * 2 + 64
        scale = head_dim**-0.5

        k = (torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5).to(
            torch.bfloat16
        )
        v = (torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5).to(
            torch.bfloat16
        )
        q_buf = (
            torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
        ).to(torch.bfloat16)
        indices_buf = torch.full(
            (num_queries, topk), -1, dtype=torch.int32, device=device
        )
        for row in range(num_queries):
            indices_buf[row, :64] = torch.arange(64, dtype=torch.int32, device=device)
        token_to_batch = torch.arange(num_queries, dtype=torch.int32, device=device)
        req_pool_buf = torch.arange(batches, dtype=torch.int32, device=device)
        req_to_token_buf = torch.arange(
            16, 16 + batches * max_ctx, dtype=torch.int32, device=device
        ).reshape(batches, max_ctx)
        seq_lens_buf = torch.full((batches,), 64, dtype=torch.int32, device=device)
        layer = NS(scaling=scale)
        graph_ws = SplitWorkspace()

        # Warmup outside capture compiles kernels and pre-allocates graph_ws.
        warm = forward_tilelang_qsa_sparse(
            q_buf,
            k,
            v,
            layer,
            indices_buf,
            token_to_batch,
            req_pool_buf,
            req_to_token_buf,
            queries_per_req=1,
            seq_lens=seq_lens_buf,
            split_workspace=graph_ws,
            tag="decode-graph",
        )
        self.assertIsNotNone(warm)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf = forward_tilelang_qsa_sparse(
                q_buf,
                k,
                v,
                layer,
                indices_buf,
                token_to_batch,
                req_pool_buf,
                req_to_token_buf,
                queries_per_req=1,
                seq_lens=seq_lens_buf,
                split_workspace=graph_ws,
                tag="decode-graph",
            )
        torch.cuda.synchronize()

        # Replay 1: shift physical page table, change seq_lens, and update indices.
        q_buf.copy_(
            (torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5).to(
                torch.bfloat16
            )
        )
        req_to_token_buf.copy_(
            torch.arange(
                16 + batches * max_ctx,
                16 + 2 * batches * max_ctx,
                dtype=torch.int32,
                device=device,
            ).reshape(batches, max_ctx)
        )
        seq_lens_buf.copy_(
            torch.tensor([37, 91, 15, 110], dtype=torch.int32, device=device)
        )
        indices_buf.fill_(-1)
        for row in range(num_queries):
            slen = int(seq_lens_buf[row].item())
            indices_buf[row, :slen] = torch.randperm(
                slen, dtype=torch.int32, device=device
            )
        graph.replay()
        torch.cuda.synchronize()

        ref1 = _reference_sparse_qsa(
            q_buf,
            k,
            v,
            indices_buf,
            token_to_batch,
            req_pool_buf,
            req_to_token_buf,
            scale,
            seq_lens=seq_lens_buf,
        )
        _assert_attention_close(
            out_buf.view(num_queries, num_q_heads, head_dim),
            ref1,
            is_fp8=False,
            msg="graph replay 1",
        )

        # Replay 2: reverse req_pool mapping and verify counters reset cleanly.
        req_pool_buf.copy_(
            torch.tensor([3, 2, 1, 0], dtype=torch.int32, device=device)
        )
        seq_lens_buf.copy_(
            torch.tensor([73, 19, 88, 45], dtype=torch.int32, device=device)
        )
        graph.replay()
        torch.cuda.synchronize()

        ref2 = _reference_sparse_qsa(
            q_buf,
            k,
            v,
            indices_buf,
            token_to_batch,
            req_pool_buf,
            req_to_token_buf,
            scale,
            seq_lens=seq_lens_buf,
        )
        _assert_attention_close(
            out_buf.view(num_queries, num_q_heads, head_dim),
            ref2,
            is_fp8=False,
            msg="graph replay 2",
        )


if __name__ == "__main__":
    unittest.main()

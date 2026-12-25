"""PPU1.5 numerical regression tests for TileLang multi-query QSA kernels."""

from __future__ import annotations

import unittest
from collections import Counter
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.attention.qsa.tilelang import (
    get_optimal_configs,
    get_prepare_configs,
    is_available,
    sparse_qsa_tilelang,
)
from sglang.kernels.ops.attention.qsa.tilelang.common import (
    MAX_TOPK,
    TileLangQSACompileError,
)
from sglang.kernels.ops.attention.qsa.tilelang.heuristics import (
    prepare_uses_mask_scratch,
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
        bound = (
            min(max_ctx_len, seq_lens_cpu[b])
            if seq_lens_cpu is not None
            else max_ctx_len
        )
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

    # Keep BF16 Q unquantized in the FP32 oracle: for FP8 KV + BF16 Q the
    # kernel uses dynamic per-row Q scaling into E4M3FN rather than an unscaled
    # cast.
    q_eff = q.float()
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
                    slots_cpu[g][i] for i in range(cnt) if (masks_cpu[g][i] & bit) != 0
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
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            num_slots,
            seq_lens=seq_lens,
        )

        # block_q == 1 (covers both contiguous-prefix fast path and hole-compaction slow path)
        slots_1, masks_1, counts_1 = prepare_indices(
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            num_slots,
            1,
            seq_lens=seq_lens,
        )
        self._verify_prepared_groups(slots_1, masks_1, counts_1, expected, block_q=1)

        # block_q == 4 (packed-mask path via public prepare_indices)
        slots_4, masks_4, counts_4 = prepare_indices(
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            num_slots,
            4,
            seq_lens=seq_lens,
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

    def test_prepare_indices_large_pool_global_side_mask_scratch(self):
        """BF16 prefill block_q=10, topk=2051 on >2^21-slot pool exercises global mask_scratch."""
        from sglang.kernels.ops.attention.qsa.tilelang import prepare_indices

        torch.manual_seed(2051)
        device = torch.device("cuda")
        block_q = 10
        topk = 2051
        batches = 3
        max_ctx = 2051
        base_phys = (1 << 21) - 3000
        num_slots = base_phys + batches * max_ctx + 16
        self.assertGreater(num_slots, 1 << 21)

        # 23 queries -> group 0 (full, dense/overlapping/duplicates),
        # group 1 (completely empty), group 2 (partial tail of 3 queries).
        num_queries = 23
        threads, buckets = get_prepare_configs(batches, block_q, num_queries)
        pack_mask = num_slots <= (1 << (31 - block_q))
        self.assertFalse(pack_mask)
        self.assertTrue(
            prepare_uses_mask_scratch(topk, block_q, threads, buckets, pack_mask)
        )

        req_to_token = torch.arange(
            base_phys,
            base_phys + batches * max_ctx,
            dtype=torch.int32,
            device=device,
        ).reshape(batches, max_ctx)
        # Include an out-of-range physical slot to verify upper-bound filtering on large pools.
        req_to_token[1, 2050] = num_slots
        req_pool = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
        seq_lens = torch.tensor([2051, 1800, 2051], dtype=torch.int32, device=device)
        token_to_batch = torch.tensor(
            [0, 0, 0, 1, 1, 2, 2, 0, 2, 1] + [0, 1, 2, 0, 1, 2, 0, 1, 2, 0] + [2, 2, 0],
            dtype=torch.int32,
            device=device,
        )

        indices = torch.full((num_queries, topk), -1, dtype=torch.int32, device=device)
        # Group 0: full 2051 valid entries, high-slot overlaps (> 2^21), per-query duplicates, holes.
        indices[0] = torch.arange(topk, dtype=torch.int32, device=device)
        indices[1, :1500] = torch.arange(1500, dtype=torch.int32, device=device)
        indices[1, 1501:1506] = torch.tensor([7, 7, 7, 1499, 1499], dtype=torch.int32)
        indices[2, :512] = torch.randperm(2051, dtype=torch.int32, device=device)[:512]
        indices[3, :1800] = torch.arange(1800, dtype=torch.int32, device=device)
        indices[4, :600] = torch.cat(
            [
                torch.arange(595, dtype=torch.int32, device=device),
                torch.tensor(
                    [10, 10, 1850, 1900, 594], dtype=torch.int32, device=device
                ),
            ]
        )
        # Batch 2 maps to req_pool[2] == 1, where logical 2050 has invalid physical slot == num_slots.
        indices[5] = torch.arange(topk, dtype=torch.int32, device=device)
        indices[6, :1024] = torch.arange(1027, 2051, dtype=torch.int32, device=device)
        indices[6, 1024:1028] = torch.tensor(
            [2048, 2048, 2049, 2050], dtype=torch.int32
        )
        indices[7, :64] = torch.arange(1987, 2051, dtype=torch.int32, device=device)
        indices[8, :5] = torch.tensor([2047, -1, 2048, 2048, 2050], dtype=torch.int32)
        indices[9, :3] = torch.tensor([0, 1799, 1800], dtype=torch.int32)
        # Group 1 (queries 10..19): completely empty (only out-of-range logical index or -1).
        indices[11, 0] = 1900  # >= seq_lens[1]=1800
        # Group 2 (partial group of 3 queries): overlapping high slots + duplicates.
        indices[20, :128] = torch.arange(1923, 2051, dtype=torch.int32, device=device)
        indices[21, :130] = torch.cat(
            [
                torch.arange(1923, 2050, dtype=torch.int32, device=device),
                torch.tensor([2049, 2049, 1923], dtype=torch.int32, device=device),
            ]
        )
        indices[22, :32] = torch.arange(2019, 2051, dtype=torch.int32, device=device)

        expected = _expected_physical_slots_per_query(
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            num_slots,
            seq_lens=seq_lens,
        )
        slots, masks, counts = prepare_indices(
            indices,
            token_to_batch,
            req_pool,
            req_to_token,
            num_slots,
            block_q,
            seq_lens=seq_lens,
        )
        self._verify_prepared_groups(slots, masks, counts, expected, block_q=block_q)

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

        req_to_token = torch.arange(1, 33, dtype=torch.int32, device=device).unsqueeze(
            0
        )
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
        _assert_attention_close(
            actual, expected, is_fp8=False, msg="duplicate multiplicity"
        )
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
                    torch.arange(num_queries, dtype=torch.int32, device=device)
                    * batches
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
                    torch.arange(num_queries, dtype=torch.int32, device=device)
                    * batches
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

    def test_register_resident_shortcut_parity(self):
        """BF16 and FP8 reference parity for the register-resident p_local shortcut (qk_n_warps == 1)."""
        torch.manual_seed(3031)
        device = torch.device("cuda")
        head_dim = 256
        topk = 128
        scale = head_dim**-0.5

        # Shapes selected from supported serving workloads that resolve to qk_n_warps == 1:
        # - BF16 decode: 128 queries, 12 Q / 1 KV heads -> block_q=1, block_n=32, threads=32, stages=2
        # - FP8 prefill: 523 queries, 8 Q / 1 KV heads -> block_q=2, block_n=32, threads=32, stages=1
        cases = [
            (
                "bf16_decode_shortcut",
                128,
                128,
                12,
                1,
                1,
                torch.bfloat16,
                torch.bfloat16,
            ),
            (
                "fp8_prefill_shortcut_fp8q",
                523,
                2,
                8,
                1,
                261,
                torch.float8_e4m3fn,
                torch.float8_e4m3fn,
            ),
            (
                "fp8_prefill_shortcut_bf16q",
                523,
                2,
                8,
                1,
                261,
                torch.bfloat16,
                torch.float8_e4m3fn,
            ),
        ]

        partial_counts = (1, 7, 19, 31, 33, 47, 75, 113, 64, 128)
        for (
            name,
            num_queries,
            batches,
            num_q_heads,
            num_kv_heads,
            qpr,
            q_dtype,
            kv_dtype,
        ) in cases:
            cfg = get_optimal_configs(
                num_q_heads,
                num_kv_heads,
                num_queries,
                kv_dtype,
                queries_per_req=qpr,
                head_dim=head_dim,
            )
            q_per_kv = num_q_heads // num_kv_heads
            qk_m_warps = (cfg.block_q * q_per_kv + 15) // 16
            qk_n_warps = (cfg.threads // 32) // qk_m_warps
            self.assertEqual(
                qk_n_warps,
                1,
                f"{name} expected shortcut path (qk_n_warps == 1), got cfg={cfg}",
            )

            is_fp8 = kv_dtype == torch.float8_e4m3fn
            max_ctx = topk
            num_slots = batches * max_ctx + 64
            q = (
                torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
            ).to(q_dtype)
            k = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            v = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            # Poison unused slot 0 to catch any unmasked tail read on partial KV tiles.
            k[0] = float("nan")
            v[0] = float("nan")

            req_to_token = torch.arange(
                16, 16 + batches * max_ctx, dtype=torch.int32, device=device
            ).reshape(batches, max_ctx)
            req_pool = torch.arange(batches, dtype=torch.int32, device=device)
            token_to_batch = (
                torch.arange(num_queries, dtype=torch.int32, device=device) * batches
            ) // num_queries
            # Mix non-block_n-aligned sequence lengths across batches.
            seq_lens = torch.tensor(
                [max(19, max_ctx - ((13 * b) % 73)) for b in range(batches)],
                dtype=torch.int32,
                device=device,
            )
            indices = torch.full(
                (num_queries, topk), -1, dtype=torch.int32, device=device
            )

            empty_rows: list[int] = []
            if cfg.block_q == 1:
                # Empty rows at start, interior, and end; remaining rows cycle partial/full tiles.
                empty_set = {0, 17, num_queries - 1}
                for row in range(num_queries):
                    b = int(token_to_batch[row].item())
                    slen = int(seq_lens[b].item())
                    if row in empty_set:
                        empty_rows.append(row)
                        # Put an out-of-range logical index on one empty row to test seq_lens filtering.
                        if row == 17 and slen < max_ctx:
                            indices[row, 0] = slen
                        continue
                    vc = min(partial_counts[row % len(partial_counts)], slen)
                    indices[row, :vc] = torch.randperm(
                        slen, dtype=torch.int32, device=device
                    )[:vc]
            else:
                # Multi-query shortcut (block_q=2, num_queries=523):
                # - rows 0, 1: completely empty group
                # - rows 2, 3: empty first query + partial-tile second query
                # - rows 4, 5: partial-tile first query + empty second query
                # - row 522: partial final group with partial KV tile
                empty_set = {0, 1, 2, 5}
                for row in range(num_queries):
                    b = int(token_to_batch[row].item())
                    slen = int(seq_lens[b].item())
                    if row in empty_set:
                        empty_rows.append(row)
                        if row == 2 and slen < max_ctx:
                            indices[row, 0] = slen
                        continue
                    vc = (
                        min(45, slen)
                        if row == num_queries - 1
                        else min(partial_counts[row % len(partial_counts)], slen)
                    )
                    indices[row, :vc] = torch.randperm(
                        slen, dtype=torch.int32, device=device
                    )[:vc]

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
                msg=f"{name} q={q_dtype} kv={kv_dtype} cfg={cfg}",
            )
            self.assertTrue(
                (actual[empty_rows] == 0).all(),
                f"{name}: expected zero output on empty rows {empty_rows}",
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
                indices[row, :vc] = torch.randperm(vc, dtype=torch.int32, device=device)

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
        req_pool_buf.copy_(torch.tensor([3, 2, 1, 0], dtype=torch.int32, device=device))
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

    def test_splitk_ring_buffer_refill_2051_parity_and_graph_replay(self):
        """2051 valid slots exercise Split-K ring-buffer refill (9 BF16 / 5 FP8 blocks/split) and graph replay."""
        torch.manual_seed(20261217)
        device = torch.device("cuda")
        num_queries, batches = 4, 4  # kv_queries=8 -> Split-K num_splits=4, stages=3
        num_q_heads, num_kv_heads, head_dim, topk = 24, 2, 256, 2051
        max_ctx = topk
        num_slots = batches * max_ctx * 2 + 64
        scale = head_dim**-0.5

        for kv_dtype, expected_blocks_per_split in (
            (torch.bfloat16, 9),
            (torch.float8_e4m3fn, 5),
        ):
            cfg = get_optimal_configs(
                num_q_heads,
                num_kv_heads,
                num_queries,
                kv_dtype,
                queries_per_req=1,
                head_dim=head_dim,
            )
            self.assertEqual(cfg.block_q, 1)
            self.assertEqual(cfg.num_splits, 4)
            union_blocks = (topk + cfg.block_n - 1) // cfg.block_n
            blocks_per_split = (union_blocks + cfg.num_splits - 1) // cfg.num_splits
            self.assertEqual(blocks_per_split, expected_blocks_per_split)
            # Confirm steady-state ring refill branch (j + stages + 1 < num_blocks) is taken.
            self.assertGreater(blocks_per_split, cfg.stages + 1)

        token_to_batch = torch.arange(num_queries, dtype=torch.int32, device=device)
        for kv_dtype, q_dtype in (
            (torch.bfloat16, torch.bfloat16),
            (torch.float8_e4m3fn, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.bfloat16),
        ):
            is_fp8 = kv_dtype == torch.float8_e4m3fn
            k = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            v = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            # Keep unused slot 0 poisoned to verify ring refill never reads slot 0.
            k[0] = float("nan")
            v[0] = float("nan")

            q_buf = (
                torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
            ).to(q_dtype)
            req_pool_buf = torch.arange(batches, dtype=torch.int32, device=device)
            req_to_token_buf = torch.arange(
                16, 16 + batches * max_ctx, dtype=torch.int32, device=device
            ).reshape(batches, max_ctx)
            seq_lens_buf = torch.tensor(
                [2051, 2051, 1897, 1403], dtype=torch.int32, device=device
            )
            indices_buf = torch.full(
                (num_queries, topk), -1, dtype=torch.int32, device=device
            )
            for row in range(num_queries):
                slen = int(seq_lens_buf[row].item())
                indices_buf[row, :slen] = torch.randperm(
                    slen, dtype=torch.int32, device=device
                )

            # 1) Direct eager reference parity with 2051 valid entries.
            actual = sparse_qsa_tilelang(
                q_buf,
                k,
                v,
                indices_buf,
                token_to_batch,
                req_pool_buf,
                req_to_token_buf,
                scale,
                queries_per_req=1,
                seq_lens=seq_lens_buf,
            )
            expected = _reference_sparse_qsa(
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
                actual,
                expected,
                is_fp8=is_fp8,
                msg=f"2051 ring-refill parity q={q_dtype} kv={kv_dtype}",
            )

            # 2) Repeated CUDA-graph replay with 2051 valid entries across both KV dtypes.
            layer = NS(scaling=scale)
            graph_ws = SplitWorkspace()
            tag = f"decode-2051-graph-{q_dtype}-{kv_dtype}"
            seq_lens_buf.fill_(2051)
            for row in range(num_queries):
                indices_buf[row] = torch.randperm(
                    2051, dtype=torch.int32, device=device
                )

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
                tag=tag,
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
                    tag=tag,
                )
            torch.cuda.synchronize()

            replay_specs = [
                # Replay 1: full 2051 valid entries on shifted physical pool.
                (
                    torch.arange(
                        16 + batches * max_ctx,
                        16 + 2 * batches * max_ctx,
                        dtype=torch.int32,
                        device=device,
                    ).reshape(batches, max_ctx),
                    [0, 1, 2, 3],
                    [2051, 2051, 2051, 2051],
                ),
                # Replay 2: reversed req_pool and mixed 2051/shorter seq_lens.
                (
                    torch.arange(
                        16 + batches * max_ctx,
                        16 + 2 * batches * max_ctx,
                        dtype=torch.int32,
                        device=device,
                    ).reshape(batches, max_ctx),
                    [3, 2, 1, 0],
                    [2051, 1537, 2051, 901],
                ),
                # Replay 3: back to full 2051 entries on original pool to verify steady-state reuse.
                (
                    torch.arange(
                        16, 16 + batches * max_ctx, dtype=torch.int32, device=device
                    ).reshape(batches, max_ctx),
                    [2, 0, 3, 1],
                    [2051, 2051, 2051, 2051],
                ),
            ]
            for step_idx, (new_table, new_pool, new_lens) in enumerate(
                replay_specs, start=1
            ):
                q_buf.copy_(
                    (
                        torch.randn(num_queries, num_q_heads, head_dim, device=device)
                        * 0.5
                    ).to(q_dtype)
                )
                req_to_token_buf.copy_(new_table)
                req_pool_buf.copy_(
                    torch.tensor(new_pool, dtype=torch.int32, device=device)
                )
                seq_lens_buf.copy_(
                    torch.tensor(new_lens, dtype=torch.int32, device=device)
                )
                indices_buf.fill_(-1)
                for row, slen in enumerate(new_lens):
                    indices_buf[row, :slen] = torch.randperm(
                        slen, dtype=torch.int32, device=device
                    )
                graph.replay()
                torch.cuda.synchronize()

                ref = _reference_sparse_qsa(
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
                    ref,
                    is_fp8=is_fp8,
                    msg=f"2051 graph replay {step_idx} q={q_dtype} kv={kv_dtype}",
                )

    def test_invalid_scale_and_topk_limit_rejected_before_launch(self):
        """Nonpositive/non-finite sm_scale, topk > MAX_TOPK, and oversize prepare SMEM fall back cleanly."""
        from sglang.kernels.ops.attention.qsa.tilelang import prepare_indices

        device = torch.device("cuda")
        num_queries, num_q_heads, num_kv_heads, head_dim = 4, 24, 2, 256
        num_slots = 128
        q = torch.randn(
            (num_queries, num_q_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        k = torch.randn(
            (num_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        v = torch.randn(
            (num_slots, num_kv_heads, head_dim), dtype=torch.bfloat16, device=device
        )
        req_to_token = torch.arange(1, 65, dtype=torch.int32, device=device).unsqueeze(
            0
        )
        req_pool = torch.zeros((1,), dtype=torch.int32, device=device)
        token_to_batch = torch.zeros((num_queries,), dtype=torch.int32, device=device)
        indices_ok = torch.zeros((num_queries, 32), dtype=torch.int32, device=device)

        for bad_scale in (0.0, -0.0625, float("nan"), float("inf")):
            with self.assertRaisesRegex(TileLangQSACompileError, "sm_scale"):
                sparse_qsa_tilelang(
                    q,
                    k,
                    v,
                    indices_ok,
                    token_to_batch,
                    req_pool,
                    req_to_token,
                    bad_scale,
                )
            self.assertIsNone(
                forward_tilelang_qsa_sparse(
                    q,
                    k,
                    v,
                    NS(scaling=bad_scale),
                    indices_ok,
                    token_to_batch,
                    req_pool,
                    req_to_token,
                    tag="bad-scale-ppu",
                )
            )

        indices_8195 = torch.zeros(
            (num_queries, 8195), dtype=torch.int32, device=device
        )
        with self.assertRaisesRegex(TileLangQSACompileError, "MAX_TOPK"):
            sparse_qsa_tilelang(
                q,
                k,
                v,
                indices_8195,
                token_to_batch,
                req_pool,
                req_to_token,
                head_dim**-0.5,
            )
        self.assertIsNone(
            forward_tilelang_qsa_sparse(
                q,
                k,
                v,
                NS(scaling=head_dim**-0.5),
                indices_8195,
                token_to_batch,
                req_pool,
                req_to_token,
                tag="over-topk-ppu",
            )
        )
        with self.assertRaisesRegex(TileLangQSACompileError, str(MAX_TOPK)):
            prepare_indices(
                indices_8195, token_to_batch, req_pool, req_to_token, num_slots, 10
            )

        # Direct prepare_indices call with block_q=16 and topk=MAX_TOPK exceeds 256 KiB SMEM.
        indices_max = torch.zeros(
            (num_queries, MAX_TOPK), dtype=torch.int32, device=device
        )
        with self.assertRaisesRegex(TileLangQSACompileError, "shared memory"):
            prepare_indices(
                indices_max, token_to_batch, req_pool, req_to_token, num_slots, 16
            )

    def test_disjoint_slot_k_nan_inf_isolation(self):
        """NaN/Inf in K rows selected only by another query in a multi-query group must not poison Q0."""
        from sglang.kernels.ops.attention.qsa.tilelang import prepare_indices
        from sglang.kernels.ops.attention.qsa.tilelang.attention_kernel import (
            sparse_qsa_attention,
        )

        torch.manual_seed(20261221)
        device = torch.device("cuda")
        num_q_heads, num_kv_heads, head_dim = 24, 2, 256
        q_per_kv = num_q_heads // num_kv_heads
        scale = head_dim**-0.5

        # Cover both defer_mask=True (verify block_q=2, block_n=64, threads=128, stages=2),
        # defer_mask=False non-shortcut (prefill block_q=5, block_n=192/96, threads=256, stages=2),
        # and shortcut (block_q=2, block_n=64, threads=64, stages=2).
        configs = [
            ("verify_defer", torch.bfloat16, torch.bfloat16, 2, 64, 128, 2),
            ("verify_defer", torch.float8_e4m3fn, torch.bfloat16, 2, 64, 128, 2),
            ("verify_defer", torch.float8_e4m3fn, torch.float8_e4m3fn, 2, 64, 128, 2),
            ("shortcut", torch.bfloat16, torch.bfloat16, 2, 64, 64, 2),
            ("shortcut", torch.float8_e4m3fn, torch.bfloat16, 2, 64, 64, 2),
            ("prefill_fp8", torch.float8_e4m3fn, torch.bfloat16, 5, 192, 256, 2),
            ("prefill_bf16", torch.bfloat16, torch.bfloat16, 5, 96, 256, 2),
        ]
        for label, kv_dtype, q_dtype, block_q, block_n, threads, stages in configs:
            num_queries = block_q
            topk = block_n * 2
            num_slots = topk + 16
            q = (
                torch.randn(num_queries, num_q_heads, head_dim, device=device) * 0.5
            ).to(q_dtype)
            k_clean = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            k_poison = k_clean.clone()
            v = (
                torch.randn(num_slots, num_kv_heads, head_dim, device=device) * 0.5
            ).to(kv_dtype)
            # Poison slots 2 (NaN) and 3 (+Inf for BF16); V stays finite.
            k_poison[2] = float("nan")
            if kv_dtype == torch.bfloat16:
                k_poison[3] = float("inf")

            clean_slots = [0, 1] + list(range(4, topk + 2))
            indices = torch.full(
                (num_queries, topk), -1, dtype=torch.int32, device=device
            )
            # Q0 selects only clean slots; Q1 selects poisoned slots 2 and 3.
            indices[0, :topk] = torch.tensor(
                clean_slots[:topk], dtype=torch.int32, device=device
            )
            indices[1, 0] = 2
            indices[1, 1] = 3
            indices[1, 2:topk] = torch.tensor(
                clean_slots[: topk - 2], dtype=torch.int32, device=device
            )
            for qi in range(2, num_queries):
                indices[qi, :topk] = indices[0, :topk]

            token_to_batch = torch.zeros(num_queries, dtype=torch.int32, device=device)
            req_pool = torch.zeros(1, dtype=torch.int32, device=device)
            req_to_token = torch.arange(
                num_slots, dtype=torch.int32, device=device
            ).unsqueeze(0)

            slots, masks, counts = prepare_indices(
                indices, token_to_batch, req_pool, req_to_token, num_slots, block_q
            )
            num_groups = (num_queries + block_q - 1) // block_q
            group_rows = block_q * q_per_kv
            pmax = torch.empty(
                (num_groups, num_kv_heads, 1, group_rows),
                dtype=torch.float32,
                device=device,
            )
            psum = torch.empty_like(pmax)
            pacc = torch.empty(
                (num_groups, num_kv_heads, 1, group_rows, head_dim),
                dtype=torch.float32,
                device=device,
            )
            counters = torch.zeros(
                (num_groups, num_kv_heads), dtype=torch.int32, device=device
            )
            kern = sparse_qsa_attention(
                num_q_heads,
                num_kv_heads,
                head_dim,
                topk,
                scale,
                q_dtype,
                kv_dtype,
                block_q=block_q,
                stages=stages,
                block_n=block_n,
                threads=threads,
                num_splits=1,
            )
            out_poison = torch.empty(
                (num_queries, num_q_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            out_clean = torch.empty_like(out_poison)
            kern(
                q,
                k_poison,
                v,
                slots,
                masks,
                counts,
                pmax,
                psum,
                pacc,
                counters,
                out_poison,
            )
            kern(
                q,
                k_clean,
                v,
                slots,
                masks,
                counts,
                pmax,
                psum,
                pacc,
                counters,
                out_clean,
            )
            torch.cuda.synchronize()

            self.assertTrue(
                torch.isfinite(out_poison[0]).all(),
                f"{label} kv={kv_dtype} q={q_dtype}: Q0 contaminated by Q1's NaN/Inf K row",
            )
            self.assertEqual(
                (out_poison[0].float() - out_clean[0].float()).abs().max().item(),
                0.0,
                f"{label} kv={kv_dtype} q={q_dtype}: Q0 output differed from clean K",
            )
            ref = _reference_sparse_qsa(
                q[:1],
                k_clean,
                v,
                indices[:1],
                token_to_batch[:1],
                req_pool,
                req_to_token,
                scale,
            )
            _assert_attention_close(
                out_poison[:1],
                ref,
                is_fp8=(kv_dtype == torch.float8_e4m3fn),
                msg=f"disjoint-k-nan {label} kv={kv_dtype} q={q_dtype}",
            )

    def test_fp8_kv_bf16_q_dynamic_quantization(self):
        """BF16 Q with FP8 KV uses per-row dynamic scaling across subnormal, outlier, and zero Q."""
        from sglang.kernels.ops.attention.qsa.tilelang import prepare_indices
        from sglang.kernels.ops.attention.qsa.tilelang.attention_kernel import (
            sparse_qsa_attention,
        )

        device = torch.device("cuda")
        num_q_heads, num_kv_heads, head_dim = 24, 2, 256
        q_per_kv = num_q_heads // num_kv_heads
        topk = 256
        num_slots = topk
        scale = head_dim**-0.5

        k = torch.empty(
            (num_slots, num_kv_heads, head_dim), dtype=torch.float32, device=device
        )
        v = torch.empty(
            (num_slots, num_kv_heads, head_dim), dtype=torch.float32, device=device
        )
        k[: topk // 2] = 32.0
        k[topk // 2 :] = -32.0
        v[: topk // 2] = 1.0
        v[topk // 2 :] = -1.0
        k_fp8 = k.to(torch.float8_e4m3fn)
        v_fp8 = v.to(torch.float8_e4m3fn)

        # Cover all dynamic Q paths: Split-K decode, register shortcut, verify defer_mask, prefill hoist.
        cases = [
            ("decode_splitk", 1, 64, 128, 2, 4),
            ("shortcut_shared", 1, 32, 32, 1, 1),
            ("verify_defer", 2, 64, 128, 2, 1),
            ("prefill_hoist", 5, 192, 256, 2, 1),
        ]
        for label, block_q, block_n, threads, stages, num_splits in cases:
            num_queries = max(block_q, 3)
            q = torch.zeros(
                (num_queries, num_q_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            # Row 0: subnormal in E4M3FN (2^-11 = 4.88e-4 < min E4M3FN subnormal 2^-9)
            # -> unscaled cast underflows Q to 0 giving output 0.0; dynamic scale preserves signal.
            q[0] = 2.0**-11
            # Row 1: large outlier exceeding E4M3FN max (448) -> unscaled cast saturates.
            q[1, :, : head_dim // 2] = 2000.0
            q[1, :, head_dim // 2 :] = -500.0
            # Row 2: exact all-zero Q -> hits 1e-12 scale floor cleanly with 0.0 output.
            q[2] = 0.0

            indices = (
                torch.arange(topk, dtype=torch.int32, device=device)
                .unsqueeze(0)
                .expand(num_queries, topk)
                .contiguous()
            )
            token_to_batch = torch.zeros(num_queries, dtype=torch.int32, device=device)
            req_pool = torch.zeros(1, dtype=torch.int32, device=device)
            req_to_token = torch.arange(
                num_slots, dtype=torch.int32, device=device
            ).unsqueeze(0)

            slots, masks, counts = prepare_indices(
                indices, token_to_batch, req_pool, req_to_token, num_slots, block_q
            )
            num_groups = (num_queries + block_q - 1) // block_q
            group_rows = block_q * q_per_kv
            pmax = torch.empty(
                (num_groups, num_kv_heads, num_splits, group_rows),
                dtype=torch.float32,
                device=device,
            )
            psum = torch.empty_like(pmax)
            pacc = torch.empty(
                (num_groups, num_kv_heads, num_splits, group_rows, head_dim),
                dtype=torch.float32,
                device=device,
            )
            counters = torch.zeros(
                (num_groups, num_kv_heads), dtype=torch.int32, device=device
            )
            out = torch.empty(
                (num_queries, num_q_heads, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            kern = sparse_qsa_attention(
                num_q_heads,
                num_kv_heads,
                head_dim,
                topk,
                scale,
                torch.bfloat16,
                torch.float8_e4m3fn,
                block_q=block_q,
                stages=stages,
                block_n=block_n,
                threads=threads,
                num_splits=num_splits,
            )
            kern(
                q,
                k_fp8,
                v_fp8,
                slots,
                masks,
                counts,
                pmax,
                psum,
                pacc,
                counters,
                out,
            )
            torch.cuda.synchronize()

            ref = _reference_sparse_qsa(
                q, k_fp8, v_fp8, indices, token_to_batch, req_pool, req_to_token, scale
            )
            self.assertTrue(torch.isfinite(out).all(), f"{label}: non-finite output")
            # Subnormal Q = 2^-11 must produce non-zero attention close to exact FP32 ref (~0.245).
            self.assertGreater(
                out[0].float().mean().item(),
                0.15,
                f"{label}: Q=2^-11 underflowed to near-zero",
            )
            torch.testing.assert_close(
                out[0].float(), ref[0].float(), rtol=5e-2, atol=2e-2
            )
            torch.testing.assert_close(
                out[1].float(), ref[1].float(), rtol=5e-2, atol=2e-2
            )
            torch.testing.assert_close(
                out[2].float(), ref[2].float(), rtol=1e-2, atol=1e-2
            )


if __name__ == "__main__":
    unittest.main()

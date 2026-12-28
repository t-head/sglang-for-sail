# SPDX-License-Identifier: Apache-2.0
"""1-GPU PPU Silicon Verification & Microbenchmark Suite for 1M Indexer & Metadata."""

from __future__ import annotations

import argparse
import math
import os
import sys
from contextlib import contextmanager
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

from sglang.test.ci.ci_register import register_ppu_ci

if TYPE_CHECKING:
    import torch

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


@contextmanager
def temp_env(**updates: Optional[str]):
    """Temporarily set/unset environment variables."""
    saved: Dict[str, Optional[str]] = {}
    for k, v in updates.items():
        saved[k] = os.environ.get(k)
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# (c) Pure-Python Gating Logic Tests (CPU-safe, runs everywhere)
# ---------------------------------------------------------------------------
def test_gating_logic() -> None:
    print("=== [Test C] 1M Indexer & Metadata Env & Gating Logic ===")

    import sglang.srt.layers.attention.dsa.dsa_indexer as _di
    import sglang.srt.layers.attention.dsa_backend as _db
    from sglang.kernels.ops.attention.dsa.metadata import (
        _verify_page_grid_opt_enabled,
    )
    from sglang.kernels.ops.attention.dsv4.topk import (
        _ppu_split_topk_bf16_1m_enabled,
    )
    from sglang.srt.layers.communication.k31_ppu_gemm_rs import (
        _parse_reserve_sm_min_m,
        _should_reserve_sms_for_eplb,
    )

    with temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16_1M=None):
        assert _ppu_split_topk_bf16_1m_enabled() is False
    with temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16_1M="1"):
        assert _ppu_split_topk_bf16_1m_enabled() is True
    with temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16_1M="0"):
        assert _ppu_split_topk_bf16_1m_enabled() is False
    print("  [PASS] SGLANG_SAIL_DSA_SPLIT_TOPK_BF16_1M env gating")

    # Verify L2 aliasing arithmetic at 1M (1,048,704)
    aligned_1m_bytes = ((1_048_704 + 511) // 512) * 512 * 2
    assert aligned_1m_bytes == 2_098_176, (
        f"Unexpected 1M aligned stride: {aligned_1m_bytes}"
    )
    assert aligned_1m_bytes % (2 * 1024 * 1024) == 1024

    if _di.is_sail():
        with temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16="1"):
            with temp_env(SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD=None):
                assert _di._ppu_dsa_logits_stride_pad(1_048_704, 2) == 0
            with temp_env(SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD="0"):
                assert _di._ppu_dsa_logits_stride_pad(1_048_704, 2) == 0
            with temp_env(SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD="auto"):
                assert _di._ppu_dsa_logits_stride_pad(135_296, 2) == 0
                assert _di._ppu_dsa_logits_stride_pad(1_048_576, 2) == 16384
                assert _di._ppu_dsa_logits_stride_pad(1_048_704, 2) == 16384
                assert _di._ppu_dsa_logits_stride_pad(1_065_088, 2) == 0
            with temp_env(SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD="32768"):
                assert _di._ppu_dsa_logits_stride_pad(135_296, 2) == 0
                assert _di._ppu_dsa_logits_stride_pad(1_048_704, 2) == 32768
            with temp_env(SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD="1000"):
                assert _di._ppu_dsa_logits_stride_pad(1_048_704, 2) == 1024
        print(
            "  [PASS] SGLANG_SAIL_DSA_LOGITS_STRIDE_PAD env & L2-aliasing stride math"
        )

    with temp_env(SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT=None):
        assert _verify_page_grid_opt_enabled() is False
    with temp_env(SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT="1"):
        assert _verify_page_grid_opt_enabled() is True
    with temp_env(SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT="0"):
        assert _verify_page_grid_opt_enabled() is False
    print("  [PASS] SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT env gating")

    if _db._is_sail:
        with temp_env(SGLANG_SAIL_DSA_SKIP_REDUNDANT_SHARD_REFRESH=None):
            assert _db._skip_redundant_shard_refresh() is False
        with temp_env(SGLANG_SAIL_DSA_SKIP_REDUNDANT_SHARD_REFRESH="1"):
            assert _db._skip_redundant_shard_refresh() is True
        with temp_env(SGLANG_SAIL_DSA_SKIP_REDUNDANT_SHARD_REFRESH="0"):
            assert _db._skip_redundant_shard_refresh() is False
        print("  [PASS] SGLANG_SAIL_DSA_SKIP_REDUNDANT_SHARD_REFRESH env gating")

    with temp_env(SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M=None):
        assert _parse_reserve_sm_min_m(640) == 640
        assert _parse_reserve_sm_min_m() == 960
    with temp_env(SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M="0"):
        assert _parse_reserve_sm_min_m(640) == 0
    with temp_env(SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M="960"):
        assert _parse_reserve_sm_min_m(640) == 960
    with temp_env(SGLANG_SAIL_K31_O_PROJ_RS_RESERVE_SM_MIN_M="bogus"):
        assert _parse_reserve_sm_min_m(640) == 640

    # Non-EPLB: never cap SMs, use full device SM count for all M
    for m in (80, 160, 320, 440, 640, 960, 1280):
        assert _should_reserve_sms_for_eplb(m, eplb_active=False, min_m=640) is False
    # Incremental EPLB active: reserve margin for M>=min_m
    for m in (80, 160, 320, 440, 639):
        assert _should_reserve_sms_for_eplb(m, eplb_active=True, min_m=640) is False
    for m in (640, 960, 1280):
        assert _should_reserve_sms_for_eplb(m, eplb_active=True, min_m=640) is True
    # Override min_m=0: cap all M when EPLB is active
    for m in (80, 160, 320, 640):
        assert _should_reserve_sms_for_eplb(m, eplb_active=True, min_m=0) is True
    print("  [PASS] EPLB SM reservation gating")


# ---------------------------------------------------------------------------
# CUDA Timing Helper
# ---------------------------------------------------------------------------
def _bench_cuda_ms(fn, warmup: int = 10, iters: int = 50) -> float:
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


# ---------------------------------------------------------------------------
# (a) Fused metadata verify.py Bit-Exactness & Latency Benchmark
# ---------------------------------------------------------------------------
def _run_and_bench_verify_page_grid_opt(
    iters: int = 100, run_bench: bool = True
) -> None:
    import torch

    from sglang.kernels.ops.attention.dsa.metadata import (
        fused_dsa_target_verify_metadata,
    )

    print("\n=== [Test A] verify metadata Exactness & Latency Benchmark ===")
    device = torch.device("cuda")
    real_page_size = 64
    next_n = 5
    dsa_index_topk = 2048

    het_lengths = [0, 63, 64, 65, 131008, 131071, 131072, 160000, 1048500]
    bs = len(het_lengths)
    expanded_size = bs * next_n

    for max_seqlen_k in (1_048_585, 1_048_704):
        max_pages = math.ceil(max_seqlen_k / real_page_size)
        num_pool_reqs = bs + 4
        # Distinct, non-trivial physical page mapping for every (req, page)
        req_pool_indices = torch.tensor(
            [bs + 2 - i for i in range(bs)], dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor(het_lengths, dtype=torch.int32, device=device)

        # Build req_to_token: token t in page p gets physical_page(req, p) * 64 + (t % 64)
        # Only populate page-start tokens + tail so allocation is fast and deterministic.
        page_ids_base = (
            torch.arange(max_pages, dtype=torch.int32, device=device)[None, :]
            + (
                torch.arange(num_pool_reqs, dtype=torch.int32, device=device)[:, None]
                * 17
            )
            + 3
        )
        req_to_token = torch.empty(
            (num_pool_reqs, max_seqlen_k), dtype=torch.int32, device=device
        )
        # Fill page starts with exact physical slot (page_id * 64); other offsets with -1
        # so any non-page-aligned read is immediately caught!
        req_to_token.fill_(-1)
        page_starts = torch.arange(0, max_seqlen_k, real_page_size, device=device)
        assert page_starts.numel() == max_pages
        req_to_token[:, page_starts] = page_ids_base * real_page_size

        def _run_mode(opt_flag: str):
            cache_seqlens = torch.full((bs,), -99, dtype=torch.int32, device=device)
            cu_seqlens_k = torch.full((bs + 1,), -99, dtype=torch.int32, device=device)
            seqlens_expanded = torch.full(
                (expanded_size,), -99, dtype=torch.int32, device=device
            )
            dsa_cache_seqlens = torch.full(
                (expanded_size,), -99, dtype=torch.int32, device=device
            )
            dsa_cu_seqlens_k = torch.full(
                (expanded_size + 1,), -99, dtype=torch.int32, device=device
            )
            real_page_table = torch.full(
                (expanded_size, max_pages), -777, dtype=torch.int32, device=device
            )
            paged_mqa_ctx_lens_2d = torch.full(
                (bs, next_n), -99, dtype=torch.int32, device=device
            )
            with temp_env(
                SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT=opt_flag,
                SGLANG_SAIL_DSA_PERSISTENT_METADATA="1",
            ):
                fused_dsa_target_verify_metadata(
                    seq_lens=seq_lens,
                    req_pool_indices=req_pool_indices,
                    req_to_token=req_to_token,
                    cache_seqlens=cache_seqlens,
                    cu_seqlens_k=cu_seqlens_k,
                    page_table_1=None,
                    seqlens_expanded=seqlens_expanded,
                    dsa_cache_seqlens=dsa_cache_seqlens,
                    dsa_cu_seqlens_k=dsa_cu_seqlens_k,
                    real_page_table=real_page_table,
                    bs=bs,
                    max_seqlen_k=max_seqlen_k,
                    dsa_index_topk=dsa_index_topk,
                    physical_page_size=real_page_size,
                    next_n=next_n,
                    paged_mqa_ctx_lens_2d=paged_mqa_ctx_lens_2d,
                )
            torch.cuda.synchronize()
            return {
                "cache_seqlens": cache_seqlens,
                "cu_seqlens_k": cu_seqlens_k,
                "seqlens_expanded": seqlens_expanded,
                "dsa_cache_seqlens": dsa_cache_seqlens,
                "dsa_cu_seqlens_k": dsa_cu_seqlens_k,
                "real_page_table": real_page_table,
                "paged_mqa_ctx_lens_2d": paged_mqa_ctx_lens_2d,
            }

        out_ref = _run_mode("0")
        out_fused = _run_mode("1")

        # 1. Exact fused vs reference equality across EVERY tensor (including untouched sentinels)
        for key in (
            "cache_seqlens",
            "cu_seqlens_k",
            "seqlens_expanded",
            "dsa_cache_seqlens",
            "dsa_cu_seqlens_k",
            "real_page_table",
            "paged_mqa_ctx_lens_2d",
        ):
            assert torch.equal(out_fused[key], out_ref[key]), (
                f"Fused metadata mismatch vs reference on {key} (max_seqlen_k={max_seqlen_k})"
            )

        # 2. Exact PyTorch ground-truth check per request & per draft_pos=0..4
        # Explicitly verify 64-token page-boundary crossing (seq_len=63, 131071, etc.)
        rpt_cpu = out_fused["real_page_table"].cpu()
        exp_cpu = out_fused["seqlens_expanded"].cpu()
        req_idx_cpu = req_pool_indices.cpu()
        ref_pages_cpu = page_ids_base.cpu()
        for r, s_len in enumerate(het_lengths):
            kv_len = s_len + next_n
            live_pages = min(math.ceil(kv_len / real_page_size), max_pages)
            r_idx = int(req_idx_cpu[r].item())
            expected_pages = ref_pages_cpu[r_idx, :live_pages]
            for d in range(next_n):
                row = r * next_n + d
                assert int(exp_cpu[row].item()) == s_len + d + 1
                # All live pages 0..live_pages-1 must match ground truth bit-for-bit
                assert torch.equal(rpt_cpu[row, :live_pages], expected_pages), (
                    f"Page mismatch req={r} s_len={s_len} draft_pos={d} live_pages={live_pages}"
                )
                # Pages past live_pages must remain untouched sentinel (-777)
                if live_pages < max_pages:
                    assert (rpt_cpu[row, live_pages:] == -777).all(), (
                        f"Sentinel clobbered past live_pages={live_pages} on req={r} d={d}"
                    )

        print(
            f"  [PASS] max_seqlen_k={max_seqlen_k}: bit-exact vs baseline & PyTorch ref "
            f"(het_lengths={het_lengths})"
        )

    if not run_bench:
        return

    # Latency benchmark at 1M capacity (max_seqlen_k=1_048_585)
    print(
        "\n  --- metadata.py Latency Benchmark (max_seqlen_k=1,048,585, next_n=5) ---"
    )
    max_seqlen_k = 1_048_585
    max_pages = math.ceil(max_seqlen_k / real_page_size)
    max_bs = 256
    req_to_token = torch.zeros((max_bs, max_seqlen_k), dtype=torch.int32, device=device)
    for kv_live in (131_072, 1_048_500):
        print(f"  kv_len={kv_live}:")
        print(f"    {'bs':>4s} | {'base_us':>8s} | {'opt_us':>8s} | {'speedup':>7s}")
        for bs_b in (16, 32, 64, 128, 256):
            exp_b = bs_b * next_n
            seq_lens_b = torch.full((bs_b,), kv_live, dtype=torch.int32, device=device)
            req_idx_b = torch.arange(bs_b, dtype=torch.int32, device=device)
            cache_s = torch.empty((bs_b,), dtype=torch.int32, device=device)
            cu_k = torch.empty((bs_b + 1,), dtype=torch.int32, device=device)
            seqlens_exp = torch.empty((exp_b,), dtype=torch.int32, device=device)
            dsa_cs = torch.empty((exp_b,), dtype=torch.int32, device=device)
            dsa_cu = torch.empty((exp_b + 1,), dtype=torch.int32, device=device)
            rpt = torch.empty((exp_b, max_pages), dtype=torch.int32, device=device)
            kwargs = dict(
                seq_lens=seq_lens_b,
                req_pool_indices=req_idx_b,
                req_to_token=req_to_token,
                cache_seqlens=cache_s,
                cu_seqlens_k=cu_k,
                page_table_1=None,
                seqlens_expanded=seqlens_exp,
                dsa_cache_seqlens=dsa_cs,
                dsa_cu_seqlens_k=dsa_cu,
                real_page_table=rpt,
                bs=bs_b,
                max_seqlen_k=max_seqlen_k,
                dsa_index_topk=dsa_index_topk,
                physical_page_size=real_page_size,
                next_n=next_n,
                paged_mqa_ctx_lens_2d=None,
            )
            with temp_env(
                SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT="0",
                SGLANG_SAIL_DSA_PERSISTENT_METADATA="1",
            ):
                t25_ms = _bench_cuda_ms(
                    lambda: fused_dsa_target_verify_metadata(**kwargs),
                    warmup=10,
                    iters=iters,
                )
            with temp_env(
                SGLANG_SAIL_DSA_VERIFY_PAGE_GRID_OPT="1",
                SGLANG_SAIL_DSA_PERSISTENT_METADATA="1",
            ):
                t27_ms = _bench_cuda_ms(
                    lambda: fused_dsa_target_verify_metadata(**kwargs),
                    warmup=10,
                    iters=iters,
                )
            speedup = t25_ms / t27_ms if t27_ms > 0 else float("inf")
            print(
                f"    {bs_b:4d} | {t25_ms * 1000:8.1f} | {t27_ms * 1000:8.1f} | {speedup:6.2f}x"
            )


# ---------------------------------------------------------------------------
# (b) Full 1M Indexer Pipeline Exactness & Benchmark
# ---------------------------------------------------------------------------
def _verify_topk_exact(
    logits: torch.Tensor,
    logical_topk: torch.Tensor,
    physical_topk: torch.Tensor,
    block_table: torch.Tensor,
    kv_len: int,
    page_size: int = 64,
    topk: int = 2048,
) -> None:
    """Bit-exact verification of Top-2048 set (tie-safe) and physical index map."""
    import torch

    rows = logits.shape[0]
    assert logical_topk.shape == (rows, topk)
    assert physical_topk.shape == (rows, topk)

    # 1. Physical mapping exactness (100% element-wise match vs PyTorch reference)
    valid = (logical_topk >= 0) & (logical_topk < block_table.shape[1] * page_size)
    safe = torch.where(valid, logical_topk, 0)
    ref_pages = torch.gather(block_table, 1, (safe // page_size).to(torch.int64))
    ref_phys = torch.where(valid, ref_pages * page_size + (safe % page_size), -1).to(
        torch.int32
    )
    assert torch.equal(physical_topk, ref_phys), (
        "map_logical_topk_to_physical mismatch!"
    )

    # 2. Top-2048 exactness against PyTorch ground truth per row
    ref_vals, ref_idx = torch.topk(
        logits[:, :kv_len].float(), k=min(topk, kv_len), dim=-1, sorted=True
    )
    for r in range(rows):
        sel = logical_topk[r]
        assert int(sel.min().item()) >= 0 and int(sel.max().item()) < kv_len, (
            f"Row {r}: selected index out of [0, {kv_len})"
        )
        uniq = torch.unique(sel)
        assert uniq.numel() == topk, (
            f"Row {r}: duplicate indices in topk ({uniq.numel()} unique vs {topk})"
        )
        sel_vals = logits[r, sel.to(torch.int64)].float().sort(descending=True).values
        assert torch.equal(sel_vals, ref_vals[r]), (
            f"Row {r}: Top-2048 sorted score multiset mismatch! "
            f"max_diff={(sel_vals - ref_vals[r]).abs().max().item()}"
        )
        # Strict above-cutoff set membership check
        cutoff = ref_vals[r, -1]
        strictly_above = torch.nonzero(
            logits[r, :kv_len].float() > cutoff, as_tuple=False
        ).squeeze(-1)
        if strictly_above.numel() > 0:
            sel_set = set(sel.cpu().tolist())
            above_set = set(strictly_above.cpu().tolist())
            assert above_set.issubset(sel_set), (
                f"Row {r}: missing {len(above_set - sel_set)} strictly-above-cutoff indices!"
            )


def _run_and_bench_indexer_1m(
    local_rows_list: Sequence[int] = (10, 20, 40, 55),
    kv_len: int = 131_072,
    pads: Sequence[int] = (0, 8192, 16384, 32768, 65536),
    mode: str = "fp4",
    iters: int = 30,
) -> None:
    import deep_gemm
    import torch

    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_paged_v2_bf16
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.sail_topk_map import (
        map_logical_topk_to_physical_triton,
    )

    print(f"\n=== [Test B] 1M Indexer Pipeline (mode={mode}, kv_len={kv_len}) ===")
    device = torch.device("cuda")
    page_size = 64
    topk = 2048
    num_heads = 32
    head_dim = 128
    num_layers = 24
    max_rows = max(local_rows_list)
    live_pages = math.ceil(kv_len / page_size)
    # Allocate enough physical KV pages for live_pages + headroom (unique per page)
    num_kv_pages = live_pages + 64
    torch.manual_seed(2026)

    if mode == "fp4":
        # MXFP4 paged K cache: [page_size*64 packed E2M1 | page_size*4 UE8M0 scales] per page
        kv_flat = torch.empty(
            (num_kv_pages, page_size * 68), dtype=torch.uint8, device=device
        )
        kv_flat[:, : page_size * 64].random_(0, 256)
        kv_flat[:, page_size * 64 :].random_(120, 124)
        kv_cache = kv_flat.view(num_kv_pages, page_size, 1, 68)

        q_packed_all = torch.randint(
            0,
            256,
            (max_rows, 1, num_heads, head_dim // 2),
            dtype=torch.uint8,
            device=device,
        ).view(torch.int8)
        q_sf_bytes = torch.randint(
            120, 124, (max_rows, 1, num_heads, 4), dtype=torch.uint8, device=device
        )
        q_sf_all = q_sf_bytes.view(torch.int32).squeeze(-1).contiguous()
        weights_all = (
            torch.randn((max_rows, num_heads), dtype=torch.bfloat16, device=device)
            * 0.25
            + 0.5
        )
    elif mode == "fp8":
        # FP8 K cache: (num_pages, 64, 1, 132) uint8 -> 128B FP8 + 4B fp32 scale
        kv_fp8_vals = (
            torch.randn(
                (num_kv_pages, page_size, 1, head_dim),
                dtype=torch.bfloat16,
                device=device,
            )
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        kv_scales = torch.full(
            (num_kv_pages, page_size, 1, 1), 0.125, dtype=torch.float32, device=device
        ).view(torch.uint8)
        kv_cache = torch.cat([kv_fp8_vals, kv_scales], dim=-1).contiguous()
        q_fp8_all = torch.randn(
            (max_rows, 1, num_heads, head_dim), dtype=torch.bfloat16, device=device
        ).to(torch.float8_e4m3fn)
        weights_all = (
            torch.randn((max_rows, num_heads), dtype=torch.float32, device=device)
            * 0.25
            + 0.5
        )
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    max_width_total = 1_048_704 + max(pads)
    max_pages_total = math.ceil(max_width_total / page_size)
    # Build physical page table: valid pages 0..live_pages-1 map to distinct pages
    base_perm = torch.randperm(num_kv_pages, dtype=torch.int32, device=device)[
        :live_pages
    ]
    block_table_full = torch.zeros(
        (max_rows, max_pages_total), dtype=torch.int32, device=device
    )
    for r in range(max_rows):
        shift = (r * 13) % live_pages
        block_table_full[r, :live_pages] = torch.roll(base_perm, shifts=shift)

    # First probe whether deep_gemm accepts mqa_max_seq_len > block_table.shape[1] * 64
    unpadded_bt_supported = True
    try:
        bt_1m = block_table_full[:10, : (1_048_704 // page_size)].contiguous()
        ctx_probe = torch.full((10, 1), kv_len, dtype=torch.int32, device=device)
        if mode == "fp4":
            idx_probe = torch.arange(10, dtype=torch.int32, device=device)
            sm_probe = deep_gemm.get_paged_mqa_logits_metadata(
                ctx_probe,
                page_size,
                deep_gemm.get_num_sms(),
                indices=idx_probe,
                metadata_extra=(1, num_heads, head_dim, torch.int8),
            )
            _ = deep_gemm.fp8_fp4_paged_mqa_logits(
                (q_packed_all[:10], q_sf_all[:10]),
                kv_cache,
                weights_all[:10],
                ctx_probe,
                bt_1m,
                sm_probe,
                1_048_704 + 16384,
                indices=idx_probe,
            )
        else:
            sm_probe = deep_gemm.get_paged_mqa_logits_metadata(
                ctx_probe,
                page_size,
                deep_gemm.get_num_sms(),
                metadata_extra=(1, num_heads, head_dim, torch.float8_e4m3fn),
            )
            _ = deep_gemm.fp8_paged_mqa_logits(
                q_fp8_all[:10],
                kv_cache,
                weights_all[:10],
                ctx_probe,
                bt_1m,
                sm_probe,
                1_048_704 + 16384,
                clean_logits=False,
                logits_dtype=torch.bfloat16,
            )
        torch.cuda.synchronize()
        print(
            "  [PROBE] deep_gemm accepts mqa_max_seq_len > block_table.shape[1]*64: YES"
        )
    except Exception as e:
        unpadded_bt_supported = False
        print(
            "  [PROBE] deep_gemm rejected mqa_max_seq_len > block_table.shape[1]*64 "
            f"({type(e).__name__}: {e}); benchmarking with padded block_table view!"
        )

    # Ensure SGLANG_SAIL_DSA_SPLIT_TOPK_BF16 is active cleanly via context manager
    with temp_env(SGLANG_SAIL_DSA_SPLIT_TOPK_BF16="1"):
        assert bool(envs.SGLANG_SAIL_DSA_SPLIT_TOPK_BF16.get())

        # Configurations: (label, base_width, pad, enable_split_1m)
        configs: List[Tuple[str, int, int, bool]] = [
            ("128K ref (w=135296)", 135_296, 0, False),
            ("1M base (split1m=0, pad=0)", 1_048_704, 0, False),
            ("1M + split1m (pad=0)", 1_048_704, 0, True),
        ]
        for p in pads:
            if p == 0:
                continue
            configs.append((f"1M + split1m (pad={p})", 1_048_704, p, True))

        for local_rows in local_rows_list:
            print(f"\n  --- local_rows={local_rows} (kv_len={kv_len}, 24 layers) ---")
            print(
                f"  {'config':<28s} | {'stride':>8s} | {'mqa_ms':>7s} | {'topk_ms':>7s} | "
                f"{'map_ms':>6s} | {'tot_1L':>7s} | {'tot_24L':>8s} | {'exact':>5s}"
            )
            lengths_1d = torch.full(
                (local_rows,), kv_len, dtype=torch.int32, device=device
            )
            ctx_2d = lengths_1d.view(local_rows, 1)
            if mode == "fp4":
                fp4_idx = torch.arange(local_rows, dtype=torch.int32, device=device)
                schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
                    ctx_2d,
                    page_size,
                    deep_gemm.get_num_sms(),
                    indices=fp4_idx,
                    metadata_extra=(1, num_heads, head_dim, torch.int8),
                )
                q_in = (
                    q_packed_all[:local_rows].contiguous(),
                    q_sf_all[:local_rows].contiguous(),
                )
                w_in = weights_all[:local_rows].contiguous()
            else:
                fp4_idx = None
                schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
                    ctx_2d,
                    page_size,
                    deep_gemm.get_num_sms(),
                    metadata_extra=(1, num_heads, head_dim, torch.float8_e4m3fn),
                )
                q_in = q_fp8_all[:local_rows].contiguous()
                w_in = weights_all[:local_rows].contiguous()

            ref_logits_valid: Optional[torch.Tensor] = None

            for label, base_w, pad, enable_split_1m in configs:
                mqa_w = base_w + pad
                bt_pages = (
                    math.ceil(base_w / page_size)
                    if unpadded_bt_supported
                    else math.ceil(mqa_w / page_size)
                )
                bt = block_table_full[:local_rows, :bt_pages].contiguous()
                out_logical = torch.empty(
                    (local_rows, topk), dtype=torch.int32, device=device
                )

                def _run_mqa():
                    if mode == "fp4":
                        lg = deep_gemm.fp8_fp4_paged_mqa_logits(
                            q_in,
                            kv_cache,
                            w_in,
                            ctx_2d,
                            bt,
                            schedule_meta,
                            mqa_w,
                            indices=fp4_idx,
                        )
                    else:
                        lg = deep_gemm.fp8_paged_mqa_logits(
                            q_in,
                            kv_cache,
                            w_in,
                            ctx_2d,
                            bt,
                            schedule_meta,
                            mqa_w,
                            clean_logits=False,
                            logits_dtype=torch.bfloat16,
                        )
                    if lg.shape[1] > base_w:
                        lg = lg[:, :base_w]
                    return lg

                with temp_env(
                    SGLANG_SAIL_DSA_SPLIT_TOPK_BF16_1M="1" if enable_split_1m else "0"
                ):
                    logits = _run_mqa()
                    topk_transform_paged_v2_bf16(
                        logits, lengths_1d, None, out_logical, page_size
                    )
                    phys = map_logical_topk_to_physical_triton(
                        out_logical, bt[:, : math.ceil(base_w / page_size)], page_size
                    )
                    torch.cuda.synchronize()

                    # Exactness checks
                    if ref_logits_valid is None:
                        ref_logits_valid = logits[:, :kv_len].clone()
                    else:
                        assert torch.equal(logits[:, :kv_len], ref_logits_valid), (
                            f"Logits differ from 128K ref for {label}!"
                        )
                    _verify_topk_exact(
                        logits,
                        out_logical,
                        phys,
                        bt[:, : math.ceil(base_w / page_size)],
                        kv_len=kv_len,
                        page_size=page_size,
                        topk=topk,
                    )

                    # Timing (individual stages + full 24-layer projection)
                    mqa_ms = _bench_cuda_ms(_run_mqa, warmup=5, iters=iters)
                    topk_ms = _bench_cuda_ms(
                        lambda: topk_transform_paged_v2_bf16(
                            logits, lengths_1d, None, out_logical, page_size
                        ),
                        warmup=5,
                        iters=iters,
                    )
                    bt_map = bt[:, : math.ceil(base_w / page_size)]
                    map_ms = _bench_cuda_ms(
                        lambda: map_logical_topk_to_physical_triton(
                            out_logical, bt_map, page_size
                        ),
                        warmup=5,
                        iters=iters,
                    )
                    tot_1l = mqa_ms + topk_ms + map_ms
                    tot_24l = tot_1l * num_layers
                    print(
                        f"  {label:<28s} | {logits.stride(0):8d} | {mqa_ms:7.3f} | "
                        f"{topk_ms:7.3f} | {map_ms:6.3f} | {tot_1l:7.3f} | "
                        f"{tot_24l:7.2f}ms |  PASS"
                    )


# ---------------------------------------------------------------------------
# (c-GPU) Optional full-SM vs capped-SM o_proj GEMM Delta Probe (Single GPU)
# ---------------------------------------------------------------------------
def bench_o_proj_sm_cap_delta(iters: int = 50) -> None:
    import deep_gemm
    import torch

    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
        configure_deep_gemm_num_sms,
    )

    print(
        "\n=== [Test C-GPU] o_proj (N=7168, K=1536) full-SM vs capped-SM Probe (92 layers) ==="
    )
    device = torch.device("cuda")
    phys_sms = torch.cuda.get_device_properties(device).multi_processor_count
    cap_sms = max(1, phys_sms - 2)
    gemm_fn = getattr(deep_gemm, "fp8_gemm_nt", None)
    if gemm_fn is None:
        print("  [skip] deep_gemm.fp8_gemm_nt not available on single-GPU probe")
        return

    n, k = 7168, 1536
    w = torch.randn((n, k), dtype=torch.bfloat16, device=device).to(torch.float8_e4m3fn)
    # Match k31_ppu_gemm_rs per-channel/per-token scale shape first; fall back to block-128.
    scale_configs = [
        ("per-token/channel", (n, 1), lambda m: (m, 1)),
        ("block-128", (n // 128, k // 128), lambda m: (m, k // 128)),
    ]
    chosen_scale = None
    for name, w_s_shape, x_s_fn in scale_configs:
        try:
            x_t = torch.randn((80, k), dtype=torch.bfloat16, device=device).to(
                torch.float8_e4m3fn
            )
            out_t = torch.empty((80, n), dtype=torch.bfloat16, device=device)
            gemm_fn(
                (x_t, torch.full(x_s_fn(80), 0.1, dtype=torch.float32, device=device)),
                (w, torch.full(w_s_shape, 0.1, dtype=torch.float32, device=device)),
                out_t,
            )
            torch.cuda.synchronize()
            chosen_scale = (name, w_s_shape, x_s_fn)
            break
        except Exception:
            continue
    if chosen_scale is None:
        print(
            "  [skip] deep_gemm.fp8_gemm_nt signature incompatible on single-GPU probe"
        )
        return

    scale_name, w_s_shape, x_s_fn = chosen_scale
    w_s = torch.full(w_s_shape, 0.1, dtype=torch.float32, device=device)
    print(f"  phys_sms={phys_sms}, cap_sms={cap_sms}, scale_layout={scale_name}")
    print(
        f"  {'M':>5s} | {'full_us':>8s} | {'cap_us':>8s} | "
        f"{'delta_92L_ms':>12s} | {'27E_mode(EPLB)':>15s}"
    )
    for m in (80, 160, 320, 640, 960, 1280):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=device).to(
            torch.float8_e4m3fn
        )
        x_s = torch.full(x_s_fn(m), 0.1, dtype=torch.float32, device=device)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=device)
        try:
            with configure_deep_gemm_num_sms(phys_sms):
                t_full = _bench_cuda_ms(
                    lambda: gemm_fn((x, x_s), (w, w_s), out), warmup=10, iters=iters
                )
            with configure_deep_gemm_num_sms(cap_sms):
                t_cap = _bench_cuda_ms(
                    lambda: gemm_fn((x, x_s), (w, w_s), out), warmup=10, iters=iters
                )
            delta_92l = (t_cap - t_full) * 92.0
            policy = f"{cap_sms} SMs (cap)" if m >= 640 else f"{phys_sms} SMs (full)"
            print(
                f"  {m:5d} | {t_full * 1000:8.1f} | {t_cap * 1000:8.1f} | "
                f"{delta_92l:+11.3f}ms | {policy:>15s}"
            )
        except Exception as e:
            print(f"  {m:5d} | [skip single-GPU gemm probe: {type(e).__name__}: {e}]")
            break


def _has_sm89_sail() -> bool:
    import torch

    from sglang.srt.utils import get_device_sm
    from sglang.srt.utils.device import is_sail

    return bool(torch.cuda.is_available() and is_sail() and get_device_sm() >= 89)


def test_verify_page_grid_opt() -> None:
    if not _has_sm89_sail():
        import pytest

        pytest.skip("SM89+ SAIL PPU required")
    _run_and_bench_verify_page_grid_opt(iters=5, run_bench=False)


def test_indexer_1m_split_topk() -> None:
    if not _has_sm89_sail():
        import pytest

        pytest.skip("SM89+ SAIL PPU required")
    _run_and_bench_indexer_1m(
        local_rows_list=(10,),
        kv_len=131_072,
        pads=(0, 16384),
        mode="fp4",
        iters=3,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="1M Indexer & Metadata Test Suite")
    parser.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run only CPU-safe env & gating logic tests",
    )
    parser.add_argument(
        "--mode",
        choices=("fp4", "fp8", "both"),
        default="fp4",
        help="Indexer quantization mode to benchmark (default: fp4)",
    )
    parser.add_argument("--kv-len", type=int, default=131_072)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--skip-indexer", action="store_true")
    parser.add_argument("--skip-gemm", action="store_true")
    args, _ = parser.parse_known_args()

    test_gating_logic()
    if args.cpu_only:
        print("\nAll CPU-only gating tests PASSED.")
        return

    if not _has_sm89_sail():
        print(
            "\nNo SM89+ SAIL PPU visible; skipping silicon tests (use --cpu-only on CPU)."
        )
        return

    if not args.skip_verify:
        _run_and_bench_verify_page_grid_opt(iters=max(args.iters, 50))
    if not args.skip_indexer:
        modes = ("fp4", "fp8") if args.mode == "both" else (args.mode,)
        for m in modes:
            _run_and_bench_indexer_1m(kv_len=args.kv_len, mode=m, iters=args.iters)
    if not args.skip_gemm:
        bench_o_proj_sm_cap_delta(iters=max(args.iters, 50))

    print("\nALL 1M INDEXER SILICON EXACTNESS & BENCHMARK CHECKS PASSED.")


if __name__ == "__main__":
    if any(
        a.startswith(("--cpu-only", "--mode", "--kv-len", "--iters", "--skip-"))
        for a in sys.argv[1:]
    ):
        main()
    else:
        import pytest

        sys.exit(pytest.main([__file__]))

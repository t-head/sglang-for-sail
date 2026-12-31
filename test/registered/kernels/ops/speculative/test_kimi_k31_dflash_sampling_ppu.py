# SPDX-License-Identifier: Apache-2.0
"""PPU DFlash selector tests. Use torchrun with 8 ranks for distributed parity."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest import mock

import torch
import torch.distributed as dist

from sglang.kernels.ops.speculative import ppu_dflash_sampling
from sglang.kernels.ops.speculative.ppu_dflash_sampling import (
    Tier2NoSyncWorkspace,
    tp_certified_topk_selector_accept_nosync,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.kimi_k3 import SailDFlashVerify
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")

TOP_K_ALL = 1 << 30


# ---------------------------------------------------------------------------
# Distributed Helpers (works for plain python, torchrun nproc=1, or nproc=8)
# ---------------------------------------------------------------------------
def init_dist() -> Tuple[int, int, Optional[dist.ProcessGroup], torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        if world_size > 1 and not dist.is_initialized():
            dist.init_process_group(backend="nccl", device_id=device)
        group = dist.group.WORLD if world_size > 1 else None
        return rank, world_size, group, device
    torch.cuda.set_device(0)
    return 0, 1, None, torch.device("cuda:0")


def rank0_print(rank: int, msg: str) -> None:
    if rank == 0:
        print(msg, flush=True)


def shard_logits(
    full_logits: torch.Tensor, rank: int, world_size: int
) -> Tuple[torch.Tensor, int, int]:
    """Contiguous vocab-parallel shard matching VocabParallelEmbedding / ParallelLMHead."""
    vocab_size = int(full_logits.shape[-1])
    shard_width = (vocab_size + world_size - 1) // world_size
    vocab_start = rank * shard_width
    valid_columns = max(0, min(shard_width, vocab_size - vocab_start))
    if valid_columns == shard_width:
        local = full_logits[:, vocab_start : vocab_start + shard_width].contiguous()
    else:
        local = torch.full(
            (full_logits.shape[0], shard_width),
            float("-inf"),
            dtype=full_logits.dtype,
            device=full_logits.device,
        )
        if valid_columns > 0:
            local[:, :valid_columns].copy_(
                full_logits[:, vocab_start : vocab_start + valid_columns]
            )
    return local, vocab_start, valid_columns


def assert_bitwise_equal_across_ranks(
    tensors: Tuple[Optional[torch.Tensor], ...],
    group: Optional[dist.ProcessGroup],
    world_size: int,
    label: str,
) -> None:
    if world_size <= 1 or group is None:
        return
    for idx, t in enumerate(tensors):
        if t is None:
            continue
        t_contig = t.contiguous()
        gathered = [torch.empty_like(t_contig) for _ in range(world_size)]
        dist.all_gather(gathered, t_contig, group=group)
        for r in range(1, world_size):
            assert torch.equal(gathered[0], gathered[r]), (
                f"[{label}] Rank divergence on output[{idx}] between rank 0 and rank {r}!"
            )


# ---------------------------------------------------------------------------
# Exact FP64 Reference Implementation (matches FlashInfer threshold top-p &
# Sparse-q speculative verification + commit formatting)
# ---------------------------------------------------------------------------
def reference_top_p_renorm_exact_16bit(
    raw_logits_16: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
) -> torch.Tensor:
    """Exact threshold-based target_probs [B, block_size, V] matching BF16/FP16
    logit equality ties, NaN masking, greedy T<=0/top_k==1/top_p<=0, and top_k<=64."""
    bs, block_size, vocab = raw_logits_16.shape
    device = raw_logits_16.device
    out = torch.zeros((bs, block_size, vocab), dtype=torch.float32, device=device)

    for b in range(bs):
        t_b = float(temperatures[b].item())
        p_b = float(top_ps[b].item())
        k_b = int(top_ks[b].item())
        for s in range(block_size):
            row_f32 = raw_logits_16[b, s].float()
            nan_mask = torch.isnan(row_f32)
            # Canonicalize -0.0 -> +0.0 and NaN -> -inf.
            row_clean = torch.where(
                nan_mask, torch.full_like(row_f32, float("-inf")), row_f32
            )
            row_clean = torch.where(
                row_clean == 0.0, torch.zeros_like(row_clean), row_clean
            )
            valid_mask = (~nan_mask) & (row_clean > float("-inf"))

            if t_b <= 0.0 or k_b == 1 or p_b <= 0.0:
                if bool(valid_mask.any().item()):
                    arg = int(torch.argmax(row_clean).item())
                else:
                    arg = 0
                out[b, s, arg] = 1.0
                continue

            if not bool(valid_mask.any().item()):
                if 1 < k_b <= 64:
                    out[b, s, 0] = 1.0
                continue

            scaled = row_clean / t_b
            if 1 < k_b <= 64:
                k_eff = min(k_b, vocab)
                top_vals, top_ids = torch.topk(scaled, k=k_eff, dim=-1)
                valid_k = top_vals > float("-inf")
                if not bool(valid_k.any().item()):
                    out[b, s, 0] = 1.0
                    continue
                m = float(top_vals[valid_k].max().item())
                exps = torch.where(
                    valid_k,
                    torch.exp(top_vals.double() - m),
                    torch.zeros_like(top_vals, dtype=torch.float64),
                )
                pk = exps / exps.sum()
                if p_b < 1.0:
                    cum = torch.cumsum(pk, dim=0)
                    hits = torch.nonzero(cum >= p_b, as_tuple=False)
                    cut = int(hits[0].item()) if hits.numel() > 0 else (k_eff - 1)
                    thresh = top_vals[cut]
                    keep = valid_k & (top_vals >= thresh)
                    kept = torch.where(keep, pk, torch.zeros_like(pk))
                    pk = kept / kept.sum()
                out[b, s].scatter_(0, top_ids, pk.float())
                continue

            # Full-vocab top_p (or top_p >= 1.0 full softmax).
            m = float(scaled[valid_mask].max().item())
            exps = torch.where(
                valid_mask,
                torch.exp(scaled.double() - m),
                torch.zeros_like(scaled, dtype=torch.float64),
            )
            z = float(exps.sum().item())
            if z <= 0.0:
                continue
            probs = exps / z
            if p_b >= 1.0:
                out[b, s] = probs.float()
                continue

            sorted_val, sorted_idx = torch.sort(row_clean, descending=True)
            sorted_p = probs[sorted_idx]
            cum = torch.cumsum(sorted_p, dim=0)
            hits = torch.nonzero(cum >= p_b, as_tuple=False)
            if hits.numel() > 0:
                cut_idx = int(hits[0].item())
                thresh_val = sorted_val[cut_idx]
                keep = valid_mask & (row_clean >= thresh_val)
            else:
                keep = valid_mask & (probs > 0.0)
            kept = torch.where(keep, probs, torch.zeros_like(probs))
            denom = float(kept.sum().item())
            if denom > 0.0:
                out[b, s] = (kept / denom).float()
    return out


def reference_spec_commit(
    *,
    candidates: torch.Tensor,
    target_probs: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_final: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 reference matching Sparse-q spec sample + dflash_worker_v2._commit_accept."""
    bs, block_size = candidates.shape
    gamma = block_size - 1
    vocab = int(target_probs.shape[-1])
    device = candidates.device

    valid_id = (candidate_ids >= 0) & (candidate_ids < vocab)
    valid_q = torch.isfinite(q_rows) & (q_rows >= 0.0) & (q_rows <= 1.0)
    bad_q = ~valid_q
    safe_ids = candidate_ids.clamp(0, vocab - 1)
    safe_q = torch.where(
        valid_id & valid_q, q_rows.float(), torch.zeros_like(q_rows.float())
    )

    draft_probs = torch.zeros((bs, gamma, vocab), dtype=torch.float32, device=device)
    draft_probs.scatter_add_(-1, safe_ids, safe_q)

    accept_len = torch.zeros((bs,), dtype=torch.int32, device=device)
    bonus = torch.zeros((bs,), dtype=torch.int64, device=device)

    for b in range(bs):
        n_acc = 0
        for step in range(1, block_size):
            s = step - 1
            tok = int(candidates[b, step].item())
            match_mask = candidate_ids[b, s] == tok
            has_bad = bool((match_mask & bad_q[b, s]).any().item())
            q_val = float(draft_probs[b, s, tok].item()) if 0 <= tok < vocab else 0.0
            p_val = float(target_probs[b, s, tok].item()) if 0 <= tok < vocab else 0.0
            u = float(uniform_samples[b, s].item())
            if (not has_bad) and (0.0 < q_val <= 1.0) and (u * q_val < p_val):
                n_acc += 1
            else:
                break
        accept_len[b] = n_acc

        p_row = target_probs[b, n_acc].to(torch.float64)
        if n_acc < gamma:
            q_row = draft_probs[b, n_acc].to(torch.float64)
            res = torch.clamp(p_row - q_row, min=0.0)
        else:
            res = p_row
        norm_sum = float(res.sum().item())
        u_fin = float(uniform_final[b].item())
        if norm_sum <= 1e-12:
            res = p_row
            norm_sum = float(res.sum().item())
        if norm_sum <= 0.0:
            bonus[b] = 0
            continue
        cdf = torch.cumsum(res, dim=0)
        hits = torch.nonzero(cdf > u_fin * norm_sum, as_tuple=False)
        if hits.numel() > 0:
            bonus[b] = int(hits[0].item())
        else:
            nz = torch.nonzero(res > 0.0, as_tuple=False)
            bonus[b] = int(nz[-1].item()) if nz.numel() > 0 else 0

    commit_lens = accept_len + 1
    out_tokens = torch.empty((bs, block_size), dtype=torch.int64, device=device)
    out_tokens[:, :-1].copy_(candidates[:, 1:])
    out_tokens[:, -1].fill_(0)
    out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus[:, None])
    new_seq_lens = prefix_lens.to(torch.int64) + commit_lens.to(torch.int64)
    return accept_len, commit_lens, bonus, out_tokens, new_seq_lens


def make_peaked_logits(
    num_rows: int,
    vocab: int,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    logits = (
        torch.randn((num_rows, vocab), generator=g, device=device, dtype=torch.float32)
        * 1.2
        - 3.0
    )
    hot_k = min(24, vocab)
    hot_ids = torch.randint(0, vocab, (num_rows, hot_k), generator=g, device=device)
    decay = torch.linspace(9.5, 3.8, hot_k, device=device).unsqueeze(0)
    jitter = torch.randn((num_rows, hot_k), generator=g, device=device) * 0.35
    logits.scatter_(1, hot_ids, decay + jitter)
    return logits.to(dtype)


def make_proposals(
    target_probs: torch.Tensor, k_q: int, seed: int
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, block_size, vocab = target_probs.shape
    gamma = block_size - 1
    device = target_probs.device
    g = torch.Generator(device=device).manual_seed(seed)
    k_eff = min(k_q, vocab)
    noisy = target_probs[:, :gamma, :] + torch.rand(
        (bs, gamma, vocab), generator=g, device=device
    ) * (0.25 / max(vocab, 1))
    top_vals, cand_ids = torch.topk(noisy, k=k_eff, dim=-1)
    logits_q = (
        torch.log(top_vals.clamp_min(1e-7))
        + torch.randn((bs, gamma, k_eff), generator=g, device=device) * 0.25
    )
    q_rows = torch.softmax(logits_q, dim=-1).to(torch.float32)
    u_draft = torch.rand((bs, gamma, 1), generator=g, device=device)
    picked = (u_draft >= torch.cumsum(q_rows, dim=-1)).sum(dim=-1).clamp_max(k_eff - 1)
    draft_toks = cand_ids.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
    candidates = torch.empty((bs, block_size), dtype=torch.int64, device=device)
    candidates[:, 0] = torch.randint(0, vocab, (bs,), generator=g, device=device)
    candidates[:, 1:] = draft_toks
    return candidates, cand_ids.to(torch.int64), q_rows


def check_exact_outputs(
    got: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ref: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    label: str,
) -> None:
    names = ("accept_len", "commit_lens", "bonus", "out_tokens", "new_seq_lens")
    for name, a, b in zip(names, got, ref):
        assert a is not None and b is not None, f"[{label}] {name} unexpectedly None"
        assert a.dtype == b.dtype and a.shape == b.shape, (
            f"[{label}] {name} meta mismatch: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
        )
        assert torch.equal(a, b), (
            f"[{label}] {name} value mismatch:\n  got={a.tolist()}\n  ref={b.tolist()}"
        )


def check_hist_zero(ws: Tier2NoSyncWorkspace, label: str) -> None:
    assert ws.hist_prob is not None
    max_abs = float(ws.hist_prob.abs().max().item())
    assert max_abs == 0.0, (
        f"[{label}] K2.4 hist_prob permanent-zero invariant violated: max_abs={max_abs}"
    )


# ---------------------------------------------------------------------------
# Test (a): Peaked distributions (0% fallback), BF16 & FP16, block_size 3..6
# ---------------------------------------------------------------------------
def _run_a_peaked_zero_fallback(
    rank: int, world_size: int, group: Optional[dist.ProcessGroup], device: torch.device
) -> None:
    rank0_print(
        rank, "\n=== [a] Peaked Distributions (0% Fallback, BF16 & FP16, k=3..6) ==="
    )
    ws = Tier2NoSyncWorkspace()
    for dtype in (torch.bfloat16, torch.float16):
        for vocab in (163840, 151936):
            for block_size in (3, 4, 5, 6):
                bs, k_q = 16, 32
                gamma = block_size - 1
                full_logits = make_peaked_logits(
                    bs * block_size, vocab, device, dtype, seed=100 + block_size + vocab
                )
                local_logits, vocab_start, valid_cols = shard_logits(
                    full_logits, rank, world_size
                )
                temps = torch.full((bs, 1), 0.6, dtype=torch.float32, device=device)
                top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device=device)
                top_ks = torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device=device)
                s_info = SimpleNamespace(
                    temperatures=temps, top_ps=top_ps, top_ks=top_ks
                )

                ref_probs = reference_top_p_renorm_exact_16bit(
                    full_logits.view(bs, block_size, vocab),
                    temps.view(-1),
                    top_ps,
                    top_ks,
                )
                cands, cids, q_rows = make_proposals(
                    ref_probs, k_q=k_q, seed=200 + block_size
                )
                prefix_lens = torch.arange(
                    100, 100 + bs, dtype=torch.int64, device=device
                )
                g = torch.Generator(device=device).manual_seed(300 + block_size)
                u_acc = torch.rand((bs, gamma), generator=g, device=device)
                u_fin = torch.rand((bs,), generator=g, device=device)

                got = tp_certified_topk_selector_accept_nosync(
                    local_logits=local_logits,
                    vocab_start=vocab_start,
                    valid_columns=valid_cols,
                    vocab_size=vocab,
                    group=group,
                    candidates=cands,
                    candidate_ids=cids,
                    q_rows=q_rows,
                    sampling_info=s_info,
                    workspace=ws,
                    prefix_lens=prefix_lens,
                    uniform_samples=u_acc,
                    uniform_samples_final=u_fin,
                )
                ref = reference_spec_commit(
                    candidates=cands,
                    target_probs=ref_probs,
                    candidate_ids=cids,
                    q_rows=q_rows,
                    uniform_samples=u_acc,
                    uniform_final=u_fin,
                    prefix_lens=prefix_lens,
                )
                assert ws.fallback_mask is not None
                fb_cnt = int(ws.fallback_mask[:bs].sum().item())
                assert fb_cnt == 0, (
                    f"Expected 0 fallback on peaked {dtype} V={vocab} k={block_size}, got {fb_cnt}"
                )
                check_exact_outputs(
                    got, ref, f"peaked/{dtype}/V={vocab}/k={block_size}"
                )
                check_hist_zero(ws, f"peaked/{dtype}/V={vocab}/k={block_size}")
                assert_bitwise_equal_across_ranks(
                    got, group, world_size, f"peaked/{dtype}/V={vocab}/k={block_size}"
                )
    rank0_print(
        rank,
        "  [PASS] (a) Peaked BF16 & FP16 (V=163840 & 151936, k=3..6): 0% fallback, 100% exact & rank-identical!",
    )


# ---------------------------------------------------------------------------
# Test (b): Flat / uniform distributions (100% forced fallback)
# ---------------------------------------------------------------------------
def _run_b_flat_100pct_fallback(
    rank: int, world_size: int, group: Optional[dist.ProcessGroup], device: torch.device
) -> None:
    rank0_print(
        rank,
        "\n=== [b] Flat / Uniform Distributions (100% Forced Fallback, BF16 & FP16) ===",
    )
    ws = Tier2NoSyncWorkspace()
    for dtype in (torch.bfloat16, torch.float16):
        for vocab in (163840, 151936):
            bs, block_size, k_q = 12, 5, 32
            gamma = block_size - 1
            g = torch.Generator(device=device).manual_seed(500 + vocab)
            full_logits = (
                torch.randn((bs * block_size, vocab), generator=g, device=device) * 0.15
            ).to(dtype)
            # Make last 2 sequences completely uniform (all 0.5) to stress 100% tie fallback.
            full_logits[(bs - 2) * block_size :] = 0.5
            local_logits, vocab_start, valid_cols = shard_logits(
                full_logits, rank, world_size
            )
            temps = torch.full((bs, 1), 1.0, dtype=torch.float32, device=device)
            top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device=device)
            top_ks = torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device=device)
            s_info = SimpleNamespace(temperatures=temps, top_ps=top_ps, top_ks=top_ks)

            ref_probs = reference_top_p_renorm_exact_16bit(
                full_logits.view(bs, block_size, vocab),
                temps.view(-1),
                top_ps,
                top_ks,
            )
            cands, cids, q_rows = make_proposals(ref_probs, k_q=k_q, seed=600 + vocab)
            prefix_lens = torch.arange(500, 500 + bs, dtype=torch.int32, device=device)
            u_acc = torch.rand((bs, gamma), generator=g, device=device)
            # Sweep u_fin across [0.02, 0.98] so winning shards hit ALL TP ranks!
            u_fin = torch.linspace(0.02, 0.98, bs, dtype=torch.float32, device=device)

            got = tp_certified_topk_selector_accept_nosync(
                local_logits=local_logits,
                vocab_start=vocab_start,
                valid_columns=valid_cols,
                vocab_size=vocab,
                group=group,
                candidates=cands,
                candidate_ids=cids,
                q_rows=q_rows,
                sampling_info=s_info,
                workspace=ws,
                prefix_lens=prefix_lens,
                uniform_samples=u_acc,
                uniform_samples_final=u_fin,
            )
            ref = reference_spec_commit(
                candidates=cands,
                target_probs=ref_probs,
                candidate_ids=cids,
                q_rows=q_rows,
                uniform_samples=u_acc,
                uniform_final=u_fin,
                prefix_lens=prefix_lens,
            )
            assert ws.fallback_mask is not None
            fb_cnt = int(ws.fallback_mask[:bs].sum().item())
            assert fb_cnt == bs, f"Expected 100% fallback ({bs}), got {fb_cnt}"
            check_exact_outputs(got, ref, f"flat/{dtype}/V={vocab}")
            check_hist_zero(ws, f"flat/{dtype}/V={vocab}")
            assert_bitwise_equal_across_ranks(
                got, group, world_size, f"flat/{dtype}/V={vocab}"
            )
    rank0_print(
        rank,
        "  [PASS] (b) Flat/Uniform BF16 & FP16: 100% fallback, exact match vs FP64 ref, hist_prob==0!",
    )


# ---------------------------------------------------------------------------
# Test (c): Exact BF16 & FP16 logit ties right at top_p cutoff across TP ranks
# ---------------------------------------------------------------------------
def _run_c_exact_cutoff_ties(
    rank: int, world_size: int, group: Optional[dist.ProcessGroup], device: torch.device
) -> None:
    rank0_print(
        rank, "\n=== [c] Exact BF16 & FP16 Logit Ties Right at top_p Cutoff ==="
    )
    ws = Tier2NoSyncWorkspace()
    vocab = 163840
    block_size = 5
    gamma = block_size - 1
    k_q = 32
    bs = 16

    for dtype in (torch.bfloat16, torch.float16):
        full_logits = torch.full(
            (bs * block_size, vocab), -30.0, dtype=dtype, device=device
        )
        # Put 4 hot tokens holding ~0.50 mass, then 200 EXACTLY TIED tokens scattered
        # across all 8 TP shards holding the remaining ~0.50 mass (so top_p=0.95 MUST
        # cut right inside the 200-token tie group and keep ALL 200 tied tokens!).
        hot_ids = torch.tensor([11, 41000, 82000, 140000], device=device)
        tie_ids = torch.linspace(500, vocab - 500, 200, device=device).long()
        # Ensure hot_ids and tie_ids are disjoint.
        tie_ids = tie_ids[~torch.isin(tie_ids, hot_ids)]
        for r in range(bs * block_size):
            full_logits[r, hot_ids] = 4.0
            full_logits[r, tie_ids] = 1.25  # exact BF16 & FP16 value!

        local_logits, vocab_start, valid_cols = shard_logits(
            full_logits, rank, world_size
        )
        temps = torch.full((bs, 1), 1.0, dtype=torch.float32, device=device)
        top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device=device)
        top_ks = torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device=device)
        s_info = SimpleNamespace(temperatures=temps, top_ps=top_ps, top_ks=top_ks)

        ref_probs = reference_top_p_renorm_exact_16bit(
            full_logits.view(bs, block_size, vocab), temps.view(-1), top_ps, top_ks
        )
        cands, cids, q_rows = make_proposals(ref_probs, k_q=k_q, seed=700)
        prefix_lens = torch.full((bs,), 1024, dtype=torch.int64, device=device)
        # Reject at step 0 on half, accept varying lengths on other half; sweep u_fin across all ties.
        u_acc = torch.full((bs, gamma), 0.99, dtype=torch.float32, device=device)
        u_acc[bs // 2 :] = 0.01
        u_fin = torch.linspace(0.01, 0.99, bs, dtype=torch.float32, device=device)

        got = tp_certified_topk_selector_accept_nosync(
            local_logits=local_logits,
            vocab_start=vocab_start,
            valid_columns=valid_cols,
            vocab_size=vocab,
            group=group,
            candidates=cands,
            candidate_ids=cids,
            q_rows=q_rows,
            sampling_info=s_info,
            workspace=ws,
            prefix_lens=prefix_lens,
            uniform_samples=u_acc,
            uniform_samples_final=u_fin,
        )
        ref = reference_spec_commit(
            candidates=cands,
            target_probs=ref_probs,
            candidate_ids=cids,
            q_rows=q_rows,
            uniform_samples=u_acc,
            uniform_final=u_fin,
            prefix_lens=prefix_lens,
        )
        assert ws.fallback_mask is not None
        assert int(ws.fallback_mask[:bs].sum().item()) == bs
        check_exact_outputs(got, ref, f"cutoff_ties/{dtype}")
        check_hist_zero(ws, f"cutoff_ties/{dtype}")
        assert_bitwise_equal_across_ranks(
            got, group, world_size, f"cutoff_ties/{dtype}"
        )
    rank0_print(
        rank,
        "  [PASS] (c) Exact BF16 & FP16 200-way cutoff ties across TP shards: 100% exact match!",
    )


def _run_d_mixed_batch(
    rank: int, world_size: int, group: Optional[dist.ProcessGroup], device: torch.device
) -> None:
    rank0_print(
        rank,
        "\n=== [d] Mixed Batch (T=0, top_p=0.95, top_p=1.0, top_k=16, flat) ===",
    )
    ws = Tier2NoSyncWorkspace()
    vocab = 163840
    bs, block_size, k_q = 12, 5, 32
    gamma = block_size - 1

    full_logits = make_peaked_logits(
        bs * block_size, vocab, device, torch.bfloat16, seed=800
    )
    # Seqs 8..11: flat logits -> force fallback (seq 8..9 with top_p=1.0, seq 10..11 with top_p=0.95).
    g = torch.Generator(device=device).manual_seed(801)
    full_logits[8 * block_size :] = (
        torch.randn((4 * block_size, vocab), generator=g, device=device) * 0.08
    ).to(torch.bfloat16)

    # Seq layout:
    #   0,1: greedy T=0.0 (cert)
    #   2:   greedy SGLang T=1.0, top_k=1 (cert)
    #   3,4: peaked T=0.6, top_p=0.95, top_k=TOP_K_ALL (cert)
    #   5,6: peaked T=0.7, top_p=0.95, top_k=16 (cert)
    #   7:   peaked T=0.6, top_p=1.0, top_k=64 (cert)
    #   8,9: flat T=0.8, top_p=1.0, top_k=TOP_K_ALL (fallback top_p>=1.0!)
    #   10,11: flat T=1.0, top_p=0.95, top_k=TOP_K_ALL (fallback top_p<1.0!)
    temps = torch.tensor(
        [
            [0.0],
            [0.0],
            [1.0],
            [0.6],
            [0.6],
            [0.7],
            [0.7],
            [0.6],
            [0.8],
            [0.8],
            [1.0],
            [1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    top_ps = torch.tensor(
        [1.0, 0.95, 1.0, 0.95, 0.90, 0.95, 1.0, 1.0, 1.0, 1.0, 0.95, 0.90],
        dtype=torch.float32,
        device=device,
    )
    top_ks = torch.tensor(
        [
            TOP_K_ALL,
            TOP_K_ALL,
            1,
            TOP_K_ALL,
            -1,
            16,
            16,
            64,
            TOP_K_ALL,
            -1,
            TOP_K_ALL,
            TOP_K_ALL,
        ],
        dtype=torch.int32,
        device=device,
    )
    s_info = SimpleNamespace(
        temperatures=temps,
        top_ps=top_ps,
        top_ks=top_ks,
        need_top_p_sampling=True,
        need_top_k_sampling=True,
        need_min_p_sampling=False,
        vocab_size=vocab,
    )

    local_logits, vocab_start, valid_cols = shard_logits(full_logits, rank, world_size)
    ref_probs = reference_top_p_renorm_exact_16bit(
        full_logits.view(bs, block_size, vocab), temps.view(-1), top_ps, top_ks
    )
    cands, cids, q_rows = make_proposals(ref_probs, k_q=k_q, seed=802)
    prefix_lens = torch.arange(200, 200 + bs, dtype=torch.int64, device=device)
    u_acc = torch.rand((bs, gamma), generator=g, device=device)
    u_fin = torch.rand((bs,), generator=g, device=device)

    got = tp_certified_topk_selector_accept_nosync(
        local_logits=local_logits,
        vocab_start=vocab_start,
        valid_columns=valid_cols,
        vocab_size=vocab,
        group=group,
        candidates=cands,
        candidate_ids=cids,
        q_rows=q_rows,
        sampling_info=s_info,
        workspace=ws,
        prefix_lens=prefix_lens,
        uniform_samples=u_acc,
        uniform_samples_final=u_fin,
    )
    ref = reference_spec_commit(
        candidates=cands,
        target_probs=ref_probs,
        candidate_ids=cids,
        q_rows=q_rows,
        uniform_samples=u_acc,
        uniform_final=u_fin,
        prefix_lens=prefix_lens,
    )
    assert ws.fallback_mask is not None
    expected_fb = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert ws.fallback_mask[:bs].tolist() == expected_fb, (
        f"Mixed fallback_mask mismatch: {ws.fallback_mask[:bs].tolist()} vs {expected_fb}"
    )
    check_exact_outputs(got, ref, "mixed_batch")
    check_hist_zero(ws, "mixed_batch")
    assert_bitwise_equal_across_ranks(got, group, world_size, "mixed_batch")
    rank0_print(
        rank,
        "  [PASS] (d) Mixed batch (T=0, top_k=1, top_k=16/64, top_p=0.95/1.0, flat): 100% exact!",
    )


# ---------------------------------------------------------------------------
# Test (e) + (f) + (g): Duplicate candidate_ids, norm_sum==0 (p_filt==q),
#                       -0.0 & NaN logits (both BF16 & FP16)
# ---------------------------------------------------------------------------
def _run_efg_pathological_edge_cases(
    rank: int, world_size: int, group: Optional[dist.ProcessGroup], device: torch.device
) -> None:
    rank0_print(
        rank,
        "\n=== [e,f,g] Duplicate candidate_ids, Degenerate norm_sum==0, -0.0 & NaN Logits ===",
    )
    ws = Tier2NoSyncWorkspace()
    vocab = 16384
    block_size = 5
    gamma = block_size - 1
    k_q = 128  # Needed for 128-way forced-fallback p_filt == q test!
    bs = 6

    for dtype in (torch.bfloat16, torch.float16):
        full_logits = torch.full(
            (bs * block_size, vocab), -30.0, dtype=dtype, device=device
        )
        cands = torch.zeros((bs, block_size), dtype=torch.int64, device=device)
        cids = torch.zeros((bs, gamma, k_q), dtype=torch.int64, device=device)
        q_rows = torch.zeros((bs, gamma, k_q), dtype=torch.float32, device=device)
        temps = torch.full((bs, 1), 1.0, dtype=torch.float32, device=device)
        top_ps = torch.full((bs,), 0.95, dtype=torch.float32, device=device)
        top_ks = torch.full((bs,), TOP_K_ALL, dtype=torch.int32, device=device)
        u_acc = torch.full((bs, gamma), 0.5, dtype=torch.float32, device=device)
        u_fin = torch.tensor(
            [0.37, 0.61, 0.73, 0.42, 0.85, 0.15], dtype=torch.float32, device=device
        )
        prefix_lens = torch.arange(10, 10 + bs, dtype=torch.int64, device=device)

        # Seq 0 (e - certified): duplicate candidate_ids + invalid q (NaN / negative) on certified row.
        for s in range(block_size):
            full_logits[0 * block_size + s, 300] = 5.0
            full_logits[0 * block_size + s, vocab - 100] = 5.0
        cids[0, 0, 0] = 300
        cids[0, 0, 1] = (
            300  # duplicate: 0.25 + 0.25 = 0.5 == p(300) -> residual(300) == 0!
        )
        cids[0, 0, 2] = 9999
        cids[0, 0, 3] = vocab - 100
        q_rows[0, 0, 0] = 0.25
        q_rows[0, 0, 1] = 0.25
        q_rows[0, 0, 2] = 0.5
        q_rows[0, 0, 3] = float("nan")  # ignored in residual!
        cands[0, 1] = 9999  # p=0 -> rejected! Residual 100% at vocab - 100!

        # Seq 1 (e - forced fallback): 100 equal logits across all shards + duplicate candidate_ids.
        ids_100 = torch.linspace(100, vocab - 100, 100, device=device).long()
        for s in range(block_size):
            full_logits[1 * block_size + s, ids_100] = 2.0
        # Zero out first 50 ids via duplicate q entries (0.005 + 0.005 = 0.01 == p)!
        for i in range(50):
            cids[1, 0, 2 * i] = ids_100[i]
            cids[1, 0, 2 * i + 1] = ids_100[i]
            q_rows[1, 0, 2 * i] = 0.005
            q_rows[1, 0, 2 * i + 1] = 0.005
        cands[1, 1] = 1  # p=0 -> rejected!

        # Seq 2 (f - certified degenerate norm_sum == 0): p == q on 2 tokens, forced reject u=1.0.
        for s in range(block_size):
            full_logits[2 * block_size + s, 777] = 5.0
            full_logits[2 * block_size + s, vocab - 777] = 5.0
        cids[2, 0, 0] = 777
        cids[2, 0, 1] = vocab - 777
        q_rows[2, 0, 0] = 0.5
        q_rows[2, 0, 1] = 0.5
        cands[2, 1] = 777
        u_acc[2, 0] = 1.0  # coin * q == p -> reject -> residual == 0 -> fallback to p!

        # Seq 3 (f - FORCED FALLBACK degenerate norm_sum == 0): 128 equal logits, exact p_filt == q == 1/128!
        ids_128 = torch.linspace(16, vocab - 16, 128, device=device).long()
        for s in range(block_size):
            full_logits[3 * block_size + s, :] = float("-inf")
            full_logits[3 * block_size + s, ids_128] = 0.0
        cids[3, 0, :] = ids_128
        q_rows[3, 0, :] = 1.0 / 128.0  # Exact binary float 0.0078125!
        cands[3, 1] = ids_128[0]
        u_acc[3, 0] = 1.0  # reject -> total_res == 0.0 <= 1e-12 -> use_p_fallback=True!

        # Seq 4 (g - -0.0 & NaN logits in forced fallback!):
        # Half of 100 cutoff tokens have raw bits 0x8000 (-0.0), half have 0x0000 (+0.0);
        # plus 64 NaN logits (both positive & negative NaN bit patterns) scattered across ALL ranks!
        ids_zero = torch.linspace(200, vocab - 200, 100, device=device).long()
        neg_zero_val = torch.tensor([0x8000], dtype=torch.uint16, device=device).view(
            dtype
        )[0]
        pos_zero_val = torch.tensor([0x0000], dtype=torch.uint16, device=device).view(
            dtype
        )[0]
        nan_bits_pos = 0x7FC0 if dtype == torch.bfloat16 else 0x7C01
        nan_bits_neg = 0xFFC0 if dtype == torch.bfloat16 else 0xFC01
        nan_pos = torch.tensor([nan_bits_pos], dtype=torch.uint16, device=device).view(
            dtype
        )[0]
        nan_neg = torch.tensor([nan_bits_neg], dtype=torch.uint16, device=device).view(
            dtype
        )[0]
        ids_nan_pos = torch.linspace(50, vocab - 50, 32, device=device).long()
        ids_nan_neg = torch.linspace(75, vocab - 75, 32, device=device).long()
        for s in range(block_size):
            full_logits[4 * block_size + s, ids_zero[:50]] = neg_zero_val
            full_logits[4 * block_size + s, ids_zero[50:]] = pos_zero_val
            full_logits[4 * block_size + s, ids_nan_pos] = nan_pos
            full_logits[4 * block_size + s, ids_nan_neg] = nan_neg
        cids[4, 0, 0] = 1
        q_rows[4, 0, 0] = 1.0
        cands[4, 1] = (
            1  # rejected -> samples cleanly over the 100 +-0.0 tokens, NEVER NaN!
        )

        # Seq 5 (g - all-NaN greedy row T=0.0): must certify safely with token 0, never crash/fallback!
        full_logits[5 * block_size : 6 * block_size, :] = nan_pos
        temps[5, 0] = 0.0
        cids[5, 0, 0] = 0
        q_rows[5, 0, 0] = 1.0
        cands[5, 1] = 1

        s_info = SimpleNamespace(temperatures=temps, top_ps=top_ps, top_ks=top_ks)
        local_logits, vocab_start, valid_cols = shard_logits(
            full_logits, rank, world_size
        )
        ref_probs = reference_top_p_renorm_exact_16bit(
            full_logits.view(bs, block_size, vocab), temps.view(-1), top_ps, top_ks
        )
        got = tp_certified_topk_selector_accept_nosync(
            local_logits=local_logits,
            vocab_start=vocab_start,
            valid_columns=valid_cols,
            vocab_size=vocab,
            group=group,
            candidates=cands,
            candidate_ids=cids,
            q_rows=q_rows,
            sampling_info=s_info,
            workspace=ws,
            prefix_lens=prefix_lens,
            uniform_samples=u_acc,
            uniform_samples_final=u_fin,
        )
        ref = reference_spec_commit(
            candidates=cands,
            target_probs=ref_probs,
            candidate_ids=cids,
            q_rows=q_rows,
            uniform_samples=u_acc,
            uniform_final=u_fin,
            prefix_lens=prefix_lens,
        )
        assert ws.fallback_mask is not None
        assert ws.fallback_mask[:bs].tolist() == [0, 1, 0, 1, 1, 0], (
            f"Unexpected fallback_mask for {dtype}: {ws.fallback_mask[:bs].tolist()}"
        )
        check_exact_outputs(got, ref, f"edge_cases/{dtype}")
        # Verify Seq 0 picked vocab - 100, Seq 3 & 4 picked valid non-NaN support tokens, Seq 5 picked 0!
        assert int(got[2][0].item()) == vocab - 100
        assert int(got[2][3].item()) in set(ids_128.tolist())
        assert int(got[2][4].item()) in set(ids_zero.tolist())
        assert int(got[2][5].item()) == 0
        check_hist_zero(ws, f"edge_cases/{dtype}")
        assert_bitwise_equal_across_ranks(got, group, world_size, f"edge_cases/{dtype}")
    rank0_print(
        rank,
        "  [PASS] (e,f,g) Dup cids, norm_sum==0 (cert & fallback), -0.0 & NaN logits (BF16 & FP16): 100% exact!",
    )


class TestDFlashGate(unittest.TestCase):
    def setUp(self):
        self.group = SimpleNamespace(world_size=8, rank_in_group=0)
        self.head = SimpleNamespace(org_vocab_size=1024, num_embeddings_per_partition=128)
        self.lp = SimpleNamespace(
            vocab_size=1024,
            valid_vocab_limit=1024,
            final_logit_softcapping=None,
            use_attn_tp_group=False,
            do_tensor_parallel_all_gather=True,
            do_tensor_parallel_all_gather_dp_attn=False,
            defer_plain_gather=False,
        )

    def test_unsupported_head_keeps_original_gather(self):
        self.head.num_embeddings_per_partition = 129
        self.assertIsNone(SailDFlashVerify.create(self.lp, self.head, self.group))
        self.assertFalse(self.lp.defer_plain_gather)

    def test_explicit_gather_opt_out(self):
        switch = envs.SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER
        with (
            mock.patch.object(switch, "is_set", return_value=True),
            mock.patch.object(switch, "get", return_value=False),
        ):
            self.assertIsNone(SailDFlashVerify.create(self.lp, self.head, self.group))
        self.assertFalse(self.lp.defer_plain_gather)

    def test_sharded_accept_reuses_worker_outputs(self):
        # Check the CPU call chain and buffer ownership without launching CUDA.
        group = mock.Mock(world_size=8, rank_in_group=1, device_group=None)
        group.all_reduce.side_effect = lambda tensor: tensor
        sampler = SailDFlashVerify(group, 1024)
        outputs = (
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2, dtype=torch.int64),
            torch.empty(2, 5, dtype=torch.int64),
            torch.empty(2, dtype=torch.int64),
        )
        info = SimpleNamespace(
            temperatures=torch.ones(2),
            top_ks=torch.full((2,), TOP_K_ALL),
            top_ps=torch.full((2,), 0.95),
        )
        with mock.patch.object(ppu_dflash_sampling, "_jit_tp_cert_topk_module") as jit:
            accept = sampler.accept(
                logits=torch.zeros(10, 128, dtype=torch.bfloat16),
                sampling_info=info,
                candidates=torch.zeros(2, 5, dtype=torch.int64),
                sample=(torch.zeros(2, 4, 32, dtype=torch.int64), torch.zeros(2, 4, 32)),
                prefix_lens=torch.ones(2, dtype=torch.int32),
                outputs=outputs,
            )
        self.assertIs(accept.num_correct_drafts, outputs[0])
        self.assertIs(accept.accept_lens, outputs[1])
        self.assertIs(accept.bonus_tokens, outputs[2])
        self.assertIs(accept.tokens, outputs[3])
        self.assertIs(accept.new_seq_lens, outputs[4])
        self.assertEqual(group.broadcast.call_count, 1)
        self.assertEqual(group.all_gather_into_tensor.call_count, 2)
        self.assertEqual(group.all_reduce.call_count, 4)
        self.assertEqual(
            [call[0] for call in jit.return_value.method_calls],
            [
                "local_online_softmax_top64",
                "global_cert_topk_sparse_q_sample",
                "fb_coarse_hist",
                "fb_fine_hist",
                "fb_resolve_tau_and_pdraft",
                "fb_verify_and_shard_sums",
                "fb_winning_shard_sample",
                "fused_tier2_commit_accept",
            ],
        )

    def test_selector_fallbacks(self):
        sampler = SailDFlashVerify.create(self.lp, self.head, self.group)
        self.assertTrue(self.lp.defer_plain_gather)
        facts = SimpleNamespace(
            edits_logits=False,
            seeded=False,
            all_greedy=False,
            need_min_p=False,
            need_top_p=True,
            need_top_k=False,
            max_top_k=None,
        )
        info = SimpleNamespace(
            facts=facts,
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
        )
        batch = SimpleNamespace(return_logprob=False, sampling_info=info)
        logits = SimpleNamespace(
            shape=(10, 128), is_cuda=True, dtype=torch.bfloat16, is_contiguous=lambda: True
        )
        layout = SimpleNamespace(
            group="tp",
            softcap=None,
            vocab=SimpleNamespace(start=0, valid=128, vocab_size=1024),
        )
        output = SimpleNamespace(
            next_token_logits=logits, next_token_logits_layout=layout
        )
        draft = torch.empty(2, 5)
        sample = (torch.empty(2, 4, 32), torch.empty(2, 4, 32))

        def eligible():
            return sampler.eligible(batch, output, draft, sample)

        self.assertTrue(eligible())
        facts.need_top_k = True
        self.assertFalse(eligible())  # mixed bounded and unbounded
        facts.max_top_k = 65
        self.assertFalse(eligible())
        facts.max_top_k = 64
        self.assertTrue(eligible())
        for field in ("edits_logits", "seeded", "need_min_p", "all_greedy"):
            setattr(facts, field, True)
            self.assertFalse(eligible())
            setattr(facts, field, False)
        logits.dtype = torch.float32
        self.assertFalse(eligible())
        logits.dtype = torch.bfloat16
        batch.return_logprob = True
        self.assertFalse(eligible())


class TestKimiK31DFlashSamplingPPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (torch.cuda.is_available() and get_device_sm() >= 89):
            raise unittest.SkipTest("SM89+ CUDA/PPU device is required")
        torch.cuda.set_device(0)
        cls.device = torch.device("cuda:0")

    def test_peaked_zero_fallback(self):
        _run_a_peaked_zero_fallback(0, 1, None, self.device)

    def test_flat_100pct_fallback(self):
        _run_b_flat_100pct_fallback(0, 1, None, self.device)

    def test_exact_cutoff_ties(self):
        _run_c_exact_cutoff_ties(0, 1, None, self.device)

    def test_mixed_batch(self):
        _run_d_mixed_batch(0, 1, None, self.device)

    def test_pathological_edge_cases(self):
        _run_efg_pathological_edge_cases(0, 1, None, self.device)


def main() -> None:
    rank, world_size, group, device = init_dist()
    try:
        rank0_print(
            rank,
            f"Running Zero-Sync Tier-2 Verification (world_size={world_size}, device={device})",
        )
        _run_a_peaked_zero_fallback(rank, world_size, group, device)
        _run_b_flat_100pct_fallback(rank, world_size, group, device)
        _run_c_exact_cutoff_ties(rank, world_size, group, device)
        _run_d_mixed_batch(rank, world_size, group, device)
        _run_efg_pathological_edge_cases(rank, world_size, group, device)
        if world_size > 1 and group is not None:
            dist.barrier(group=group)
        rank0_print(rank, "\nALL TIER-2 SILICON VERIFICATION TESTS PASSED!")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    if "RANK" in os.environ:
        main()
    else:
        unittest.main()

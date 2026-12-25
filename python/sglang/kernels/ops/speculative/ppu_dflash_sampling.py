# SPDX-License-Identifier: Apache-2.0
"""PPU SM89 Phase-2 P0 Stochastic Sampling Acceleration for DFlash2.

Provides three independently env-gated, 100% mathematically exact optimization
tiers (all default OFF `"0"` for zero regressions unless explicitly enabled):

  - Tier 1A (`SGLANG_SAIL_DFLASH_SAMP_TIER1A=1`):
      Borrow graph pool for temporary verify probability matrices, scale
      next_token_logits in-place when safe (`not return_logprob`), free
      intermediate full-vocab tensors promptly, and remove 2x exponential
      over-allocation of `_draft_probs_buf`.

  - Tier 1B (`SGLANG_SAIL_DFLASH_SAMP_SPARSE_Q=1`):
      Eliminate `_draft_probs_buf` (335-1007 MB) and both `scatter_` calls
      entirely via a dedicated CUDA JIT Sparse-q kernel (`ppu_sparse_q_spec_sample.cuh`)
      that uses `norm_sum = 1 - sum_u min(p(c_u), q_u)` with 0 HBM writes to
      `target_probs` and a single-pass coalesced float4 CTA prefix-sum CDF scan.

  - Tier 2 (`SGLANG_SAIL_DFLASH_SAMP_TP8_CERT_TOPK=1`):
      Keep `local_logits` `[B * block_size, V_local]` BF16 sharded on each TP
      rank (ZERO full-vocab AllGather, ZERO FP32 `shared_logits` buffer).
      Runs Kernel 2.1 (1-pass online softmax + exact local Top-64), ONE tiny
      `all_gather` (~232 KB/rank -> ~1.86 MB total at 88/DP), and Kernel 2.2
      (global Top-64 merge + conservative exact certificate + register/SMEM
      Top-K/Top-P renorm + exact Sparse-q verification & sampling). Any rare
      uncertified sequences (<1%) deterministically agree across all TP ranks
      (zero RNG dependency -> deadlock-free) and fall back to exact Tier-1B
      on ONLY those `m` sequences.
"""

from __future__ import annotations

import bisect
import logging
import os
from collections.abc import Sequence
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_PACK_STRIDE = 132
_HIST_BINS = 256
_MAX_KQ = 256
_MAX_BLOCK_SIZE = 8
_MAX_TP_SIZE = 16


def _env_flag(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default).strip().lower()
    return raw not in ("", "0", "false", "off", "no")


def tier1a_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_DFLASH_SAMP_TIER1A.get())


def tier1b_sparse_q_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_DFLASH_SAMP_SPARSE_Q.get())


def tier2_tp_cert_topk_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_DFLASH_SAMP_TP8_CERT_TOPK.get())


def tier2_nosync_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_DFLASH_SAMP_TIER2_NOSYNC.get())


def tier2_graph_enabled() -> bool:
    return tier2_nosync_enabled() and bool(
        envs.SGLANG_SAIL_DFLASH_SAMP_TIER2_GRAPH.get()
    )


_FAST_ZERO_FB_MODE_TO_ID = {"off": 0, "zerocopy": 1, "split": 2}
_FAST_ZERO_FB_ID_TO_MODE = {0: "off", 1: "zerocopy", 2: "split"}


def _canonical_device(device: Any) -> torch.device:
    """Resolve unindexed `torch.device('cuda')` to `torch.device('cuda', current_device)`."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        is_avail = getattr(torch.cuda, "is_available", None)
        cur_dev = getattr(torch.cuda, "current_device", None)
        if callable(cur_dev) and (is_avail is None or bool(is_avail())):
            try:
                return torch.device("cuda", int(cur_dev()))
            except (RuntimeError, ValueError) as exc:
                logger.debug("Falling back to unindexed CUDA device %s: %s", dev, exc)
    return dev


def tier2_fast_zero_fallback_mode() -> str:
    """Resolve opt-in `SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK` mode (default 'off').

    Folds legacy `SGLANG_SAIL_DFLASH_TIER2_BIND_LOGITS=1` into `'zerocopy'` when
    `SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK` is off/unset so startup cross-TP
    reconciliation sees the complete local mode and can never deadlock.

    Modes:
      - 'off' (default): Standard Tier-2 zero-sync single-graph mode (0 CUDA syncs).
      - 'zerocopy': Zero-sync single-graph mode with direct bound LMHead logits
        buffer (eliminates the local_logits copy with 0 CUDA syncs when pointers match,
        falling back to a captured static graph of identical `cap_bs` on miss).
      - 'split': Two-stage zero-fallback fast path (direct zero-copy K2.1 +
        captured certified-only graph + 4-byte cross-TP consensus AllReduce +
        skip all 5 fallback kernels & 5 empty collectives when global_fb_count == 0).
    """
    raw = str(envs.SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK.get()).strip().lower()
    if raw in ("", "0", "false", "off", "no"):
        if envs.SGLANG_SAIL_DFLASH_TIER2_BIND_LOGITS.get():
            return "zerocopy"
        return "off"
    if raw in ("zerocopy", "bind_only", "nosync_zerocopy"):
        return "zerocopy"
    if raw in ("1", "true", "on", "yes", "split"):
        return "split"
    logger.warning(
        "Ignoring unrecognized SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK=%r; "
        "failing closed to 'off'",
        raw,
    )
    return "off"


def tier2_fast_zero_fallback_enabled() -> bool:
    return tier2_fast_zero_fallback_mode() == "split"


def tier2_bind_logits_enabled() -> bool:
    return tier2_fast_zero_fallback_mode() == "zerocopy"


def reconcile_tp_fast_zero_fallback_mode(
    mode: str, group: Any, device: torch.device
) -> str:
    """Verify all TP ranks agree on fast-zero-fallback mode; fail closed to 'off' on mismatch."""
    norm = mode if mode in _FAST_ZERO_FB_MODE_TO_ID else "off"
    tp_size = _tp_world_size(group)
    if tp_size <= 1:
        return norm
    dev = _canonical_device(device)
    mode_id = _FAST_ZERO_FB_MODE_TO_ID[norm]
    pair = torch.tensor([mode_id, -mode_id], dtype=torch.int32, device=dev)
    _tp_all_reduce_min_inplace(group, pair)

    min_id = int(pair[0].item())
    max_id = -int(pair[1].item())
    if min_id != max_id:
        logger.warning(
            "Cross-TP mismatch on SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK "
            "(min_id=%d, max_id=%d); failing closed to 'off'.",
            min_id,
            max_id,
        )
        return "off"
    return _FAST_ZERO_FB_ID_TO_MODE.get(min_id, "off")


def estimate_zero_fallback_savings(
    *,
    bs: int,
    block_size: int = 5,
    valid_columns: int = 20480,
    tp_size: int = 8,
    logits_elem_bytes: int = 2,
    hbm_bw_gbps: float = 2000.0,
    pccl_bw_gbps: float = 35.0,
    pccl_latency_us: float = 35.0,
    skipped_kernel_launch_us: float = 6.0,
) -> dict[str, float]:
    """First-principles byte and latency savings model for zero-fallback fast path.

    Accounts for:
      1. Eliminated `static_local_logits` copy (2x HBM RW on [bs * block_size, valid_columns]).
      2. Eliminated 5 empty fallback collectives (2x int64 hist_prob AllReduce +
         3 small collectives: fb_p_draft, shard_sums, local_fb_bonus), minus 1
         4-byte int32 cross-TP consensus AllReduce.
      3. Eliminated 5 idle fallback kernel launches (K2.3a, K2.3b, K2.4, K2.5, K2.6).
    """
    num_rows = int(bs) * int(block_size)
    gamma = max(1, int(block_size) - 1)
    logits_copy_bytes = num_rows * int(valid_columns) * int(logits_elem_bytes)
    logits_hbm_rw_bytes = 2 * logits_copy_bytes

    hist_prob_bytes = num_rows * _HIST_BINS * 8  # int64 Q16.48
    fb_p_draft_bytes = int(bs) * gamma * 4
    shard_sums_bytes = int(tp_size) * int(bs) * 2 * 8
    fb_bonus_bytes = int(bs) * 8

    ring_factor = (2.0 * (tp_size - 1) / tp_size) if tp_size > 1 else 0.0
    ag_factor = ((tp_size - 1) / tp_size) if tp_size > 1 else 0.0

    # 2x hist_prob AllReduce + fb_p_draft AllReduce + shard_sums AllGather + fb_bonus AllReduce
    skipped_coll_payload_bytes = (
        2 * hist_prob_bytes + fb_p_draft_bytes + shard_sums_bytes + fb_bonus_bytes
    )
    skipped_coll_wire_bytes = (
        ring_factor * (2 * hist_prob_bytes + fb_p_draft_bytes + fb_bonus_bytes)
        + ag_factor * shard_sums_bytes
    )

    copy_saved_us = (
        (logits_hbm_rw_bytes / (hbm_bw_gbps * 1e3)) if hbm_bw_gbps > 0 else 0.0
    )
    if tp_size > 1:
        # 5 skipped collectives minus 1 added 4-byte consensus AllReduce -> net 4 collective latencies
        coll_saved_us = 4.0 * pccl_latency_us + (
            skipped_coll_wire_bytes / (pccl_bw_gbps * 1e3) if pccl_bw_gbps > 0 else 0.0
        )
    else:
        coll_saved_us = 0.0
    kernel_saved_us = 5.0 * skipped_kernel_launch_us
    total_saved_us = copy_saved_us + coll_saved_us + kernel_saved_us
    return {
        "num_rows": float(num_rows),
        "logits_copy_mb": logits_copy_bytes / (1024.0 * 1024.0),
        "logits_hbm_rw_mb": logits_hbm_rw_bytes / (1024.0 * 1024.0),
        "hist_prob_2x_mb": (2.0 * hist_prob_bytes) / (1024.0 * 1024.0),
        "skipped_coll_payload_mb": skipped_coll_payload_bytes / (1024.0 * 1024.0),
        "skipped_coll_wire_mb": skipped_coll_wire_bytes / (1024.0 * 1024.0),
        "copy_saved_us": copy_saved_us,
        "coll_saved_us": coll_saved_us,
        "kernel_saved_us": kernel_saved_us,
        "total_saved_us": total_saved_us,
        "total_saved_ms": total_saved_us / 1e3,
    }


@cache_once
def _jit_sparse_q_module() -> Module:
    cflags = ["-O3", "--no-simt"] if is_sail() else ["-O3"]
    return load_jit(
        "ppu_sparse_q_spec_sample",
        cuda_files=["speculative/ppu_sparse_q_spec_sample.cuh"],
        cuda_wrappers=[
            (
                "sparse_q_spec_sample",
                "sglang::ppu_sparse_q_spec_sample::sparse_q_spec_sample",
            ),
        ],
        extra_cuda_cflags=cflags,
    )


@cache_once
def _jit_tp_cert_topk_module() -> Module:
    cflags = ["-O3", "--no-simt"] if is_sail() else ["-O3"]
    return load_jit(
        "ppu_tp_cert_topk_sample",
        cuda_files=["speculative/ppu_tp_cert_topk_sample.cuh"],
        cuda_wrappers=[
            (
                "local_online_softmax_top64",
                "sglang::ppu_tp_cert_topk_sample::local_online_softmax_top64",
            ),
            (
                "global_cert_topk_sparse_q_sample",
                "sglang::ppu_tp_cert_topk_sample::global_cert_topk_sparse_q_sample",
            ),
            (
                "global_cert_topk_sparse_q_sample_ex",
                "sglang::ppu_tp_cert_topk_sample::global_cert_topk_sparse_q_sample_ex",
            ),
            (
                "fb_coarse_hist",
                "sglang::ppu_tp_cert_topk_sample::fb_coarse_hist",
            ),
            (
                "fb_fine_hist",
                "sglang::ppu_tp_cert_topk_sample::fb_fine_hist",
            ),
            (
                "fb_resolve_tau_and_pdraft",
                "sglang::ppu_tp_cert_topk_sample::fb_resolve_tau_and_pdraft",
            ),
            (
                "fb_verify_and_shard_sums",
                "sglang::ppu_tp_cert_topk_sample::fb_verify_and_shard_sums",
            ),
            (
                "fb_winning_shard_sample",
                "sglang::ppu_tp_cert_topk_sample::fb_winning_shard_sample",
            ),
            (
                "fused_tier2_commit_accept",
                "sglang::ppu_tp_cert_topk_sample::fused_tier2_commit_accept",
            ),
        ],
        extra_cuda_cflags=cflags,
    )


def sparse_q_spec_sample_covered(
    *,
    candidates: torch.Tensor,
    target_probs: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
) -> bool:
    if not (
        candidates.is_cuda
        and target_probs.is_cuda
        and candidate_ids.is_cuda
        and q_rows.is_cuda
    ):
        return False
    if candidates.ndim != 2 or target_probs.ndim != 3:
        return False
    if candidate_ids.ndim != 3 or q_rows.ndim != 3:
        return False
    bs, block_size = candidates.shape
    gamma = block_size - 1
    k_q = int(candidate_ids.shape[2])
    return (
        bs >= 0
        and block_size >= 2
        and 1 <= k_q <= _MAX_KQ
        and target_probs.shape[0] == bs
        and target_probs.shape[1] == block_size
        and target_probs.shape[2] >= 1
        and candidate_ids.shape[0] == bs
        and candidate_ids.shape[1] == gamma
        and q_rows.shape == candidate_ids.shape
    )


def sparse_q_spec_sample(
    *,
    candidates: torch.Tensor,
    target_probs: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    accept_len_out: Optional[torch.Tensor] = None,
    bonus_out: Optional[torch.Tensor] = None,
    retrive_index: Optional[torch.Tensor] = None,
    predicts_out: Optional[torch.Tensor] = None,
    accept_index_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tier-1B Sparse-q exact speculative verification + single-pass CDF sampling.

    Reads `target_probs` strictly read-only (0 HBM writes to `target_probs`) and
    never materializes a dense `[B, gamma, V]` draft_probs matrix.
    """
    bs = int(candidates.shape[0])
    device = candidates.device

    if candidates.dtype != torch.int64:
        candidates = candidates.to(torch.int64)
    if target_probs.dtype != torch.float32:
        target_probs = target_probs.to(torch.float32)
    if candidate_ids.dtype != torch.int64:
        candidate_ids = candidate_ids.to(torch.int64)
    if q_rows.dtype != torch.float32:
        q_rows = q_rows.to(torch.float32)
    if uniform_samples.dtype != torch.float32:
        uniform_samples = uniform_samples.to(torch.float32)
    if uniform_samples_final.dtype != torch.float32:
        uniform_samples_final = uniform_samples_final.to(torch.float32)

    if accept_len_out is None:
        accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if bonus_out is None:
        bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)

    if bs == 0:
        return accept_len_out, bonus_out

    write_chain_out = (
        retrive_index is not None
        and predicts_out is not None
        and accept_index_out is not None
    )
    if write_chain_out:
        if retrive_index.dtype != torch.int64:
            retrive_index = retrive_index.to(torch.int64)
        ri = retrive_index
        pr = predicts_out
        ai = accept_index_out
    else:
        ri = candidates
        pr = accept_len_out
        ai = accept_len_out

    _jit_sparse_q_module().sparse_q_spec_sample(
        candidates,
        target_probs,
        candidate_ids,
        q_rows,
        uniform_samples,
        uniform_samples_final,
        accept_len_out,
        bonus_out,
        ri,
        pr,
        ai,
        bool(write_chain_out),
    )
    return accept_len_out, bonus_out


def local_online_softmax_top64(
    *,
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    valid_columns: int,
    vocab_start: int,
    block_size: int,
    packed_out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Tier-2 Kernel 2.1: 1-pass local online softmax + exact local Top-64."""
    num_rows = int(local_logits.shape[0])
    device = local_logits.device
    if packed_out is None:
        packed_out = torch.empty(
            (num_rows, _PACK_STRIDE), dtype=torch.int32, device=device
        )
    if num_rows == 0:
        return packed_out

    temps_1d = temperatures.reshape(-1)
    if temps_1d.dtype != torch.float32:
        temps_1d = temps_1d.to(torch.float32)
    top_ks_1d = top_ks.reshape(-1)
    if top_ks_1d.dtype != torch.int32:
        top_ks_1d = top_ks_1d.to(torch.int32)

    _jit_tp_cert_topk_module().local_online_softmax_top64(
        local_logits,
        temps_1d,
        top_ks_1d,
        packed_out,
        int(valid_columns),
        int(vocab_start),
        int(block_size),
    )
    return packed_out


def global_cert_topk_sparse_q_sample(
    *,
    gathered_pack: torch.Tensor,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    vocab_size: int,
    accept_len_out: Optional[torch.Tensor] = None,
    bonus_out: Optional[torch.Tensor] = None,
    fallback_mask_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tier-2 Kernel 2.2: Global Top-64 merge + exact certificate + Sparse-q accept."""
    bs = int(candidates.shape[0])
    device = candidates.device

    if accept_len_out is None:
        accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if bonus_out is None:
        bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    if fallback_mask_out is None:
        fallback_mask_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if bs == 0:
        return accept_len_out, bonus_out, fallback_mask_out

    if candidates.dtype != torch.int64:
        candidates = candidates.to(torch.int64)
    if candidate_ids.dtype != torch.int64:
        candidate_ids = candidate_ids.to(torch.int64)
    if q_rows.dtype != torch.float32:
        q_rows = q_rows.to(torch.float32)
    temps_1d = temperatures.reshape(-1)
    if temps_1d.dtype != torch.float32:
        temps_1d = temps_1d.to(torch.float32)
    top_ps_1d = top_ps.reshape(-1)
    if top_ps_1d.dtype != torch.float32:
        top_ps_1d = top_ps_1d.to(torch.float32)
    top_ks_1d = top_ks.reshape(-1)
    if top_ks_1d.dtype != torch.int32:
        top_ks_1d = top_ks_1d.to(torch.int32)
    if uniform_samples.dtype != torch.float32:
        uniform_samples = uniform_samples.to(torch.float32)
    if uniform_samples_final.dtype != torch.float32:
        uniform_samples_final = uniform_samples_final.to(torch.float32)

    _jit_tp_cert_topk_module().global_cert_topk_sparse_q_sample(
        gathered_pack,
        candidates,
        candidate_ids,
        q_rows,
        temps_1d,
        top_ps_1d,
        top_ks_1d,
        uniform_samples,
        uniform_samples_final,
        accept_len_out,
        bonus_out,
        fallback_mask_out,
        int(vocab_size),
    )
    return accept_len_out, bonus_out, fallback_mask_out


def global_cert_topk_sparse_q_sample_ex(
    *,
    gathered_pack: torch.Tensor,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    vocab_size: int,
    accept_len_out: Optional[torch.Tensor] = None,
    bonus_out: Optional[torch.Tensor] = None,
    fallback_mask_out: Optional[torch.Tensor] = None,
    row_M_out: Optional[torch.Tensor] = None,
    row_Z_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tier-2 Kernel 2.2_ex: Global Top-64 merge + cert + writes global (M, Z) per row."""
    bs, block_size = int(candidates.shape[0]), int(candidates.shape[1])
    num_rows = bs * block_size
    device = candidates.device

    if accept_len_out is None:
        accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if bonus_out is None:
        bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    if fallback_mask_out is None:
        fallback_mask_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if row_M_out is None:
        row_M_out = torch.empty((num_rows,), dtype=torch.float32, device=device)
    if row_Z_out is None:
        row_Z_out = torch.empty((num_rows,), dtype=torch.float32, device=device)
    if bs == 0:
        return accept_len_out, bonus_out, fallback_mask_out, row_M_out, row_Z_out

    if candidates.dtype != torch.int64:
        candidates = candidates.to(torch.int64)
    if candidate_ids.dtype != torch.int64:
        candidate_ids = candidate_ids.to(torch.int64)
    if q_rows.dtype != torch.float32:
        q_rows = q_rows.to(torch.float32)
    temps_1d = temperatures.reshape(-1)
    if temps_1d.dtype != torch.float32:
        temps_1d = temps_1d.to(torch.float32)
    top_ps_1d = top_ps.reshape(-1)
    if top_ps_1d.dtype != torch.float32:
        top_ps_1d = top_ps_1d.to(torch.float32)
    top_ks_1d = top_ks.reshape(-1)
    if top_ks_1d.dtype != torch.int32:
        top_ks_1d = top_ks_1d.to(torch.int32)
    if uniform_samples.dtype != torch.float32:
        uniform_samples = uniform_samples.to(torch.float32)
    if uniform_samples_final.dtype != torch.float32:
        uniform_samples_final = uniform_samples_final.to(torch.float32)

    _jit_tp_cert_topk_module().global_cert_topk_sparse_q_sample_ex(
        gathered_pack,
        candidates,
        candidate_ids,
        q_rows,
        temps_1d,
        top_ps_1d,
        top_ks_1d,
        uniform_samples,
        uniform_samples_final,
        accept_len_out,
        bonus_out,
        fallback_mask_out,
        row_M_out,
        row_Z_out,
        int(vocab_size),
    )
    return accept_len_out, bonus_out, fallback_mask_out, row_M_out, row_Z_out


def fb_coarse_hist(
    *,
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    fallback_mask: torch.Tensor,
    row_M: torch.Tensor,
    row_Z: torch.Tensor,
    hist_prob: torch.Tensor,
    valid_columns: int,
    block_size: int,
) -> torch.Tensor:
    """Tier-2 Kernel 2.3a: Coarse 256-bin radix probability histogram."""
    if int(local_logits.shape[0]) == 0:
        return hist_prob
    _jit_tp_cert_topk_module().fb_coarse_hist(
        local_logits,
        temperatures.reshape(-1),
        top_ps.reshape(-1),
        fallback_mask,
        row_M,
        row_Z,
        hist_prob,
        int(valid_columns),
        int(block_size),
    )
    return hist_prob


def fb_fine_hist(
    *,
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    fallback_mask: torch.Tensor,
    row_M: torch.Tensor,
    row_Z: torch.Tensor,
    hist_prob: torch.Tensor,
    fb_coarse_bin: torch.Tensor,
    fb_cum_above: torch.Tensor,
    valid_columns: int,
    block_size: int,
) -> torch.Tensor:
    """Tier-2 Kernel 2.3b: Resolve coarse cutoff c* and build fine 256-bin histogram."""
    if int(local_logits.shape[0]) == 0:
        return hist_prob
    _jit_tp_cert_topk_module().fb_fine_hist(
        local_logits,
        temperatures.reshape(-1),
        top_ps.reshape(-1),
        fallback_mask,
        row_M,
        row_Z,
        hist_prob,
        fb_coarse_bin,
        fb_cum_above,
        int(valid_columns),
        int(block_size),
    )
    return hist_prob


def fb_resolve_tau_and_pdraft(
    *,
    local_logits: torch.Tensor,
    candidates: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    fallback_mask: torch.Tensor,
    row_M: torch.Tensor,
    row_Z: torch.Tensor,
    hist_prob: torch.Tensor,
    fb_coarse_bin: torch.Tensor,
    fb_cum_above: torch.Tensor,
    fb_tau_u16: torch.Tensor,
    fb_z_filt: torch.Tensor,
    fb_p_draft: torch.Tensor,
    valid_columns: int,
    vocab_start: int,
    block_size: int,
) -> None:
    """Tier-2 Kernel 2.4: Resolve exact tau_u16/Z_filt, zero hist_prob, compute local p_draft."""
    if int(local_logits.shape[0]) == 0:
        return
    _jit_tp_cert_topk_module().fb_resolve_tau_and_pdraft(
        local_logits,
        candidates,
        temperatures.reshape(-1),
        top_ps.reshape(-1),
        fallback_mask,
        row_M,
        row_Z,
        hist_prob,
        fb_coarse_bin,
        fb_cum_above,
        fb_tau_u16,
        fb_z_filt,
        fb_p_draft,
        int(valid_columns),
        int(vocab_start),
        int(block_size),
    )


def fb_verify_and_shard_sums(
    *,
    local_logits: torch.Tensor,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    uniform_samples: torch.Tensor,
    fallback_mask: torch.Tensor,
    row_M: torch.Tensor,
    fb_tau_u16: torch.Tensor,
    fb_z_filt: torch.Tensor,
    fb_p_draft: torch.Tensor,
    fb_accept_len: torch.Tensor,
    local_shard_sums: torch.Tensor,
    valid_columns: int,
    vocab_start: int,
    block_size: int,
) -> None:
    """Tier-2 Kernel 2.5: Exact verification + FP64 per-shard (res_sum, p_sum)."""
    if int(candidates.shape[0]) == 0:
        return
    _jit_tp_cert_topk_module().fb_verify_and_shard_sums(
        local_logits,
        candidates,
        candidate_ids,
        q_rows,
        temperatures.reshape(-1),
        uniform_samples,
        fallback_mask,
        row_M,
        fb_tau_u16,
        fb_z_filt,
        fb_p_draft,
        fb_accept_len,
        local_shard_sums,
        int(valid_columns),
        int(vocab_start),
        int(block_size),
    )


def fb_winning_shard_sample(
    *,
    local_logits: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures: torch.Tensor,
    uniform_final: torch.Tensor,
    fallback_mask: torch.Tensor,
    row_M: torch.Tensor,
    fb_tau_u16: torch.Tensor,
    fb_z_filt: torch.Tensor,
    fb_accept_len: torch.Tensor,
    gathered_shard_sums: torch.Tensor,
    local_fb_bonus: torch.Tensor,
    valid_columns: int,
    vocab_start: int,
    block_size: int,
    my_tp_rank: int,
) -> None:
    """Tier-2 Kernel 2.6: Deterministic winning-rank FP64 CDF bonus/residual sample."""
    if int(candidate_ids.shape[0]) == 0:
        return
    _jit_tp_cert_topk_module().fb_winning_shard_sample(
        local_logits,
        candidate_ids,
        q_rows,
        temperatures.reshape(-1),
        uniform_final,
        fallback_mask,
        row_M,
        fb_tau_u16,
        fb_z_filt,
        fb_accept_len,
        gathered_shard_sums,
        local_fb_bonus,
        int(valid_columns),
        int(vocab_start),
        int(block_size),
        int(my_tp_rank),
    )


def fused_tier2_commit_accept(
    *,
    fallback_mask: torch.Tensor,
    cert_accept_len: torch.Tensor,
    cert_bonus: torch.Tensor,
    fb_accept_len: torch.Tensor,
    fb_bonus: torch.Tensor,
    candidates: torch.Tensor,
    accept_len_out: torch.Tensor,
    commit_lens_out: torch.Tensor,
    bonus_out: torch.Tensor,
    out_tokens_out: torch.Tensor,
    prefix_lens: Optional[torch.Tensor] = None,
    new_seq_lens_out: Optional[torch.Tensor] = None,
) -> None:
    """Tier-2 Kernel 2.7: Fused merge of certified vs fallback + commit outputs."""
    if int(candidates.shape[0]) == 0:
        return
    write_new_seq_lens = prefix_lens is not None and new_seq_lens_out is not None
    pref = prefix_lens if write_new_seq_lens else bonus_out
    nsl = new_seq_lens_out if write_new_seq_lens else bonus_out
    _jit_tp_cert_topk_module().fused_tier2_commit_accept(
        fallback_mask,
        cert_accept_len,
        cert_bonus,
        fb_accept_len,
        fb_bonus,
        candidates,
        pref,
        accept_len_out,
        commit_lens_out,
        bonus_out,
        out_tokens_out,
        nsl,
        bool(write_new_seq_lens),
    )


# ---------------------------------------------------------------------------
# Collective helpers (strictly in-place, CUDA-graph-capture safe, TP1..16)
# ---------------------------------------------------------------------------
def _tp_world_size(group: Any) -> int:
    if group is None:
        return 1
    if hasattr(group, "world_size"):
        return int(group.world_size)
    return int(dist.get_world_size(group))


def _tp_rank_in_group(group: Any) -> int:
    if group is None:
        return 0
    if hasattr(group, "rank_in_group"):
        return int(group.rank_in_group)
    return int(dist.get_rank(group))


def _tp_device_group(group: Any) -> Any:
    if group is None:
        return None
    dev_group = getattr(group, "device_group", None)
    if dev_group is not None:
        return dev_group
    if isinstance(group, dist.ProcessGroup):
        return group
    return None


def _tp_global_src(group: Any, local_src: int = 0) -> int:
    ranks = getattr(group, "ranks", None)
    if ranks is not None:
        return int(ranks[local_src])
    dev_group = _tp_device_group(group)
    if dev_group is not None and hasattr(dist, "get_global_rank"):
        return int(dist.get_global_rank(dev_group, local_src))
    return int(local_src)


def _tp_broadcast_inplace(group: Any, tensor: torch.Tensor, src: int = 0) -> None:
    if _tp_world_size(group) <= 1:
        return
    dev_group = _tp_device_group(group)
    if dev_group is not None and dist.is_initialized():
        dist.broadcast(tensor, src=_tp_global_src(group, src), group=dev_group)
        return
    group.broadcast(tensor, src=src)


def _tp_all_gather_into_tensor(
    group: Any, output: torch.Tensor, input_tensor: torch.Tensor
) -> None:
    if _tp_world_size(group) <= 1:
        if output.data_ptr() != input_tensor.data_ptr():
            output.view(-1).copy_(input_tensor.view(-1))
        return
    dev_group = _tp_device_group(group)
    if dev_group is not None and dist.is_initialized():
        dist.all_gather_into_tensor(
            output.view(-1), input_tensor.view(-1), group=dev_group
        )
        return
    group.all_gather_into_tensor(output.view(-1), input_tensor.view(-1))


def _tp_all_gather_last_dim(group: Any, tensor: torch.Tensor) -> torch.Tensor:
    tp_size = _tp_world_size(group)
    if tp_size <= 1:
        return tensor
    if hasattr(group, "all_gather"):
        return group.all_gather(tensor, dim=-1)
    contig = tensor.contiguous()
    gathered = torch.empty(
        (tp_size, *contig.shape), dtype=contig.dtype, device=contig.device
    )
    _tp_all_gather_into_tensor(group, gathered, contig)
    ndim = contig.ndim
    perm = list(range(1, ndim)) + [0, ndim]
    return gathered.permute(*perm).reshape(
        *contig.shape[:-1], tp_size * contig.shape[-1]
    )


def _tp_all_reduce_sum_inplace(group: Any, tensor: torch.Tensor) -> None:
    if _tp_world_size(group) <= 1:
        return
    dev_group = _tp_device_group(group)
    if dev_group is not None and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=dev_group)
        return
    res = group.all_reduce(tensor)
    if res is not None and res.data_ptr() != tensor.data_ptr():
        tensor.copy_(res)


def _tp_all_reduce_min_inplace(group: Any, tensor: torch.Tensor) -> None:
    tp_size = _tp_world_size(group)
    if tp_size <= 1:
        return
    dev_group = _tp_device_group(group)
    if dev_group is not None and dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN, group=dev_group)
        return
    if hasattr(group, "all_reduce_min"):
        res = group.all_reduce_min(tensor)
        if res is not None and res.data_ptr() != tensor.data_ptr():
            tensor.copy_(res)
        return
    flat = tensor.reshape(-1)
    n = int(flat.numel())
    gathered = torch.empty((tp_size, n), dtype=tensor.dtype, device=tensor.device)
    _tp_all_gather_into_tensor(group, gathered, flat)
    rows = gathered.tolist()
    mins = [min(rows[r][i] for r in range(tp_size)) for i in range(n)]
    flat.copy_(torch.tensor(mins, dtype=tensor.dtype, device=tensor.device))


class Tier2Workspace:
    """Tiny reusable static buffers for Tier-2 TP Certified Top-64 (~1.9 MB @ 88/DP)."""

    def __init__(self) -> None:
        self.cap_rows: int = 0
        self.cap_bs: int = 0
        self.tp_size: int = 0
        self.device: Optional[torch.device] = None
        self.local_pack: Optional[torch.Tensor] = None
        self.gathered_pack: Optional[torch.Tensor] = None
        self.fallback_mask: Optional[torch.Tensor] = None

    def ensure(
        self, *, num_rows: int, bs: int, tp_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = _canonical_device(device)
        if (
            self.local_pack is None
            or self.cap_rows < num_rows
            or self.tp_size != tp_size
            or self.device != dev
        ):
            self.cap_rows = max(num_rows, self.cap_rows)
            self.tp_size = tp_size
            self.device = dev
            self.local_pack = torch.empty(
                (self.cap_rows, _PACK_STRIDE), dtype=torch.int32, device=dev
            )
            self.gathered_pack = (
                torch.empty(
                    (tp_size, self.cap_rows, _PACK_STRIDE),
                    dtype=torch.int32,
                    device=dev,
                )
                if tp_size > 1
                else None
            )
        if self.fallback_mask is None or self.cap_bs < bs or self.device != dev:
            self.cap_bs = max(bs, self.cap_bs)
            self.fallback_mask = torch.empty(
                (self.cap_bs,), dtype=torch.int32, device=dev
            )

        local_view = self.local_pack[:num_rows]
        if tp_size > 1:
            assert self.gathered_pack is not None
            # Contiguous [tp_size, num_rows, 132] slice inside flat backing storage.
            gathered_view = self.gathered_pack.view(-1)[
                : tp_size * num_rows * _PACK_STRIDE
            ].view(tp_size, num_rows, _PACK_STRIDE)
        else:
            gathered_view = local_view.unsqueeze(0)
        return local_view, gathered_view, self.fallback_mask[:bs]


def _is_deterministic_inference() -> bool:
    try:
        from sglang.srt.runtime_context import get_exec

        return bool(
            getattr(
                getattr(get_exec(), "deterministic", None),
                "enable_deterministic_inference",
                False,
            )
        )
    except (RuntimeError, ValueError, LookupError):
        return False


def can_use_tier2_certified_sampling(
    *,
    local_logits: torch.Tensor,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info: Any,
    lm_head: Any,
    tp_size: int,
    return_logprob: bool,
    has_grammar: bool,
    has_beam_tail: bool,
    simulate_real_draft_token: bool,
    reqs: Optional[Any] = None,
    max_top_k: Optional[int] = None,
    nosync: Optional[bool] = None,
) -> bool:
    """Strict CPU-only safety gate for Tier-2 TP Certified Top-64 + Sparse-q sampling."""
    if not tier2_tp_cert_topk_enabled():
        return False
    if return_logprob or has_grammar or has_beam_tail or simulate_real_draft_token:
        return False
    if sampling_info is None:
        return False
    use_nosync = tier2_nosync_enabled() if nosync is None else bool(nosync)
    allowed_dtypes = (
        (torch.bfloat16, torch.float16)
        if use_nosync
        else (torch.bfloat16, torch.float16, torch.float32)
    )
    if not (
        local_logits.is_cuda
        and local_logits.ndim == 2
        and local_logits.stride(1) == 1
        and local_logits.dtype in allowed_dtypes
    ):
        return False
    bs, block_size = candidates.shape
    gamma = block_size - 1
    if not (
        bs > 0
        and 2 <= block_size <= _MAX_BLOCK_SIZE
        and int(local_logits.shape[0]) == bs * block_size
        and 1 <= tp_size <= _MAX_TP_SIZE
        and candidate_ids.ndim == 3
        and candidate_ids.shape[0] == bs
        and candidate_ids.shape[1] == gamma
        and 1 <= int(candidate_ids.shape[2]) <= _MAX_KQ
        and q_rows.shape == candidate_ids.shape
    ):
        return False
    shard = getattr(lm_head, "shard_indices", None)
    if shard is None or int(getattr(shard, "num_added_elements", 0)) != 0:
        return False
    if int(shard.num_org_elements) > int(local_logits.shape[1]):
        return False

    # Require no logit adjustments, grammar masks, min_p, or sampling masks.
    if (
        getattr(sampling_info, "has_custom_logit_processor", False)
        or getattr(sampling_info, "grammar_mask", None) is not None
        or getattr(sampling_info, "logit_bias", None) is not None
        or getattr(sampling_info, "acc_additive_penalties", None) is not None
        or getattr(sampling_info, "acc_scaling_penalties", None) is not None
        or getattr(sampling_info, "acc_linear_penalties", None) is not None
        or (
            getattr(sampling_info, "penalizer_orchestrator", None) is not None
            and sampling_info.penalizer_orchestrator.is_required
        )
        or getattr(sampling_info, "sampling_mask_batch_indices", None) is not None
        or getattr(sampling_info, "sampling_support_logprobs_capture_indices", None)
        is not None
        or bool(getattr(sampling_info, "need_min_p_sampling", False))
        or bool(getattr(sampling_info, "has_watermark_candidates", False))
        or getattr(sampling_info, "sampling_seed", None) is not None
        or _is_deterministic_inference()
    ):
        return False

    # Skip Tier-2 when neither top_p nor top_k is active (pure temp>0, top_p=1.0
    # across full vocab would almost never certify in top-64; go straight to Tier-1B).
    need_top_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    need_top_k = bool(getattr(sampling_info, "need_top_k_sampling", False))
    if not need_top_p and not need_top_k:
        return False

    # Tier-2 zero-sync radix fallback handles top_k <= 64 (certified in K2.2)
    # and top_k <= 0 / top_k >= vocab_size (full-vocab top_p / softmax), but NOT
    # intermediate 64 < top_k < vocab_size. Check strictly on CPU (ZERO .item()!).
    if use_nosync and need_top_k:
        vocab_size = int(
            getattr(lm_head, "org_vocab_size", 0)
            or getattr(sampling_info, "vocab_size", 0)
        )
        if vocab_size <= 0:
            return False
        if reqs:
            for r in reqs:
                sp = getattr(r, "sampling_params", None)
                if sp is None:
                    return False
                tk = int(sp.top_k)
                if 64 < tk < vocab_size:
                    return False
        else:
            top_ks_cpu = getattr(sampling_info, "top_ks_cpu", None)
            if top_ks_cpu is None:
                raw_top_ks = getattr(sampling_info, "top_ks", None)
                if (
                    isinstance(raw_top_ks, torch.Tensor)
                    and raw_top_ks.device.type == "cpu"
                ):
                    top_ks_cpu = raw_top_ks
            resolved_max_top_k = (
                max_top_k
                if max_top_k is not None
                else getattr(sampling_info, "max_top_k", None)
            )
            if top_ks_cpu is not None:
                for tk_val in top_ks_cpu.reshape(-1).tolist():
                    tk = int(tk_val)
                    if 64 < tk < vocab_size:
                        return False
            elif resolved_max_top_k is not None:
                if int(resolved_max_top_k) > 64:
                    return False
            else:
                # No CPU-side top_k metadata available: safely bail to Tier-1B.
                return False

    return True


def tp_certified_topk_selector_accept(
    *,
    local_logits: torch.Tensor,
    vocab_start: int,
    valid_columns: int,
    vocab_size: int,
    group: Any,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info: Any,
    workspace: Optional[Tier2Workspace] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    return_fallback_count: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor] | Tuple[torch.Tensor, torch.Tensor, int]:
    """End-to-end Tier-2 TP Certified Top-64 + Sparse-q verification with exact fallback.

    100% mathematically exact:
      - Fast path (>99% of real traffic): ZERO full-vocab AllGather, ZERO FP32
        shared_logits buffer, ZERO HBM target_probs allocation.
      - Rare fallback path (<1% uncertified sequences): gathers ONLY the `m`
        uncertified sequences' rows (`m * block_size`) across `group` and runs
        exact `build_speculative_verify_target_probs` + Tier-1B Sparse-q inside
        `borrow_graph_pool`, using the identical `uniform_samples` and
        `uniform_samples_final`.
      - Deadlock-free across TP ranks: `fallback_mask` depends ONLY on
        bitwise-identical gathered `(m_r, Z_r, top64)` and sampling params
        (zero dependence on RNG).
    """
    from sglang.srt.speculative.dflash_utils import (
        build_speculative_verify_target_probs,
    )

    bs, block_size = candidates.shape
    gamma = block_size - 1
    num_rows = bs * block_size
    device = local_logits.device
    tp_size = _tp_world_size(group)

    if uniform_samples is None:
        uniform_samples = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    if uniform_samples_final is None:
        uniform_samples_final = torch.rand((bs,), dtype=torch.float32, device=device)

    if workspace is None:
        workspace = Tier2Workspace()
    local_pack, gathered_pack, fallback_mask = workspace.ensure(
        num_rows=num_rows, bs=bs, tp_size=tp_size, device=device
    )

    # 1. Kernel 2.1: 1-pass local online softmax + exact local Top-64.
    local_online_softmax_top64(
        local_logits=local_logits,
        temperatures=sampling_info.temperatures,
        top_ks=sampling_info.top_ks,
        valid_columns=valid_columns,
        vocab_start=vocab_start,
        block_size=block_size,
        packed_out=local_pack,
    )

    # 2. Tiny single collective (~232 KB/rank -> ~1.86 MB total @ 88/DP).
    if tp_size > 1:
        _tp_all_gather_into_tensor(group, gathered_pack, local_pack)

    # 3. Kernel 2.2: Global Top-64 merge + exact certificate + SMEM Sparse-q accept.
    accept_len = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)
    global_cert_topk_sparse_q_sample(
        gathered_pack=gathered_pack,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=sampling_info.temperatures,
        top_ps=sampling_info.top_ps,
        top_ks=sampling_info.top_ks,
        uniform_samples=uniform_samples,
        uniform_samples_final=uniform_samples_final,
        vocab_size=vocab_size,
        accept_len_out=accept_len,
        bonus_out=bonus,
        fallback_mask_out=fallback_mask,
    )

    # 4. Exact fallback for any uncertified sequences (100% deterministic across TP).
    fallback_count = int(fallback_mask.sum().item())
    if fallback_count > 0:
        fb_seq_idx = torch.nonzero(fallback_mask, as_tuple=False).reshape(-1)
        m = int(fb_seq_idx.shape[0])
        fb_accept_len = torch.empty((m,), dtype=torch.int32, device=device)
        fb_bonus = torch.empty((m,), dtype=torch.int64, device=device)

        fb_candidates = candidates.index_select(0, fb_seq_idx)
        fb_cand_ids = candidate_ids.index_select(0, fb_seq_idx)
        fb_q_rows = q_rows.index_select(0, fb_seq_idx)
        fb_uni = uniform_samples.index_select(0, fb_seq_idx)
        fb_uni_final = uniform_samples_final.index_select(0, fb_seq_idx)

        fb_temps = sampling_info.temperatures.index_select(0, fb_seq_idx).reshape(-1)
        # Normalize raw T <= 0 rows in fallback to T=1.0, top_k=1 (SGLang greedy convention).
        raw_greedy = fb_temps <= 0.0
        fb_top_ks = sampling_info.top_ks.index_select(0, fb_seq_idx).reshape(-1)
        fb_top_ps = sampling_info.top_ps.index_select(0, fb_seq_idx).reshape(-1)
        if bool(raw_greedy.any().item()):
            fb_temps = torch.where(raw_greedy, torch.ones_like(fb_temps), fb_temps)
            fb_top_ks = torch.where(raw_greedy, torch.ones_like(fb_top_ks), fb_top_ks)

        fb_info = SimpleNamespace(
            temperatures=fb_temps.reshape(m, 1),
            top_ps=fb_top_ps.reshape(m),
            top_ks=fb_top_ks.reshape(m),
            need_top_k_sampling=bool(
                getattr(sampling_info, "need_top_k_sampling", False)
                or bool(raw_greedy.any().item())
            ),
            need_top_p_sampling=bool(
                getattr(sampling_info, "need_top_p_sampling", False)
            ),
        )

        # Keep the TP collective outside borrow_graph_pool so PCCL/NCCL never
        # touches borrowed CUDA-graph pool extents; all FP32 full-vocab
        # temporaries live strictly inside borrow_graph_pool and are freed
        # before exiting.
        fb_local = (
            local_logits.view(bs, block_size, -1)
            .index_select(0, fb_seq_idx)
            .reshape(m * block_size, -1)
            .contiguous()
        )
        if tp_size > 1:
            fb_gathered = _tp_all_gather_last_dim(group, fb_local)[:, :vocab_size]
        else:
            fb_gathered = fb_local[:, :vocab_size]
        del fb_local

        with borrow_graph_pool(user="DFLASH Tier2 fallback"):
            fb_logits_f32 = (
                fb_gathered.clone()
                if fb_gathered.dtype == torch.float32
                else fb_gathered.float()
            )
            del fb_gathered

            if not fb_info.need_top_k_sampling and not fb_info.need_top_p_sampling:
                expanded_t = torch.repeat_interleave(
                    fb_info.temperatures, block_size, dim=0
                )
                fb_logits_f32.div_(expanded_t)
                del expanded_t
                fb_target_probs = torch.softmax(fb_logits_f32, dim=-1).view(
                    m, block_size, -1
                )
            else:
                fb_target_probs = build_speculative_verify_target_probs(
                    next_token_logits=fb_logits_f32,
                    sampling_info=fb_info,
                    draft_token_num=block_size,
                    bs=m,
                    max_top_k=None,
                    uniform_top_k_value=None,
                    inplace_logits=True,
                )
            del fb_logits_f32

            sparse_q_spec_sample(
                candidates=fb_candidates,
                target_probs=fb_target_probs,
                candidate_ids=fb_cand_ids,
                q_rows=fb_q_rows,
                uniform_samples=fb_uni,
                uniform_samples_final=fb_uni_final,
                accept_len_out=fb_accept_len,
                bonus_out=fb_bonus,
            )
            del fb_target_probs

        accept_len.index_copy_(0, fb_seq_idx, fb_accept_len)
        bonus.index_copy_(0, fb_seq_idx, fb_bonus)

    if return_fallback_count:
        return accept_len, bonus, fallback_count
    return accept_len, bonus


# ============================================================================
# Tier-2: Zero-Sync, 100% Mathematically Exact Tier-2 Sampler + Graph Runner
# ============================================================================
class Tier2NoSyncWorkspace:
    """Reusable static workspace for zero-sync Tier-2 (K2.1..K2.7).

    CRITICAL INVARIANT: `hist_prob` is zero-initialized ONCE at allocation and
    K2.4 (`fb_resolve_tau_and_pdraft`) permanently zeroes every active fallback
    row before exiting, so inactive/subsequent steps need ZERO memset.
    """

    def __init__(self) -> None:
        self.cap_bs: int = 0
        self.cap_block_size: int = 0
        self.cap_rows: int = 0
        self.tp_size: int = 0
        self.device: Optional[torch.device] = None

        self.local_pack: Optional[torch.Tensor] = None
        self.gathered_pack: Optional[torch.Tensor] = None
        self.fallback_mask: Optional[torch.Tensor] = None
        self.cert_accept_len: Optional[torch.Tensor] = None
        self.cert_bonus: Optional[torch.Tensor] = None
        self.row_M: Optional[torch.Tensor] = None
        self.row_Z: Optional[torch.Tensor] = None
        self.hist_prob: Optional[torch.Tensor] = None
        self.fb_coarse_bin: Optional[torch.Tensor] = None
        self.fb_cum_above: Optional[torch.Tensor] = None
        self.fb_tau_u16: Optional[torch.Tensor] = None
        self.fb_z_filt: Optional[torch.Tensor] = None
        self.fb_p_draft: Optional[torch.Tensor] = None
        self.fb_accept_len: Optional[torch.Tensor] = None
        self.local_shard_sums: Optional[torch.Tensor] = None
        self.gathered_shard_sums: Optional[torch.Tensor] = None
        self.local_fb_bonus: Optional[torch.Tensor] = None
        self.uniforms_packed: Optional[torch.Tensor] = None
        self.fb_nonzero: Optional[torch.Tensor] = None
        self.any_fallback_dev: Optional[torch.Tensor] = None
        self.any_fallback_host: Optional[torch.Tensor] = None
        self.cert_done_event: Optional[torch.cuda.Event] = None

    def ensure(
        self,
        *,
        bs: int,
        block_size: int,
        tp_size: int,
        device: torch.device,
        enable_consensus: bool = False,
    ) -> dict[str, torch.Tensor]:
        dev = _canonical_device(device)
        num_rows = bs * block_size
        gamma = block_size - 1
        dev_changed = self.device is None or self.device != dev
        need_alloc = (
            self.local_pack is None
            or self.cap_bs < bs
            or self.cap_block_size < block_size
            or self.cap_rows < num_rows
            or self.tp_size != tp_size
            or dev_changed
        )
        if need_alloc:
            self.cap_bs = max(bs, self.cap_bs)
            self.cap_block_size = max(block_size, self.cap_block_size)
            self.cap_rows = max(num_rows, self.cap_bs * self.cap_block_size)
            cap_gamma = max(1, self.cap_block_size - 1)
            self.tp_size = tp_size
            self.device = dev

            # Zero-initialized once so padded [bs:cap_bs] slots never carry garbage
            # when split zero-copy K2.1 writes only live [:num_rows].
            self.local_pack = torch.zeros(
                (self.cap_rows, _PACK_STRIDE), dtype=torch.int32, device=dev
            )
            self.gathered_pack = (
                torch.zeros(
                    (tp_size, self.cap_rows, _PACK_STRIDE),
                    dtype=torch.int32,
                    device=dev,
                )
                if tp_size > 1
                else None
            )
            self.fallback_mask = torch.zeros(
                (self.cap_bs,), dtype=torch.int32, device=dev
            )
            self.cert_accept_len = torch.zeros(
                (self.cap_bs,), dtype=torch.int32, device=dev
            )
            self.cert_bonus = torch.zeros((self.cap_bs,), dtype=torch.int64, device=dev)
            self.row_M = torch.zeros((self.cap_rows,), dtype=torch.float32, device=dev)
            self.row_Z = torch.zeros((self.cap_rows,), dtype=torch.float32, device=dev)
            # Zeroed ONCE at allocation; K2.4 maintains permanent-zero invariant.
            # Stored as Q16.48 int64 fixed-point so TP AllReduce(SUM) is 100%
            # bitwise identical across all TP ranks (no FP32 non-associativity).
            self.hist_prob = torch.zeros(
                (self.cap_rows, _HIST_BINS), dtype=torch.int64, device=dev
            )
            self.fb_coarse_bin = torch.zeros(
                (self.cap_rows,), dtype=torch.int32, device=dev
            )
            self.fb_cum_above = torch.zeros(
                (self.cap_rows,), dtype=torch.int64, device=dev
            )
            self.fb_tau_u16 = torch.zeros(
                (self.cap_rows,), dtype=torch.int32, device=dev
            )
            self.fb_z_filt = torch.zeros(
                (self.cap_rows,), dtype=torch.float32, device=dev
            )
            self.fb_p_draft = torch.zeros(
                (self.cap_bs * cap_gamma,), dtype=torch.float32, device=dev
            )
            self.fb_accept_len = torch.zeros(
                (self.cap_bs,), dtype=torch.int32, device=dev
            )
            self.local_shard_sums = torch.zeros(
                (self.cap_bs, 2), dtype=torch.float64, device=dev
            )
            self.gathered_shard_sums = (
                torch.zeros((tp_size, self.cap_bs, 2), dtype=torch.float64, device=dev)
                if tp_size > 1
                else None
            )
            self.local_fb_bonus = torch.zeros(
                (self.cap_bs,), dtype=torch.int64, device=dev
            )
            self.uniforms_packed = torch.zeros(
                (self.cap_bs * self.cap_block_size,), dtype=torch.float32, device=dev
            )
            # Reset size/device-dependent lazy consensus buffers when resizing/moving.
            self.fb_nonzero = None
            if dev_changed:
                self.any_fallback_dev = None
                self.any_fallback_host = None
                self.cert_done_event = None

        # Lazily allocate consensus pinned memory & CUDA event ONLY when needed
        # (avoids unnecessary pinned allocations/events in default 'off' / 'zerocopy').
        if enable_consensus:
            if (
                self.fb_nonzero is None
                or int(self.fb_nonzero.shape[0]) < self.cap_bs
                or _canonical_device(self.fb_nonzero.device) != dev
            ):
                self.fb_nonzero = torch.zeros(
                    (self.cap_bs,), dtype=torch.bool, device=dev
                )
            if (
                self.any_fallback_dev is None
                or _canonical_device(self.any_fallback_dev.device) != dev
            ):
                self.any_fallback_dev = torch.zeros((1,), dtype=torch.int32, device=dev)
            if self.any_fallback_host is None:
                self.any_fallback_host = torch.zeros(
                    (1,),
                    dtype=torch.int32,
                    device="cpu",
                    pin_memory=(dev.type == "cuda"),
                )
            if self.cert_done_event is None and dev.type == "cuda":
                self.cert_done_event = torch.cuda.Event(enable_timing=False)

        assert self.local_pack is not None
        assert self.fallback_mask is not None
        assert self.cert_accept_len is not None
        assert self.cert_bonus is not None
        assert self.row_M is not None
        assert self.row_Z is not None
        assert self.hist_prob is not None
        assert self.fb_coarse_bin is not None
        assert self.fb_cum_above is not None
        assert self.fb_tau_u16 is not None
        assert self.fb_z_filt is not None
        assert self.fb_p_draft is not None
        assert self.fb_accept_len is not None
        assert self.local_shard_sums is not None
        assert self.local_fb_bonus is not None
        assert self.uniforms_packed is not None

        local_pack = self.local_pack[:num_rows]
        if tp_size > 1:
            assert self.gathered_pack is not None
            assert self.gathered_shard_sums is not None
            gathered_pack = self.gathered_pack.view(-1)[
                : tp_size * num_rows * _PACK_STRIDE
            ].view(tp_size, num_rows, _PACK_STRIDE)
            gathered_shard_sums = self.gathered_shard_sums.view(-1)[
                : tp_size * bs * 2
            ].view(tp_size, bs, 2)
        else:
            gathered_pack = local_pack.unsqueeze(0)
            gathered_shard_sums = self.local_shard_sums[:bs].unsqueeze(0)

        out: dict[str, torch.Tensor] = {
            "local_pack": local_pack,
            "gathered_pack": gathered_pack,
            "fallback_mask": self.fallback_mask[:bs],
            "cert_accept_len": self.cert_accept_len[:bs],
            "cert_bonus": self.cert_bonus[:bs],
            "row_M": self.row_M[:num_rows],
            "row_Z": self.row_Z[:num_rows],
            "hist_prob": self.hist_prob[:num_rows],
            "fb_coarse_bin": self.fb_coarse_bin[:num_rows],
            "fb_cum_above": self.fb_cum_above[:num_rows],
            "fb_tau_u16": self.fb_tau_u16[:num_rows],
            "fb_z_filt": self.fb_z_filt[:num_rows],
            "fb_p_draft": self.fb_p_draft[: bs * gamma].view(bs, gamma),
            "fb_accept_len": self.fb_accept_len[:bs],
            "local_shard_sums": self.local_shard_sums[:bs],
            "gathered_shard_sums": gathered_shard_sums,
            "local_fb_bonus": self.local_fb_bonus[:bs],
            "uniforms_packed": self.uniforms_packed[: bs * block_size].view(
                bs, block_size
            ),
        }
        if enable_consensus:
            assert self.fb_nonzero is not None
            assert self.any_fallback_dev is not None
            assert self.any_fallback_host is not None
            out["fb_nonzero"] = self.fb_nonzero[:bs]
            out["any_fallback_dev"] = self.any_fallback_dev
            out["any_fallback_host"] = self.any_fallback_host
        return out


def _run_tier2_cert_core(
    *,
    local_logits: Optional[torch.Tensor],
    vocab_start: int,
    valid_columns: int,
    vocab_size: int,
    group: Any,
    tp_size: int,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures_1d: torch.Tensor,
    top_ps_1d: torch.Tensor,
    top_ks_1d: torch.Tensor,
    views: dict[str, torch.Tensor],
    block_size: int,
    draw_uniforms: bool,
    broadcast_uniforms: bool,
    run_k21: bool = True,
) -> None:
    """Zero-allocation, CUDA-graph-capturable certified Stage 1 (Col0 + K2.1 + Col1 + K2.2_ex)."""
    gamma = block_size - 1
    uniforms_packed = views["uniforms_packed"]
    if draw_uniforms:
        uniforms_packed.uniform_()
    if tp_size > 1 and broadcast_uniforms:
        _tp_broadcast_inplace(group, uniforms_packed, src=0)
    uniform_samples = uniforms_packed[:, :gamma]
    uniform_final = uniforms_packed[:, gamma]

    local_pack = views["local_pack"]
    gathered_pack = views["gathered_pack"]

    # K2.1: 1-pass local online softmax + exact local Top-64.
    if run_k21:
        assert local_logits is not None
        local_online_softmax_top64(
            local_logits=local_logits,
            temperatures=temperatures_1d,
            top_ks=top_ks_1d,
            valid_columns=valid_columns,
            vocab_start=vocab_start,
            block_size=block_size,
            packed_out=local_pack,
        )

    # Collective 1: AllGather compact local packs across TP ranks.
    if tp_size > 1:
        _tp_all_gather_into_tensor(group, gathered_pack, local_pack)

    # K2.2_ex: Global Top-64 merge + exact cert + SMEM Sparse-q + write global (M, Z).
    global_cert_topk_sparse_q_sample_ex(
        gathered_pack=gathered_pack,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=temperatures_1d,
        top_ps=top_ps_1d,
        top_ks=top_ks_1d,
        uniform_samples=uniform_samples,
        uniform_samples_final=uniform_final,
        vocab_size=vocab_size,
        accept_len_out=views["cert_accept_len"],
        bonus_out=views["cert_bonus"],
        fallback_mask_out=views["fallback_mask"],
        row_M_out=views["row_M"],
        row_Z_out=views["row_Z"],
    )


def _reduce_tier2_consensus_any_fallback(
    *,
    fallback_mask: torch.Tensor,
    fb_nonzero: torch.Tensor,
    any_fallback_dev: torch.Tensor,
    group: Any,
    tp_size: int,
) -> torch.Tensor:
    """Zero-allocation, CUDA-graph-capturable 4-byte cross-TP consensus on any fallback.

    Computes `sum(fallback_mask != 0)` locally (immune to sign cancellation) and
    executes an exact associative int32 AllReduce(SUM) across the TP group so all
    ranks observe the bitwise-identical global fallback count and can NEVER diverge
    into different control-flow branches.
    """
    torch.ne(fallback_mask, 0, out=fb_nonzero)
    torch.sum(fb_nonzero, dim=0, keepdim=True, dtype=torch.int32, out=any_fallback_dev)
    if tp_size > 1:
        _tp_all_reduce_sum_inplace(group, any_fallback_dev)
    return any_fallback_dev


def _read_consensus_any_fallback_host(
    *,
    any_fallback_dev: torch.Tensor,
    any_fallback_host: torch.Tensor,
    done_event: Optional[torch.cuda.Event],
    device: torch.device,
) -> int:
    """Async 4-byte D2H read + stream-scoped event wait (kept outside graph capture)."""
    dev = _canonical_device(device)
    any_fallback_host.copy_(any_fallback_dev, non_blocking=True)
    if dev.type == "cuda":
        cur_stream = torch.cuda.current_stream(dev)
        if done_event is not None:
            done_event.record(cur_stream)
            done_event.synchronize()
        else:
            cur_stream.synchronize()
    return int(any_fallback_host[0].item())


def _run_tier2_fallback_core(
    *,
    local_logits: torch.Tensor,
    vocab_start: int,
    valid_columns: int,
    group: Any,
    tp_size: int,
    my_tp_rank: int,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures_1d: torch.Tensor,
    top_ps_1d: torch.Tensor,
    views: dict[str, torch.Tensor],
    block_size: int,
) -> None:
    """Zero-allocation, CUDA-graph-capturable Stage 2 fallback (K2.3a..K2.6 + Col2..Col6)."""
    gamma = block_size - 1
    uniforms_packed = views["uniforms_packed"]
    uniform_samples = uniforms_packed[:, :gamma]
    uniform_final = uniforms_packed[:, gamma]

    fallback_mask = views["fallback_mask"]
    row_M = views["row_M"]
    row_Z = views["row_Z"]
    hist_prob = views["hist_prob"]
    fb_coarse_bin = views["fb_coarse_bin"]
    fb_cum_above = views["fb_cum_above"]
    fb_tau_u16 = views["fb_tau_u16"]
    fb_z_filt = views["fb_z_filt"]
    fb_p_draft = views["fb_p_draft"]
    fb_accept_len = views["fb_accept_len"]
    local_shard_sums = views["local_shard_sums"]
    gathered_shard_sums = views["gathered_shard_sums"]
    local_fb_bonus = views["local_fb_bonus"]

    # K2.3a: Coarse 256-bin radix histogram (early-exits in ~2 us when certified).
    fb_coarse_hist(
        local_logits=local_logits,
        temperatures=temperatures_1d,
        top_ps=top_ps_1d,
        fallback_mask=fallback_mask,
        row_M=row_M,
        row_Z=row_Z,
        hist_prob=hist_prob,
        valid_columns=valid_columns,
        block_size=block_size,
    )

    # Collective 2: AllReduce(SUM) coarse histogram.
    if tp_size > 1:
        _tp_all_reduce_sum_inplace(group, hist_prob)

    # K2.3b: Resolve coarse cutoff c* + build fine 256-bin histogram inside c*.
    fb_fine_hist(
        local_logits=local_logits,
        temperatures=temperatures_1d,
        top_ps=top_ps_1d,
        fallback_mask=fallback_mask,
        row_M=row_M,
        row_Z=row_Z,
        hist_prob=hist_prob,
        fb_coarse_bin=fb_coarse_bin,
        fb_cum_above=fb_cum_above,
        valid_columns=valid_columns,
        block_size=block_size,
    )

    # Collective 3: AllReduce(SUM) fine histogram.
    if tp_size > 1:
        _tp_all_reduce_sum_inplace(group, hist_prob)

    # K2.4: Resolve exact tau_u16 & Z_filt, zero hist_prob back to 0, local p_draft.
    fb_resolve_tau_and_pdraft(
        local_logits=local_logits,
        candidates=candidates,
        temperatures=temperatures_1d,
        top_ps=top_ps_1d,
        fallback_mask=fallback_mask,
        row_M=row_M,
        row_Z=row_Z,
        hist_prob=hist_prob,
        fb_coarse_bin=fb_coarse_bin,
        fb_cum_above=fb_cum_above,
        fb_tau_u16=fb_tau_u16,
        fb_z_filt=fb_z_filt,
        fb_p_draft=fb_p_draft,
        valid_columns=valid_columns,
        vocab_start=vocab_start,
        block_size=block_size,
    )

    # Collective 4: Bitwise-exact int32 bit-cast AllReduce(SUM) on fb_p_draft [B, gamma]
    # (at most one TP rank owns draft_tok; all other ranks write canonical +0.0f = 0x0).
    if tp_size > 1:
        _tp_all_reduce_sum_inplace(group, fb_p_draft.view(torch.int32))

    # K2.5: Exact sequential verification + FP64 per-shard (res_sum, p_sum).
    fb_verify_and_shard_sums(
        local_logits=local_logits,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=temperatures_1d,
        uniform_samples=uniform_samples,
        fallback_mask=fallback_mask,
        row_M=row_M,
        fb_tau_u16=fb_tau_u16,
        fb_z_filt=fb_z_filt,
        fb_p_draft=fb_p_draft,
        fb_accept_len=fb_accept_len,
        local_shard_sums=local_shard_sums,
        valid_columns=valid_columns,
        vocab_start=vocab_start,
        block_size=block_size,
    )

    # Collective 5: AllGather FP64 shard sums (bit-cast int64 for universal PCCL/NCCL).
    if tp_size > 1:
        _tp_all_gather_into_tensor(
            group,
            gathered_shard_sums.view(torch.int64),
            local_shard_sums.view(torch.int64),
        )

    # K2.6: Deterministic winning-rank FP64 CDF sample -> local_fb_bonus (0 on losers).
    fb_winning_shard_sample(
        local_logits=local_logits,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures=temperatures_1d,
        uniform_final=uniform_final,
        fallback_mask=fallback_mask,
        row_M=row_M,
        fb_tau_u16=fb_tau_u16,
        fb_z_filt=fb_z_filt,
        fb_accept_len=fb_accept_len,
        gathered_shard_sums=gathered_shard_sums,
        local_fb_bonus=local_fb_bonus,
        valid_columns=valid_columns,
        vocab_start=vocab_start,
        block_size=block_size,
        my_tp_rank=my_tp_rank,
    )

    # Collective 6: AllReduce(SUM) int64 local_fb_bonus -> exact global fb_bonus.
    if tp_size > 1:
        _tp_all_reduce_sum_inplace(group, local_fb_bonus)


def _run_tier2_nosync_core(
    *,
    local_logits: torch.Tensor,
    vocab_start: int,
    valid_columns: int,
    vocab_size: int,
    group: Any,
    tp_size: int,
    my_tp_rank: int,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    temperatures_1d: torch.Tensor,
    top_ps_1d: torch.Tensor,
    top_ks_1d: torch.Tensor,
    views: dict[str, torch.Tensor],
    block_size: int,
    draw_uniforms: bool,
    broadcast_uniforms: bool,
) -> None:
    """Zero-allocation, zero-sync, CUDA-graph-capturable K2.1..K2.6 core."""
    _run_tier2_cert_core(
        local_logits=local_logits,
        vocab_start=vocab_start,
        valid_columns=valid_columns,
        vocab_size=vocab_size,
        group=group,
        tp_size=tp_size,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures_1d=temperatures_1d,
        top_ps_1d=top_ps_1d,
        top_ks_1d=top_ks_1d,
        views=views,
        block_size=block_size,
        draw_uniforms=draw_uniforms,
        broadcast_uniforms=broadcast_uniforms,
        run_k21=True,
    )
    _run_tier2_fallback_core(
        local_logits=local_logits,
        vocab_start=vocab_start,
        valid_columns=valid_columns,
        group=group,
        tp_size=tp_size,
        my_tp_rank=my_tp_rank,
        candidates=candidates,
        candidate_ids=candidate_ids,
        q_rows=q_rows,
        temperatures_1d=temperatures_1d,
        top_ps_1d=top_ps_1d,
        views=views,
        block_size=block_size,
    )


def tp_certified_topk_selector_accept_nosync(
    *,
    local_logits: torch.Tensor,
    vocab_start: int,
    valid_columns: int,
    vocab_size: int,
    group: Any,
    candidates: torch.Tensor,
    candidate_ids: torch.Tensor,
    q_rows: torch.Tensor,
    sampling_info: Any,
    workspace: Optional[Tier2NoSyncWorkspace] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    accept_len_out: Optional[torch.Tensor] = None,
    commit_lens_out: Optional[torch.Tensor] = None,
    bonus_out: Optional[torch.Tensor] = None,
    out_tokens_out: Optional[torch.Tensor] = None,
    new_seq_lens_out: Optional[torch.Tensor] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    broadcast_uniforms: bool = True,
    fast_zero_fallback: Optional[bool] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Tier-2 zero-sync, 100% exact Tier-2 TP Certified Top-64 + Radix Fallback.

    When `fast_zero_fallback=False` (default): executes upfront RNG broadcast +
    K2.1..K2.7 with ZERO `.item()` / GPU->CPU syncs.

    When `fast_zero_fallback=True` (opt-in `SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK=1`):
    runs K2.1 + Col1 + K2.2_ex + 4-byte cross-TP consensus AllReduce(SUM) on
    `any_fallback`; when `global_fb_count == 0` (>99% of temp=0.6 traffic), skips
    all 5 fallback kernels (K2.3a..K2.6) and all 5 empty collectives (Col2..Col6)
    in lockstep across all TP ranks.
    """
    bs, block_size = int(candidates.shape[0]), int(candidates.shape[1])
    gamma = block_size - 1
    device = local_logits.device
    tp_size = _tp_world_size(group)
    my_tp_rank = _tp_rank_in_group(group)

    if accept_len_out is None:
        accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if commit_lens_out is None:
        commit_lens_out = torch.empty((bs,), dtype=torch.int32, device=device)
    if bonus_out is None:
        bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
    if out_tokens_out is None:
        out_tokens_out = torch.empty((bs, block_size), dtype=torch.int64, device=device)
    if prefix_lens is not None and new_seq_lens_out is None:
        new_seq_lens_out = torch.empty((bs,), dtype=torch.int64, device=device)

    if bs == 0:
        return (
            accept_len_out,
            commit_lens_out,
            bonus_out,
            out_tokens_out,
            new_seq_lens_out,
        )

    if candidates.dtype != torch.int64:
        candidates = candidates.to(torch.int64)
    if candidate_ids.dtype != torch.int64:
        candidate_ids = candidate_ids.to(torch.int64)
    if q_rows.dtype != torch.float32:
        q_rows = q_rows.to(torch.float32)

    temps_1d = sampling_info.temperatures.reshape(-1)
    if temps_1d.dtype != torch.float32:
        temps_1d = temps_1d.to(torch.float32)
    top_ps_1d = sampling_info.top_ps.reshape(-1)
    if top_ps_1d.dtype != torch.float32:
        top_ps_1d = top_ps_1d.to(torch.float32)
    top_ks_1d = sampling_info.top_ks.reshape(-1)
    if top_ks_1d.dtype != torch.int32:
        top_ks_1d = top_ks_1d.to(torch.int32)

    use_fast_zero_fb = (
        tier2_fast_zero_fallback_enabled()
        if fast_zero_fallback is None
        else bool(fast_zero_fallback)
    )
    if workspace is None:
        workspace = Tier2NoSyncWorkspace()
    views = workspace.ensure(
        bs=bs,
        block_size=block_size,
        tp_size=tp_size,
        device=device,
        enable_consensus=use_fast_zero_fb,
    )

    uniforms_packed = views["uniforms_packed"]
    draw_uniforms = uniform_samples is None and uniform_samples_final is None
    if not draw_uniforms:
        if uniform_samples is not None:
            uniforms_packed[:, :gamma].copy_(uniform_samples)
        else:
            uniforms_packed[:, :gamma].uniform_()
        if uniform_samples_final is not None:
            uniforms_packed[:, gamma].copy_(uniform_samples_final)
        else:
            uniforms_packed[:, gamma].uniform_()

    if use_fast_zero_fb:
        _run_tier2_cert_core(
            local_logits=local_logits,
            vocab_start=vocab_start,
            valid_columns=valid_columns,
            vocab_size=vocab_size,
            group=group,
            tp_size=tp_size,
            candidates=candidates,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            temperatures_1d=temps_1d,
            top_ps_1d=top_ps_1d,
            top_ks_1d=top_ks_1d,
            views=views,
            block_size=block_size,
            draw_uniforms=draw_uniforms,
            broadcast_uniforms=broadcast_uniforms,
            run_k21=True,
        )
        _reduce_tier2_consensus_any_fallback(
            fallback_mask=views["fallback_mask"],
            fb_nonzero=views["fb_nonzero"],
            any_fallback_dev=views["any_fallback_dev"],
            group=group,
            tp_size=tp_size,
        )
        global_fb_count = _read_consensus_any_fallback_host(
            any_fallback_dev=views["any_fallback_dev"],
            any_fallback_host=views["any_fallback_host"],
            done_event=workspace.cert_done_event,
            device=device,
        )
        # Fail-closed consensus gate: any non-zero global count enters fallback
        # across ALL TP ranks in lockstep.
        if global_fb_count != 0:
            _run_tier2_fallback_core(
                local_logits=local_logits,
                vocab_start=vocab_start,
                valid_columns=valid_columns,
                group=group,
                tp_size=tp_size,
                my_tp_rank=my_tp_rank,
                candidates=candidates,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                temperatures_1d=temps_1d,
                top_ps_1d=top_ps_1d,
                views=views,
                block_size=block_size,
            )
    else:
        _run_tier2_nosync_core(
            local_logits=local_logits,
            vocab_start=vocab_start,
            valid_columns=valid_columns,
            vocab_size=vocab_size,
            group=group,
            tp_size=tp_size,
            my_tp_rank=my_tp_rank,
            candidates=candidates,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            temperatures_1d=temps_1d,
            top_ps_1d=top_ps_1d,
            top_ks_1d=top_ks_1d,
            views=views,
            block_size=block_size,
            draw_uniforms=draw_uniforms,
            broadcast_uniforms=broadcast_uniforms,
        )

    # K2.7: Fused certified/fallback merge + commit outputs (directly to caller bufs).
    fused_tier2_commit_accept(
        fallback_mask=views["fallback_mask"],
        cert_accept_len=views["cert_accept_len"],
        cert_bonus=views["cert_bonus"],
        fb_accept_len=views["fb_accept_len"],
        fb_bonus=views["local_fb_bonus"],
        candidates=candidates,
        accept_len_out=accept_len_out,
        commit_lens_out=commit_lens_out,
        bonus_out=bonus_out,
        out_tokens_out=out_tokens_out,
        prefix_lens=prefix_lens,
        new_seq_lens_out=new_seq_lens_out,
    )

    return (
        accept_len_out,
        commit_lens_out,
        bonus_out,
        out_tokens_out,
        new_seq_lens_out,
    )


def _validate_bound_logits_tensor(
    buf: Any,
    *,
    cap_rows: int,
    valid_columns: int,
    logits_dtype: torch.dtype,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Fail-closed validation for an externally bound target-graph logits buffer."""
    if not isinstance(buf, torch.Tensor):
        return None
    if (
        _canonical_device(buf.device) != _canonical_device(device)
        or buf.dtype != logits_dtype
        or buf.ndim != 2
        or int(buf.stride(1)) != 1
        or int(buf.shape[0]) < cap_rows
        or int(buf.shape[1]) < valid_columns
    ):
        return None
    return buf


class DFlashTier2GraphRunner:
    """Dedicated tiny CUDA Graph runner for Tier-2 zero-sync Tier-2 sampling.

    Captures one tiny CUDA Graph per bucket `cap_bs` in `capture_bs` over ONE
    shared static workspace sized to `max(capture_bs)`. Supports three modes via
    `fast_zero_fallback_mode` (default `'off'`):

      - `'off'`: Standard Tier-2 zero-sync single-graph mode (0 CUDA syncs).
      - `'zerocopy'`: Zero-sync single-graph mode with externally bound LMHead
        output buffers (`bound_local_logits`) skipping the logits copy whenever
        `(device, data_ptr, stride(0))` matches (0 CUDA syncs; on any local miss
        copies into `static_local_logits` and replays `self.static_graphs[cap_bs]`
        keeping identical `cap_bs` collectives with 0 CUDA syncs, 0 mutation of
        external buffers, and 0 fallback to un-graphed eager).
      - `'split'` (`SGLANG_SAIL_DFLASH_FAST_ZERO_FALLBACK=1`): Direct zero-copy
        K2.1 on live `local_logits[:num_rows]` (no static logits copy, no padded
        K2.1 rows) + captured certified-only graph (`Col0 + Col1 + K2.2_ex +
        4-byte cross-TP consensus AllReduce(SUM)`) + stream-scoped event sync.
        When `global_fb_count == 0` (>99% of temp=0.6 traffic), all 5 fallback
        kernels (`K2.3a..K2.6`) and all 5 empty collectives (`Col2..Col6`) are
        skipped in lockstep across all TP ranks; when `global_fb_count != 0`,
        all ranks enter zero-copy `_run_tier2_fallback_core` together.
    """

    def __init__(
        self,
        *,
        capture_bs: Sequence[int],
        block_size: int,
        valid_columns: int,
        vocab_start: int,
        vocab_size: int,
        k_q: int,
        logits_dtype: torch.dtype,
        group: Any,
        device: torch.device,
        draw_uniforms_in_graph: bool = True,
        broadcast_uniforms: bool = True,
        fast_zero_fallback_mode: Optional[str] = None,
        bound_local_logits: Optional[dict[int, torch.Tensor] | torch.Tensor] = None,
    ) -> None:
        unique_bs = sorted({int(b) for b in capture_bs if int(b) > 0})
        if not unique_bs:
            raise ValueError("DFlashTier2GraphRunner requires non-empty capture_bs")
        if logits_dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"DFlashTier2GraphRunner requires bf16/fp16 logits, got {logits_dtype}"
            )
        if not (2 <= int(block_size) <= _MAX_BLOCK_SIZE):
            raise ValueError(
                f"DFlashTier2GraphRunner block_size must be in [2, {_MAX_BLOCK_SIZE}], got {block_size}"
            )
        if not (1 <= int(k_q) <= _MAX_KQ):
            raise ValueError(
                f"DFlashTier2GraphRunner k_q must be in [1, {_MAX_KQ}], got {k_q}"
            )

        if fast_zero_fallback_mode is None:
            resolved_mode = tier2_fast_zero_fallback_mode()
        else:
            if fast_zero_fallback_mode not in _FAST_ZERO_FB_MODE_TO_ID:
                raise ValueError(
                    f"Unsupported fast_zero_fallback_mode={fast_zero_fallback_mode!r}; "
                    f"expected one of {tuple(_FAST_ZERO_FB_MODE_TO_ID)}"
                )
            resolved_mode = fast_zero_fallback_mode

        self.capture_bs: list[int] = unique_bs
        self.max_bs: int = unique_bs[-1]
        self.block_size: int = int(block_size)
        self.gamma: int = self.block_size - 1
        self.valid_columns: int = int(valid_columns)
        self.vocab_start: int = int(vocab_start)
        self.vocab_size: int = int(vocab_size)
        self.k_q: int = int(k_q)
        self.logits_dtype: torch.dtype = logits_dtype
        self.group: Any = group
        self.tp_size: int = _tp_world_size(group)
        self.my_tp_rank: int = _tp_rank_in_group(group)
        self.device: torch.device = _canonical_device(device)
        self.draw_uniforms_in_graph: bool = bool(draw_uniforms_in_graph)
        self.broadcast_uniforms: bool = bool(broadcast_uniforms)
        self.fast_zero_fallback_mode: str = resolved_mode

        # Validate externally bound logits buffers (used strictly in 'zerocopy' mode).
        self._bound_local_logits: dict[int, torch.Tensor] = {}
        if (
            self.fast_zero_fallback_mode == "zerocopy"
            and bound_local_logits is not None
        ):
            for cap_bs in self.capture_bs:
                cap_rows = cap_bs * self.block_size
                cand = (
                    bound_local_logits
                    if isinstance(bound_local_logits, torch.Tensor)
                    else bound_local_logits.get(cap_bs)
                )
                valid_buf = _validate_bound_logits_tensor(
                    cand,
                    cap_rows=cap_rows,
                    valid_columns=self.valid_columns,
                    logits_dtype=self.logits_dtype,
                    device=self.device,
                )
                if valid_buf is not None:
                    self._bound_local_logits[cap_bs] = valid_buf

        # Intersect valid bound buckets across the TP group via MIN AllReduce
        # BEFORE allocating static_local_logits / capturing graphs so every TP
        # rank agrees on the exact bound bucket set (strictly in 'zerocopy' mode).
        if self.tp_size > 1 and self.fast_zero_fallback_mode == "zerocopy":
            mask = torch.tensor(
                [1 if b in self._bound_local_logits else 0 for b in self.capture_bs],
                dtype=torch.int32,
                device=self.device,
            )
            _tp_all_reduce_min_inplace(self.group, mask)
            agreed = mask.tolist()
            self._bound_local_logits = {
                b: self._bound_local_logits[b]
                for b, ok in zip(self.capture_bs, agreed)
                if ok and b in self._bound_local_logits
            }

        max_rows = self.max_bs * self.block_size
        alloc_cols = max(1, self.valid_columns)
        # Always retain static_local_logits in single-graph modes ('off'/'zerocopy')
        # so any local ptr_match miss (including DP-attention bucket mismatch) copies
        # into static_local_logits and replays self.static_graphs[cap_bs] with the
        # EXACT same collective byte size `cap_bs`, 0 CUDA syncs, 0 mutation of
        # bound_buf, and 0 fallback to un-graphed eager!
        need_static_logits = self.fast_zero_fallback_mode != "split"
        self.static_local_logits: Optional[torch.Tensor] = (
            torch.zeros(
                (max_rows, alloc_cols), dtype=self.logits_dtype, device=self.device
            )
            if need_static_logits
            else None
        )
        self.static_candidates = torch.zeros(
            (self.max_bs, self.block_size), dtype=torch.int64, device=self.device
        )
        self.static_candidate_ids = torch.zeros(
            (self.max_bs, self.gamma, self.k_q), dtype=torch.int64, device=self.device
        )
        self.static_q_rows = torch.zeros(
            (self.max_bs, self.gamma, self.k_q),
            dtype=torch.float32,
            device=self.device,
        )
        self.static_temperatures = torch.zeros(
            (self.max_bs,), dtype=torch.float32, device=self.device
        )
        self.static_top_ps = torch.ones(
            (self.max_bs,), dtype=torch.float32, device=self.device
        )
        self.static_top_ks = torch.ones(
            (self.max_bs,), dtype=torch.int32, device=self.device
        )

        self.workspace = Tier2NoSyncWorkspace()
        # Pre-allocate full max_bs backing workspace ONCE (including zeroed hist_prob).
        self.workspace.ensure(
            bs=self.max_bs,
            block_size=self.block_size,
            tp_size=self.tp_size,
            device=self.device,
            enable_consensus=(self.fast_zero_fallback_mode == "split"),
        )
        self._eager_workspace: Optional[Tier2NoSyncWorkspace] = None
        self.graph_pool = (
            torch.cuda.graph_pool_handle() if self.device.type == "cuda" else None
        )
        self.graphs: dict[int, Any] = {}
        self.static_graphs: dict[int, Any] = {}
        self.cert_graphs: dict[int, Any] = {}
        self.captured: bool = False

        self._fast_zero_fb_hits: int = 0
        self._fast_zero_fb_fallbacks: int = 0
        self._zerocopy_hits: int = 0
        self._zerocopy_misses: int = 0

    @property
    def stats(self) -> dict[str, int]:
        return {
            "fast_zero_fb_hits": self._fast_zero_fb_hits,
            "fast_zero_fb_fallbacks": self._fast_zero_fb_fallbacks,
            "zerocopy_hits": self._zerocopy_hits,
            "zerocopy_misses": self._zerocopy_misses,
        }

    def bound_buckets(self) -> list[int]:
        return sorted(self._bound_local_logits.keys())

    def capture(
        self,
        *,
        capture_stream: Optional[torch.cuda.Stream] = None,
        warmup_iters: int = 3,
    ) -> None:
        """Warm up JIT kernels + collectives, then capture one tiny graph per bucket."""
        dev = self.device
        stream = (
            capture_stream
            if capture_stream is not None
            else torch.cuda.Stream(device=dev)
        )
        cur_stream = torch.cuda.current_stream(dev)
        stream.wait_stream(cur_stream)

        max_rows = self.max_bs * self.block_size
        alloc_cols = max(1, self.valid_columns)
        temp_warmup_logits: Optional[torch.Tensor] = None

        # Trigger JIT compilation & warm up every kernel + collective on capture stream.
        # Setting T=1.0, top_p=0.95, top_k=vocab_size on uniform zero logits forces
        # fallback_mask=1 so ALL 8 kernels & ALL collectives execute during warmup.
        # Allocate & zero-fill temp_warmup_logits INSIDE `with torch.cuda.stream(stream):`
        # so allocation, zero-fill, warmup reads, and `stream.synchronize()` before
        # `del temp_warmup_logits` all execute strictly in-order on `stream` (no RAW race).
        with torch.cuda.stream(stream):
            if self.static_local_logits is not None:
                warmup_logits = self.static_local_logits
            else:
                temp_warmup_logits = torch.zeros(
                    (max_rows, alloc_cols), dtype=self.logits_dtype, device=dev
                )
                warmup_logits = temp_warmup_logits
            self.static_temperatures.fill_(1.0)
            self.static_top_ps.fill_(0.95)
            self.static_top_ks.fill_(self.vocab_size)
            max_views = self.workspace.ensure(
                bs=self.max_bs,
                block_size=self.block_size,
                tp_size=self.tp_size,
                device=dev,
                enable_consensus=(self.fast_zero_fallback_mode == "split"),
            )
            if not self.draw_uniforms_in_graph:
                max_views["uniforms_packed"].uniform_()
            for _ in range(max(1, int(warmup_iters))):
                _run_tier2_cert_core(
                    local_logits=warmup_logits,
                    vocab_start=self.vocab_start,
                    valid_columns=self.valid_columns,
                    vocab_size=self.vocab_size,
                    group=self.group,
                    tp_size=self.tp_size,
                    candidates=self.static_candidates,
                    candidate_ids=self.static_candidate_ids,
                    q_rows=self.static_q_rows,
                    temperatures_1d=self.static_temperatures,
                    top_ps_1d=self.static_top_ps,
                    top_ks_1d=self.static_top_ks,
                    views=max_views,
                    block_size=self.block_size,
                    draw_uniforms=self.draw_uniforms_in_graph,
                    broadcast_uniforms=self.broadcast_uniforms,
                    run_k21=True,
                )
                if self.fast_zero_fallback_mode == "split":
                    _reduce_tier2_consensus_any_fallback(
                        fallback_mask=max_views["fallback_mask"],
                        fb_nonzero=max_views["fb_nonzero"],
                        any_fallback_dev=max_views["any_fallback_dev"],
                        group=self.group,
                        tp_size=self.tp_size,
                    )
                _run_tier2_fallback_core(
                    local_logits=warmup_logits,
                    vocab_start=self.vocab_start,
                    valid_columns=self.valid_columns,
                    group=self.group,
                    tp_size=self.tp_size,
                    my_tp_rank=self.my_tp_rank,
                    candidates=self.static_candidates,
                    candidate_ids=self.static_candidate_ids,
                    q_rows=self.static_q_rows,
                    temperatures_1d=self.static_temperatures,
                    top_ps_1d=self.static_top_ps,
                    views=max_views,
                    block_size=self.block_size,
                )
            # Also warm up K2.7 JIT wrapper once outside graph capture.
            dummy_acc = torch.empty((1,), dtype=torch.int32, device=dev)
            dummy_com = torch.empty((1,), dtype=torch.int32, device=dev)
            dummy_bon = torch.empty((1,), dtype=torch.int64, device=dev)
            dummy_tok = torch.empty((1, self.block_size), dtype=torch.int64, device=dev)
            dummy_nsl = torch.empty((1,), dtype=torch.int64, device=dev)
            fused_tier2_commit_accept(
                fallback_mask=max_views["fallback_mask"][:1],
                cert_accept_len=max_views["cert_accept_len"][:1],
                cert_bonus=max_views["cert_bonus"][:1],
                fb_accept_len=max_views["fb_accept_len"][:1],
                fb_bonus=max_views["local_fb_bonus"][:1],
                candidates=self.static_candidates[:1],
                accept_len_out=dummy_acc,
                commit_lens_out=dummy_com,
                bonus_out=dummy_bon,
                out_tokens_out=dummy_tok,
                prefix_lens=dummy_bon,
                new_seq_lens_out=dummy_nsl,
            )
            del dummy_acc, dummy_com, dummy_bon, dummy_tok, dummy_nsl

            # Restore clean state before capture.
            self.static_temperatures.zero_()
            self.static_top_ps.fill_(1.0)
            self.static_top_ks.fill_(1)
            assert self.workspace.hist_prob is not None
            assert self.workspace.local_pack is not None
            self.workspace.hist_prob.zero_()
            self.workspace.local_pack.zero_()

        stream.synchronize()
        del warmup_logits
        if temp_warmup_logits is not None:
            del temp_warmup_logits

        self.graphs.clear()
        self.static_graphs.clear()
        self.cert_graphs.clear()
        for cap_bs in reversed(self.capture_bs):
            cap_rows = cap_bs * self.block_size
            cap_views = self.workspace.ensure(
                bs=cap_bs,
                block_size=self.block_size,
                tp_size=self.tp_size,
                device=dev,
                enable_consensus=(self.fast_zero_fallback_mode == "split"),
            )
            if self.fast_zero_fallback_mode == "split":
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.graph_pool, stream=stream):
                    _run_tier2_cert_core(
                        local_logits=None,
                        vocab_start=self.vocab_start,
                        valid_columns=self.valid_columns,
                        vocab_size=self.vocab_size,
                        group=self.group,
                        tp_size=self.tp_size,
                        candidates=self.static_candidates[:cap_bs],
                        candidate_ids=self.static_candidate_ids[:cap_bs],
                        q_rows=self.static_q_rows[:cap_bs],
                        temperatures_1d=self.static_temperatures[:cap_bs],
                        top_ps_1d=self.static_top_ps[:cap_bs],
                        top_ks_1d=self.static_top_ks[:cap_bs],
                        views=cap_views,
                        block_size=self.block_size,
                        draw_uniforms=self.draw_uniforms_in_graph,
                        broadcast_uniforms=self.broadcast_uniforms,
                        run_k21=False,
                    )
                    _reduce_tier2_consensus_any_fallback(
                        fallback_mask=cap_views["fallback_mask"],
                        fb_nonzero=cap_views["fb_nonzero"],
                        any_fallback_dev=cap_views["any_fallback_dev"],
                        group=self.group,
                        tp_size=self.tp_size,
                    )
                self.cert_graphs[cap_bs] = g
            else:
                assert self.static_local_logits is not None
                static_g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(static_g, pool=self.graph_pool, stream=stream):
                    _run_tier2_nosync_core(
                        local_logits=self.static_local_logits[:cap_rows],
                        vocab_start=self.vocab_start,
                        valid_columns=self.valid_columns,
                        vocab_size=self.vocab_size,
                        group=self.group,
                        tp_size=self.tp_size,
                        my_tp_rank=self.my_tp_rank,
                        candidates=self.static_candidates[:cap_bs],
                        candidate_ids=self.static_candidate_ids[:cap_bs],
                        q_rows=self.static_q_rows[:cap_bs],
                        temperatures_1d=self.static_temperatures[:cap_bs],
                        top_ps_1d=self.static_top_ps[:cap_bs],
                        top_ks_1d=self.static_top_ks[:cap_bs],
                        views=cap_views,
                        block_size=self.block_size,
                        draw_uniforms=self.draw_uniforms_in_graph,
                        broadcast_uniforms=self.broadcast_uniforms,
                    )
                self.static_graphs[cap_bs] = static_g

                bound_buf = self._bound_local_logits.get(cap_bs)
                if bound_buf is not None:
                    bound_g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(bound_g, pool=self.graph_pool, stream=stream):
                        _run_tier2_nosync_core(
                            local_logits=bound_buf[:cap_rows],
                            vocab_start=self.vocab_start,
                            valid_columns=self.valid_columns,
                            vocab_size=self.vocab_size,
                            group=self.group,
                            tp_size=self.tp_size,
                            my_tp_rank=self.my_tp_rank,
                            candidates=self.static_candidates[:cap_bs],
                            candidate_ids=self.static_candidate_ids[:cap_bs],
                            q_rows=self.static_q_rows[:cap_bs],
                            temperatures_1d=self.static_temperatures[:cap_bs],
                            top_ps_1d=self.static_top_ps[:cap_bs],
                            top_ks_1d=self.static_top_ks[:cap_bs],
                            views=cap_views,
                            block_size=self.block_size,
                            draw_uniforms=self.draw_uniforms_in_graph,
                            broadcast_uniforms=self.broadcast_uniforms,
                        )
                    self.graphs[cap_bs] = bound_g
                else:
                    self.graphs[cap_bs] = static_g

        with torch.cuda.stream(stream):
            assert self.workspace.hist_prob is not None
            self.workspace.hist_prob.zero_()
            self.static_temperatures.zero_()
        cur_stream.wait_stream(stream)
        stream.synchronize()
        self.captured = True

    def last_uniforms(self, bs: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (uniform_samples, uniform_final) slices from the last replay (for testing)."""
        assert self.workspace.uniforms_packed is not None
        u = self.workspace.uniforms_packed[: bs * self.block_size].view(
            bs, self.block_size
        )
        return u[:, : self.gamma], u[:, self.gamma]

    def last_fallback_mask(self, bs: int) -> torch.Tensor:
        """Return fallback_mask[:bs] from the last replay (for testing/diagnostics)."""
        assert self.workspace.fallback_mask is not None
        return self.workspace.fallback_mask[:bs]

    def _run_eager_fallback(
        self,
        *,
        local_logits: torch.Tensor,
        candidates: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info: Any,
        prefix_lens: Optional[torch.Tensor],
        accept_len_out: torch.Tensor,
        commit_lens_out: torch.Tensor,
        bonus_out: torch.Tensor,
        out_tokens_out: torch.Tensor,
        new_seq_lens_out: Optional[torch.Tensor],
        uniform_samples: Optional[torch.Tensor],
        uniform_samples_final: Optional[torch.Tensor],
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        if self._eager_workspace is None:
            self._eager_workspace = Tier2NoSyncWorkspace()
        return tp_certified_topk_selector_accept_nosync(
            local_logits=local_logits,
            vocab_start=self.vocab_start,
            valid_columns=self.valid_columns,
            vocab_size=self.vocab_size,
            group=self.group,
            candidates=candidates,
            candidate_ids=candidate_ids,
            q_rows=q_rows,
            sampling_info=sampling_info,
            workspace=self._eager_workspace,
            prefix_lens=prefix_lens,
            accept_len_out=accept_len_out,
            commit_lens_out=commit_lens_out,
            bonus_out=bonus_out,
            out_tokens_out=out_tokens_out,
            new_seq_lens_out=new_seq_lens_out,
            uniform_samples=uniform_samples,
            uniform_samples_final=uniform_samples_final,
            broadcast_uniforms=self.broadcast_uniforms,
            fast_zero_fallback=(self.fast_zero_fallback_mode == "split"),
        )

    def replay(
        self,
        *,
        local_logits: torch.Tensor,
        candidates: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info: Any,
        prefix_lens: Optional[torch.Tensor] = None,
        accept_len_out: Optional[torch.Tensor] = None,
        commit_lens_out: Optional[torch.Tensor] = None,
        bonus_out: Optional[torch.Tensor] = None,
        out_tokens_out: Optional[torch.Tensor] = None,
        new_seq_lens_out: Optional[torch.Tensor] = None,
        uniform_samples: Optional[torch.Tensor] = None,
        uniform_samples_final: Optional[torch.Tensor] = None,
        allow_bound_zerocopy: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
    ]:
        """Replay captured Tier-2 graph (or eager zero-sync if bs > max_cap_bs)."""
        bs, block_size = int(candidates.shape[0]), int(candidates.shape[1])
        device = local_logits.device

        if accept_len_out is None:
            accept_len_out = torch.empty((bs,), dtype=torch.int32, device=device)
        if commit_lens_out is None:
            commit_lens_out = torch.empty((bs,), dtype=torch.int32, device=device)
        if bonus_out is None:
            bonus_out = torch.empty((bs,), dtype=torch.int64, device=device)
        if out_tokens_out is None:
            out_tokens_out = torch.empty(
                (bs, block_size), dtype=torch.int64, device=device
            )
        if prefix_lens is not None and new_seq_lens_out is None:
            new_seq_lens_out = torch.empty((bs,), dtype=torch.int64, device=device)

        if bs == 0:
            return (
                accept_len_out,
                commit_lens_out,
                bonus_out,
                out_tokens_out,
                new_seq_lens_out,
            )

        idx = bisect.bisect_left(self.capture_bs, bs)
        can_replay = (
            self.captured
            and idx < len(self.capture_bs)
            and _canonical_device(local_logits.device) == self.device
            and local_logits.dtype == self.logits_dtype
            and local_logits.ndim == 2
            and int(local_logits.shape[0]) == bs * block_size
            and int(local_logits.stride(1)) == 1
            and int(local_logits.shape[1]) >= self.valid_columns
            and block_size == self.block_size
            and int(candidate_ids.shape[2]) == self.k_q
            and (
                (uniform_samples is None and uniform_samples_final is None)
                or (not self.draw_uniforms_in_graph)
            )
        )
        if not can_replay:
            return self._run_eager_fallback(
                local_logits=local_logits,
                candidates=candidates,
                candidate_ids=candidate_ids,
                q_rows=q_rows,
                sampling_info=sampling_info,
                prefix_lens=prefix_lens,
                accept_len_out=accept_len_out,
                commit_lens_out=commit_lens_out,
                bonus_out=bonus_out,
                out_tokens_out=out_tokens_out,
                new_seq_lens_out=new_seq_lens_out,
                uniform_samples=uniform_samples,
                uniform_samples_final=uniform_samples_final,
            )

        cap_bs = self.capture_bs[idx]
        num_rows = bs * self.block_size

        # Stage small metadata inputs into static buffers (strictly async GPU->GPU).
        self.static_candidates[:bs].copy_(candidates)
        self.static_candidate_ids[:bs].copy_(candidate_ids)
        self.static_q_rows[:bs].copy_(q_rows)
        self.static_temperatures[:bs].copy_(sampling_info.temperatures.reshape(-1)[:bs])
        self.static_top_ps[:bs].copy_(sampling_info.top_ps.reshape(-1)[:bs])
        self.static_top_ks[:bs].copy_(sampling_info.top_ks.reshape(-1)[:bs])

        # Pad [bs:cap_bs] with T=0.0 so padded slots certify greedy in K2.2 and do
        # zero fallback work (fallback_mask[bs:cap_bs] == 0 guaranteed).
        if bs < cap_bs:
            self.static_temperatures[bs:cap_bs].zero_()

        if not self.draw_uniforms_in_graph:
            assert self.workspace.uniforms_packed is not None
            u_view = self.workspace.uniforms_packed[: cap_bs * self.block_size].view(
                cap_bs, self.block_size
            )
            if uniform_samples is not None:
                u_view[:bs, : self.gamma].copy_(uniform_samples)
            else:
                u_view[:bs, : self.gamma].uniform_()
            if uniform_samples_final is not None:
                u_view[:bs, self.gamma].copy_(uniform_samples_final)
            else:
                u_view[:bs, self.gamma].uniform_()

        if self.fast_zero_fallback_mode == "split":
            # Stage 1a: Direct zero-copy K2.1 on live local_logits[:num_rows]
            # (eliminates the local_logits copy AND skips padded [bs:cap_bs] K2.1 work).
            assert self.workspace.local_pack is not None
            local_online_softmax_top64(
                local_logits=local_logits,
                temperatures=self.static_temperatures[:bs],
                top_ks=self.static_top_ks[:bs],
                valid_columns=self.valid_columns,
                vocab_start=self.vocab_start,
                block_size=self.block_size,
                packed_out=self.workspace.local_pack[:num_rows],
            )
            # Stage 1b: Replay tiny certified-only graph (Col0 + Col1 + K2.2_ex +
            # 4-byte cross-TP consensus AllReduce(SUM) on any_fallback_dev).
            self.cert_graphs[cap_bs].replay()

            assert self.workspace.any_fallback_dev is not None
            assert self.workspace.any_fallback_host is not None
            global_fb_count = _read_consensus_any_fallback_host(
                any_fallback_dev=self.workspace.any_fallback_dev,
                any_fallback_host=self.workspace.any_fallback_host,
                done_event=self.workspace.cert_done_event,
                device=self.device,
            )
            # Fail-closed consensus branch: all TP ranks observed the identical
            # int32 sum from AllReduce(SUM), so all ranks take the exact same branch.
            if global_fb_count != 0:
                self._fast_zero_fb_fallbacks += 1
                fb_views = self.workspace.ensure(
                    bs=bs,
                    block_size=self.block_size,
                    tp_size=self.tp_size,
                    device=self.device,
                    enable_consensus=True,
                )
                _run_tier2_fallback_core(
                    local_logits=local_logits,
                    vocab_start=self.vocab_start,
                    valid_columns=self.valid_columns,
                    group=self.group,
                    tp_size=self.tp_size,
                    my_tp_rank=self.my_tp_rank,
                    candidates=self.static_candidates[:bs],
                    candidate_ids=self.static_candidate_ids[:bs],
                    q_rows=self.static_q_rows[:bs],
                    temperatures_1d=self.static_temperatures[:bs],
                    top_ps_1d=self.static_top_ps[:bs],
                    views=fb_views,
                    block_size=self.block_size,
                )
            else:
                self._fast_zero_fb_hits += 1
        else:
            bound_buf = self._bound_local_logits.get(cap_bs)
            use_bound = False
            if bound_buf is not None:
                ptr_match = (
                    allow_bound_zerocopy
                    and _canonical_device(local_logits.device)
                    == _canonical_device(bound_buf.device)
                    and local_logits.data_ptr() == bound_buf.data_ptr()
                    and int(local_logits.stride(0)) == int(bound_buf.stride(0))
                )
                if ptr_match:
                    self._zerocopy_hits += 1
                    use_bound = True
                else:
                    self._zerocopy_misses += 1

            if use_bound:
                # Replay bound zero-copy graph directly (0 copy, 0 CUDA syncs,
                # 0 mutation of bound_buf, collectives sized to cap_bs).
                self.graphs[cap_bs].replay()
            else:
                if self.valid_columns > 0:
                    assert self.static_local_logits is not None
                    src_logits = (
                        local_logits
                        if int(local_logits.shape[1]) == self.valid_columns
                        else local_logits[:, : self.valid_columns]
                    )
                    if (
                        src_logits.data_ptr() != self.static_local_logits.data_ptr()
                        or int(src_logits.stride(0))
                        != int(self.static_local_logits.stride(0))
                    ):
                        self.static_local_logits[:num_rows].copy_(src_logits)
                # Replay captured static graph with exact same collective byte size
                # `cap_bs` across all TP ranks (0 CUDA syncs, 0 mutation of bound_buf,
                # 0 fallback to un-graphed eager even on asymmetric ptr_match miss!).
                self.static_graphs[cap_bs].replay()

        # Fused K2.7 merges certified vs fallback and writes directly into caller's
        # double-buffered output slices (zero overlap D2H race, single tiny launch!).
        assert self.workspace.fallback_mask is not None
        assert self.workspace.cert_accept_len is not None
        assert self.workspace.cert_bonus is not None
        assert self.workspace.fb_accept_len is not None
        assert self.workspace.local_fb_bonus is not None
        fused_tier2_commit_accept(
            fallback_mask=self.workspace.fallback_mask[:bs],
            cert_accept_len=self.workspace.cert_accept_len[:bs],
            cert_bonus=self.workspace.cert_bonus[:bs],
            fb_accept_len=self.workspace.fb_accept_len[:bs],
            fb_bonus=self.workspace.local_fb_bonus[:bs],
            candidates=self.static_candidates[:bs],
            accept_len_out=accept_len_out,
            commit_lens_out=commit_lens_out,
            bonus_out=bonus_out,
            out_tokens_out=out_tokens_out,
            prefix_lens=prefix_lens,
            new_seq_lens_out=new_seq_lens_out,
        )

        return (
            accept_len_out,
            commit_lens_out,
            bonus_out,
            out_tokens_out,
            new_seq_lens_out,
        )

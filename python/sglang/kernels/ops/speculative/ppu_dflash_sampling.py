# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel DFlash Top-64 sampling with a device-side radix fallback."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

_PACK_STRIDE = 132
_HIST_BINS = 256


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
    row_M_out: Optional[torch.Tensor] = None,
    row_Z_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tier-2 Kernel 2.2: Global Top-64 merge + cert + writes global (M, Z) per row."""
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

    def ensure(
        self,
        *,
        bs: int,
        block_size: int,
        tp_size: int,
        device: torch.device,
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
        return out


def _run_tier2_cert_core(
    *,
    local_logits: torch.Tensor,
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
) -> None:
    """Zero-allocation, CUDA-graph-capturable certified Stage 1 (Col0 + K2.1 + Col1 + K2.2)."""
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

    # K2.2: Global Top-64 merge + exact cert + SMEM Sparse-q + write global (M, Z).
    global_cert_topk_sparse_q_sample(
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
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
]:
    """Run the same collectives on all ranks for every fallback mask."""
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

    if workspace is None:
        workspace = Tier2NoSyncWorkspace()
    views = workspace.ensure(
        bs=bs,
        block_size=block_size,
        tp_size=tp_size,
        device=device,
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

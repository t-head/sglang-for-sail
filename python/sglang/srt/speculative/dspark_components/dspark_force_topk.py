from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.kernels.ops.sampling.fused_logprob_topk import (
    fused_logprob_top5,
    fused_packed_logprob_top5,
)
from sglang.kernels.ops.sampling.topk import ppu_deepselect_topk, radix_topk
from sglang.kernels.ops.sampling.unsorted_candidates import (
    normalize_unsorted_candidates,
)
from sglang.kernels.ops.speculative.dspark.compact_draft import (
    CompactDraftProbs,
    align_compact_draft,
)
from sglang.kernels.ops.speculative.dspark.dspark_accept import (
    CapCorrectLen,
    chain_speculative_sampling_triton,
    gather_two_level_bonus_triton,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logprob_buffers import PackedDecodeLogprobs
from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers
from sglang.srt.utils import is_sail


class ForcedTargetCandidates(NamedTuple):
    token_ids: torch.Tensor  # [batch, verify rows, k], int32 for DeepSelect.
    logprobs: torch.Tensor
    probs: torch.Tensor
    best_slots: torch.Tensor | None = None  # None for the descending path (slot 0).


def _deepselect_unsorted(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return ppu_deepselect_topk(logits.float(), k, sorted=False)


def build_forced_target_candidates(
    logits: torch.Tensor, sampling_info, *, bs: int, rows: int, k: int
) -> ForcedTargetCandidates:
    """Cut raw logits first; apply request filtering within that candidate space."""
    k = min(k, logits.shape[-1])
    if envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.get():
        scores, token_ids = _deepselect_unsorted(logits, k)
        logprobs, probs, best = normalize_unsorted_candidates(
            scores,
            sampling_info.temperatures,
            sampling_info.top_ps,
            sampling_info.top_ks,
            rows_per_request=rows,
            filter_p=sampling_info.need_top_p_sampling,
            filter_k=sampling_info.need_top_k_sampling,
        )
        shape = (bs, rows, k)
        return ForcedTargetCandidates(
            token_ids.reshape(shape),
            logprobs.view(shape),
            probs.view(shape),
            best.view(bs, rows),
        )

    scores, token_ids = radix_topk(logits.float(), k)
    scores = scores.view(bs, rows, k) / sampling_info.temperatures.view(bs, 1, 1)
    mask = None
    if sampling_info.need_top_p_sampling:
        probs = scores.softmax(dim=-1)
        # Keep the first token that crosses the requested mass.
        prefix = torch.nn.functional.pad(probs.cumsum(-1)[..., :-1], (1, 0))
        mask = prefix >= sampling_info.top_ps.view(bs, 1, 1)
    if sampling_info.need_top_k_sampling:
        rank = torch.arange(k, device=logits.device)
        mask_k = rank >= sampling_info.top_ks.view(bs, 1, 1)
        mask = mask_k if mask is None else mask | mask_k
    if mask is not None:
        scores.masked_fill_(mask, -torch.inf)
    logprobs = scores.log_softmax(dim=-1)
    return ForcedTargetCandidates(
        token_ids.view(bs, rows, k).long(), logprobs, logprobs.exp()
    )


def align_draft_to_target(
    target: ForcedTargetCandidates,
    draft_probs: torch.Tensor,
    candidates: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Target probability is zero outside its candidate set. Keep q(y) for an
    # absent proposal y in an extra slot; it must reject, without renormalizing q.
    ids = target.token_ids[:, :-1]
    proposals = candidates[:, 1:].unsqueeze(-1)
    hits = ids == proposals
    k = ids.shape[-1]
    in_support = hits.any(-1)
    mapped = torch.where(in_support, hits.to(torch.int32).argmax(-1), k)
    local_ids = torch.nn.functional.pad(mapped, (1, 0))
    p = torch.nn.functional.pad(target.probs, (0, 1))
    q_outside = draft_probs.gather(-1, proposals).masked_fill(in_support[..., None], 0)
    # Only the dense Torch fallback uses vocabulary IDs as gather indices.
    q = torch.cat((draft_probs.gather(-1, ids.long()), q_outside), dim=-1)
    return local_ids, p, q


def accept_forced_topk(
    target: ForcedTargetCandidates,
    draft_probs: torch.Tensor | CompactDraftProbs,
    candidates: torch.Tensor,
    cutoff_verify_lens: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, rows = candidates.shape
    if isinstance(draft_probs, CompactDraftProbs):
        local_ids, p, q = align_compact_draft(
            draft_probs, target.token_ids, target.probs, candidates
        )
    else:
        local_ids, p, q = align_draft_to_target(target, draft_probs, candidates)
    retrieve, next_token, sibling, predicts, indices, num_accepted = (
        _get_or_create_chain_verify_buffers(
            bs=bs, draft_token_num=rows, device=candidates.device
        )
    )
    chain_speculative_sampling_triton(
        predicts=predicts,
        accept_index=indices,
        accept_token_num=num_accepted,
        candidates=local_ids,
        retrive_index=retrieve,
        retrive_next_token=next_token,
        retrive_next_sibling=sibling,
        uniform_samples=torch.rand(bs, rows - 1, device=candidates.device),
        uniform_samples_for_final_sampling=torch.rand(bs, device=candidates.device),
        target_probs=p,
        draft_probs=q,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    if cutoff_verify_lens is None:
        correct_len, trim = num_accepted, torch.zeros_like(num_accepted)
    else:
        correct_len, trim = CapCorrectLen.execute(
            correct_len=num_accepted, verify_lens=cutoff_verify_lens
        )
    # Use the per-request, per-row mapping: the same slot on two rows can
    # represent different vocabulary tokens. A degenerate residual falls back
    # to the highest target score, never to the synthetic reject slot.
    slots = gather_two_level_bonus_triton(
        accept_index=indices, predicts=predicts, correct_len=correct_len
    )
    row = torch.arange(bs, device=candidates.device)
    fallback = (
        0 if target.best_slots is None else target.best_slots[row, correct_len.long()]
    )
    slots = torch.where(slots < target.token_ids.shape[-1], slots, fallback)
    bonus = target.token_ids[row, correct_len.long(), slots]
    return correct_len, bonus.long(), trim


def sample_forced_bonus(
    target: ForcedTargetCandidates, correct_len: torch.Tensor
) -> torch.Tensor:
    row = torch.arange(correct_len.shape[0], device=correct_len.device)
    cols = correct_len.long()
    slot = torch.multinomial(target.probs[row, cols], num_samples=1).squeeze(-1)
    return target.token_ids[row, cols, slot]


def write_forced_spec_logprobs(
    target, batch, logits_output, output_tokens, *, pack_output: bool = False
) -> None:
    """Report filtered target logprobs using the existing SGLang response layout."""
    bs, rows, k = target.token_ids.shape
    ids = target.token_ids.view(-1, k)
    logprobs = target.logprobs.view(-1, k)
    floor = torch.finfo(logprobs.dtype).min

    def lookup(token_ids, vocab_ids, lp):
        return (
            lp.masked_fill(vocab_ids != token_ids, -torch.inf).amax(-1).clamp_min(floor)
        )

    counts = batch.top_logprobs_nums
    requested_topk = min(k, max(counts)) if counts and any(counts) else 0
    ppu_top5 = (
        k == 1024
        and requested_topk == 5
        and logprobs.is_cuda
        and logprobs.dtype == torch.float32
        and is_sail()
    )
    fused_top5 = (
        ppu_top5
        and ids.dtype == torch.int32
        and ids.stride(1) == logprobs.stride(1) == 1
        and envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.get()
    )
    direct_pack = (
        pack_output
        and fused_top5
        and output_tokens.device == logprobs.device
        and output_tokens.dtype in (torch.int32, torch.int64)
        and output_tokens.is_contiguous()
        and output_tokens.numel() == bs * rows
    )
    if direct_pack:
        assert len(counts) == bs
        logits_output.packed_decode_logprobs = PackedDecodeLogprobs(
            fused_packed_logprob_top5(logprobs, ids, output_tokens),
            bs,
            rows,
            tuple(min(n, requested_topk) for n in counts),
        )
        logits_output.next_token_logprobs = None
    else:
        selected = lookup(output_tokens.view(-1, 1), ids, logprobs).view(bs, rows)
        logits_output.next_token_logprobs = selected
    if requested_topk and not direct_pack:
        if fused_top5:
            values, top_ids = fused_logprob_top5(logprobs, ids)
        else:
            if ppu_top5 and envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5.get():
                values, slots = ppu_deepselect_topk(
                    logprobs, requested_topk, sorted=True
                )
                slots = slots.long()
            else:
                values, slots = logprobs.topk(requested_topk, dim=-1)
            top_ids = ids.gather(-1, slots)
            values = values.clamp_min(floor)
        if pack_output:
            logits_output.packed_decode_logprobs = PackedDecodeLogprobs.pack(
                selected, values, top_ids, counts
            )
            logits_output.next_token_logprobs = None
        else:
            requested = [n for n in counts for _ in range(rows)]
            logits_output.next_token_top_logprobs_val = [
                row[:n] for row, n in zip(values, requested)
            ]
            logits_output.next_token_top_logprobs_idx = [
                row[:n] for row, n in zip(top_ids, requested)
            ]
    if batch.token_ids_logprobs and any(
        x is not None for x in batch.token_ids_logprobs
    ):
        requested = [x or [] for x in batch.token_ids_logprobs for _ in range(rows)]
        values = []
        for row, tokens in enumerate(requested):
            token_ids = torch.tensor(tokens, dtype=torch.int64, device=ids.device)
            values.append(lookup(token_ids[:, None], ids[row], logprobs[row]))
        logits_output.next_token_token_ids_logprobs_val = values
        logits_output.next_token_token_ids_logprobs_idx = requested


def try_write_greedy_spec_logprobs(
    batch, logits_output, output_tokens, *, force_topk, pack_output
):
    """Report bounded greedy logprobs without changing acceptance or token IDs.

    Like DeepInfer, forced candidates are normalized at temperature 1e-5
    without request TopP/TopK filtering. This deliberately differs from the
    default, untempered full-vocabulary SGLang greedy-logprob convention.
    """
    logits = logits_output.next_token_logits
    counts = batch.top_logprobs_nums
    rows = output_tokens.numel()
    if (
        not pack_output
        or force_topk != 1024
        or not is_sail()
        or not envs.SGLANG_DSPARK_PPU_FUSED_LOGPROB_TOP5.get()
        or not envs.SGLANG_DSPARK_PPU_UNSORTED_TOPK.get()
        or not batch.sampling_info.is_all_greedy
        or not counts
        or max(counts) != 5
        or min(counts) < 0
        or logits is None
        or not logits.is_cuda
        or logits.dtype != torch.float32
        or logits.ndim != 2
        or logits.shape[0] != rows
        or logits.shape[1] < 1024
        or logits.stride(1) != 1
        or not output_tokens.is_contiguous()
        or output_tokens.dtype not in (torch.int32, torch.int64)
        or output_tokens.device != logits.device
        or rows % len(counts)
    ):
        return False
    scores, token_ids = _deepselect_unsorted(logits, 1024)
    bs, stride = len(counts), rows // len(counts)
    info = batch.sampling_info
    lp, probs, best = normalize_unsorted_candidates(
        scores,
        info.temperatures,
        info.top_ps,
        info.top_ks,
        rows_per_request=stride,
        filter_p=False,
        filter_k=False,
        greedy=True,
    )
    target = ForcedTargetCandidates(
        token_ids.view(bs, stride, 1024),
        lp.view(bs, stride, 1024),
        probs.view(bs, stride, 1024),
        best.view(bs, stride),
    )
    write_forced_spec_logprobs(
        target, batch, logits_output, output_tokens, pack_output=True
    )
    return True

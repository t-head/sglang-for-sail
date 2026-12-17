"""Compact Markov proposal probabilities and vocabulary-ID alignment."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit


class CompactDraftProbs(NamedTuple):
    token_ids: torch.Tensor
    probs: torch.Tensor

    @classmethod
    def empty(cls, bs: int, gamma: int, k: int, device) -> "CompactDraftProbs":
        return cls(
            torch.empty((bs, gamma, k), dtype=torch.int32, device=device),
            torch.empty((bs, gamma, k), dtype=torch.float32, device=device),
        )

    def take(self, rows: slice, step: int | slice = slice(None)) -> "CompactDraftProbs":
        return CompactDraftProbs(self.token_ids[rows, step], self.probs[rows, step])


@triton.jit
def _filter_and_store(
    Values,
    Ids,
    Temps,
    Ks,
    Ps,
    GreedyIds,
    Filtered,
    OutIds,
    OutProbs,
    ID_STRIDE: tl.constexpr,
    VALUE_STRIDE: tl.constexpr,
    OUT_STRIDE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < K
    v = tl.load(Values + row * VALUE_STRIDE + i, valid, other=-float("inf")).to(
        tl.float32
    )
    ids = tl.load(Ids + row * ID_STRIDE + i, valid, other=-1).to(tl.int32)
    temp = tl.load(Temps + row)
    request_k = tl.load(Ks + row)
    request_p = tl.load(Ps + row)
    greedy = temp == 0.0
    # Match the score-ordered legacy Markov filter. Use the original
    # normalization for finding the nucleus, not the top-k-limited mass.
    scaled = tl.div_rn(v, tl.where(greedy, 1.0, temp))
    weights = tl.exp(scaled - tl.max(scaled, 0))
    probs = tl.div_rn(weights, tl.sum(weights, 0))
    cdf = tl.cumsum(probs, 0)
    prev = tl.gather(cdf, tl.maximum(i - 1, 0), 0)
    keep = valid & (
        (i == 0)
        | (
            ((request_p >= 1.0) | (prev < request_p))
            & ((request_k <= 0) | (i < request_k))
        )
    )
    tl.store(Filtered + row * K + i, tl.where(keep, v, -float("inf")), valid)
    weights = tl.where(keep, weights, 0.0)
    q = tl.div_rn(weights, tl.sum(weights, 0))
    greedy_id = tl.load(GreedyIds + row).to(tl.int32)
    # The actual greedy token may lie outside a tied Top-K set.
    ids = tl.where(greedy, tl.where(i == 0, greedy_id, -1), ids)
    q = tl.where(greedy, tl.where(i == 0, 1.0, 0.0), q)
    tl.store(OutIds + row * OUT_STRIDE + i, ids, valid)
    tl.store(OutProbs + row * OUT_STRIDE + i, q, valid)


def filter_markov_and_save_probs(
    values, ids, temperatures, top_ks, top_ps, greedy_ids, out
):
    rows, k = values.shape
    filtered = torch.empty_like(values, memory_format=torch.contiguous_format)
    _filter_and_store[(rows,)](
        values,
        ids,
        temperatures,
        top_ks,
        top_ps,
        greedy_ids,
        filtered,
        out.token_ids,
        out.probs,
        ids.stride(0),
        values.stride(0),
        out.token_ids.stride(0),
        k,
        triton.next_power_of_2(k),
        num_warps=4,
    )
    return filtered


@triton.jit
def _sort_id_prob(Ids, Probs, Packed, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    token = tl.load(Ids + row * K + i, i < K, other=-1)
    q = tl.load(Probs + row * K + i, i < K, other=0.0)
    token = tl.where(token >= 0, token, 0x7FFFFFFF).to(tl.int64)
    packed = (token << 32) | q.to(tl.uint32, bitcast=True).to(tl.int64)
    packed = tl.sort(packed, descending=False)
    tl.store(Packed + row * K + i, packed, i < K)


@triton.jit
def _lookup(Packed, row, token, K: tl.constexpr, ROUNDS: tl.constexpr):
    lo = (token * 0).to(tl.int32)
    hi = lo + K
    for _ in range(ROUNDS):
        mid = (lo + hi) // 2
        # A lane that converged to K may not read the next row.
        value = tl.load(Packed + row * K + mid, mid < K, other=0x7FFFFFFFFFFFFFFF)
        advance = (lo < hi) & ((value >> 32) < token)
        hi = tl.where((lo < hi) & ~advance, mid, hi)
        lo = tl.where(advance, mid + 1, lo)
    value = tl.load(Packed + row * K + lo, lo < K, other=0x7FFFFFFFFFFFFFFF)
    return tl.where(
        (token >= 0) & ((value >> 32) == token) & (lo < K),
        value.to(tl.uint32).to(tl.float32, bitcast=True),
        0.0,
    )


@triton.jit
def _align_probs(
    Draft,
    TargetIds,
    TargetProbs,
    Proposals,
    CandidateSlots,
    P,
    Q,
    GAMMA: tl.constexpr,
    KD: tl.constexpr,
    KT: tl.constexpr,
    ROUNDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    bs_row = row // GAMMA
    step = row % GAMMA
    verify_row = bs_row * (GAMMA + 1) + step
    i = tl.arange(0, BLOCK)
    t = tl.load(TargetIds + verify_row * KT + i, i < KT, other=-1)
    p = tl.load(TargetProbs + verify_row * KT + i, i < KT, other=0.0)
    proposal = tl.load(Proposals + verify_row + 1)
    aligned = _lookup(Draft, row, t, KD, ROUNDS)
    slot = tl.min(tl.where((i < KT) & (t == proposal), i, KT), 0)
    # Preserve q(proposal) even if Verify assigned it zero probability by
    # excluding it from its shortlist. Do not renormalize the intersection.
    q_extra = _lookup(Draft, row, proposal, KD, ROUNDS)
    tl.store(CandidateSlots + verify_row + 1, slot.to(tl.int64))
    if step == 0:
        tl.store(CandidateSlots + verify_row, 0)
    tl.store(P + verify_row * (KT + 1) + i, p, i < KT)
    tl.store(Q + row * (KT + 1) + i, aligned, i < KT)
    tl.store(P + verify_row * (KT + 1) + KT, 0.0)
    tl.store(Q + row * (KT + 1) + KT, tl.where(slot == KT, q_extra, 0.0))
    if step == GAMMA - 1:
        # After accepting every draft token, the bonus uses the extra Verify row.
        bonus = tl.load(TargetProbs + (verify_row + 1) * KT + i, i < KT, other=0.0)
        tl.store(P + (verify_row + 1) * (KT + 1) + i, bonus, i < KT)
        tl.store(P + (verify_row + 1) * (KT + 1) + KT, 0.0)


@cache_once
def _jit_align_compact_module():
    return load_jit(
        "dspark_align_compact",
        cuda_files=["speculative/dspark_align_compact.cuh"],
        cuda_wrappers=[("run", "align_compact")],
    )


def _can_align_ppu_hash(draft, target_ids, target_probs, candidates):
    bs = candidates.shape[0]
    return (
        candidates.is_cuda
        and bs in (8, 16, 32, 64, 128, 256)
        and candidates.shape == (bs, 4)
        and candidates.dtype == torch.int64
        and draft.probs.shape == draft.token_ids.shape == (bs, 3, 1024)
        and target_ids.shape == target_probs.shape == (bs, 4, 1024)
        and target_ids.dtype == draft.token_ids.dtype == torch.int32
        and target_probs.dtype == draft.probs.dtype == torch.float32
        and all(
            v.device == candidates.device and v.is_contiguous()
            for v in (
                draft.token_ids,
                draft.probs,
                target_ids,
                target_probs,
                candidates,
            )
        )
    )


def align_compact_draft(
    draft, target_ids, target_probs, candidates, *, try_ppu_hash=False
):
    bs, gamma, kd = draft.probs.shape
    kt = target_probs.shape[-1]
    assert target_ids.shape == target_probs.shape == (bs, gamma + 1, kt)
    assert candidates.shape == (bs, gamma + 1)
    ids = torch.empty_like(candidates, memory_format=torch.contiguous_format)
    p = target_probs.new_empty((bs, gamma + 1, kt + 1))
    q = target_probs.new_empty((bs, gamma, kt + 1))
    if try_ppu_hash and _can_align_ppu_hash(
        draft, target_ids, target_probs, candidates
    ):
        _jit_align_compact_module().run(
            draft.token_ids,
            draft.probs,
            target_ids,
            target_probs,
            candidates,
            ids,
            p,
            q,
        )
        return ids, p, q
    packed = draft.token_ids.new_empty((bs, gamma, kd), dtype=torch.int64)
    _sort_id_prob[(bs * gamma,)](
        draft.token_ids.contiguous(),
        draft.probs.contiguous(),
        packed,
        kd,
        triton.next_power_of_2(kd),
        num_warps=4,
    )
    _align_probs[(bs * gamma,)](
        packed,
        target_ids.contiguous(),
        target_probs.contiguous(),
        candidates.contiguous(),
        ids,
        p,
        q,
        gamma,
        kd,
        kt,
        kd.bit_length(),
        triton.next_power_of_2(kt),
        num_warps=4,
    )
    return ids, p, q

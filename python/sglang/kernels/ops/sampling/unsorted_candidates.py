"""Filter a compact, unordered candidate set without sorting its logits."""

import torch
import triton
import triton.language as tl


@triton.jit
def _normalize_candidates(
    Scores,
    Temperatures,
    TopPs,
    TopKs,
    Probs,
    Logprobs,
    BestSlots,
    SCORE_STRIDE: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    FILTER_P: tl.constexpr,
    FILTER_K: tl.constexpr,
    GREEDY: tl.constexpr,
):
    row = tl.program_id(0)
    req = row // ROWS_PER_REQUEST
    slot = tl.arange(0, BLOCK)
    neg_inf = float("-inf")
    scores = tl.load(Scores + row * SCORE_STRIDE + slot, slot < K, other=neg_inf)
    if GREEDY:
        # DeepInfer clamps zero temperature to 1e-5 and removes request
        # top-p/top-k filtering. Center first to retain near-tied logits.
        maximum = tl.max(scores, 0)
        scores = tl.div_rn(scores - maximum, 1e-5)
    else:
        scores = tl.div_rn(scores, tl.load(Temperatures + req))
    valid = (slot < K) & (scores > neg_inf) & (scores < float("inf"))
    best_score = tl.max(tl.where(valid, scores, neg_inf), 0)
    best = tl.min(tl.where(valid & (scores == best_score), slot, BLOCK), 0)
    has_valid = best < BLOCK
    best = tl.where(has_valid, best, 0)
    centered = tl.where(valid, scores - tl.where(has_valid, best_score, 0.0), neg_inf)
    weights = tl.exp(centered)
    keep = valid
    p = tl.load(TopPs + req) if FILTER_P else 1.0
    k = tl.load(TopKs + req) if FILTER_K else K
    p_active = p < 1.0
    k_active = (k > 0) & (k < K)
    if has_valid & (p_active | k_active):
        # Find the highest logit threshold with enough mass OR enough tokens.
        # This selects the stricter prefix without moving the candidate slots.
        # Canonicalize +/- zero to give equal logits the same key.
        bits = tl.where(scores == 0.0, 0.0, scores).to(tl.uint32, bitcast=True)
        sign = tl.full((), 0x80000000, tl.uint32)
        keys = tl.where((bits & sign) != 0, ~bits, bits ^ sign)
        cutoff = tl.full((), 0, tl.uint32)
        mass_target = p * tl.sum(weights, 0)
        for i in range(32):
            probe = cutoff | (tl.full((), 1, tl.uint32) << (31 - i))
            above = (keys >= probe) & valid
            mass = tl.sum(tl.where(above, weights, 0.0), 0)
            count = tl.sum(above.to(tl.int32), 0)
            hit_p = p_active & (mass > 0) & (mass >= mass_target)
            hit_k = k_active & (count >= k)
            cutoff = tl.where(hit_p | hit_k, probe, cutoff)

        higher = valid & (keys > cutoff)
        equal = valid & (keys == cutoff)
        tie_budget = tl.full((), K, tl.int32)
        if p_active:
            mass_above = tl.sum(tl.where(higher, weights, 0.0), 0)
            weight_at_cutoff = tl.max(tl.where(equal, weights, 0.0), 0)
            needed = tl.div_rn(
                mass_target - mass_above,
                tl.where(weight_at_cutoff > 0.0, weight_at_cutoff, 1.0),
            )
            p_budget = tl.ceil(tl.minimum(tl.maximum(needed, 1.0), K)).to(tl.int32)
            # If top-k picked the stricter cutoff there may be fewer equal
            # elements than this budget; the cumsum naturally clamps to those.
            tie_budget = p_budget
        if k_active:
            count_above = tl.sum(higher.to(tl.int32), 0)
            tie_budget = tl.minimum(tie_budget, tl.maximum(k - count_above, 0))
        keep = higher | (equal & (tl.cumsum(equal.to(tl.int32), 0) <= tie_budget))

    # Stable in candidate-slot order at tied boundaries. For entirely masked
    # rows, emit a valid one-hot distribution instead of NaNs.
    keep = keep | ((slot == best) & ~has_valid)
    centered = tl.where(has_valid, centered, 0.0)
    weights = tl.where(keep, tl.exp(centered), 0.0)
    denom = tl.sum(weights, 0)
    tl.store(Probs + row * K + slot, weights / denom, slot < K)
    lp = tl.where(keep, centered - tl.log(denom), neg_inf)
    tl.store(Logprobs + row * K + slot, lp, slot < K)
    tl.store(BestSlots + row, best)


def normalize_unsorted_candidates(
    scores: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    rows_per_request: int,
    filter_p: bool,
    filter_k: bool,
    greedy: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return logprobs, probs and best slots in the input candidate order."""
    rows, k = scores.shape
    assert rows % rows_per_request == 0 and 0 < k <= 2048
    assert scores.dtype == torch.float32 and scores.stride(1) == 1
    probs = scores.new_empty((rows, k))
    logprobs = torch.empty_like(probs)
    best = torch.empty(rows, dtype=torch.int64, device=scores.device)
    if rows:
        _normalize_candidates[(rows,)](
            scores,
            temperatures.contiguous(),
            top_ps.contiguous(),
            top_ks.contiguous(),
            probs,
            logprobs,
            best,
            scores.stride(0),
            rows_per_request,
            k,
            triton.next_power_of_2(k),
            filter_p,
            filter_k,
            greedy,
            num_warps=4,
        )
    return logprobs, probs, best

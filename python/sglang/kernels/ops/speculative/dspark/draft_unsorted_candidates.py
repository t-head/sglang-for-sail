"""Filter a compact, unordered candidate set without sorting its logits."""

import triton
import triton.language as tl


@triton.jit
def _sum_three(a0, a1, a2, b0, b1, b2):
    return a0 + b0, a1 + b1, a2 + b2


@triton.jit
def _draft_p_cutoff(keys, valid, weights, mass_target):
    highest = tl.max(tl.where(valid, keys, 0), 0)
    lowest = tl.min(tl.where(valid, keys, 0xFFFFFFFF), 0)
    span = highest ^ lowest
    rest = span
    leading_bit = 0
    for i in tl.static_range(4, -1, -1):
        jump = 1 << i
        high_word = rest >> jump
        leading_bit += tl.where(high_word != 0, jump, 0)
        rest = tl.where(high_word != 0, high_word, rest)
    # Skip bits common to every candidate, and resolve two bits per reduction.
    pair = leading_bit // 2
    shift = tl.minimum((pair + 1) * 2, 31)
    prefix = (highest >> shift) << shift
    cutoff = tl.where(span == 0, highest, tl.where(pair == 15, 0, prefix))
    steps = tl.where(span == 0, 0, pair + 1)
    for i in range(steps):
        bit = tl.full((), 1, tl.uint32) << (2 * (pair - i))
        p1 = cutoff | bit
        p2 = cutoff | (bit << 1)
        p3 = p1 | p2
        m1, m2, m3 = tl.reduce(
            (
                tl.where(valid & (keys >= p1), weights, 0.0),
                tl.where(valid & (keys >= p2), weights, 0.0),
                tl.where(valid & (keys >= p3), weights, 0.0),
            ),
            axis=0,
            combine_fn=_sum_three,
        )
        cutoff = tl.where(
            (m3 > 0) & (m3 >= mass_target),
            p3,
            tl.where(
                (m2 > 0) & (m2 >= mass_target),
                p2,
                tl.where((m1 > 0) & (m1 >= mass_target), p1, cutoff),
            ),
        )
    return cutoff


@triton.jit
def _filter_unsorted_weights(
    scores,
    p,
    k,
    slot,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    DRAFT_RADIX4: tl.constexpr = False,
):
    neg_inf = float("-inf")
    valid = (slot < K) & (scores > neg_inf) & (scores < float("inf"))
    best_score = tl.max(tl.where(valid, scores, neg_inf), 0)
    best = tl.min(tl.where(valid & (scores == best_score), slot, BLOCK), 0)
    has_valid = best < BLOCK
    best = tl.where(has_valid, best, 0)
    centered = tl.where(valid, scores - tl.where(has_valid, best_score, 0.0), neg_inf)
    weights = tl.exp(centered)
    keep = valid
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
        if DRAFT_RADIX4 and p_active & ~k_active:
            cutoff = _draft_p_cutoff(keys, valid, weights, mass_target)
        else:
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
    return keep, centered, weights, best

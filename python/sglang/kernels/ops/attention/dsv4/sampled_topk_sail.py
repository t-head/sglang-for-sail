"""Exact token-only selection for long, paged BF16 indexer rows on SAIL."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

from .topk import topk_transform_bf16_small
from .utils import make_name


@cache_once
def _sampled_topk_module():
    return load_jit(
        make_name("sampled_topk_sail"),
        cuda_files=["deepseek_v4/sampled_topk_sail.cuh"],
        cuda_wrappers=[
            ("compact", "SampledTopK::compact"),
            ("repair", "SampledTopK::repair"),
            ("compact_union", "SampledTopK::compact_union"),
            ("repair_union", "SampledTopK::repair_union"),
        ],
    )


@triton.jit
def _predict_cutoff(
    scores,
    lengths,
    cutoff,
    counts,
    inverse,
    STRIDE: tl.constexpr,
    SAMPLES: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    row = tl.program_id(0)
    length = tl.load(lengths + row)
    if length <= 4096:
        threshold = -float("inf")
    else:
        i = tl.arange(0, SAMPLES)
        groups = SAMPLES // 8
        # Spread coalesced eight-token spans over the entire valid row.
        group = i // 8
        offset = (group * 73 + 19) % tl.maximum(1, length // groups - 7)
        pos = group * length // groups + offset + i % 8
        if INDIRECT:
            block = tl.load(inverse + row * 2048 + pos // 8)
            values = tl.load(
                scores + row * STRIDE + block * 8 + pos % 8, block >= 0, -float("inf")
            ).to(tl.float32)
        else:
            values = tl.load(scores + row * STRIDE + pos).to(tl.float32)
        best = tl.topk(values, 64)
        # Target three times as many winners as required. The exact census
        # below validates the prediction for every row and graph replay.
        rank = tl.minimum(63, tl.maximum(0, 512 * SAMPLES * 3 // length - 1))
        threshold = tl.sum(tl.where(tl.arange(0, 64) == rank, best, 0.0), 0)
    tl.store(cutoff + row, tl.where(threshold == 0, 0.0, threshold))
    tl.store(counts + row * 2, 0)
    tl.store(counts + row * 2 + 1, 0)


@triton.jit
def _finish_compaction(lengths, cutoff, counts, scores, slots, ties, compact_lengths):
    row = tl.program_id(0)
    limit = tl.minimum(tl.load(lengths + row), 512)
    greater = tl.load(counts + row * 2)
    equal = tl.load(counts + row * 2 + 1)
    fits = (greater <= 4096) & (greater + equal >= limit)
    take = tl.maximum(0, limit - greater)
    i = tl.arange(0, 512)
    mask = (i < take) & fits
    physical = tl.load(ties + row * 512 + i, mask, 0)
    tl.store(scores + row * 4096 + greater + i, tl.load(cutoff + row), mask)
    tl.store(slots + row * 4096 + greater + i, physical, mask)
    tl.store(compact_lengths + row, tl.where(fits, greater + take, 0))


def topk_transform_sampled(
    scores, lengths, page_table, output, page_size, *, union_inverse=None
):
    """Write the unordered highest-scoring pool slots, padding short rows with -1."""
    rows = scores.shape[0]
    cutoff = scores.new_empty(rows, dtype=torch.float32)
    counts = lengths.new_empty((rows, 2))
    compact = scores.new_empty((rows, 4096))
    slots = lengths.new_empty((rows, 4096))
    ties = lengths.new_empty((rows, 512))
    compact_lengths = torch.empty_like(lengths)
    module = _sampled_topk_module()
    indirect = union_inverse is not None
    samples = 256 if indirect or scores.shape[1] == 16384 else 1024
    _predict_cutoff[(rows,)](
        scores,
        lengths,
        cutoff,
        counts,
        union_inverse,
        scores.stride(0),
        samples,
        indirect,
        num_warps=4,
    )
    if indirect:
        module.compact_union(
            scores,
            lengths,
            page_table,
            counts,
            cutoff,
            compact,
            slots,
            ties,
            union_inverse,
        )
    else:
        module.compact(
            scores, lengths, page_table, counts, cutoff, compact, slots, ties, page_size
        )
    _finish_compaction[(rows,)](
        lengths, cutoff, counts, compact, slots, ties, compact_lengths
    )
    topk_transform_bf16_small(compact, compact_lengths, slots, output, 1)
    if indirect:
        module.repair_union(scores, lengths, page_table, counts, output, union_inverse)
    else:
        module.repair(scores, lengths, page_table, counts, output, page_size)

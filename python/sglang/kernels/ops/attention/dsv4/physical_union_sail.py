"""Share physical eight-token index-K blocks across four verify queries."""

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

from .utils import make_name


@cache_once
def _union_module():
    return load_jit(
        make_name("physical_block_union_sail"),
        cuda_files=["deepseek_v4/physical_union_sail.cuh"],
        cuda_wrappers=[("build", "PhysicalBlockUnion::run")],
    )


def prepare_physical_union(blocks, row_lengths, num_pages):
    import deep_gemm

    physical = blocks.new_empty((256, 8192))
    inverse = blocks.new_empty((1024, 2048))
    group_lengths = blocks.new_empty((1024, 1))
    _union_module().build(
        blocks,
        row_lengths.reshape(-1),
        num_pages * 16,
        physical,
        inverse,
        group_lengths,
    )
    owners = torch.arange(1024, device=blocks.device, dtype=torch.int32) // 4
    plan = deep_gemm.get_paged_mqa_logits_metadata(
        group_lengths,
        128,
        deep_gemm.get_num_sms(),
        indices=owners,
        metadata_extra=(1, 32, 128, torch.int8),
    )
    return physical, inverse, group_lengths, owners, plan


@triton.jit
def _restore_scores(scores, inverse, lengths, output, TILE: tl.constexpr):
    row = tl.program_id(0)
    token = tl.program_id(1) * TILE + tl.arange(0, TILE)
    block = tl.load(inverse + row * 2048 + token // 8)
    valid = (token < tl.load(lengths + row)) & (block >= 0)
    value = tl.load(scores + row * 65536 + block * 8 + token % 8, valid, -float("inf"))
    tl.store(output + row * 16384 + token, value)


def _union_scores(data, metadata):
    import deep_gemm

    physical, inverse, group_lengths, owners, plan = metadata
    scores = deep_gemm.fp4_physical_union_mqa_logits(
        (data.q_fp4, data.q_sf),
        data.k_cache,
        data.weights.to(torch.bfloat16),
        physical,
        group_lengths,
        owners,
        plan,
    )
    return scores


def physical_union_topk(data, metadata, row_lengths, physical_blocks, output):
    from .sampled_topk_sail import topk_transform_sampled

    topk_transform_sampled(
        _union_scores(data, metadata),
        row_lengths.reshape(-1),
        physical_blocks,
        output,
        8,
        union_inverse=metadata[1],
    )


def physical_union_logits(data, metadata, row_lengths):
    scores = _union_scores(data, metadata)
    inverse = metadata[1]
    output = scores.new_empty((1024, 16384))
    _restore_scores[(1024, 32)](scores, inverse, row_lengths, output, 512, num_warps=4)
    return output

"""Synthetic physical-expert routing for benchmarks, never model inference.

Round-robin physical slots in rank-major storage. With equally sized token
shards, global slots form a contiguous interval: physical-expert counts differ
by at most one, and EP-rank totals differ by at most one. Unequal/padded shards
remain valid but are not promised exact global balance. No communication or
host readback is added. Graph replay reads the current device row bound.
"""

import math
import struct

import torch
import triton
import triton.language as tl


@triton.jit
def _physical_routing_kernel(
    ids,
    weights,
    valid_rows,
    stride_im,
    stride_ik,
    stride_wm,
    stride_wk,
    num_ranks,
    experts_per_rank,
    shard_rank,
    num_shards,
    layer_offset,
    weight,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_BOUND: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK_K)
    # Interleave equal DP shards to avoid any dependence on their launch order.
    global_row = row.to(tl.int64) * num_shards + shard_rank
    deal = global_row * K + col + layer_offset
    physical_id = (deal % num_ranks) * experts_per_rank + (
        deal // num_ranks
    ) % experts_per_rank
    active = tl.full((), True, tl.int1)
    if HAS_BOUND:
        active = row < tl.load(valid_rows)
    tl.store(
        ids + row * stride_im + col * stride_ik,
        tl.where(active, physical_id, -1),
        col < K,
    )
    tl.store(
        weights + row * stride_wm + col * stride_wk,
        tl.where(active, weight, 0.0),
        col < K,
    )


@triton.jit
def _physical_routing_packed(
    ids,
    weights,
    valid_rows,
    layer_offset,
    shard_rank,
    weight,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    EP: tl.constexpr,
    EXPERTS_PER_RANK: tl.constexpr,
    HAS_BOUND: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, col = offset // K, offset % K
    base = shard_rank * K + col + layer_offset
    physical = (base % EP) * EXPERTS_PER_RANK + (
        row * K + base // EP
    ) % EXPERTS_PER_RANK
    valid = row < tl.load(valid_rows) if HAS_BOUND else row < ROWS
    tl.store(ids + offset, tl.where(valid, physical.to(tl.int64), -1), row < ROWS)
    tl.store(weights + offset, tl.where(valid, weight, 0.0), row < ROWS)


def _float32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


def can_absorb_mock_scale(weights: torch.Tensor, scale: float) -> bool:
    # Match the two FP32 roundings of Triton store followed by torch.mul.
    # Keep the existing multiply for unsupported types or signed-zero cases.
    return weights.dtype == torch.float32 and math.isfinite(scale) and 0 < scale <= 1e6


def simulate_physical_routing(
    ids: torch.Tensor,
    weights: torch.Tensor,
    num_physical_experts: int,
    *,
    num_ranks: int,
    token_shard_rank: int,
    num_token_shards: int,
    layer_id: int | None = None,
    num_token_non_padded: torch.Tensor | None = None,
    weight_scale: float = 1.0,
    post_weight_scale: float | None = None,
) -> None:
    """Write synthetic rank-major IDs and uniform weights in place.

    A device scalar bounds valid rows on replay; padding gets ID -1 and weight
    zero. An optional FP32 post-scale preserves the rounding of a separate
    multiply for the supported benchmark-only MegaGate path.
    """
    if ids.ndim != 2 or ids.shape != weights.shape:
        raise ValueError("Expected matching [rows, top_k] ID and weight tensors")
    if num_ranks <= 0 or num_physical_experts <= 0 or num_physical_experts % num_ranks:
        raise ValueError("Physical experts must be a positive multiple of EP size")
    if not 0 <= token_shard_rank < num_token_shards:
        raise ValueError("Invalid token shard")
    rows, k = ids.shape
    if k > num_physical_experts:
        raise ValueError("top_k exceeds physical experts")
    if rows == 0 or k == 0:
        return
    if ids.device != weights.device or ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected co-located integer IDs and floating weights")
    if not weights.is_floating_point():
        raise ValueError("Expected floating weights")
    if num_token_non_padded is not None:
        if (
            num_token_non_padded.numel() != 1
            or num_token_non_padded.device != ids.device
        ):
            raise ValueError("Row bound must be a co-located device scalar")
    weight = weight_scale / k
    if post_weight_scale is not None:
        if not can_absorb_mock_scale(weights, post_weight_scale):
            raise ValueError("Expected a supported FP32 physical-route post-scale")
        weight = _float32(_float32(weight) * _float32(post_weight_scale))
    offset = 0 if layer_id is None else layer_id
    bound = num_token_non_padded if num_token_non_padded is not None else ids
    if (
        num_ranks == num_token_shards
        and num_ranks in (32, 64)
        and rows <= 32
        and k in (3, 6)
        and num_physical_experts - num_ranks in (64, 384)
        and 0 <= offset < 1 << 20
        and ids.is_contiguous()
        and weights.is_contiguous()
        and weights.dtype == torch.float32
    ):
        _physical_routing_packed[(triton.cdiv(rows * k, 128),)](
            ids,
            weights,
            bound,
            offset,
            token_shard_rank,
            weight,
            ROWS=rows,
            K=k,
            EP=num_ranks,
            EXPERTS_PER_RANK=num_physical_experts // num_ranks,
            HAS_BOUND=num_token_non_padded is not None,
            BLOCK=128,
            num_warps=4,
        )
        return
    _physical_routing_kernel[(rows,)](
        ids,
        weights,
        bound,
        ids.stride(0),
        ids.stride(1),
        weights.stride(0),
        weights.stride(1),
        num_ranks,
        num_physical_experts // num_ranks,
        token_shard_rank,
        num_token_shards,
        offset,
        weight,
        K=k,
        BLOCK_K=triton.next_power_of_2(k),
        HAS_BOUND=num_token_non_padded is not None,
    )

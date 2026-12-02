"""Fused replay-prep state-indices kernel for the mamba cuda-graph path.

``MambaAttnBackendBase._replay_metadata`` refreshes the captured per-bs
``state_indices_list`` buffer before every cuda-graph replay. The reference
form is a chain of dispatched aten ops whose host cost shows up in the bs=1
MTP inter-phase seam:

    req_pool_indices[valid_bs:] = 0             # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]   # get_mamba_indices gather
    mamba_indices = translate(mamba_indices)    # identity for the static pool
    mamba_indices[valid_bs:] = -1               # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

This module fuses that chain into a single launch.
"""

from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl


class ReplaySlotIndirection(NamedTuple):
    generations: torch.Tensor
    ple_mapping: Optional[torch.Tensor]
    out_groups: torch.Tensor
    out_ple: torch.Tensor
    out_generations: torch.Tensor


@triton.jit
def _refresh_replay_state_indices(
    req_pool_indices_ptr,
    mamba_map_ptr,
    out_ptr,
    v2p_ptr,
    offs,
    in_range,
    valid,
    HAS_V2P: tl.constexpr,
):
    req = tl.load(req_pool_indices_ptr + offs, mask=valid, other=0)
    raw_idx = tl.load(mamba_map_ptr + req, mask=valid, other=0)
    idx = raw_idx
    if HAS_V2P:
        # Must gather before the padding sentinel, as the reference chain does.
        idx = tl.load(v2p_ptr + idx, mask=valid, other=0)
    out_val = tl.where(valid, idx.to(tl.int32), -1)
    tl.store(out_ptr + offs, out_val, mask=in_range)
    # Preserve the reference chain's side effect: padded rows of the static
    # req_pool_indices buffer are zeroed so captured kernels that gather
    # with them stay in-bounds.
    tl.store(req_pool_indices_ptr + offs, 0, mask=in_range & (~valid))
    return req, raw_idx, out_val


@triton.jit(do_not_specialize=["valid_bs", "total_bs"])
def _fused_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    v2p_ptr,  # (num_slots + 1,) int64 — mamba virtual->physical, or unused
    valid_bs,
    total_bs,
    BS_UPPER: tl.constexpr,
    HAS_V2P: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    _refresh_replay_state_indices(
        req_pool_indices_ptr,
        mamba_map_ptr,
        out_ptr,
        v2p_ptr,
        offs,
        in_range,
        valid,
        HAS_V2P,
    )


@triton.jit(do_not_specialize=["valid_bs", "total_bs"])
def _fused_indirect_replay_state_indices_kernel(
    req_pool_indices_ptr,  # (total_bs,) int64 — static replay buffer
    mamba_map_ptr,  # (req_pool_size,) int32 — req_index_to_mamba_index_mapping
    out_ptr,  # (total_bs,) int32 — state_indices_list[bs - 1]
    v2p_ptr,  # (num_slots + 1,) int64 — mamba virtual->physical, or unused
    generations_ptr,
    ple_mapping_ptr,
    out_groups_ptr,
    out_ple_ptr,
    out_generations_ptr,
    valid_bs,
    total_bs,
    BS_UPPER: tl.constexpr,
    HAS_V2P: tl.constexpr,
    HAS_PLE_MAPPING: tl.constexpr,
):
    offs = tl.arange(0, BS_UPPER)
    in_range = offs < total_bs
    valid = offs < valid_bs
    req, raw_idx, out_val = _refresh_replay_state_indices(
        req_pool_indices_ptr,
        mamba_map_ptr,
        out_ptr,
        v2p_ptr,
        offs,
        in_range,
        valid,
        HAS_V2P,
    )
    live = valid & (out_val >= 0)
    ple = raw_idx
    if HAS_PLE_MAPPING:
        ple = tl.load(ple_mapping_ptr + req, mask=live, other=0)
    # Padded requests read the generation stored at row zero, just as the
    # separate gather did after the padded ids were cleared.
    generation = tl.load(generations_ptr + req, mask=in_range, other=0)
    tl.store(out_groups_ptr + offs, tl.where(live, req, -1), mask=in_range)
    tl.store(out_ple_ptr + offs, tl.where(live, ple, -1), mask=in_range)
    tl.store(out_generations_ptr + offs, generation, mask=in_range)


def fused_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    v2p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fill the captured replay state-indices buffer in one launch.

    Mapping gather + padding sentinel + store into ``out_state_indices``, plus
    the reference chain's side effect of zeroing the padded rows of
    ``req_pool_indices``. Rows ``[valid_bs, total_bs)`` are padding: they get
    the ``-1`` sentinel (mamba kernels skip ``state_idx < 0``) and their
    ``req_pool_indices`` entries are zeroed.

    ``v2p`` is the mamba virtual->physical slot table, for a pool whose slot
    ids are virtual (the unified memory pool). Pass None when the mapping
    already yields physical slots (the static hybrid pool). The unified
    allocator runs the mamba sub-pool at page_size 1, so its translate is a
    plain table gather and folds into this launch.

    Returns the filled ``out_state_indices[:total_bs]`` view.
    """
    _fused_replay_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        v2p,
        valid_bs,
        total_bs,
        # Floored so one compiled variant serves every replay batch size.
        BS_UPPER=max(triton.next_power_of_2(total_bs), 64),
        HAS_V2P=v2p is not None,
    )
    return out_state_indices[:total_bs]


def fused_indirect_replay_state_indices(
    *,
    req_pool_indices: torch.Tensor,
    mamba_index_mapping: torch.Tensor,
    out_state_indices: torch.Tensor,
    valid_bs: int,
    total_bs: int,
    slot_indirection: ReplaySlotIndirection,
    v2p: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Refresh working state, intermediate groups, PLE slots and generations."""
    _fused_indirect_replay_state_indices_kernel[(1,)](
        req_pool_indices,
        mamba_index_mapping,
        out_state_indices,
        v2p,
        *slot_indirection,
        valid_bs,
        total_bs,
        BS_UPPER=max(triton.next_power_of_2(total_bs), 64),
        HAS_V2P=v2p is not None,
        HAS_PLE_MAPPING=slot_indirection.ple_mapping is not None,
    )
    return out_state_indices[:total_bs]

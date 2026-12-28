"""Translate committed cache locations to the draft SWA pool."""

import os

import torch
import triton
import triton.language as tl

_DYNAMIC_TAIL = os.environ.get("DP64_DYNAMIC_SWA_TAIL") == "1"


@triton.jit
def _committed_swa_locations(
    LOC,
    MAP,
    LENS,
    OUT,
    N: tl.constexpr,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


@triton.jit(do_not_specialize=["N"])
def _committed_swa_tail(
    LOC,
    MAP,
    LENS,
    OUT,
    N,
    WIDTH: tl.constexpr,
    MAP_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(LENS + i // WIDTH, i < N, other=0)
    committed = (i < N) & (i % WIDTH < length)
    loc = tl.load(LOC + i, committed, other=0).to(tl.int64)
    # Preserve torch indexing for an unused negative location.
    loc = tl.where(loc < 0, loc + MAP_SIZE, loc)
    swa = tl.load(MAP + loc, committed, other=-1).to(tl.int32)
    tl.store(OUT + i, swa, i < N)


def committed_swa_locations(cache_loc, full_to_swa_mapping, commit_lens, width):
    assert cache_loc.numel() == commit_lens.numel() * width
    out = torch.empty_like(cache_loc, dtype=torch.int32)
    if cache_loc.numel():
        # Keep power-of-two capture shapes unchanged. Avoid a new JIT for
        # each shrinking batch during request completion.
        rows = commit_lens.numel()
        kernel = (
            _committed_swa_tail
            if _DYNAMIC_TAIL and rows & (rows - 1)
            else _committed_swa_locations
        )
        kernel[(triton.cdiv(cache_loc.numel(), 256),)](
            cache_loc,
            full_to_swa_mapping,
            commit_lens,
            out,
            cache_loc.numel(),
            width,
            full_to_swa_mapping.numel(),
            256,
        )
    return out

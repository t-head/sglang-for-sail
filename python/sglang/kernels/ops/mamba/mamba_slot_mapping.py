"""Commit accepted speculative states by updating only live request mappings."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["N"])
def _commit_slots(
    Mapping,
    LiveGeneration,
    Req,
    Step,
    Group,
    Generation,
    N,
    Capacity: tl.constexpr,
    Groups: tl.constexpr,
    Base: tl.constexpr,
    Draft: tl.constexpr,
    CHECK_GENERATION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(Req + i, i < N, -1).to(tl.int64)
    step = tl.load(Step + i, i < N, -1).to(tl.int64)
    group = tl.load(Group + i, i < N, -1).to(tl.int64)
    valid = (i < N) & (req >= 0) & (req < Capacity)
    valid &= (group >= 0) & (group < Groups) & (step >= 0) & (step < Draft)
    if CHECK_GENERATION:
        generation = tl.load(Generation + i, i < N, -1)
        current = tl.load(LiveGeneration + req, valid, -2)
        valid &= current == generation
    # Do not write invalid rows at all: graph padding can repeat a live req=0.
    # A masked-out old-value store would race that live request's valid store.
    tl.store(Mapping + req, Base + group * Draft + step, valid)


def commit_slots(
    mapping,
    live_generations,
    req,
    steps,
    groups,
    generations,
    *,
    spec_base,
    draft_rows,
    num_groups,
):
    """Update request-to-state mappings in place without copying SSM/conv state.

    All tensors are contiguous 1-D tensors on the same GPU. ``mapping`` is
    int32 and ``live_generations`` is int64, both indexed by request row.
    ``req``, ``steps`` and ``groups`` are equally sized int32/int64 tensors.
    A valid entry maps ``req[i]`` to the physical speculative state row
    ``spec_base + groups[i] * draft_rows + steps[i]``. The caller must allocate
    that speculative range and submit at most one valid entry per request row.

    Negative or out-of-range request rows, groups (outside ``num_groups``),
    and steps (outside ``draft_rows``) are skipped without writing. If supplied,
    ``generations`` is an equally sized int64 tensor: entries whose generation
    differs from ``live_generations[req[i]]`` are also skipped, preventing an
    old commit from changing a reassigned request row. ``None`` disables this
    generation check.
    """
    if req.numel():
        _commit_slots[(triton.cdiv(req.numel(), 128),)](
            mapping,
            live_generations,
            req,
            steps,
            groups,
            generations,
            req.numel(),
            mapping.numel(),
            num_groups,
            spec_base,
            draft_rows,
            CHECK_GENERATION=generations is not None,
            BLOCK=128,
        )

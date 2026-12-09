import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows", "local_rows"])
def _prepare_swa_slots(
    FullSlots,
    Mapping,
    Slots,
    QkvSlots,
    LocalSlots,
    rows,
    local_rows,
    WRITE_LOCAL: tl.constexpr,
    MAPPING_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    full_slot = tl.load(FullSlots + row, row < rows, other=0)
    full_slot = tl.where(full_slot < 0, full_slot + MAPPING_SIZE, full_slot)
    slot = tl.load(Mapping + full_slot, row < rows, other=0).to(tl.int32)
    tl.store(Slots + row, slot, row < rows)
    if WRITE_LOCAL:
        tl.store(LocalSlots + row, row, row < local_rows)
    else:
        tl.store(QkvSlots + row, tl.where(slot == 0, -1, slot), row < rows)


def prepare_swa_slots(full_slots, mapping, local_rows):
    rows = full_slots.numel()
    slots = torch.empty((rows,), dtype=torch.int32, device=full_slots.device)
    qkv_slots = torch.empty_like(slots) if not local_rows else None
    local_slots = (
        torch.empty((local_rows,), dtype=torch.int32, device=full_slots.device)
        if local_rows
        else None
    )
    if rows:
        # Full-cache slot -1 indexes the last entry, like PyTorch indexing.
        _prepare_swa_slots[(triton.cdiv(rows, 128),)](
            full_slots,
            mapping,
            slots,
            qkv_slots,
            local_slots,
            rows,
            local_rows,
            local_slots is not None,
            mapping.numel(),
            128,
        )
    return slots, qkv_slots, local_slots


@triton.jit(do_not_specialize=["rank_rows"])
def _store_rank_ordered_rows(
    Gathered,
    Slots,
    GatherIndex,
    Cache,
    rank_rows,
    CP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGES: tl.constexpr,
    PAGE_WORDS: tl.constexpr,
    ROW_WORDS: tl.constexpr,
    HAS_INDEX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Slots are int32; widen before computing offsets so caches larger than
    # 8 GiB do not wrap a signed 32-bit word offset.
    slot = tl.load(Slots + row).to(tl.int64)
    if (slot > 0) & (slot < PAGES * PAGE_SIZE):
        if HAS_INDEX:
            source = tl.load(GatherIndex + row)
        else:
            source = row % CP_SIZE * rank_rows + row // CP_SIZE
        col = tl.arange(0, BLOCK)
        words = tl.load(Gathered + source * ROW_WORDS + col, col < ROW_WORDS, other=0)
        offset = slot // PAGE_SIZE * PAGE_WORDS + slot % PAGE_SIZE * ROW_WORDS
        tl.store(Cache + offset + col, words, col < ROW_WORDS)


def store_rank_ordered_rows(
    gathered, slots, gather_index, cache, rank_rows, cp_size, page_size
):
    row_bytes = gathered.shape[1]
    row_words = row_bytes // 4
    _store_rank_ordered_rows[(slots.numel(),)](
        gathered.view(torch.int32),
        slots,
        gather_index,
        cache.view(torch.int32),
        rank_rows,
        cp_size,
        page_size,
        cache.shape[0],
        cache.stride(0) // 4,
        row_words,
        gather_index is not None,
        triton.next_power_of_2(row_words),
    )

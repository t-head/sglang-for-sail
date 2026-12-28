"""Page-table translation for the PPU DeepSelect wheel."""

import triton
import triton.language as tl


@triton.jit
def _map_topk_slots_kernel(
    Indices,
    Table,
    Out,
    idx_stride,
    table_stride,
    out_stride,
    width,
    pages,
    fill,
    PAGE_SIZE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    idx = tl.load(Indices + row * idx_stride + col, mask, -1)
    page = idx // PAGE_SIZE
    valid = mask & (idx >= 0) & (page < pages)
    physical = tl.load(Table + row * table_stride + page, valid, 0)
    slot = physical * PAGE_SIZE + idx % PAGE_SIZE
    tl.store(Out + row * out_stride + col, tl.where(valid, slot, fill), mask)


def _map_topk_slots(indices, page_table, page_size, out, fill):
    rows, width = indices.shape
    if rows and width:
        _map_topk_slots_kernel[(rows, triton.cdiv(width, 256))](
            indices,
            page_table,
            out,
            indices.stride(0),
            page_table.stride(0),
            out.stride(0),
            width,
            page_table.shape[1],
            fill,
            page_size,
            256,
        )
    return out

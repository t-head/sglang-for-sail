"""Mark physical page64 blocks owned by a FlashMLA prefill request."""

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["seq_len"])
def _mark_request_pages(
    table, flags, seq_len, total_rows: tl.constexpr, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    current = tl.load(table + offsets, offsets < seq_len, other=-1)
    previous = tl.load(
        table + offsets - 1, (offsets > 0) & (offsets < seq_len), other=-1
    )
    valid = (current >= 0) & (current < total_rows) & (offsets < seq_len)
    previous_valid = (previous >= 0) & (previous < total_rows)
    page = tl.where(valid, current // 64, 0)
    # Repeated page IDs in separate runs still produce one flag per page.
    first_of_run = (~previous_valid) | (page != previous // 64)
    tl.atomic_or(flags + page, 1, mask=valid & first_of_run, sem="relaxed")


def mark_request_pages(table, count):
    if (
        not isinstance(table, torch.Tensor)
        or not table.is_cuda
        or table.dtype != torch.int32
        or table.ndim != 2
        or table.shape[0] != 1
        or table.stride(1) != 1
    ):
        raise ValueError(
            "expected a CUDA int32 request table [1, L] with contiguous rows"
        )
    if not isinstance(count, int) or count < 0 or count % 64:
        raise ValueError("page64 physical canvas required")
    seq_len = table.shape[1]
    flags = torch.zeros((count // 64,), dtype=torch.int32, device=table.device)
    if seq_len and count:
        _mark_request_pages[(triton.cdiv(seq_len, 1024),)](
            table, flags, seq_len, count, BLOCK=1024, num_warps=4
        )
    return flags

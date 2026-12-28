"""SAIL SM89+ fused metadata helpers for DSV4 verify and indexer metadata.

Each helper replaces a burst of tiny PyTorch elementwise/index kernels that the
target-verify metadata build and paged-indexer row prep used to launch one by
one (and capture into metadata glue graphs). All kernels are pure device-side
with fixed grid shapes, so they are CUDA Graph capture safe.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _sail_uniform_verify_layout_kernel(
    SEQLENS,
    REQ,
    SEQ_EXTENDED,
    SEQ_CASUAL,
    REQ_REPEATED,
    INDEXER_REQ,
    qo_len,
    draft_tokens,
    num_tokens,
    total_rows,
    bs,
    SEQ_I64: tl.constexpr,
    REQ_I64: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = row < total_rows
    real = row < num_tokens
    req_row = tl.minimum(row // qo_len, bs - 1)
    req_val = tl.load(REQ + req_row, mask=valid, other=0).to(tl.int64)
    seq_val = tl.load(SEQLENS + req_row, mask=valid, other=0).to(tl.int64)
    col = row - (row // qo_len) * qo_len
    causal = seq_val + draft_tokens - qo_len + 1 + col
    causal = tl.where(real, causal, 1)
    extended = seq_val + draft_tokens
    if SEQ_I64:
        tl.store(
            SEQ_EXTENDED + req_row,
            extended.to(tl.int64),
            mask=valid & real & (col == 0),
        )
        tl.store(SEQ_CASUAL + row, causal.to(tl.int64), mask=valid)
    else:
        tl.store(
            SEQ_EXTENDED + req_row,
            extended.to(tl.int32),
            mask=valid & real & (col == 0),
        )
        tl.store(SEQ_CASUAL + row, causal.to(tl.int32), mask=valid)
    if REQ_I64:
        tl.store(REQ_REPEATED + row, req_val.to(tl.int64), mask=valid)
    else:
        tl.store(REQ_REPEATED + row, req_val.to(tl.int32), mask=valid)
    idx_val = tl.where(real, req_val, -(row.to(tl.int64) + 1)).to(tl.int32)
    tl.store(INDEXER_REQ + row, idx_val, mask=valid)


def sail_uniform_verify_layout(
    *,
    seq_lens: torch.Tensor,
    req_pool_indices: torch.Tensor,
    qo_len: int,
    draft_tokens: int,
    num_tokens: int,
    total_rows: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused ``seq_lens + draft``, uniform verify expansion, and SAIL mask.

    Returns ``(seq_lens_extended, seq_lens_casual, req_pool_indices_repeated,
    indexer_request_indices)`` matching the torch ops in
    ``make_forward_metadata_from_raw_verify`` bit for bit.
    """
    bs = seq_lens.numel()
    if qo_len <= 0 or draft_tokens <= 0 or bs <= 0:
        raise ValueError(
            f"sail_uniform_verify_layout needs positive qo_len, draft_tokens and bs, "
            f"got {qo_len=}, {draft_tokens=}, {bs=}"
        )
    if req_pool_indices.numel() != bs:
        raise ValueError("req_pool_indices must contain one owner per request")
    if num_tokens != bs * qo_len:
        raise ValueError(
            f"sail_uniform_verify_layout expects num_tokens={bs * qo_len}, "
            f"got {num_tokens}"
        )
    if total_rows < num_tokens:
        raise ValueError(
            f"sail_uniform_verify_layout expects total_rows>={num_tokens}, "
            f"got {total_rows}"
        )
    device = seq_lens.device
    seq_extended = torch.empty(seq_lens.shape, dtype=seq_lens.dtype, device=device)
    seq_casual = torch.empty(total_rows, dtype=seq_lens.dtype, device=device)
    req_repeated = torch.empty(total_rows, dtype=req_pool_indices.dtype, device=device)
    indexer_req = torch.empty(total_rows, dtype=torch.int32, device=device)
    BLOCK = 128
    grid = (triton.cdiv(total_rows, BLOCK),)
    _sail_uniform_verify_layout_kernel[grid](
        seq_lens.contiguous(),
        req_pool_indices.contiguous(),
        seq_extended,
        seq_casual,
        req_repeated,
        indexer_req,
        qo_len,
        draft_tokens,
        num_tokens,
        total_rows,
        bs,
        SEQ_I64=seq_lens.dtype == torch.int64,
        REQ_I64=req_pool_indices.dtype == torch.int64,
        BLOCK=BLOCK,
    )
    return seq_extended, seq_casual, req_repeated, indexer_req


@triton.jit
def _sail_prepare_indexer_rows_kernel(
    LENS,
    REQ,
    OUT_LENS,
    OUT_REQ,
    OUT_SCHED,
    rows,
    WRITE_REQ: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    req = tl.load(REQ + row, mask=mask, other=-1).to(tl.int64)
    lens = tl.load(LENS + row, mask=mask, other=0).to(tl.int32)
    # Sign-test the int32 cast, not the int64 owner: an int64 value that wraps
    # negative in int32 (e.g. 2**31) must mask its length like the torch path.
    req32 = req.to(tl.int32)
    out_len = tl.where(req32 < 0, 0, lens).to(tl.int32)
    sched = tl.where(out_len == 0, -(row.to(tl.int64) + 1).to(tl.int32), req32).to(
        tl.int32
    )
    tl.store(OUT_LENS + row, out_len, mask=mask)
    tl.store(OUT_SCHED + row, sched, mask=mask)
    if WRITE_REQ:
        tl.store(OUT_REQ + row, req32, mask=mask)


def sail_prepare_indexer_rows(
    *,
    compressed_seq_lens: torch.Tensor,
    request_indices: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused SAIL paged-indexer row prep for one compress ratio.

    Replaces ``request_indices.to(int32).contiguous()``,
    ``c_seq_lens.masked_fill(request_indices < 0, 0)`` and the per-schedule
    ``arange / ==0 / where`` dummy-id construction with one launch. Returns
    ``(masked_seq_lens int32, request_indices int32, schedule_indices int32)``.
    """
    rows = compressed_seq_lens.numel()
    if request_indices.numel() != rows:
        raise ValueError(
            f"sail_prepare_indexer_rows needs one owner per query row, "
            f"got {request_indices.numel()} owners for {rows} rows"
        )
    device = compressed_seq_lens.device
    out_lens = torch.empty(rows, dtype=torch.int32, device=device)
    out_sched = torch.empty(rows, dtype=torch.int32, device=device)
    need_req_write = not (
        request_indices.dtype == torch.int32 and request_indices.is_contiguous()
    )
    if need_req_write:
        out_req = torch.empty(rows, dtype=torch.int32, device=device)
    else:
        out_req = request_indices
    BLOCK = 128
    grid = (triton.cdiv(rows, BLOCK),)
    _sail_prepare_indexer_rows_kernel[grid](
        compressed_seq_lens.contiguous(),
        request_indices.contiguous(),
        out_lens,
        out_req,
        out_sched,
        rows,
        WRITE_REQ=need_req_write,
        BLOCK=BLOCK,
    )
    return out_lens, out_req, out_sched


@triton.jit
def _sail_repeat_indices_kernel(
    REQ,
    OUT,
    repeats,
    total,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < total
    val = tl.load(REQ + row // repeats, mask=mask, other=0).to(tl.int64)
    tl.store(OUT + row, val, mask=mask)


def sail_repeat_indices(
    req: torch.Tensor, repeats: int, num_tokens: int | None = None
) -> torch.Tensor:
    """``torch.repeat_interleave(req.to(torch.int64), repeats)`` in one launch."""
    repeats = int(repeats)
    total = req.numel() * repeats
    if num_tokens is not None and num_tokens != total:
        raise ValueError(
            f"sail_repeat_indices expects num_tokens={total}, got {num_tokens}"
        )
    out = torch.empty(total, dtype=torch.int64, device=req.device)
    BLOCK = 256
    grid = (triton.cdiv(total, BLOCK),)
    _sail_repeat_indices_kernel[grid](
        req.contiguous(), out, repeats, total, BLOCK=BLOCK
    )
    return out

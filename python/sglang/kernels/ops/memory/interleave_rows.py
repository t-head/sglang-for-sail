"""Coalesced row copies between interleaved CP rank and sequence order."""

import math

import torch
import triton
import triton.language as tl


# Row counts stay runtime arguments: they change with every batch, and specializing on
# them would compile and load another kernel for each distinct token count.
@triton.jit(do_not_specialize=["input_rows", "rank_rows"])
def _interleave_rows_kernel(
    X,
    Y,
    input_rows,
    rank_rows,
    WIDTH: tl.constexpr,
    CP_SIZE: tl.constexpr,
    TO_RANK_MAJOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    rank_rows_i64 = tl.cast(rank_rows, tl.int64)
    input_rows_i64 = tl.cast(input_rows, tl.int64)
    if TO_RANK_MAJOR:
        source = (row % rank_rows_i64) * CP_SIZE + (row // rank_rows_i64)
    else:
        source = (row % CP_SIZE) * rank_rows_i64 + (row // CP_SIZE)
    value = tl.load(
        X + source * WIDTH + col, (col < WIDTH) & (source < input_rows_i64), other=0
    )
    tl.store(Y + row * WIDTH + col, value, col < WIDTH)


def interleave_rows(
    x: torch.Tensor,
    cp_size: int,
    output_rows: int,
    *,
    to_rank_major: bool = False,
) -> torch.Tensor:
    """Reorder contiguous rows; zero-pad sequence-to-rank copies when needed.

    Rank-major input/output consists of equally sized, contiguous rank blocks.
    ``output_rows`` trims rank padding when restoring sequence order. This is a
    local copy and performs no communication.
    """
    assert x.device.type != "cpu" and x.is_contiguous() and x.ndim >= 2
    assert cp_size > 0 and output_rows >= 0
    rank_total = output_rows if to_rank_major else x.shape[0]
    sequence_total = x.shape[0] if to_rank_major else output_rows
    assert rank_total % cp_size == 0 and sequence_total <= rank_total
    out = x.new_empty((output_rows, *x.shape[1:]))
    width = math.prod(x.shape[1:])
    if output_rows and width:
        block = min(triton.next_power_of_2(width), 8192)
        _interleave_rows_kernel[(output_rows, triton.cdiv(width, block))](
            x,
            out,
            x.shape[0],
            rank_total // cp_size,
            width,
            cp_size,
            to_rank_major,
            block,
            num_warps=8 if block >= 2048 else 4,
        )
    return out


def interleave_rows_quant_fp8(
    x: torch.Tensor,
    cp_size: int,
    output_rows: int,
    *,
    to_rank_major: bool = False,
    return_raw: bool = False,
):
    """Fused interleave_rows + dynamic per-token FP8 E4M3 quantization.

    Returns ``(x_q, x_scale)`` when ``return_raw=False`` (zero intermediate
    BF16 materialization), or ``((x_q, x_scale), x_raw)`` when ``return_raw=True``.
    """
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import (
        per_token_quant_fp8_interleave,
        per_token_quant_fp8_interleave_dual,
    )

    assert x.is_cuda and x.is_contiguous() and x.ndim == 2
    assert cp_size > 0 and output_rows >= 0
    rank_total = output_rows if to_rank_major else x.shape[0]
    sequence_total = x.shape[0] if to_rank_major else output_rows
    assert rank_total % cp_size == 0 and sequence_total <= rank_total
    width = x.shape[1]
    out_q = torch.empty(
        (output_rows, width), dtype=torch.float8_e4m3fn, device=x.device
    )
    out_s = torch.empty((output_rows, 1), dtype=torch.float32, device=x.device)
    out_raw = (
        torch.empty((output_rows, width), dtype=x.dtype, device=x.device)
        if return_raw
        else None
    )
    if output_rows and width:
        rank_rows = rank_total // cp_size
        if return_raw:
            per_token_quant_fp8_interleave_dual(
                x, out_q, out_s, out_raw, cp_size, rank_rows, to_rank_major
            )
        else:
            per_token_quant_fp8_interleave(
                x, out_q, out_s, cp_size, rank_rows, to_rank_major
            )
    if return_raw:
        return (out_q, out_s), out_raw
    return out_q, out_s

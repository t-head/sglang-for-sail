import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_fp8_row(values):
    maximum = tl.max(tl.abs(values), axis=0)
    scale = tl.div_rn(maximum, 448.0)
    inverse = tl.where(scale == 0.0, 0.0, tl.div_rn(1.0, scale))
    quantized = tl.minimum(tl.maximum(values * inverse, -448.0), 448.0)
    return quantized.to(tl.float8e4nv, fp_downcast_rounding="rtne").to(tl.uint8, bitcast=True), scale


@triton.jit
def _per_row_quant_fp8_strided_kernel(
    x, q, scales, rows: tl.constexpr, columns: tl.constexpr,
    stride_head: tl.constexpr, stride_row: tl.constexpr, block: tl.constexpr,
):
    index = tl.program_id(0)
    head = index // rows
    row = index % rows
    cols = tl.arange(0, block)
    values = tl.load(x + head * stride_head + row * stride_row + cols,
                     mask=cols < columns, other=0.0).to(tl.float32)
    quantized, scale = _quantize_fp8_row(values)
    tl.store(q + index * columns + cols, quantized, mask=cols < columns)
    tl.store(scales + index, scale)


@triton.jit
def _per_token_quant_fp8_head_major(
    x, q, scales, columns: tl.constexpr, width: tl.constexpr,
    stride_head: tl.constexpr, stride_row: tl.constexpr, block: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, block)
    offsets = (cols // columns) * stride_head + row * stride_row + cols % columns
    values = tl.load(x + offsets, mask=cols < width, other=0.0).to(tl.float32)
    quantized, scale = _quantize_fp8_row(values)
    tl.store(q + row * width + cols, quantized, mask=cols < width)
    tl.store(scales + row, scale)


def _check_input(x):
    assert x.ndim == 3 and x.dtype == torch.bfloat16 and x.device.type == "cuda"
    assert x.shape[0] > 0 and x.shape[2] > 0 and x.stride(2) == 1


def per_row_quant_fp8_strided(x):
    _check_input(x)
    heads, rows, columns = x.shape
    q = torch.empty((heads, rows, columns), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((heads, rows, 1), dtype=torch.float32, device=x.device)
    if rows:
        _per_row_quant_fp8_strided_kernel[(heads * rows,)](
            x, q.view(torch.uint8), scales, rows, columns, x.stride(0), x.stride(1),
            triton.next_power_of_2(columns), num_warps=4,
        )
    return q, scales


def per_token_quant_fp8_head_major(x):
    _check_input(x)
    heads, rows, columns = x.shape
    width = heads * columns
    q = torch.empty((rows, width), dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    if rows:
        _per_token_quant_fp8_head_major[(rows,)](
            x, q.view(torch.uint8), scales, columns, width, x.stride(0), x.stride(1),
            triton.next_power_of_2(width), num_warps=16 if width >= 8192 else 4,
        )
    return q, scales

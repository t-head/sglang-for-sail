"""Fused BF16 query clamp and E4M3 conversion for PPU FlashMLA."""

import triton
import triton.language as tl


@triton.jit
def _prepare_q_fp8_kernel(
    q_ptr,
    output_ptr,
    stride_0: tl.constexpr,
    stride_1: tl.constexpr,
    stride_2: tl.constexpr,
    CONTIGUOUS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    if CONTIGUOUS:
        offset = i
    else:
        token = i // 36864
        head = (i // 576) % 64
        feature = i % 576
        offset = (token * stride_0 + head * stride_1 + feature * stride_2).to(tl.int64)
    # 64 * 576 is divisible by BLOCK, so there are no partial programs.
    x = tl.load(q_ptr + offset).to(tl.float32)
    # Preserve NaNs: min/max on some backends can otherwise erase them.
    value = tl.where(x != x, x, tl.minimum(tl.maximum(x, -448.0), 448.0))  # noqa: PLR0124
    tl.store(output_ptr + i, value.to(tl.float8e4nv, fp_downcast_rounding="rtne"))


def prepare_q(q):
    """Clamp and cast a BF16 [M, 64, 576] query to contiguous E4M3."""
    import torch

    if not isinstance(q, torch.Tensor):
        raise TypeError("q must be a torch.Tensor")
    if not q.is_cuda:
        raise ValueError("q must be an actual CUDA tensor")
    if q.dtype != torch.bfloat16:
        raise TypeError("q must have dtype torch.bfloat16")
    if q.ndim != 3 or tuple(q.shape[1:]) != (64, 576):
        raise ValueError("q must have shape [M,64,576]")

    output = torch.empty(tuple(q.shape), device=q.device, dtype=torch.float8_e4m3fn)
    if q.numel():
        strides = tuple(q.stride())
        block = 2048
        with torch.cuda.device(q.device):
            _prepare_q_fp8_kernel[(q.numel() // block,)](
                q,
                output,
                *strides,
                CONTIGUOUS=strides == (36864, 576, 1),
                BLOCK=block,
                num_warps=4,
            )
    return output

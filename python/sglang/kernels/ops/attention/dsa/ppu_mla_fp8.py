"""PPU FP8 prefill input conversions for the native FlashMLA path."""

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


@triton.jit
def _convert_pool_kernel(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    total_rows: int,
    output_stride_0: int,
    input_nope_q_stride_0: int,
    input_nope_s_stride_0: int,
    input_rope_stride_0: int,
    NUM_NOPE_BLOCKS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TOKENS_PER_PROG: tl.constexpr,
):
    """Convert every physical row without compacting its cache index space."""
    pid = tl.program_id(0)
    offs_t = pid * TOKENS_PER_PROG + tl.arange(0, TOKENS_PER_PROG)  # [T]
    row_in_range = offs_t < total_rows
    is_real = row_in_range
    # Tail lanes remain masked; every real physical row is converted.
    paged = offs_t.to(tl.int64)
    # 64-bit output row offsets: total_rows * 576 can exceed int32 for
    # very large gathered buffers.
    offs_t64 = offs_t.to(tl.int64)

    offs_g = tl.arange(0, NUM_NOPE_BLOCKS)  # [G] dequant groups
    offs_i = tl.arange(0, GROUP_SIZE)  # [I] elems within a group

    # a. nope: [T, G, I] fp8 block; the (G, I) plane spans the contiguous
    #    DIM_NOPE bytes of one cache row.
    ptr_q = (
        input_nope_q_ptr
        + paged[:, None, None] * input_nope_q_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    y_q = tl.load(ptr_q, mask=is_real[:, None, None], other=0.0).to(tl.float32)
    ptr_s = input_nope_s_ptr + paged[:, None] * input_nope_s_stride_0 + offs_g[None, :]
    y_s = tl.load(ptr_s, mask=is_real[:, None], other=0.0)
    # dequant -> f32 -> requant to fp8; pad rows: (0 * 0) -> +0 -> byte 0x00
    y = (y_q * y_s[:, :, None]).to(tl.float8e4nv)
    dst_q = (
        output_ptr
        + offs_t64[:, None, None] * output_stride_0
        + offs_g[None, :, None] * GROUP_SIZE
        + offs_i[None, None, :]
    )
    tl.store(dst_q, y, mask=row_in_range[:, None, None])

    # b. rope: [T, R] bf16 -> fp8; pad rows: 0.0 -> byte 0x00
    if DIM_ROPE > 0:
        offs_r = tl.arange(0, DIM_ROPE)
        src_r = input_rope_ptr + paged[:, None] * input_rope_stride_0 + offs_r[None, :]
        data = tl.load(src_r, mask=is_real[:, None], other=0.0).to(tl.float8e4nv)
        dst_r = (
            output_ptr
            + offs_t64[:, None] * output_stride_0
            + DIM_NOPE
            + offs_r[None, :]
        )
        tl.store(dst_r, data, mask=row_in_range[:, None])


def convert_pool(packed):
    import torch
    import triton

    if (
        packed.ndim != 3
        or packed.shape[1:] != (1, 656)
        or packed.dtype != torch.float8_e4m3fn
        or not packed.is_cuda
        or packed.stride(-1) != 1
        or packed.stride(0) != 656
    ):
        raise ValueError("expected actual contiguous physical [C,1,656] E4M3 cache")
    c = packed.shape[0]
    if c % 64:
        raise ValueError("page64 physical canvas required")
    rows = packed[:, 0, :]
    latent = rows[:, :512]
    scales = rows[:, 512:528].view(torch.float32)
    rope = rows[:, 528:656].view(torch.bfloat16)
    output = torch.empty((c, 1, 576), dtype=torch.float8_e4m3fn, device=packed.device)
    if c:
        _convert_pool_kernel[(triton.cdiv(c, 4),)](
            output,
            latent,
            scales,
            rope,
            c,
            output.stride(0),
            latent.stride(0),
            scales.stride(0),
            rope.stride(0),
            NUM_NOPE_BLOCKS=4,
            GROUP_SIZE=128,
            DIM_NOPE=512,
            DIM_ROPE=64,
            TOKENS_PER_PROG=4,
            num_warps=4,
        )
    return output

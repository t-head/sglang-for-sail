"""Convert request-owned packed656 pages into the native FP8 physical view."""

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
    page = current // 64
    # Repeated page IDs in separate runs still produce one flag per page.
    first_of_run = (~previous_valid) | (page != previous // 64)
    tl.atomic_or(flags + page, 1, mask=valid & first_of_run, sem="relaxed")


@triton.jit
def _convert_pages(
    output_ptr,
    input_nope_q_ptr,
    input_nope_s_ptr,
    input_rope_ptr,
    flags_ptr,
    output_stride_0: tl.constexpr,
    input_nope_q_stride_0: tl.constexpr,
    input_nope_s_stride_0: tl.constexpr,
    input_rope_stride_0: tl.constexpr,
):
    page = tl.program_id(0)
    if tl.load(flags_ptr + page) != 0:
        groups = tl.arange(0, 4)
        features = tl.arange(0, 128)
        rope_features = tl.arange(0, 64)
        for chunk in range(16):
            rows = (page * 64 + chunk * 4 + tl.arange(0, 4)).to(tl.int64)
            offsets = groups[None, :, None] * 128 + features[None, None, :]
            q = tl.load(
                input_nope_q_ptr + rows[:, None, None] * input_nope_q_stride_0 + offsets
            ).to(tl.float32)
            scales = tl.load(
                input_nope_s_ptr
                + rows[:, None] * input_nope_s_stride_0
                + groups[None, :]
            )
            value = (q * scales[:, :, None]).to(tl.float8e4nv)
            tl.store(
                output_ptr + rows[:, None, None] * output_stride_0 + offsets, value
            )
            rope = tl.load(
                input_rope_ptr
                + rows[:, None] * input_rope_stride_0
                + rope_features[None, :]
            ).to(tl.float8e4nv)
            tl.store(
                output_ptr
                + rows[:, None] * output_stride_0
                + 512
                + rope_features[None, :],
                rope,
            )


def mark_request_pages(table, count):
    seq_len = table.shape[1]
    flags = torch.zeros((count // 64,), dtype=torch.int32, device=table.device)
    _mark_request_pages[(triton.cdiv(seq_len, 1024),)](
        table, flags, seq_len, count, BLOCK=1024, num_warps=4
    )
    return flags


def convert_request_pages(packed, flags):
    """Leave unmarked pages unwritten while preserving physical slot numbers."""
    count = packed.shape[0]
    flat = torch.empty((count, 1, 576), dtype=torch.float8_e4m3fn, device=packed.device)
    rows = packed[:, 0, :]
    latent = rows[:, :512]
    scales = rows[:, 512:528].view(torch.float32)
    rope = rows[:, 528:656].view(torch.bfloat16)
    _convert_pages[(count // 64,)](
        flat,
        latent,
        scales,
        rope,
        flags,
        flat.stride(0),
        latent.stride(0),
        scales.stride(0),
        rope.stride(0),
        num_warps=4,
    )
    return flat

"""Convert marked packed656 KV pages to native FP8 FlashMLA rows."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.kvcache.ppu_mla_fp8 import validate_packed_cache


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
            value = (q * scales[:, :, None]).to(
                tl.float8e4nv, fp_downcast_rounding="rtne"
            )
            tl.store(
                output_ptr + rows[:, None, None] * output_stride_0 + offsets, value
            )
            rope = tl.load(
                input_rope_ptr
                + rows[:, None] * input_rope_stride_0
                + rope_features[None, :]
            ).to(tl.float8e4nv, fp_downcast_rounding="rtne")
            tl.store(
                output_ptr
                + rows[:, None] * output_stride_0
                + 512
                + rope_features[None, :],
                rope,
            )


def convert_request_pages(packed, flags):
    """Leave unmarked pages unwritten while preserving physical slot numbers."""
    count = validate_packed_cache(packed)
    if (
        not isinstance(flags, torch.Tensor)
        or flags.shape != (count // 64,)
        or flags.dtype != torch.int32
        or flags.device != packed.device
        or not flags.is_contiguous()
    ):
        raise ValueError("expected contiguous int32 flags, one per physical page")

    flat = torch.empty((count, 1, 576), dtype=torch.float8_e4m3fn, device=packed.device)
    if not count:
        return flat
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

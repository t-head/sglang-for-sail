"""Guarded DeepGEMM Wv/O projection for local PPU attention."""

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail


class ProjectedOutput:
    """The local projection already includes wo_b."""

    def __init__(self, tensor):
        self.tensor = tensor


def try_project_native(attn, x, sx, a, sa):
    """Prefer DeepGEMM; the cooperative small-row kernel is an independent opt-in."""
    if envs.SGLANG_OPT_PPU_DSV41_DEEPGEMM_WV_O.get():
        projected = try_project(attn, x, sx, a, sa)
        if projected is not None:
            return projected
    if envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.get():
        from sglang.srt.layers.ppu_dsv41_output_projection import (
            try_project as try_small_projection,
        )

        return try_small_projection(attn, x, sx, a, sa)
    return None


def try_project(attn, x, sx, a, sa):
    if (
        not is_sail()
        or get_platform().device_sm != 89
        or attn.attn_tp_size != 1
        or x.ndim != 3
        or not x.is_cuda
    ):
        return None
    m = x.shape[0]
    if not 0 < m <= 262143:
        return None

    b0 = attn.wo_b
    sb = getattr(b0, "weight_scale", None)
    if (
        getattr(b0, "input_scale", None) is not None
        or getattr(b0, "bias", None) is not None
        or sb is None
        or sb.numel() != 5120
        or not sb.is_contiguous()
    ):
        return None
    b = b0.weight.t() if b0.weight.shape == (8192, 5120) else b0.weight
    if sx.shape == (m, 8):
        sx = sx.unsqueeze(-1)
    sb = sb.view(5120, 1)

    fp8, f32 = torch.float8_e4m3fn, torch.float32
    operands = (
        (x, (m, 8, 4096), fp8),
        (sx, (m, 8, 1), f32),
        (a, (8, 1024, 4096), fp8),
        (sa, (8, 1024, 1), f32),
        (b, (5120, 8192), fp8),
        (sb, (5120, 1), f32),
    )
    if any(
        t.shape != shape
        or t.dtype != dtype
        or t.device != x.device
        or not t.is_contiguous()
        or t.data_ptr() % 16
        for t, shape, dtype in operands
    ):
        return None

    import deep_gemm

    fuse = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
    if not callable(fuse):
        return None
    y = x.new_empty((m, 5120), dtype=torch.bfloat16)
    fuse((x, sx), (a, sa), (b, sb), y)
    return ProjectedOutput(y)

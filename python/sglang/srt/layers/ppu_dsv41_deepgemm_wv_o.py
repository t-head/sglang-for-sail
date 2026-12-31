"""Guarded DeepGEMM Wv/O projection for local DSpark Draft attention."""

import torch

from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import is_sail


def _valid_operand(t, shape, dtype, device):
    return (
        t is not None
        and t.shape == shape
        and t.dtype == dtype
        and t.device == device
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
    )


def prepare_wv_o(attn, device, a, sa):
    """Validate the loaded weights and operator before selecting FP8 output."""
    if (
        not is_sail()
        or get_platform().device_sm != 89
        or attn.attn_tp_size != 1
        or device.type != "cuda"
    ):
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
    sb = sb.view(5120, 1)

    fp8, f32 = torch.float8_e4m3fn, torch.float32
    operands = (
        (a, (8, 1024, 4096), fp8),
        (sa, (8, 1024, 1), f32),
        (b, (5120, 8192), fp8),
        (sb, (5120, 1), f32),
    )
    if not all(_valid_operand(t, shape, dtype, device) for t, shape, dtype in operands):
        return None

    try:
        import deep_gemm
    except ImportError:
        return None

    fuse = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
    if not callable(fuse):
        return None
    return fuse, (a, sa), (b, sb)


def project_prepared_wv_o(prepared, x, sx):
    if x.ndim != 3 or not 0 < x.shape[0] <= 262143 or sx is None:
        return None
    m = x.shape[0]
    if sx.shape == (m, 8):
        sx = sx.unsqueeze(-1)
    fuse, wv, o = prepared
    device = wv[0].device
    if not _valid_operand(x, (m, 8, 4096), torch.float8_e4m3fn, device):
        return None
    if not _valid_operand(sx, (m, 8, 1), torch.float32, device):
        return None
    y = x.new_empty((m, 5120), dtype=torch.bfloat16)
    fuse((x, sx), wv, o, y)
    return y


def try_project(attn, x, sx, a, sa):
    if x.ndim != 3 or not 0 < x.shape[0] <= 262143:
        return None
    prepared = prepare_wv_o(attn, x.device, a, sa)
    return None if prepared is None else project_prepared_wv_o(prepared, x, sx)

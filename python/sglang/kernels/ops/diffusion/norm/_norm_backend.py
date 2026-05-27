"""Resolve the CUDA diffusion scale/shift operators on first use."""

from sglang.kernels.ops.diffusion import use_triton_norm

if use_triton_norm():
    from .scale_residual_norm_triton import (
        fused_norm_scale_shift_triton as fused_norm_scale_shift,
    )
    from .scale_residual_norm_triton import (
        fused_scale_residual_norm_scale_shift_triton as fused_scale_residual_norm_scale_shift,
    )
    from .scale_residual_norm_triton import (
        validate_scale_shift,
    )
else:
    from .scale_residual_norm_cutedsl import (
        fused_norm_scale_shift,
        fused_scale_residual_norm_scale_shift,
        validate_scale_shift,
    )

__all__ = [
    "fused_norm_scale_shift",
    "fused_scale_residual_norm_scale_shift",
    "validate_scale_shift",
]

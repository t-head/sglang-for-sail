# SPDX-License-Identifier: Apache-2.0
"""PPU Mega-MoE backend built on DeepGEMM PPU1.7 kernels.

Both native MXFP4 x MXFP4 (``fp4xfp4``, W4A4) and MXFP8 x MXFP4
(``fp8xfp4``, W4A8) are supported. The quant layer picks the family and packs
the expert weights accordingly; ``SGLANG_SAIL_DEEPGEMM_MXFP4_W4A8`` selects
W4A8, and unset selects the native W4A4 kernel. The workspace's ``mma_type``
always mirrors the packed weights.
"""

from __future__ import annotations

from typing import Optional

import torch

_DEFAULT_MMA_TYPE = "fp8xfp4"

# Legacy DeepGEMM entry-point names with the ppu0017_* fallback used by newer
# builds. The quant layer records which family the weights were packed for.
_PPU_MEGA_MOE_KERNELS = {
    "fp4xfp4": ("fp4_fp4_mega_moe", "ppu0017_fp4_fp4_mega_moe"),
    "fp8xfp4": ("fp8_fp4_mega_moe", "ppu0017_fp8_fp4_mega_moe"),
}


# ---------------------------------------------------------------------------
# SGLang glue.
# ---------------------------------------------------------------------------


def _ppu_mega_moe_mma_type(experts) -> Optional[str]:
    mma_type = getattr(experts, "_mega_moe_mma_type", None)
    if mma_type is None:
        mma_type = getattr(experts, "mega_moe_mma_type", None)
    return mma_type


def _ppu_mega_moe_kernel(deep_gemm, mma_type: str):
    names = _PPU_MEGA_MOE_KERNELS.get(mma_type)
    if names is None:
        return None
    for name in names:
        kernel = getattr(deep_gemm, name, None)
        if kernel is not None:
            return kernel
    return None


def _ppu_mega_moe_pre_dispatch(deep_gemm):
    fn = getattr(deep_gemm, "mega_moe_pre_dispatch", None)
    if fn is None:
        fn = getattr(deep_gemm, "ppu0017_mega_moe_pre_dispatch")
    return fn


def _ppu_transform_weights_for_mega_moe(deep_gemm):
    fn = getattr(deep_gemm, "transform_weights_for_mega_moe", None)
    if fn is None:
        fn = getattr(deep_gemm, "ppu0017_transform_weights_for_mega_moe")
    return fn


def is_ppu_mega_moe_available(experts) -> bool:
    mma_type = _ppu_mega_moe_mma_type(experts)
    if _PPU_MEGA_MOE_KERNELS.get(mma_type) is None:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    has_dispatch = (
        getattr(deep_gemm, "mega_moe_pre_dispatch", None) is not None
        or getattr(deep_gemm, "ppu0017_mega_moe_pre_dispatch", None) is not None
    )
    return _ppu_mega_moe_kernel(deep_gemm, mma_type) is not None and has_dispatch


def build_ppu_mega_moe_experts_weights(experts) -> None:
    """Repack this rank's FP4 experts into DeepGEMM's paired PPU1.7 layout.

    The paired gate/up row order is a real copy, so it takes over
    ``w13_weight``: keeping the pre-interleave storage would cost another
    ``2*I*H/2`` bytes per layer (~1.1 GiB for V4.1 Flash).
    """
    import deep_gemm

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _ppu_mega_moe_mma_type(experts) or _DEFAULT_MMA_TYPE
    w13 = experts.w13_weight.data
    w13_sf = experts.w13_weight_scale_inv.data
    w2 = experts.w2_weight.data
    w2_sf = experts.w2_weight_scale_inv.data
    if w13.dtype != torch.int8:
        w13 = w13.view(torch.int8)
    if w2.dtype != torch.int8:
        w2 = w2.view(torch.int8)
    if w13_sf.dtype != torch.float32:
        if w13_sf.dtype == torch.uint8:
            w13_sf = w13_sf.view(torch.float8_e8m0fnu)
        w13_sf = w13_sf.float()
    if w2_sf.dtype != torch.float32:
        if w2_sf.dtype == torch.uint8:
            w2_sf = w2_sf.view(torch.float8_e8m0fnu)
        w2_sf = w2_sf.float()

    experts.mega_l1_weights, experts.mega_l2_weights = (
        _ppu_transform_weights_for_mega_moe(deep_gemm)(
            (w13, w13_sf), (w2, w2_sf), activation="swiglu", mma_type=mma_type
        )
    )
    experts.w13_weight.data = experts.mega_l1_weights.weight
    experts._mega_moe_mma_type = mma_type
    experts.mega_moe_mma_type = mma_type
    experts._mega_moe_weights_built = True


def run_ppu_mega_routed(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buf,
    num_tokens: int,
    *,
    hidden_size: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    import deep_gemm

    mma_type = _ppu_mega_moe_mma_type(experts)
    assert mma_type in _PPU_MEGA_MOE_KERNELS, mma_type
    assert buf.mma_type == mma_type, (buf.mma_type, mma_type)
    kernel = _ppu_mega_moe_kernel(deep_gemm, mma_type)
    assert kernel is not None, mma_type

    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    if routed_scaling_factor != 1.0:
        topk_weights = topk_weights * routed_scaling_factor

    _ppu_mega_moe_pre_dispatch(deep_gemm)(
        x,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        num_tokens,
        group_size=32,
        mma_type=mma_type,
    )
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=x.device,
    )
    kernel_kwargs = {
        "activation": "swiglu",
        "activation_clamp": activation_clamp,
    }
    if mma_type != "fp4xfp4":
        # The native MXFP4 kernel takes no recipe/fast_math knobs.
        kernel_kwargs["recipe"] = (1, 1, 32)
        kernel_kwargs["fast_math"] = True
    kernel(
        y,
        experts.mega_l1_weights,
        experts.mega_l2_weights,
        buf,
        **kernel_kwargs,
    )
    return y[:num_tokens]

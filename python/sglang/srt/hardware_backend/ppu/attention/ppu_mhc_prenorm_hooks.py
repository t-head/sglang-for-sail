"""PPU DSv4.1 independent mHC coefficient projections.

Cache attention and FFN weights once per refresh. V900P uses compensated
BF16x3, other PPUs retain DeepGEMM TF32. MegaMHC boundaries that already
provide coefficients bypass this path.
"""

import torch

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.runtime_context import get_platform

_HC_WEIGHT_SHAPE = (24, 4 * 5120)
# Keep the original independent projection threshold.
_PPU_PRENORM_MIN_ROWS = 1024


def _build_tf32_parts(layer) -> None:
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

    if not ENABLE_JIT_DEEPGEMM:
        return
    import deep_gemm

    if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
        return
    from sglang.kernels.ops.layernorm.mhc import (
        ppu_single_call_hc_prenorm_supported,
        split_tf32_hc_weight,
    )

    if ppu_single_call_hc_prenorm_supported():
        layer._hc_attn_tf32_parts = layer.hc_attn_fn.data.contiguous()
        layer._hc_ffn_tf32_parts = layer.hc_ffn_fn.data.contiguous()
        return

    layer._hc_attn_tf32_parts = split_tf32_hc_weight(layer.hc_attn_fn.data)
    layer._hc_ffn_tf32_parts = split_tf32_hc_weight(layer.hc_ffn_fn.data)


@plugin_hook(
    "sglang.srt.models.deepseek_v4.DeepseekV4DecoderLayer."
    "refresh_mhc_norm_weight_cache",
    type=HookType.AROUND,
)
def _ppu_build_prenorm_parts(original_fn, layer):
    original_fn(layer)
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if (
        not get_platform().is_ppu
        or not layer.hc_pre_from_prev_sublayer
        or layer.hc_attn_fn.shape != _HC_WEIGHT_SHAPE
        or not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        or getattr(layer.config, "model_type", None) != "deepseek_v41"
        or is_batch_invariant_mode_enabled()
    ):
        return
    if get_platform().device_sm == 90:
        from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

        # The original refresh clears both caches and may already split them.
        if layer._hc_attn_bf16_parts is None:
            layer._hc_attn_bf16_parts = split_bf16_hc_weight(
                layer.hc_attn_fn.data.contiguous()
            )
            layer._hc_ffn_bf16_parts = split_bf16_hc_weight(
                layer.hc_ffn_fn.data.contiguous()
            )
            layer._init_hyper_connections()
        return

    _build_tf32_parts(layer)
    if layer._hc_attn_tf32_parts is not None:
        layer._init_hyper_connections()


@plugin_hook(
    "sglang.srt.models.deepseek_v4_mhc._mix_stats_impl",
    type=HookType.AROUND,
)
def _ppu_mix_stats(original_fn, hc, x):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

    if (
        get_platform().is_ppu
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[0] >= _PPU_PRENORM_MIN_ROWS
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        and not is_batch_invariant_mode_enabled()
    ):
        if get_platform().device_sm == 90:
            if hc.bf16_parts is None or x.shape[0] > 65536:
                return original_fn(hc, x)
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_bf16x3 as project,
            )

            parts = hc.bf16_parts
        else:
            if hc.tf32_parts is None:
                return original_fn(hc, x)
            from sglang.kernels.ops.layernorm.mhc import (
                hc_mix_stats_sinkhorn_deepgemm as project,
            )

            parts = hc.tf32_parts

        cfg = hc.cfg
        return project(
            x.flatten(1),
            parts,
            hc.scale,
            hc.base,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
        )
    return original_fn(hc, x)

"""PPU projections for V4.1 boundaries that need independent mHC coefficients.

Prefill uses TF32 DeepGEMM prenorm for large batches. On SAIL SM89, decode and
target verification use fused stats and Sinkhorn, with a compensated BF16×3
projection for the narrow decode grid when split weights are available.
"""

import torch

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.runtime_context import get_platform

_HC_WEIGHT_SHAPE = (24, 4 * 5120)
# PPU DeepGEMM's fixed dispatch cost dominates below 1k rows, the same
# crossover the legacy hc_pre gate uses.
_PPU_DEEPGEMM_MIN_ROWS = 1024


def _sail_prenorm_supported() -> bool:
    platform = get_platform()
    return platform.is_sail and (
        platform.device_sm // 10 == 8 or platform.device_sm == 90
    )


def _build_tf32_parts(layer) -> None:
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

    if not ENABLE_JIT_DEEPGEMM:
        return
    import deep_gemm

    if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
        return
    from sglang.kernels.ops.layernorm.mhc import split_tf32_hc_weight

    layer._hc_attn_tf32_parts = split_tf32_hc_weight(layer.hc_attn_fn.data)
    layer._hc_ffn_tf32_parts = split_tf32_hc_weight(layer.hc_ffn_fn.data)


@plugin_hook(
    "sglang.srt.models.deepseek_v4.DeepseekV4DecoderLayerBase."
    "refresh_mhc_norm_weight_cache",
    type=HookType.AROUND,
)
def _ppu_build_tf32_parts(original_fn, self):
    original_fn(self)
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.models.deepseek_v4_mhc import supports_sail_decode_stats

    if (
        not _sail_prenorm_supported()
        or not self.hc_pre_from_prev_sublayer
        or self.hc_attn_fn.shape != _HC_WEIGHT_SHAPE
        or not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        or getattr(self.config, "model_type", None) != "deepseek_v41"
        or is_batch_invariant_mode_enabled()
    ):
        return
    sm90 = get_platform().device_sm == 90
    if not sm90:
        _build_tf32_parts(self)
    if sm90 or supports_sail_decode_stats():
        from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

        self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
        self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
    if self._hc_attn_bf16_parts is not None or self._hc_attn_tf32_parts is not None:
        self._init_hyper_connections()


def _ppu_decode_mix_stats(hc, x):
    from sglang.kernels.ops.layernorm.mhc import (
        hc_mix_stats_sinkhorn,
        hc_mix_stats_sinkhorn_bf16x3,
    )

    cfg = hc.cfg
    flat = x.flatten(1)
    if hc.bf16_parts is not None and 32 <= flat.shape[0] <= 256:
        return hc_mix_stats_sinkhorn_bf16x3(
            flat,
            hc.bf16_parts,
            hc.scale,
            hc.base,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
            decode_grid=True,
        )
    return hc_mix_stats_sinkhorn(
        flat,
        hc.fn,
        hc.scale,
        hc.base,
        cfg.mult,
        cfg.sinkhorn_iters,
        cfg.rms_eps,
        cfg.eps,
    )


@plugin_hook(
    "sglang.srt.models.deepseek_v4_mhc._mix_stats_impl",
    type=HookType.AROUND,
)
def _ppu_mix_stats_deepgemm(original_fn, hc, x, *, forward_mode=None):
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )
    from sglang.srt.models.deepseek_v4_mhc import supports_sail_decode_stats

    if (
        not _sail_prenorm_supported()
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or is_batch_invariant_mode_enabled()
    ):
        return original_fn(hc, x, forward_mode=forward_mode)

    if (
        forward_mode is not None
        and (forward_mode.is_decode() or forward_mode.is_target_verify())
        and supports_sail_decode_stats()
        and hc.cfg.pre_from_prev
        and x.shape[1:] == (4, 5120)
        and hc.fn.shape == _HC_WEIGHT_SHAPE
        and not is_in_prefill_graph_scope()
    ):
        return _ppu_decode_mix_stats(hc, x)

    if get_platform().device_sm == 90:
        if (
            hc.bf16_parts is not None
            and _PPU_DEEPGEMM_MIN_ROWS <= x.shape[0] <= 65536
            and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        ):
            from sglang.kernels.ops.layernorm.mhc import hc_mix_stats_sinkhorn_bf16x3

            cfg = hc.cfg
            return hc_mix_stats_sinkhorn_bf16x3(
                x.flatten(1),
                hc.bf16_parts,
                hc.scale,
                hc.base,
                cfg.sinkhorn_iters,
                cfg.rms_eps,
                cfg.eps,
            )
        return original_fn(hc, x, forward_mode=forward_mode)

    if (
        hc.tf32_parts is not None
        and x.shape[0] >= _PPU_DEEPGEMM_MIN_ROWS
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
    ):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats_sinkhorn_deepgemm,
        )

        cfg = hc.cfg
        return hc_mix_stats_sinkhorn_deepgemm(
            x.flatten(1),
            hc.tf32_parts,
            hc.scale,
            hc.base,
            cfg.sinkhorn_iters,
            cfg.rms_eps,
            cfg.eps,
        )
    return original_fn(hc, x, forward_mode=forward_mode)

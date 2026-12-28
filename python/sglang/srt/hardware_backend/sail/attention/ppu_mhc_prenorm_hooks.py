"""PPU projections for V4.1 boundaries that need independent mHC coefficients.

Prefill uses TF32 DeepGEMM prenorm for large batches. On SAIL SM89, decode and
target verification use fused stats and Sinkhorn, with a compensated BF16×3
projection for the narrow decode grid when split weights are available.
"""

import torch

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType, plugin_hook
from sglang.srt.runtime_context import get_platform

# The bf16x3 decode-statistics path and the SM80 hi/lo projection are only
# validated for the standard shape (hc_mult=4, hidden=5120); this guards both.
# The SM89 extend/prefill TF32 cache derives its expected (N, K) from the layer's
# hc_mult and hidden_size instead of this fixed shape.
_HC_WEIGHT_SHAPE = (24, 4 * 5120)
# The SM80 compensated hi/lo projection keeps its existing small-row crossover.
# The 890 single FP32-weight ABI dispatches on operator/weight/device
# constraints instead, so this row gate does not apply to that representation.
_PPU_DEEPGEMM_MIN_ROWS = 1024


def _sail_prenorm_supported() -> bool:
    platform = get_platform()
    # The checked PPU DeepGEMM tf32 API dispatches architecture major 8 only.
    # Keep the existing Triton path on other SAIL architectures.
    return platform.is_sail and platform.device_sm // 10 == 8


def _sail_single_call_supported() -> bool:
    """The single-call FP32-weight ABI is enabled on SAIL device_sm >= 89."""
    from sglang.kernels.ops.layernorm.mhc import (
        sail_single_call_prenorm_supported,
    )

    return sail_single_call_prenorm_supported()


def _runtime_parts_supported(parts, hc_mult: int, x: torch.Tensor) -> bool:
    """Whether every cached TF32 part matches the runtime (N, K) and the wheel ABI.

    N is derived from ``hc_mult`` (``hc_mult * (hc_mult + 2)``) and K from the
    actual rows' width, taken straight from ``x.shape`` (no flatten just for the
    eligibility check). Each part -- the single FP32 weight or both halves of the
    ``(high, low)`` tuple -- must have exactly that (N, K) and the wheel must
    accept it. This rejects an aligned-but-different K between the weight and the
    rows, a mismatched N, and K == 0, all of which would otherwise reach the
    kernel; they fall back to Triton instead.
    """
    from sglang.kernels.ops.layernorm.mhc import (
        sail_single_call_prenorm_shape_supported,
    )

    mix = hc_mult * (hc_mult + 2)
    k = x.shape[-2] * x.shape[-1]
    if not sail_single_call_prenorm_shape_supported(mix, k):
        return False
    expected = (mix, k)
    weights = parts if isinstance(parts, tuple) else (parts,)
    return all(tuple(weight.shape) == expected for weight in weights)


def _tf32_weight_usable(weight, expected: tuple) -> bool:
    """A single FP32, contiguous 2-D weight of exactly the expected (N, K)."""
    return (
        weight.dim() == 2
        and tuple(weight.shape) == expected
        and weight.dtype == torch.float32
        and weight.is_contiguous()
    )


def _build_tf32_parts(layer) -> None:
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM

    if not ENABLE_JIT_DEEPGEMM:
        return
    import deep_gemm

    if not callable(getattr(deep_gemm, "tf32_hc_prenorm_gemm", None)):
        return
    from sglang.kernels.ops.layernorm.mhc import (
        sail_single_call_prenorm_shape_supported,
        split_tf32_hc_weight,
    )

    # Expected (N, K) from the model config (layer.hc_mult and hidden_size), not a
    # fixed model size: N = hc_mult * (hc_mult + 2), K = hc_mult * hidden_size.
    hc_mult = layer.hc_mult
    expected = (hc_mult * (hc_mult + 2), hc_mult * layer.hidden_size)
    abi_ok = sail_single_call_prenorm_shape_supported(*expected)
    single_call = _sail_single_call_supported()
    # SM80 hi/lo keeps only the baseline (validated on 810E) shape; the broader
    # single-call sizes must not reach SM80.
    sm80_baseline = expected == _HC_WEIGHT_SHAPE

    # Validate the attention and FFN weights independently: each must be a 2-D
    # FP32 contiguous tensor of exactly (N, K). An unusable entry is left empty so
    # the production dispatch falls back to Triton instead of reaching a kernel
    # that would abort on the shape.
    for attr, weight in (
        ("_hc_attn_tf32_parts", layer.hc_attn_fn),
        ("_hc_ffn_tf32_parts", layer.hc_ffn_fn),
    ):
        if not (abi_ok and _tf32_weight_usable(weight, expected)):
            setattr(layer, attr, None)
        elif single_call:
            # The PPU kernel takes the FP32 weight and rounds it to TF32
            # in-kernel, so one call covers both the projection and square sums.
            # Cache the parameter's own storage (not a copy): in-place weight
            # updates refresh it, and the update guard exempts this alias.
            setattr(layer, attr, weight.data)
        elif sm80_baseline:
            setattr(layer, attr, split_tf32_hc_weight(weight.data))
        else:
            setattr(layer, attr, None)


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
        or not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        or getattr(self.config, "model_type", None) != "deepseek_v41"
        or is_batch_invariant_mode_enabled()
    ):
        return
    _build_tf32_parts(self)
    if supports_sail_decode_stats():
        # bf16x3 decode stats are only validated for the standard decode shape;
        # skip building them for other configurations so neither weight is
        # assumed.
        if (
            self.hc_attn_fn.shape == _HC_WEIGHT_SHAPE
            and self.hc_ffn_fn.shape == _HC_WEIGHT_SHAPE
        ):
            from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight

            self._hc_attn_bf16_parts = split_bf16_hc_weight(self.hc_attn_fn.data)
            self._hc_ffn_bf16_parts = split_bf16_hc_weight(self.hc_ffn_fn.data)
    # Rebind if either hyper-connection received a usable cache; an FFN-only
    # cache must still refresh ffn_hc so its consumer sees the new parts.
    if (
        self._hc_attn_tf32_parts is not None
        or self._hc_ffn_tf32_parts is not None
        or self._hc_attn_bf16_parts is not None
        or self._hc_ffn_bf16_parts is not None
    ):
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

    single_call_abi = (
        hc.tf32_parts is not None
        and not isinstance(hc.tf32_parts, tuple)
        and _sail_single_call_supported()
    )
    if (
        hc.tf32_parts is not None
        and (single_call_abi or x.shape[0] >= _PPU_DEEPGEMM_MIN_ROWS)
        and envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get()
        and _runtime_parts_supported(hc.tf32_parts, hc.cfg.mult, x)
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
            hc_mult=cfg.mult,
        )
    return original_fn(hc, x, forward_mode=forward_mode)

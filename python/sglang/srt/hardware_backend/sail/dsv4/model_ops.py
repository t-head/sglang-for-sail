"""SAIL / PPU model-level helpers for DeepSeek-V4.1 (wo_a einsum, MegaAttention, Q norm+quant, weight mapping)."""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel, get_platform


def wo_a_fp8_gemm_enabled_sail(quant_config) -> bool:
    """Whether SAIL can execute the quantized wo_a absorb einsum."""
    if quant_config is None:
        return False
    from sglang.srt.layers.quantization.fp8 import Fp8Config

    # Keep formats with their own loader/processor contracts on the default path.
    if quant_config.get_name() in ("expert_pack", "quark", "modelslim"):
        return False
    if isinstance(quant_config, Fp8Config):
        return quant_config.weight_block_size in (None, [128, 128])
    return True


def prepare_sail_mega_wo_a(
    weight: torch.Tensor,
    weight_scale: Optional[torch.Tensor],
    groups: int,
    rank: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepare per-channel FP8 wo_a for PPU MegaAttention without requantizing FP8 checkpoints.

    SAIL's channelwise linear processor transposes [G*R, D] to [D, G*R].
    Setup can run on either side of that processor during load/reload. Only
    the contraction dimension is permuted; each output row keeps its scale.
    """
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        interleave_output_columns,
    )

    rows = groups * rank
    if weight.ndim != 2:
        raise ValueError("PPU MegaAttention wo_a must be a matrix")
    if weight.shape[0] == rows and (weight.shape[1] != rows or weight.stride(1) == 1):
        row_weight = weight
    elif weight.shape[1] == rows and (weight.shape[0] != rows or weight.stride(0) == 1):
        row_weight = weight.t()
    else:
        raise ValueError(
            f"PPU MegaAttention wo_a expected [G*R, D] or its transpose, "
            f"got shape={tuple(weight.shape)}, stride={weight.stride()}"
        )
    if row_weight.shape[1] != 4096:
        raise ValueError("PPU MegaAttention wo_a requires D=8*512=4096")

    if weight.dtype == torch.bfloat16:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        w_fp8, scale = sglang_per_token_quant_fp8(row_weight.contiguous())
    elif weight.dtype == torch.float8_e4m3fn:
        if (
            weight_scale is None
            or weight_scale.dtype != torch.float32
            or weight_scale.numel() != rows
            or weight_scale.device != weight.device
        ):
            raise ValueError(
                "PPU MegaAttention FP8 wo_a requires one FP32 weight_scale "
                "per output channel on the weight device"
            )
        w_fp8, scale = row_weight, weight_scale
    else:
        raise ValueError(f"Unsupported PPU MegaAttention wo_a dtype: {weight.dtype}")

    w_fp8 = interleave_output_columns(w_fp8.reshape(groups, rank, 4096))
    return (
        w_fp8.contiguous().clone(),
        scale.reshape(groups, rank, 1).contiguous().clone(),
    )


def wq_b_is_sail_per_channel_fp8(layer) -> bool:
    """Whether ``layer.wq_b`` is per-channel FP8 ready for PPU MegaAttention query permutation."""
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod

    return (
        isinstance(getattr(layer.wq_b, "quant_method", None), W8A8Fp8LinearMethod)
        and getattr(layer.wq_b, "weight_scale", None) is not None
        and layer.wq_b.weight_scale.numel() == layer.n_local_heads * layer.head_dim
        and layer.wq_b.weight.shape[0] == layer.n_local_heads * layer.head_dim
    )


def setup_sail_mega_attention(layer) -> None:
    """Prepare PPU MegaAttention query permutation and per-channel FP8 wo_a buffers."""
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        interleave_query_rows,
    )

    if layer.n_local_heads in (64, 128) and wq_b_is_sail_per_channel_fp8(layer):
        for param in (layer.wq_b.weight, layer.wq_b.weight_scale):
            param.data.copy_(interleave_query_rows(param.data, layer.n_local_heads))
        layer.mega_wq_b_permuted = True
    else:
        layer.mega_wq_b_permuted = False

    G, R = layer.n_local_groups, layer.o_lora_rank
    w_fp8, w_scale = prepare_sail_mega_wo_a(
        layer.wo_a.weight.data,
        getattr(layer.wo_a, "weight_scale", None),
        G,
        R,
    )
    if layer.mega_wo_a is None:
        layer.mega_wo_a = (w_fp8, w_scale)
    else:
        # Captured graphs own these addresses across weight reloads.
        layer.mega_wo_a[0].copy_(w_fp8)
        layer.mega_wo_a[1].copy_(w_scale)
    layer.mega_wo_a_recipe = (1, 1, w_fp8.shape[-1])


def _wq_b_quant_kind(layer) -> Optional[str]:
    cached = layer.__dict__.get("_wq_b_quant_kind_cache")
    if cached is None:
        from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
        from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
        from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8LinearMethod

        method = getattr(layer.wq_b, "quant_method", None)
        if isinstance(method, W8A8Int8LinearMethod):
            cached = "int8"
        elif isinstance(method, W8A8Fp8LinearMethod) or (
            isinstance(method, Fp8LinearMethod)
            and not getattr(method, "use_mxfp8", False)
            and not getattr(method, "block_quant", False)
            and not getattr(method, "use_marlin", False)
            and getattr(layer.wq_b, "input_scale", None) is None
        ):
            cached = "fp8"
        else:
            cached = ""
        layer.__dict__["_wq_b_quant_kind_cache"] = cached
    return cached or None


@functools.cache
def _get_normalize_q_lora_deps():
    from sglang.kernels.ops.layernorm.rmsnorm_per_token_quant import (
        fused_rmsnorm_per_token_quant_fp8,
        fused_rmsnorm_per_token_quant_int8,
    )
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.runtime_context import get_exec

    return (
        is_batch_invariant_mode_enabled,
        get_exec,
        fused_rmsnorm_per_token_quant_fp8,
        fused_rmsnorm_per_token_quant_int8,
    )


@functools.cache
def _get_wo_a_einsum_deps():
    import deep_gemm

    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
        sglang_per_token_quant_fp8,
    )
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsLinearMethod,
    )
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8,
    )
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8LinearMethod

    return (
        deep_gemm,
        sglang_per_token_group_quant_fp8,
        sglang_per_token_quant_fp8,
        per_token_quant_int8,
        CompressedTensorsLinearMethod,
        CompressedTensorsW8A8Fp8,
        Fp8LinearMethod,
        W8A8Fp8LinearMethod,
        W8A8Int8LinearMethod,
    )


@functools.cache
def _get_tf32_hc_prenorm_gemm():
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import tf32_hc_prenorm_gemm

    return tf32_hc_prenorm_gemm


def try_sail_normalize_q_lora(layer, q: torch.Tensor):
    """Run fused RMSNorm + per-token FP8/INT8 quantization for ``wq_b`` on SAIL when eligible."""
    quant_kind = _wq_b_quant_kind(layer)
    if not (
        quant_kind is not None
        and envs.SGLANG_OPT_FUSED_Q_A_RMSNORM_QUANT.get()
        and (quant_kind == "int8" or get_platform().device_sm >= 89)
        and q.dtype == layer.q_norm.weight.dtype == torch.bfloat16
        and q.ndim == 2
        and q.shape[0] > 0
        and q.shape[1] % 16 == 0
        and q.stride(1) == 1
    ):
        return None
    (
        is_batch_invariant_mode_enabled,
        get_exec,
        fused_rmsnorm_per_token_quant_fp8,
        fused_rmsnorm_per_token_quant_int8,
    ) = _get_normalize_q_lora_deps()

    if (
        is_batch_invariant_mode_enabled()
        or get_exec().deterministic.enable_deterministic_inference
    ):
        return None

    produce = (
        fused_rmsnorm_per_token_quant_int8
        if quant_kind == "int8"
        else fused_rmsnorm_per_token_quant_fp8
    )
    y, quant, scale = produce(q, layer.q_norm.weight, layer.q_norm.variance_epsilon)
    return y, (quant, scale, torch.bfloat16)


def _get_wo_a_channel_einsum_args(
    wo_a, G: int, R: int, D: int
) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int, int]]:
    cached = getattr(wo_a, "_einsum_args_cache", None)
    if cached is not None:
        return cached

    w = wo_a.weight.data
    assert w.shape == (D, G * R), (
        f"channelwise wo_a.weight expected ({D}, {G * R}), got {tuple(w.shape)}"
    )
    weight_3d = w.t().contiguous().clone().view(G, R, D)

    ws = wo_a.weight_scale.data
    assert ws.numel() == G * R, (
        f"channelwise weight_scale expected {G * R} elems, got shape {tuple(ws.shape)}"
    )
    scale = ws.reshape(G * R).contiguous().clone().view(G, R, 1)

    recipe = (1, 1, D)
    out = (weight_3d, scale, recipe)
    wo_a._einsum_args_cache = out
    return out


def refresh_sail_wo_a_channel_einsum_args(layer) -> None:
    """Refresh graph-owned channelwise wo_a einsum caches in place after weight reload."""
    cached = getattr(layer.wo_a, "_einsum_args_cache", None)
    if cached is None:
        return
    weight, scale, _ = cached
    G, R, D = weight.shape
    current = layer.wo_a.weight.data
    if current.shape == (G * R, D) and current.is_contiguous():
        current = current.view_as(weight)
    else:
        assert current.shape == (D, G * R)
        current = current.t().reshape_as(weight)
    weight.copy_(current)
    scale.copy_(layer.wo_a.weight_scale.data.reshape_as(scale))


def run_sail_wo_a_einsum(layer, o: torch.Tensor) -> torch.Tensor:
    """Run SAIL DeepGEMM block-FP8, channelwise-FP8, or channelwise-INT8 wo_a einsum."""
    (
        deep_gemm,
        sglang_per_token_group_quant_fp8,
        sglang_per_token_quant_fp8,
        per_token_quant_int8,
        CompressedTensorsLinearMethod,
        CompressedTensorsW8A8Fp8,
        Fp8LinearMethod,
        W8A8Fp8LinearMethod,
        W8A8Int8LinearMethod,
    ) = _get_wo_a_einsum_deps()

    T, G, D = o.shape
    R = layer.o_lora_rank
    quant_method = layer.wo_a.quant_method
    if (
        isinstance(quant_method, Fp8LinearMethod)
        and getattr(layer.quant_config, "weight_block_size", None) is not None
    ):
        o_fp8, o_s = sglang_per_token_group_quant_fp8(
            o.reshape(T * G, D).contiguous(),
            group_size=128,
        )
        output = torch.empty(T, G, R, device=o.device, dtype=torch.bfloat16)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (o_fp8.view(T, G, D), o_s.view(T, G, -1)),
            (
                layer.wo_a.weight.view(G, R, D),
                layer.wo_a.weight_scale_inv.data.view(G, R // 128, D // 128),
            ),
            output,
            recipe=(1, 128, 128),
        )
        return output

    if isinstance(quant_method, W8A8Int8LinearMethod):
        wo_a_weight_3d, wo_a_scale, wo_a_recipe = _get_wo_a_channel_einsum_args(
            layer.wo_a, G, R, D
        )
        o_int8, o_s = per_token_quant_int8(o.reshape(T * G, D).contiguous())
        output = torch.empty(T, G, R, device=o.device, dtype=torch.bfloat16)
        deep_gemm.int8_einsum(
            "bhr,hdr->bhd",
            (o_int8.view(T, G, D), o_s.view(T, G, -1)),
            (wo_a_weight_3d, wo_a_scale),
            output,
            recipe=wo_a_recipe,
        )
        return output

    if isinstance(quant_method, (Fp8LinearMethod, W8A8Fp8LinearMethod)) or (
        isinstance(quant_method, CompressedTensorsLinearMethod)
        and isinstance(layer.wo_a.scheme, CompressedTensorsW8A8Fp8)
    ):
        wo_a_weight_3d, wo_a_scale, wo_a_recipe = _get_wo_a_channel_einsum_args(
            layer.wo_a, G, R, D
        )
        o_fp8, o_s = sglang_per_token_quant_fp8(o.reshape(T * G, D).contiguous())
        output = torch.empty(T, G, R, device=o.device, dtype=torch.bfloat16)
        deep_gemm.fp8_einsum(
            "bhr,hdr->bhd",
            (o_fp8.view(T, G, D), o_s.view(T, G, -1)),
            (wo_a_weight_3d, wo_a_scale),
            output,
            recipe=wo_a_recipe,
        )
        return output

    quant_name = type(quant_method).__name__
    scheme_obj = getattr(layer.wo_a, "scheme", None)
    scheme_name = type(scheme_obj).__name__ if scheme_obj is not None else "None"
    raise NotImplementedError(
        f"Unsupported wo_a quant_method on PPU: quant_method={quant_name}, scheme={scheme_name}"
    )


def sail_tf32_hc_prenorm_gemm_single(
    x_flat: torch.Tensor, hc_fn: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run SAIL single-split zero-initialized ``tf32_hc_prenorm_gemm``."""
    tf32_hc_prenorm_gemm = _get_tf32_hc_prenorm_gemm()

    m = x_flat.shape[0]
    mix_hc = hc_fn.size(0)
    d_out = torch.zeros((1, m, mix_hc), dtype=torch.float, device=x_flat.device)
    s_out = torch.zeros((1, m), dtype=torch.float, device=x_flat.device)
    tf32_hc_prenorm_gemm(
        x_flat,
        hc_fn.float().contiguous(),
        d_out,
        s_out,
        num_splits=1,
    )
    return d_out.squeeze(0), s_out.squeeze(0)


def map_sail_weight_name(name: str, quant_config) -> str:
    """Map checkpoint ``.weight_scale_inv`` names to ``.weight_scale`` for SAIL quantization."""
    if quant_config is None:
        return name
    qname = quant_config.get_name()
    if qname == "fp8":
        if quant_config.weight_block_size is None or (
            getattr(quant_config, "is_fp4_experts", False)
            and not getattr(quant_config, "dequant_fp4_to_fp8", False)
            and "mlp.experts" in name
        ):
            return name.replace(".weight_scale_inv", ".weight_scale")
    elif qname in (
        "mxfp4",
        "w8a8_int8",
        "w8a8_fp8",
        "w4a8_int8",
        "mixed_precision_w4",
    ):
        return name.replace(".weight_scale_inv", ".weight_scale")
    return name


def map_sail_dspark_weight_name(mapped_rest: str, quant_config) -> str:
    """Map DSpark stage scale parameter names for SAIL checkpoints."""
    if quant_config is not None and quant_config.get_name() == "fp8":
        if (
            getattr(quant_config, "is_fp4_experts", False)
            and "mlp.experts" in mapped_rest
        ):
            return mapped_rest.replace(".weight_scale_inv", ".weight_scale")
        return mapped_rest
    return mapped_rest.replace(".weight_scale_inv", ".weight_scale")


def should_disable_multimem_logits() -> bool:
    """Work around PPU multi-node Torch symmetric-memory rendezvous race in LogitsProcessor."""
    return get_platform().is_sail and get_parallel().nnodes > 1

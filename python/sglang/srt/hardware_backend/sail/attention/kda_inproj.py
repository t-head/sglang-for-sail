"""SAIL fused KDA input projections."""

from dataclasses import dataclass

import torch

from sglang.srt.layers.utils.common import bind_or_assign


@dataclass
class KdaInproj:
    weight: torch.Tensor
    weight_scale: torch.Tensor | None
    f_a_size: int
    beta_size: int
    f_b_weight: torch.Tensor | None = None

    def try_forward(self, layer, hidden_states, defer_f_b):
        if (
            hidden_states.dtype != torch.bfloat16
            or hidden_states.numel() == 0
            or not hidden_states.is_contiguous()
        ):
            return None
        return self.forward(layer, hidden_states, defer_f_b)

    def forward(self, layer, hidden_states, defer_f_b):
        if self.weight_scale is None:
            from sglang.kernels.ops.gemm import kimi_k3_tiny_gemm

            fused = kimi_k3_tiny_gemm(hidden_states, self.weight)
        else:
            from sglang.kernels.ops.quantization.fp8_kernel import (
                sglang_per_token_quant_fp8,
            )
            from sglang.srt.layers.deep_gemm_wrapper import gemm_nt_f8f8bf16

            fused = hidden_states.new_empty(
                (hidden_states.shape[0], self.weight.shape[0])
            )
            gemm_nt_f8f8bf16(
                sglang_per_token_quant_fp8(hidden_states),
                (self.weight, self.weight_scale),
                fused,
            )
        qkv_end = layer.split_sizes[0]
        gate_end = sum(layer.split_sizes)
        f_a_end = gate_end + self.f_a_size
        f_a = fused[:, gate_end:f_a_end].contiguous()
        if defer_f_b:
            forget_gate = f_a
        elif self.weight_scale is None:
            forget_gate = kimi_k3_tiny_gemm(f_a, self.f_b_weight)
        else:
            forget_gate = layer.f_b_proj(f_a)[0]
        return (
            fused[:, :qkv_end],
            fused[:, f_a_end : f_a_end + self.beta_size],
            forget_gate,
            fused[:, qkv_end:gate_end],
        )


def prepare_kda_fp8_inproj(layer, previous):
    from sglang.srt.environ import envs
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
    from sglang.srt.runtime_context import get_platform

    if (
        layer._qkvg_gate_float_shard
        or layer._dense_dwdp
        or get_platform().device_sm < 89
        or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        or not envs.SGLANG_SAIL_DEEPGEMM_DENSE.get()
    ):
        return None

    mods = (layer.fused_qkvg_proj, layer.f_a_proj, layer.b_proj)
    if any(
        not isinstance(mod.quant_method, W8A8Fp8LinearMethod)
        or not mod.quant_method.quantization_config.is_checkpoint_fp8_serialized
        or mod.weight.dtype != torch.float8_e4m3fn
        or mod.weight_scale.numel() != mod.weight.shape[1]
        for mod in mods
    ):
        return None

    # The loaded projections expose [K, N] views of the channelwise [N, K] weights.
    weights = [mod.weight.t() for mod in mods]
    sizes = [weight.shape[0] for weight in weights]
    scales = [mod.weight_scale.reshape(-1, 1) for mod in mods]
    padding = (-sum(sizes)) % 128
    if padding:
        weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        scales.append(scales[0].new_ones((padding, 1)))

    packed_weight = bind_or_assign(
        previous.weight if previous is not None else None, torch.cat(weights, dim=0)
    )
    packed_scale = bind_or_assign(
        previous.weight_scale if previous is not None else None,
        torch.cat(scales, dim=0),
    )
    offset = 0
    for mod, size in zip(mods, sizes):
        mod.weight.data = packed_weight[offset : offset + size].t()
        mod.weight_scale.data = packed_scale[offset : offset + size].view_as(
            mod.weight_scale
        )
        offset += size
    return KdaInproj(packed_weight, packed_scale, *sizes[1:])


def prepare_kda_inproj(layer, previous, *, get_dense_weight, merge_weights_as_views):
    if layer._qkvg_gate_float_shard or layer._dense_dwdp:
        return None

    if previous is None or previous.weight_scale is not None:
        fp8_inproj = prepare_kda_fp8_inproj(layer, previous)
        if fp8_inproj is not None:
            return fp8_inproj

    mods = [layer.fused_qkvg_proj, layer.f_a_proj, layer.b_proj]
    f_b = layer.f_b_proj
    previous_dense = (
        previous if previous is not None and previous.weight_scale is None else None
    )
    target = previous_dense.weight if previous_dense is not None else None
    if layer._bfa_uses_block_fp8:
        # Keep the checkpoint's quantized parameters for the unfused path.
        weights = [get_dense_weight(mod) for mod in mods]
        f_b_weight = get_dense_weight(f_b)
        if any(w.dtype != torch.bfloat16 for w in (*weights, f_b_weight)):
            return None
        sizes = [w.shape[0] for w in weights]
        padding = (-sum(sizes)) % 16
        if padding:
            weights.append(weights[0].new_zeros((padding, weights[0].shape[1])))
        packed = bind_or_assign(target, torch.cat(weights, dim=0).contiguous())
        f_b_weight = bind_or_assign(
            previous_dense.f_b_weight if previous_dense is not None else None,
            f_b_weight.contiguous(),
        )
    else:
        if any(mod.weight.dtype != torch.bfloat16 for mod in (*mods, f_b)):
            return None
        packed, sizes = merge_weights_as_views(mods, pad_rows_to=16, target=target)
        f_b_weight = f_b.weight
    return KdaInproj(packed, None, *sizes[1:], f_b_weight=f_b_weight)

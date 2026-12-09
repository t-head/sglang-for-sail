"""SAIL per-channel FP8 KDA input projection."""

from dataclasses import dataclass

import torch

from sglang.srt.layers.utils.common import bind_or_assign


@dataclass
class KdaFp8Inproj:
    weight: torch.Tensor
    weight_scale: torch.Tensor
    f_a_size: int
    beta_size: int

    def forward(self, layer, hidden_states, defer_f_b):
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.layers.deep_gemm_wrapper import gemm_nt_f8f8bf16

        fused = hidden_states.new_empty((hidden_states.shape[0], self.weight.shape[0]))
        gemm_nt_f8f8bf16(
            sglang_per_token_quant_fp8(hidden_states),
            (self.weight, self.weight_scale),
            fused,
        )
        qkv_end = layer.split_sizes[0]
        gate_end = sum(layer.split_sizes)
        f_a_end = gate_end + self.f_a_size
        f_a = fused[:, gate_end:f_a_end].contiguous()
        return (
            fused[:, :qkv_end],
            fused[:, f_a_end : f_a_end + self.beta_size],
            f_a if defer_f_b else layer.f_b_proj(f_a)[0],
            fused[:, qkv_end:gate_end],
        )


def prepare_kda_fp8_inproj(layer, previous):
    from sglang.srt.environ import envs
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.w8a8_fp8 import W8A8Fp8LinearMethod
    from sglang.srt.runtime_context import get_platform

    if (
        layer._qkvg_gate_float_shard
        or layer._kda_dwdp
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
    return KdaFp8Inproj(packed_weight, packed_scale, *sizes[1:])

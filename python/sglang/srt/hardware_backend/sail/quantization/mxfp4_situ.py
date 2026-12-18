"""SAIL MXFP4 experts with per-token FP8 activations and a SiTU gate."""

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm
from sglang.srt.utils.custom_op import register_custom_op


def validate_situ_w4a8():
    import deep_gemm as dg

    if (
        envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.get()
        or envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.get()
    ):
        raise ValueError("SAIL MXFP4 W4A8 and W4A16 are mutually exclusive.")
    if get_device_sm() < 89 or not envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.get():
        raise ValueError("SAIL SiTU W4A8 requires SM89+ and fused TP dispatch.")
    required = (
        "preprocess_weights_and_scales",
        "PreprocessMode.W4A8_MXFP4_MMA",
        "moe_align_block_size",
        "m_grouped_gemm_fp8_fp4_bf16_nt_fused",
        "activation_and_mul",
        "ActivationMode.SITU",
        "QuantMode.FP8_CHANNEL",
        "m_grouped_gemm_fp8_fp4_bf16_nt_nopad",
    )
    for name in required:
        obj = dg
        for part in name.split("."):
            obj = getattr(obj, part, None)
        if obj is None:
            raise ValueError(f"SAIL SiTU W4A8 requires deep_gemm.{name}.")


def prepare_situ_w4a8(layer, config, with_bias):
    import deep_gemm as dg

    if (
        config.activation != "situ"
        or not config.is_gated
        or config.gate_up_interleaved
        or config.apply_router_weight_on_input
        or config.no_combine
        or config.silu_mul_keep_fp32
        or config.gemm1_alpha is None
        or config.gemm1_clamp_limit is None
        or with_bias
    ):
        raise ValueError("SAIL W4A8 requires split, unbiased gated SiTU experts.")
    for name in ("w13_weight", "w2_weight"):
        weight = getattr(layer, name)
        scale = getattr(layer, name + "_scale")
        if (
            weight.dtype != torch.uint8
            or weight.ndim != 3
            or weight.shape[-1] % 64
            or scale.dtype != torch.uint8
            or scale.shape != (*weight.shape[:2], weight.shape[-1] // 16)
        ):
            raise ValueError(
                f"SAIL W4A8 requires packed MXFP4 with K % 128 == 0: {name}"
            )
        weight.data, scale.data, inv = dg.preprocess_weights_and_scales(
            dg.PreprocessMode.W4A8_MXFP4_MMA, False, weight.data, scale.data
        )
        setattr(layer, name + "_inv_scale", inv)
    layer._mxfp4_backend = "deep_gemm"


@register_custom_op(out_shape=0)
def sail_situ_w4a8(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    w13: torch.Tensor,
    s13: torch.Tensor,
    inv13: float,
    w2: torch.Tensor,
    s2: torch.Tensor,
    inv2: float,
    beta: float,
    linear_beta: float,
    routed_scale: float,
) -> torch.Tensor:
    import deep_gemm as dg

    from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    output = torch.empty_like(x)
    if x.shape[0] == 0:
        return output
    a, a_scale = sglang_per_token_quant_fp8(x)
    config, rows, experts, tokens, blocks, inverse, expert_ids = (
        dg.moe_align_block_size(a, w13, topk_ids, perchannel_quant=False)
    )
    gate_up = x.new_empty((topk_ids.numel(), w13.shape[1]), dtype=torch.bfloat16)
    dg.m_grouped_gemm_fp8_fp4_bf16_nt_fused(
        (a, a_scale),
        (w13, s13),
        gate_up,
        rows,
        experts,
        tokens,
        blocks,
        config,
        inv_scale=inv13,
    )
    activated = dg.activation_and_mul(
        dg.ActivationMode.SITU,
        dg.QuantMode.FP8_CHANNEL,
        gate_up,
        beta=beta,
        linear_beta=linear_beta,
    )
    down = x.new_empty((topk_ids.numel(), x.shape[1]), dtype=torch.bfloat16)
    dg.m_grouped_gemm_fp8_fp4_bf16_nt_nopad(
        activated, (w2, s2), down, expert_ids, rows, inv_scale=inv2
    )
    ep_gather(
        input_tensor=down,
        recv_topk_ids=topk_ids,
        recv_topk_weight=topk_weights,
        input_index=inverse.view_as(topk_ids),
        output_tensor=output,
        routed_scaling_factor=routed_scale,
    )
    return output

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


# Bound the BF16 gate/up workspace to 24 MiB for K3's 3072-wide experts.
_SITU_NORMAL_MAX_ROWS = 2048
# DeepEP low latency pads every local expert to the full dispatch capacity.
# Keep whole expert slabs, including their original per-expert token bounds.
_SITU_MASKED_WORKSPACE_BYTES = 192 * 1024 * 1024


def deepep_situ_w4a8(layer, dispatch, config):
    """Consume the FP8 DeepEP wire format without changing runner-wide formats."""
    import deep_gemm as dg

    from sglang.srt.hardware_backend.sail.moe.permute import (
        post_permute_deep_gemm_to_deepep_normal,
        pre_permute_deepep_ll_to_deep_gemm,
        pre_permute_deepep_normal_to_deep_gemm,
    )
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        DeepGemmMoeQuantInfo,
        DeepGemmRunnerOutput,
        post_permute_deep_gemm_to_deepep_ll,
    )
    from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker

    masked = DispatchOutputChecker.format_is_deepep_ll(dispatch)
    if masked:
        pre = pre_permute_deepep_ll_to_deep_gemm
        post = post_permute_deep_gemm_to_deepep_ll
    elif DispatchOutputChecker.format_is_deepep_normal(dispatch):
        pre = pre_permute_deepep_normal_to_deep_gemm
        post = post_permute_deep_gemm_to_deepep_normal
    else:
        raise ValueError(f"Unsupported SiTU dispatch format: {dispatch.format}")

    # The permutation helpers need the activation format, independent of
    # the MXFP4 storage of the two expert projections.
    quant = DeepGemmMoeQuantInfo(
        w13_weight=layer.w13_weight,
        w2_weight=layer.w2_weight,
        use_fp8=True,
        per_channel_quant=True,
    )
    state = {}
    inputs = pre(dispatch, quant, config, state)
    a, scales = inputs.hidden_states, inputs.hidden_states_scale
    if (
        a.dtype != torch.float8_e4m3fn
        or scales is None
        or scales.dtype != torch.float32
        or scales.shape != (*a.shape[:-1], 1)
    ):
        raise ValueError("DeepEP SiTU W4A8 requires one FP32 scale per FP8 row.")
    output = torch.empty_like(a, dtype=torch.bfloat16)
    if not a.numel():
        return post(DeepGemmRunnerOutput(output), quant, config, state)

    if masked:
        gemm = dg.m_grouped_gemm_fp8_fp4_bf16_nt_masked
        activate = dg.activation_and_mul_masked
        bytes_per_expert = a.shape[1] * layer.w13_weight.shape[1] * 2
        step = min(a.shape[0], max(1, _SITU_MASKED_WORKSPACE_BYTES // bytes_per_expert))
    else:
        gemm = dg.m_grouped_gemm_fp8_fp4_bf16_nt_nopad
        activate = dg.activation_and_mul
        extra = {}
        step = min(a.shape[0], _SITU_NORMAL_MAX_ROWS)
        rows = state["m_rows"]
        layout = (inputs.m_indices, rows)
        if step < a.shape[0]:
            # Normal dispatch scatters contiguous, unpadded expert intervals.
            # Intersect each interval with the local workspace slice.
            ends = rows.cumsum(0, dtype=torch.int32)
            starts = ends - rows

    workspace = a.new_empty(
        (step, *a.shape[1:-1], layer.w13_weight.shape[1]), dtype=torch.bfloat16
    )
    for start in range(0, a.shape[0], step):
        stop = min(start + step, a.shape[0])
        experts = slice(None)
        if masked:
            experts = slice(start, stop)
            masked_m = inputs.masked_m[experts]
            layout = (masked_m, inputs.expected_m)
            extra = dict(masked_m=masked_m, expected_m=inputs.expected_m)
        elif step < a.shape[0]:
            counts = ends.clamp(start, stop) - starts.clamp(start, stop)
            layout = (inputs.m_indices[start:stop], counts)
        gate_up = workspace[: stop - start]
        gemm(
            (a[start:stop], scales[start:stop].contiguous()),
            (layer.w13_weight[experts], layer.w13_weight_scale[experts]),
            gate_up,
            *layout,
            inv_scale=layer.w13_weight_inv_scale,
        )
        activated = activate(
            dg.ActivationMode.SITU,
            dg.QuantMode.FP8_CHANNEL,
            gate_up,
            beta=config.gemm1_alpha,
            linear_beta=config.gemm1_clamp_limit,
            **extra,
        )
        gemm(
            activated,
            (layer.w2_weight[experts], layer.w2_weight_scale[experts]),
            output[start:stop],
            *layout,
            inv_scale=layer.w2_weight_inv_scale,
        )
        del activated
    del workspace, gate_up, inputs, a, scales
    return post(DeepGemmRunnerOutput(output), quant, config, state)

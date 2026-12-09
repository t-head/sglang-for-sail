"""Dispatch Kimi attention-residual aggregation to the SAIL SM8x kernel."""

import torch

from sglang.srt.runtime_context import get_platform


def try_aggregate_attn_residual(
    hidden_states, prefix_sum, bank, nvb, score_proj, score_norm, out_norm, write
):
    if (
        get_platform().device_sm not in (80, 89)
        or hidden_states.shape[1] != 7168
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or not bank.is_contiguous()
        or score_norm.variance_epsilon != out_norm.variance_epsilon
        or (prefix_sum is not None and (nvb == 0 or not prefix_sum.is_contiguous()))
    ):
        return None

    from sglang.kernels.ops.attention.attn_res_sail import attn_res_fused_sm8x
    from sglang.srt.layers.attn_residual import get_cw

    return attn_res_fused_sm8x(
        hidden_states if prefix_sum is None else prefix_sum,
        bank,
        nvb,
        get_cw(score_proj, score_norm, dtype=torch.bfloat16),
        out_norm.weight,
        score_norm.variance_epsilon,
        delta=None if prefix_sum is None else hidden_states,
        write_bank_row=write,
    )

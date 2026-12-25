"""PPU grouped Q8 Prefill with FP8 output in the layout consumed by wo_a."""

from typing import NamedTuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

from .utils import make_name


class OrdinaryQ8PrefillOutput(NamedTuple):
    """FP8 values in checkpoint head order and one scale per token and group."""

    values: torch.Tensor
    scales: torch.Tensor


@cache_once
def _jit_mega_q8_prefill_module():
    return load_jit(
        make_name("mega_q8_prefill"),
        cuda_files=["deepseek_v4/mega_q8_prefill.cuh"],
        cuda_wrappers=[
            ("apply_query_rope", "MegaQ8QueryRoPE::run"),
            ("quantize_output", "MegaQ8Output::run"),
        ],
    )


@cache_once
def _jit_mega_q8_ordinary_output_module():
    return load_jit(
        make_name("mega_q8_ordinary_output"),
        cuda_files=["deepseek_v4/mega_q8_ordinary_output.cuh"],
        cuda_wrappers=[("quantize_output", "Q8OrdinaryContractOutput::run")],
    )


def flash_mla_mega_q8_prefill(
    *,
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_length: torch.Tensor,
    sm_scale: float,
    ordinary_output_layout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_mla import flash_mla_sparse_quantized_fwd

    module = _jit_mega_q8_prefill_module()
    positions = positions.to(torch.int32)
    cos_sin_cache = cos_sin_cache.to(torch.float32)
    module.apply_query_rope(q, positions, cos_sin_cache)
    out, _, _ = flash_mla_sparse_quantized_fwd(
        q=q,
        kv=kv,
        indices=indices,
        sm_scale=sm_scale,
        quantization=None,
        d_v=512,
        attn_sink=attn_sink,
        topk_length=topk_length,
        compute_aux=False,
    )
    rows, heads, head_dim = out.shape
    groups = heads // 8
    # Inverse RoPE, group-major packing and FP8 scaling for the existing wo_a.
    values = torch.empty(
        (rows, groups, 8 * head_dim), device=out.device, dtype=torch.float8_e4m3fn
    )
    scales = torch.empty((rows, groups, 1), device=out.device, dtype=torch.float32)
    if ordinary_output_layout and (heads, head_dim) == (64, 512):
        _jit_mega_q8_ordinary_output_module().quantize_output(
            out, positions, cos_sin_cache, values, scales
        )
        return OrdinaryQ8PrefillOutput(values, scales)
    module.quantize_output(out, positions, cos_sin_cache, values, scales)
    return values, scales

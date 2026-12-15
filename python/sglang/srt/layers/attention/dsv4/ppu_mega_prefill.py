"""PPU1.7 MegaAttention and its per-32 WO-A projection."""

from functools import lru_cache

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)


def unpack_output_scales(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=packed.device)
    codes = ((packed.unsqueeze(-1) >> shifts) & 255).flatten(-2)
    bits = torch.where(codes == 0, 0x00400000, codes << 23)
    bits = torch.where(codes == 255, 0x7FC00000, bits)
    return bits.contiguous().view(torch.float32)


@lru_cache(maxsize=1)
def is_available() -> bool:
    try:
        import deep_gemm
        from flash_mla import cuda, fused_norm_rope_attn_rope_cast
    except ImportError:
        return False
    return (
        callable(getattr(fused_norm_rope_attn_rope_cast, "prefill", None))
        and callable(getattr(cuda, "fused_norm_rope_attn_rope_cast_fwd", None))
        and callable(getattr(deep_gemm, "ppu0017_fp8_gemm_nt", None))
    )


@lru_cache(maxsize=4)
def cos_sin_table(freqs: torch.Tensor) -> torch.Tensor:
    return torch.cat((freqs.real, freqs.imag), dim=-1)


def pack_ppu_gemm_scales(scales: torch.Tensor) -> torch.Tensor:
    """Convert logical [MN, K/128] UE8M0 words to the PPU TMA layout."""
    rows, width = scales.shape
    aligned_rows = (rows + 127) // 128 * 128
    if aligned_rows != rows:
        padded = scales.new_full((aligned_rows, width), 0x7F7F7F7F)
        padded[:rows].copy_(scales)
        scales = padded
    return (
        scales.reshape(aligned_rows // 128, 4, 32, width)
        .permute(0, 3, 2, 1)
        .contiguous()
        .view(aligned_rows, width)
    )


def prepare_wo_a(weight: torch.Tensor, groups: int):
    channels, width = weight.shape
    weight = weight.view(channels, 8, 16, 32).transpose(1, 2).reshape(channels, width)
    data, scales = sglang_per_token_group_quant_fp8(
        weight,
        group_size=32,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    scales = torch.stack(
        [pack_ppu_gemm_scales(group) for group in scales.unflatten(0, (groups, -1))]
    )
    return data.view(groups, -1, width), scales


def project_wo_a(data, packed_scales, weight, weight_scales, *, out=None):
    import deep_gemm

    rows, groups, _ = data.shape
    rank = weight.shape[1]
    output = out
    if output is None:
        output = data.new_empty((rows, groups, rank), dtype=torch.bfloat16)
    group_output = output.new_empty((rows, rank))
    for group in range(groups):
        deep_gemm.ppu0017_fp8_gemm_nt(
            (
                data[:, group].contiguous(),
                pack_ppu_gemm_scales(packed_scales[:, group]),
            ),
            (weight[group], weight_scales[group]),
            group_output,
            recipe_a=(1, 32),
            recipe_b=(1, 32),
            disable_ue8m0_cast=True,
        )
        output[:, group].copy_(group_output)
    return output


def mega_prefill(
    q,
    kv,
    indices,
    lengths,
    positions,
    cos_sin_cache,
    sink,
    scale,
    groups,
    enable_q_norm,
    eps,
):
    from flash_mla.fused_norm_rope_attn_rope_cast import prefill

    rows, heads, width = q.shape
    packed_q = q.view(rows, heads, 32, 16).transpose(1, 2).reshape_as(q)
    data, packed_scales, _, _ = prefill(
        enable_q_norm,
        eps,
        positions.to(torch.int32).contiguous(),
        False,
        64,
        cos_sin_cache,
        groups,
        32,
        True,
        True,
        True,
        packed_q,
        kv,
        indices,
        sm_scale=scale,
        attn_sink=sink,
        topk_length=lengths,
    )
    return data, packed_scales

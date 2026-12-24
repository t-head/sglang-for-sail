"""PPU1.7 MegaAttention and its per-32 WO-A projection."""

import os
from functools import lru_cache

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.utils.common import ppu_mega_packed_scales


_EP8_WOA704 = os.getenv("DG_EP8_PREFILL_WOA704") == "1"
_EP8_WOSF704 = os.getenv("DG_EP8_PREFILL_WOSF704") == "1"
_EP8_WOQ704 = os.getenv("DG_EP8_PREFILL_WOQ704") == "1"
_CP8_WOQ_TEXT704 = os.getenv("DG_CP8_WOQ_TEXT704") == "1"
_CP8_WOQ_GRID704 = os.getenv("DG_CP8_WOQ_GRID704") == "1"
_EP8_ROWS = (4096, 8192, 16384, 32768, 65536)
_CP8_ROWS = (504, 512, 2000, 2496)
_CP8_TEXT_ROWS = (
    248,
    304,
    416,
    440,
    488,
    496,
    664,
    1952,
    1976,
    1984,
    2040,
    2192,
    2360,
    2400,
)


def unpack_output_scales(packed: torch.Tensor) -> torch.Tensor:
    shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=packed.device)
    codes = ((packed.unsqueeze(-1) >> shifts) & 255).flatten(-2)
    bits = torch.where(codes == 0, 0x00400000, codes << 23)
    bits = torch.where(codes == 255, 0x7FC00000, bits)
    return bits.contiguous().view(torch.float32)


def _wo_a_dense_gemm(deep_gemm):
    name = "ppu0017_fp8_gemm_nt" if ppu_mega_packed_scales() else "fp8_gemm_nt"
    return getattr(deep_gemm, name, None)


@lru_cache(maxsize=2)
def is_available(*, allow_einsum: bool = False) -> bool:
    try:
        import deep_gemm
        from flash_mla import cuda, fused_norm_rope_attn_rope_cast
    except ImportError:
        return False
    return (
        callable(getattr(fused_norm_rope_attn_rope_cast, "prefill", None))
        and callable(getattr(cuda, "fused_norm_rope_attn_rope_cast_fwd", None))
        and (
            (allow_einsum and supports_mxfp8_einsum())
            or callable(_wo_a_dense_gemm(deep_gemm))
        )
    )


@lru_cache(maxsize=1)
def supports_mxfp8_einsum() -> bool:
    import deep_gemm

    # Older PPU wheels expose fp8_einsum and epilogue, but only accept K128.
    return callable(getattr(deep_gemm, "fp8_einsum", None)) and hasattr(
        getattr(deep_gemm, "epilogue", None), "FP8CastWithClamp"
    )


@lru_cache(maxsize=1)
def wo_a_grouped_gemm():
    import deep_gemm

    name = (
        "ppu0017_m_grouped_fp8_fp4_gemm_nt_masked"
        if ppu_mega_packed_scales()
        else "m_grouped_fp8_fp4_gemm_nt_masked"
    )
    return getattr(deep_gemm, name, None)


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


def unpack_ppu_gemm_scales(packed: torch.Tensor) -> torch.Tensor:
    """Undo the PPU tile permutation into grouped or dense column-major words."""
    *batch, rows, width = packed.shape
    return (
        packed.view(*batch, rows // 128, width, 32, 4)
        .movedim(-3, -4)
        .transpose(-1, -2)
        .contiguous()
        .view(*batch, width, rows)
        .transpose(-1, -2)
    )


def interleave_packed_query_scales(packed: torch.Tensor, heads: int) -> torch.Tensor:
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        interleave_query_rows,
    )

    # Invert the 128-row TMA tile without decoding or rounding UE8M0 bytes.
    logical = unpack_ppu_gemm_scales(packed)
    return pack_ppu_gemm_scales(interleave_query_rows(logical, heads))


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


def _pack_wo_a_scales(scales: torch.Tensor) -> torch.Tensor:
    """Pack all groups together. Only the scale storage needs 128-row tiles."""
    rows, groups, words = scales.shape
    aligned = (rows + 127) // 128 * 128
    if rows <= 32:
        # The first 32 rows occupy lane zero of every four-word vector.
        packed = scales.new_full((groups, words, 32, 4), 0x7F7F7F7F)
        packed[:, :, :rows, 0].copy_(scales.permute(1, 2, 0))
        return packed.view(groups, 128, words)
    if aligned != rows:
        padded = scales.new_full((aligned, groups, words), 0x7F7F7F7F)
        padded[:rows].copy_(scales)
        scales = padded
    return (
        scales.view(aligned // 128, 4, 32, groups, words)
        .permute(3, 0, 4, 2, 1)
        .contiguous()
        .view(groups, aligned, words)
    )


def _wo_a_gemm(x, sf, weight, weight_scales, y, counts, gemm):
    gemm(
        (x, sf),
        (weight, weight_scales),
        y,
        counts,
        x.shape[1],
        recipe_a=(1, 32),
        recipe_b=(1, 32),
        disable_ue8m0_cast=True,
    )


def project_packed_wo_a(x, sf, counts, weight, weight_scales):
    """Consume FlashMLA grouped output and emit WO_B's packed FP8 input."""
    from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
        sglang_per_token_group_quant_fp8_packed_ue8m0,
    )

    rows = x.shape[1]
    assert x.shape == (8, rows, 4096) and x.is_contiguous()
    assert sf.shape == (8, (rows + 127) // 128 * 128, 32)
    assert counts.shape == (8,) and counts.dtype == torch.int32
    y = x.new_empty((8, rows, 1024), dtype=torch.bfloat16)
    _wo_a_gemm(x, sf, weight, weight_scales, y, counts, wo_a_grouped_gemm())
    return sglang_per_token_group_quant_fp8_packed_ue8m0(y)


def _project_wo_a_grouped(data, scales, weight, weight_scales, output, gemm):
    rows, groups, width = data.shape
    # Bound staging memory independently of the prefill length. At 8 groups
    # and 4096 rows the FP8 and BF16 workspaces are 128 and 64 MiB.
    # Keep both FP8 input and BF16 output in token-major order. The same
    # 4096-row chunks and scale packer are used as in the original path.
    if _EP8_WOA704 and rows in _EP8_ROWS and ppu_mega_packed_scales():
        import deep_gemm

        direct = getattr(deep_gemm._C, "ppu0017_ep8_wo704", None)
        if (
            callable(direct)
            and data.is_cuda
            and scales.shape == (rows, 8, 32)
            and scales.device == data.device
            and weight.shape == (8, 1024, 4096)
            and weight.dtype == data.dtype
            and weight_scales.shape == (8, 1024, 32)
            and weight_scales.dtype == torch.int32
            and output is not None
            and output.shape == (rows, 8, 1024)
            and deep_gemm.get_num_sms() == 142
            and data.data_ptr() % 128 == 0
            and output.device == data.device
            and output.data_ptr() % 128 == 0
            and torch.cuda.get_device_capability(data.device) == (9, 0)
            and all(
                t.is_contiguous() and t.device == data.device and t.data_ptr() % 16 == 0
                for t in (weight, weight_scales)
            )
        ):
            direct_sf = getattr(deep_gemm._C, "ppu0017_ep8_wosf704", None)
            raw = (
                callable(direct_sf)
                and _EP8_WOSF704
                and _raw_wo704(scales, rows, deep_gemm)
            )
            counts = scales.new_full((8,), 4096)
            for start in range(0, rows, 4096):
                part = slice(start, start + 4096)
                if raw:
                    direct_sf(
                        data[part],
                        scales[part],
                        weight,
                        weight_scales,
                        output[part],
                        counts,
                    )
                else:
                    direct(
                        data[part],
                        _pack_wo_a_scales(scales[part]),
                        weight,
                        weight_scales,
                        output[part],
                        counts,
                    )
            return output
    chunk = min(rows, 4096)
    fuse_pack = data.is_cuda and 1 < rows <= 192 and scales.shape == (rows, 8, 32)
    if not fuse_pack:
        counts = scales.new_full((groups,), chunk)
    scratch = data.new_empty((groups, chunk, weight.shape[1]), dtype=torch.bfloat16)
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        size = end - start
        if fuse_pack:
            from sglang.kernels.ops.quantization.ppu_wo_a import pack_wo_a_decode

            x, sf, counts = pack_wo_a_decode(data, scales)
        else:
            if size != chunk:
                counts.fill_(size)
            # Canonicalize the TMA stride even for a singleton M.
            x = data[start:end].view(torch.int64).transpose(0, 1)
            x = x.contiguous().view(-1).view(groups, size, width // 8)
            sf = _pack_wo_a_scales(scales[start:end])
        y = scratch.view(chunk, -1)[:size].view(groups, size, -1)
        _wo_a_gemm(x.view(data.dtype), sf, weight, weight_scales, y, counts, gemm)
        if output is None:
            from sglang.kernels.ops.quantization.per_token_group_quant_packed_sfa import (
                sglang_per_token_group_quant_fp8_packed_ue8m0,
            )

            return sglang_per_token_group_quant_fp8_packed_ue8m0(y)
        output[start:end].view(torch.int64).copy_(y.transpose(0, 1).view(torch.int64))
        del x, sf
    return output


def _raw_wo704(scales, rows, dg):
    return (
        scales.stride() == (1, rows * 32, rows)
        and scales.data_ptr() % 16 == 0
        and getattr(dg, "get_tc_util", lambda: None)() == 100
        and not any(
            k in os.environ
            for k in (
                "DG_BLOCK_M",
                "DG_BLOCK_N",
                "DG_NUM_SUB_TILES",
                "DG_PPU_FORCE_MULTICAST",
                "DG_PPU_NUM_1D_BLOCKS_PER_GROUP",
                "DG_PPU_CLUSTER_GROUP_SYNC",
                "DG_PPU_MAINLOOP_SYNC_K",
                "DG_PPU_FP8_1X3",
                "DG_PPU_FP8_SPLIT_K",
            )
        )
    )


def _woq704_supported(data, scales, weight, weight_scales, dg):
    rows = data.shape[0]
    return (
        data.is_cuda
        and data.shape == (rows, 8, 4096)
        and data.data_ptr() % 128 == 0
        and data.dtype == torch.float8_e4m3fn
        and scales.dtype == torch.int32
        and scales.shape == (rows, 8, 32)
        and scales.device == data.device
        and weight.shape == (8, 1024, 4096)
        and weight.dtype == data.dtype
        and weight_scales.shape == (8, 1024, 32)
        and weight_scales.dtype == torch.int32
        and all(
            t.is_contiguous() and t.device == data.device and t.data_ptr() % 16 == 0
            for t in (weight, weight_scales)
        )
        and data.is_contiguous()
        and dg.get_num_sms() == 142
        and torch.cuda.get_device_capability(data.device) == (9, 0)
        and _raw_wo704(scales, rows, dg)
    )


def _try_woq704(data, scales, weight, weight_scales, dg):
    if not ppu_mega_packed_scales():
        return None
    rows = data.shape[0]
    op = getattr(getattr(dg, "_C", None), "ppu0017_ep8_woq704", None)
    if not (
        _EP8_WOQ704
        and _EP8_WOA704
        and callable(op)
        and _EP8_WOSF704
        and _woq704_supported(data, scales, weight, weight_scales, dg)
    ):
        return None
    q = data.new_empty((rows, 8, 1024))
    sf = scales.new_empty((rows, 64))
    counts = scales.new_full((8,), 4096)
    for start in range(0, rows, 4096):
        part = slice(start, start + 4096)
        op(data[part], scales[part], weight, weight_scales, q[part], sf[part], counts)
    return q.flatten(1), sf


def try_cp8_woq704(data, scales, weight, weight_scales):
    import deep_gemm as dg

    if not ppu_mega_packed_scales():
        return None
    rows = data.shape[0]
    ext = getattr(dg, "_C", None)
    op = getattr(ext, "ppu0017_cp8_woq704", None)
    if not callable(op):
        return None
    if rows not in _CP8_ROWS and not (
        rows in _CP8_TEXT_ROWS
        and _CP8_WOQ_TEXT704
        and getattr(ext, "supports_cp8_woq_text704", False) is True
    ):
        return None
    if _CP8_WOQ_GRID704:
        dense = getattr(ext, "ppu0017_try_cp8_woq_grid704", None)
        if callable(dense):
            return dense(data, scales, weight, weight_scales, None, None)
    if not _woq704_supported(data, scales, weight, weight_scales, dg):
        return None
    q = data.new_empty((rows, 8, 1024))
    if q.data_ptr() % 128:
        return None
    sf = scales.new_empty(((rows + 127) // 128 * 128, 64))
    counts = scales.new_full((8,), rows)
    op(data, scales, weight, weight_scales, q, sf, counts)
    return q.flatten(1), sf


def project_wo_a(
    data, packed_scales, weight, weight_scales, *, out=None, quantize_for_wo_b=False
):
    import deep_gemm

    assert packed_scales.dtype == torch.int32 and packed_scales.shape[-1] == 32, (
        "project_wo_a expects packed int32 per-32 UE8M0 scales, got "
        f"{packed_scales.dtype} {tuple(packed_scales.shape)}"
    )
    rows, groups, _ = data.shape
    rank = weight.shape[1]
    if out is None and quantize_for_wo_b and rows in _EP8_ROWS:
        pair = _try_woq704(data, packed_scales, weight, weight_scales, deep_gemm)
        if pair is not None:
            return pair
    output = out
    if output is None and not (quantize_for_wo_b and data.is_cuda and 1 < rows <= 192):
        output = data.new_empty((rows, groups, rank), dtype=torch.bfloat16)
    grouped = wo_a_grouped_gemm()
    if (
        callable(grouped)
        and rows > 0
        and data.shape[1:] == (8, 4096)
        and data.dtype == torch.float8_e4m3fn
        and rank == 1024
        and data.is_contiguous()
        and data.storage_offset() % 8 == 0
        and (
            output is None
            or (
                output.dtype == torch.bfloat16
                and output.is_contiguous()
                and output.storage_offset() % 4 == 0
            )
        )
    ):
        return _project_wo_a_grouped(
            data, packed_scales, weight, weight_scales, output, grouped
        )
    if output is None:
        output = data.new_empty((rows, groups, rank), dtype=torch.bfloat16)
    group_output = output.new_empty((rows, rank))
    gemm = _wo_a_dense_gemm(deep_gemm)
    if not callable(gemm):
        raise RuntimeError("DeepGEMM lacks the WO_A FP8 GEMM for this PPU architecture")
    for group in range(groups):
        gemm(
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
    *,
    q_is_packed=False,
):
    from flash_mla.fused_norm_rope_attn_rope_cast import prefill

    rows, heads, width = q.shape
    packed_q = q
    if not q_is_packed:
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

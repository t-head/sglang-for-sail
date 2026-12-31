"""Opt-in FP8 Wv/O for DSpark Draft, with a separate BF16 fallback."""

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.layers.ppu_dsv41_deepgemm_wv_o import (
    prepare_wv_o,
    project_prepared_wv_o,
    try_project,
)

# Three Draft rows per request. The SWA window stays 192 columns wide.
DRAFT_MEGA_ROWS = (48, 96, 192, 384, 768)


def retain_draft_wv(attn, weight, scale, *, pack_mega=False):
    """Keep the checkpoint codes, not a requantized BF16 weight."""
    if (
        weight.shape != (8192, 4096)
        or weight.dtype != torch.float8_e4m3fn
        or scale.shape != (8192, 1)
        or scale.dtype != torch.float32
    ):
        return False
    device = attn.wo_a.weight.device
    if attn.draft_wv_fp8 is None:
        # Own storage: the checkpoint loader can recycle its input tensors.
        attn.draft_wv_fp8 = (
            weight.to(device, copy=True).contiguous().view(8, 1024, 4096)
        )
        attn.draft_wv_scale = scale.to(device, copy=True).contiguous().view(8, 1024, 1)
    else:
        # Existing captured graphs must continue reading the same addresses.
        attn.draft_wv_fp8.copy_(weight.reshape(8, 1024, 4096))
        attn.draft_wv_scale.copy_(scale.reshape(8, 1024, 1))
    if pack_mega:
        from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
            interleave_output_columns,
        )

        # Permute only K: the per-output-channel scale is unchanged.
        packed = interleave_output_columns(attn.draft_wv_fp8.view(torch.uint8))
        if attn.draft_mega_wv is None:
            attn.draft_mega_wv = packed.contiguous().view(weight.dtype)
        else:
            attn.draft_mega_wv.view(torch.uint8).copy_(packed)
    return True


def try_draft_wv_o(attn, context):
    """Use the Draft's post-inverse-RoPE BF16 context without changing its fallback."""
    if (
        attn.draft_wv_fp8 is None
        or context.dtype != torch.bfloat16
        or not context.is_cuda
        or not context.is_contiguous()
        or context.ndim != 3
        or context.shape[1:] != (8, 4096)
        or not 0 < context.shape[0] <= 262143
    ):
        return None
    m = context.shape[0]
    x, sx = sglang_per_token_quant_fp8(context.view(m * 8, 4096))
    return try_project(
        attn,
        x.view(m, 8, 4096),
        sx.view(m, 8, 1),
        attn.draft_wv_fp8,
        attn.draft_wv_scale,
    )


def try_draft_mega_528_wv_o(attn, backend, pool, batch, q, run_attention):
    """Keep Draft SWA storage and BF16 attention; fuse only the output path."""
    if (
        not attn._draft_mega_rows
        or not batch.forward_mode.is_target_verify()
        or not getattr(backend, "is_dspark_draft", False)
        or getattr(backend, "native_fp8", False)
        or pool.get_swa_key_bytes_per_token() != 528
        or q.shape[0] not in attn._draft_mega_rows
        or q.shape != (3 * batch.batch_size, 64, 512)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
    ):
        return None
    prepared = prepare_wv_o(attn, q.device, attn.draft_mega_wv, attn.draft_wv_scale)
    if prepared is None:
        return None

    context, scale = run_attention(bf16_output=False)
    return project_prepared_wv_o(prepared, context, scale)


def draft_mega_attention(q, kv, indices, lengths, positions, rope, sink, scale):
    """Consume chunk-major BF16 Q and emit post-RoPE channelwise FP8 context."""
    from flash_mla import fused_norm_rope_attn_rope_cast as mega

    return mega.decode(
        enable_q_norm=False,
        rms_norm_eps=0.0,
        token_positions=positions.to(torch.int32),
        is_rope_neox_style=False,
        rope_dim=64,
        cos_sin_cache=rope,
        n_wv_group=8,
        num_per_channels=4096,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        q=q,
        k_cache=kv,
        indices_in_kvcache=indices,
        sm_scale=scale,
        attn_sink=sink,
        topk_length=lengths,
        use_fp8_compute=True,
    )


def try_draft_mega_wv_o(attn, backend, pool, q, positions, sink):
    if (
        attn.draft_mega_wv is None
        or not getattr(backend, "is_dspark_draft", False)
        or not pool.uniform_fp8
        or q.ndim != 3
        or q.shape[0] not in DRAFT_MEGA_ROWS
        or q.shape[1:] != (64, 512)
        or q.dtype != torch.bfloat16
        or not q.is_contiguous()
        or positions.shape != (q.shape[0],)
        or sink.shape != (64,)
    ):
        return None
    try:
        from flash_mla import fused_norm_rope_attn_rope_cast as mega
    except ImportError:
        return None

    if not getattr(mega, "NATIVE_FP8_CHANNELWISE_OUTPUT", False):
        return None
    from sglang.srt.layers.attention.deepseek_v4_backend import DSV4AttnMetadata

    core = backend.forward_metadata.core_attn_metadata
    if not isinstance(core, DSV4AttnMetadata):
        return None
    indices, lengths = core.swa_page_indices, core.swa_topk_lengths
    if (
        indices.shape != (q.shape[0], 192)
        or indices.dtype != torch.int32
        or indices.stride(-1) != 1
        or lengths is None
        or lengths.shape != (q.shape[0],)
        or lengths.dtype != torch.int32
        or not lengths.is_contiguous()
    ):
        return None
    page = pool.get_swa_key_page_size()
    cache = pool.get_swa_key_buffer_radix(attn.layer_id)
    if (
        pool.get_swa_key_bytes_per_token() != 512
        or cache.dtype != torch.float8_e4m3fn
        or cache.ndim != 2
        or cache.stride() != (page * 512, 1)
        or cache.shape[1] < page * 512
    ):
        return None
    cache = cache[:, : page * 512].view(-1, page, 1, 512)
    x, sx, _ = draft_mega_attention(
        q,
        cache,
        indices,
        lengths,
        positions,
        attn.draft_mega_rope,
        sink,
        backend.softmax_scale,
    )
    return try_project(attn, x, sx, attn.draft_mega_wv, attn.draft_wv_scale)


def refresh_draft_mega_q_b(attn):
    """Keep Q-B in both layouts so other batches still use normal FlashMLA."""
    from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
        interleave_query_rows,
    )

    linear = attn.wq_b
    w, sf = linear.weight, getattr(linear, "weight_scale", None)
    if w.shape == (1280, 32768):
        w = w.t()
    if not (
        w.shape == (32768, 1280)
        and w.dtype == torch.float8_e4m3fn
        and sf is not None
        and sf.dtype == torch.float32
        and sf.numel() == 32768
        and getattr(linear, "input_scale", None) is None
        and getattr(linear, "bias", None) is None
    ):
        if attn.draft_mega_q_b is not None:
            raise ValueError("Cannot reload an incompatible Draft MegaAttention Q-B")
        return
    packed = interleave_query_rows(w.contiguous().view(torch.uint8), 64)
    scales = interleave_query_rows(sf.reshape(-1, 1), 64)
    if attn.draft_mega_q_b is None:
        attn.draft_mega_q_b = packed.contiguous().view(w.dtype)
        attn.draft_mega_q_b_scale = scales.contiguous()
    else:
        attn.draft_mega_q_b.view(torch.uint8).copy_(packed)
        attn.draft_mega_q_b_scale.copy_(scales)


def project_draft_mega_q_b(attn, activation):
    if (
        activation.ndim != 2
        or activation.shape[0] not in DRAFT_MEGA_ROWS
        or activation.shape[1] != 1280
        or activation.dtype != torch.bfloat16
        or not activation.is_contiguous()
    ):
        return None
    import deep_gemm

    rows = activation.shape[0]
    out = activation.new_empty((rows, 32768))
    kwargs = {}
    if rows == 192:
        cu = torch.cuda.get_device_properties(activation.device).multi_processor_count
        kwargs["configs"] = (cu, 192, 256, 128, 48, 64, 3, (0, 0, 0))
    deep_gemm.fp8_gemm_nt(
        sglang_per_token_quant_fp8(activation),
        (attn.draft_mega_q_b, attn.draft_mega_q_b_scale),
        out,
        **kwargs,
    )
    return out

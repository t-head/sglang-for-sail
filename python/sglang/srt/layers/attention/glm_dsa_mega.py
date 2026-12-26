"""GLM DSA MegaAttention integration helpers.

Default-off feature that routes GLM DSA layers through the FlashMLA-for-sail
PR#115 fused kernel (Q RoPE + sparse attention + output cast in one launch),
reusing the SAIL channel4096 mega wrappers. Two model shapes are covered:

* GLM5.3 (GlmMoeDsa): absorbed latent 576 = 512 nope + 64 rope, non-neox
  interleaved RoPE (rope_interleave=True). D576 fused prefill/decode, V = first
  512 KV channels, 656-byte V3.2 FP8 decode cache (byte-identical to the existing
  DSA pool row). No output inverse-RoPE.
* GLM5.3-Flash (Glm5Next) DSA layers: NoPE latent 512 (qk_rope_head_dim=0).
  D512 fused path with an identity cos_sin_cache so the kernel's Q-RoPE and
  output inverse-RoPE are no-ops. Decode cache uses the 528-byte V4.1 layout
  (512 FP8 + 16 per-32 UE8M0 scales); same byte count as the existing NoPE pool.

KDA linear-attention layers and every non-GLM model never reach this module:
the gate is off by default and only opens for GLM DSA archs on SAIL SM89 in the
supported envelope. Anything outside the envelope falls back to the standard
DSA path unchanged.

Inside the envelope mega is the FUSED OPTION OF THE NON-Q8 (bf16) FAMILY:
the PR#115 kernel computes in bf16 (fp8 is output-cast only), so it replaces
only the bf16 sparse prefill impl (flashmla_sparse). The q8 family
(flashmla_sparse_q8, native E4M3 compute) keeps the stock path entirely --
prefill AND decode -- until a native-fp8 fused kernel is available; replacing
it with bf16 mega would downgrade compute precision. Within the non-q8 family
decode is always fused, and prefill additionally passes a per-batch short-q x
long-kv domain gate (``mega_prefill_domain``); out-of-domain batches fall back
to the configured impl unchanged. The model-side RAW-q gate and the backend
dispatch evaluate the SAME predicate with the same q row count, so the rope
contract never diverges. The family restriction propagates through the single
``_glm_mega_active`` flag that every decision point reads (prefill dispatch,
decode dispatch, model-side RAW-q gate).

The kernel ropes Q internally, so the framework must hand it RAW q_pe while the
KV cache still stores ROPED k_pe (see ``rope_k_pe_only``). The fused output is
FP8 channel4096 in WV layout; ``unpermute_mega_output_fused`` dequantizes and
un-permutes it back to the [tokens, heads, 512] latent the existing w_vc /
o_proj consume in ONE triton pass (same fp32 arithmetic and bf16 rounding as
the multi-pass reference ``bridge_mega_output``, bit-identical output).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.model_executor.forward_mode import ForwardMode

try:
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False

# Head counts the PR#115 fused decode admits natively (8 per WV group).
_MEGA_HEADS = (8, 64)
_D_V = 512
_WV_GROUP_SIZE = 8
_ROPE_DIM = 64

# Sparse prefill impls mega may replace: ONLY the non-q8 (bf16) family.
# The PR#115 fused kernel computes in bf16 (fp8 is output-cast only), so it is
# the fused option of the bf16 sparse family. Replacing the q8 impl (native
# E4M3 Q/KV/P compute) would downgrade compute precision and lose the fp8
# speed advantage, so q8 configs keep the stock path entirely until a
# native-fp8 fused kernel is available.
_MEGA_PREFILL_IMPLS = ("flashmla_sparse",)

# Prefill domain thresholds inherited from the DSV4.1 mega gate
# (deepseek_v4_mega_backend._mega_paged_prefill). These are DESIGN CHOICES, not
# operator hard limits: the PR#115 kernel runs longer q too (measured), just
# outside its tuned short-q x long-kv domain. Tune after device measurement.
_MEGA_PREFILL_MAX_Q_TOKENS = 1024
_MEGA_PREFILL_MIN_GATHER = 32768
_MEGA_PREFILL_GATHER_PER_Q = 192


def glm_dsa_mega_enabled() -> bool:
    """Feature switch, default OFF."""
    return envs.SGLANG_GLM_DSA_MEGA_ATTN.get()


def is_glm_dsa_mega_arch(hf_config) -> bool:
    """True only for the two GLM DSA families this feature targets.

    Glm5Next KDA layers use a separate linear-attention module and never reach
    the DSA backend, so an arch-level gate is sufficient to keep them untouched.
    """
    arch = getattr(hf_config, "architectures", None) or []
    arch = arch[0] if arch else getattr(hf_config, "model_type", "")
    return arch in (
        "GlmMoeDsaForCausalLM",
        "GlmMoeDsaForCausalLMNextN",
        "Glm5NextForConditionalGeneration",
        "Glm5NextForConditionalGenerationNextN",
    )


def mega_supported_shape(
    *,
    num_heads: int,
    head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    page_size: int,
    is_sail: bool,
    device_sm: int,
    dcp_size: int,
    attn_cp_size: int,
    index_kpool: int,
    hisparse: bool,
    speculative: bool,
    kv_cache_dtype: torch.dtype,
) -> bool:
    """Narrow initial envelope; everything else falls back to the stock path.

    D576 (GLM5.3): kv_lora_rank 512 + rope 64. D512 (Flash NoPE): kv_lora_rank
    512 + rope 0. Both need SAIL SM89+, page 64, native head counts, and no
    DCP / prefill-CP / index-kpool / hisparse / speculative interaction in this
    first cut.

    ``attn_cp_size > 1`` (prefill context parallel) is excluded defensively:
    under interleave CP each rank's q holds only its local token shard while
    ``forward_batch.positions`` stays GLOBAL, so the fused prefill entry would
    hand the kernel a positions vector longer than q.size(0) and trip its
    row-count assertion (crash, not fallback). True CP support needs a
    CP-local positions shard at the fused entry; until then any CP width > 1
    keeps the stock path, which is CP-aware.

    ``device_sm`` is the FULL SM number (get_platform().device_sm, same source
    as the stock flashmla_sparse_q8 gate in dsa_backend), NOT the capability
    major: 890P reports capability (8, 9) -> device_sm 89, so a major>=9 test
    would silently exclude it.

    The fused decode reads tiled FP8 KV rows (656-byte V3.2 / 528-byte V4.1), so
    the KV cache must be fp8_e4m3. A bf16/auto KV pool would be misread as FP8
    rows and silently compute wrong results; any non-fp8 dtype falls back to the
    stock path even when the switch is on (no error). The backend additionally
    requires the tiled fp8_ds_mla store layout (dsa_kv_cache_store_fp8).
    """
    if not (glm_dsa_mega_enabled() and is_sail and device_sm >= 89):
        return False
    if kv_cache_dtype != torch.float8_e4m3fn:
        return False
    if num_heads not in _MEGA_HEADS or page_size != 64:
        return False
    if (
        dcp_size != 1
        or attn_cp_size != 1
        or index_kpool != 1
        or hisparse
        or speculative
    ):
        return False
    if kv_lora_rank != _D_V:
        return False
    if head_dim == 576:
        return qk_rope_head_dim == _ROPE_DIM
    if head_dim == 512:
        return qk_rope_head_dim == 0
    return False


def mega_supported_impls(
    *,
    prefill_impl: str,
    decode_impl: str,
    kv_cache_store_fp8: bool,
) -> bool:
    """Impl-level gate: mega is the fused option of the NON-Q8 family only.

    Mega computes in bf16, so it may replace only the bf16 sparse prefill
    impl (flashmla_sparse). The q8 impl (native E4M3 compute) is rejected:
    replacing it would downgrade compute precision, so the whole q8 family
    keeps the stock path. This single gate drives _glm_mega_active, which the
    prefill dispatch, the decode dispatch and the model-side RAW-q gate all
    read, so the family restriction propagates to every decision point. The
    fused decode lives in the flashmla_kv decode path and reads tiled
    fp8_ds_mla KV rows, so the tiled fp8 store is required. Any other
    configured backend keeps the stock path even with the switch on.
    """
    return (
        prefill_impl in _MEGA_PREFILL_IMPLS
        and decode_impl == "flashmla_kv"
        and kv_cache_store_fp8
    )


def mega_prefill_domain(forward_batch, *, num_q_tokens: int) -> bool:
    """Per-batch short-q x long-kv extend domain (DSV4.1 gate, GLM-ized).

    Inside the domain the fused prefill replaces the configured impl; outside
    it the batch falls back to the configured stock impl (q8 or sparse), which
    needs ROPED q. The model-side RAW-q gate (_glm_mega_q_raw) and the backend
    dispatch call this SAME predicate with the SAME q row count, so the rope
    contract never diverges between the two decision points.

    * EXTEND / MIXED only. This is a defensive narrowing of DSV4.1's
      ``is_extend_without_speculative``: DLLM_EXTEND routes the PAGED top-k
      transform (no ragged bf16 KV prep for the fused entry) and
      DRAFT_EXTEND_V2 uses the decode impl; both stay stock.
    * ``gather_tokens = sum(seq_lens)`` — the envelope requires index_kpool=1;
      a kpool>1 expansion would divide by kpool like DSV4.1's compress_ratio.
    * H8 and H64 are both admitted (the envelope head counts). Whether H8
      prefill sits inside the operator's TUNED domain is unverified (pending
      operator-side review); the API admits H8 with topk divisible by 64.
    * Graph capture: the predicate reads host-side seq_lens_cpu, so during
      CUDA-graph capture it returns False and the graph captures the stock
      path (a batch-specific branch must not be baked into a replayed graph).
      Decode never reaches this predicate (decode is always mega).
    * Debug-only force: SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN bypasses ONLY
      the q<=1024 and gather thresholds (for forced-mega profiling of whole
      long prefill). The mode / seq_lens_cpu / capture guards above still
      apply and the static envelope gate is separate and untouched; default
      OFF keeps production semantics unchanged.
    """
    mode = forward_batch.forward_mode
    if mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return False
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if seq_lens_cpu is None:
        return False
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return False
    if envs.SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN.get():
        return True
    if num_q_tokens > _MEGA_PREFILL_MAX_Q_TOKENS:
        return False
    gather_tokens = int(seq_lens_cpu.sum())
    return gather_tokens >= max(
        _MEGA_PREFILL_MIN_GATHER, _MEGA_PREFILL_GATHER_PER_Q * num_q_tokens
    )


def rope_k_pe_only(
    rotary_emb,
    positions: torch.Tensor,
    q_pe: torch.Tensor,
    k_pe: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """RoPE k_pe for the cache write, leave q_pe RAW for the fused kernel.

    The fused kernel applies Q-RoPE itself; the decode cache must already hold
    roped k_pe. Returns (raw q_pe, roped k_pe).

    A-line optimization 3: the model CUDA RoPE (RotaryEmbedding.forward_cuda)
    has no query-free entry and ropes q/k in one launch, and it mutates q IN
    PLACE, so a bare ``raw_q_pe = q_pe`` alias would be silently roped and the
    kernel would rope it a second time (double RoPE -> corrupted attention).
    K-RoPE depends only on (positions, table, k values): pass a throwaway
    [T, head_size] scratch row as the query instead of the real q_pe. The
    real q_pe is never written, so RAW is preserved by alias at zero copy
    cost and k_pe is roped bit-identically to the old clone path.
    The fallback kernel branch may read the full query shape, so there keep
    the previous snapshot (clone) behavior.
    """
    if getattr(rotary_emb, "use_fallback_kernel", False):
        raw_q_pe = q_pe.clone()
        _, roped_k_pe = rotary_emb(positions, q_pe, k_pe)
        return raw_q_pe, roped_k_pe
    scratch_q = torch.empty(
        positions.shape[0],
        rotary_emb.head_size,
        dtype=q_pe.dtype,
        device=q_pe.device,
    )
    _, roped_k_pe = rotary_emb(positions, scratch_q, k_pe)
    return q_pe, roped_k_pe


def pack_mega_query(q: torch.Tensor) -> torch.Tensor:
    """Reorder q channels into the layout the PR#115 fused kernels read.

    The kernels load logical channel (head, dim) from flat offset
    (dim//16)*(H*16) + head*16 + dim%16, where H = q.size(1) (padded heads
    included), i.e. a [D//16 tiles][H heads][16] interleave — the layout produced
    by permute_q_b_proj weights (FlashMLA csrc fused_v41_projection.cu:11-12,
    read offsets fused_v41_h128_bf16.cu:358 / fused_v41_wi.cuh:751/780/816).
    DSV4.1 gets this via interleave_query_rows at weight load or pack_query at
    runtime (deepseek_v4_mega_backend.py:26-35); the GLM path packs here instead.
    Pure tensor ops, contiguous materialization, no host sync (CUDA-graph safe).
    Input/output shape [T, H, D] with D % 16 == 0 (D576 -> 36 tiles, D512 -> 32).
    """
    t, h, d = q.shape
    return q.view(t, h, d // 16, 16).transpose(1, 2).reshape(t, h, d).contiguous()


def bridge_mega_output(
    out_fp8: torch.Tensor,
    out_sf: Optional[torch.Tensor],
    num_heads: int,
    d_v: int = _D_V,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Dequantize channel4096 FP8 + un-permute WV layout -> [T, heads, d_v] bf16.

    out_fp8: [T, n_wv_group, 8*d_v] float8_e4m3fn (padded heads allowed).
    out_sf:  [T, n_wv_group, 1] float32 per-token/per-WV-group scale, or None
             for BF16 output (num_per_channels=0).
    Mirrors the reference un-permute in FlashMLA PR#115
    tests/fused_norm_rope_attn_rope_cast/test-...py:318-322.

    Chunked along T: the full-tensor version materialized
    several O(T) fp32 intermediates (multi-GB at 30k-token prefill chunks) and
    OOMed under mem-fraction-static 0.9. Each chunk performs exactly the same
    arithmetic (fp32 dequant -> WV un-permute -> bf16 round) and writes straight
    into the preallocated bf16 output, so results are bit-identical and the
    transient peak is bounded by chunk_tokens.
    """
    tokens = out_fp8.shape[0]
    n_wv_group = out_fp8.shape[1]
    n_tiles = d_v // 32
    out = torch.empty(
        tokens, num_heads, d_v, dtype=torch.bfloat16, device=out_fp8.device
    )
    for start in range(0, tokens, chunk_tokens):
        stop = min(start + chunk_tokens, tokens)
        c = stop - start
        block = out_fp8[start:stop].to(torch.float32)
        if out_sf is not None:
            block.mul_(out_sf[start:stop].to(torch.float32))
        # [c, G, 8*d_v] -> [c, G, d_v//32, 8, 32] -> swap -> logical [c, G*8, d_v]
        perm = block.view(c, n_wv_group, n_tiles, _WV_GROUP_SIZE, 32).transpose(2, 3)
        heads_done = 0
        for g in range(n_wv_group):
            if heads_done >= num_heads:
                break
            take = min(_WV_GROUP_SIZE, num_heads - heads_done)
            dst = out[start:stop, heads_done : heads_done + take, :].view(
                c, take, n_tiles, 32
            )
            # copy_ converts fp32 -> bf16 with the same rounding as .to().
            dst.copy_(perm[:, g, :take])
            heads_done += take
    return out


if _TRITON_AVAILABLE:

    @triton.jit
    def _mega_unpermute_dequant_kernel(
        fp8_ptr,  # [c, G, 8*512] float8_e4m3fn chunk view
        sf_ptr,  # [c, G, 1] float32 chunk view (dummy when HAS_SF is False)
        out_ptr,  # [c, H, 512] bf16 chunk view
        stride_fp8_t,
        stride_sf_t,
        stride_out_t,
        HAS_SF: tl.constexpr,
    ):
        # One program per (token, logical head): 512 output elements. The WV
        # offset formula is the exact inverse of the kernel's interleaved
        # store (group*4096 + tile*256 + in_group*32 + lane), same mapping as
        # bridge_mega_output's view/transpose. Arithmetic order matches the
        # reference bit-for-bit: fp8 -> fp32 (exact) -> * scale (fp32) -> bf16
        # (RTNE). No masks needed: chunk rows / heads / 512 are exact.
        t = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        g = h // 8
        j = h % 8
        d = tl.arange(0, 512)
        offs_wv = g * 4096 + (d // 32) * 256 + j * 32 + (d % 32)
        x = tl.load(fp8_ptr + t * stride_fp8_t + offs_wv).to(tl.float32)
        if HAS_SF:
            s = tl.load(sf_ptr + t * stride_sf_t + g)
            x = x * s
        y = x.to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + t * stride_out_t + h * 512 + d, y)


def unpermute_mega_output_fused(
    out_fp8: torch.Tensor,
    out_sf: Optional[torch.Tensor],
    num_heads: int,
    d_v: int = _D_V,
    chunk_tokens: int = 4096,
) -> torch.Tensor:
    """Single-pass fused dequant + un-permute: [T, G, 8*d_v] FP8 -> [T, H, d_v] bf16.

    Replaces the multi-pass ``bridge_mega_output`` (fp32 cast + scale mul +
    un-permute copy) with ONE triton kernel per chunk: each program reads its
    512 scattered FP8 values, converts to fp32, multiplies the per-(token,
    WV-group) fp32 scale, rounds to bf16 and writes the contiguous logical
    head row. Same arithmetic order as the reference, so outputs are
    bit-identical (device UT proves torch.equal on representative shapes and
    chunk boundaries). Weights are untouched.

    Chunked along T exactly like the reference: transient state is bounded by
    chunk_tokens (the kernel keeps no full-tensor fp32 intermediate at all),
    so the O(T) peak that OOMed the unchunked bridge cannot regress.

    CUDA-graph safe: grid sizes derive from tensor shapes (host-known), no
    .item()/.cpu()/autotune; the JIT compile happens on the first (warmup)
    call, before capture, like every other triton kernel in the stack.
    """
    if not _TRITON_AVAILABLE:
        raise ImportError(
            "GLM DSA MegaAttention fused output bridge requires triton; "
            "the SAIL stack ships it (ppu backend)."
        )
    if d_v != _D_V:
        raise ValueError(f"fused mega bridge expects d_v=512, got {d_v}")
    tokens = out_fp8.shape[0]
    out = torch.empty(
        tokens, num_heads, d_v, dtype=torch.bfloat16, device=out_fp8.device
    )
    if tokens == 0 or num_heads == 0:
        return out
    for start in range(0, tokens, chunk_tokens):
        stop = min(start + chunk_tokens, tokens)
        c = stop - start
        fp8_c = out_fp8[start:stop]
        out_c = out[start:stop]
        if out_sf is not None:
            sf_c = out_sf[start:stop]
            sf_ptr, sf_stride, has_sf = sf_c, sf_c.stride(0), True
        else:
            # Dummy pointer: HAS_SF=False specializes the load away.
            sf_ptr, sf_stride, has_sf = fp8_c, 0, False
        _mega_unpermute_dequant_kernel[(c, num_heads)](
            fp8_c,
            sf_ptr,
            out_c,
            fp8_c.stride(0),
            sf_stride,
            out_c.stride(0),
            HAS_SF=has_sf,
            num_warps=4,
        )
    return out


def identity_cos_sin_cache(
    max_positions: int,
    rope_dim: int = _ROPE_DIM,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """cos=1, sin=0 table: makes the kernel's RoPE / inverse-RoPE identity.

    Used for Flash NoPE latent attention so the D512 fused path (which always
    ropes Q and inverse-ropes the output) is mathematically a no-RoPE attention.
    Layout matches rotary_emb.cos_sin_cache: [max_positions, rope_dim] with the
    first half cos and the second half sin (interleaved/non-neox convention).
    """
    cache = torch.zeros(max_positions, rope_dim, device=device, dtype=dtype)
    cache[:, : rope_dim // 2] = 1.0  # cos = 1
    # sin half stays 0
    return cache


def _cast_scale_inv_to_ue8m0(scales_inv: torch.Tensor) -> torch.Tensor:
    return torch.pow(2, torch.clamp_min(scales_inv, 1e-4).log2().ceil())


def quantize_k_cache_v41_nope(
    latent: torch.Tensor, chunk_tokens: int = 4096
) -> torch.Tensor:
    """Quantize a NoPE 512 latent into the 528-byte V4.1 fused-decode row.

    latent: [T, 512] bf16 (the full absorbed KV latent, no rope).
    Returns uint8 [T, 1, 528]: [512 FP8 data | 16 per-32 UE8M0(e8m0) scales].

    Byte count matches the existing V32_NO_ROPE pool row (512 FP8 + 4 FP32 =
    528), so pool sizing is unchanged; only the scale encoding differs
    (per-128 FP32 -> per-32 e8m0). Mirrors FlashMLA PR#115 tests/quant.py
    V41_FP8Sparse, applied to the full 512 latent under identity RoPE.

    Chunked along T: every step is row-local, so chunking
    bounds the fp32 intermediates without changing any value (bit-identical).
    """
    if latent.ndim == 3:
        latent = latent.squeeze(1)
    tokens, dim = latent.shape
    if dim != _D_V:
        raise ValueError(f"V4.1 NoPE quantizer expects 512 latent, got {dim}")
    tile_size, num_tiles = 32, 16
    row = torch.empty(tokens, 528, dtype=torch.uint8, device=latent.device)
    for start in range(0, tokens, chunk_tokens):
        stop = min(start + chunk_tokens, tokens)
        c = stop - start
        x = latent[start:stop].to(torch.float32).view(c, num_tiles, tile_size)
        amax = x.abs().amax(dim=-1)  # [c, 16]
        scale_inv = _cast_scale_inv_to_ue8m0(amax / 448.0)  # power-of-two, [c,16]
        quantized = (x / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn)
        row[start:stop, :512] = quantized.view(c, dim).view(torch.uint8)
        row[start:stop, 512:] = scale_inv.to(torch.float8_e8m0fnu).view(torch.uint8)
    return row.unsqueeze(1)

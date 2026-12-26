"""UT for GLM DSA MegaAttention integration.

Two layers:

* CPU-runnable (no device / no flash_mla wheel): output-bridge un-permute,
  V4.1 NoPE quantizer round-trip, identity RoPE table, and the feature gate.
  These guard the framework-side bridges that the fused kernel relies on.

* Device-stage (requires SAIL SM89 + a flash_mla wheel built from FlashMLA
  PR#115 main): fused-vs-reference numerical comparison for GLM5.3 D576
  prefill/decode and GLM5.3-Flash D512 NoPE decode. Covers the three mandatory
  verification items ruled by 千手柱间 (seq=89):
    (1) topk=2048 single-main no-extra fused vs non-fused functional + perf A/B;
    (2) NoPE identity-rope bridge numerical equality vs non-fused;
    (3) per-32 e8m0 scale precision parity.

Run CPU part:  pytest test/ppu/unit/test_glm_dsa_mega_attn.py -k "not device"
Run device:    pytest test/ppu/unit/test_glm_dsa_mega_attn.py -k device  (on 890P)
"""

from __future__ import annotations

import pytest
import torch

from sglang.srt.layers.attention import glm_dsa_mega as _gm
from sglang.srt.layers.attention.glm_dsa_mega import (
    bridge_mega_output,
    identity_cos_sin_cache,
    is_glm_dsa_mega_arch,
    mega_prefill_domain,
    mega_supported_impls,
    mega_supported_shape,
    pack_mega_query,
    quantize_k_cache_v41_nope,
    unpermute_mega_output_fused,
)


# --------------------------------------------------------------------------
# CPU-runnable bridge / gate tests
# --------------------------------------------------------------------------
def _permute_into_wv(x: torch.Tensor, n_wv_group: int, d_v: int = 512) -> torch.Tensor:
    """Inverse of bridge_mega_output's un-permute: [T,H,d_v] -> [T,G,8*d_v]."""
    tokens = x.shape[0]
    return (
        x.view(tokens, n_wv_group, 8, d_v // 32, 32)
        .transpose(2, 3)
        .reshape(tokens, n_wv_group, 8 * d_v)
    )


@pytest.mark.parametrize("num_heads,d_qk", [(8, 512), (64, 512), (8, 576), (64, 576)])
def test_pack_mega_query_matches_kernel_offset(num_heads, d_qk):
    """pack_mega_query must equal the kernel's q read formula element-wise.

    Kernel reads logical (head, dim) from flat offset
    (dim//16)*(H*16) + head*16 + dim%16 (fused_v41_h128_bf16.cu:358,
    fused_v41_wi.cuh:751/780/816). CPU-only, no wheel needed.
    """
    torch.manual_seed(0)
    t = 3
    q = torch.randn(t, num_heads, d_qk)
    packed = pack_mega_query(q)
    assert packed.shape == q.shape and packed.is_contiguous()
    flat = packed.reshape(t, -1)
    for head in range(num_heads):
        for dim in range(d_qk):
            offset = (dim // 16) * (num_heads * 16) + head * 16 + dim % 16
            assert torch.equal(flat[:, offset], q[:, head, dim])


def _unique_indices(t: int, topk: int, s_kv: int, device) -> torch.Tensor:
    """Per-row unique indices (no replacement), aligned with the official
    _randperm_batch construction (FlashMLA tests lib.py:120-139)."""
    return torch.stack(
        [torch.randperm(s_kv, device=device)[:topk] for _ in range(t)]
    ).to(torch.int32)


def _mask_unused_rows_nan(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """NaN-mask KV rows no index selects (official lib.py:283-287): a kernel
    that gathers a wrong row then produces NaN output instead of silently
    wrong numbers. x: [N, ...]; indices: [T, topk] int."""
    used = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
    valid = indices[(indices >= 0) & (indices < x.shape[0])].long()
    used[valid] = True
    x = x.clone()
    x[~used] = float("nan")
    return x


@pytest.mark.parametrize("num_heads", [8, 64])
def test_bridge_output_unpermute_exact(num_heads):
    """Integer values exactly representable in e4m3 -> bridge recovers them."""
    torch.manual_seed(0)
    tokens, d_v = 4, 512
    n_wv_group = num_heads // 8
    # values 0..7 are exact in float8_e4m3fn
    ref = torch.randint(0, 8, (tokens, num_heads, d_v), dtype=torch.float32)
    wv = _permute_into_wv(ref, n_wv_group, d_v)
    out_fp8 = wv.to(torch.float8_e4m3fn)
    out_sf = torch.ones(tokens, n_wv_group, 1, dtype=torch.float32)
    got = bridge_mega_output(out_fp8, out_sf, num_heads, d_v).float()
    assert got.shape == (tokens, num_heads, d_v)
    assert torch.equal(got, ref), "WV un-permute must recover the latent exactly"


def test_bridge_output_trims_padded_heads():
    """Padded head count (e.g. 8 -> 64) bridges then trims to the real heads."""
    tokens, d_v, real_heads, padded = 2, 512, 8, 64
    ref = torch.randint(0, 8, (tokens, padded, d_v), dtype=torch.float32)
    wv = _permute_into_wv(ref, padded // 8, d_v)
    got = bridge_mega_output(
        wv.to(torch.float8_e4m3fn),
        torch.ones(tokens, padded // 8, 1),
        real_heads,
        d_v,
    )
    assert got.shape == (tokens, real_heads, d_v)
    assert torch.equal(got.float(), ref[:, :real_heads, :])


def test_bridge_output_bf16_no_scale():
    """num_per_channels=0 (BF16, out_sf=None) path still un-permutes."""
    tokens, num_heads, d_v = 2, 8, 512
    ref = torch.randint(0, 8, (tokens, num_heads, d_v), dtype=torch.float32)
    wv = _permute_into_wv(ref, num_heads // 8, d_v)
    got = bridge_mega_output(wv.to(torch.float8_e4m3fn), None, num_heads, d_v)
    assert torch.equal(got.float(), ref)


def _bridge_full_reference(out_fp8, out_sf, num_heads, d_v=512):
    """v7 full-tensor bridge, kept as the bit-exactness reference for v8."""
    tokens = out_fp8.shape[0]
    n_wv_group = out_fp8.shape[1]
    if out_sf is not None:
        out = out_fp8.to(torch.float32) * out_sf.to(torch.float32)
    else:
        out = out_fp8.to(torch.float32)
    out = (
        out.view(tokens, n_wv_group, d_v // 32, 8, 32)
        .transpose(2, 3)
        .reshape(tokens, n_wv_group * 8, d_v)
    )
    return out[:, :num_heads, :].to(torch.bfloat16)


@pytest.mark.parametrize(
    "tokens,num_heads,n_wv_group,with_sf",
    [
        (4097, 64, 8, True),
        (8192, 64, 8, False),
        (4097, 8, 8, True),
        (16, 8, 1, False),
    ],
)
def test_bridge_chunked_bit_exact_vs_full(tokens, num_heads, n_wv_group, with_sf):
    """v8 chunked bridge must be bit-identical to the full-tensor version.

    Covers T crossing the chunk boundary (4097/8192), the out_sf=None BF16
    path, and padded-head trimming (8 real heads out of 64 slots).
    """
    torch.manual_seed(11)
    out_fp8 = torch.randn(tokens, n_wv_group, 8 * 512).to(torch.float8_e4m3fn)
    out_sf = (torch.rand(tokens, n_wv_group, 1) + 0.5) if with_sf else None
    ref = _bridge_full_reference(out_fp8, out_sf, num_heads)
    got = bridge_mega_output(out_fp8, out_sf, num_heads)
    assert torch.equal(got, ref), "chunked bridge differs from full reference"
    got_small = bridge_mega_output(out_fp8, out_sf, num_heads, chunk_tokens=1024)
    assert torch.equal(got_small, ref), "chunk size must not change results"


def _v41_full_reference(latent):
    """v7 full-tensor V4.1 quantizer, bit-exactness reference for v8."""
    if latent.ndim == 3:
        latent = latent.squeeze(1)
    tokens, dim = latent.shape
    x = latent.to(torch.float32).view(tokens, 16, 32)
    amax = x.abs().amax(dim=-1)
    scale_inv = torch.pow(2, torch.clamp_min(amax / 448.0, 1e-4).log2().ceil())
    quantized = (x / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn)
    data_bytes = quantized.view(tokens, dim).view(torch.uint8)
    scale_bytes = scale_inv.to(torch.float8_e8m0fnu).view(torch.uint8)
    return torch.cat([data_bytes, scale_bytes], dim=-1).unsqueeze(1)


@pytest.mark.parametrize("tokens", [4097, 8192])
def test_v41_quantizer_chunked_bit_exact_vs_full(tokens):
    """v8 chunked quantizer must be bit-identical (rows are independent)."""
    torch.manual_seed(12)
    latent = (torch.randn(tokens, 512) * 3.0).to(torch.bfloat16)
    ref = _v41_full_reference(latent)
    got = quantize_k_cache_v41_nope(latent)
    assert torch.equal(got, ref), "chunked quantizer differs from full reference"
    got3d = quantize_k_cache_v41_nope(latent.unsqueeze(1), chunk_tokens=1024)
    assert torch.equal(got3d, ref), "3D input / chunk size must not change results"


def test_v41_nope_quantizer_roundtrip():
    """528-byte V4.1 row: 512 FP8 + 16 per-32 e8m0 scales; dequant ~ latent."""
    torch.manual_seed(1)
    tokens = 16
    latent = (torch.randn(tokens, 512, dtype=torch.float32) * 3.0).to(torch.bfloat16)
    row = quantize_k_cache_v41_nope(latent)
    assert row.shape == (tokens, 1, 528)
    assert row.dtype == torch.uint8
    data = row[:, 0, :512].view(torch.float8_e4m3fn).float()
    scale = row[:, 0, 512:].view(torch.float8_e8m0fnu).float()
    assert scale.shape == (tokens, 16)
    recon = (data.view(tokens, 16, 32) * scale.unsqueeze(-1)).view(tokens, 512)
    orig = latent.float()
    # e4m3 + per-32 ue8m0 scale: relative error bounded by ~1/16 per element.
    denom = orig.abs().clamp_min(1e-3)
    rel = ((recon - orig).abs() / denom).mean()
    assert rel < 0.10, f"V4.1 NoPE quantization relative error too high: {rel}"
    # cosine similarity should be near 1
    cos = torch.nn.functional.cosine_similarity(recon.flatten(), orig.flatten(), dim=0)
    assert cos > 0.99, f"V4.1 NoPE quantization cosine similarity low: {cos}"


def test_v41_nope_row_byte_count_matches_v32_no_rope():
    """V4.1 row must be 528 bytes, same as the existing NoPE pool row."""
    from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
        fp8_ds_mla_row_width,
    )

    assert fp8_ds_mla_row_width(512, 0) == 528
    row = quantize_k_cache_v41_nope(torch.zeros(1, 512, dtype=torch.bfloat16))
    assert row.shape[-1] == 528


def test_identity_cos_sin_cache():
    cache = identity_cos_sin_cache(8, rope_dim=64)
    assert cache.shape == (8, 64)
    assert torch.all(cache[:, :32] == 1.0), "cos half must be 1"
    assert torch.all(cache[:, 32:] == 0.0), "sin half must be 0"


class _Cfg:
    def __init__(self, arch):
        self.architectures = [arch]


@pytest.mark.parametrize(
    "arch,expected",
    [
        ("GlmMoeDsaForCausalLM", True),
        ("GlmMoeDsaForCausalLMNextN", True),
        ("Glm5NextForConditionalGeneration", True),
        ("Glm5NextForConditionalGenerationNextN", True),
        ("DeepseekV3ForCausalLM", False),
        ("DeepseekV32ForCausalLM", False),
        ("KimiK31ForConditionalGeneration", False),
        ("Glm4MoeForCausalLM", False),
    ],
)
def test_arch_gate(arch, expected):
    assert is_glm_dsa_mega_arch(_Cfg(arch)) is expected


def _shape_kwargs(**over):
    base = dict(
        num_heads=64,
        head_dim=576,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        page_size=64,
        is_sail=True,
        device_sm=89,
        dcp_size=1,
        attn_cp_size=1,
        index_kpool=1,
        hisparse=False,
        speculative=False,
        kv_cache_dtype=torch.float8_e4m3fn,
    )
    base.update(over)
    return base


def test_shape_gate_default_off(monkeypatch):
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "0")
    assert mega_supported_shape(**_shape_kwargs()) is False


def test_shape_gate_envelope(monkeypatch):
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    # GLM5.3 D576 H64 / H8 supported
    assert mega_supported_shape(**_shape_kwargs()) is True
    assert mega_supported_shape(**_shape_kwargs(num_heads=8)) is True
    # Flash D512 NoPE supported
    assert (
        mega_supported_shape(**_shape_kwargs(head_dim=512, qk_rope_head_dim=0)) is True
    )
    # out-of-envelope falls back
    assert mega_supported_shape(**_shape_kwargs(num_heads=16)) is False
    assert mega_supported_shape(**_shape_kwargs(num_heads=32)) is False
    assert mega_supported_shape(**_shape_kwargs(page_size=128)) is False
    assert mega_supported_shape(**_shape_kwargs(dcp_size=2)) is False
    # Prefill CP (interleave) is excluded defensively: each rank's q is its
    # local token shard while forward_batch.positions stays GLOBAL, so the
    # fused prefill entry would trip the kernel's token_positions row-count
    # assertion (crash, not fallback). Any CP width > 1 must keep the
    # CP-aware stock path; dcp_size=1 does not imply CP is off.
    assert mega_supported_shape(**_shape_kwargs(attn_cp_size=2)) is False
    assert mega_supported_shape(**_shape_kwargs(attn_cp_size=8)) is False
    assert mega_supported_shape(**_shape_kwargs(attn_cp_size=8, dcp_size=1)) is False
    assert mega_supported_shape(**_shape_kwargs(index_kpool=2)) is False
    assert mega_supported_shape(**_shape_kwargs(hisparse=True)) is False
    assert mega_supported_shape(**_shape_kwargs(speculative=True)) is False
    assert mega_supported_shape(**_shape_kwargs(is_sail=False)) is False
    # device_sm is the FULL SM number (stock dsa_backend gate semantics):
    # 89/90 hit, 88/80 fall back. The old capability-major assertion (major 8
    # -> False) encoded the 890P exclusion defect as expected behavior;
    # removed and rewritten in v7.
    assert mega_supported_shape(**_shape_kwargs(device_sm=89)) is True
    assert mega_supported_shape(**_shape_kwargs(device_sm=90)) is True
    assert mega_supported_shape(**_shape_kwargs(device_sm=88)) is False
    assert mega_supported_shape(**_shape_kwargs(device_sm=80)) is False


def test_shape_gate_capability_89_semantics(monkeypatch):
    """Regression guard: 890P reports capability (8, 9), i.e. device_sm 89.

    The gate must admit it (device_sm >= 89, same source as the stock
    flashmla_sparse_q8 gate). A capability-major test (major >= 9) would
    silently exclude 890P and make every serving ON arm fall back.
    """
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    capability = (8, 9)
    device_sm = capability[0] * 10 + capability[1]
    assert device_sm == 89
    assert mega_supported_shape(**_shape_kwargs(device_sm=device_sm)) is True
    assert (
        mega_supported_shape(
            **_shape_kwargs(head_dim=512, qk_rope_head_dim=0, device_sm=device_sm)
        )
        is True
    )


def test_shape_gate_kv_dtype(monkeypatch):
    """Only fp8_e4m3 KV cache hits mega; bf16/auto fall back even with switch on.

    Guards the silent-misread gap: a bf16 KV pool read as tiled FP8 rows by the
    fused decode would compute wrong results. The gate must return False for any
    non-fp8 dtype so the stock path runs (no error).
    """
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    # fp8 hits (D576 and Flash D512 NoPE)
    assert mega_supported_shape(**_shape_kwargs()) is True
    assert (
        mega_supported_shape(**_shape_kwargs(head_dim=512, qk_rope_head_dim=0)) is True
    )
    # bf16 / fp16 / fp32 KV -> fall back even though the switch is on
    assert mega_supported_shape(**_shape_kwargs(kv_cache_dtype=torch.bfloat16)) is False
    assert mega_supported_shape(**_shape_kwargs(kv_cache_dtype=torch.float16)) is False
    assert mega_supported_shape(**_shape_kwargs(kv_cache_dtype=torch.float32)) is False
    # bf16 Flash NoPE also falls back
    assert (
        mega_supported_shape(
            **_shape_kwargs(
                head_dim=512, qk_rope_head_dim=0, kv_cache_dtype=torch.bfloat16
            )
        )
        is False
    )


# --------------------------------------------------------------------------
# Device-stage numerical comparison (SAIL SM89 + PR#115 flash_mla wheel)
# --------------------------------------------------------------------------
def _device_available() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        import flash_mla  # noqa: F401
        from flash_mla import fused_norm_rope_attn_rope_cast  # noqa: F401
    except Exception:
        return False
    return True


device_only = pytest.mark.skipif(
    not _device_available(),
    reason="needs SAIL SM89 + flash_mla wheel built from FlashMLA PR#115 main",
)


def _reference_sparse_attn(q, kv, indices, sm_scale, d_v=512):
    """Plain torch sparse attention over the first d_v KV channels (V3.2 V).

    q: [T,H,D] bf16 (already roped), kv: [N,1,D] bf16, indices: [T,topk] int.
    Returns [T,H,d_v] float32. Used as the non-fused numerical reference.
    """
    q = q.float()
    kv = kv.float().squeeze(1)  # [N,D]
    t, h, d = q.shape
    out = torch.zeros(t, h, d_v, dtype=torch.float32, device=q.device)
    for i in range(t):
        idx = indices[i]
        valid = idx[(idx >= 0) & (idx < kv.shape[0])]
        if valid.numel() == 0:
            continue
        gathered = kv[valid.long()]  # [n,D]
        scores = (q[i] @ gathered.t()) * sm_scale  # [H,n]
        probs = torch.softmax(scores, dim=-1)
        out[i] = probs @ gathered[:, :d_v]
    return out


def _rope_non_neox(x, positions, cos_sin_cache):
    """Apply interleaved (non-neox) RoPE to the last 64 channels of x.

    Matches FlashMLA PR#115 tests/.../test-fused-norm-rope-attn-rope-cast.py
    _rope_inplace (conjugate=False): cos/sin are the two halves of the cache row
    ([cos(32) | sin(32)]), broadcast over the head dim (unsqueeze at ndim-2), and
    the rotation pairs INTERLEAVED channels (0::2 with 1::2), not neox halves.
    x: [T, H, D] (3D) -> head broadcast dim = 1.

    Both rotated components are computed from the ORIGINAL values before any
    write-back (official semantics). x0/x1 are views: assigning the even half
    first and then reading x0 for the odd half would alias the updated values
    and corrupt the rotation (the v3-v5 defect behind the D576 656 residual).
    """
    rope_dim = 64
    cs = cos_sin_cache[positions.long()]  # [T, 64]
    unsqueeze_dim = x.ndim - 2  # head dim for [T, H, D]
    cos = cs[:, : rope_dim // 2].unsqueeze(unsqueeze_dim)  # [T, 1, 32]
    sin = cs[:, rope_dim // 2 :].unsqueeze(unsqueeze_dim)  # [T, 1, 32]
    out = x.clone().float()
    pe = out[..., -rope_dim:]
    x0 = pe[..., 0::2]
    x1 = pe[..., 1::2]
    new_x0 = x0 * cos - x1 * sin
    new_x1 = x0 * sin + x1 * cos
    pe[..., 0::2] = new_x0
    pe[..., 1::2] = new_x1
    return out.to(x.dtype)


def _official_cos_sin_cache(max_positions: int, device) -> torch.Tensor:
    """Real unit-norm cos/sin table, official build_cos_sin_cache equivalent.

    Mirrors FlashMLA PR#115 tests/.../test-fused-norm-rope-attn-rope-cast.py
    build_cos_sin_cache (:154-167): base 100000, inv_freq = base^(-j/32) for
    j = arange(0,64,2)/2, rows = outer(positions, inv_freq), [cos(32) | sin(32)]
    halves. Every (cos,sin) pair satisfies cos^2+sin^2=1, as in production.
    """
    inv_freq = 1.0 / (
        100000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64)
    )
    freqs = torch.outer(
        torch.arange(max_positions, dtype=torch.float32, device=device), inv_freq
    )
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


@pytest.mark.parametrize("table", ["randn", "real", "identity"])
def test_rope_helper_matches_pairwise_reference(table):
    """CPU regression guard for the view-aliasing defect fixed in v6.

    The helper must equal an independent per-pair rotation (originals cloned
    before any write-back) elementwise, for randn / real / identity tables.
    """
    torch.manual_seed(7)
    t, h, d = 4, 8, 576
    x = torch.randn(t, h, d, dtype=torch.bfloat16)
    positions = torch.arange(t, dtype=torch.int32)
    n = t + 8
    if table == "randn":
        cs = torch.randn(n, 64, dtype=torch.float32)
    elif table == "real":
        cs = _official_cos_sin_cache(n, torch.device("cpu"))
    else:
        cs = identity_cos_sin_cache(n, 64)
    got = _rope_non_neox(x, positions, cs)
    ref = x.clone().float()
    cs_rows = cs[positions.long()]
    for i in range(t):
        pe = ref[i, :, -64:]
        orig = pe.clone()
        for j in range(32):
            c = cs_rows[i, j]
            s = cs_rows[i, 32 + j]
            e = orig[:, 2 * j]
            o = orig[:, 2 * j + 1]
            pe[:, 2 * j] = e * c - o * s
            pe[:, 2 * j + 1] = e * s + o * c
    assert torch.equal(got, ref.to(torch.bfloat16)), (
        f"rope helper mismatch vs pairwise reference ({table})"
    )


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
def test_device_d576_prefill_fused_vs_reference(num_heads):
    """GLM5.3 D576 fused prefill (RAW q_pe) == reference over roped q."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_prefill,
    )

    torch.manual_seed(2)
    dev = torch.device("cuda")
    t, s_kv, d_qk, d_v, topk = 4, 256, 576, 512, 2048
    topk = min(topk, s_kv)
    q_nope = torch.randn(t, num_heads, 512, device=dev, dtype=torch.bfloat16)
    q_pe_raw = torch.randn(t, num_heads, 64, device=dev, dtype=torch.bfloat16)
    q_raw = torch.cat([q_nope, q_pe_raw], dim=-1)
    kv = torch.randn(s_kv, 1, d_qk, device=dev, dtype=torch.bfloat16)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = torch.randn(t + 8, 64, device=dev, dtype=torch.float32)
    cos_sin[:, :32] = cos_sin[:, :32].cos()
    cos_sin[:, 32:] = cos_sin[:, 32:].sin()
    indices = _unique_indices(t, topk, s_kv, dev)
    kv = _mask_unused_rows_nan(kv, indices)
    sm_scale = d_qk**-0.5

    out_fp8, out_sf, _, _ = flash_mla_mega_prefill(
        pack_mega_query(q_raw), kv, indices.unsqueeze(1), positions, cos_sin, sm_scale
    )
    got = bridge_mega_output(out_fp8, out_sf, num_heads, d_v).float()

    q_roped = _rope_non_neox(q_raw, positions, cos_sin)
    ref = _reference_sparse_attn(q_roped, kv, indices, sm_scale, d_v)
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    assert cos > 0.98, f"D576 fused prefill vs reference cosine {cos}"


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
def test_device_d512_nope_decode_fused_vs_reference(num_heads):
    """Flash D512 NoPE fused decode (identity rope, V4.1 cache) == reference.

    Mandatory item (2): NoPE identity-rope bridge numerical equality.
    Mandatory item (3): per-32 e8m0 scale precision parity (V4.1 cache).
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(3)
    dev = torch.device("cuda")
    t, page, d_qk, d_v, topk = 4, 64, 512, 512, 2048
    num_blocks = 8
    s_kv = num_blocks * page
    topk = min(topk, s_kv)
    q = torch.randn(t, num_heads, d_qk, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, d_qk, device=dev, dtype=torch.bfloat16)
    indices = _unique_indices(t, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    # V4.1 528-byte cache rows
    rows = quantize_k_cache_v41_nope(latent).view(s_kv, 528)
    k_cache = rows.view(torch.float8_e4m3fn).view(num_blocks, page, 1, 528)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    identity = identity_cos_sin_cache(t + 8, 64, device=dev)
    sm_scale = d_qk**-0.5

    out_fp8, out_sf, _ = flash_mla_mega_decode(
        pack_mega_query(q), k_cache, indices, positions, identity, sm_scale
    )
    got = bridge_mega_output(out_fp8, out_sf, num_heads, d_v).float()

    # reference: dequant the V4.1 cache back to bf16 latent, identity rope = no-op
    data = rows[:, :512].view(torch.float8_e4m3fn).float()
    scale = rows[:, 512:].view(torch.float8_e8m0fnu).float()
    kv_deq = (data.view(s_kv, 16, 32) * scale.unsqueeze(-1)).view(s_kv, 512)
    ref = _reference_sparse_attn(
        q, kv_deq.unsqueeze(1).to(torch.bfloat16), indices, sm_scale, d_v
    )
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    assert cos > 0.97, f"D512 NoPE fused decode vs reference cosine {cos}"


@device_only
def test_device_d576_decode_topk2048_single_main():
    """Mandatory item (1): topk=2048 single-main no-extra D576 decode runs.

    Functional smoke at the Flash/GLM topk width that PR#115 benchmarks do not
    cover (general splitkv fallback). Perf A/B vs non-fused is run separately at
    the device stage and recorded in the delivery verification checklist.
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(4)
    dev = torch.device("cuda")
    num_heads, page, topk = 64, 64, 2048
    num_blocks = 64
    s_kv = num_blocks * page
    t = 4
    q = torch.randn(t, num_heads, 576, device=dev, dtype=torch.bfloat16)
    # 656-byte V3.2 cache: 512 fp8 + 4 fp32 scales + 64 bf16 rope
    k_cache = torch.zeros(
        num_blocks, page, 1, 656, device=dev, dtype=torch.float8_e4m3fn
    )
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = torch.zeros(s_kv + 8, 64, device=dev, dtype=torch.float32)
    cos_sin[:, :32] = 1.0
    indices = torch.randint(0, s_kv, (t, topk), device=dev, dtype=torch.int32)
    out_fp8, out_sf, lse = flash_mla_mega_decode(
        pack_mega_query(q), k_cache, indices, positions, cos_sin, 576**-0.5
    )
    assert out_fp8.shape == (t, num_heads // 8, 8 * 512)
    assert torch.isfinite(out_fp8.float()).all()
    assert torch.isfinite(lse).all()


def _build_v32_656_cache(latent: torch.Tensor) -> torch.Tensor:
    """Build the 656-byte V3.2 FP8 decode cache from a [N,576] bf16 latent.

    Layout: [512 FP8 nope | 4 FP32 ue8m0 scales (per-128) | 64 bf16 rope].
    Mirrors FlashMLA tests/quant.py V32_FP8Sparse. Returns [N,656] fp8-viewed.
    """
    n = latent.shape[0]
    nope = latent[:, :512].float().view(n, 4, 128)
    rope = latent[:, 512:]
    amax = nope.abs().amax(dim=-1)
    scale_inv = torch.pow(2, torch.clamp_min(amax / 448.0, 1e-4).log2().ceil())
    qnope = (nope / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn).view(n, 512)
    row = torch.empty(n, 656, dtype=torch.float8_e4m3fn, device=latent.device)
    row[:, :512] = qnope
    row[:, 512:528].view(torch.float32)[:] = scale_inv
    row[:, 528:].view(torch.bfloat16)[:] = rope
    return row


# D576 656 residual diagnostic matrix.
# (variant, topk, s_kv, page, table, nan_mask, k_roped, hard_gate)
# v6: the residual root cause was the reference helper's view-aliasing defect
# (fixed above), NOT a kernel shape/normalization issue. Hard-gate arms now use
# the official real unit-norm cos/sin table (production convention); randn is
# kept as one non-gated stress arm (out-of-convention input, expected to pass
# after the helper fix). prod_conv* arms prove the production write-pool
# convention (real table + ROPED k_pe in cache, reference uses it as-is).
_D576_656_MATRIX = [
    ("current", 128, 256, 64, "real", True, False, True),
    ("fact_skv_eq_topk", 128, 128, 64, "real", True, False, False),
    ("fact_page128", 128, 256, 128, "real", True, False, False),
    ("topk256", 256, 256, 64, "real", True, False, False),
    ("official_swa", 128, 128, 128, "real", True, False, True),
    ("official_base", 640, 1024, 128, "real", True, False, True),
    ("production", 2048, 4096, 64, "real", True, False, True),
    ("identity_table", 128, 256, 64, "identity", True, False, False),
    ("no_nan_mask", 128, 256, 64, "real", False, False, False),
    ("randn_stress", 128, 256, 64, "randn", True, False, False),
    ("prod_conv", 128, 256, 64, "real", True, True, False),
    ("prod_conv_production", 2048, 4096, 64, "real", True, True, True),
]


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
@pytest.mark.parametrize(
    "variant,topk,s_kv,page,table,nan_mask,k_roped,hard_gate", _D576_656_MATRIX
)
def test_device_d576_decode_fused_vs_reference(
    num_heads, variant, topk, s_kv, page, table, nan_mask, k_roped, hard_gate
):
    """D576 decode (656-byte V3.2) numerical matrix, post root-cause fix.

    The v4/v5 residual (cos ~0.92-0.94 on randn-table arms) was traced to the
    reference helper's view-aliasing defect (sequential write-back corrupted
    the odd-channel rotation), NOT to any kernel behavior: all kernel rope
    paths are plain rotations computed before write-back, with no unit-norm
    assumption. The helper is fixed (official compute-then-write semantics).
    Hard-gate arms use the official real unit-norm cos/sin table (production
    convention); randn_stress keeps the out-of-convention random table as a
    non-gated regression probe — after the helper fix it is expected to pass
    at ~0.9996 like every other arm. Every arm prints total cosine + per-head
    min/max + measured sm_count (dispatch depends on it; record it so an
    environment dispatch difference is not misread as a shape defect).
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(5)
    dev = torch.device("cuda")
    t = 4
    num_blocks = s_kv // page
    sm_count = getattr(
        torch.cuda.get_device_properties(dev), "multi_processor_count", -1
    )
    q_raw = torch.randn(t, num_heads, 576, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    if table == "randn":
        cos_sin = torch.randn(s_kv + 8, 64, device=dev, dtype=torch.float32)
    elif table == "identity":
        cos_sin = identity_cos_sin_cache(s_kv + 8, 64, device=dev)
    else:  # real unit-norm rope table, official build_cos_sin_cache equivalent
        cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    if k_roped:
        # production write-pool convention: cache stores ROPED k_pe; the kernel
        # uses cache k_pe as-is, so the reference must use it roped too.
        k_pos = torch.arange(s_kv, device=dev, dtype=torch.int32)
        roped_pe = _rope_non_neox(latent[:, 512:].unsqueeze(1), k_pos, cos_sin)
        latent = torch.cat([latent[:, :512], roped_pe.squeeze(1)], dim=-1)
    indices = _unique_indices(t, topk, s_kv, dev)
    if nan_mask:
        latent = _mask_unused_rows_nan(latent, indices)
    rows = _build_v32_656_cache(latent)
    k_cache = rows.view(num_blocks, page, 1, 656)
    sm_scale = 576**-0.5

    out_fp8, out_sf, _ = flash_mla_mega_decode(
        pack_mega_query(q_raw), k_cache, indices, positions, cos_sin, sm_scale
    )
    got = bridge_mega_output(out_fp8, out_sf, num_heads, 512).float()

    # reference: rope q (interleaved), K = [dequant nope | bf16 rope], V = nope
    q_roped = _rope_non_neox(q_raw, positions, cos_sin)
    nope_deq = (
        rows[:, :512].view(torch.float8_e4m3fn).float().view(s_kv, 4, 128)
        * rows[:, 512:528].view(torch.float32).unsqueeze(-1)
    ).view(s_kv, 512)
    rope = rows[:, 528:].view(torch.bfloat16).float()
    kv = torch.cat([nope_deq, rope], dim=-1).to(torch.bfloat16)
    ref = _reference_sparse_attn(q_roped, kv.unsqueeze(1), indices, sm_scale, 512)
    per_head = torch.nn.functional.cosine_similarity(
        got.reshape(t, num_heads, 512), ref.reshape(t, num_heads, 512), dim=-1
    ).mean(dim=0)
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    print(
        f"[D576-656-matrix] variant={variant} heads={num_heads} topk={topk} "
        f"s_kv={s_kv} page={page} table={table} nan_mask={nan_mask} "
        f"k_roped={k_roped} sm_count={sm_count} cosine={cos.item():.4f} "
        f"per_head_min={per_head.min().item():.4f} "
        f"per_head_max={per_head.max().item():.4f} hard_gate={hard_gate}"
    )
    if hard_gate:
        assert cos > 0.97, (
            f"D576 decode (656) variant={variant} heads={num_heads} cosine {cos}"
        )


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
@pytest.mark.parametrize(
    "topk,s_kv", [(128, 128), (128, 512), (512, 512), (2048, 4096)]
)
def test_device_d512_nope_decode_topk_isolation(num_heads, topk, s_kv):
    """B-class root-cause isolation: does the D512 528 V4.1 NoPE decode gap depend
    on topk width?

    PR#115 benchmarks the V4.1 528 main-only decode at SWA shape (topk=128,
    s_kv=128) and with extra KV (topk128+extra512); the large main-only topk
    general splitkv path is NOT in its matrix. This sweeps topk/s_kv at page 64
    and dumps per-head cosine so the device run shows whether the mismatch is
    topk-dependent (kernel general path) or uniform (bridge/ref). The (2048,
    4096) case is the GLM production index_topk shape and decides whether the
    feature is usable in production. Diagnostic only — the V2/V3 hard gate
    remains the topk2048 case.
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(6)
    dev = torch.device("cuda")
    t, page = 4, 64
    num_blocks = (s_kv + page - 1) // page
    q = torch.randn(t, num_heads, 512, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, 512, device=dev, dtype=torch.bfloat16)
    indices = _unique_indices(t, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    rows = quantize_k_cache_v41_nope(latent).view(s_kv, 528)
    k_cache = rows.view(torch.float8_e4m3fn).view(num_blocks, page, 1, 528)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    identity = identity_cos_sin_cache(t + 8, 64, device=dev)
    sm_scale = 512**-0.5

    out_fp8, out_sf, _ = flash_mla_mega_decode(
        pack_mega_query(q), k_cache, indices, positions, identity, sm_scale
    )
    got = bridge_mega_output(out_fp8, out_sf, num_heads, 512).float()
    data = rows[:, :512].view(torch.float8_e4m3fn).float()
    scale = rows[:, 512:].view(torch.float8_e8m0fnu).float()
    kv_deq = (data.view(s_kv, 16, 32) * scale.unsqueeze(-1)).view(s_kv, 512)
    ref = _reference_sparse_attn(
        q, kv_deq.unsqueeze(1).to(torch.bfloat16), indices, sm_scale, 512
    )
    per_head = torch.nn.functional.cosine_similarity(
        got.reshape(t, num_heads, 512), ref.reshape(t, num_heads, 512), dim=-1
    ).mean(dim=0)
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    print(
        f"[D512-isolation] heads={num_heads} topk={topk} s_kv={s_kv} "
        f"cosine={cos.item():.4f} per_head_min={per_head.min().item():.4f} "
        f"per_head_max={per_head.max().item():.4f}"
    )
    # SWA-shaped (128/128) is PR#115-covered and must pass; larger topk is the
    # diagnostic variable (reported, not hard-gated here).
    if topk == 128 and s_kv == 128:
        assert cos > 0.97, f"SWA-shaped D512 NoPE decode cosine {cos}"


# --------------------------------------------------------------------------
# v9 root-cause regression: rope_k_pe_only must keep q_pe RAW under the model's
# IN-PLACE CUDA RoPE. The original helper aliased raw_q_pe = q_pe, so
# forward_cuda's in-place rope silently roped the "raw" snapshot too and the
# fused kernel roped it again (double RoPE -> serving garble, UT green because
# the UT calls the kernel directly with synthetic raw q, never via the helper).
# --------------------------------------------------------------------------
def test_rope_k_pe_only_keeps_q_raw_under_inplace_rotary():
    """CPU: an in-place rotary (mimicking forward_cuda) must NOT corrupt the
    returned raw q_pe. Fails on the v1 alias, passes after the clone() fix."""
    from sglang.srt.layers.attention.glm_dsa_mega import rope_k_pe_only

    torch.manual_seed(0)
    t, h, d = 3, 8, 64
    q_pe = torch.randn(t, h, d, dtype=torch.bfloat16)
    k_pe = torch.randn(t, 1, d, dtype=torch.bfloat16)
    q_pristine = q_pe.clone()
    k_pristine = k_pe.clone()
    cos = torch.randn(t, 1, d // 2)
    sin = torch.randn(t, 1, d // 2)

    def inplace_rotary(positions, q, k):
        # forward_cuda semantics: q is viewed [T, -1, head_size] and both q and
        # k are roped IN PLACE (interleaved pairs).
        q = q.view(q.shape[0], -1, d)
        for x in (q, k):
            x0 = x[..., 0::2].clone().float()
            x1 = x[..., 1::2].clone().float()
            x[..., 0::2] = (x0 * cos - x1 * sin).to(x.dtype)
            x[..., 1::2] = (x0 * sin + x1 * cos).to(x.dtype)
        return q, k

    inplace_rotary.head_size = d
    inplace_rotary.use_fallback_kernel = False

    raw_q, roped_k = rope_k_pe_only(inplace_rotary, torch.arange(t), q_pe, k_pe)
    assert torch.equal(raw_q, q_pristine), (
        "rope_k_pe_only returned a roped q_pe (in-place aliasing -> double RoPE)"
    )
    assert not torch.equal(roped_k, k_pristine), "k_pe must be roped for the cache"


def _glm53_real_cos_sin_cache(max_positions: int, device) -> torch.Tensor:
    """GLM5.3 production rope table: base 8000000, interleaved [cos|sin] halves."""
    inv_freq = 1.0 / (
        8000000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32, device=device) / 64)
    )
    freqs = torch.outer(
        torch.arange(max_positions, dtype=torch.float32, device=device), inv_freq
    )
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
def test_device_mega_decode_framework_qprep_single_rope(num_heads):
    """Device end-to-end: q prepared via the framework rope_k_pe_only (in-place
    rotary, real GLM5.3 base-8000000 table) fed to the fused decode must equal a
    single-rope reference (cosine>0.999). Covers the two UT blind spots exposed
    by serving garble: 8 real heads padded to 64 (n_wv_group=8) and real decode
    positions (500/30000, not 0..T). Double RoPE (v1 alias) breaks this."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )
    from sglang.srt.layers.attention.glm_dsa_mega import rope_k_pe_only

    torch.manual_seed(8)
    dev = torch.device("cuda")
    t, page, topk, s_kv = 4, 64, 128, 4096
    padded = 64  # serving tp8 pads 8 real heads to 64 (_flashmla_kv_padded_heads)
    num_blocks = s_kv // page
    max_pos = 131072
    cos_sin = _glm53_real_cos_sin_cache(max_pos, dev)
    positions = torch.tensor([500, 30000, 1234, 60000], device=dev, dtype=torch.int32)

    def inplace_rotary(pos, q, k):
        cs = cos_sin[pos.long()]
        cos = cs[:, :32].unsqueeze(1)
        sin = cs[:, 32:].unsqueeze(1)
        q = q.view(q.shape[0], -1, 64)  # forward_cuda view semantics
        for x in (q, k):
            x0 = x[..., 0::2].clone().float()
            x1 = x[..., 1::2].clone().float()
            x[..., 0::2] = (x0 * cos - x1 * sin).to(x.dtype)
            x[..., 1::2] = (x0 * sin + x1 * cos).to(x.dtype)
        return q, k

    inplace_rotary.head_size = 64
    inplace_rotary.use_fallback_kernel = False

    # KV cache: rope k_pe in place at the historical positions (cache write).
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    k_pos = torch.arange(s_kv, device=dev, dtype=torch.int32)
    k_pe_hist = latent[:, 512:].unsqueeze(1)
    inplace_rotary(k_pos, k_pe_hist, k_pe_hist)
    latent = torch.cat([latent[:, :512], k_pe_hist.squeeze(1)], dim=-1)
    indices = _unique_indices(t, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    k_cache = _build_v32_656_cache(latent).view(num_blocks, page, 1, 656)

    # framework q prep: rope_k_pe_only must return RAW q_pe despite in-place rope
    q_nope = torch.randn(t, num_heads, 512, device=dev, dtype=torch.bfloat16)
    q_pe_raw = torch.randn(t, num_heads, 64, device=dev, dtype=torch.bfloat16)
    q_pristine = q_pe_raw.clone()
    k_pe_dummy = torch.randn(t, 1, 64, device=dev, dtype=torch.bfloat16)
    raw_q, _ = rope_k_pe_only(inplace_rotary, positions, q_pe_raw, k_pe_dummy)
    assert torch.equal(raw_q, q_pristine), "framework helper roped q_pe (double RoPE)"

    # pad real heads to 64 (serving shape), pack, fused decode (kernel ropes q once)
    q_full = q_nope.new_zeros(t, padded, 576)
    q_full[:, :num_heads, :512] = q_nope
    q_full[:, :num_heads, 512:] = raw_q
    sm_scale = 576**-0.5
    out_fp8, out_sf, _ = flash_mla_mega_decode(
        pack_mega_query(q_full), k_cache, indices, positions, cos_sin, sm_scale
    )
    got = bridge_mega_output(out_fp8, out_sf, padded)[:, :num_heads, :].float()

    # reference: rope q ONCE explicitly, attend dequantized roped KV
    q_ref = torch.cat([q_nope, q_pristine], dim=-1)
    q_ref = _rope_non_neox(q_ref, positions, cos_sin)
    rows = _build_v32_656_cache(latent)
    data = rows[:, :512].view(torch.float8_e4m3fn).float()
    scale = rows[:, 512:528].view(torch.float32)
    kv_nope = (data.view(s_kv, 4, 128) * scale.unsqueeze(-1)).view(s_kv, 512)
    kv_deq = torch.cat([kv_nope, latent[:, 512:].float()], dim=-1).to(torch.bfloat16)
    ref = _reference_sparse_attn(q_ref, kv_deq.unsqueeze(1), indices, sm_scale, 512)
    cos = torch.nn.functional.cosine_similarity(
        got.reshape(t, num_heads, 512).flatten(), ref.flatten(), dim=0
    )
    print(f"[mega-framework-qprep] heads={num_heads} cosine={cos.item():.6f}")
    assert cos > 0.999, f"framework q-prep single-rope parity cosine {cos}"


# --------------------------------------------------------------------------
# v9 live-row hardening: the fused mega decode must apply the stock live-row plan
# (q/indices AND positions) so DP / decode-graph batch padding (q rows > metadata
# rows) does not misalign real rows. Structural gap independent of the double-RoPE
# root cause; hardened together in v9.
# --------------------------------------------------------------------------
def test_apply_positions_row_plan_matches_q_plan():
    """CPU: positions reordering mirrors q/indices for both pad directions."""
    from sglang.srt.layers.attention.dsa_backend import (
        _apply_positions_row_plan,
        _apply_q_row_plan,
        _RowPlan,
    )

    h, d, topk = 8, 576, 128
    # q_pad_rows: q rows > metadata rows (DP / graph batch padding).
    q_rows, meta_rows = 6, 4
    plan = _RowPlan(meta_rows, q_rows - meta_rows, 0)
    q = torch.arange(q_rows * h * d, dtype=torch.float32).reshape(q_rows, h, d)
    indices = torch.arange(meta_rows * topk, dtype=torch.int32).reshape(meta_rows, topk)
    positions = torch.arange(q_rows, dtype=torch.int32) + 100
    q_a, idx_a = _apply_q_row_plan(plan, q, indices)
    pos_a = _apply_positions_row_plan(plan, positions)
    assert q_a.shape[0] == idx_a.shape[0] == pos_a.shape[0] == meta_rows
    assert torch.equal(pos_a, positions[:meta_rows])
    assert torch.equal(q_a, q[:meta_rows])

    # meta_pad_rows: metadata rows > q rows (zero-length CP / DP padded rows).
    q_rows, meta_rows = 4, 6
    plan = _RowPlan(q_rows, 0, meta_rows - q_rows)
    q = torch.arange(q_rows * h * d, dtype=torch.float32).reshape(q_rows, h, d)
    indices = torch.arange(meta_rows * topk, dtype=torch.int32).reshape(meta_rows, topk)
    positions = torch.arange(q_rows, dtype=torch.int32) + 100
    q_a, idx_a = _apply_q_row_plan(plan, q, indices)
    pos_a = _apply_positions_row_plan(plan, positions)
    assert q_a.shape[0] == idx_a.shape[0] == pos_a.shape[0] == meta_rows
    assert torch.equal(pos_a[:q_rows], positions)
    assert torch.all(pos_a[q_rows:] == 0)


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
def test_device_mega_decode_live_row_pad_parity(num_heads):
    """Device: padded q rows (q>meta) aligned via the live-row plan + positions
    reordering must reproduce the unpadded fused decode on the live rows."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )
    from sglang.srt.layers.attention.dsa_backend import (
        _apply_positions_row_plan,
        _apply_q_row_plan,
        _restore_live_rows,
        _RowPlan,
    )

    torch.manual_seed(7)
    dev = torch.device("cuda")
    live, q_pad, page, topk, s_kv = 4, 3, 64, 128, 256
    q_rows = live + q_pad
    num_blocks = s_kv // page
    q_raw = torch.randn(live, num_heads, 576, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    k_pos = torch.arange(s_kv, device=dev, dtype=torch.int32)
    roped_pe = _rope_non_neox(latent[:, 512:].unsqueeze(1), k_pos, cos_sin)
    latent = torch.cat([latent[:, :512], roped_pe.squeeze(1)], dim=-1)
    indices = _unique_indices(live, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    k_cache = _build_v32_656_cache(latent).view(num_blocks, page, 1, 656)
    positions = torch.arange(live, device=dev, dtype=torch.int32) + 137
    sm_scale = 576**-0.5

    def _decode(q, idx, pos):
        out_fp8, out_sf, _ = flash_mla_mega_decode(
            pack_mega_query(q), k_cache, idx, pos, cos_sin, sm_scale
        )
        return bridge_mega_output(out_fp8, out_sf, num_heads)

    ref = _decode(q_raw, indices, positions)

    q_pad_t = torch.cat([q_raw, q_raw.new_zeros(q_pad, num_heads, 576)], dim=0)
    pos_pad_t = torch.cat([positions, positions.new_zeros(q_pad)], dim=0)
    plan = _RowPlan(live, q_pad, 0)
    q_a, idx_a = _apply_q_row_plan(plan, q_pad_t, indices)
    pos_a = _apply_positions_row_plan(plan, pos_pad_t)
    got = _restore_live_rows(_decode(q_a, idx_a, pos_a), plan)
    assert got.shape[0] == q_rows
    assert torch.all(got[live:] == 0)
    cos = torch.nn.functional.cosine_similarity(
        got[:live].float().flatten(), ref.float().flatten(), dim=0
    )
    print(f"[mega-live-row-pad] heads={num_heads} cosine={cos.item():.6f}")
    assert cos > 0.999, f"live-row pad parity cosine {cos}"


# --------------------------------------------------------------------------
# Rewire: top-level replacement impl gate + per-batch prefill domain gate +
# model-side RAW-q single-point sync (CPU-runnable).
# --------------------------------------------------------------------------
def test_impl_gate_non_q8_only():
    """Mega is the fused option of the NON-Q8 (bf16) family only.

    The PR#115 kernel computes in bf16; replacing the q8 impl (native E4M3
    compute) would downgrade compute precision, so q8 configs keep the stock
    path entirely (prefill AND decode) via the single _glm_mega_active flag.
    Decode stays flashmla_kv and the tiled fp8 store is required; anything
    else keeps the stock path.
    """
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=True,
        )
        is True
    )
    # q8 prefill is rejected: bf16 mega must not replace native-fp8 compute.
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=True,
        )
        is False
    )
    for prefill in (
        "fa3",
        "flashmla",
        "triton",
        "tilelang",
        "flashinfer_sparse_mla",
        "triton_sparse_mla",
        "flashmla_kv",
        "flashmla_auto",
    ):
        assert (
            mega_supported_impls(
                prefill_impl=prefill,
                decode_impl="flashmla_kv",
                kv_cache_store_fp8=True,
            )
            is False
        )
    # q8 decode is rejected at launch by the stock validator; gate agrees.
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_sparse_q8",
            kv_cache_store_fp8=True,
        )
        is False
    )
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse",
            decode_impl="fa3",
            kv_cache_store_fp8=True,
        )
        is False
    )
    # Non-tiled / bf16 store keeps stock (fused decode reads tiled FP8 rows).
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=False,
        )
        is False
    )


class _DomainBatch:
    """Minimal forward_batch stand-in: the domain predicate reads only
    forward_mode and seq_lens_cpu."""

    def __init__(self, mode, seq_lens):
        self.forward_mode = mode
        self.seq_lens_cpu = (
            None if seq_lens is None else torch.tensor(seq_lens, dtype=torch.int32)
        )


def test_prefill_domain_short_q_long_kv():
    """DSV4.1 domain thresholds, GLM-ized (kpool=1 -> gather=sum(seq_lens)).

    Thresholds are design choices (tuned-domain), not operator hard limits.
    Head count is NOT checked here (the envelope admits H8/H64; H8 prefill
    tuning domain is pending operator-side review).
    """
    from sglang.srt.model_executor.forward_mode import ForwardMode

    # In-domain: 512 new tokens over 100k history (100000 >= 192*512=98304).
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [100000]), num_q_tokens=512
        )
        is True
    )
    # MIXED uses the same predicate.
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.MIXED, [100000]), num_q_tokens=512)
        is True
    )
    # Whole-long-prefill stays stock: q rows above the cap.
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [16384]), num_q_tokens=16384
        )
        is False
    )
    # Gather below the per-q floor: 50000 < 192*512.
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.EXTEND, [50000]), num_q_tokens=512)
        is False
    )
    # Absolute gather floor at q=1.
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.EXTEND, [32768]), num_q_tokens=1)
        is True
    )
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.EXTEND, [32767]), num_q_tokens=1)
        is False
    )
    # q cap boundary: 1024 admitted with gather exactly 192*1024; 1025 not.
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [196608]), num_q_tokens=1024
        )
        is True
    )
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [196608]), num_q_tokens=1025
        )
        is False
    )
    # Multi-request gather sums over the batch.
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [60000, 60000]), num_q_tokens=512
        )
        is True
    )
    # Missing host seq_lens -> stock (no host sync guess).
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.EXTEND, None), num_q_tokens=512)
        is False
    )


def test_prefill_domain_mode_exclusions():
    """Only EXTEND/MIXED enter the domain (defensive narrowing of DSV4.1's
    is_extend_without_speculative): DLLM_EXTEND routes PAGED top-k (no ragged
    bf16 KV prep), DRAFT_EXTEND_V2 uses the decode impl, decode/idle never call
    the predicate in dispatch, verify/prebuilt stay stock."""
    from sglang.srt.model_executor.forward_mode import ForwardMode

    for mode in (
        ForwardMode.DECODE,
        ForwardMode.IDLE,
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DRAFT_EXTEND_V2,
        ForwardMode.DLLM_EXTEND,
        ForwardMode.PREBUILT,
    ):
        assert (
            mega_prefill_domain(_DomainBatch(mode, [100000]), num_q_tokens=512) is False
        ), mode


def test_glm_mega_q_raw_gate_syncs_with_domain(monkeypatch):
    """Model-side RAW-q gate = same single-point predicate as backend dispatch.

    Decode/idle -> RAW (always mega in envelope); EXTEND/MIXED -> RAW only
    in-domain (out-of-domain stock impl needs ROPED q); other modes -> stock.
    Exercised through the mixin with a stub backend/self (no model build).
    """
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    backend = SimpleNamespace(_glm_mega_active=True, use_mha=False)
    monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw

    # Decode/idle: always RAW inside the envelope.
    for mode in (ForwardMode.DECODE, ForwardMode.IDLE):
        assert gate(stub_self, _DomainBatch(mode, [100000]), 1) is True
    # In-domain extend: RAW; out-of-domain extend: ROPED (stock q8/sparse).
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [100000]), 512) is True
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [16384]), 16384) is False
    assert gate(stub_self, _DomainBatch(ForwardMode.MIXED, [100000]), 512) is True
    # Verify/draft/prebuilt: stock rope.
    for mode in (
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DRAFT_EXTEND_V2,
        ForwardMode.PREBUILT,
    ):
        assert gate(stub_self, _DomainBatch(mode, [100000]), 512) is False
    # MHA one-shot fallback (defensive; never fires on SAIL SM89) keeps stock.
    backend.use_mha = True
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [100000]), 512) is False
    backend.use_mha = False
    # Envelope off / switch off -> stock everywhere.
    backend._glm_mega_active = False
    assert gate(stub_self, _DomainBatch(ForwardMode.DECODE, [100000]), 1) is False
    backend._glm_mega_active = True
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "0")
    assert gate(stub_self, _DomainBatch(ForwardMode.DECODE, [100000]), 1) is False


def test_frame_log_env_default_off(monkeypatch):
    """Three-state frame markers are verification-only and default OFF so
    timed rounds stay clean (per-layer log I/O would pollute timing)."""
    from sglang.srt.environ import envs

    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_ATTN_FRAME_LOG", raising=False)
    assert envs.SGLANG_GLM_DSA_MEGA_ATTN_FRAME_LOG.get() is False
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN_FRAME_LOG", "1")
    assert envs.SGLANG_GLM_DSA_MEGA_ATTN_FRAME_LOG.get() is True


def test_force_domain_env_default_off(monkeypatch):
    """Debug-only forced prefill domain defaults OFF (production unchanged)."""
    from sglang.srt.environ import envs

    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", raising=False)
    assert envs.SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN.get() is False
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    assert envs.SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN.get() is True


def test_force_domain_bypasses_only_thresholds(monkeypatch):
    """Force ON admits large-q / short-gather whole prefill (both thresholds
    bypassed); mode and seq_lens_cpu guards still apply; default OFF unchanged.
    """
    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", raising=False)
    # Default OFF: whole long prefill stays out of domain (existing behavior).
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [16384]), num_q_tokens=16384
        )
        is False
    )
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    # Force ON: large q over short gather enters (q cap + gather floor bypassed).
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [16384]), num_q_tokens=16384
        )
        is True
    )
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [100000]), num_q_tokens=32768
        )
        is True
    )
    # Mode guard still applies under force (only EXTEND/MIXED).
    for mode in (
        ForwardMode.DECODE,
        ForwardMode.IDLE,
        ForwardMode.TARGET_VERIFY,
        ForwardMode.DRAFT_EXTEND_V2,
        ForwardMode.DLLM_EXTEND,
        ForwardMode.PREBUILT,
    ):
        assert (
            mega_prefill_domain(_DomainBatch(mode, [100000]), num_q_tokens=512) is False
        ), mode
    # Missing host seq_lens still stock under force (no host-sync guess).
    assert (
        mega_prefill_domain(_DomainBatch(ForwardMode.EXTEND, None), num_q_tokens=512)
        is False
    )


def test_force_domain_capture_guard_not_bypassed(monkeypatch):
    """Capture guard is never bypassed by force: a batch-specific branch must
    not be baked into a replayed graph."""
    import torch

    from sglang.srt.model_executor.forward_mode import ForwardMode

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [100000]), num_q_tokens=32768
        )
        is False
    )
    # Not capturing -> force admits the same batch.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [100000]), num_q_tokens=32768
        )
        is True
    )


def test_force_domain_envelope_not_bypassed(monkeypatch):
    """Force relaxes only the per-batch domain thresholds; the static envelope
    gate (mega_supported_impls) is independent and still rejects out-of-envelope
    impls / non-tiled KV / the q8 family regardless of the force env."""
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    # Family gate is NOT bypassed by force: q8 keeps stock even forced.
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse_q8",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=True,
        )
        is False
    )
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=True,
        )
        is True
    )
    assert (
        mega_supported_impls(
            prefill_impl="fa3",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=True,
        )
        is False
    )
    assert (
        mega_supported_impls(
            prefill_impl="flashmla_sparse",
            decode_impl="flashmla_kv",
            kv_cache_store_fp8=False,
        )
        is False
    )


def test_force_domain_model_raw_q_syncs(monkeypatch):
    """Single-point sync under force: the model-side RAW-q gate admits the same
    large-q extend the backend domain admits, so the rope contract never
    diverges between the two decision points."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    backend = SimpleNamespace(_glm_mega_active=True, use_mha=False)
    monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw
    # Large-q whole prefill: backend domain True (forced) => model RAW True.
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [16384]), 16384) is True
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [16384]), num_q_tokens=16384
        )
        is True
    )
    # Mode guard still syncs: verify stays stock on both sides under force.
    assert (
        gate(stub_self, _DomainBatch(ForwardMode.TARGET_VERIFY, [100000]), 512) is False
    )


# --------------------------------------------------------------------------
# Family gate: mega is the fused option of the NON-Q8 (bf16) family only.
# q8 configs keep the stock path entirely (prefill AND decode) through the
# single _glm_mega_active flag; the domain gate / force env never bypass it.
# --------------------------------------------------------------------------
def test_family_gate_q8_mega_fully_off_including_decode(monkeypatch):
    """q8 config: the impl gate clears _glm_mega_active, so the model-side
    RAW-q gate keeps ROPED q for decode AND extend, and the backend decode
    dispatch (a pure read of the same flag) keeps the stock flashmla_kv path.
    """
    import inspect
    from types import SimpleNamespace

    from sglang.srt.layers.attention import dsa_backend as db
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    # Init gate chain for the official q8 config (prefill=q8, decode=flashmla_kv,
    # tiled fp8 store): mega_supported_impls False -> _glm_mega_active False.
    active = mega_supported_impls(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="flashmla_kv",
        kv_cache_store_fp8=True,
    )
    assert active is False
    backend = SimpleNamespace(_glm_mega_active=active, use_mha=False)
    monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw
    # Decode: stock ROPED q (no mega) even though decode is "always mega"
    # inside the non-q8 family.
    assert gate(stub_self, _DomainBatch(ForwardMode.DECODE, [100000]), 1) is False
    # In-domain extend: also stock for q8.
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [100000]), 512) is False
    # Backend decode dispatch reads ONLY the same single flag (no separate
    # impl re-check), so flag False keeps the stock flashmla_kv decode.
    src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_flashmla_kv)
    assert "if self._glm_mega_active and not dcp_partial:" in src


def test_family_gate_non_q8_behavior_unchanged(monkeypatch):
    """Non-q8 config: gate True and every per-batch decision identical to the
    pre-family-gate rewire (decode always mega; extend in-domain mega /
    out-of-domain stock; default force OFF)."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", raising=False)
    active = mega_supported_impls(
        prefill_impl="flashmla_sparse",
        decode_impl="flashmla_kv",
        kv_cache_store_fp8=True,
    )
    assert active is True
    backend = SimpleNamespace(_glm_mega_active=active, use_mha=False)
    monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw
    # Decode always mega inside the family.
    assert gate(stub_self, _DomainBatch(ForwardMode.DECODE, [100000]), 1) is True
    # In-domain extend (512 new over 100k history) mega.
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [100000]), 512) is True
    # Whole long prefill out of domain -> stock (default force OFF).
    assert gate(stub_self, _DomainBatch(ForwardMode.EXTEND, [16384]), 16384) is False
    # Backend domain predicate agrees on the same batches (single predicate).
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [100000]), num_q_tokens=512
        )
        is True
    )
    assert (
        mega_prefill_domain(
            _DomainBatch(ForwardMode.EXTEND, [16384]), num_q_tokens=16384
        )
        is False
    )


def test_family_gate_single_flag_propagation(monkeypatch):
    """Both decision points read the SAME _glm_mega_active attribute: flipping
    the single flag flips the model-side RAW-q gate for decode and in-domain
    extend together, and both backend dispatch guards are pure flag reads (the
    family/impl check happens once at init, nowhere else)."""
    import inspect
    from types import SimpleNamespace

    from sglang.srt.layers.attention import dsa_backend as db
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", raising=False)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw
    batch_decode = _DomainBatch(ForwardMode.DECODE, [100000])
    batch_extend = _DomainBatch(ForwardMode.EXTEND, [100000])
    for flag in (False, True):
        backend = SimpleNamespace(_glm_mega_active=flag, use_mha=False)
        monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
        assert gate(stub_self, batch_decode, 1) is flag
        assert gate(stub_self, batch_extend, 512) is flag
    # Prefill dispatch guard: same flag + the narrowed non-q8 impl check.
    src = inspect.getsource(db.DeepseekSparseAttnBackend.forward_extend)
    assert "self._glm_mega_active" in src
    assert 'dsa_impl == "flashmla_sparse"' in src


def test_family_gate_force_does_not_bypass_family(monkeypatch):
    """Force env relaxes ONLY the per-batch domain thresholds, never the family
    gate: under force, a q8 config still has _glm_mega_active=False, so even a
    force-admitted batch keeps ROPED q (stock) on the model side — no rope
    contract divergence, no bf16-over-fp8 replacement."""
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla as fm,
    )

    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_ATTN", "1")
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_PREFILL_FORCE_DOMAIN", "1")
    # The domain predicate itself is forced True for the whole long prefill...
    batch = _DomainBatch(ForwardMode.EXTEND, [16384])
    assert mega_prefill_domain(batch, num_q_tokens=16384) is True
    # ...but the family gate still rejects q8, so init clears the flag...
    active = mega_supported_impls(
        prefill_impl="flashmla_sparse_q8",
        decode_impl="flashmla_kv",
        kv_cache_store_fp8=True,
    )
    assert active is False
    backend = SimpleNamespace(_glm_mega_active=active, use_mha=False)
    monkeypatch.setattr(fm, "get_attn_backend", lambda: backend)
    stub_self = SimpleNamespace(qk_rope_head_dim=64, rotary_emb=object())
    gate = fm.DeepseekMLAForwardMixin._glm_mega_q_raw
    # ...and the model side keeps ROPED q for the same force-admitted batch.
    assert gate(stub_self, batch, 16384) is False
    assert gate(stub_self, _DomainBatch(ForwardMode.DECODE, [100000]), 1) is False


# --------------------------------------------------------------------------
# Single-pass fused output bridge (triton dequant + un-permute): CPU mapping
# proof + device bit-exact / chunk-boundary / CUDA-graph capture proofs.
# --------------------------------------------------------------------------
def test_fused_bridge_mapping_bit_exact_cpu():
    """CPU proof of the mapping + arithmetic order the triton kernel implements.

    Emulates the kernel's WV offset formula (group*4096 + tile*256 +
    in_group*32 + lane) and its fp32 dequant -> scale mul -> bf16 round order
    in plain torch; must be bit-identical to bridge_mega_output, including the
    padded-heads trim (H=8 over G=8) and the no-scale (HAS_SF=False) variant.
    """
    torch.manual_seed(11)
    for T, H, G in [(3, 8, 1), (5, 64, 8), (4, 8, 8)]:
        out_fp8 = (torch.randn(T, G, 4096) * 3).to(torch.float8_e4m3fn)
        out_sf = torch.rand(T, G, 1, dtype=torch.float32) + 0.5
        h = torch.arange(H)
        d = torch.arange(512)
        offs = (
            (h[:, None] // 8) * 4096
            + (d[None, :] // 32) * 256
            + (h[:, None] % 8) * 32
            + (d[None, :] % 32)
        )
        gathered = (
            out_fp8.view(T, G * 4096)[:, offs.flatten()]
            .view(T, H, 512)
            .to(torch.float32)
        )
        sf_exp = out_sf.view(T, G)[:, h // 8].unsqueeze(-1)
        assert torch.equal(
            (gathered * sf_exp).to(torch.bfloat16),
            bridge_mega_output(out_fp8, out_sf, H),
        ), (T, H, G)
        assert torch.equal(
            gathered.to(torch.bfloat16),
            bridge_mega_output(out_fp8, None, H),
        ), (T, H, G)


def test_fused_bridge_requires_triton(monkeypatch):
    """Without triton the fused bridge raises a clear ImportError (loud, not a
    silent numeric fallback); the SAIL stack ships triton with the ppu backend."""
    monkeypatch.setattr(_gm, "_TRITON_AVAILABLE", False)
    with pytest.raises(ImportError):
        unpermute_mega_output_fused(
            torch.zeros(1, 1, 4096, dtype=torch.float8_e4m3fn), None, 8
        )


fused_bridge_device_only = pytest.mark.skipif(
    not (torch.cuda.is_available() and _gm._TRITON_AVAILABLE),
    reason="needs CUDA + triton (SAIL ppu backend) for the fused bridge kernel",
)


@fused_bridge_device_only
@pytest.mark.parametrize("tokens", [1, 512, 4096, 4097, 8192])
@pytest.mark.parametrize("num_heads,n_wv_group", [(8, 1), (64, 8), (8, 8)])
def test_device_fused_bridge_bit_exact_vs_reference(tokens, num_heads, n_wv_group):
    """Device: fused single-pass kernel output torch.equal to the multi-pass
    reference on representative shapes, the 4096 chunk boundary (4097), a
    small-chunk multi-launch run, and the no-scale specialization."""
    dev = torch.device("cuda")
    torch.manual_seed(3)
    out_fp8 = (torch.randn(tokens, n_wv_group, 4096, device=dev) * 3).to(
        torch.float8_e4m3fn
    )
    out_sf = torch.rand(tokens, n_wv_group, 1, device=dev, dtype=torch.float32) + 0.5
    ref = bridge_mega_output(out_fp8, out_sf, num_heads)
    assert torch.equal(unpermute_mega_output_fused(out_fp8, out_sf, num_heads), ref)
    assert torch.equal(
        unpermute_mega_output_fused(out_fp8, out_sf, num_heads, chunk_tokens=128), ref
    )
    ref_ns = bridge_mega_output(out_fp8, None, num_heads)
    assert torch.equal(unpermute_mega_output_fused(out_fp8, None, num_heads), ref_ns)


@fused_bridge_device_only
def test_device_fused_bridge_cuda_graph_capture():
    """Device: the fused bridge captures into a CUDA graph (no host sync) and
    replays bit-identical to the eager reference."""
    dev = torch.device("cuda")
    T, H, G = 16, 64, 8
    torch.manual_seed(5)
    out_fp8 = (torch.randn(T, G, 4096, device=dev) * 3).to(torch.float8_e4m3fn)
    out_sf = torch.rand(T, G, 1, device=dev, dtype=torch.float32) + 0.5
    ref = bridge_mega_output(out_fp8, out_sf, H)

    # Warmup on a side stream (JIT compile must precede capture).
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            unpermute_mega_output_fused(out_fp8, out_sf, H)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = unpermute_mega_output_fused(out_fp8, out_sf, H)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(static_out, ref)


# --------------------------------------------------------------------------
# Prototype b1: BF16 native DECODE output (num_per_channels=0) -- CPU guards.
# Scope: decode only; the prefill wrappers/call sites stay FP8-only.
# --------------------------------------------------------------------------
@pytest.mark.parametrize("tokens", [1, 8, 4096, 5000])
def test_bf16_bridge_wv_bit_exact(tokens):
    """b1 framework side: BF16 WV input + out_sf=None un-permutes bit-exactly.

    The decode bridge skips dequant (HAS_SF=False / out_sf=None) and only
    un-permutes the WV layout. bf16 -> fp32 -> bf16 is identity, so the logical
    output must equal the original logical bf16 tensor exactly. Covers the 4096
    chunk boundary (tokens=4096/5000). CPU-only, uses the pure-torch reference
    bridge.
    """
    H, G = 8, 1
    torch.manual_seed(tokens)
    logical = torch.randn(tokens, H, 512, dtype=torch.bfloat16)
    wv_bf16 = _permute_into_wv(logical, G).contiguous()
    assert wv_bf16.dtype == torch.bfloat16
    out = bridge_mega_output(wv_bf16, None, H)
    assert out.dtype == torch.bfloat16 and out.shape == (tokens, H, 512)
    assert torch.equal(out, logical)


def test_bf16_output_env_default_off(monkeypatch):
    from sglang.srt.environ import envs

    monkeypatch.delenv("SGLANG_GLM_DSA_MEGA_BF16_OUTPUT", raising=False)
    assert envs.SGLANG_GLM_DSA_MEGA_BF16_OUTPUT.get() is False
    monkeypatch.setenv("SGLANG_GLM_DSA_MEGA_BF16_OUTPUT", "1")
    assert envs.SGLANG_GLM_DSA_MEGA_BF16_OUTPUT.get() is True


def test_bf16_output_wrapper_override_present():
    """Decode wrappers expose bf16_output -> num_per_channels=0; prefill does not."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    for rel in (
        "python/sglang/srt/hardware_backend/sail/attention/flash_mla.py",
        "python/sglang/kernels/ops/attention/flash_mla_interface.py",
    ):
        text = (root / rel).read_text()
        fns = {
            n.name: n
            for n in ast.walk(ast.parse(text))
            if isinstance(n, ast.FunctionDef)
        }
        dec, pre = fns["flash_mla_mega_decode"], fns["flash_mla_mega_prefill"]

        def _has_bf16_kwarg(fn):
            return any(
                a.arg == "bf16_output" for a in fn.args.args + fn.args.kwonlyargs
            )

        assert _has_bf16_kwarg(dec), rel
        assert not _has_bf16_kwarg(pre), rel
        assert "num_per_channels=0" in ast.get_source_segment(text, dec), rel
        # default False keeps the FP8 channel4096 fixed params untouched
        assert "_SAIL_MEGA_FIXED_PARAMS" in text or "_MEGA_FIXED_PARAMS" in text, rel


def test_bf16_output_call_sites_pass_env():
    """Only the GLM mega DECODE call site threads the env into the wrapper."""
    import inspect

    from sglang.srt.layers.attention import dsa_backend as db

    dec_src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_glm_mega_decode)
    assert "envs.SGLANG_GLM_DSA_MEGA_BF16_OUTPUT.get()" in dec_src
    assert "bf16_output=bf16_output" in dec_src
    pre_src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_glm_mega_prefill)
    assert "bf16_output" not in pre_src


def test_bf16_decode_removes_bridge():
    """b2: the BF16 decode path uses the logical output directly (bridge removed).

    Static guard: the decode function branches on bf16_output, assigns the kernel
    output straight to `o` in that branch, and only calls the un-permute/dequant
    bridge in the FP8 (else) branch. The head slice to num_heads is retained.
    """
    import inspect

    from sglang.srt.layers.attention import dsa_backend as db

    src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_glm_mega_decode)
    assert "if bf16_output:" in src
    assert "o = out" in src
    assert "o = unpermute_mega_output_fused(out, out_sf, q.shape[1])" in src
    assert "return o[:, :num_heads, :].unsqueeze(1)" in src
    # the bridge call must sit in the else branch, after the bf16 early assign
    assert src.index("o = out") < src.index("o = unpermute_mega_output_fused")


# --------------------------------------------------------------------------
# Prototype b2 device UT: BF16 native DECODE, logical order, bridge removed.
# Pure-torch rope-aware full-attention reference (v4/v5/v6 同款), NO tile_kernels.
# Runs after 鸣人 rebuilds the .so. Primary arm = H64 padded production shape.
# --------------------------------------------------------------------------
@device_only
@pytest.mark.parametrize("num_heads,real_heads", [(64, 8), (8, 8)])
@pytest.mark.parametrize(
    "topk,s_kv,page,k_roped",
    [
        (2048, 4096, 64, True),  # GLM production index_topk, page64, roped k_pe
        (640, 1024, 128, False),  # native tuned shape, page128
    ],
)
def test_device_bf16_decode_logical_vs_reference(
    num_heads, real_heads, topk, s_kv, page, k_roped
):
    """BF16 native decode output (logical [T,H,512]) matches the rope-aware ref.

    H64 with real_heads=8 is the production padded shape (8 real heads zero-padded
    to 64); only the real heads are compared against the reference (padded heads
    carry zero q). Asserts: bf16 dtype, logical shape (t, num_heads, 512), out_sf
    empty/None, cosine > 0.97 vs the SAME reference the fp8 matrix uses, and
    bf16 max-abs error <= fp8-dequant error (bf16 skips output quantization).
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(7)
    dev = torch.device("cuda")
    t = 4
    num_blocks = s_kv // page
    q_raw = torch.randn(t, num_heads, 576, device=dev, dtype=torch.bfloat16)
    if real_heads < num_heads:
        q_raw[:, real_heads:, :] = 0.0  # zero-pad heads, production convention
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    if k_roped:
        k_pos = torch.arange(s_kv, device=dev, dtype=torch.int32)
        roped_pe = _rope_non_neox(latent[:, 512:].unsqueeze(1), k_pos, cos_sin)
        latent = torch.cat([latent[:, :512], roped_pe.squeeze(1)], dim=-1)
    indices = _unique_indices(t, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    rows = _build_v32_656_cache(latent)
    k_cache = rows.view(num_blocks, page, 1, 656)
    sm_scale = 576**-0.5

    out_bf, sf_bf, _ = flash_mla_mega_decode(
        pack_mega_query(q_raw),
        k_cache,
        indices,
        positions,
        cos_sin,
        sm_scale,
        bf16_output=True,
    )
    assert out_bf.dtype == torch.bfloat16
    assert out_bf.shape == (t, num_heads, 512)  # logical order, bridge removed
    assert sf_bf is None or sf_bf.numel() == 0
    got = out_bf[:, :real_heads, :].float()

    # fp8 baseline through the bridge (unchanged path) for the error comparison
    out_f8, sf_f8, _ = flash_mla_mega_decode(
        pack_mega_query(q_raw), k_cache, indices, positions, cos_sin, sm_scale
    )
    got_f8 = bridge_mega_output(out_f8, sf_f8, num_heads, 512)[
        :, :real_heads, :
    ].float()

    q_roped = _rope_non_neox(q_raw, positions, cos_sin)
    nope_deq = (
        rows[:, :512].view(torch.float8_e4m3fn).float().view(s_kv, 4, 128)
        * rows[:, 512:528].view(torch.float32).unsqueeze(-1)
    ).view(s_kv, 512)
    rope = rows[:, 528:].view(torch.bfloat16).float()
    kv = torch.cat([nope_deq, rope], dim=-1).to(torch.bfloat16)
    ref = _reference_sparse_attn(q_roped, kv.unsqueeze(1), indices, sm_scale, 512)
    ref = ref.reshape(t, num_heads, 512)[:, :real_heads, :].float()

    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0)
    err_bf = (got - ref).abs().max().item()
    err_f8 = (got_f8 - ref).abs().max().item()
    print(
        f"[bf16-decode-b2] heads={num_heads} real={real_heads} topk={topk} "
        f"s_kv={s_kv} page={page} k_roped={k_roped} cosine={cos.item():.4f} "
        f"err_bf={err_bf:.5f} err_f8={err_f8:.5f}"
    )
    assert cos > 0.97, f"bf16 decode cosine {cos}"
    assert err_bf <= err_f8 + 1e-6, (err_bf, err_f8)


@device_only
def test_device_bf16_prefill_rejected():
    """Negative: BF16 native output is decode-only; prefill BF16 must be rejected.

    Calls the raw mega prefill with num_per_channels=0 (BF16) to reach the operator
    admission check directly (the framework prefill wrapper exposes no bf16 knob).
    """
    from sglang.srt.hardware_backend.sail.attention.flash_mla import _load_mega

    torch.manual_seed(8)
    dev = torch.device("cuda")
    t, s_kv, topk = 4, 1024, 640
    q = torch.randn(t, 8, 576, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(s_kv, 1, 576, device=dev, dtype=torch.bfloat16)
    indices = _unique_indices(t, topk, s_kv, dev).unsqueeze(1)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    mega = _load_mega()
    # Match the operator admission rejection, not a binding-layer TypeError:
    # is_rope_neox_style/rope_dim are required prefill args (official base uses
    # False/64 for every prefill case, incl. D512).
    with pytest.raises(
        RuntimeError,
        match="V3.2 fused Prefill requires SM89, 8 or 64 heads, Q norm disabled, and FP8 channel4096 output",
    ):
        mega.prefill(
            token_positions=positions,
            cos_sin_cache=cos_sin,
            n_wv_group=1,
            q=pack_mega_query(q),
            kv=kv,
            indices=indices,
            sm_scale=576**-0.5,
            attn_sink=None,
            topk_length=None,
            enable_q_norm=False,
            rms_norm_eps=0.0,
            is_rope_neox_style=False,
            rope_dim=64,
            num_per_channels=0,
            use_tma_aligned_col_major_sf=False,
            round_sf=False,
            use_packed_ue8m0=False,
        )


@device_only
def test_device_bf16_decode_unsupported_heads_rejected():
    """Negative: an unsupported head count (128) BF16 decode must be rejected."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(9)
    dev = torch.device("cuda")
    t, s_kv, topk, page = 4, 1024, 640, 64
    num_blocks = s_kv // page
    q = torch.randn(t, 128, 576, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    rows = _build_v32_656_cache(latent)
    k_cache = rows.view(num_blocks, page, 1, 656)
    indices = _unique_indices(t, topk, s_kv, dev)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    with pytest.raises(Exception):
        flash_mla_mega_decode(
            pack_mega_query(q),
            k_cache,
            indices,
            positions,
            cos_sin,
            576**-0.5,
            bf16_output=True,
        )


# --------------------------------------------------------------------------
# F1 regression guards: existing V4.1 BF16 paths keep the documented WV shape.
# The b2 logical [s_q, h_q, 512] shape must apply ONLY to native per-token
# decode BF16 (656/584); 528B V4.1 decode and D512 V4.1 prefill stay WV.
# --------------------------------------------------------------------------
def test_allocate_bf16_logical_gated_to_native_decode():
    """CPU static guard: allocate_fused_output gates the logical BF16 shape to
    FwdMode::Decode && cache_bytes != 528 (native per-token decode), so the V4.1
    528B decode / D512 prefill BF16 paths keep WV. Skips if the operator source
    is not colocated (e.g. framework-only scratch)."""
    from pathlib import Path

    cpp = (
        Path(__file__).resolve().parents[3]
        / ".."
        / "flashmla-sail"
        / "csrc"
        / "api"
        / "fused_norm_rope_attn_rope_cast_fwd.cpp"
    ).resolve()
    if not cpp.exists():
        pytest.skip(f"operator source not colocated: {cpp}")
    text = cpp.read_text()
    assert "bf16_logical_decode" in text
    assert "p.mode == FwdMode::Decode && p.cache_bytes != 528" in text
    # logical shape conditioned on the gated flag, not on bf16_output alone
    assert (
        "bf16_logical_decode\n        ? torch::empty({p.s_q, p.n_wv_group * p.wv_group_size, 512}"
        in text
    )


@device_only
@pytest.mark.parametrize("num_heads", [8, 64])
def test_device_v41_528b_decode_bf16_keeps_wv_shape(num_heads):
    """F1 regression: 528B V4.1 NoPE decode BF16 keeps WV [t, G, 4096], not logical."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )

    torch.manual_seed(10)
    dev = torch.device("cuda")
    t, s_kv, topk, page = 4, 512, 128, 64
    num_blocks = s_kv // page
    q = torch.randn(t, num_heads, 512, device=dev, dtype=torch.bfloat16)
    latent = torch.randn(s_kv, 512, device=dev, dtype=torch.bfloat16)
    indices = _unique_indices(t, topk, s_kv, dev)
    latent = _mask_unused_rows_nan(latent, indices)
    rows = quantize_k_cache_v41_nope(latent).view(s_kv, 528)
    k_cache = rows.view(torch.float8_e4m3fn).view(num_blocks, page, 1, 528)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    identity = identity_cos_sin_cache(t + 8, 64, device=dev)
    out, sf, _ = flash_mla_mega_decode(
        pack_mega_query(q),
        k_cache,
        indices,
        positions,
        identity,
        512**-0.5,
        bf16_output=True,
    )
    assert out.dtype == torch.bfloat16
    assert out.shape == (t, num_heads // 8, 8 * 512)  # WV contract preserved
    assert sf is None or sf.numel() == 0


@device_only
def test_device_d512_prefill_bf16_keeps_wv_shape():
    """F1 regression: D512 V4.1 prefill BF16 (baseline-admitted) keeps WV [t, G, 4096]."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import _load_mega

    torch.manual_seed(11)
    dev = torch.device("cuda")
    t, s_kv, topk = 4, 1024, 640
    q = torch.randn(t, 8, 512, device=dev, dtype=torch.bfloat16)
    kv = torch.randn(s_kv, 1, 512, device=dev, dtype=torch.bfloat16)
    indices = _unique_indices(t, topk, s_kv, dev).unsqueeze(1)
    positions = torch.arange(t, device=dev, dtype=torch.int32)
    cos_sin = _official_cos_sin_cache(s_kv + 8, dev)
    mega = _load_mega()
    # is_rope_neox_style/rope_dim are required prefill args; False/64 matches the
    # official base test's D512 prefill cases (fixture semantics unchanged).
    out, sf, _, _ = mega.prefill(
        token_positions=positions,
        cos_sin_cache=cos_sin,
        n_wv_group=1,
        q=pack_mega_query(q),
        kv=kv,
        indices=indices,
        sm_scale=512**-0.5,
        attn_sink=None,
        topk_length=None,
        enable_q_norm=False,
        rms_norm_eps=0.0,
        is_rope_neox_style=False,
        rope_dim=64,
        num_per_channels=0,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
    )
    assert out.dtype == torch.bfloat16
    assert out.shape == (t, 1, 8 * 512)  # WV contract preserved (not logical)


# --------------------------------------------------------------------------
# A-line optimization 2: RoPE positions int32 cast hoisted to once per step.
# --------------------------------------------------------------------------
def test_positions_hoisted_to_once_per_step():
    """Static guard: both fused call sites route through the per-step helper,
    and the capture-time locks (post-warmup hook + capture-aware entries) are
    present with the full live-row plan in the cache key."""
    import inspect

    from sglang.srt.layers.attention import dsa_backend as db

    src = inspect.getsource(db.DeepseekSparseAttnBackend._glm_mega_step_positions)
    assert "_glm_mega_positions_i32" in src
    assert "_version" in src  # in-place update of positions forces recompute
    assert "plan.live_rows" in src  # full plan identity in the key
    assert "hit[2] or not capturing" in src  # lock 2: capture reads no eager entry
    hook = inspect.getsource(db.DeepseekSparseAttnBackend.on_after_cuda_graph_warmup)
    assert "_glm_mega_positions_i32" in hook  # lock 1: warm-up cache dropped
    decode_src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_flashmla_kv)
    assert "self._glm_mega_step_positions(forward_batch, plan)" in decode_src
    extend_src = inspect.getsource(db.DeepseekSparseAttnBackend.forward_extend)
    assert "self._glm_mega_step_positions(forward_batch, None)" in extend_src


def test_step_positions_cache_values_and_invalidation():
    """CPU: helper == old row-plan + int32 chain; cache hits then invalidates."""
    from sglang.srt.layers.attention import dsa_backend as db

    helper = db.DeepseekSparseAttnBackend._glm_mega_step_positions

    class _FB:
        pass

    pos = torch.arange(16, dtype=torch.int64)
    fb = _FB()
    fb.positions = pos
    out1 = helper(None, fb, None)
    assert out1.dtype == torch.int32
    assert torch.equal(out1, pos.to(torch.int32))
    out2 = helper(None, fb, None)
    assert out2 is out1  # same step: buffer reused, no second cast op

    pos.mul_(2)  # in-place update bumps _version
    out3 = helper(None, fb, None)
    assert torch.equal(out3, pos.to(torch.int32))  # recomputed, not stale

    plan = db._RowPlan(live_rows=10, q_pad_rows=0, meta_pad_rows=4)
    fb2 = _FB()
    fb2.positions = pos
    got = helper(None, fb2, plan)
    want = torch.cat([pos, pos.new_zeros(4)]).to(torch.int32)
    assert torch.equal(got, want)
    plan3 = db._RowPlan(live_rows=12, q_pad_rows=6, meta_pad_rows=0)
    fb3 = _FB()
    fb3.positions = pos
    got3 = helper(None, fb3, plan3)
    assert torch.equal(got3, pos[:12].to(torch.int32))


# --------------------------------------------------------------------------
# A-line optimization 3: q_pe.clone() eliminated via throwaway scratch query.
# --------------------------------------------------------------------------
def test_rope_k_pe_only_uses_scratch_query_static():
    """Static guard: primary path rops a scratch [T, head_size] query and
    returns q_pe by alias; the snapshot clone survives ONLY on the fallback
    kernel branch (which may read the full query shape)."""
    import inspect

    from sglang.srt.layers.attention import glm_dsa_mega as _gmd

    src = inspect.getsource(_gmd.rope_k_pe_only)
    assert "scratch_q" in src
    assert "use_fallback_kernel" in src
    assert src.count(".clone()") == 1, (
        "rope_k_pe_only must clone exactly once (fallback branch only)"
    )
    fb_idx = src.index("use_fallback_kernel")
    clone_idx = src.index(".clone()")
    assert clone_idx > fb_idx, "the surviving clone must live in the fallback branch"


def test_rope_k_pe_only_scratch_path_bitwise_parity():
    """CPU: scratch-query path keeps q_pe RAW by alias, passes a query of
    exactly [T, head_size] to rotary (real q never touched), and produces a
    k_pe bit-identical to the old clone snapshot path. Fallback flag must
    restore the isolated-clone behavior."""
    from sglang.srt.layers.attention.glm_dsa_mega import rope_k_pe_only

    torch.manual_seed(11)
    t, h, d = 5, 8, 64
    q_pe = torch.randn(t, h, d, dtype=torch.bfloat16)
    cos = torch.randn(t, 1, d // 2)
    sin = torch.randn(t, 1, d // 2)
    seen = []

    def _rope(x):
        x0 = x[..., 0::2].clone().float()
        x1 = x[..., 1::2].clone().float()
        x[..., 0::2] = (x0 * cos - x1 * sin).to(x.dtype)
        x[..., 1::2] = (x0 * sin + x1 * cos).to(x.dtype)

    def inplace_rotary(positions, q, k):
        seen.append(tuple(q.shape))
        q = q.view(q.shape[0], -1, d)
        _rope(q)
        _rope(k)
        return q, k

    inplace_rotary.head_size = d
    inplace_rotary.use_fallback_kernel = False

    # new path: raw alias + scratch query
    k_new = torch.randn(t, 1, d, dtype=torch.bfloat16)
    k_pristine = k_new.clone()
    q_before = q_pe.clone()
    raw_q, roped_k = rope_k_pe_only(inplace_rotary, torch.arange(t), q_pe, k_new)
    assert raw_q is q_pe, "scratch path must return q_pe by alias (no copy)"
    assert torch.equal(q_pe, q_before), "real q_pe was written (must stay RAW)"
    assert seen == [(t, d)], (
        f"rotary must see only the [T, head_size] scratch, got {seen}"
    )

    # reference: old clone-snapshot path on identical inputs
    def old_path(rotary, positions, q, k):
        raw = q.clone()
        _, rk = rotary(positions, q, k)
        return raw, rk

    k_old = k_pristine.clone()
    q_copy = q_pe.clone()
    seen.clear()
    _, roped_k_ref = old_path(inplace_rotary, torch.arange(t), q_copy, k_old)
    assert torch.equal(roped_k, roped_k_ref), (
        "k_pe differs bit-for-bit from the old clone path"
    )

    # fallback branch: isolated clone restored, full q handed to rotary
    class _FbRotary:
        head_size = d
        use_fallback_kernel = True

        def __init__(self):
            self.seen = []

        def __call__(self, positions, q, k):
            self.seen.append(tuple(q.shape))
            qq = q.view(q.shape[0], -1, d)
            _rope(qq)
            _rope(k)
            return qq, k

    fb = _FbRotary()
    q_fb = q_pe.clone()
    k_fb = k_pristine.clone()
    raw_fb, roped_fb = rope_k_pe_only(fb, torch.arange(t), q_fb, k_fb)
    assert fb.seen == [(t, h, d)], "fallback must still pass the full q_pe"
    assert raw_fb is not q_fb, "fallback must return an isolated snapshot"
    assert torch.equal(raw_fb, q_pe), "fallback snapshot must hold the RAW values"
    assert torch.equal(roped_fb, roped_k_ref), "fallback k must match too"


# --------------------------------------------------------------------------
# A-line optimization 4 (pack fold): the mega decode assembly writes the
# tile-interleaved layout directly; bit-equality with pack_mega_query(natural)
# is the hard gate, outputs ride the existing tolerance gates.
# --------------------------------------------------------------------------
class _FoldSelf:
    """Minimal stand-in carrying only what the fold assembly touches."""

    def __init__(self, pad_in_place=True):
        from sglang.srt.layers.attention import dsa_backend as db

        self._cls = db.DeepseekSparseAttnBackend
        self._flashmla_kv_pad_q_in_place = pad_in_place
        self._flashmla_kv_q_pad_graph = None
        self._flashmla_kv_q_pad_eager = {}
        self.kv_lora_rank = 512
        self.qk_rope_head_dim = 64

    def _zero_padded_q(self, *a, **k):
        from sglang.srt.layers.attention import dsa_backend as db

        return db.DeepseekSparseAttnBackend._zero_padded_q(*a, **k)

    def _flashmla_kv_q(self, q_nope, q_rope):
        from sglang.srt.layers.attention import dsa_backend as db

        return db.DeepseekSparseAttnBackend._flashmla_kv_q(self, q_nope, q_rope)


def test_fold_pack_bitwise_equals_pack_of_concat():
    """CPU hard gate: folded packed assembly == pack_mega_query(head-padded
    natural) exactly, for padded (8->64) and unpadded (64) head counts,
    strided sources, and BOTH pad-buffer configs (the GLM production config
    has _flashmla_kv_pad_q_in_place OFF — 23c74cb corrupted decode precisely
    because that leg was never exercised by the guards)."""
    from sglang.srt.layers.attention import dsa_backend as db
    from sglang.srt.layers.attention.glm_dsa_mega import pack_mega_query

    torch.manual_seed(21)
    for pad_in_place in (True, False):
        for t, h in [(5, 8), (5, 64), (1, 8)]:
            q_nope = torch.randn(t, h, 512, dtype=torch.bfloat16)
            q_rope = torch.randn(t, h, 64, dtype=torch.bfloat16)
            # reference: today's natural assembly + runtime pack. CPU stand-in
            # for concat_mla_absorb_q_general (its CUDA kernel is a pure join,
            # bit-identical to cat along the last dim). Pack runs at the
            # PADDED head count, exactly like the fused decode branch.
            target = db._flashmla_kv_padded_heads(h)
            nat = torch.zeros(t, target, 576, dtype=torch.bfloat16)
            nat[:, :h] = torch.cat([q_nope, q_rope], dim=-1)
            ref = pack_mega_query(nat)
            got, packed = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
                _FoldSelf(pad_in_place), q_nope, q_rope
            )
            assert packed, (
                f"fold declined a valid case (pad={pad_in_place} t={t} h={h})"
            )
            assert torch.equal(got, ref), (
                f"folded pack mismatch (pad={pad_in_place} t={t} h={h})"
            )
            # strided source variant (bmm output transposed out of [H, T, D])
            qn_st = q_nope.transpose(0, 1).contiguous().transpose(0, 1)
            qr_st = q_rope.transpose(0, 1).contiguous().transpose(0, 1)
            nat2 = torch.zeros(t, target, 576, dtype=torch.bfloat16)
            nat2[:, :h] = torch.cat([qn_st, qr_st], dim=-1)
            got2, packed2 = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
                _FoldSelf(pad_in_place), qn_st, qr_st
            )
            assert torch.equal(got2, pack_mega_query(nat2)), (
                f"folded pack mismatch on strided sources (t={t} h={h})"
            )


def test_fold_pack_declines_fallback_cases():
    """CPU hard gate (23c74cb regression): every declined case must return the
    natural layout AND packed=False, so the fused decode still packs. The old
    fallback returned an UNPADDED packed tensor while the dispatcher still
    skipped the runtime pack — that is what garbled GLM decode."""
    from sglang.srt.layers.attention import dsa_backend as db

    torch.manual_seed(23)
    t, h = 4, 8
    target = db._flashmla_kv_padded_heads(h)

    def _cpu_concat(q_nope, q_rope, out=None):
        # CPU stand-in: the CUDA kernel is a pure last-dim join (bit-identical).
        joined = torch.cat([q_nope, q_rope], dim=-1)
        if out is None:
            return joined
        out[:, : q_nope.shape[1]].copy_(joined)
        return out

    import unittest.mock as _mock

    with _mock.patch.object(db, "concat_mla_absorb_q_general", _cpu_concat):
        # fp32 source (dtype gate) → declined, natural layout preserved
        q_nope = torch.randn(t, h, 512, dtype=torch.float32)
        q_rope = torch.randn(t, h, 64, dtype=torch.float32)
        got, packed = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
            _FoldSelf(False), q_nope, q_rope
        )
        assert not packed, "fp32 source must decline folding"
        assert got.shape[1] == h  # natural unpadded join, NOT a packed buffer
        assert torch.equal(got, torch.cat([q_nope, q_rope], dim=-1))

        # wrong rope width → declined natural
        got_w, packed_w = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
            _FoldSelf(False),
            q_nope.bfloat16(),
            torch.randn(t, h, 32, dtype=torch.bfloat16),
        )
        assert not packed_w

    # aliased pre-packed buffer (alt_stream zero-copy view of the pad buffer):
    # fold must decline BEFORE the overlapping strided write.
    fb = _FoldSelf(True)
    buf = torch.zeros(t, target, 576, dtype=torch.bfloat16)
    fb._flashmla_kv_q_pad_graph = buf
    qn = torch.randn(t, h, 512, dtype=torch.bfloat16)
    qr = torch.randn(t, h, 64, dtype=torch.bfloat16)
    buf[:, :h, :512] = qn
    buf[:, :h, 512:] = qr
    aliased_nope = buf[:, :h, :512]
    aliased_rope = buf[:, :h, 512:]
    got_a, packed_a = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
        fb, aliased_nope, aliased_rope
    )
    assert not packed_a, "aliased in-place sources must decline folding"
    assert got_a is buf[:t] or torch.equal(got_a, buf[:t])
    from sglang.srt.layers.attention.glm_dsa_mega import pack_mega_query

    assert torch.equal(pack_mega_query(buf[:t]), _ref_fold_pack(qn, qr, target))


def _ref_fold_pack(qn, qr, target):
    from sglang.srt.layers.attention.glm_dsa_mega import pack_mega_query

    nat = torch.zeros(qn.shape[0], target, 576, dtype=torch.bfloat16)
    nat[:, : qn.shape[1]] = torch.cat([qn, qr], dim=-1)
    return pack_mega_query(nat)


def test_fold_pack_routing_static_guard():
    """Static: decode dispatcher folds only under the exact mega predicate and
    honours the tuple contract; the fused branch skips pack iff q_packed;
    prefill packing stays untouched."""
    import inspect

    from sglang.srt.layers.attention import dsa_backend as db

    cls_src = inspect.getsource(db.DeepseekSparseAttnBackend)
    assert "q_all, fold_pack = self._flashmla_kv_q_fold(q_nope, q_rope)" in cls_src
    assert "q_packed=fold_pack," in cls_src
    fold_src = inspect.getsource(db.DeepseekSparseAttnBackend._flashmla_kv_q_fold)
    assert "return self._flashmla_kv_q(q_nope, q_rope), False" in fold_src
    assert "return out, False" in fold_src  # aliased-buffer decline
    assert "return out, True" in fold_src
    nat_src = inspect.getsource(db.DeepseekSparseAttnBackend._flashmla_kv_q)
    assert (
        "def _flashmla_kv_q(\n        self, q_nope: torch.Tensor, "
        "q_rope: torch.Tensor\n    ) -> torch.Tensor:" in nat_src
    )
    assert "packed: bool = False" not in nat_src  # natural assembly restored
    assert "return out, True" not in nat_src
    dec_src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_glm_mega_decode)
    assert "q if q_packed else pack_mega_query(q)" in dec_src
    pre_src = inspect.getsource(db.DeepseekSparseAttnBackend._forward_glm_mega_prefill)
    assert "pack_mega_query(q_all)," in pre_src  # prefill stays zero-touch


@device_only
def test_device_mega_fold_pack_decode_bitwise():
    """Device: folded packed q fed straight to flash_mla_mega_decode equals the
    pack_mega_query path bit-for-bit through the kernel (bf16 WV output), for
    both pad-buffer configs."""
    from sglang.srt.hardware_backend.sail.attention.flash_mla import (
        flash_mla_mega_decode,
    )
    from sglang.srt.layers.attention import dsa_backend as db
    from sglang.srt.layers.attention.glm_dsa_mega import pack_mega_query

    torch.manual_seed(22)
    dev = torch.device("cuda")
    t, h, page, topk, s_kv = 8, 8, 64, 128, 4096
    padded = db._flashmla_kv_padded_heads(h)
    num_blocks = s_kv // page
    cos_sin = _glm53_real_cos_sin_cache(1024, dev)
    positions = torch.tensor(
        [17, 500, 30000, 60000, 12, 999, 130, 64],
        device=dev,
        dtype=torch.int64,
    )
    latent = torch.randn(s_kv, 576, device=dev, dtype=torch.bfloat16)
    k_pe_hist = latent[:, 512:].unsqueeze(1)
    del k_pe_hist
    indices = _unique_indices(t, topk, s_kv, dev)
    k_cache = _build_v32_656_cache(latent).view(num_blocks, page, 1, 656)

    q_nope = torch.randn(t, h, 512, device=dev, dtype=torch.bfloat16)
    q_rope = torch.randn(t, h, 64, device=dev, dtype=torch.bfloat16)
    nat = torch.zeros(t, padded, 576, device=dev, dtype=torch.bfloat16)
    nat[:, :h] = db.concat_mla_absorb_q_general(q_nope, q_rope)
    ref_packed = pack_mega_query(nat)

    for pad_in_place in (True, False):
        folded, packed = db.DeepseekSparseAttnBackend._flashmla_kv_q_fold(
            _FoldSelf(pad_in_place), q_nope, q_rope
        )
        assert packed
        assert torch.equal(folded, ref_packed), (
            f"device fold != pack_of_pad_concat (pad={pad_in_place})"
        )
        idx = indices  # [t, topk] int32, same form as the qprep device test
        sm = 576**-0.5
        out_a, sf_a, _ = flash_mla_mega_decode(
            folded,
            k_cache,
            idx,
            positions.to(torch.int32),
            cos_sin,
            sm,
            bf16_output=True,
        )
        out_b, sf_b, _ = flash_mla_mega_decode(
            ref_packed,
            k_cache,
            idx,
            positions.to(torch.int32),
            cos_sin,
            sm,
            bf16_output=True,
        )
        torch.cuda.synchronize()
        assert torch.equal(out_a, out_b), (
            f"kernel outputs diverge for folded vs pack (pad={pad_in_place})"
        )
    print("[mega-fold-pack] device bitwise parity OK (t=8 h=8 padded=64, both configs)")


# --------------------------------------------------------------------------
# A-line positions review fix (independent-check FAIL seq=1138): the graph
# runner warms up twice on the SAME forward_batch and captures right after,
# so the per-step cache must not survive into the capture pass (else the
# int32 cast is never recorded in the graph and replays read it stale).
# --------------------------------------------------------------------------
def test_positions_cache_warmup_hook_and_capture_lock():
    """CPU: lock 1 (post-warmup hook drops the cache) and lock 2 (a
    capture-pass read never consumes an entry created outside capture),
    with within-capture reuse kept for layers 2..78."""
    import unittest.mock as mock

    from sglang.srt.layers.attention import dsa_backend as db

    helper = db.DeepseekSparseAttnBackend._glm_mega_step_positions
    hook = db.DeepseekSparseAttnBackend.on_after_cuda_graph_warmup

    class _Self:
        pass

    class _FB:
        pass

    pos = torch.arange(8, dtype=torch.int64)
    fb = _FB()
    fb.positions = pos
    s1 = _Self()
    out_warm = helper(s1, fb, None)
    assert fb._glm_mega_positions_i32 is not None
    assert helper(s1, fb, None) is out_warm  # eager reuse works

    # lock 1: the runner fires the hook between warm-up and capture
    assert getattr(s1, "_glm_mega_positions_host", None) is not None
    hook(s1)
    assert fb._glm_mega_positions_i32 is None, "hook must drop the warm-up cache"
    assert getattr(s1, "_glm_mega_positions_host", None) is None
    out_cold = helper(s1, fb, None)
    assert out_cold.dtype == torch.int32
    assert torch.equal(out_cold, pos.to(torch.int32))

    # lock 2: pretend a runner skipped the hook -- a capture-pass read of an
    # eager entry (hit[2] False while capturing) must recompute, not consume.
    s2 = _Self()
    fb2 = _FB()
    fb2.positions = pos
    out_eager = helper(s2, fb2, None)  # entry: capturing=False
    with mock.patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=True
    ):
        out_cap = helper(s2, fb2, None)
    assert out_cap is not out_eager, (
        "capture pass consumed an eager cache entry (cast would miss the graph)"
    )
    assert torch.equal(out_cap, pos.to(torch.int32))
    # inside the same capture pass layers 2..78 still reuse the recorded buffer
    with mock.patch.object(
        torch.cuda, "is_current_stream_capturing", return_value=True
    ):
        again = helper(s2, fb2, None)
    assert again is out_cap


@device_only
def test_device_positions_capture_replay_fresh():
    """Device hard gate (review fix): emulate the decode graph runner's exact
    order -- eager warm-up calls on the SAME batch, post-warm-up hook, then a
    real torch.cuda.graph capture of the helper, then in-place rewrite of
    positions (static-buffer update at replay) and replay. The captured
    buffer must hold the NEW values (cast recorded in-graph). Also verifies
    lock 2 still saves the run when the hook is deliberately skipped."""
    from sglang.srt.layers.attention import dsa_backend as db

    helper = db.DeepseekSparseAttnBackend._glm_mega_step_positions
    hook = db.DeepseekSparseAttnBackend.on_after_cuda_graph_warmup

    class _Self:
        pass

    class _FB:
        pass

    torch.manual_seed(31)
    dev = torch.device("cuda")
    src = torch.arange(8, dtype=torch.int64, device=dev) + 7

    def capture_run(use_hook):
        fb = _FB()
        fb.positions = src
        s = _Self()
        # two eager warm-up passes on the same batch (runner semantics)
        for _ in range(2):
            helper(s, fb, None)
        if use_hook:
            hook(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = helper(s, fb, None)
            again = helper(s, fb, None)
        assert again is out, "layers 2..78 must reuse the in-graph buffer"
        # replay-time static buffer update (load_batch rewrites positions)
        src.mul_(3)
        g.replay()
        torch.cuda.synchronize()
        return out

    out = capture_run(use_hook=True)
    assert torch.equal(out, src.to(torch.int32)), (
        "replay served stale positions: cast was not recorded in the graph"
    )
    # second replay after another rewrite stays fresh (in-graph cast re-runs)
    src.add_(11)
    # re-capture the same-shape scenario to keep the assertion unambiguous
    out2 = capture_run(use_hook=False)  # lock 2: no hook, still correct
    assert torch.equal(out2, src.to(torch.int32)), (
        "capture-aware entry lock failed without the hook"
    )
    print("[mega-positions-capture] device replay freshness OK (hook + lock2)")

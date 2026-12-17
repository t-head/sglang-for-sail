"""Fuse GDN chunk output with sigmoid-gated RMSNorm in Triton.

The original output math is adapted from SGLang for SAIL ba98b340,
sglang/kernels/ops/attention/fla/chunk_o.py, originally adapted from FLA.
Copyright (c) 2023-2025, Songlin Yang, Yu Zhang.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.fla.op import exp, safe_exp


@triton.jit
def gdn_chunk_output_gated_rmsnorm_kernel(
    q,
    k,
    v,
    h,
    g,
    z,
    weight,
    out,
    cu_seqlens,
    chunk_indices,
    scale,
    eps,
    H: tl.constexpr,
    HG: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    Z_TOKEN_STRIDE: tl.constexpr,
    Z_HEAD_STRIDE: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    BV: tl.constexpr,
):
    tile, chunk = tl.program_id(0), tl.program_id(1)
    PARTS: tl.constexpr = BT // BQ
    GROUP: tl.constexpr = H // HG
    # Visit V heads that share Q/K consecutively within each query tile.
    head = tile % GROUP + tile // (PARTS * GROUP) * GROUP
    part = tile // GROUP % PARTS

    seq = tl.load(chunk_indices + chunk * 2).to(tl.int32)
    start = tl.load(chunk_indices + chunk * 2 + 1).to(tl.int32) * BT
    bos = tl.load(cu_seqlens + seq).to(tl.int32)
    end = tl.load(cu_seqlens + seq + 1).to(tl.int32)
    row = bos + start + part * BQ + tl.arange(0, BQ)
    if bos + start + part * BQ >= end:
        return

    # Clamp tail reads to this request. The causal mask uses original positions.
    d = tl.arange(0, V)
    qh = head // GROUP
    qr = tl.minimum(row, end - 1)
    f = tl.arange(0, K)
    b_q = tl.load(q + (qr[:, None] * HG + qh) * K + f[None, :])
    col = bos + start + tl.arange(0, BT)
    kc = tl.minimum(col, end - 1)
    b_k = tl.load(k + (kc[:, None] * HG + qh) * K + f[None, :])
    scores = tl.dot(b_q, tl.trans(b_k))
    gr = tl.load(g + qr * H + head)
    gc = tl.load(g + kc * H + head)
    scores = tl.where(
        row[:, None] >= col[None, :],
        scores * safe_exp(gr[:, None] - gc[None, :]),
        0.0,
    ).to(tl.bfloat16)

    p_out = out + (row[:, None] * H + head) * V
    for j in tl.static_range(V // BV):
        vd = j * BV + tl.arange(0, BV)
        state = tl.load(
            h + ((chunk * H + head).to(tl.int64) * V + vd[:, None]) * K + f[None, :]
        )
        values = tl.load(v + (kc[:, None] * H + head) * V + vd[None, :])
        history = tl.dot(b_q, tl.trans(state)) * exp(gr)[:, None]
        o = tl.fma(history, scale, tl.dot(scores, values) * scale)
        tl.store(p_out + vd[None, :], o.to(tl.bfloat16), row[:, None] < end)

    # One CTA owns all columns. Reuse out to preserve the BF16 rounding
    # boundary and reload in the native norm's row reduction layout.
    tl.debug_barrier()
    x = tl.load(
        p_out + d[None, :],
        row[:, None] < end,
        0.0,
    ).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=1) / V + eps)
    w = tl.load(weight + d).to(tl.float32)
    gate = tl.load(z + qr[:, None] * Z_TOKEN_STRIDE + head * Z_HEAD_STRIDE + d[None, :])
    y = x * inv[:, None] * w[None, :] * tl.sigmoid(gate.to(tl.float32))
    tl.store(p_out + d[None, :], y, row[:, None] < end)


def gdn_chunk_output_gated_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    v_new: torch.Tensor,
    h: torch.Tensor,
    g_prefix: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return gated BF16 rows [B*T, H*V]; optional out must be independent.

    h contains the incoming state of each original chunk, ordered [B, NT, H,
    V, K]. Packed inputs have B=1 and reuse SGLang's prepared chunk indices.
    Pass the original [B*T,H,V] Z view, including its projection row stride.
    All shape and storage checks use host-visible metadata during Graph capture.
    """
    if q.ndim != 4 or k.shape != q.shape or v_new.ndim != 4:
        raise ValueError(
            "Q, K and v_new must have shape [batch, time, heads, features]"
        )
    batch, time, key_heads, key_dim = q.shape
    value_heads, value_dim = v_new.shape[2:]
    if min(key_heads, key_dim, value_heads, value_dim) < 1 or value_heads % key_heads:
        raise ValueError("incompatible key/value head counts or feature dimensions")
    if v_new.shape[:2] != (batch, time) or g_prefix.shape != v_new.shape[:3]:
        raise ValueError(
            "v_new and gate prefixes must have matching token and head dimensions"
        )
    if z.shape != (batch * time, value_heads, value_dim) or z.stride(-1) != 1:
        raise ValueError("Z must have shape [B*T,H,V] with unit feature stride")
    if weight.shape != (value_dim,):
        raise ValueError("RMS weight must span the entire value head")
    if any(t.dtype != torch.bfloat16 for t in (q, k, v_new, h, z)):
        raise TypeError("Q, K, v_new, chunk states and Z must use BF16")
    if g_prefix.dtype != torch.float32 or weight.dtype not in (
        torch.bfloat16,
        torch.float32,
    ):
        raise TypeError(
            "gate prefixes must use FP32 and norm weights must use BF16 or FP32"
        )
    if value_dim > 65536 // q.element_size():
        raise ValueError("Value head exceeds the native one-pass norm feature limit")
    if not q.is_cuda:
        raise ValueError(
            "Chunk output normalization fusion requires tensors on the PPU/CUDA device"
        )

    # Same effective chunk length as the installed chunk_fwd_o wrapper.
    chunk_size = min(64, max(16, triton.next_power_of_2(max(time, 1))))
    packed = cu_seqlens is not None
    if packed != (chunk_indices is not None):
        raise ValueError(
            "packed requests require cumulative lengths and prepared chunk indices"
        )
    contiguous_inputs = (q, k, v_new, h, g_prefix, weight)
    if packed:
        if batch != 1 or cu_seqlens.ndim != 1 or cu_seqlens.numel() < 1:
            raise ValueError("packed cumulative lengths require a single packed batch")
        if chunk_indices.ndim != 2 or chunk_indices.shape[1] != 2:
            raise ValueError(
                "chunk_indices must contain (request, request-local chunk) pairs"
            )
        if any(
            t.dtype not in (torch.int32, torch.int64)
            for t in (cu_seqlens, chunk_indices)
        ):
            raise TypeError("segment metadata must use integer indices")
        chunk_count = chunk_indices.shape[0]
        if bool(chunk_count) != bool(time):
            raise ValueError("empty packed time and empty chunk map must agree")
        contiguous_inputs += (cu_seqlens, chunk_indices)
    else:
        chunk_count = triton.cdiv(time, chunk_size)
    if h.shape != (batch, chunk_count, value_heads, value_dim, key_dim):
        raise ValueError("chunk state layout must be [B, NT, H, V, K]")
    if z.device != q.device or any(
        t.device != q.device or not t.is_contiguous() for t in contiguous_inputs
    ):
        raise ValueError(
            "use contiguous native operands and metadata with Z on the same device"
        )

    shape = (batch * time, value_heads * value_dim)
    if out is None:
        out = q.new_empty(shape)
    else:
        if (
            out.shape != shape
            or out.device != q.device
            or out.dtype != q.dtype
            or not out.is_contiguous()
        ):
            raise ValueError(
                "output must be an independent contiguous [B*T,H*V] BF16 tensor"
            )
        if out.numel() and any(
            torch._C._is_alias_of(out, t) for t in (*contiguous_inputs, z)
        ):
            raise ValueError("output must not share input storage")
    if not batch or not chunk_count:
        return out

    # The tuned single-CTA reduction targets packed D128 with 32-bit row offsets.
    if (
        not packed
        or key_dim != 128
        or value_dim != 128
        or max(v_new.numel(), time * z.stride(0), value_heads * z.stride(1)) >= 2**31
    ):
        from sglang.kernels.ops.attention.fla.chunk_o import chunk_fwd_o
        from sglang.kernels.ops.attention.fla.layernorm_gated import rms_norm_gated

        raw = chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_prefix,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        y = rms_norm_gated(
            x=raw.view(-1, value_dim),
            weight=weight,
            bias=None,
            z=z,
            eps=eps,
            is_rms_norm=True,
            activation="sigmoid",
        )
        return out.copy_(y.view(shape))

    rows = min(32, chunk_size)
    grid = (value_heads * (chunk_size // rows), chunk_count)
    with torch.cuda.device(q.device):
        gdn_chunk_output_gated_rmsnorm_kernel[grid](
            q,
            k,
            v_new,
            h,
            g_prefix,
            z,
            weight,
            out,
            cu_seqlens,
            chunk_indices,
            key_dim**-0.5 if scale is None else scale,
            eps,
            H=value_heads,
            HG=key_heads,
            K=key_dim,
            V=value_dim,
            Z_TOKEN_STRIDE=z.stride(0),
            Z_HEAD_STRIDE=z.stride(1),
            BT=chunk_size,
            BQ=rows,
            BV=64,
            num_warps=8,
            num_stages=1,
        )
    return out

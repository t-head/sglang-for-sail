"""Triton gather of DeepSeek-V4.1 engram rows from the rank that owns each row.

Every rank's shard (local, or a peer mapping over NVLink) is addressed through
pre-biased base pointers, so one kernel reads a row wherever it lives. Rows are
dequantized as in ``embeddings.engram_gather``.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.embeddings.engram_gather import _E8M0_ZERO, _dequant_rows
from sglang.srt.utils.device import get_device_sm, is_sail


@triton.jit
def _engram_gather_peer_kernel(
    ids_ptr,
    ids_stride,
    out_ptr,
    w_bias_ptr,
    s_bias_ptr,
    starts_ptr,
    n_cols,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    ROWS: tl.constexpr,
    LOG2_WORLD: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
    MXFP4: tl.constexpr,
    DECODE_E4M3_BYTES: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    col_ok = cols < n_cols
    idx = tl.load(ids_ptr + tok * ids_stride + cols, mask=col_ok, other=0).to(tl.int64)
    # Owner = the last shard whose first row is <= idx; starts is padded to a
    # power of two with int64 max, so the search never runs past a real shard.
    owner = tl.zeros([ROWS], dtype=tl.int32)
    for step in tl.static_range(LOG2_WORLD):
        probe = owner + (1 << (LOG2_WORLD - 1 - step))
        start = tl.load(starts_ptr + probe)
        owner = tl.where(start <= idx, probe, owner)
    # Bases are pre-biased by each shard's first row, so a global id indexes them.
    offs = tl.arange(0, DIM)
    mask = col_ok[:, None]
    out = _dequant_rows(
        tl.load(w_bias_ptr + owner)[:, None],
        tl.load(s_bias_ptr + owner)[:, None],
        idx[:, None],
        offs[None, :],
        mask,
        DIM,
        BLK,
        E8M0_ZERO,
        MXFP4,
        DECODE_E4M3_BYTES,
    )
    # -0 becomes +0, as the zero-fill + sum of the sharded lookup leaves it, so the
    # two lookups agree bit for bit.
    out = tl.where(out == 0.0, 0.0, out)
    dst = out_ptr + (tok * n_cols + cols)[:, None].to(tl.int64) * DIM + offs[None, :]
    tl.store(dst, out.to(tl.bfloat16), mask=mask)


def engram_gather_peer(
    ids: torch.Tensor,
    out: torch.Tensor,
    w_bias: torch.Tensor,
    s_bias: torch.Tensor,
    starts: torch.Tensor,
    dim: int,
    block_size: int,
    mxfp4: bool = False,
) -> torch.Tensor:
    """Gather ``ids`` ([T, C] int, unit column stride) into ``out`` ([T, C, dim]
    bf16, contiguous), reading each id from the shard that owns it.

    ``starts`` ([P] int64, P a power of two) holds each shard's first global row,
    padded with int64 max; ``w_bias`` / ``s_bias`` ([P] int64) are each shard's
    row / e8m0 scale base address minus its first row's offset, so any rank's
    shard (local or a peer mapping over NVLink) is addressed by the global id.
    Rows are fp8 e4m3, or with ``mxfp4`` E2M1 pairs as in ``engram_gather``.
    """
    assert ids.dim() == 2 and ids.stride(1) == 1, (ids.shape, ids.stride())
    assert ids.dtype in (torch.int32, torch.int64)
    assert out.is_contiguous() and out.dtype == torch.bfloat16
    assert out.shape == (*ids.shape, dim), (out.shape, ids.shape)
    world = starts.numel()
    assert world & (world - 1) == 0, world
    t, c = ids.shape
    if t and c:
        rows = 8
        _engram_gather_peer_kernel[(t, triton.cdiv(c, rows))](
            ids,
            ids.stride(0),
            out,
            w_bias,
            s_bias,
            starts,
            c,
            DIM=dim,
            BLK=block_size,
            ROWS=rows,
            LOG2_WORLD=world.bit_length() - 1,
            E8M0_ZERO=_E8M0_ZERO,
            MXFP4=mxfp4,
            DECODE_E4M3_BYTES=is_sail() and get_device_sm() < 89,
            num_warps=4,
        )
    return out


@triton.jit
def _load_mxfp8_peer_rows(
    ids, w_bias, s_bias, cols, starts: tl.constexpr, e8m0_zero: tl.constexpr
):
    idx = tl.load(ids + cols).to(tl.int64)
    owner = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(1, 8):
        owner += (idx >= starts[r]).to(tl.int32)

    weights = tl.load(w_bias + owner)[:, None].to(tl.pointer_type(tl.uint8))
    payload = weights + idx[:, None] * 256 + tl.arange(0, 256)[None, :]
    payload = tl.max_contiguous(tl.multiple_of(payload, (1, 16)), (1, 16))
    raw = tl.load(payload, eviction_policy="evict_first")
    values = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)

    scales = tl.load(s_bias + owner)[:, None].to(tl.pointer_type(tl.uint8))
    ptrs = scales + idx[:, None] * 8 + tl.arange(0, 8)[None, :]
    ptrs = tl.max_contiguous(tl.multiple_of(ptrs, (1, 8)), (1, 8))
    exps = tl.load(ptrs, eviction_policy="evict_first").to(tl.int32)
    scale = (exps << 23).to(tl.float32, bitcast=True)
    scale = tl.where(exps == 0, e8m0_zero, scale)
    scale = tl.where(exps == 255, float("nan"), scale)
    rows = tl.reshape(tl.reshape(values, (8, 8, 32)) * scale[:, :, None], (8, 256))
    # Match the BF16 rounding boundary and canonical zero of the unfused lookup.
    return tl.where(rows == 0.0, 0.0, rows).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _engram_gather_peer_fp8_24x256_kernel(
    ids_ptr,
    ids_stride,
    q_ptr,
    sf_ptr,
    w_bias,
    s_bias,
    STARTS: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    ids = ids_ptr + tok * ids_stride
    cols = tl.arange(0, 8)
    x0 = _load_mxfp8_peer_rows(ids, w_bias, s_bias, cols, STARTS, E8M0_ZERO)
    x1 = _load_mxfp8_peer_rows(ids, w_bias, s_bias, cols + 8, STARTS, E8M0_ZERO)
    x2 = _load_mxfp8_peer_rows(ids, w_bias, s_bias, cols + 16, STARTS, E8M0_ZERO)

    # WKV consumes one scale across all 24 hash columns, not one per tile.
    amax = tl.maximum(
        tl.max(tl.abs(x0)), tl.maximum(tl.max(tl.abs(x1)), tl.max(tl.abs(x2)))
    )
    scale = amax / 448.0
    inv = tl.where(scale == 0.0, 0.0, 1.0 / scale)
    out = q_ptr + tok * 6144 + cols[:, None] * 256 + tl.arange(0, 256)[None, :]
    tl.store(out, tl.clamp(x0 * inv, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(out + 2048, tl.clamp(x1 * inv, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(out + 4096, tl.clamp(x2 * inv, -448.0, 448.0).to(tl.float8e4nv))
    tl.store(sf_ptr + tok, scale)


def engram_gather_peer_fp8(
    ids: torch.Tensor,
    w_bias: torch.Tensor,
    s_bias: torch.Tensor,
    starts: tuple[int, ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    """SAIL SM89: [T, 24] ids into eight aligned MXFP8 shards (256 cols, block 32).
    The caller certifies 16-byte payload and 8-byte scale alignment at shard setup.
    Returns [T, 6144] E4M3 and [T, 1] FP32 scales.
    """
    assert ids.ndim == 2 and ids.shape[1] == 24 and ids.stride(1) == 1
    assert ids.dtype in (torch.int32, torch.int64)
    assert len(starts) == 8 and w_bias.shape == s_bias.shape == (8,)
    assert w_bias.dtype == s_bias.dtype == torch.int64
    assert w_bias.is_contiguous() and s_bias.is_contiguous()
    assert ids.device == w_bias.device == s_bias.device
    tokens = ids.shape[0]
    q = torch.empty((tokens, 6144), dtype=torch.float8_e4m3fn, device=ids.device)
    sf = torch.empty((tokens, 1), dtype=torch.float32, device=ids.device)
    if tokens:
        _engram_gather_peer_fp8_24x256_kernel[(tokens,)](
            ids,
            ids.stride(0),
            q,
            sf,
            w_bias,
            s_bias,
            starts,
            _E8M0_ZERO,
            num_warps=4,
        )
    return q, sf

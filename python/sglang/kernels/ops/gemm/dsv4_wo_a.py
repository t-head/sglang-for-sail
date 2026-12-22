from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import ue8m0_scale


@triton.jit
def _wo_a_bf16_gemv_kernel(X, W, Y, R: tl.constexpr, D: tl.constexpr, BN: tl.constexpr):
    group = tl.program_id(1)
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    columns = tl.arange(0, D)
    x = tl.load(X + group * D + columns).to(tl.float32)
    w = tl.load(
        W + (group * R + rows[:, None]) * D + columns[None, :],
        rows[:, None] < R,
        0,
    ).to(tl.float32)
    result = tl.sum(w * x[None, :], axis=1)
    tl.store(Y + group * R + rows, result, rows < R)


def wo_a_bf16_gemv(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``einsum('tgd,grd->tgr', x, weight)`` for one token."""
    assert x.shape[0] == 1 and x.ndim == weight.ndim == 3
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and x.device == weight.device
    assert x.is_contiguous() and weight.is_contiguous()
    groups, rows, dim = weight.shape
    assert x.shape[1:] == (groups, dim) and dim == triton.next_power_of_2(dim)
    result = torch.empty((1, groups, rows), dtype=x.dtype, device=x.device)
    # One output row per CTA keeps register use low and exposes enough
    # independent weight loads for single-token decode.
    _wo_a_bf16_gemv_kernel[(rows, groups)](
        x,
        weight,
        result,
        rows,
        dim,
        1,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return result


@triton.jit
def _wo_a_partial(X, W, P, M: tl.constexpr, SX: tl.constexpr):
    tile, group, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = tl.arange(0, 16)
    n = tile * 64 + tl.arange(0, 64)
    k = split * 512 + tl.arange(0, 128)
    acc = tl.zeros((16, 64), tl.float32)
    for i in range(4):
        offsets = k + i * 128
        x = tl.load(
            X + m[:, None] * SX + group * 4096 + offsets[None, :], m[:, None] < M, 0
        )
        w = tl.load(W + (group * 1024 + n[None, :]) * 4096 + offsets[:, None])
        acc += tl.dot(x, w)
    tl.store(
        P + ((split * M + m[:, None]) * 2 + group) * 1024 + n[None, :],
        acc,
        m[:, None] < M,
    )


@triton.jit
def _wo_a_reduce(P, Y, E: tl.constexpr):
    i = tl.program_id(0) * 256 + tl.arange(0, 256)
    split = tl.arange(0, 8)
    values = tl.load(P + split[:, None] * E + i[None, :], i[None, :] < E, 0)
    tl.store(Y + i, tl.sum(values, 0), i < E)


def wo_a_bf16_small_batch(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Compute ``einsum('tgd,grd->tgr', x, weight)`` for the TP4 WO-A shape.
    Partial sums stay in FP32 until the final BF16, token-major store."""
    m = x.shape[0]
    assert 2 <= m <= 8 and x.shape[1:] == (2, 4096)
    assert weight.shape == (2, 1024, 4096) and weight.is_contiguous()
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) >= 8192
    result = torch.empty((m, 2, 1024), dtype=x.dtype, device=x.device)
    partial = torch.empty((8, m, 2, 1024), dtype=torch.float32, device=x.device)
    _wo_a_partial[(16, 2, 8)](
        x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3
    )
    _wo_a_reduce[(triton.cdiv(m * 2048, 256),)](partial, result, m * 2048, num_warps=4)
    return result


@triton.jit
def _wo_a_reduce_quant(P, Q, S, M: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    i = tile * 256 + tl.arange(0, 256)
    split = tl.arange(0, 8)
    v = tl.load(P + split[:, None] * (M * 2048) + row * 2048 + i[None, :])
    y = tl.sum(v, 0).to(tl.bfloat16).to(tl.float32).reshape((8, 32))
    amax = tl.max(tl.abs(y), 1)
    sf, inv = ue8m0_scale(amax)
    quant = tl.minimum(tl.maximum(y * inv[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Q + row * 2048 + i, quant.reshape((256,)))
    col = tile * 8 + tl.arange(0, 8)
    off = (col // 4) * 512 + row * 16 + col % 4
    tl.store(S + off, sf.to(tl.uint8))
    # Zero only padding rows; valid scale bytes have disjoint writers above.
    for z in tl.static_range(triton.cdiv(8192, M * 8 * 256)):
        s = (row * 8 + tile) * 256 + tl.arange(0, 256) + z * (M * 8 * 256)
        sr = (s % 512) // 16 + ((s % 16) // 4) * 32
        tl.store(S + s, 0, (s < 8192) & (sr >= M))


def _quantize_partial(p):
    m = p.shape[1]
    q = torch.empty((m, 2048), device=p.device, dtype=torch.float8_e4m3fn)
    s = torch.empty(8192, device=p.device, dtype=torch.uint8)
    _wo_a_reduce_quant[(m, 8)](p, q, s, m, num_warps=4)
    return q, s


def wo_a_bf16_small_batch_mxfp8(x: torch.Tensor, weight: torch.Tensor):
    """WO-A with BF16 rounding followed by FlashInfer-compatible MXFP8 quantization."""
    m = x.shape[0]
    assert 2 <= m <= 8 and x.shape[1:] == (2, 4096)
    assert x.dtype == weight.dtype == torch.bfloat16
    assert weight.shape == (2, 1024, 4096) and weight.is_contiguous()
    assert x.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and x.stride(1) == 4096 and x.stride(0) >= 8192
    partial = torch.empty((8, m, 2, 1024), dtype=torch.float32, device=x.device)
    _wo_a_partial[(16, 2, 8)](
        x, weight, partial, m, x.stride(0), num_warps=4, num_stages=3
    )
    return _quantize_partial(partial)


# Single M-tile BF16 batched decode GEMM (T <= BM): BM=128, BN=128, BK=64,
# 8 warps, 3 stages; the weight [G, R, D] streams once per call.
SAIL_WO_A_BMM_CONFIG = {
    "BM": 128,
    "BN": 128,
    "BK": 64,
    "num_warps": 8,
    "num_stages": 3,
}


@triton.jit
def _wo_a_bf16_bmm_decode_kernel(
    O,
    W,
    Y,
    T,
    G: tl.constexpr,
    R: tl.constexpr,
    D: tl.constexpr,
    stride_ot,
    stride_og,
    stride_wg,
    stride_yt,
    stride_yg,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    g = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < T
    o_ptrs = O + g * stride_og + offs_m[:, None] * stride_ot + offs_k[None, :]
    # W is [G, R, D] row-major (NT): B tile is [BK, BN] with K contiguous.
    w_ptrs = W + g * stride_wg + offs_k[:, None] + offs_n[None, :] * D
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, D, BK):
        a = tl.load(o_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs)
        acc = tl.dot(a, w, acc)
        o_ptrs += BK
        w_ptrs += BK
    y_ptrs = Y + g * stride_yg + offs_m[:, None] * stride_yt + offs_n[None, :]
    tl.store(y_ptrs, acc.to(tl.bfloat16), mask=mask_m[:, None])


def wo_a_bf16_bmm_bf16_sail(
    x: torch.Tensor, weight: torch.Tensor, *, config: dict = SAIL_WO_A_BMM_CONFIG
) -> torch.Tensor:
    """SAIL token-major ``einsum('tgd,grd->tgr', x, weight)`` for decode batches.

    ``x`` is a [T, G, D] BF16 view (strided over G is allowed), ``weight`` is a
    contiguous [G, R, D] BF16 tensor. The output is contiguous [T, G, R], so no
    acBLAS split-k reduction and no permute copy follow the GEMM.
    """
    assert x.ndim == weight.ndim == 3
    T, G, D = x.shape
    assert weight.shape[0] == G and weight.shape[2] == D
    R = weight.shape[1]
    assert x.dtype == weight.dtype == torch.bfloat16
    assert x.is_cuda and weight.is_cuda and x.device == weight.device
    assert x.stride(2) == 1 and weight.is_contiguous()
    BM = int(config["BM"])
    BN = int(config["BN"])
    BK = int(config["BK"])
    assert D % BK == 0 and R % BN == 0 and BM >= 16 and BN >= 16
    out = torch.empty((T, G, R), dtype=x.dtype, device=x.device)
    grid = (R // BN, triton.cdiv(T, BM), G)
    _wo_a_bf16_bmm_decode_kernel[grid](
        x,
        weight,
        out,
        T,
        G=G,
        R=R,
        D=D,
        stride_ot=x.stride(0),
        stride_og=x.stride(1),
        stride_wg=weight.stride(0),
        stride_yt=out.stride(0),
        stride_yg=out.stride(1),
        BM=BM,
        BN=BN,
        BK=BK,
        num_warps=int(config["num_warps"]),
        num_stages=int(config["num_stages"]),
    )
    return out

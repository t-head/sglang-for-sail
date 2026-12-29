"""Sinian 12-bit PRMT-LUT8 TensorCore BF16 Dense GEMM Operator Library.

Standalone, framework-agnostic API (zero ``sglang.srt`` imports):
  - ``PackedBF16_12Bit``: Immutable container for 12-bit packed BF16 weights.
  - ``supports_dense_shape(n, k)``: Shape contract (``K % 256 == 0``, ``N % 16 == 0``).
  - ``pack_dense(weight)``: Accuracy-gated 12-bit packing with automatic 64/128-row pad.
  - ``unpack_dense(packed)``: Fast GPU unpack back to BF16.
  - ``gemm_bf16_w12bit(x, packed, bias=None, out=None)``: On-chip PRMT-LUT8 MMA GEMM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from ..jit import csrc_path, load_cuda_extension

# Strict per-tensor accuracy gate (>30-100x tighter than BF16 machine epsilon ~4e-3).
DEFAULT_MAX_REL_L2_ERR = 1e-4
DEFAULT_MAX_ABS_DROP_ERR = 1e-3

_CU_PATH = csrc_path("gemm", "bf16_12bit_dense.cu")


@torch.no_grad()
def verify_12bit_accuracy(
    weight: torch.Tensor,
    *,
    max_rel_l2: float = DEFAULT_MAX_REL_L2_ERR,
    max_abs_drop: float = DEFAULT_MAX_ABS_DROP_ERR,
) -> bool:
    """Verify per-16-row-tile exact-0 8-entry exponent LUT error stays within gates."""
    if (
        weight is None
        or weight.dtype != torch.bfloat16
        or weight.ndim < 2
        or weight.numel() == 0
        or weight.shape[-1] <= 0
    ):
        return False
    w2d = weight.contiguous().view(-1, weight.shape[-1])
    n, k = int(w2d.shape[0]), int(w2d.shape[1])
    if n <= 0 or k <= 0 or (n & 15) != 0 or (k & 31) != 0:
        return False
    # Cap per-chunk elements to <= 16M (~200 MiB temp VRAM peak even for huge K).
    chunk_tiles = max(1, min(512, (16 * 1024 * 1024) // max(1, 16 * k)))
    total_tiles = n // 16
    dev = w2d.device
    sq_drop_t = torch.zeros((), dtype=torch.float64, device=dev)
    sq_tot_t = torch.zeros((), dtype=torch.float64, device=dev)
    max_drop_t = torch.zeros((), dtype=torch.float32, device=dev)
    has_nonfinite_t = torch.zeros((), dtype=torch.bool, device=dev)
    for t0 in range(0, total_tiles, chunk_tiles):
        t1 = min(total_tiles, t0 + chunk_tiles)
        sub = w2d[t0 * 16 : t1 * 16]
        u16 = sub.view(torch.uint16).to(torch.int32)
        exp7 = ((u16 >> 8) & 0x7F).view(t1 - t0, 16 * k)
        e_max = exp7.max(dim=1, keepdim=True).values
        need_zero = (exp7 < (e_max - 7)).any(dim=1, keepdim=True)
        in_lut = torch.where(
            need_zero,
            (exp7 == 0) | (exp7 >= (e_max - 6)),
            exp7 >= (e_max - 7),
        )
        sub_f = sub.float()
        has_nonfinite_t |= ~torch.isfinite(sub_f).all()
        # Promote to FP64 before squaring so tiny finite BF16 values (~2**-80)
        # cannot underflow sq_tot to 0 and bypass the relative-L2 gate.
        sq_tot_t += sub_f.to(torch.float64).pow(2).sum()
        out_mask = ~in_lut.view_as(sub)
        dropped_abs = torch.where(out_mask, sub_f.abs(), sub_f.new_zeros(()))
        max_drop_t = torch.maximum(max_drop_t, dropped_abs.max())
        sq_drop_t += dropped_abs.to(torch.float64).pow(2).sum()
    if bool(has_nonfinite_t.item()):
        return False
    sq_tot = float(sq_tot_t.item())
    sq_drop = float(sq_drop_t.item())
    max_drop = float(max_drop_t.item())
    if sq_tot <= 0.0:
        return True
    rel_l2 = (sq_drop / sq_tot) ** 0.5
    return rel_l2 <= max_rel_l2 and max_drop <= max_abs_drop


# Unused 1-element placeholder passed to CUDA when Split-K is disabled (sk == 1).
# Never read or written by the kernel, so sharing per-device is race-free and CG-safe.
_SK_DUMMY_BUFS: dict[torch.device, torch.Tensor] = {}


@dataclass(frozen=True)
class PackedBF16_12Bit:
    """12-bit PRMT-LUT8 packed representation of a 2D BF16 weight matrix ``[N, K]``."""

    lo: torch.Tensor
    hi: torch.Tensor
    luts: torch.Tensor
    n: int
    k: int
    n_pad: int

    @property
    def device(self) -> torch.device:
        return self.lo.device

    @property
    def nbytes(self) -> int:
        return (
            self.lo.numel() * self.lo.element_size()
            + self.hi.numel() * self.hi.element_size()
            + self.luts.numel() * self.luts.element_size()
        )


def _get_dense_mod():
    return load_cuda_extension("bf16_12bit_dense", _CU_PATH)


def _row_align(n: int) -> int:
    # M > 32 BM=64 tile requires N % 128 == 0; narrower matrices use 64-row tiles.
    return 128 if n >= 16384 else 64


def _k_stages_for_splitk(k: int) -> int:
    return (k // 256) if (k % 256 == 0) else (k // 128)


def supports_dense_shape(n: int, k: int) -> bool:
    """Return True if ``(N, K)`` is eligible for 12-bit BF16 dense GEMM.

    Requires ``K >= 2048`` (``K % 256 == 0`` for the high-throughput ``BK=256``
    pipeline; ``K % 128 == 0`` remains available in the kernel via
    ``pack_dense(..., allow_small_shape=True)``) and ``N >= 2048``
    (``N % 16 == 0`` via transparent 64/128-row padding).
    """
    if not (
        k >= 2048
        and (k % 256 == 0)
        and n >= 2048
        and (n % 16 == 0)
        and (n * k >= 12_000_000)
    ):
        return False
    align = _row_align(n)
    n_pad = ((n + align - 1) // align) * align
    # Narrow-N, deep-K projections rely on balanced Split-K=4 to saturate 39 SMs;
    # skip shapes whose K-stage count is not a multiple of 4 so they stay on BF16.
    if n_pad <= 5120 and k >= 2 * n_pad and (_k_stages_for_splitk(k) % 4 != 0):
        return False
    return True


def max_dense_batch(n: int, k: int, *, has_bias: bool = False) -> int:
    """Zero-regression decode batch upper bound by matrix size."""
    if n >= 32768:
        return 64
    if has_bias:
        return 16
    if n * k >= 24_000_000:
        return 32
    return 16


def _should_use_splitk(m: int, n_pad: int, k: int) -> bool:
    return (
        m <= 32
        and n_pad <= 5120
        and k >= 2 * n_pad
        and (_k_stages_for_splitk(k) % 4 == 0)
    )


def _get_sk_dummy_buf(device: torch.device) -> Optional[torch.Tensor]:
    buf = _SK_DUMMY_BUFS.get(device)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = torch.empty((1,), dtype=torch.float32, device=device)
        _SK_DUMMY_BUFS[device] = buf
    return buf


def _ensure_scratch_buffers(n_pad: int, k: int, device: torch.device) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    _get_sk_dummy_buf(device)


@torch.no_grad()
def pack_dense(
    weight: torch.Tensor,
    *,
    check_accuracy: bool = True,
    max_rel_l2: float = DEFAULT_MAX_REL_L2_ERR,
    max_abs_drop: float = DEFAULT_MAX_ABS_DROP_ERR,
    allow_small_shape: bool = False,
) -> Optional[PackedBF16_12Bit]:
    """Pack a 2D CUDA BF16 weight ``[N, K]`` into 12-bit PRMT-LUT8 format.

    Returns ``None`` if the extension is unavailable, the shape is ineligible,
    or the tensor fails the per-tensor GPU accuracy gate.
    """
    if (
        weight is None
        or not weight.is_cuda
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
    ):
        return None
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if n <= 0 or k <= 0:
        return None
    if allow_small_shape:
        if (n & 15) != 0 or (k & 31) != 0:
            return None
    elif not supports_dense_shape(n, k):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    mod = _get_dense_mod()
    if mod is None:
        return None

    w_c = weight.data.contiguous()
    if check_accuracy and not verify_12bit_accuracy(
        w_c, max_rel_l2=max_rel_l2, max_abs_drop=max_abs_drop
    ):
        return None

    align = _row_align(n) if (not allow_small_shape or n >= 64) else 16
    n_pad = ((n + align - 1) // align) * align
    w_pack = F.pad(w_c, (0, 0, 0, n_pad - n)).contiguous() if n_pad > n else w_c
    lo, hi, luts = mod.pack_plain_12bit_cuda(w_pack)
    _ensure_scratch_buffers(n_pad, k, weight.device)
    return PackedBF16_12Bit(lo=lo, hi=hi, luts=luts, n=n, k=k, n_pad=n_pad)


@torch.no_grad()
def unpack_dense(packed: PackedBF16_12Bit) -> torch.Tensor:
    """Unpack a ``PackedBF16_12Bit`` back into a contiguous ``[N, K]`` BF16 tensor."""
    mod = _get_dense_mod()
    if mod is None:
        raise RuntimeError("sinian_ops bf16_12bit_dense CUDA extension is unavailable")
    dst = torch.empty(
        (packed.n_pad, packed.k), dtype=torch.bfloat16, device=packed.device
    )
    mod.unpack_plain_to_bf16_cuda(packed.lo, packed.hi, packed.luts, dst)
    return dst if packed.n_pad == packed.n else dst[: packed.n].contiguous()


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int]:
    if t.numel() == 0:
        ptr = t.data_ptr()
        return (ptr, ptr)
    elem = t.element_size()
    min_off = 0
    max_off = 0
    for size, stride in zip(t.shape, t.stride()):
        if size <= 1:
            continue
        delta = (size - 1) * stride
        if delta < 0:
            min_off += delta
        else:
            max_off += delta
    base = t.data_ptr()
    return (base + min_off * elem, base + (max_off + 1) * elem)


def _tensors_overlap(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.device != b.device or a.numel() == 0 or b.numel() == 0:
        return False
    a_lo, a_hi = _tensor_byte_span(a)
    b_lo, b_hi = _tensor_byte_span(b)
    return a_lo < b_hi and b_lo < a_hi


def gemm_bf16_w12bit(
    x: torch.Tensor,
    packed: PackedBF16_12Bit,
    *,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Compute ``x @ W.T (+ bias)`` using on-chip PRMT-LUT8 12-bit decompression.

    Accepts 2D or ND ``x`` (``[..., K]``) and optional 1D ``bias`` (``[N]``).
    Returns ``None`` if the batch/shape falls outside the active decode regime
    so callers can fall back cleanly to native BF16 GEMM.
    """
    if (
        x.ndim < 1
        or packed.n <= 0
        or packed.k <= 0
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.requires_grad
        or x.device != packed.device
        or x.shape[-1] != packed.k
    ):
        return None
    orig_shape = x.shape
    expected_out_shape = (*orig_shape[:-1], packed.n)
    if bias is not None and (
        bias.requires_grad
        or bias.ndim != 1
        or bias.shape[0] != packed.n
        or bias.device != x.device
    ):
        return None
    if out is not None:
        if (
            _tensors_overlap(out, packed.lo)
            or _tensors_overlap(out, packed.hi)
            or _tensors_overlap(out, packed.luts)
        ):
            raise ValueError(
                "gemm_bf16_w12bit: `out` must not overlap packed weight buffers "
                "(lo, hi, luts)"
            )
        if (
            out.requires_grad
            or out.device != x.device
            or out.dtype != torch.bfloat16
            or tuple(out.shape) != expected_out_shape
        ):
            return None
    m = x.numel() // packed.k
    n, n_pad, k = packed.n, packed.n_pad, packed.k
    if m < 1 or m > max_dense_batch(n, k, has_bias=(bias is not None)):
        return None
    # Enforce CUDA kernel alignment invariants (protects allow_small_shape=True callers).
    if (k % 128) != 0 or (n_pad % 64) != 0 or (m > 32 and (n_pad % 128) != 0):
        return None

    mod = _get_dense_mod()
    if mod is None:
        return None

    sk = 4 if _should_use_splitk(m, n_pad, k) else 1
    if sk > 1:
        # Invocation-owned scratch buffer: 100% stream-safe and captured natively
        # inside PyTorch's private CUDA Graph memory pool.
        part = torch.empty((sk * m * n_pad,), dtype=torch.float32, device=x.device)
    else:
        part = _get_sk_dummy_buf(x.device)
        if part is None:
            return None

    x2d = x.reshape(m, k).contiguous()
    if x2d.data_ptr() % 16 != 0:
        x2d = x2d.clone()
    if (
        out is not None
        and n_pad == n
        and out.ndim == 2
        and out.shape == (m, n)
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
        and out.data_ptr() % 16 == 0
        and not _tensors_overlap(out, x2d)
        and (bias is None or not _tensors_overlap(out, bias))
    ):
        dst = out
    else:
        dst = torch.empty((m, n_pad), dtype=torch.bfloat16, device=x.device)

    mod.dense_12bit_generic_cuda(x2d, packed.lo, packed.hi, packed.luts, part, dst, sk)
    if out is not None and dst is not out and bias is None:
        out.copy_(dst[:, :n].reshape(out.shape))
        return out
    res2d = dst if n_pad == n else dst[:, :n].contiguous()
    if bias is not None:
        res2d.add_(bias.to(torch.bfloat16) if bias.dtype != torch.bfloat16 else bias)
    if out is not None:
        if dst is not out:
            out.copy_(res2d.view_as(out))
        return out
    return res2d.view(*orig_shape[:-1], n)

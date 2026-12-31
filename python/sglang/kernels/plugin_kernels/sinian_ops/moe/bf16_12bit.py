"""Sinian 12-bit PRMT-LUT8 TensorCore BF16 MoE Operator Library.

Standalone, framework-agnostic API (zero ``sglang.srt`` imports):
  - ``PackedMoeBF16_12Bit``: Immutable container for 12-bit packed MoE ``(W13, W2)``.
  - ``supports_moe_shape(E, I, H)``: Model-agnostic shape contract.
  - ``pack_moe(w13, w2)``: Accuracy-gated 12-bit MoE weight packing.
  - ``unpack_moe(packed, scratch=None)``: Fast GPU unpack for large-M prefill fallback.
  - ``moe_bf16_w12bit(...)``: Generalized align + fused G1_SiLU + AIU G2 + reduce.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from ..gemm.bf16_12bit import (
    DEFAULT_MAX_ABS_DROP_ERR,
    DEFAULT_MAX_REL_L2_ERR,
    _tensors_overlap,
    verify_12bit_accuracy,
)
from ..jit import csrc_path, load_cuda_extension

_CU_PATH = csrc_path("moe", "bf16_12bit_moe.cu")

# Bandwidth-bound decode / medium-prefill upper bound (BM=16 M<=128, BM=32 M<=512).
MAX_12BIT_MOE_TOKENS = 512


@dataclass(frozen=True)
class PackedMoeBF16_12Bit:
    """12-bit PRMT-LUT8 packed representation of MoE ``W13 [E, 2*I, H]`` & ``W2 [E, H, I]``."""

    w1_lo: torch.Tensor
    w1_hi: torch.Tensor
    w1_luts: torch.Tensor
    w2_lo: torch.Tensor
    w2_hi: torch.Tensor
    w2_luts: torch.Tensor
    num_experts: int
    inter_dim: int
    hidden_size: int

    @property
    def device(self) -> torch.device:
        return self.w1_lo.device

    @property
    def w13_shape(self) -> tuple[int, int, int]:
        return (self.num_experts, 2 * self.inter_dim, self.hidden_size)

    @property
    def w2_shape(self) -> tuple[int, int, int]:
        return (self.num_experts, self.hidden_size, self.inter_dim)

    @property
    def nbytes(self) -> int:
        tensors = (
            self.w1_lo,
            self.w1_hi,
            self.w1_luts,
            self.w2_lo,
            self.w2_hi,
            self.w2_luts,
        )
        return sum(t.numel() * t.element_size() for t in tensors)


def _get_moe_mod():
    return load_cuda_extension("bf16_12bit_moe", _CU_PATH)


def supports_moe_shape(num_experts: int, inter_dim: int, hidden_size: int) -> bool:
    """Return True if ``(E, I, H)`` satisfies the generalized 12-bit MoE contract."""
    return (
        1 <= num_experts <= 4096
        and hidden_size >= 256
        and (hidden_size % 256 == 0)
        and inter_dim >= 128
        and (inter_dim % 128 == 0)
    )


def _overlaps_packed_moe(t: torch.Tensor, packed: PackedMoeBF16_12Bit) -> bool:
    return any(
        _tensors_overlap(t, buf)
        for buf in (
            packed.w1_lo,
            packed.w1_hi,
            packed.w1_luts,
            packed.w2_lo,
            packed.w2_hi,
            packed.w2_luts,
        )
    )


@torch.no_grad()
def pack_moe(
    w13: torch.Tensor,
    w2: torch.Tensor,
    *,
    check_accuracy: bool = True,
    max_rel_l2: float = DEFAULT_MAX_REL_L2_ERR,
    max_abs_drop: float = DEFAULT_MAX_ABS_DROP_ERR,
) -> Optional[PackedMoeBF16_12Bit]:
    """Pack 3D CUDA BF16 MoE weights ``w13 [E, 2*I, H]`` & ``w2 [E, H, I]``."""
    if (
        w13 is None
        or w2 is None
        or not w13.is_cuda
        or not w2.is_cuda
        or w13.device != w2.device
        or w13.ndim != 3
        or w2.ndim != 3
        or w13.dtype != torch.bfloat16
        or w2.dtype != torch.bfloat16
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    num_experts, n13, hidden_size = (
        int(w13.shape[0]),
        int(w13.shape[1]),
        int(w13.shape[2]),
    )
    if n13 % 2 != 0:
        return None
    inter_dim = n13 // 2
    if tuple(w2.shape) != (num_experts, hidden_size, inter_dim):
        return None
    if not supports_moe_shape(num_experts, inter_dim, hidden_size):
        return None

    mod = _get_moe_mod()
    if mod is None:
        return None

    w13_c = w13.data.contiguous()
    w2_c = w2.data.contiguous()
    if check_accuracy and not (
        verify_12bit_accuracy(w13_c, max_rel_l2=max_rel_l2, max_abs_drop=max_abs_drop)
        and verify_12bit_accuracy(
            w2_c, max_rel_l2=max_rel_l2, max_abs_drop=max_abs_drop
        )
    ):
        return None

    w1_lo, w1_hi, w1_luts = mod.pack_moe_w1_12bit_inter_cuda(w13_c)
    w2_lo, w2_hi, w2_luts = mod.pack_moe_w2_12bit_cuda(w2_c)
    return PackedMoeBF16_12Bit(
        w1_lo=w1_lo,
        w1_hi=w1_hi,
        w1_luts=w1_luts,
        w2_lo=w2_lo,
        w2_hi=w2_hi,
        w2_luts=w2_luts,
        num_experts=num_experts,
        inter_dim=inter_dim,
        hidden_size=hidden_size,
    )


def _validate_unpack_dst(
    dst: torch.Tensor,
    packed: PackedMoeBF16_12Bit,
    expected_shape: tuple[int, int, int],
    device: torch.device,
    name: str,
) -> None:
    if (
        not dst.is_cuda
        or dst.device != device
        or dst.dtype != torch.bfloat16
        or dst.requires_grad
        or tuple(dst.shape) != expected_shape
        or not dst.is_contiguous()
        or (dst.data_ptr() % 16) != 0
    ):
        raise ValueError(
            f"{name} must be a non-grad contiguous 16B-aligned CUDA BF16 "
            f"tensor on {device} with shape {expected_shape}"
        )
    if _overlaps_packed_moe(dst, packed):
        raise ValueError(f"{name} must not overlap packed MoE weight buffers")


@torch.no_grad()
def unpack_moe(
    packed: PackedMoeBF16_12Bit,
    *,
    w13_dst: Optional[torch.Tensor] = None,
    w2_dst: Optional[torch.Tensor] = None,
    unpack_w13: bool = True,
    unpack_w2: bool = True,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Unpack ``PackedMoeBF16_12Bit`` back into BF16 ``(w13, w2)`` tensors."""
    mod = _get_moe_mod()
    if mod is None:
        raise RuntimeError("sinian_ops bf16_12bit_moe CUDA extension is unavailable")
    if (
        unpack_w13
        and unpack_w2
        and w13_dst is not None
        and w2_dst is not None
        and _tensors_overlap(w13_dst, w2_dst)
    ):
        raise ValueError("unpack_moe: w13_dst and w2_dst must not overlap")
    out_w13: Optional[torch.Tensor] = None
    out_w2: Optional[torch.Tensor] = None
    if unpack_w13:
        if w13_dst is None:
            out_w13 = torch.empty(
                packed.w13_shape, dtype=torch.bfloat16, device=packed.device
            )
        else:
            _validate_unpack_dst(
                w13_dst, packed, packed.w13_shape, packed.device, "w13_dst"
            )
            out_w13 = w13_dst
        mod.unpack_moe_w1_inter_to_bf16_cuda(
            packed.w1_lo, packed.w1_hi, packed.w1_luts, out_w13
        )
    if unpack_w2:
        if w2_dst is None:
            out_w2 = torch.empty(
                packed.w2_shape, dtype=torch.bfloat16, device=packed.device
            )
        else:
            _validate_unpack_dst(
                w2_dst, packed, packed.w2_shape, packed.device, "w2_dst"
            )
            out_w2 = w2_dst
        mod.unpack_moe_w2_to_bf16_cuda(
            packed.w2_lo, packed.w2_hi, packed.w2_luts, out_w2
        )
    return out_w13, out_w2


def moe_bf16_w12bit(
    x: torch.Tensor,
    packed: PackedMoeBF16_12Bit,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    routed_scaling_factor: float = 1.0,
    apply_router_weight_on_input: bool = False,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Run generalized 12-bit PRMT-LUT8 gated-SiLU BF16 MoE forward.

    Handles arbitrary aligned ``(E, I, H, topk)``, EP masked/remote expert IDs
    (``< 0`` or ``>= E``), and ``routed_scaling_factor``. Returns ``None`` in
    compute-bound dense-expert regimes (``M > 512`` or ``M * topk > 16 * E``)
    so callers delegate cleanly to a standard BF16 MoE runner.
    """
    if (
        x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.device != packed.device
        or x.requires_grad
        or not topk_ids.is_cuda
        or not topk_weights.is_cuda
        or topk_ids.device != packed.device
        or topk_weights.device != packed.device
        or topk_ids.ndim != 2
        or topk_weights.ndim != 2
        or topk_weights.requires_grad
    ):
        return None
    m, hidden_size = int(x.shape[0]), int(x.shape[1])
    if hidden_size != packed.hidden_size or m < 1 or m > MAX_12BIT_MOE_TOKENS:
        return None
    if (
        tuple(topk_ids.shape) != tuple(topk_weights.shape)
        or int(topk_ids.shape[0]) != m
    ):
        return None
    topk = int(topk_ids.shape[1])
    if topk < 1 or m * topk > 16 * packed.num_experts:
        return None
    if out is not None:
        if (
            not out.is_cuda
            or out.device != x.device
            or out.dtype != torch.bfloat16
            or out.ndim != 2
            or tuple(out.shape) != (m, hidden_size)
            or out.requires_grad
        ):
            return None
        if _overlaps_packed_moe(out, packed):
            raise ValueError(
                "moe_bf16_w12bit: `out` must not overlap packed MoE weight buffers"
            )

    if apply_router_weight_on_input:
        if topk != 1:
            return None
        x_in = (x * topk_weights.to(x.dtype)).contiguous()
        tw_f32 = torch.ones_like(topk_weights, dtype=torch.float32)
    else:
        x_in = x.contiguous()
        tw_f32 = (
            topk_weights
            if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
            else topk_weights.to(torch.float32).contiguous()
        )
    if (x_in.data_ptr() % 16) != 0:
        x_in = x_in.clone(memory_format=torch.contiguous_format)
    tids_i32 = (
        topk_ids
        if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )

    mod = _get_moe_mod()
    if mod is None:
        return None

    can_write_out_directly = (
        out is not None
        and out.is_contiguous()
        and (out.data_ptr() % 16) == 0
        and not _tensors_overlap(out, x_in)
        and not _tensors_overlap(out, tids_i32)
        and not _tensors_overlap(out, tw_f32)
    )
    dst = (
        out
        if can_write_out_directly
        else torch.empty((m, hidden_size), dtype=torch.bfloat16, device=x.device)
    )
    mod.moe_12bit_forward_cuda(
        x_in,
        packed.w1_lo,
        packed.w1_hi,
        packed.w1_luts,
        packed.w2_lo,
        packed.w2_hi,
        packed.w2_luts,
        tids_i32,
        tw_f32,
        dst,
        packed.num_experts,
        packed.inter_dim,
        float(routed_scaling_factor),
    )
    if out is not None and dst is not out:
        out.copy_(dst)
        return out
    return dst

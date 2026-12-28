# SPDX-License-Identifier: Apache-2.0
"""SAIL DeepSelect wheel backend and FP32 fallback for DeepSeek-V4.1 top-k."""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.srt.utils.common import get_device_sm


@functools.cache
def wheel_available() -> bool:
    """Whether the precompiled SAIL DeepSelect wheel exposes its top-k entry.

    The JIT cannot build on SAIL (its cluster probe requires sm90), so the wheel
    is the DeepSelect backend there; every entry point below prefers it.
    """
    if not is_sail_runtime():
        return False
    try:
        from deep_select.interface import get_stride_requirement, topk
    except ImportError:
        return False
    return callable(topk) and callable(get_stride_requirement)


@functools.cache
def _wheel_stride_requirement() -> Tuple[int, int]:
    from deep_select.interface import get_stride_requirement

    return get_stride_requirement()


def is_sail_deep_select_supported() -> bool:
    """Use the wheel's requirements instead of the CUDA JIT architecture list.

    The SAIL backend requires SM89 or newer, BF16 index logits, and the
    precompiled wheel. The BF16 dtype resolver honors
    SGLANG_OPT_DSV41_BF16_INDEX_LOGITS, including its platform default when unset.
    """
    from sglang.kernels.ops.attention.dsv4.index_logits import index_logits_dtype

    return (
        get_device_sm() >= 89
        and index_logits_dtype() == torch.bfloat16
        and wheel_available()
    )


def supports_v900_topk(k: int, *, paged: bool = False) -> bool:
    """Both BF16 selectors accept 1..4096. Only the sparse path needs fused paging."""
    if not (0 < k <= 4096 and wheel_available()):
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    if not paged:
        return True
    from deep_select import interface

    return callable(getattr(interface, "topk_page_transform", None))


def aligned_bf16_width(width: int) -> int:
    """Pad the producer stride so the wheel can read its BF16 keys in place."""
    step = _wheel_stride_requirement()[0] // torch.bfloat16.itemsize
    return (width + step - 1) // step * step


def _wheel_scores(input: torch.Tensor) -> torch.Tensor:
    """Rows the wheel can read: it wants a row stride that is a multiple of its
    1024 B run, so pad when the tile does not fit."""
    # The wheel ranks bf16 only; rounding fp32 scores here would silently reorder
    # near-ties, so refuse them instead of converting.
    if input.dtype != torch.bfloat16:
        raise TypeError(
            f"the SAIL DeepSelect wheel ranks bf16 scores only, got {input.dtype}; "
            "produce bf16 index logits or rank fp32 on the top-k v2 kernel"
        )
    run_bytes = _wheel_stride_requirement()[0]
    if (
        input.stride(-1) == 1
        and input.stride(0) * input.element_size() % run_bytes == 0
    ):
        return input
    width = input.shape[1]
    padded = aligned_bf16_width(width)
    buf = torch.empty((input.shape[0], padded), dtype=input.dtype, device=input.device)
    buf[:, :width] = input
    return buf[:, :width]


def _wheel_topk(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool,
    end: Optional[torch.Tensor],
    sorted_index: bool,
    output_idx: Optional[torch.Tensor],
    output_idx_offset: Optional[torch.Tensor],
    idx_oob_fill_value: int,
    return_value: bool,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    from deep_select.interface import topk as wheel_topk

    scores = _wheel_scores(input)
    if end is not None:
        end = end.reshape(-1).to(torch.int32)
        if end.stride(0) != 1:
            end = end.contiguous()
    # A padded view can meet the wheel's row alignment even when k does not.
    # Preserve the temporary for incompatible layouts and aliased inputs.
    output_alignment = _wheel_stride_requirement()[1]
    direct = (
        output_idx is not None
        and output_idx.shape == (scores.shape[0], topk)
        and output_idx.device == scores.device
        and output_idx.dtype == torch.int32
        and output_idx.stride(1) == 1
        and output_idx.stride(0) >= topk
        and output_idx.stride(0) * output_idx.element_size() % output_alignment == 0
        and not any(
            torch._C._overlaps(output_idx, src)
            for src in (scores, end, output_idx_offset)
            if src is not None
        )
    )
    values, indices = wheel_topk(
        scores,
        topk,
        sorted=sorted,
        end=end,
        indices_type=torch.int32,
        sorted_index=sorted_index,
        output_idx=output_idx if direct else None,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=idx_oob_fill_value,
        return_value=return_value,
    )
    if output_idx is not None and not direct:
        output_idx.copy_(indices)
        indices = output_idx
    return values, indices


# TODO: Remove this fallback once all supported SAIL wheels expose topk_page_transform.
def _wheel_page_transform(
    input: torch.Tensor,
    topk: int,
    *,
    page_table: torch.Tensor,
    page_size: int,
    end: Optional[torch.Tensor],
    sorted_index: bool,
    output_idx: Optional[torch.Tensor],
    idx_oob_fill_value: int,
) -> torch.Tensor:
    from deep_select.interface import topk as wheel_topk

    scores = _wheel_scores(input)
    if end is not None:
        end = end.reshape(-1).to(torch.int32)
        if end.stride(0) != 1:
            end = end.contiguous()
    _, raw = wheel_topk(
        scores,
        topk,
        sorted=False,
        end=end,
        indices_type=torch.int32,
        sorted_index=sorted_index,
        output_idx=None,
        output_idx_offset=None,
        idx_oob_fill_value=-1,
        return_value=False,
    )
    if (
        raw.is_cuda
        and raw.ndim == page_table.ndim == 2
        and raw.shape[0] == page_table.shape[0]
        and raw.device == page_table.device
        and raw.stride(1) == page_table.stride(1) == 1
        and page_size > 0
        and (
            output_idx is None
            or (
                output_idx.shape == raw.shape
                and output_idx.device == raw.device
                and output_idx.dtype == torch.int32
                and output_idx.stride(1) == 1
            )
        )
    ):
        from sglang.kernels.ops.attention.deep_select_slots import _map_topk_slots

        if output_idx is None:
            output_idx = torch.empty_like(raw)
        return _map_topk_slots(
            raw, page_table, page_size, output_idx, idx_oob_fill_value
        )
    valid = raw >= 0
    cols = raw.clamp_min(0).to(torch.int64)
    slots = page_table.gather(1, cols // page_size) * page_size + cols % page_size
    result = torch.where(valid, slots, torch.full_like(slots, idx_oob_fill_value)).to(
        torch.int32
    )
    if output_idx is not None:
        output_idx.copy_(result)
        return output_idx
    return result


def sail_topk(
    input: torch.Tensor,
    topk: int,
    *,
    sorted: bool = False,
    begin: Optional[torch.Tensor] = None,
    end: Optional[torch.Tensor] = None,
    indices_type: torch.dtype = torch.int32,
    sorted_index: bool = False,
    hint: Optional[torch.Tensor] = None,
    output_idx: Optional[torch.Tensor] = None,
    output_idx_offset: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = 2147483647,
    value_oob_fill_value: float = float("-inf"),
    return_value: bool = False,
    abort_when_nan_found: bool = False,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Dispatch DeepSelect ``topk`` on SAIL (wheel or exact FP32 fallback)."""
    assert hint is None, "hint is not supported"
    if wheel_available():
        if (
            begin is not None
            or indices_type != torch.int32
            or abort_when_nan_found
            or value_oob_fill_value != float("-inf")
        ):
            raise NotImplementedError(
                "the DeepSelect wheel supports no begin, non-int32 indices, "
                "NaN abort or a value fill"
            )
        return _wheel_topk(
            input,
            topk,
            sorted=sorted,
            end=end,
            sorted_index=sorted_index,
            output_idx=output_idx,
            output_idx_offset=output_idx_offset,
            idx_oob_fill_value=idx_oob_fill_value,
            return_value=return_value,
        )
    if (
        begin is not None
        or indices_type != torch.int32
        or return_value
        or sorted
        or sorted_index
        or abort_when_nan_found
        or value_oob_fill_value != float("-inf")
    ):
        raise NotImplementedError(
            "the DeepSelect fp32 fallback supports no begin, non-int32 "
            "indices or values"
        )
    from sglang.kernels.ops.attention.deep_select import _rank_fp32

    return _rank_fp32(
        input,
        topk,
        end=end,
        output_idx=output_idx,
        output_idx_offset=output_idx_offset,
        idx_oob_fill_value=idx_oob_fill_value,
    )


def sail_topk_page_transform(
    input: torch.Tensor,
    topk: int,
    *,
    page_table: torch.Tensor,
    page_size: int,
    end: Optional[torch.Tensor] = None,
    sorted_index: bool = False,
    output_idx: Optional[torch.Tensor] = None,
    idx_oob_fill_value: int = -1,
    abort_when_nan_found: bool = False,
) -> torch.Tensor:
    """Dispatch DeepSelect ``topk_page_transform`` on SAIL."""
    if wheel_available():
        from deep_select import interface as wheel

        fused = getattr(wheel, "topk_page_transform", None)
        if callable(fused) and input.dtype == torch.bfloat16:
            # Fused paging accepts arbitrary row strides and selects its own
            # aligned or radix implementation. Only plain topk needs padding.
            scores = input if input.stride(1) == 1 else input.contiguous()
            if end is not None:
                end = end.reshape(-1).to(torch.int32).contiguous()
            return fused(
                scores,
                topk,
                page_table=page_table,
                page_size=page_size,
                end=end,
                sorted_index=sorted_index,
                output_idx=output_idx,
                idx_oob_fill_value=idx_oob_fill_value,
                abort_when_nan_found=abort_when_nan_found,
            )
        if abort_when_nan_found:
            raise NotImplementedError("the DeepSelect wheel cannot abort on NaN")
        return _wheel_page_transform(
            input,
            topk,
            page_table=page_table,
            page_size=page_size,
            end=end,
            sorted_index=sorted_index,
            output_idx=output_idx,
            idx_oob_fill_value=idx_oob_fill_value,
        )
    if abort_when_nan_found or sorted_index:
        raise NotImplementedError(
            "the DeepSelect fp32 fallback cannot abort on NaN or sort indices"
        )
    from sglang.kernels.ops.attention.deep_select import _paged_fp32

    return _paged_fp32(
        input,
        topk,
        page_table=page_table,
        page_size=page_size,
        end=end,
        output_idx=output_idx,
        idx_oob_fill_value=idx_oob_fill_value,
    )

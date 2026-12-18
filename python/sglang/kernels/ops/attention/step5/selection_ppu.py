# SPDX-License-Identifier: Apache-2.0
"""Step5 region selection through the SAIL JIT radix selector.

The selector ranks only the live history prefix of each score row and writes the
current region into its last output slot, which is exactly what the portable
pack kernel consumes as its ``indices`` input. Scratch is caller-owned so graph
capture keeps fixed addresses.
"""

import functools
import logging
from typing import TYPE_CHECKING

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.step5 import is_ppu_device
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# Step5 compresses eight tokens per region and stores them in page-64 KV pages.
STEP5_SELECTOR_REGION_BLOCK = 8
STEP5_SELECTOR_PAGE_SIZE = 64
STEP5_SELECTOR_TOPK = 512
# use_fixed_radix() accepts unaligned FP32 score row strides only up to this
# width; its generic path requires the usual 1024-byte row-stride alignment.
STEP5_PPU_DEEPSELECT_MAX_WIDTH = 131072
# The selector streams above this width and needs a chunk-candidate workspace.
STEP5_SELECTOR_STREAMING_REGIONS = 16384


class Step5PpuSelectorWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    """Per-tile radix selector scratch, sized once by the selection tile.

    ``history`` doubles as the pack kernel's ``indices`` input: its row stride is
    the selector's output width, so slots [0, topk) hold the ranked history and
    slot topk holds the current region.
    """

    history: torch.Tensor  # [rows, 513] int32, selector output
    starts: torch.Tensor  # [rows, 513] int32, logical starts, unused by the pack step
    candidates: torch.Tensor  # [rows, 1, chunks * topk] int32, or one column
    empty_pages: torch.Tensor  # [1] int32, placeholder page table
    deepselect: bool = False


class _Step5PpuDeepSelectWorkspace(msgspec.Struct, frozen=True, kw_only=True):
    history: torch.Tensor  # [rows, 512] int32
    deepselect: bool = True


@functools.cache
def _load_ppu_deepselect():
    try:
        from deep_select import deep_select_ppu, topk
    except ImportError:
        return None
    if not callable(getattr(deep_select_ppu, "topk", None)):
        return None
    logging.getLogger(__name__).info("Step5 PPU DeepSelect FP32 selector enabled")
    return topk


@functools.cache
def _ppu_deepselect_max_width() -> int:
    from deep_select import deep_select_ppu

    # Older wheels only support unaligned FP32 rows through the default width.
    get_max_width = getattr(deep_select_ppu, "get_fixed_radix_max_width", None)
    return (
        int(get_max_width())
        if callable(get_max_width)
        else STEP5_PPU_DEEPSELECT_MAX_WIDTH
    )


@functools.cache
def _warn_deepselect_fallback(width: int) -> None:
    logging.getLogger(__name__).warning(
        "Step5 PPU DeepSelect score width %d exceeds the use_fixed_radix() "
        "fast-path limit %d; falling back to the SGLang JIT radix selector. "
        "The generic DeepSelect path requires 1024-byte-aligned FP32 score "
        "row strides and is not used here.",
        width,
        _ppu_deepselect_max_width(),
    )


def ppu_selector_chunks(width: int) -> int:
    return (width + STEP5_SELECTOR_STREAMING_REGIONS - 1) // (
        STEP5_SELECTOR_STREAMING_REGIONS
    )


def allocate_step5_ppu_selector_workspace(
    *, rows: int, width: int, device, allow_deepselect: bool = True
) -> Step5PpuSelectorWorkspace | _Step5PpuDeepSelectWorkspace:
    if rows <= 0 or width <= 0:
        raise ValueError("Step5 PPU selector requires positive rows and width")
    use_deepselect = (
        allow_deepselect
        and envs.SGLANG_SAIL_USE_DEEPSELECT.get()
        and width > STEP5_SELECTOR_TOPK
        and is_ppu_device(device)
        and torch.cuda.get_device_capability(device) == (8, 9)
        and _load_ppu_deepselect() is not None
    )
    if use_deepselect:
        if width > _ppu_deepselect_max_width():
            _warn_deepselect_fallback(width)
        else:
            return _Step5PpuDeepSelectWorkspace(
                history=torch.empty(
                    (rows, STEP5_SELECTOR_TOPK), dtype=torch.int32, device=device
                )
            )
    chunks = ppu_selector_chunks(width)
    return Step5PpuSelectorWorkspace(
        history=torch.empty((rows, 513), dtype=torch.int32, device=device),
        starts=torch.empty((rows, 513), dtype=torch.int32, device=device),
        candidates=torch.empty(
            (rows, 1, max(chunks, 1) * STEP5_SELECTOR_TOPK),
            dtype=torch.int32,
            device=device,
        ),
        empty_pages=torch.zeros(1, dtype=torch.int32, device=device),
    )


@cache_once
def _jit_step5_radix_module() -> "Module":
    return load_jit(
        "step5_dsa_radix_select",
        cuda_files=["step5_dsa/dsa_radix_selector.cuh"],
        cuda_wrappers=[("radix_select", "step5_dsa::radix_select")],
    )


@functools.cache
def _selector_op_available() -> bool:
    """Whether the JIT radix selector module can build on this machine."""
    try:
        _jit_step5_radix_module()
    except Exception:
        return False
    return True


def can_use_step5_selection_ppu(scores: torch.Tensor) -> bool:
    """Whether the PPU JIT radix selector is available on this score device."""
    return is_ppu_device(scores.device) and _selector_op_available()


def step5_select_regions_ppu(
    scores: torch.Tensor,
    *,
    history_lengths: torch.Tensor,
    workspace: Step5PpuSelectorWorkspace | _Step5PpuDeepSelectWorkspace,
) -> torch.Tensor:
    """Select the live history regions of each row into the workspace history.

    Returns the int32 [rows, 513] radix output, where slots [0, min(topk,
    history_lengths[row])) hold the selected region ids in an unspecified order and
    slot topk holds the current region. The set is stable across runs; the slot
    order is not, because the staging pass hands out slots with atomics. The
    caller still appends the current region and computes the packed addresses,
    because both need request-slot and causal-length metadata the selector does
    not read. DeepSelect writes [rows, 512] history IDs; short rows may use
    an empty selection because the pack kernel generates their IDs.
    """
    rows, width = scores.shape
    if rows > workspace.history.shape[0]:
        raise ValueError("Step5 PPU selector workspace is smaller than the tile")
    if (
        history_lengths.shape != (rows,)
        or history_lengths.dtype != torch.int32
        or history_lengths.device != scores.device
        or not history_lengths.is_contiguous()
    ):
        raise ValueError("Step5 PPU selector requires contiguous int32 history lengths")
    out = workspace.history[:rows]
    if isinstance(workspace, _Step5PpuDeepSelectWorkspace):
        _load_ppu_deepselect()(
            scores,
            STEP5_SELECTOR_TOPK,
            end=history_lengths,
            indices_type=torch.int32,
            output_idx=out,
            idx_oob_fill_value=-1,
            return_value=False,
            abort_when_nan_found=False,
        )
        return out
    starts = workspace.starts[:rows]
    candidates = workspace.candidates[:rows]
    # The selector reads block_table only when packing; the pack step below owns
    # the physical translation, so pass the placeholder page row.
    module = _jit_step5_radix_module()
    module.radix_select(
        scores.view(rows, 1, width),
        history_lengths,
        workspace.empty_pages,
        candidates,
        out.view(rows, 1, 513),
        starts.view(rows, 1, 513),
        STEP5_SELECTOR_REGION_BLOCK,
        STEP5_SELECTOR_PAGE_SIZE,
        STEP5_SELECTOR_TOPK,
        False,
    )
    return out


@cache_once
def _jit_step5_select_pack_module():
    return load_jit(
        "step5_select_pack",
        cuda_files=["step5_dsa/selection_pack.cuh"],
        cuda_wrappers=[("select_pack", "step5_dsa::select_and_pack")],
    )


@functools.lru_cache(maxsize=256)
def _bounded_pack_plan(rows, width, cus):
    # Match the fixed-radix CTA geometry: changing it changes which equal
    # scores survive a cutoff. Non-bounded and streaming routes keep DeepSelect.
    if width % 256 or width > 131072:
        return None
    if width in (1024, 2048, 4096):
        min_waves = 2 if width == 4096 else 8
        return (1, width) if rows >= min_waves * cus else None
    split_grid = (
        rows < cus
        or (rows * 4 < cus * 5 and width <= 98304)
        or (rows < 2 * cus and width <= 32768)
    )
    if not split_grid or width <= 16384:
        return None
    parts = 2
    while parts < 16 and parts * rows < 2 * cus and parts * 8192 <= width:
        parts *= 2
    while width > parts * 16384:
        parts *= 2
    segment = ((width + parts * 512 - 1) // (parts * 512)) * 512
    # The 12K register kernel has a distinct 384-thread tie order.
    return None if 8192 < segment <= 12288 else (parts, segment)


def try_select_and_pack(
    scores,
    history,
    positions,
    requests,
    region_ids,
    counts,
    mapping,
    packed,
    lengths,
    workspace,
):
    """Use the bounded PPU selector when its tie order and layout match."""
    if not isinstance(workspace, _Step5PpuDeepSelectWorkspace) or history is None:
        return False
    rows, width = scores.shape
    if (
        rows > workspace.history.shape[0]
        or scores.data_ptr() % 16
        or (packed is not None and mapping.dtype not in (torch.int32, torch.int64))
    ):
        return False
    plan = _bounded_pack_plan(
        rows,
        width,
        torch.cuda.get_device_properties(scores.device).multi_processor_count,
    )
    if plan is None or _ppu_deepselect_max_width() != 262144:
        return False
    parts, segment = plan
    candidates = (
        torch.empty((rows, parts, 512), device=scores.device, dtype=torch.int64)
        if parts > 1
        else workspace.history
    )
    try:
        module = _jit_step5_select_pack_module()
    except (RuntimeError, ImportError, OSError):
        return False
    module.select_pack(
        scores,
        history,
        positions,
        requests,
        region_ids,
        counts,
        mapping if packed is not None else counts,
        packed if packed is not None else counts,
        lengths if packed is not None else counts,
        candidates,
        parts,
        segment,
        packed.shape[-1] if packed is not None else 0,
    )
    return True

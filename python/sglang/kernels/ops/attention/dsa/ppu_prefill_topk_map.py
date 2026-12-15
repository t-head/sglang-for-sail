"""Rank-local physical mapping for PPU FP4 prefill."""

import torch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils import is_sail


@cache_once
def _map_kernel():
    return load_jit(
        "ppu_prefill_topk_map",
        "fixed",
        cuda_files=["dsa/ppu_fp4_indexer/prefill_map.cuh"],
        cuda_wrappers=[("run", "PPUPrefillTopKMap::run")],
    ).run


def try_map_raw(raw, owners, pages, output) -> bool:
    """Map gathered logical indices with each query's rank-local page table."""
    if not (
        raw.ndim == 2
        and raw.shape[1] == 2048
        and owners is not None
        and owners.shape == (raw.shape[0],)
        and pages is not None
        and pages.ndim == 2
        and pages.shape[0] > 0
        and pages.shape[1] > 0
        and pages.stride(1) == 1
        and output.shape == raw.shape
        and raw.is_contiguous()
        and owners.is_contiguous()
        and output.is_contiguous()
        and raw.is_cuda
        and is_sail()
        and torch.cuda.get_device_capability(raw.device) == (8, 9)
        and raw.device == owners.device == pages.device == output.device
        and raw.dtype == owners.dtype == pages.dtype == output.dtype == torch.int32
    ):
        return False
    _map_kernel()(raw, owners, pages, output)
    return True


def map_raw_in_chunks(raw, owners, pages, output) -> None:
    """Bound eager scratch and mask invalid rows and logical positions."""
    page_count, page_width = pages.shape
    if page_count == 0 or page_width == 0:
        output.fill_(-1)
        return
    for start in range(0, raw.shape[0], 128):
        end = start + 128
        local = raw[start:end]
        rows = owners[start:end, None]
        invalid = (local < 0) | (local >= page_width)
        invalid |= (rows < 0) | (rows >= page_count)
        slots = pages[
            rows.clamp(0, page_count - 1).long(),
            local.clamp(0, page_width - 1).long(),
        ]
        output[start:end].copy_(slots.masked_fill_(invalid, -1))

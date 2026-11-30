"""Rank-local physical mapping for PPU FP4 prefill."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _map_kernel():
    from sglang.kernels.jit.utils import load_jit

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
        and raw.device == owners.device == pages.device == output.device
        and raw.dtype == owners.dtype == pages.dtype == output.dtype == torch.int32
    ):
        return False
    _map_kernel()(raw, owners, pages, output)
    return True

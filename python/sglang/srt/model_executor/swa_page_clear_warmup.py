"""Warm the paged DSV4.1 SWA clear kernel on private mappings."""

import logging
import time

import torch

logger = logging.getLogger(__name__)


def private_swa_inputs(page_size, dtype, *, contiguous, device):
    # One full block and a tail exercise the same masked layout as serving.
    block_offsets = 1 << (page_size - 1).bit_length()
    pages = max(1, 256 // block_offsets) + 1
    first, end = page_size, (pages + 1) * page_size
    mapping = torch.full((end + 1,), -1, dtype=torch.int64, device=device)
    mapping[:first] = 0  # The reserved FULL padding page is never selected.
    mapping[first:end] = torch.arange(first + end, 2 * end, device=device)
    reps = torch.arange(first, end, dtype=dtype, device=device)[::page_size]
    return (reps.contiguous() if contiguous else reps), mapping


def prewarm_dsv41_swa_page_clear(scheduler) -> None:
    from sglang.srt.runtime_context import get_disagg, get_platform, get_serving

    if (
        not get_platform().is_sail
        or get_disagg().disaggregation_mode == "decode"
        or "prefill_shapes" not in (get_serving().warmups or "").split(",")
    ):
        return
    runner = scheduler.tp_worker.model_runner
    config = getattr(runner.model, "config", None)
    if runner.is_draft_worker or getattr(config, "model_type", None) != "deepseek_v41":
        return

    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator

    allocator = scheduler.token_to_kv_pool_allocator
    # Ring, ChainAllocator and standalone paged allocators do not use the
    # FULL->SWA mapping clear below. Do not traverse another allocator's state.
    if type(allocator) is not SWATokenToKVPoolAllocator or allocator.swa_req_ring:
        return
    mapping = allocator.full_to_swa_index_mapping
    stream = scheduler.schedule_stream
    if mapping.device.type != "cuda" or mapping.dtype != torch.int64:
        return
    if torch.cuda.current_stream(mapping.device) != stream:
        raise RuntimeError("SWA clear warmup must use the Scheduler stream")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("SWA clear warmup must run outside graph capture")
    from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages

    # Request-table slices and copies of cached Radix rows can differ in
    # representative dtype and stride. Only copy metadata from live pools.
    request_dtype = scheduler.req_to_token_pool.req_to_token.dtype
    if request_dtype not in (torch.int32, torch.int64):
        return
    page_size = allocator.page_size
    debug = page_size > 1 and allocator.swa_attn_allocator.debug_mode
    dtypes = tuple(dict.fromkeys((request_dtype, torch.int64)))
    layouts = (False, True) if page_size > 1 else (False,)
    tic = time.perf_counter()
    with torch.inference_mode():
        for dtype in dtypes:
            for contiguous in layouts:
                reps, scratch = private_swa_inputs(
                    page_size, dtype, contiguous=contiguous, device=mapping.device
                )
                get_and_clear_swa_pages(
                    reps, scratch, page_size, check_page_mappings=debug
                )
        stream.synchronize()
    logger.info(
        "DSv4.1 PPU SWA clear warmed %d layouts in %.2fs",
        len(dtypes) * len(layouts),
        time.perf_counter() - tic,
    )

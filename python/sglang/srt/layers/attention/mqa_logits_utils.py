"""Memory budget for the fp32 MQA-logits scratch of the DeepSeek sparse
attention indexers (DSA, DSV4, DSV4.1).

The indexer scores every query row against every key column into one fp32
logits matrix that no pool sized by mem_fraction_static accounts for. These
helpers bound that matrix and slice it by query rows.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from typing import Callable, Dict, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_schedule
from sglang.srt.utils import get_device_module, is_hip, is_xpu
from sglang.srt.utils.common import ceil_div

MQA_LOGITS_BYTES_PER_ELEM = 4
MQA_LOGITS_BF16_BYTES_PER_ELEM = 2
MQA_LOGITS_STATIC_SKIP_ELEMS = 8_000_000
MQA_LOGITS_TOTAL_MEM_FRACTION = 0.3
# aiter's fp8_mqa_logits only compiles below 2 GiB of logits (buffer_store).
MQA_LOGITS_MAX_BYTES_ROCM = 2**31 - 1
# DeepGEMM pads the logits row stride to 1024 bytes, i.e. 256 fp32 / 512 bf16 cols.
MQA_LOGITS_ROW_ALIGN_ELEMS = 256
# Signed int32 element-index ceiling for kernels indexing logits[row * stride + col].
MQA_LOGITS_MAX_INT32_ELEMS = (1 << 31) - 1
# Cap capture chunk logits at 1 GiB so warmup + graph private pools both fit at high mem_fraction_static.
MQA_LOGITS_CAPTURE_MAX_BYTES = 1 << 30
MQA_LOGITS_STRIDE_ALIGN_BYTES = 1024
# Upper bound of DeepGEMM's SM100 KV-block padding (256 fp32 / 384 bf16).
MQA_LOGITS_DEEPGEMM_BLOCK_KV = 384
# Dedicated MemPool slab bounds for prefill mqa_logits reuse on CUDA.
MQA_LOGITS_SCRATCH_MAX_BYTES = 4 * (1 << 30)
MQA_LOGITS_SCRATCH_MIN_BYTES = 256 * (1 << 20)

_MQA_LOGITS_SCRATCH_POOLS: Dict[int, Tuple[object, int]] = {}


def sail_mqa_logits(q, kv, weights, starts, ends, *, max_seqlen_k=0):
    """PPU weighted logits: request-relative MXFP4 columns, weights-selected INT8 dtype."""
    import deep_gemm

    if isinstance(q, tuple):
        if max_seqlen_k <= 0:
            raise ValueError("MXFP4 indexer requires a positive max_seqlen_k")
        q = (q[0].contiguous().view(torch.int8), q[1].contiguous())
        kv = (kv[0].contiguous().view(torch.int8), kv[1].contiguous())
        return deep_gemm.fp8_fp4_mqa_logits(
            q,
            kv,
            weights.to(torch.bfloat16).contiguous(),
            starts,
            ends,
            max_seqlen_k,
        )
    fn = (
        deep_gemm.int8_mqa_logits if q.dtype == torch.int8 else deep_gemm.fp8_mqa_logits
    )
    dtype = weights.dtype if q.dtype == torch.int8 else torch.float32
    return fn(
        q,
        kv,
        weights.to(dtype).contiguous(),
        starts,
        ends,
        clean_logits=False,
        max_seqlen_k=max_seqlen_k,
    )


class SailPagedMQAMetadata:
    def __init__(self, tensor, config, indices=None):
        self.tensor = tensor
        self.config = config
        self.indices = indices

    def copy_(self, other):
        if self.config != other.config or (self.indices is None) != (
            other.indices is None
        ):
            raise ValueError("PPU schedule configuration changed during graph replay")
        self.tensor.copy_(other.tensor)
        if self.indices is not None:
            self.indices.copy_(other.indices)


def sail_paged_mqa_metadata(
    context_lens, page_size, heads, head_dim, qk_dtype, indices=None
):
    """Use logical D and torch.dtype in the hint; weighted next_n is fixed at 1."""
    import deep_gemm

    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    if indices is not None:
        indices = indices.to(device=context_lens.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != context_lens.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        dummy_ids = torch.arange(
            -1,
            -context_lens.shape[0] - 1,
            -1,
            device=context_lens.device,
            dtype=torch.int32,
        )
        indices = torch.where(context_lens[:, 0] == 0, dummy_ids, indices)
    num_sms = deep_gemm.get_num_sms()
    tensor = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens,
        page_size,
        num_sms,
        indices=indices,
        metadata_extra=(1, heads, head_dim, qk_dtype),
    )
    return SailPagedMQAMetadata(
        tensor,
        (context_lens.shape[0], page_size, heads, head_dim, qk_dtype, num_sms),
        indices,
    )


def sail_paged_mqa_logits(
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    schedule_meta,
    max_context_len,
    *,
    indices=None,
):
    """Reuse forward metadata only when it matches the PPU compute configuration."""
    import deep_gemm

    packed = isinstance(q, tuple)
    values = q[0] if packed else q
    if values.ndim != 4 or values.shape[1] != 1:
        raise ValueError("PPU weighted paged indexer requires [Q, 1, H, Dstorage]")
    context_lens = context_lens.to(torch.int32).reshape(-1, 1).contiguous()
    block_table = block_table.to(torch.int32).contiguous()
    if (
        context_lens.shape[0] != values.shape[0]
        or block_table.ndim != 2
        or block_table.shape[0] != values.shape[0]
    ):
        raise ValueError("context lengths and block table must have one row per query")
    if packed:
        if indices is None:
            raise ValueError("MXFP4 paged indexer requires real request indices")
        indices = indices.to(device=values.device, dtype=torch.int32).contiguous()
        if indices.ndim != 1 or indices.numel() != values.shape[0]:
            raise ValueError("request indices must contain one owner per query row")
        q = (values.contiguous().view(torch.int8), q[1].contiguous())
        dtype, head_dim = torch.int8, values.shape[-1] * 2
        weights = weights.to(torch.bfloat16).contiguous()
        fn = deep_gemm.fp8_fp4_paged_mqa_logits
    else:
        if indices is not None:
            raise ValueError("FP8/INT8 paged indexer does not accept request indices")
        dtype, head_dim = values.dtype, values.shape[-1]
        weights = weights.to(
            weights.dtype if dtype == torch.int8 else torch.float32
        ).contiguous()
        fn = (
            deep_gemm.int8_paged_mqa_logits
            if dtype == torch.int8
            else deep_gemm.fp8_paged_mqa_logits
        )
    config = (
        values.shape[0],
        kv_cache.shape[1],
        values.shape[2],
        head_dim,
        dtype,
        deep_gemm.get_num_sms(),
    )
    # Raw tensors may be SGLang JIT or other-device schedules. Only reuse
    # explicitly typed PPU metadata, within the forward that prepared it.
    if (
        not isinstance(schedule_meta, SailPagedMQAMetadata)
        or schedule_meta.config != config
        or (schedule_meta.indices is None) != (indices is None)
    ):
        schedule_meta = sail_paged_mqa_metadata(
            context_lens, kv_cache.shape[1], values.shape[2], head_dim, dtype, indices
        )
    indices = schedule_meta.indices
    schedule_meta = schedule_meta.tensor
    return fn(
        q,
        kv_cache,
        weights,
        context_lens,
        block_table,
        schedule_meta,
        max_context_len,
        indices=indices,
    )


def mqa_logits_free_mem_fraction() -> float:
    return envs.SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION.get()


def mqa_logits_needs_budget_check(*, num_rows: int, num_cols: int) -> bool:
    return num_rows * num_cols >= MQA_LOGITS_STATIC_SKIP_ELEMS


def mqa_logits_row_bytes(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    )
    return aligned_cols * MQA_LOGITS_BYTES_PER_ELEM


def mqa_logits_max_rows_for_int32(num_cols: int) -> int:
    aligned_cols = (
        ceil_div(num_cols, MQA_LOGITS_ROW_ALIGN_ELEMS) * MQA_LOGITS_ROW_ALIGN_ELEMS
    )
    return max(1, MQA_LOGITS_MAX_INT32_ELEMS // max(aligned_cols, 1))


def mqa_logits_static_budget_bytes(*, device_index: int) -> int:
    """Budget from configuration alone (no device query); safe during graph capture."""
    total_mem = get_device_module().get_device_properties(device_index).total_memory
    total_mem_budget = int(total_mem * MQA_LOGITS_TOTAL_MEM_FRACTION)
    mem_fraction_static = get_schedule().mem_fraction_static
    if mem_fraction_static is None:
        budget = total_mem_budget
    else:
        static_free_mem = int(total_mem * max(0.0, 1.0 - mem_fraction_static))
        budget = min(
            int(static_free_mem * mqa_logits_free_mem_fraction()), total_mem_budget
        )
    return max(1, budget)


def mqa_logits_budget_bytes(*, device_index: int, allow_sync: bool) -> int:
    """Static budget capped by current free memory; mem_get_info syncs, so
    callers pass allow_sync=False under CUDA graph capture."""
    budget = mqa_logits_static_budget_bytes(device_index=device_index)
    if allow_sync and not is_xpu():
        free_mem, _ = torch.cuda.mem_get_info(device_index)
        budget = min(int(free_mem * mqa_logits_free_mem_fraction()), budget)
    if is_hip():
        budget = min(budget, MQA_LOGITS_MAX_BYTES_ROCM)
    return max(1, budget)


def mqa_logits_should_chunk(
    *,
    num_rows: int,
    num_cols: int,
    get_budget_bytes: Callable[[], int],
    rocm: bool,
) -> Tuple[bool, int]:
    """Whether a [num_rows, num_cols] fp32 logits matrix must be row-chunked.

    Returns (need_chunk, effective_budget_bytes). Matrices below
    MQA_LOGITS_STATIC_SKIP_ELEMS never chunk and the budget is not queried
    (it may synchronize the host), hence the callable. On ROCm the budget is
    also capped by aiter's logits ceiling.
    """
    if not mqa_logits_needs_budget_check(num_rows=num_rows, num_cols=num_cols):
        return False, 0
    budget_bytes = get_budget_bytes()
    if rocm:
        budget_bytes = min(budget_bytes, MQA_LOGITS_MAX_BYTES_ROCM)
    logits_bytes = num_rows * num_cols * MQA_LOGITS_BYTES_PER_ELEM
    return logits_bytes > budget_bytes, budget_bytes


def mqa_logits_rows_per_chunk(
    *, num_rows: int, row_bytes: int, budget_bytes: int
) -> Optional[int]:
    """Query rows per chunk so one logits chunk fits the budget; None if all rows fit."""
    if num_rows * row_bytes <= budget_bytes:
        return None
    rows = max(budget_bytes // max(row_bytes, 1), 1)
    return int(rows) if rows < num_rows else None


def mqa_logits_paged_chunk_units(
    *,
    num_units: int,
    unit_rows: int,
    max_seq_len: int,
    get_budget_bytes: Callable[[], int],
    rocm: bool,
    max_units_per_call: Optional[int] = None,
) -> Optional[int]:
    """Units per chunk for paged MQA logits + top-k, or None when one call fits.

    A unit is either one request (`unit_rows = next_n`) for request-grouped
    kernels (DeepGEMM native / CuTe DSL verify) or one query row (`unit_rows = 1`).
    Bounds each chunk by the signed int32 element ceiling, any backend batch-size
    cap (e.g. DeepGEMM SM100 sm_count), and the logits memory budget.
    """
    if num_units <= 0 or unit_rows <= 0 or max_seq_len <= 0:
        return None

    num_rows = num_units * unit_rows
    row_bytes = mqa_logits_row_bytes(max_seq_len)
    max_units = num_units

    max_rows_int32 = mqa_logits_max_rows_for_int32(max_seq_len)
    if num_rows > max_rows_int32:
        max_units = min(max_units, max(1, max_rows_int32 // unit_rows))

    if max_units_per_call is not None and num_units > max_units_per_call:
        max_units = min(max_units, max(1, max_units_per_call))

    if mqa_logits_needs_budget_check(num_rows=num_rows, num_cols=max_seq_len):
        budget_bytes = get_budget_bytes()
        if rocm:
            budget_bytes = min(budget_bytes, MQA_LOGITS_MAX_BYTES_ROCM)
        if num_rows * row_bytes > budget_bytes:
            max_rows_mem = max(1, budget_bytes // max(row_bytes, 1))
            max_units = min(max_units, max(1, max_rows_mem // unit_rows))

    return int(max_units) if max_units < num_units else None


def mqa_logits_aligned_row_bytes(
    num_cols: int, *, elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM
) -> int:
    stride_align = MQA_LOGITS_STRIDE_ALIGN_BYTES // elem_bytes
    aligned_cols = (
        ceil_div(num_cols + MQA_LOGITS_DEEPGEMM_BLOCK_KV, stride_align) * stride_align
    )
    return aligned_cols * elem_bytes


def mqa_logits_alloc_bytes(
    *,
    num_rows: int,
    num_cols: int,
    elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM,
    block_q: int = 4,
) -> int:
    aligned_rows = ceil_div(num_rows, block_q) * block_q
    return aligned_rows * mqa_logits_aligned_row_bytes(num_cols, elem_bytes=elem_bytes)


def mqa_logits_aligned_rows_per_chunk(
    *,
    num_rows: int,
    num_cols: int,
    budget_bytes: int,
    elem_bytes: int = MQA_LOGITS_BYTES_PER_ELEM,
    block_q: int = 4,
) -> int:
    row_bytes = mqa_logits_aligned_row_bytes(num_cols, elem_bytes=elem_bytes)
    max_blocks = budget_bytes // max(row_bytes * block_q, 1)
    if max_blocks >= 1:
        max_rows = min(num_rows, int(max_blocks * block_q))
        num_chunks = ceil_div(num_rows, max_rows)
        balanced = ceil_div(ceil_div(num_rows, num_chunks), block_q) * block_q
        return min(max_rows, balanced)
    return 1


def reset_mqa_logits_scratch_pools() -> None:
    _MQA_LOGITS_SCRATCH_POOLS.clear()


def mqa_logits_scratch_pool_ctx(
    device_index: int,
    *,
    alloc_bytes: int,
    cap_bytes: int,
    is_capture_mode: bool = False,
    min_bytes: int = MQA_LOGITS_SCRATCH_MIN_BYTES,
) -> AbstractContextManager:
    """Return a dedicated bounded MemPool context for one prefill mqa_logits call.

    Bypasses the scratch pool during CUDA graph capture or when the requested
    tensor falls outside the bounded pool capacity.
    """
    if (
        alloc_bytes <= 0
        or cap_bytes <= 0
        or is_capture_mode
        or not torch.cuda.is_available()
        or not hasattr(torch.cuda, "MemPool")
        or not hasattr(torch.cuda, "use_mem_pool")
        or torch.cuda.is_current_stream_capturing()
    ):
        return nullcontext()

    effective_cap = min(cap_bytes, MQA_LOGITS_SCRATCH_MAX_BYTES)
    if alloc_bytes > effective_cap:
        return nullcontext()

    entry = _MQA_LOGITS_SCRATCH_POOLS.get(device_index)
    if entry is None:
        if alloc_bytes < min_bytes or effective_cap < min_bytes:
            return nullcontext()
        pool = torch.cuda.MemPool()
        # Reserve one contiguous slab once so varying chunk shapes never trigger
        # cudaFree/release_cached_blocks on the shared default allocator.
        with torch.cuda.use_mem_pool(pool):
            slab = torch.empty(
                (effective_cap,),
                dtype=torch.uint8,
                device=torch.device("cuda", device_index),
            )
            del slab
        _MQA_LOGITS_SCRATCH_POOLS[device_index] = (pool, effective_cap)
        return torch.cuda.use_mem_pool(pool)

    pool, pool_cap = entry
    if alloc_bytes > pool_cap:
        return nullcontext()
    return torch.cuda.use_mem_pool(pool)

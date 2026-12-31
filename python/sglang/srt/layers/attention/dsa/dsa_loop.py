# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""GLM LoopLM dual-bank sparse attention.

A later-cycle loop slot attends two banks in one softmax:

* the prefix bank -- the paired cycle-0 slot's KV at the Top-K that slot
  selected, which the backend has already transformed into physical slots;
* the current bank -- this slot's own KV over the causal window
  ``[pos - loop_swa_window + 1, pos]``.

Both are read by one sparse kernel, FlashMLA, trtllm-gen or Prims-TS, and merged by their
log-sum-exp, which is one softmax over the concatenation (an overlapping token
appears in both banks as a distinct key, exactly as in training).
"""

from __future__ import annotations

import functools
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.cp.utils import cp_shard_position_ids, is_cp_active
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

# FlashMLA sparse instantiates its index width at a 2 * B_TOPK granularity.
SPARSE_TOPK_GRANULARITY = 128

# Maximum decode rows for the two split-K paths.
SPLIT_DECODE_MAX_ROWS = 64
TRTLLM_SPLIT_DECODE_MAX_ROWS = 16
FLASHMLA_DECODE_HEADS = 64
FLASHMLA_DECODE_MIN_ROWS = 12


class SparseDecodeWorkspace:
    """Grow-only fp32 split partials shared by the calls of one stream.

    Calls run one after another on one stream, so each reuses the same buffers; a
    CUDA graph records the addresses, so the buffers must never shrink or move once
    a graph has captured them (``reserve`` before capture).
    """

    __slots__ = ("lse", "acc")

    def __init__(self):
        self.lse = None
        self.acc = None

    def reserve(self, *, entries: int, d_v: int, device: torch.device) -> None:
        if self.lse is None or self.lse.numel() < entries:
            self.lse = torch.empty(entries, dtype=torch.float32, device=device)
            self.acc = torch.empty(entries * d_v, dtype=torch.float32, device=device)

    def take(self, *, entries: int, d_v: int, device: torch.device):
        self.reserve(entries=entries, d_v=d_v, device=device)
        return self.lse[:entries], self.acc[: entries * d_v]


def split_decode_workspace_entries(num_heads: int) -> int:
    """Split-partial entries the largest split-decode call of ``num_heads`` uses."""
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        max_workspace_entries,
    )

    return max(
        max_workspace_entries(rows=rows, num_heads=num_heads)
        for rows in range(1, SPLIT_DECODE_MAX_ROWS + 1)
    )


def split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    kv_cache: torch.Tensor,
    attn_sink,
) -> bool:
    """Whether this flashmla_sparse decode-phase call runs ``forward_split_decode``."""
    if not _split_decode_call(backend, layer=layer, forward_batch=forward_batch):
        return False
    rows = q_all.shape[0]
    packed = _is_packed_fp8(backend, kv_cache)
    return (
        attn_sink is None
        and rows > 0
        and (
            rows <= SPLIT_DECODE_MAX_ROWS
            # FlashMLA's sparse decode reads bf16 rows from the pool itself.
            or (not packed and flashmla_decode_applies(backend, layer, rows=rows))
        )
        and q_all.dtype == torch.bfloat16
        and q_all.shape[-1] == 576
        and (packed or (kv_cache.dtype == torch.bfloat16 and kv_cache.shape[-1] == 576))
    )


def _is_packed_fp8(backend, kv_cache: torch.Tensor) -> bool:
    """Whether ``kv_cache`` holds fp8_ds_mla rows: e4m3 latent with a scale per
    128 dims and a bf16 RoPE tail, which the bf16 kernels read dequantized."""
    return backend.dsa_kv_cache_store_fp8 and kv_cache.dtype == torch.float8_e4m3fn


def dequant_selected(kv_cache: torch.Tensor, slots: torch.Tensor):
    """``(rows, indices)``: the bf16 rows of a packed fp8 cache at ``slots``
    ``[queries, keys]`` (-1 masked), and the indices that address them, query q's
    k-th key at row ``q * keys + k``. A masked key reads the reserved slot 0.
    """
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa,
    )

    valid = slots >= 0
    rows = dequantize_k_cache_paged_dsa(
        kv_cache, torch.where(valid, slots, 0).reshape(-1)
    )
    local = torch.arange(slots.numel(), dtype=slots.dtype, device=slots.device)
    return rows, torch.where(valid, local.view_as(slots), -1)


def flashmla_decode_applies(
    backend,
    layer: RadixAttention,
    *,
    rows: int,
    kv_dtype: torch.dtype = torch.bfloat16,
) -> bool:
    """Whether the split decode runs FlashMLA's sparse decode kernel on a
    ``kv_dtype`` cache."""
    return rows >= FLASHMLA_DECODE_MIN_ROWS and _flashmla_decode_supported(
        backend, layer, kv_dtype
    )


def _flashmla_decode_supported(
    backend, layer: RadixAttention, kv_dtype: torch.dtype
) -> bool:
    return (
        layer.tp_q_head_num == FLASHMLA_DECODE_HEADS
        and backend.device_sm_major == 10
        and _flashmla_has_sparse_decode(kv_dtype)
    )


def trtllm_query_in_place(backend, layer: RadixAttention) -> bool:
    """Whether a trtllm decode-phase slot assembles its query in the padded
    buffer and hands it over as latent / RoPE views of it: FlashMLA reads the
    two as one query, the other split kernels apart."""
    return layer.loop_split_decode and _flashmla_decode_supported(
        backend, layer, backend.kv_cache_dtype
    )


_FLASHMLA_DECODE_MARKERS = {
    torch.bfloat16: "HAS_BF16_SPARSE_DECODE",
    torch.float8_e4m3fn: "HAS_FP8_576_SPARSE_DECODE",
}


@functools.cache
def _flashmla_has_sparse_decode(kv_dtype: torch.dtype) -> bool:
    try:
        import flash_mla
    except ImportError:
        return False
    marker = _FLASHMLA_DECODE_MARKERS.get(kv_dtype)
    return marker is not None and getattr(flash_mla, marker, False)


def trtllm_split_decode_applies(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_nope: torch.Tensor,
    q_rope,
    cos_sin_cache,
    k_scale: float,
) -> bool:
    """Whether this trtllm decode-phase call runs ``forward_split_decode`` on the
    bf16 query instead of trtllm-gen, which reads the query and the softmax
    weights in the KV cache dtype: up to TRTLLM_SPLIT_DECODE_MAX_ROWS rows, and
    any count FlashMLA takes.

    The query must arrive rotated (no ``cos_sin_cache``) and the cache at unit scale.
    """
    rows = q_nope.shape[0]
    return (
        _split_decode_call(backend, layer=layer, forward_batch=forward_batch)
        and q_rope is not None
        and cos_sin_cache is None
        and 0 < rows
        and (
            rows <= TRTLLM_SPLIT_DECODE_MAX_ROWS
            or flashmla_decode_applies(
                backend, layer, rows=rows, kv_dtype=backend.kv_cache_dtype
            )
        )
        and q_nope.dtype == q_rope.dtype == torch.bfloat16
        and q_nope.shape[-1] == 512
        and q_rope.shape[-1] == 64
        and backend.kv_cache_dtype in (torch.bfloat16, torch.float8_e4m3fn)
        and backend.kv_cache_dim == 576
        and k_scale == 1.0
    )


def _split_decode_call(
    backend, *, layer: RadixAttention, forward_batch: ForwardBatch
) -> bool:
    if not getattr(layer, "loop_split_decode", False):
        return False
    mode = forward_batch.forward_mode
    return (
        (mode.is_decode() or mode.is_target_verify() or mode.is_draft_extend_v2())
        and layer.v_head_dim == 512
        and backend.dsa_index_kpool == 1
        and backend.attn_dcp_size == 1
    )


def forward_split_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    q_rope=None,
) -> torch.Tensor:
    """``[rows, heads, 512]``: the slot's Top-K bank, plus its current-bank window
    on a later cycle, in one split-K launch and one fp32 reduce.

    ``q`` holds ``layer.tp_q_head_num`` real heads, alone or leading a query
    padded for FlashMLA: the whole 576-dim query, or its latent 512 dims with
    the RoPE part in ``q_rope``.
    """
    from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
        max_workspace_entries,
        sparse_mla_decode,
    )

    num_rows = q.shape[0]
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    packed = _is_packed_fp8(backend, current_kv)
    if not packed and flashmla_decode_applies(
        backend, layer, rows=num_rows, kv_dtype=current_kv.dtype
    ):
        if q_rope is not None:
            q = _whole_query(
                q[:, : layer.tp_q_head_num], q_rope[:, : layer.tp_q_head_num]
            )
        return _flashmla_split_decode(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            q=q,
            prefix_slots=prefix_slots,
            current_kv=current_kv,
            sm_scale=sm_scale,
        )
    # triton_sparse_mla_decode_splitk addresses one dense KV pool and
    # stores BF16 partials. Calling it twice and merging two LSEs rounds
    # both bank outputs before the shared softmax. LoopLM also consumes
    # strided KV arenas and widens unit-scale FP8 keys for a BF16 query.
    # Use one FP32 workspace and reduction for these small-row slots,
    # including cycle 0, with no gathered copy of the two banks.
    kv_a, idx_a = current_kv, prefix_slots
    kv_b = idx_b = valid_rows = None
    if layer.loop_prefix_layer_id is not None:
        idx_b, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        kv_a = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        kv_b = current_kv
    if packed:
        kv_a, idx_a = dequant_selected(kv_a, idx_a)
        if kv_b is not None:
            kv_b, idx_b = dequant_selected(kv_b, idx_b)
    lse_ws, acc_ws = backend.loop_split_decode_workspace.take(
        entries=max_workspace_entries(rows=q.shape[0], num_heads=layer.tp_q_head_num),
        d_v=layer.v_head_dim,
        device=q.device,
    )
    return sparse_mla_decode(
        q=q,
        q_rope=q_rope,
        num_heads=layer.tp_q_head_num,
        kv_a=kv_a,
        idx_a=idx_a,
        kv_b=kv_b,
        idx_b=idx_b,
        sm_scale=sm_scale,
        d_v=layer.v_head_dim,
        lse_ws=lse_ws,
        acc_ws=acc_ws,
        valid_rows=valid_rows,
    )


def _whole_query(q: torch.Tensor, q_rope: torch.Tensor) -> torch.Tensor:
    """``[rows, heads, latent + rope]``: a view when ``q_rope`` holds the columns
    right after ``q`` in one buffer (``trtllm_query_in_place``), else a copy."""
    width = q.shape[-1]
    if (
        q_rope.stride() == q.stride()
        and q_rope.data_ptr() == q.data_ptr() + width * q.element_size()
    ):
        return q.as_strided((*q.shape[:-1], width + q_rope.shape[-1]), q.stride())
    return torch.cat([q, q_rope], dim=-1)


def _flashmla_split_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q: torch.Tensor,
    prefix_slots: torch.Tensor,
    current_kv: torch.Tensor,
    sm_scale: float,
) -> torch.Tensor:
    """``forward_split_decode`` on FlashMLA's sparse decode (bf16, or an unscaled
    fp8 cache dequantized to bf16 keys): both banks of a later cycle in one
    softmax (the window as its extra cache), split over the SMs and combined in
    fp32 by FlashMLA."""
    from sglang.kernels.ops.attention.flash_mla_interface import flash_mla_with_kvcache

    num_rows = q.shape[0]
    q = q[:, : layer.tp_q_head_num].unsqueeze(1)
    extra = {}
    valid_rows = None
    kv = current_kv
    if layer.loop_prefix_layer_id is not None:
        current_slots, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        extra = dict(
            extra_k_cache=current_kv.view(-1, 1, 1, current_kv.shape[-1]),
            extra_indices_in_kvcache=current_slots.unsqueeze(1),
        )
    schedule = _flashmla_schedule(
        backend,
        forward_batch,
        (num_rows, prefix_slots.shape[-1], bool(extra), kv.dtype),
    )
    out, _ = flash_mla_with_kvcache(
        q=q,
        k_cache=kv.view(-1, 1, 1, kv.shape[-1]),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=layer.v_head_dim,
        tile_scheduler_metadata=schedule,
        softmax_scale=sm_scale,
        is_fp8_kvcache=kv.dtype == torch.float8_e4m3fn,
        indices=prefix_slots.unsqueeze(1),
        use_legacy=False,
        **extra,
    )
    out = out.squeeze(1)
    if valid_rows is not None:
        out = torch.where(valid_rows.reshape(-1, 1, 1), out, 0)
    return out


def flashmla_kv_decode_applies(
    backend, *, layer: RadixAttention, forward_batch: ForwardBatch
) -> bool:
    """Whether a LoopLM decode slot can read both banks with flashmla_kv."""
    if not _split_decode_call(backend, layer=layer, forward_batch=forward_batch):
        return False
    return backend.dsa_kv_cache_store_fp8 or (
        backend.kv_cache_dtype == torch.bfloat16
        and backend.device_capability == (8, 9)
        and layer.tp_q_head_num == FLASHMLA_DECODE_HEADS
        and backend.kv_cache_dim == 576
        and get_platform().is_sail
    )


def forward_flashmla_kv_decode(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    query_heads: int,
) -> torch.Tensor:
    """Decode the Top-K bank and any current-cycle window in one softmax.

    FlashMLA reads packed FP8 rows or, on SAIL SM89 H64, the BF16 rows of
    both pools directly. ``query_heads`` is the head count the kernel takes.
    """
    num_rows = q_all.shape[0]
    heads = layer.tp_q_head_num
    if num_rows == 0:
        # An idle DP rank still runs every slot for the MoE collectives.
        return q_all.new_empty((0, heads, layer.v_head_dim))
    query = q_all[:, :heads]
    if query_heads != heads:
        query = q_all.new_zeros((num_rows, query_heads, q_all.shape[-1]))
        query[:, :heads] = q_all[:, :heads]
    packed_fp8 = backend.dsa_kv_cache_store_fp8

    def cache_pages(cache):
        if packed_fp8:
            return _packed_pages(backend, cache)
        if cache.dtype != torch.bfloat16 or cache.shape[-1] != 576:
            raise ValueError("LoopLM BF16 flashmla_kv requires 576-wide BF16 KV")
        # Both index arrays contain physical token slots. A page of one row
        # preserves that address space even when the window pool ends mid-page.
        return cache.view(-1, 1, 1, 576)

    current_kv = backend.kv_layers.read(layer.layer_id).key()
    kv = current_kv
    extra = {}
    valid_rows = valid_query_rows(forward_batch, num_rows)
    if layer.loop_prefix_layer_id is not None:
        current_slots, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=torch.int32,
            leading_in_range=False,
        )
        kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
        extra = dict(
            extra_k_cache=cache_pages(current_kv),
            extra_indices_in_kvcache=current_slots.unsqueeze(1),
        )
    schedule = _flashmla_schedule(
        backend,
        forward_batch,
        (num_rows, prefix_slots.shape[-1], bool(extra), "flashmla_kv", packed_fp8),
    )
    out, _ = backend._call_flash_mla_with_kvcache(
        q=query.unsqueeze(1),
        k_cache=cache_pages(kv),
        block_table=None,
        cache_seqlens=None,
        head_dim_v=layer.v_head_dim,
        tile_scheduler_metadata=schedule,
        softmax_scale=sm_scale,
        is_fp8_kvcache=packed_fp8,
        indices=prefix_slots.to(torch.int32).unsqueeze(1),
        # Only the legacy kernels take a kv_format, so only they read these rows;
        # the current ones accept the V4.1 layouts alone.
        use_legacy=True,
        kv_format=backend.flashmla_kv_format if packed_fp8 else None,
        **extra,
    )
    # A padding row may select no key at all, which the kernel leaves undefined.
    return torch.where(valid_rows.reshape(-1, 1, 1), out.squeeze(1)[:, :heads], 0)


def _packed_pages(backend, kv_cache: torch.Tensor) -> torch.Tensor:
    """A packed fp8 pool as the ``[pages, page size, 1, bytes]`` blocks
    FlashMLA's decode addresses by token row."""
    if not _is_packed_fp8(backend, kv_cache):
        raise NotImplementedError(
            "GLM LoopLM decodes on flashmla_kv over the tile-scaled fp8 rows; "
            f"got a {kv_cache.dtype} cache of {kv_cache.shape[-1]}-byte rows. "
            "Pass --kv-cache-dtype fp8_e4m3 with --dsa-prefill-backend "
            "flashmla_sparse"
        )
    page_size = backend.physical_page_size
    rows = kv_cache.view(-1, kv_cache.shape[-1])
    # The kernel addresses rows from the base pointer; a trailing partial page
    # stays readable behind the view.
    whole = rows.shape[0] // page_size * page_size
    return rows[:whole].view(-1, page_size, 1, rows.shape[-1])


def _flashmla_schedule(backend, forward_batch: ForwardBatch, key: tuple):
    """FlashMLA's split-KV schedule for one call shape.

    It depends only on the shape (no per-row lengths), so one serves every layer and
    forward; building it costs as much as the attention at 16 rows. One built eagerly
    stays on the backend: a CUDA graph is captured on the forward its eager warmups ran,
    and bakes in the address. One first built inside a capture is allocated in that
    graph's pool and filled only when the graph replays, so it stays with the forward.
    """
    from sglang.kernels.ops.attention.flash_mla_interface import get_mla_metadata

    persistent = backend.__dict__.setdefault("loop_flashmla_schedules", {})
    if key in persistent:
        return persistent[key]
    if torch.cuda.is_current_stream_capturing():
        captured = forward_batch.__dict__.setdefault("glm_loop_flashmla_schedules", {})
        if key not in captured:
            captured[key] = get_mla_metadata()[0]
        return captured[key]
    persistent[key] = get_mla_metadata()[0]
    return persistent[key]


def window_offsets(
    window: int, device: torch.device, *, leading_in_range: bool
) -> torch.Tensor:
    """The causal window relative to each query.

    ``leading_in_range`` puts a row's in-range slots first,
    ``[0, -1, ..., -(window-1)]``: the trtllm-gen sparse kernel reads only the
    leading ``min(seq_len, top_k)`` indices of a row and does not mask ``-1``.
    Otherwise the window ascends, ``[-(window-1), ..., 0]``: FlashMLA masks
    ``-1`` anywhere but accumulates its softmax in index order, and this is the
    order the reference implementation hands it.
    """
    if leading_in_range:
        return torch.arange(0, -window, -1, dtype=torch.int64, device=device)
    return torch.arange(-(window - 1), 1, dtype=torch.int64, device=device)


def request_rows(forward_batch: ForwardBatch) -> torch.Tensor:
    """The request-pool row that owns each packed query row."""
    request_indices = forward_batch.req_pool_indices
    mode = forward_batch.forward_mode
    if mode.is_decode_or_idle():
        return request_indices
    if mode.is_target_verify():
        if request_indices.numel() == 0:
            return request_indices
        tokens_per_req = forward_batch.spec_info.draft_token_num
        return request_indices.repeat_interleave(tokens_per_req)
    # extend_seq_lens_cpu counts only real query tokens, so the output size is
    # known without a device sync on repeat_interleave.
    lengths_cpu = forward_batch.extend_seq_lens_cpu
    return torch.repeat_interleave(
        request_indices,
        forward_batch.extend_seq_lens,
        output_size=int(sum(lengths_cpu)) if lengths_cpu is not None else None,
    )


def build_window_slots(
    *,
    req_to_token: torch.Tensor,
    rows: torch.Tensor,
    positions: torch.Tensor,
    valid_rows: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Physical KV slots of each query's causal window.

    ``-1`` marks an offset before the start of the sequence, which the sparse
    kernel masks. A padding row reads slot 0 throughout and its output is
    discarded by the caller, so no row is left entirely masked.
    """
    if not (positions.numel() == rows.numel() == valid_rows.numel()):
        raise ValueError(
            "GLM LoopLM window needs one position, request row and validity "
            f"flag per query: {positions.numel()}, {rows.numel()}, "
            f"{valid_rows.numel()}"
        )
    max_position = req_to_token.shape[1] - 1
    logical = positions.reshape(-1, 1) + offsets.reshape(1, -1)
    in_range = logical.ge(0) & logical.le(max_position)
    rows_2d = rows.reshape(-1, 1)
    safe_rows = torch.where(valid_rows.reshape(-1, 1), rows_2d, 0)
    slots = req_to_token[safe_rows, logical.clamp(0, max_position)]
    slots = torch.where(in_range, slots, -1)
    return torch.where(valid_rows.reshape(-1, 1), slots, 0)


def valid_query_rows(forward_batch: ForwardBatch, num_rows: int) -> torch.Tensor:
    """Rows that hold a real query; graph and DP padding rows read slot 0.

    KV slot 0 is the allocator's reserved dummy (see
    ``mem_cache/allocator/token.py``), so it is never a real token's slot and
    reading it cannot leak another request's keys.
    """
    valid = local_query_rows(forward_batch, forward_batch.out_cache_loc).ne(0)
    if valid.numel() < num_rows:
        return torch.nn.functional.pad(valid, (0, num_rows - valid.numel()))
    return valid[:num_rows]


def local_query_rows(forward_batch: ForwardBatch, per_token: torch.Tensor):
    """``per_token``, one entry per packed query token, for the rows this rank's
    query holds: all of them, or under prefill CP this CP rank's shard, padded
    as its query is. Positions and cache locations stay global under CP."""
    if forward_batch.attn_cp_metadata is None or not is_cp_active(forward_batch):
        return per_token
    return cp_shard_position_ids(per_token, forward_batch)


def _in_window_pool(backend, layer: RadixAttention) -> bool:
    """Whether the hybrid SWA pool keeps this slot's own KV in its window
    sub-pool, which is addressed by its own ids rather than the full ones."""
    return backend.kv_layers.plays(layer.layer_id, IdSpaceKind.SLIDING_WINDOW)


def kv_write_loc(backend, *, layer: RadixAttention, loc: KVWriteLoc):
    """The write target of ``layer``'s KV at the batch's full ids ``loc``: as
    given, or bundled with the window sub-pool's ids for a slot kept there.

    The static pool translates full token slots through its own table.
    """
    if getattr(layer, "loop_prefix_layer_id", None) is None or not _in_window_pool(
        backend, layer
    ):
        return loc
    pool = backend.token_to_kv_pool
    return replace(
        loc,
        window_locs={
            **(loc.window_locs or {}),
            pool.WINDOW_SUB_POOL: pool.translate_loc_from_full_to_swa(loc.loc),
        },
    )


class CurrentBankWindow:
    """The current bank's window slots, shared by one forward's later cycles.

    Every later-cycle slot reads the same query rows over the same window, so
    the slot that runs first, ``builder_layer_id``, builds the slots in every
    forward and the rest reuse them. A breakable prefill graph replays the
    attention eagerly without rerunning the forward around it, so the window
    must not depend on a reset between forwards.
    """

    __slots__ = (
        "builder_layer_id",
        "slots",
        "valid_rows",
        "lengths",
        "leading_in_range",
    )

    def __init__(self, builder_layer_id: Optional[int]):
        self.builder_layer_id = builder_layer_id
        self.reset()

    def reset(self) -> None:
        self.slots = None
        self.valid_rows = None
        self.lengths = None
        self.leading_in_range = None


class PaddedQueryBuffer:
    """The head-padded MLA query one forward's slots assemble in place.

    FlashMLA's sparse kernels run 64 or 128 query heads, more than an attention
    TP rank may hold. A slot writes only its real heads, so the zeros the first
    slot allocates stay in the padding heads for the rest of the forward and
    no slot pads or concatenates its query. The owner must ``reset`` it after
    each forward, as for :class:`CurrentBankWindow`.
    """

    __slots__ = ("query",)

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.query = None

    def take(
        self,
        *,
        num_rows: int,
        num_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """``[num_rows, num_heads, head_dim]``, zero outside what slots wrote."""
        query = self.query
        if query is None:
            query = torch.zeros(
                (num_rows, num_heads, head_dim), dtype=dtype, device=device
            )
            self.query = query
        elif query.shape != (num_rows, num_heads, head_dim):
            raise RuntimeError(
                "GLM LoopLM slots of one forward assemble different query shapes: "
                f"{tuple(query.shape)} vs {(num_rows, num_heads, head_dim)}"
            )
        return query


def _window_slot_ids(backend, slots: torch.Tensor, *, in_window: bool) -> torch.Tensor:
    """Map full token slots to the current bank, preserving padding and masks."""
    if not in_window:
        return slots
    return backend.token_to_kv_pool.translate_loc_from_full_to_swa(slots)


def _current_bank_window(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    num_rows: int,
    dtype: torch.dtype,
    leading_in_range: bool,
):
    """``(slots, valid_rows, lengths)``; ``lengths`` counts each row's in-range
    slots (leading the row when ``leading_in_range``), and is 1 for a padding
    row reading slot 0."""
    shared = layer.loop_current_bank
    if (
        shared is not None
        and layer.layer_id != shared.builder_layer_id
        and shared.slots is not None
        and shared.leading_in_range == leading_in_range
    ):
        return shared.slots, shared.valid_rows, shared.lengths
    window = layer.loop_window
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    slots = build_window_slots(
        req_to_token=backend.req_to_token_pool.req_to_token,
        rows=_padded_rows(
            local_query_rows(forward_batch, request_rows(forward_batch)), num_rows
        ),
        positions=positions,
        valid_rows=valid_rows,
        offsets=backend.loop_window_offsets(window, leading_in_range=leading_in_range),
    )
    # The table keeps -1 (out of range) as -1 and padding slot 0 as 0.
    slots = _window_slot_ids(backend, slots, in_window=_in_window_pool(backend, layer))
    slots = slots.to(dtype)
    lengths = torch.where(valid_rows, (positions + 1).clamp(max=window), 1).to(
        torch.int32
    )
    if shared is not None:
        shared.slots, shared.valid_rows, shared.lengths = slots, valid_rows, lengths
        shared.leading_in_range = leading_in_range
    return slots, valid_rows, lengths


def _ragged_token_ids(backend) -> torch.Tensor:
    """The full-pool ids of every token the batch's requests hold, request by
    request from position 0: the row order a RAGGED Top-K indexes."""
    metadata = backend.forward_metadata
    if metadata.page_table_1_flattened is not None:
        return metadata.page_table_1_flattened
    lens = metadata.indexer_seq_lens_cpu.tolist()
    return torch.cat([metadata.page_table_1[i, :n] for i, n in enumerate(lens)])


def _ragged_banks(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    prefix_kv: torch.Tensor,
    current_kv: torch.Tensor,
    num_rows: int,
    dtype: torch.dtype,
):
    """``(prefix rows, current rows, window slots, valid_rows)`` of a RAGGED
    prefill over a packed fp8 cache: both banks dequantized to bf16 in the
    batch's ragged row order, and each query's causal window over that order.

    The current bank is read back from the cache like the prefix one, so its
    keys carry the same fp8 rounding a later chunk or a decode step sees.
    """
    from sglang.kernels.ops.attention.dsa.dequant_k_cache import (
        dequantize_k_cache_paged_dsa,
    )

    full_ids = _ragged_token_ids(backend)
    # A token past the window has no slot there and is read by no query.
    window_ids = _window_slot_ids(
        backend, full_ids, in_window=_in_window_pool(backend, layer)
    ).clamp_min(0)
    valid_rows = valid_query_rows(forward_batch, num_rows)
    positions = _padded_positions(
        local_query_rows(forward_batch, forward_batch.positions), num_rows
    )
    # Each query's request starts at this row of the ragged order.
    bases = _padded_positions(backend.forward_metadata.topk_indices_offset, num_rows)
    logical = positions.reshape(-1, 1) + backend.loop_window_offsets(
        layer.loop_window, leading_in_range=False
    ).reshape(1, -1)
    slots = torch.where(logical >= 0, logical + bases.reshape(-1, 1), -1)
    slots = torch.where(valid_rows.reshape(-1, 1), slots, 0).to(dtype)
    return (
        dequantize_k_cache_paged_dsa(prefix_kv, full_ids),
        dequantize_k_cache_paged_dsa(current_kv, window_ids),
        slots,
        valid_rows,
    )


def forward_dual_bank(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    q_all: torch.Tensor,
    prefix_slots: torch.Tensor,
    sm_scale: float,
    v_head_dim: int,
    ragged: bool = False,
) -> torch.Tensor:
    """Run the prefix and current banks and merge them into one softmax.

    ``q_all`` holds ``layer.tp_q_head_num`` real heads, alone or leading a
    query already padded to the kernel's head count. ``prefix_slots`` are
    physical slots, or with ``ragged`` rows of the batch's ragged token order.
    """
    num_rows = q_all.shape[0]
    if num_rows == 0:
        # An idle DP rank still runs every slot for the MoE collectives;
        # the merge cannot launch a zero-row grid.
        return q_all.new_empty((0, layer.tp_q_head_num, v_head_dim))

    window = layer.loop_window
    if window % SPARSE_TOPK_GRANULARITY:
        raise ValueError(
            "GLM LoopLM loop_swa_window must be a multiple of "
            f"{SPARSE_TOPK_GRANULARITY} (FlashMLA sparse index width), got {window}"
        )
    # Pooling can add a partial final group (e.g. 2049 physical slots).
    # Keep every selected key and mask only the alignment tail with -1.
    if prefix_slots.shape[-1] % SPARSE_TOPK_GRANULARITY:
        prefix_slots = backend._pad_topk_width_buffered(
            prefix_slots, multiple=SPARSE_TOPK_GRANULARITY
        )

    prefix_kv = backend.kv_layers.read(layer.loop_prefix_layer_id).key()
    current_kv = backend.kv_layers.read(layer.layer_id).key()
    if ragged:
        prefix_kv, current_kv, current_slots, valid_rows = _ragged_banks(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            prefix_kv=prefix_kv,
            current_kv=current_kv,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
        )
    else:
        current_slots, valid_rows, _ = _current_bank_window(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            num_rows=num_rows,
            dtype=prefix_slots.dtype,
            leading_in_range=False,
        )
        if _is_packed_fp8(backend, prefix_kv):
            prefix_kv, prefix_slots = dequant_selected(prefix_kv, prefix_slots)
            current_kv, current_slots = dequant_selected(current_kv, current_slots)
    for name, kv_cache in (("prefix", prefix_kv), ("current", current_kv)):
        if kv_cache.dtype == torch.float8_e4m3fn:
            raise NotImplementedError(
                f"GLM LoopLM dual-bank attention reads the {name} bank densely "
                "and needs a bf16 KV cache or packed fp8 rows; an unscaled fp8 "
                "cache is read by trtllm"
            )

    prefix_out, prefix_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=prefix_kv,
        page_table_1=prefix_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    current_out, current_lse = backend._forward_flashmla_sparse(
        q_all=q_all,
        kv_cache=current_kv,
        page_table_1=current_slots,
        sm_scale=sm_scale,
        v_head_dim=v_head_dim,
        return_lse=True,
    )
    # SAIL BF16 sparse prefill already returns natural-log LSE. Only
    # the legacy base-2 result needs conversion for merge_state.
    return _merge_banks(
        prefix=(prefix_out, prefix_lse),
        current=(current_out, current_lse),
        num_heads=layer.tp_q_head_num,
        lse_scale=1.0 if get_platform().is_sail else math.log(2.0),
        valid_rows=valid_rows,
    )


def forward_dual_bank_trtllm(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    attention_kwargs: dict,
) -> torch.Tensor:
    """The two banks on the trtllm-gen sparse MLA kernel, merged.

    ``query`` is ``[rows, 1, heads, head_dim]`` in the KV cache dtype,
    ``prefix_slots`` the physical Top-K slots with their valid entries leading
    each row, and ``prefix_lens`` their counts (the single-bank seq_lens).
    """
    num_rows, _, num_heads, _ = query.shape
    if num_rows == 0:
        return torch.empty(
            (0, 1, num_heads, attention_kwargs["kv_lora_rank"]),
            dtype=torch.bfloat16,
            device=query.device,
        )

    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=prefix_slots.dtype,
        leading_in_range=True,
    )
    banks = [
        _trtllm_sparse_with_lse(
            query=query,
            kv_cache=kv_cache,
            slots=rows,
            lens=lens,
            attention_kwargs=attention_kwargs,
        )
        for (kv_cache, rows), lens in zip(
            _bank_rows(backend, layer, prefix_slots, current_slots),
            (prefix_lens, current_lens),
        )
    ]
    out = _merge_banks(
        prefix=banks[0],
        current=banks[1],
        num_heads=num_heads,
        lse_scale=1.0,
        valid_rows=valid_rows,
    )
    return out.view(num_rows, 1, num_heads, -1)


def _bank_rows(backend, layer: RadixAttention, prefix_slots, current_slots):
    """Pair the static pools with their physical token slots."""
    banks = []
    for layer_id, slots in (
        (layer.loop_prefix_layer_id, prefix_slots),
        (layer.layer_id, current_slots),
    ):
        kv = backend.kv_layers.read(layer_id).key()
        paged = kv.view(-1, 1, backend.physical_page_size, backend.kv_cache_dim)
        banks.append((paged, slots))
    return banks


def forward_dual_bank_prims_ts(
    backend,
    *,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    query: torch.Tensor,
    prefix_slots: torch.Tensor,
    prefix_lens: torch.Tensor,
    sm_scale: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[rows, heads, 512]``: both banks in one Prims-TS launch, the window as
    its second pool.

    ``query`` is ``[rows, heads, 576]`` e4m3; ``prefix_slots`` / ``prefix_lens``
    are as in :func:`forward_dual_bank_trtllm`. A padding row gets no keys in
    either bank, so its output is zero.
    """
    num_rows = query.shape[0]
    current_slots, valid_rows, current_lens = _current_bank_window(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        num_rows=num_rows,
        dtype=torch.int32,
        leading_in_range=True,
    )
    prefix_lens = prefix_lens[:num_rows].clamp(max=prefix_slots.shape[1])
    (prefix_kv, prefix_rows), (current_kv, current_rows) = _bank_rows(
        backend, layer, prefix_slots, current_slots
    )
    out, _ = backend._prims_ts.forward(
        q=query,
        kv_cache=prefix_kv,
        indices=prefix_rows,
        lengths=torch.where(valid_rows, prefix_lens, 0),
        sm_scale=sm_scale,
        kv_scale=1.0,
        extra_kv_cache=current_kv,
        extra_indices=current_rows,
        extra_lengths=torch.where(valid_rows, current_lens, 0),
        out=out,
    )
    return out


def _merge_banks(
    *,
    prefix: tuple,
    current: tuple,
    num_heads: int,
    lse_scale: float,
    valid_rows: torch.Tensor,
) -> torch.Tensor:
    """One softmax over both banks' ``(out, lse)`` real heads, as a contiguous
    ``[rows, num_heads, dim]``; ``lse * lse_scale`` must be natural-log.

    Padding rows read slot 0 in both banks and their logits are dropped.
    """
    from sglang.srt.layers.attention.merge_state import merge_state

    (prefix_out, prefix_lse), (current_out, current_lse) = prefix, current
    prefix_out, current_out = prefix_out[:, :num_heads], current_out[:, :num_heads]
    prefix_lse, current_lse = prefix_lse[:, :num_heads], current_lse[:, :num_heads]
    out, _ = merge_state(
        prefix_out.contiguous(),
        (prefix_lse * lse_scale).contiguous(),
        current_out.contiguous(),
        (current_lse * lse_scale).contiguous(),
    )
    return torch.where(valid_rows.reshape(-1, 1, 1), out, 0)


def _trtllm_sparse_with_lse(
    *,
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    slots: torch.Tensor,
    lens: torch.Tensor,
    attention_kwargs: dict,
):
    """``(out [rows, heads, v_dim], natural-log lse [rows, heads])``, in calls
    of at most the rows the LSE scratch in the workspace fits."""
    import flashinfer.decode

    from sglang.srt.layers.attention.dsa.dsa_dcp import trtllm_rows_per_call

    rows, _, heads, _ = query.shape
    kwargs = dict(attention_kwargs, kv_cache=kv_cache, sparse_mla_top_k=slots.shape[1])
    workspace = kwargs["workspace_buffer"]
    step = trtllm_rows_per_call(
        workspace_bytes=workspace.numel() * workspace.element_size(), heads=heads
    )
    if rows > step:
        kwargs["enable_pdl"] = False
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    output = torch.empty(
        (rows, 1, heads, attention_kwargs["kv_lora_rank"]),
        dtype=torch.bfloat16,
        device=query.device,
    )
    for start in range(0, rows, step):
        end = min(start + step, rows)
        flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=slots[start:end].unsqueeze(1),
            seq_lens=lens[start:end],
            out=output[start:end],
            return_lse=True,
            return_lse_base="basee",
            lse=lse[start:end],
            **kwargs,
        )
    return output.squeeze(1), lse


def _padded_rows(rows: torch.Tensor, num_rows: int) -> torch.Tensor:
    if rows.numel() >= num_rows:
        return rows[:num_rows]
    return torch.nn.functional.pad(rows, (0, num_rows - rows.numel()))


def _padded_positions(positions: torch.Tensor, num_rows: int) -> torch.Tensor:
    if positions.numel() >= num_rows:
        return positions[:num_rows]
    return torch.nn.functional.pad(positions, (0, num_rows - positions.numel()))


def check_dual_bank_supported(
    *,
    layer: RadixAttention,
    dsa_impl: str,
    fused_topk_is_ragged: bool,
    packed_fp8: bool = False,
) -> None:
    """Reject the routes whose index space the two banks cannot share.

    A RAGGED transform hands back rows of the batch's gathered KV. Both banks
    follow it only over a packed fp8 cache, which flashmla_sparse dequantizes
    in that same row order (``_ragged_banks``).
    """
    if dsa_impl not in ("flashmla_sparse", "trtllm", "prims_ts", "flashmla_kv"):
        raise NotImplementedError(
            "GLM LoopLM later cycles run on flashmla_sparse, trtllm or prims_ts, "
            f"and decode on flashmla_kv; got {dsa_impl!r} for layer {layer.layer_id}"
        )
    if fused_topk_is_ragged and not (packed_fp8 and dsa_impl == "flashmla_sparse"):
        raise NotImplementedError(
            "GLM LoopLM later cycles need physical Top-K slots; the RAGGED "
            "transform is selected by flashmla_sparse_q8"
        )

"""Addressing a sparse-MLA KV cache the way trtllm-gen addresses it: by row.

trtllm-gen's sparse MLA builds its K descriptor over the KV cache as a flat
``(INT_MAX, head_dim)`` tensor with a hard-coded row stride of ``head_dim``
(`flashinfer/data/include/flashinfer/trtllm/fmha/kernelParams.h`, the
``isSparseMla()`` branch), so it never reads the tensor's own strides: its
sparse index is a row id from the base pointer, not a slot id.

On a static pool a slot is one row, so every slot id is already a row id. A
unified pool keeps all of a token's layers in one entry, so a layer's rows lie
``rows_per_slot`` rows apart: the slot id scales by that factor, and the layer's
offset inside the entry rides in the base pointer.
`test/manual/kernels/attention/check_trtllm_sparse_mla_rows.py` measures both
forms on the kernel.
"""

from __future__ import annotations

from typing import Optional

import torch


class SparseRowCache:
    """One layer's sparse-MLA KV cache in the form trtllm-gen reads.

    ``paged`` is the kernel's ``kv_cache`` argument and ``row_ids`` maps the
    slot ids a page table carries into the row ids it reads. The declared shape
    only tells the kernel its page size; the kernel reads a row id past it all
    the same, so construction bounds the layer's last row by the storage.
    """

    def __init__(self, per_layer_kv: torch.Tensor, *, page_size: int):
        assert per_layer_kv.dim() in (2, 3) and per_layer_kv.stride(-1) == 1, (
            "a sparse-MLA KV cache is [slots, (1,) row] of contiguous rows; got "
            f"shape {tuple(per_layer_kv.shape)}, stride {per_layer_kv.stride()}"
        )
        self.kv_cache_dim = per_layer_kv.shape[-1]
        slot_stride = per_layer_kv.stride(0)
        assert slot_stride % self.kv_cache_dim == 0, (
            f"slot stride {slot_stride} is not a whole number of "
            f"{self.kv_cache_dim}-element rows: trtllm-gen addresses the cache "
            "in rows, so a layer's rows must land on row boundaries"
        )
        self.rows_per_slot = slot_stride // self.kv_cache_dim
        if self.rows_per_slot == 1:
            self.paged = per_layer_kv.view(-1, 1, page_size, self.kv_cache_dim)
            return
        num_slots = per_layer_kv.shape[0]
        last_row = (num_slots - 1) * self.rows_per_slot
        offset = per_layer_kv.storage_offset()
        stored = per_layer_kv.untyped_storage().size() // per_layer_kv.element_size()
        assert offset + (last_row + 1) * self.kv_cache_dim <= stored, (
            f"row {last_row} of {num_slots} slots runs past the {stored}-element "
            f"storage from offset {offset}"
        )
        pages = max((last_row + 1) // page_size, 1)
        page_stride = page_size * self.kv_cache_dim
        self.paged = torch.as_strided(
            per_layer_kv,
            size=(pages, 1, page_size, self.kv_cache_dim),
            stride=(page_stride, page_stride, self.kv_cache_dim, 1),
            storage_offset=offset,
        )

    def row_ids(self, slots: torch.Tensor) -> torch.Tensor:
        """``slots`` in row units, keeping the negative empty-slot sentinel."""
        if self.rows_per_slot == 1:
            return slots
        return torch.where(slots < 0, slots, slots * self.rows_per_slot)


def sparse_row_cache(
    per_layer_kv: torch.Tensor, *, page_size: int, cached: Optional[dict] = None
) -> SparseRowCache:
    """``per_layer_kv``'s row-addressed form, kept in ``cached`` when given: a
    pool hands out the same per-layer view every forward."""
    if cached is None:
        return SparseRowCache(per_layer_kv, page_size=page_size)
    key = (per_layer_kv.data_ptr(), tuple(per_layer_kv.shape), page_size)
    found = cached.get(key)
    if found is None:
        found = cached[key] = SparseRowCache(per_layer_kv, page_size=page_size)
    return found

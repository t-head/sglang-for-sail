"""The sparse table of the two-level indexer from a row's selected blocks: the
sorted, page-transformed block table and DeepGEMM's schedule for it."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

from .utils import make_name

if TYPE_CHECKING:
    pass

CANDIDATE_BLOCK_SIZE = 8  # positions per block; DeepGEMM accepts 8 or 16


@cache_once
def _jit_candidate_block_table_module(keep_newest: bool = False):
    args = make_cpp_args(is_arch_support_pdl())
    if keep_newest:
        from sglang.kernels.jit.utils.common import is_sail_runtime

        if not is_sail_runtime():
            raise ValueError("Fused newest-block repair requires SAIL")
        args = make_cpp_args(is_arch_support_pdl(), True)
    return load_jit(
        make_name("candidate_block_table"),
        *args,
        cuda_files=["deepseek_v4/candidate_block_table.cuh"],
        cuda_wrappers=[("transform", f"CandidateBlockTableKernel<{args}>::transform")],
    )


def sort_candidate_blocks(
    blocks: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    *,
    out_pages: Optional[torch.Tensor] = None,
    keep_newest: bool = False,
) -> torch.Tensor:
    """The block table of the two-level indexer from a row's selected blocks,
    in place: ``blocks`` ``[rows, k]`` int32 block ids in any order, ``-1``
    padded, become the same ids ascending with ``INT32_MAX`` past ``min(k,
    ceil(seq_lens[b] / 8))``; the matching pool slots / 8 (``page_table[b, id //
    bpp] * bpp + id % bpp``, ``bpp = page_size // 8``, same padding) go to
    ``out_pages``. A row with at most ``k`` blocks gets the identity table
    regardless of its input. With keep_newest, repair +inf ties before sorting.
    Returns ``out_pages``.
    """
    if out_pages is None:
        out_pages = torch.empty_like(blocks)
    _jit_candidate_block_table_module(keep_newest).transform(
        blocks, seq_lens, page_table, out_pages, page_size
    )
    return out_pages


def build_sparse_indexer_schedule(
    blocks: torch.Tensor,
    seq_lens: torch.Tensor,
    page_table: torch.Tensor,
    page_size: int,
    q_dtype: torch.dtype,
    request_ids: torch.Tensor,
) -> torch.Tensor:
    """DeepGEMM's schedule for the published blocks: ``seq_lens`` ``[rows]``
    int32, ``page_table`` ``[rows, pages]`` int32 at the index pool's page size.
    ``request_ids`` ``[rows]`` int32 lets DeepGEMM pair two rows of a request on
    one KV pass; each row keeps its own block list and output layout, and paired
    rows must share their page-table row."""
    import deep_gemm

    return deep_gemm.get_paged_sparse_mqa_logits_metadata(
        seq_lens.contiguous(),
        page_table,
        request_ids,
        page_size,
        blocks,
        q_dtype,
        CANDIDATE_BLOCK_SIZE,
    )


def build_sparse_indexer_schedule_flat(
    kv_starts: torch.Tensor,
    kv_ends: torch.Tensor,
    num_kv_tokens: int,
    blocks: torch.Tensor,
    q_dtype: torch.dtype,
) -> torch.Tensor:
    """DeepGEMM's schedule for contiguous (flattened-K) sparse blocks:
    ``kv_starts`` / ``kv_ends`` ``[rows]`` int32 columns into the compact KV of
    ``num_kv_tokens`` tokens, ``blocks`` ``[rows, num_max_sparse_blocks]`` int32
    strictly-increasing absolute block ids anchored with ``use_unaligned_ks``
    (physical token ``id * 8 + kv_starts[row] % 8``)."""
    import deep_gemm

    return deep_gemm.get_sparse_mqa_logits_metadata(
        kv_starts,
        kv_ends,
        num_kv_tokens,
        blocks,
        q_dtype,
        CANDIDATE_BLOCK_SIZE,
        True,
    )

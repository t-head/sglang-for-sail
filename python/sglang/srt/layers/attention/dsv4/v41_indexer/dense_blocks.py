"""The candidate scheme carried by dense block ids: a source publishes the ids of
its best blocks, a consumer takes its top-k among them."""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4.candidate_blocks import (
    amax_topk_blocks,
    candidate_block_mask,
    candidate_row_lens,
    select_candidate_block_ids,
    topk_among_blocks,
)
from sglang.kernels.ops.attention.dsv4.candidate_table import (
    CANDIDATE_BLOCK_SIZE,
    build_sparse_indexer_schedule_flat,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    FLAT_LOGITS_WIDTH_ALIGN,
    sparse_logits_flat,
)
from sglang.kernels.ops.attention.dsv4.topk import topk_transform_sparse

from .scoring import (
    DeepGEMMPrefillData,
    PagedDecodeScores,
    decode_score_chunks,
    get_deep_gemm_prefill_data,
    prefill_requests,
    score_tiles,
    select_decode,
    topk_ragged,
    write_decode,
    write_prefill,
)
from .types import (
    CandidateMetadata,
    DecodeInputs,
    PrefillInputs,
    get_tail_row_indices,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool


class BlockIds(CandidateMetadata, msgspec.Struct):
    # [rows, n] int32 block ids of each query row, unordered, -1 padded; n is the
    # largest kept count of the batch, at most topk_blocks
    blocks: torch.Tensor
    # prefill: query rows of each request in row order, for the late-layer tail
    rows_per_request: Optional[List[int]] = None
    # Hopper decode materializes this once at the source and reuses it in consumers.
    decode_mask: Optional[torch.Tensor] = None

    def tail(self, rows_per_request: List[int]) -> BlockIds:
        assert self.rows_per_request is not None, "prefill block ids missing"
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        return BlockIds(blocks=self.blocks[rows], rows_per_request=rows_per_request)


class _FlatSparseBlocks(BlockIds, kw_only=True):
    """The published ids prepared for DeepGEMM's contiguous sparse consumer: the
    ascending ids a logits column follows, the schedule, and the row bounds the
    schedule was built from (a tail consumer rebuilds it for its own rows)."""

    # [rows, topk_blocks] int32 ascending absolute block ids of the compact KV
    abs_blocks: torch.Tensor
    # the same ids request-local (the abs_blocks order), INT32_MAX padded
    local_blocks: torch.Tensor
    # DeepGEMM's schedule metadata (uint8) of abs_blocks
    schedule: torch.Tensor
    # [rows] int32 length of a row's sparse logits, from `candidate_row_lens`
    valid_lens: torch.Tensor
    compress_lens: torch.Tensor  # [rows] int32 causal compressed length
    request_starts: torch.Tensor  # [rows] int32 compact-KV column of the request
    num_kv_tokens: int
    q_dtype: torch.dtype

    def tail(self, rows_per_request: List[int]) -> _FlatSparseBlocks:
        rows = get_tail_row_indices(
            full_rows_per_request=self.rows_per_request,
            tail_rows_per_request=rows_per_request,
            device=self.blocks.device,
        )
        starts = self.request_starts[rows].contiguous()
        compress_lens = self.compress_lens[rows].contiguous()
        # The DeepGEMM schedule is per row set, it cannot be sliced.
        schedule = build_sparse_indexer_schedule_flat(
            kv_starts=starts,
            kv_ends=(starts + compress_lens).contiguous(),
            num_kv_tokens=self.num_kv_tokens,
            blocks=self.abs_blocks[rows].contiguous(),
            q_dtype=self.q_dtype,
        )
        _, valid_lens = candidate_row_lens(compress_lens, self.blocks.shape[1])
        return _FlatSparseBlocks(
            blocks=self.blocks[rows].contiguous(),
            rows_per_request=rows_per_request,
            abs_blocks=self.abs_blocks[rows].contiguous(),
            local_blocks=self.local_blocks[rows].contiguous(),
            schedule=schedule,
            valid_lens=valid_lens,
            compress_lens=compress_lens,
            request_starts=starts,
            num_kv_tokens=self.num_kv_tokens,
            q_dtype=self.q_dtype,
        )


class DenseBlocksBackend:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        candidate_topk_blocks: int,
        candidate_block_size: int,
        use_deep_gemm_prefill: bool,
        use_flat_sparse: bool = False,
    ) -> None:
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.topk_blocks = candidate_topk_blocks
        self.block_size = candidate_block_size
        self.use_deep_gemm_prefill = use_deep_gemm_prefill
        # The contiguous sparse consumer needs 8-token blocks and a legal
        # DeepGEMM width; anything else keeps the dense per-request scoring.
        self.use_flat_sparse = (
            use_flat_sparse
            and candidate_block_size == CANDIDATE_BLOCK_SIZE
            and 0 < candidate_topk_blocks <= 2048
            and candidate_topk_blocks % 4 == 0
        )

    def publish_prefill(self, inputs: PrefillInputs):
        if self.use_deep_gemm_prefill:
            return self._deep_gemm_publish_prefill(inputs)
        return self._torch_publish_prefill(inputs)

    def consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        if self.use_deep_gemm_prefill:
            if self.use_flat_sparse:
                self._flat_sparse_consume_prefill(inputs, published)
            else:
                self._deep_gemm_consume_prefill(inputs, published)
        else:
            self._torch_consume_prefill(inputs, published)

    def publish_decode(self, inputs: DecodeInputs):
        picked = []  # (first row, its block ids) per scored chunk
        for d in decode_score_chunks(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
        ):
            if isinstance(d, PagedDecodeScores):
                assert not picked
                assert self.block_size == 8
                blocks = amax_topk_blocks(
                    d.scores, d.lens, (d.lens + 7) // 8, self.topk_blocks
                )
                published = BlockIds(
                    blocks=blocks,
                    decode_mask=candidate_block_mask(blocks, d.lmax, self.block_size),
                )
                select_decode(inputs, d, inputs.indexer.index_topk)
                return published
            picked.append(
                (
                    d.row_start,
                    select_candidate_block_ids(
                        d.scores,
                        d.lens[:, None],
                        topk_blocks=self.topk_blocks,
                        block_size=self.block_size,
                    ),
                )
            )
            select_decode(inputs, d, inputs.indexer.index_topk)
            del d  # release this chunk's logits before the next chunk is scored
        if not picked:
            return None
        width = max(ids.shape[1] for _, ids in picked)
        blocks = torch.full(
            (inputs.positions.shape[0], width),
            -1,
            dtype=torch.int32,
            device=inputs.positions.device,
        )
        for start, ids in picked:
            blocks[start : start + ids.shape[0], : ids.shape[1]] = ids
        return BlockIds(blocks=blocks)

    def consume_decode(
        self,
        inputs: DecodeInputs,
        published: Optional[BlockIds],
    ) -> None:
        assert published is not None
        assert published.blocks.shape[0] == inputs.positions.shape[0]
        for d in decode_score_chunks(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            candidate_mask=published.decode_mask,
        ):
            if isinstance(d, PagedDecodeScores):
                assert published.decode_mask is not None
                select_decode(inputs, d, inputs.indexer.index_topk)
                return
            k = min(inputs.indexer.index_topk, d.lmax)
            idx = topk_among_blocks(
                d.scores,
                d.lens,
                published.blocks[d.row_start : d.row_start + d.bs],
                k,
                block_size=self.block_size,
            )
            write_decode(inputs, d, idx.masked_fill(idx < 0, d.lmax))
            del d  # release this chunk's logits before the next chunk is scored

    # ---------- DeepGEMM: flattened-K scores ----------

    def _deep_gemm_publish_prefill(self, inputs: PrefillInputs):
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return None
        selected, blocks = _publish_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            topk_blocks=self.topk_blocks,
            block_size=self.block_size,
        )
        data.write_selection(selected, inputs)
        if self.use_flat_sparse:
            return _build_flat_sparse_blocks(
                data=data, blocks=blocks, topk_blocks=self.topk_blocks
            )
        return BlockIds(blocks=blocks, rows_per_request=data.rows_per_request)

    def _deep_gemm_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert published is not None
        selected = _consume_prefill_blocks(
            data=data,
            kv=self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            topk=inputs.indexer.index_topk,
            blocks=published.blocks,
            block_size=self.block_size,
        )
        data.write_selection(selected, inputs)

    def _flat_sparse_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert isinstance(published, _FlatSparseBlocks), (
            "the published blocks were not prepared for the sparse consumer"
        )
        assert published.blocks.shape[0] == data.num_rows
        logits = sparse_logits_flat(
            data.q_fp4,
            data.q_sf,
            self.token_to_kv_pool.get_low_ratio_index_k_fp4(
                inputs.layer_id, data.k_slots
            ),
            data.weights.to(torch.bfloat16),
            published.schedule,
            self.topk_blocks,
        )
        if not logits.is_contiguous():
            logits = logits.contiguous()
        picked = data.empty_selection(inputs.indexer.index_topk)
        topk_transform_sparse(
            logits, published.valid_lens, published.local_blocks, picked
        )
        # A pick is request-local; a selection is the flattened-K column.
        selected = torch.where(
            picked >= 0, picked + data.request_starts[:, None], -1
        ).to(torch.int32)
        data.write_selection(selected, inputs)

    # ---------- torch: per-request scores ----------

    def _torch_publish_prefill(self, inputs: PrefillInputs):
        picked = []  # (query rows, their block ids) per scored chunk
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        ):
            for chunk in chunks:
                picked.append(
                    (
                        chunk.tok,
                        select_candidate_block_ids(
                            chunk.scores,
                            chunk.lens[:, None],
                            topk_blocks=self.topk_blocks,
                            block_size=self.block_size,
                        ),
                    )
                )
                idx = chunk.scores.topk(request.k, dim=-1, sorted=False).indices
                write_prefill(inputs, request, chunk, idx)
        width = max((ids.shape[1] for _, ids in picked), default=0)
        blocks = torch.full(
            (inputs.positions.shape[0], width),
            -1,
            dtype=torch.int32,
            device=inputs.positions.device,
        )
        for rows, ids in picked:
            blocks[rows, : ids.shape[1]] = ids
        return BlockIds(blocks=blocks, rows_per_request=inputs.rows_per_request)

    def _torch_consume_prefill(
        self,
        inputs: PrefillInputs,
        published: Optional[BlockIds],
    ) -> None:
        assert published is not None
        for request, chunks in prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        ):
            for chunk in chunks:
                idx = topk_among_blocks(
                    chunk.scores,
                    chunk.lens,
                    published.blocks[chunk.tok],
                    request.k,
                    block_size=self.block_size,
                )
                write_prefill(
                    inputs, request, chunk, idx.masked_fill(idx < 0, request.lc)
                )


def _publish_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    topk_blocks: int,
    block_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    selected = data.empty_selection(topk)
    width = min(topk_blocks, -(-max(data.lens_per_request, default=0) // block_size))
    blocks = torch.full(
        (data.num_rows, width), -1, dtype=torch.int32, device=selected.device
    )
    for tile, logits in score_tiles(data, kv):
        _publish_tile_blocks(
            data=data,
            tile=tile,
            logits=logits,
            blocks=blocks[tile],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        # Publishing leaves the causal tail untouched; token selection must
        # remain length-aware rather than applying a plain topk to the row.
        topk_ragged(
            logits,
            data.compress_lens[tile],
            out=selected[tile],
            offsets=data.request_starts[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    return selected, blocks


def _publish_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    topk_blocks: int,
    block_size: int,
) -> None:
    lens = data.compress_lens[tile]
    for rows, lc in _requests_in_tile(data, tile):
        aligned_lc = -(-lc // block_size) * block_size
        scores = logits[rows, :aligned_lc]
        # Block selection excludes the causal tail after block-max. Keep this
        # aligned view unmodified; the following ragged token top-k uses lens.
        ids = select_candidate_block_ids(
            logits=scores,
            compress_lens=lens[rows, None],
            topk_blocks=topk_blocks,
            block_size=block_size,
        )
        blocks[rows, : ids.shape[1]] = ids


def _consume_prefill_blocks(
    *,
    data: DeepGEMMPrefillData,
    kv: Tuple[torch.Tensor, torch.Tensor],
    topk: int,
    blocks: torch.Tensor,
    block_size: int,
) -> torch.Tensor:
    selected = data.empty_selection(topk)
    # the block-aligned slices of `_consume_tile_blocks` stay within the logits width
    assert FLAT_LOGITS_WIDTH_ALIGN % block_size == 0
    for tile, logits in score_tiles(data, kv):
        _consume_tile_blocks(
            data=data,
            tile=tile,
            logits=logits,
            blocks=blocks[tile],
            block_size=block_size,
            out=selected[tile],
        )
        # Free this tile's logits before the generator scores the next one.
        del logits
    return selected


def _consume_tile_blocks(
    *,
    data: DeepGEMMPrefillData,
    tile: slice,
    logits: torch.Tensor,
    blocks: torch.Tensor,
    block_size: int,
    out: torch.Tensor,
) -> None:
    lens = data.compress_lens[tile]
    starts = data.request_starts[tile]
    for rows, lc in _requests_in_tile(data, tile):
        # Columns past a row's length hold garbage; topk_among_blocks drops them.
        # The slice is block-aligned (the tile is), so the op gathers in place.
        positions = topk_among_blocks(
            logits[rows, : -(-lc // block_size) * block_size],
            lens[rows],
            blocks[rows],
            out.shape[1],
            block_size=block_size,
        )
        out[rows] = torch.where(positions >= 0, positions + starts[rows, None], -1).to(
            torch.int32
        )


def _requests_in_tile(data: DeepGEMMPrefillData, tile: slice):
    start = 0
    for num_rows, lc in zip(data.rows_per_request, data.lens_per_request):
        end = start + num_rows
        begin, stop = max(start, tile.start), min(end, tile.stop)
        if begin < stop and lc > 0:
            yield slice(begin - tile.start, stop - tile.start), lc
        start = end


# ---------- flat sparse: published ids -> contiguous sparse consumer ----------
def _build_flat_sparse_blocks(
    *,
    data: DeepGEMMPrefillData,
    blocks: torch.Tensor,
    topk_blocks: int,
) -> _FlatSparseBlocks:
    """The ascending absolute/request-local ids and DeepGEMM's schedule for the
    contiguous sparse consumer, from the unordered, -1-padded published ids."""
    if blocks.shape[1] < topk_blocks:
        blocks = torch.nn.functional.pad(
            blocks, (0, topk_blocks - blocks.shape[1]), value=-1
        )
    # The logits of column j follow the block list in order: sort, pad with the
    # largest id (those entries sit past `valid_lens` and are never read).
    pad = torch.iinfo(torch.int32).max
    local_blocks = blocks.masked_fill(blocks < 0, pad).sort(dim=-1).values
    valid = local_blocks < pad
    starts = data.request_starts.contiguous()
    base = torch.div(starts, CANDIDATE_BLOCK_SIZE, rounding_mode="floor")
    # use_unaligned_ks anchors a block at `id * 8 + starts % 8`, so an absolute
    # id is the request's compact-KV block base plus the local block id.
    abs_blocks = torch.where(valid, local_blocks, 0) + torch.where(
        valid, base[:, None], 0
    )
    schedule = build_sparse_indexer_schedule_flat(
        kv_starts=starts,
        kv_ends=(starts + data.compress_lens).contiguous(),
        num_kv_tokens=data.k_slots.numel(),
        blocks=abs_blocks.contiguous(),
        q_dtype=data.q_fp4.dtype,
    )
    _, valid_lens = candidate_row_lens(data.compress_lens, topk_blocks)
    return _FlatSparseBlocks(
        blocks=blocks,
        rows_per_request=data.rows_per_request,
        abs_blocks=abs_blocks,
        local_blocks=local_blocks,
        schedule=schedule,
        valid_lens=valid_lens,
        compress_lens=data.compress_lens.contiguous(),
        request_starts=starts,
        num_kv_tokens=data.k_slots.numel(),
        q_dtype=data.q_fp4.dtype,
    )

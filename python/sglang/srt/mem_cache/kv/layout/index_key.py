"""A sparse-attention indexer's keys: one blob per page per layer (the page's
keys, then their scales), addressed by physical page, read and written by the
paged index kernels.

The blobs live either inside a composite unit, beside layer-major latent rows,
or as a page part of a plain sub-pool (`index_key_page_part`). The latter keeps
the token entries one uniform stride, which the readers that index latent rows
by slot need."""

from typing import Sequence, Tuple

import torch

from sglang.srt.mem_cache.kv.decl import (
    INDEX_K_PART,
    DerivedPartDecl,
    IndexKeyGeometry,
    TensorPartDecl,
)
from sglang.srt.mem_cache.kv.layout.composite import CompositeSubPoolSpec

# The PD state type index keys travel as, by physical page; both peers list the
# target's layers then a fused draft's lanes, in the same order.
INDEX_KEYS_WIRE = "dsa"
DRAFT_INDEX_K_PART = "draft_index_k"


def index_key_page_part(
    *,
    sub_pool: str,
    name: str,
    layer_ids: Sequence[int],
    page_size: int,
    geometry: IndexKeyGeometry,
) -> DerivedPartDecl:
    """``layer_ids``' index keys as a page part of ``sub_pool``."""
    return DerivedPartDecl(
        sub_pool=sub_pool,
        part=TensorPartDecl(
            name=name,
            shape=(page_size * geometry.bytes_per_token,),
            dtype=torch.uint8,
            layer_ids=tuple(layer_ids),
        ),
        wire=INDEX_KEYS_WIRE,
    )


def page_part_geometry(part: TensorPartDecl, page_size: int) -> IndexKeyGeometry:
    """The FP8 key geometry whose page blob ``part`` declares."""
    bytes_per_token = part.shape[0] // page_size
    block = IndexKeyGeometry.quant_block_size
    geometry = IndexKeyGeometry(index_head_dim=bytes_per_token * block // (block + 4))
    assert geometry.bytes_per_token * page_size == part.shape[0], (
        f"page part {part.name!r} of {part.shape[0]} bytes per page does not hold "
        f"FP8 index keys of {page_size}-token pages"
    )
    return geometry


class IndexKeyView:
    """Per layer, the index-key blobs of one sub-pool, ``(pages, page_size *
    bytes_per_token)`` bytes indexed by physical page. Its per-layer methods take
    the layer's index among the view's layers."""

    index_kpool = 1
    index_kpool_compress = False
    tail_extra_slots = 0
    quant_block_size = IndexKeyGeometry.quant_block_size

    def __init__(
        self,
        *,
        buffers: Sequence[torch.Tensor],
        sub_pool_name: str,
        geometry: IndexKeyGeometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
    ):
        assert len(buffers) == len(model_layer_ids)
        self._sub_pool_name = sub_pool_name
        self.buffers = list(buffers)
        self.model_layer_ids = tuple(model_layer_ids)
        self.page_size = page_size
        self.index_page_size = page_size
        self.device = self.buffers[0].device
        self.index_head_dim = geometry.index_head_dim
        self.use_fp4_indexer = geometry.use_fp4
        self.index_bytes_per_token = geometry.bytes_per_token
        self.index_key_bytes_per_token = geometry.key_bytes_per_token

    @classmethod
    def in_unit(
        cls,
        *,
        arena,
        spec: CompositeSubPoolSpec,
        geometry: IndexKeyGeometry,
        page_size: int,
        model_layer_ids: Tuple[int, ...],
    ) -> "IndexKeyView":
        """The index keys a composite sub-pool's units hold, pages a unit apart."""
        return cls(
            buffers=spec.part_views(arena, INDEX_K_PART),
            sub_pool_name=spec.name,
            geometry=geometry,
            page_size=page_size,
            model_layer_ids=model_layer_ids,
        )

    @classmethod
    def in_page_part(
        cls,
        *,
        arena,
        derived: DerivedPartDecl,
        page_size: int,
        layer_index: Sequence[int],
        model_layer_ids: Tuple[int, ...],
    ) -> "IndexKeyView":
        """The index keys a page part of a plain sub-pool holds, for the part's
        layers at ``layer_index`` (the part's own layer order), named
        ``model_layer_ids`` by the runner that reads them."""
        tensor = arena.page_parts[derived.sub_pool].tensors[derived.part.name]
        return cls(
            buffers=[tensor[i] for i in layer_index],
            sub_pool_name=derived.sub_pool,
            geometry=page_part_geometry(derived.part, page_size),
            page_size=page_size,
            model_layer_ids=model_layer_ids,
        )

    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.buffers[layer_id]

    def get_index_k_scale_buffer(
        self,
        layer_id: int,
        seq_len_tensor: torch.Tensor,
        page_indices: torch.Tensor,
        seq_len_sum: int,
        max_seq_len: int,
    ):
        from sglang.kernels.ops.kvcache.dsa_index_k_cache import GetKAndS

        return GetKAndS.execute(
            self,
            self.buffers[layer_id],
            seq_len_tensor=seq_len_tensor,
            page_indices=page_indices,
            seq_len_sum=seq_len_sum,
            max_seq_len=max_seq_len,
        )

    def set_index_k_scale_buffer(
        self,
        layer_id: int,
        loc: torch.Tensor,
        index_k: torch.Tensor,
        index_k_scale: torch.Tensor,
        dcp_size: int = 1,
        dcp_rank: int = 0,
    ) -> None:
        from sglang.kernels.ops.kvcache.dsa_index_k_cache import SetKAndS

        SetKAndS.execute(
            pool=self,
            buf=self.buffers[layer_id],
            loc=loc,
            index_k=index_k,
            index_k_scale=index_k_scale,
            dcp_size=dcp_size,
            dcp_rank=dcp_rank,
        )

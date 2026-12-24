"""Check the provenance and layout of eager PPU FlashMLA Prefill operands.

Set SGLANG_SAIL_ENABLE_FLASHMLA_PREFILL_REQUEST_PAGES=1 on a qualified TP2/CP1
deployment to enable this route. The default uses the full-pool converter.
"""

import weakref
from typing import NamedTuple

import torch


class _PagedTopkSource(NamedTuple):
    metadata: weakref.ReferenceType
    table: weakref.ReferenceType
    indices: weakref.ReferenceType
    layer_id: int
    stream: int


def record_paged_topk(forward_batch, metadata, indices, layer_id):
    """Bind this layer's native PAGED result to the exact table it read."""
    if forward_batch.batch_size != 1 or indices.shape != (8192, 2048):
        return
    forward_batch._ppu_request_page_topk = _PagedTopkSource(
        weakref.ref(metadata),
        weakref.ref(metadata.page_table_1),
        weakref.ref(indices),
        layer_id,
        torch.cuda.current_stream(indices.device).cuda_stream,
    )


def record_replicated_paged_topk(forward_batch, metadata, indices, layer_id):
    """Record the request's local table only after a fused legacy PAGED transform."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    if (
        metadata.topk_transform_method == TopkTransformMethod.PAGED
        and metadata.topk_backend.is_sgl_kernel()
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and not metadata.force_unfused_topk
        and not metadata.packed_extend_topk
        and metadata.attn_metadata is not None
        and metadata.attn_metadata.page_table_1 is not None
    ):
        record_paged_topk(forward_batch, metadata.attn_metadata, indices, layer_id)


def _consume_source(forward_batch, metadata, indices, layer_id):
    source = getattr(forward_batch, "_ppu_request_page_topk", None)
    if source is None:
        return False
    forward_batch._ppu_request_page_topk = None
    return (
        source.metadata() is metadata
        and source.table() is metadata.page_table_1
        and source.indices() is indices
        and source.layer_id == layer_id
        and source.stream == torch.cuda.current_stream(indices.device).cuda_stream
    )


def _layout(tensor, shape, dtype, device, strides=None):
    return (
        tensor is not None
        and tensor.is_cuda
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and (strides is None or tensor.stride() == strides)
    )


def select_request_table(api, backend, batch, q, packed, indices, d_v, layer_id):
    """Return the qualified page table, relying only on host-known metadata."""
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.ppu.attention.native_flash_mla import (
        supports_backend,
    )
    from sglang.srt.layers.attention.dsa.dsa_prefill_cuda_graph import (
        _is_in_piecewise_or_breakable_cuda_graph,
    )
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner import get_is_capture_mode
    from sglang.srt.runtime_context import get_exec, get_parallel

    metadata = backend.forward_metadata
    if not isinstance(metadata, DSAMetadata) or not _consume_source(
        batch, metadata, indices, layer_id
    ):
        return None
    if (
        api is not backend._ppu_native_flashmla
        or not supports_backend(backend)
        or backend._indexer_is_draft_worker is not False
        or backend.use_mha
        or not backend.use_fused_topk
        or batch.forward_mode != ForwardMode.EXTEND
        or batch.batch_size != 1
        or batch.attn_cp_metadata is not None
        or get_parallel().attn_tp_size != 2
        or d_v != 512
        or not backend.dsa_topk_backend.is_sgl_kernel()
        or backend.get_topk_transform_method(batch.forward_mode)
        != TopkTransformMethod.PAGED
        or envs.SGLANG_DSA_TOPK_BROADCAST.get()
        or get_exec().graph.cuda_graph_config.prefill.backend != Backend.DISABLED
        or get_is_capture_mode()
        or _is_in_piecewise_or_breakable_cuda_graph()
        or torch.cuda.is_current_stream_capturing()
        or metadata.page_size != 64
    ):
        return None

    seq_cpu = batch.seq_lens_cpu
    if (
        seq_cpu is None
        or seq_cpu.device.type != "cpu"
        or seq_cpu.numel() != 1
        or seq_cpu.dtype != torch.int64
        or metadata.indexer_seq_lens_cpu is not seq_cpu
        or metadata.indexer_seq_lens is not batch.seq_lens
    ):
        return None
    seq_len = int(seq_cpu.item())
    prefix, extend = batch.extend_prefix_lens_cpu, batch.extend_seq_lens_cpu
    if (
        prefix is None
        or len(prefix) != 1
        or prefix[0] < 0
        or extend is None
        or tuple(extend) != (8192,)
        or seq_len != prefix[0] + 8192
        or metadata.max_seq_len_k != seq_len
    ):
        return None

    device = q.device
    pool = backend.token_to_kv_pool
    count = pool.size + 64
    table = metadata.page_table_1
    request_pool = backend.req_to_token_pool.req_to_token
    if (
        pool.page_size != 64
        or count <= 0
        or count % 64
        or not _layout(q, (8192, 64, 576), torch.bfloat16, device, (36864, 576, 1))
        or not _layout(indices, (8192, 2048), torch.int32, device, (2048, 1))
        or not _layout(
            packed, (count, 1, 656), torch.float8_e4m3fn, device, (656, 656, 1)
        )
        or not _layout(table, (1, seq_len), torch.int32, device)
        or table.stride(1) != 1
        or not _layout(metadata.cache_seqlens_int32, (1,), torch.int32, device, (1,))
        or not _layout(batch.seq_lens, (1,), torch.int64, device, (1,))
        or not _layout(batch.req_pool_indices, (1,), torch.int64, device, (1,))
        or not request_pool.is_cuda
        or request_pool.device != device
        or request_pool.dtype != torch.int32
        or request_pool.ndim != 2
        or request_pool.shape[1] < seq_len
    ):
        return None
    return table

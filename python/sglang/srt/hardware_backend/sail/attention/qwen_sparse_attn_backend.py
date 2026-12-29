"""Qwen sparse attention using the optional SAIL FA3 interface."""

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.qsa import SailFA3QSA
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QwenSparseAttnBackend,
)


class SailQwenSparseAttnBackend(QwenSparseAttnBackend):
    """Use SAIL FA3 for eligible queries and inherit the shared QSA fallbacks."""

    def __init__(self, runner=None) -> None:
        super().__init__(runner)
        self._sail_qsa = None
        if self._kv_shard_pool is None and envs.SGLANG_SAIL_QSA_FA3_SPARSE_ATTN.get():
            self._sail_qsa = SailFA3QSA()

    def _forward_sparse_prefill(
        self, q, k, v, layer, forward_batch, save_kv_cache, topk_indices, fp4_kv
    ):
        # FA3 reads the current chunk and any cached prefix from the same pool.
        # The indexer normally prepares the mapping. Without it, let the shared
        # prefill path read request slots directly, avoiding metadata construction
        # (and a possible device-to-host sync) in the attention layer.
        if (
            self._sail_qsa is not None
            and save_kv_cache
            and fp4_kv is None
            and self.forward_metadata is not None
        ):
            kv = self.kv_layers.read(layer.layer_id)
            output = self._sail_qsa(
                q,
                kv.key(),
                kv.value(),
                layer.scaling,
                self.forward_metadata,
                topk_indices,
                get_page_table=self._get_fa3_page_table,
                prefill=True,
            )
            if output is not None:
                return output
        return super()._forward_sparse_prefill(
            q, k, v, layer, forward_batch, save_kv_cache, topk_indices, fp4_kv
        )

    def _forward_sparse_decode(
        self,
        q,
        k_buffer,
        v_buffer,
        layer,
        forward_batch,
        metadata,
        topk_indices,
        *,
        kv_scales,
    ):
        if self._sail_qsa is not None and kv_scales is None:
            output = self._sail_qsa(
                q,
                k_buffer,
                v_buffer,
                layer.scaling,
                metadata,
                topk_indices,
                get_page_table=self._get_fa3_page_table,
            )
            if output is not None:
                return output
            # The packed fallback also launches one program per top-k row
            # and writes into the graph's counts and cumulative lengths.
            rows = q.shape[0]
            if topk_indices.ndim != 2 or topk_indices.shape[0] != rows:
                raise ValueError("QSA top-k rows do not match query rows")
            if metadata.is_cuda_graph and (
                not self._sail_qsa.has_graph_capacity(metadata, rows)
                or metadata.fa2_cu_seqlens_k is None
                or metadata.fa2_cu_seqlens_k.numel() < rows + 1
            ):
                raise RuntimeError("Insufficient QSA graph buffers for packed decode")
        return super()._forward_sparse_decode(
            q,
            k_buffer,
            v_buffer,
            layer,
            forward_batch,
            metadata,
            topk_indices,
            kv_scales=kv_scales,
        )

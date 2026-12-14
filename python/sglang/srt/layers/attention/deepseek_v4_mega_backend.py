from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DSV4AttnMetadata,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

HEAD_DIM = 512
logger = logging.getLogger(__name__)


def interleave_query_rows(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    return x.view(num_heads, 32, 16, -1).transpose(0, 1).reshape(x.shape)


def pack_query(q: torch.Tensor, padded_heads: int) -> torch.Tensor:
    tokens, heads, _ = q.shape
    out = q.new_zeros(tokens, 32, padded_heads, 16)
    out[:, :, :heads] = q.view(tokens, heads, 32, 16).transpose(1, 2)
    return out.view(tokens, padded_heads, HEAD_DIM)


def interleave_output_columns(w: torch.Tensor) -> torch.Tensor:
    return w.view(*w.shape[:-1], 8, 16, 32).transpose(-3, -2).reshape(w.shape)


def quantize_wo_a(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    groups, rank, _ = weight.shape
    return sglang_per_token_group_quant_fp8(
        weight.contiguous(),
        group_size=32,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
        masked_m=torch.full((groups,), rank, dtype=torch.int32, device=weight.device),
    )


class DeepseekV4MegaAttnBackend(DeepseekV4AttnBackend):
    mega_attn: bool = True

    @property
    def native_fp8(self) -> bool:
        return envs.SGLANG_OPT_DSV41_MEGA_FP8.get()

    def _mega_paged_prefill(
        self,
        forward_batch: ForwardBatch,
        *,
        num_qo_tokens: int,
        layer_id: int,
        compress_ratio: int,
        num_heads: int,
    ) -> bool:
        if (
            num_heads != 64
            or compress_ratio not in (1, 2)
            or num_qo_tokens > 1024
            or not forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.seq_lens_cpu is None
            or self.token_to_kv_pool.get_extra_key_bytes_per_token(layer_id) != 288
        ):
            return False
        gather_tokens = int(forward_batch.seq_lens_cpu.sum()) // compress_ratio
        return gather_tokens >= max(32768, 192 * num_qo_tokens)

    def native_q_projection_positions(self, batch, layer_id, ratio, rows):
        # Use the exact int32 position table the consumer uses, including graph
        # padding. Other shapes keep the BF16 projector and on-chip Q RoPE.
        if (batch is None or not batch.forward_mode.is_target_verify() or rows != 1024
                or not self.native_fp8 or self.trtllm_attn or self.is_dspark_draft
                or ratio not in (0, 1, 2)):
            return None
        core = self.forward_metadata.core_attn_metadata
        if not isinstance(core, DSV4AttnMetadata) or core.positions is None:
            return None
        pos = core.positions
        if pos.shape != (rows,) or pos.dtype != torch.int32 or not pos.is_contiguous():
            return None
        pool = self.token_to_kv_pool
        main = pool.get_swa_key_buffer_radix(layer_id)
        if (pool.get_swa_key_bytes_per_token() != HEAD_DIM
                or main.stride() != (pool.get_swa_key_page_size() * HEAD_DIM, 1)):
            return None
        width = (core.swa_page_indices.shape[-1] + 63) // 64
        if ratio:
            extra = pool.get_extra_key_buffer(layer_id)
            ids = core.sparse_page_indices(ratio)
            if (ids is None or pool.get_extra_key_bytes_per_token(layer_id) != HEAD_DIM
                    or extra.stride() != (pool.get_extra_key_page_size(layer_id) * HEAD_DIM, 1)):
                return None
            width += (ids.shape[-1] + 63) // 64
        return pos if width <= 12 else None

    def _native_verify_sparse_rows(
        self, q, layer_id, forward_batch, compress_ratio, swa_cache, extra_cache,
        swa_indices, extra_indices, swa_lengths, extra_lengths,
    ):
        from sglang.kernels.ops.attention import flash_mla_interface

        if (
            forward_batch is None or not forward_batch.forward_mode.is_target_verify()
            or compress_ratio not in (1, 2) or not self.native_fp8
            or q.shape[0] <= 16 or q.shape[1:] != (64, HEAD_DIM)
            or extra_cache is None or extra_indices is None
            or (swa_indices.shape[1] + 63) // 64 + (extra_indices.shape[1] + 63) // 64 > 12
            or swa_cache.stride(0) != swa_cache.shape[1] * HEAD_DIM
            or extra_cache.stride(0) != extra_cache.shape[1] * HEAD_DIM
            or q.data_ptr() % 16 or q.stride(0) % 8
        ):
            return None
        capture_id, snapshot_type = flash_mla_interface.native_fp8_row_capture(q)
        if not capture_id:
            return None
        sources = getattr(self.model_runner.model_config.hf_text_config, "index_source_layer_ids", ())
        if not sources:
            return None

        # A fresh graph segment may start between two indexer layers. Prepare
        # from the actual input lists on the first use in *each* segment.
        # Its preparation is recorded and executes again on every replay.
        stream = torch.cuda.current_stream(q.device).cuda_stream
        table_pointers = tuple(
            x.data_ptr() if x is not None else 0
            for x in (swa_indices, extra_indices, swa_lengths, extra_lengths)
        )
        key = (
            capture_id, stream, id(forward_batch), id(self.forward_metadata), compress_ratio,
            q.shape[0], swa_cache.shape[:2], extra_cache.shape[:2],
            swa_indices.shape[1], extra_indices.shape[1], table_pointers,
            swa_indices.stride(0), extra_indices.stride(0),
        )
        previous = getattr(self, "_native_verify_rows", None)
        if previous and previous[0] == key and previous[1] + 1 == layer_id and layer_id not in sources:
            rows = previous[2]
        else:
            rows = snapshot_type()
        self._native_verify_rows = (key, layer_id, rows)
        return rows

    def _forward_mega_decode(
        self,
        *,
        q: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_page_indices: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        attn_sink: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
        forward_batch: Optional[ForwardBatch] = None,
        layer_id: Optional[int] = None,
        compress_ratio: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention import flash_mla_interface

        sparse_rows = self._native_verify_sparse_rows(
            q, layer_id, forward_batch, compress_ratio, swa_k_cache, extra_k_cache,
            swa_page_indices, extra_indices, swa_topk_lengths, extra_topk_lengths,
        )
        data, scale, _ = flash_mla_interface.flash_mla_mega_decode(
            q,
            swa_k_cache,
            swa_page_indices,
            positions,
            cos_sin_cache,
            self.softmax_scale,
            attn_sink=attn_sink,
            topk_length=swa_topk_lengths,
            extra_kv=extra_k_cache,
            extra_indices=extra_indices,
            extra_topk_length=extra_topk_lengths,
            use_legacy=not self._swa_interleaved,
            use_fp8_compute=self.native_fp8,
            sparse_rows=sparse_rows,
        )
        if self.native_fp8 and not getattr(self, "_native_fp8_decode_logged", False):
            logger.info(
                "DSV41_NATIVE_FP8_MEGA_DECODE_HIT q=%s kv_row_bytes=%d scale=1",
                tuple(q.shape),
                swa_k_cache.shape[-1],
            )
            self._native_fp8_decode_logged = True
        return data, scale

    def _forward_mega_prefill(
        self,
        *,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_length: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention import flash_mla_interface

        if self.native_fp8:
            # The existing prefill gather preserves prefix/CP/SWA addressing.
            # Uniform E4M3 rows round-trip through BF16 exactly; the cast does
            # not add another quantization step to the persistent KV values.
            native_kv = kv.to(torch.float8_e4m3fn).reshape(-1, 1, 1, HEAD_DIM)
            data, scale, _ = flash_mla_interface.flash_mla_mega_decode(
                q,
                native_kv,
                indices.squeeze(1),
                positions,
                cos_sin_cache,
                self.softmax_scale,
                attn_sink=attn_sink,
                topk_length=topk_length,
                use_fp8_compute=True,
            )
            if not getattr(self, "_native_fp8_prefill_logged", False):
                logger.info(
                    "DSV41_NATIVE_FP8_MEGA_PREFILL_HIT q=%s kv_rows=%d scale=1",
                    tuple(q.shape),
                    native_kv.shape[0],
                )
                self._native_fp8_prefill_logged = True
            return data, scale

        data, scale, _, _ = flash_mla_interface.flash_mla_mega_prefill(
            q,
            kv,
            indices,
            positions,
            cos_sin_cache,
            self.softmax_scale,
            attn_sink=attn_sink,
            topk_length=topk_length,
            use_legacy=not self._swa_interleaved,
        )
        return data, scale

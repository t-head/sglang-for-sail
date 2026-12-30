from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.deepseek_v4_backend import (
    SWA_WINDOW,
    DeepseekV4AttnBackend,
    DSV4AttnMetadata,
)
from sglang.srt.layers.dp_attention import get_eager_max_batch_size
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_parallel,
    get_platform,
    max_prefill_buffer_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

HEAD_DIM = 512


def interleave_query_rows(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    return x.view(num_heads, 32, 16, -1).transpose(0, 1).reshape(x.shape)


def pack_query(
    q: torch.Tensor, padded_heads: int, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    tokens, heads, _ = q.shape
    if out is None:
        out = q.new_zeros(tokens, padded_heads, HEAD_DIM)
    out.view(tokens, 32, padded_heads, 16)[:, :, :heads] = q.view(
        tokens, heads, 32, 16
    ).transpose(1, 2)
    return out


def max_packed_query_rows(*, max_running_requests: int, rows_per_request: int) -> int:
    graphs = get_exec().graph.cuda_graph_config
    max_bs = max(max_running_requests, graphs.decode.max_bs or 0)
    rows = get_eager_max_batch_size(max_bs) * rows_per_request
    if get_disagg().disaggregation_mode == "decode":
        return rows
    return max(
        rows,
        max_prefill_buffer_tokens(),
        graphs.prefill.max_bs or 0,
        envs.SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS.get(),
    )


def interleave_output_columns(w: torch.Tensor) -> torch.Tensor:
    return w.view(*w.shape[:-1], 8, 16, 32).transpose(-3, -2).reshape(w.shape)


def prepare_sail_wo_a(
    weight: torch.Tensor,
    weight_scale: Optional[torch.Tensor],
    groups: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare per-channel FP8 wo_a without requantizing an FP8 checkpoint.

    SAIL's channelwise linear processor transposes [G*R, D] to [D, G*R].
    Setup can run on either side of that processor during load/reload. Only
    the contraction dimension is permuted; each output row keeps its scale.
    """
    rows = groups * rank
    if weight.ndim != 2:
        raise ValueError("PPU MegaAttention wo_a must be a matrix")
    # Shape determines orientation unless both axes equal G*R. Keep the
    # unit-stride hint for square views, where shape alone would lose a transpose.
    if weight.shape[0] == rows and (weight.shape[1] != rows or weight.stride(1) == 1):
        row_weight = weight
    elif weight.shape[1] == rows and (weight.shape[0] != rows or weight.stride(0) == 1):
        row_weight = weight.t()
    else:
        raise ValueError(
            f"PPU MegaAttention wo_a expected [G*R, D] or its transpose, "
            f"got shape={tuple(weight.shape)}, stride={weight.stride()}"
        )
    if row_weight.shape[1] != 4096:
        raise ValueError("PPU MegaAttention wo_a requires D=8*512=4096")

    if weight.dtype == torch.bfloat16:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        w_fp8, scale = sglang_per_token_quant_fp8(row_weight.contiguous())
    elif weight.dtype == torch.float8_e4m3fn:
        if (
            weight_scale is None
            or weight_scale.dtype != torch.float32
            or weight_scale.numel() != rows
            or weight_scale.device != weight.device
        ):
            raise ValueError(
                "PPU MegaAttention FP8 wo_a requires one FP32 weight_scale "
                "per output channel on the weight device"
            )
        w_fp8, scale = row_weight, weight_scale
    else:
        raise ValueError(f"Unsupported PPU MegaAttention wo_a dtype: {weight.dtype}")

    # Own the buffers: later linear postprocessing/reload must not mutate a
    # graph's projection weights or leave scales aliased to loader storage.
    w_fp8 = interleave_output_columns(w_fp8.reshape(groups, rank, 4096))
    return w_fp8.contiguous().clone(), scale.reshape(
        groups, rank, 1
    ).contiguous().clone()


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
        # The paged kernel requires uniform KV. Sparse Prefill can also
        # gather interleaved packed KV before entering its own kernel.
        return (
            envs.SGLANG_OPT_DSV41_MEGA_FP8.get() and self.token_to_kv_pool.uniform_fp8
        )

    def __init__(self, model_runner: ModelRunner, **kwargs):
        super().__init__(model_runner, **kwargs)
        self.max_packed_query_rows = max_packed_query_rows(
            max_running_requests=model_runner.max_running_requests,
            rows_per_request=self.speculative_num_draft_tokens or 1,
        )
        self._packed_query: Optional[torch.Tensor] = None
        self._native_fp8_prefill_logged = False
        self._native_fp8_decode_logged = False
        self._validate_native_fp8_cp()

    def _validate_native_fp8_cp(self):
        if not self.native_fp8 or get_parallel().attn_cp_size <= 1:
            return
        from sglang.srt.layers.attention.dsa.utils import is_dsa_prefill_cp_interleave
        from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
            use_dsv4_q8kv8_sparse_prefill,
        )

        # The CP tail has an explicit row permutation; the sparse gather
        # assumes unpermuted interleave rows. Paged BF16 cannot read 512B KV.
        if (
            not is_dsa_prefill_cp_interleave()
            or self.enable_decoder_swa_bounded_replay
            or self.token_to_kv_pool.request_window is not None
            or use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend)
        ):
            raise ValueError(
                "Native FP8 512-byte KV with CP requires interleaved sparse Prefill "
                "without flashmla_sparse_q8 or SWA bounded replay"
            )

    def packed_query_buffer(
        self, rows: int, padded_heads: int, dtype: torch.dtype
    ) -> Optional[torch.Tensor]:
        # Never reallocated: captured graphs keep its address.
        if self._packed_query is None:
            assert not torch.cuda.is_current_stream_capturing()
            self._packed_query = torch.zeros(
                self.max_packed_query_rows,
                padded_heads,
                HEAD_DIM,
                dtype=dtype,
                device=self.device,
            )
        buf = self._packed_query
        assert buf.shape[1] == padded_heads and buf.dtype == dtype
        if rows > buf.shape[0]:
            return None
        return buf[:rows]

    def _mega_paged_prefill(
        self,
        forward_batch: ForwardBatch,
        *,
        num_qo_tokens: int,
        layer_id: int,
        compress_ratio: int,
        num_heads: int,
    ) -> bool:
        if self.token_to_kv_pool.uniform_fp8:
            return False
        if (
            num_heads != 64
            or compress_ratio not in (1, 2)
            or num_qo_tokens > 1024
            or not forward_batch.forward_mode.is_extend_without_speculative()
            or forward_batch.seq_lens_cpu is None
            or self.token_to_kv_pool.get_extra_key_bytes_per_token(layer_id) != 288
        ):
            return False
        if self._can_use_native_fp8_prefill(num_heads, index_width=0):
            # Prefer the sparse prefill entry; its final index width is
            # checked after constructing the gather metadata.
            return False
        gather_tokens = int(forward_batch.seq_lens_cpu.sum()) // compress_ratio
        return gather_tokens >= max(32768, 192 * num_qo_tokens)

    def native_q_projection_positions(
        self, batch, layer_id, ratio, rows, *, fused_qkv=False
    ):
        plan = self.q_projection_plan(batch, layer_id, ratio, rows, fused_qkv=fused_qkv)
        return plan[0] if plan is not None and plan[1] == torch.float8_e4m3fn else None

    def q_projection_plan(self, batch, layer_id, ratio, rows, *, fused_qkv=False):
        """Select positions and Q dtype before a packet projection writes SWA."""
        if (
            batch is None
            or rows == 0
            or self.trtllm_attn
            or self.is_dspark_draft
            or ratio not in (0, 1, 2)
        ):
            return None
        prefill = batch.forward_mode.is_extend_without_speculative()
        if fused_qkv:
            from sglang.srt.layers.ppu_dsv41_qkv import supports_packet_qkv

            # The producer also writes SWA. Require a full batch layout and
            # validate the attention consumer below before committing any KV.
            if (
                not self.native_fp8
                or not supports_packet_qkv(batch.forward_mode, rows, ratio)
                or batch.ragged_verify_layout is not None
                or getattr(self.forward_metadata, "late_layer_tail", None) is not None
            ):
                return None
        elif not prefill and not (
            batch.forward_mode.is_target_verify() and rows == 1024 and self.native_fp8
        ):
            return None

        from sglang.kernels.ops.attention import flash_mla_interface

        core = self.forward_metadata.core_attn_metadata
        if not isinstance(core, DSV4AttnMetadata) or core.positions is None:
            return None
        # Use the same rows as the consumer, including any graph padding.
        pos = core.positions[:rows] if prefill else core.positions
        if pos.shape != (rows,) or pos.dtype != torch.int32 or not pos.is_contiguous():
            return None
        if prefill:
            from sglang.kernels.ops.attention.dsv4.sparse_prefill_kernels import (
                combined_topk_width,
            )

            # Mirror the gather's padded SWA + raw top-k width before Q_B.
            # A BF16 fallback after projection would apply Q RoPE twice.
            topk = 0
            if ratio:
                raw = core.sparse_raw_indices(ratio)
                if raw is None:
                    return None
                topk = raw.shape[-1]
            width = combined_topk_width(topk, SWA_WINDOW)
            if not (
                self._can_use_native_fp8_prefill(64, width)
                and self._use_sparse_prefill(batch, num_qo_tokens=rows)
            ):
                return None
            if flash_mla_interface.supports_native_fp8_rotated_prefill(width):
                return pos, torch.float8_e4m3fn
            # Older native prefill kernels apply RoPE themselves. Request
            # unrotated BF16 directly from Q-B, never cast a rotated FP8 Q.
            return (pos, torch.bfloat16) if fused_qkv else None

        if not flash_mla_interface.supports_native_fp8_rotated_query():
            return None
        pool = self.token_to_kv_pool
        main = pool.get_swa_key_buffer_radix(layer_id)
        if pool.get_swa_key_bytes_per_token() != HEAD_DIM or main.stride() != (
            pool.get_swa_key_page_size() * HEAD_DIM,
            1,
        ):
            return None
        width = (core.swa_page_indices.shape[-1] + 63) // 64
        if ratio:
            extra = pool.get_extra_key_buffer(layer_id)
            ids = core.sparse_page_indices(ratio)
            if (
                ids is None
                or pool.get_extra_key_bytes_per_token(layer_id) != HEAD_DIM
                or extra.stride()
                != (pool.get_extra_key_page_size(layer_id) * HEAD_DIM, 1)
            ):
                return None
            width += (ids.shape[-1] + 63) // 64
        return (pos, torch.float8_e4m3fn) if width <= 12 else None

    def _native_verify_sparse_rows(
        self,
        q,
        layer_id,
        forward_batch,
        compress_ratio,
        swa_cache,
        extra_cache,
        swa_indices,
        extra_indices,
        swa_lengths,
        extra_lengths,
    ):
        from sglang.kernels.ops.attention import flash_mla_interface

        if (
            forward_batch is None
            or not forward_batch.forward_mode.is_target_verify()
            or compress_ratio not in (1, 2)
            or not self.native_fp8
            or q.shape[0] <= 16
            or q.shape[1:] != (64, HEAD_DIM)
            or extra_cache is None
            or extra_indices is None
            or (swa_indices.shape[1] + 63) // 64 + (extra_indices.shape[1] + 63) // 64
            > 12
            or swa_cache.stride(0) != swa_cache.shape[1] * HEAD_DIM
            or extra_cache.stride(0) != extra_cache.shape[1] * HEAD_DIM
            or q.data_ptr() % 16
            or q.stride(0) % 8
        ):
            return None
        capture_id, snapshot_type = flash_mla_interface.native_fp8_row_capture(q)
        if not capture_id:
            return None
        sources = getattr(
            self.model_runner.model_config.hf_text_config, "index_source_layer_ids", ()
        )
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
            capture_id,
            stream,
            id(forward_batch),
            id(self.forward_metadata),
            compress_ratio,
            q.shape[0],
            swa_cache.shape[:2],
            extra_cache.shape[:2],
            swa_indices.shape[1],
            extra_indices.shape[1],
            table_pointers,
            swa_indices.stride(0),
            extra_indices.stride(0),
        )
        previous = getattr(self, "_native_verify_rows", None)
        if (
            previous
            and previous[0] == key
            and previous[1] + 1 == layer_id
            and layer_id not in sources
        ):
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
        bf16_output: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        from sglang.kernels.ops.attention import flash_mla_interface

        native_fp8 = self.native_fp8
        if (
            native_fp8
            and forward_batch is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            # Eligible Prefill must gather the 512-byte KV first. A paged
            # Prefill fallback cannot pass this layout to the BF16 kernel.
            raise NotImplementedError(
                "512-byte MegaAttention KV requires sparse Prefill for this batch"
            )

        sparse_rows = self._native_verify_sparse_rows(
            q,
            layer_id,
            forward_batch,
            compress_ratio,
            swa_k_cache,
            extra_k_cache,
            swa_page_indices,
            extra_indices,
            swa_topk_lengths,
            extra_topk_lengths,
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
            bf16_output=bf16_output,
            use_fp8_compute=native_fp8,
            sparse_rows=sparse_rows,
        )
        if bf16_output:
            return data
        if native_fp8 and not getattr(self, "_native_fp8_decode_logged", False):
            logger.info(
                "DSV41_NATIVE_FP8_MEGA_DECODE_HIT q=%s kv_row_bytes=%d scale=1",
                tuple(q.shape),
                swa_k_cache.shape[-1],
            )
            self._native_fp8_decode_logged = True
        return data, scale

    def _can_use_native_fp8_prefill(self, num_heads: int, index_width: int) -> bool:
        if not self.is_dsv41 or not envs.SGLANG_OPT_DSV41_MEGA_FP8.get():
            return False
        platform = get_platform()
        if (
            not platform.is_sail
            or platform.device_sm != 89
            or num_heads not in (64, 128)
            or index_width > 2176
        ):
            return False
        from sglang.kernels.ops.attention import flash_mla_interface

        return flash_mla_interface.supports_native_fp8_prefill()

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
        native_fp8: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention import flash_mla_interface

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
            fp8_compute=native_fp8,
        )
        if native_fp8 and not self._native_fp8_prefill_logged:
            logger.info(
                "DSV41_NATIVE_FP8_MEGA_PREFILL_HIT q=%s kv_rows=%d scale=1",
                tuple(q.shape),
                kv.shape[0],
            )
            self._native_fp8_prefill_logged = True
        return data, scale

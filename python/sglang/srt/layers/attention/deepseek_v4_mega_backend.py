from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.dp_attention import get_eager_max_batch_size
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_platform,
    max_prefill_buffer_tokens,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

HEAD_DIM = 512

# SAIL Zhenwu M890P Direct Work-Item (WI) decode constraints & crossover thresholds.
_SAIL_DIRECT_WI_NUM_HEADS = 64
_SAIL_DIRECT_WI_SWA_BYTES_PER_TOKEN = 528
_SAIL_DIRECT_WI_EXTRA_BYTES_PER_TOKEN = 288
_SAIL_DIRECT_WI_EXTRA_TOPK = 512
_SAIL_DIRECT_WI_MAX_SM_FOR_ROW_PAD = 64
_SAIL_DIRECT_WI_COMPRESSED_MIN_ROWS_FULL = 12
_SAIL_DIRECT_WI_COMPRESSED_MIN_ROWS_SHORT = 4


@dataclass
class _SailDirectWISwaPadBuffer:
    """Static SWA metadata padded to M890P SM count so b < SM_count uses Direct WI.

    The padded query lives in one shared, SM-count-sized scratch (see
    ``_sail_query_scratch``); only the small metadata below is held per shape.
    """

    swa_page_indices: torch.Tensor
    positions: torch.Tensor
    swa_topk_lengths: torch.Tensor
    step_epoch: int = -1


@dataclass
class _SailDirectWIExtraPadBuffer:
    """Static extra-KV index/length scratch padded to (SM_count, 512)."""

    extra_indices: torch.Tensor
    extra_topk_lengths: torch.Tensor
    step_epoch: int = -1
    lengths_ptr: int = 0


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

    def __init__(self, model_runner: ModelRunner, **kwargs):
        super().__init__(model_runner, **kwargs)
        self.max_packed_query_rows = max_packed_query_rows(
            max_running_requests=model_runner.max_running_requests,
            rows_per_request=self.speculative_num_draft_tokens or 1,
        )
        self._packed_query: Optional[torch.Tensor] = None
        self._sail_wi_step_epoch: int = 0
        self._sail_dummy_extra_kv: Optional[torch.Tensor] = None
        self._sail_dummy_extra_indices: Optional[torch.Tensor] = None
        self._sail_dummy_extra_topk_lengths: Optional[torch.Tensor] = None
        self._sail_wi_swa_pad_buffers: Dict[
            Tuple[int, int], _SailDirectWISwaPadBuffer
        ] = {}
        self._sail_wi_extra_pad_buffers: Dict[
            Tuple[int, int], _SailDirectWIExtraPadBuffer
        ] = {}
        self._sail_wi_col_pad_buffers: Dict[int, torch.Tensor] = {}
        # One SM-count-sized query scratch per (min_rows, dtype); shared across
        # every batch size so distinct row counts never hold their own buffer.
        self._sail_wi_query_scratch: Dict[Tuple[int, torch.dtype], torch.Tensor] = {}
        # multi_processor_count per device, read once instead of per layer.
        self._sail_wi_sm_count_cache: Dict[torch.device, int] = {}

    def _sail_wi_sm_count(self, device: torch.device) -> int:
        sm_count = self._sail_wi_sm_count_cache.get(device)
        if sm_count is None:
            sm_count = torch.cuda.get_device_properties(device).multi_processor_count
            self._sail_wi_sm_count_cache[device] = sm_count
        return sm_count

    def _invalidate_sail_wi_step_cache(self) -> None:
        self._sail_wi_step_epoch += 1

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        self._invalidate_sail_wi_step_cache()
        return super().init_forward_metadata(forward_batch)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        self._invalidate_sail_wi_step_cache()
        return super().init_forward_metadata_in_graph(forward_batch)

    def init_forward_metadata_out_graph(
        self, forward_batch: ForwardBatch, in_capture: bool = False
    ):
        self._invalidate_sail_wi_step_cache()
        return super().init_forward_metadata_out_graph(
            forward_batch, in_capture=in_capture
        )

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch, *args, **kwargs
    ):
        self._invalidate_sail_wi_step_cache()
        return super().init_forward_metadata_for_breakable_cuda_graph_capture(
            forward_batch, *args, **kwargs
        )

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch=None,
    ) -> None:
        # Rebuilt metadata can move the SWA window even at an unchanged padded
        # row count, so drop the cached batch before the layers read it.
        self._invalidate_sail_wi_step_cache()
        return super().prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata,
            forward_batch,
            static_forward_batch=static_forward_batch,
        )

    def enter_late_layer_tail(self, forward_batch: ForwardBatch) -> tuple:
        # Switching onto the tail swaps the SWA window for the late layers.
        self._invalidate_sail_wi_step_cache()
        return super().enter_late_layer_tail(forward_batch)

    def exit_late_layer_tail(self, saved: tuple, forward_batch: ForwardBatch) -> None:
        # Restoring the full-prefill window must not reuse the tail's cached rows.
        self._invalidate_sail_wi_step_cache()
        return super().exit_late_layer_tail(saved, forward_batch)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        plat = get_platform()
        if plat.is_sail and plat.device_sm >= 89:
            if torch.cuda.is_current_stream_capturing():
                return
            cap = max(
                self.max_packed_query_rows,
                max_num_tokens,
                _SAIL_DIRECT_WI_MAX_SM_FOR_ROW_PAD,
            )
            self._ensure_sail_dummy_extra(cap, self.device)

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

    def _ensure_sail_dummy_extra(
        self, min_capacity: int, device: torch.device
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        if (
            self._sail_dummy_extra_kv is not None
            and self._sail_dummy_extra_indices is not None
            and self._sail_dummy_extra_topk_lengths is not None
            and self._sail_dummy_extra_kv.device == device
            and self._sail_dummy_extra_indices.shape[0] >= min_capacity
        ):
            return (
                self._sail_dummy_extra_kv,
                self._sail_dummy_extra_indices[:min_capacity],
                self._sail_dummy_extra_topk_lengths[:min_capacity],
            )
        if torch.cuda.is_current_stream_capturing():
            return None
        cap = max(min_capacity, self.max_packed_query_rows)
        if (
            self._sail_dummy_extra_kv is None
            or self._sail_dummy_extra_kv.device != device
        ):
            self._sail_dummy_extra_kv = torch.zeros(
                (1, 64, 1, _SAIL_DIRECT_WI_EXTRA_BYTES_PER_TOKEN),
                dtype=torch.uint8,
                device=device,
            )
        if self._sail_dummy_extra_indices is None:
            self._sail_dummy_extra_indices = torch.full(
                (cap, _SAIL_DIRECT_WI_EXTRA_TOPK),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self._sail_dummy_extra_topk_lengths = torch.zeros(
                (cap,),
                dtype=torch.int32,
                device=device,
            )
            return (
                self._sail_dummy_extra_kv,
                self._sail_dummy_extra_indices[:min_capacity],
                self._sail_dummy_extra_topk_lengths[:min_capacity],
            )
        # Never replace graph-pinned static dummy buffers after warmup. An eager
        # batch above the persistent capacity falls back to the original path
        # instead of re-filling a 512-column index tensor on every layer.
        return None

    def _sail_query_scratch(
        self, min_rows: int, dtype: torch.dtype, device: torch.device
    ) -> Optional[torch.Tensor]:
        # Always SM-count tall, independent of the batch, so one buffer serves
        # every row count. Reused (never reallocated) so captured graphs keep
        # its address.
        key = (min_rows, dtype)
        buf = self._sail_wi_query_scratch.get(key)
        if buf is not None and buf.device == device:
            return buf
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = torch.zeros(
            (min_rows, _SAIL_DIRECT_WI_NUM_HEADS, HEAD_DIM),
            dtype=dtype,
            device=device,
        )
        self._sail_wi_query_scratch[key] = buf
        return buf

    def _get_sail_swa_pad_buffer(
        self,
        rows: int,
        min_rows: int,
        swa_width: int,
        device: torch.device,
    ) -> Optional[_SailDirectWISwaPadBuffer]:
        key = (rows, swa_width)
        buf = self._sail_wi_swa_pad_buffers.get(key)
        if (
            buf is not None
            and buf.swa_page_indices.device == device
            and buf.swa_page_indices.shape[0] == min_rows
        ):
            return buf
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = _SailDirectWISwaPadBuffer(
            swa_page_indices=torch.full(
                (min_rows, swa_width), -1, dtype=torch.int32, device=device
            ),
            positions=torch.zeros((min_rows,), dtype=torch.int32, device=device),
            swa_topk_lengths=torch.zeros((min_rows,), dtype=torch.int32, device=device),
        )
        self._sail_wi_swa_pad_buffers[key] = buf
        return buf

    def _get_sail_extra_pad_buffer(
        self, rows: int, min_rows: int, extra_k: int, device: torch.device
    ) -> Optional[_SailDirectWIExtraPadBuffer]:
        key = (rows, extra_k)
        buf = self._sail_wi_extra_pad_buffers.get(key)
        if (
            buf is not None
            and buf.extra_indices.device == device
            and buf.extra_indices.shape[0] == min_rows
        ):
            return buf
        if torch.cuda.is_current_stream_capturing():
            return None
        buf = _SailDirectWIExtraPadBuffer(
            extra_indices=torch.full(
                (min_rows, _SAIL_DIRECT_WI_EXTRA_TOPK),
                -1,
                dtype=torch.int32,
                device=device,
            ),
            extra_topk_lengths=torch.zeros(
                (min_rows,), dtype=torch.int32, device=device
            ),
        )
        self._sail_wi_extra_pad_buffers[key] = buf
        return buf

    def _get_sail_col_pad_extra_indices(
        self, extra_indices: torch.Tensor
    ) -> Optional[torch.Tensor]:
        rows, extra_k = extra_indices.shape
        buf = self._sail_wi_col_pad_buffers.get(extra_k)
        if (
            buf is None
            or buf.device != extra_indices.device
            or buf.dtype != extra_indices.dtype
        ):
            if torch.cuda.is_current_stream_capturing():
                return None
            cap = max(
                rows, self.max_packed_query_rows, _SAIL_DIRECT_WI_MAX_SM_FOR_ROW_PAD
            )
            buf = torch.full(
                (cap, _SAIL_DIRECT_WI_EXTRA_TOPK),
                -1,
                dtype=extra_indices.dtype,
                device=extra_indices.device,
            )
            self._sail_wi_col_pad_buffers[extra_k] = buf
        if rows <= buf.shape[0]:
            out = buf[:rows]
            out[:, :extra_k].copy_(extra_indices)
            return out
        if torch.cuda.is_current_stream_capturing():
            return None
        return F.pad(extra_indices, (0, _SAIL_DIRECT_WI_EXTRA_TOPK - extra_k), value=-1)

    def _prepare_sail_direct_wi_inputs(
        self,
        *,
        q: torch.Tensor,
        swa_k_cache: torch.Tensor,
        swa_page_indices: torch.Tensor,
        positions: torch.Tensor,
        swa_topk_lengths: torch.Tensor,
        extra_k_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_topk_lengths: Optional[torch.Tensor],
    ) -> Optional[
        Tuple[
            int,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ]
    ]:
        # Strictly isolate M890P Direct WI unlock to SAIL SM89+ so non-SAIL
        # platforms and SM<89 hardware always take the unmodified original path.
        # The platform probes are lru-cached, so no device query runs per layer.
        plat = get_platform()
        if not plat.is_sail or not q.is_cuda or q.ndim != 3:
            return None
        rows, num_heads, head_dim = q.shape
        if (
            rows == 0
            or num_heads != _SAIL_DIRECT_WI_NUM_HEADS
            or head_dim != HEAD_DIM
            or swa_k_cache.shape[-1] != _SAIL_DIRECT_WI_SWA_BYTES_PER_TOKEN
        ):
            return None
        if plat.device_sm < 89:
            return None
        min_rows = self._sail_wi_sm_count(q.device)
        if min_rows <= 0:
            return None

        is_pure_swa = extra_k_cache is None
        if is_pure_swa:
            if extra_indices is not None or extra_topk_lengths is not None:
                return None
        else:
            if (
                extra_k_cache.shape[-1] != _SAIL_DIRECT_WI_EXTRA_BYTES_PER_TOKEN
                or extra_indices is None
                or extra_topk_lengths is None
                or extra_indices.ndim != 2
            ):
                return None
            extra_k = extra_indices.shape[-1]
            if extra_k <= 0 or extra_k > _SAIL_DIRECT_WI_EXTRA_TOPK:
                return None

        need_row_pad = rows < min_rows
        if need_row_pad:
            if min_rows > _SAIL_DIRECT_WI_MAX_SM_FOR_ROW_PAD:
                return None
            if not is_pure_swa:
                min_profitable = (
                    _SAIL_DIRECT_WI_COMPRESSED_MIN_ROWS_FULL
                    if extra_indices.shape[-1] == _SAIL_DIRECT_WI_EXTRA_TOPK
                    else _SAIL_DIRECT_WI_COMPRESSED_MIN_ROWS_SHORT
                )
                if rows < min_profitable:
                    return None
        elif not is_pure_swa and extra_indices.shape[-1] == _SAIL_DIRECT_WI_EXTRA_TOPK:
            # Already satisfies native Direct WI constraints with zero transforms.
            return None

        if not need_row_pad:
            if is_pure_swa:
                dummy = self._ensure_sail_dummy_extra(rows, q.device)
                if dummy is None:
                    return None
                d_ek, d_eidx, d_elen = dummy
                return (
                    rows,
                    q,
                    swa_page_indices,
                    positions,
                    swa_topk_lengths,
                    d_ek,
                    d_eidx,
                    d_elen,
                )
            padded_eidx = self._get_sail_col_pad_extra_indices(extra_indices)
            if padded_eidx is None:
                return None
            return (
                rows,
                q,
                swa_page_indices,
                positions,
                swa_topk_lengths,
                extra_k_cache,
                padded_eidx,
                extra_topk_lengths,
            )

        swa_buf = self._get_sail_swa_pad_buffer(
            rows, min_rows, swa_page_indices.shape[-1], q.device
        )
        q_scratch = self._sail_query_scratch(min_rows, q.dtype, q.device)
        if swa_buf is None or q_scratch is None:
            return None

        q_scratch[:rows].copy_(q)
        epoch = self._sail_wi_step_epoch
        if epoch == 0 or swa_buf.step_epoch != epoch:
            swa_buf.swa_page_indices[:rows].copy_(swa_page_indices)
            swa_buf.positions[:rows].copy_(positions)
            swa_buf.swa_topk_lengths[:rows].copy_(swa_topk_lengths)
            swa_buf.step_epoch = epoch

        if is_pure_swa:
            dummy = self._ensure_sail_dummy_extra(min_rows, q.device)
            if dummy is None:
                return None
            d_ek, d_eidx, d_elen = dummy
            return (
                rows,
                q_scratch,
                swa_buf.swa_page_indices,
                swa_buf.positions,
                swa_buf.swa_topk_lengths,
                d_ek,
                d_eidx,
                d_elen,
            )

        extra_k = extra_indices.shape[-1]
        extra_buf = self._get_sail_extra_pad_buffer(rows, min_rows, extra_k, q.device)
        if extra_buf is None:
            return None
        extra_buf.extra_indices[:rows, :extra_k].copy_(extra_indices)
        lengths_ptr = extra_topk_lengths.data_ptr()
        if (
            epoch == 0
            or extra_buf.step_epoch != epoch
            or extra_buf.lengths_ptr != lengths_ptr
        ):
            extra_buf.extra_topk_lengths[:rows].copy_(extra_topk_lengths)
            extra_buf.step_epoch = epoch
            extra_buf.lengths_ptr = lengths_ptr

        return (
            rows,
            q_scratch,
            swa_buf.swa_page_indices,
            swa_buf.positions,
            swa_buf.swa_topk_lengths,
            extra_k_cache,
            extra_buf.extra_indices,
            extra_buf.extra_topk_lengths,
        )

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
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        from sglang.kernels.ops.attention import flash_mla_interface

        orig_rows = q.shape[0]
        prepared = self._prepare_sail_direct_wi_inputs(
            q=q,
            swa_k_cache=swa_k_cache,
            swa_page_indices=swa_page_indices,
            positions=positions,
            swa_topk_lengths=swa_topk_lengths,
            extra_k_cache=extra_k_cache,
            extra_indices=extra_indices,
            extra_topk_lengths=extra_topk_lengths,
        )
        if prepared is not None:
            (
                orig_rows,
                q,
                swa_page_indices,
                positions,
                swa_topk_lengths,
                extra_k_cache,
                extra_indices,
                extra_topk_lengths,
            ) = prepared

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
        )
        if prepared is not None and data.shape[0] != orig_rows:
            return data[:orig_rows], scale[:orig_rows]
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

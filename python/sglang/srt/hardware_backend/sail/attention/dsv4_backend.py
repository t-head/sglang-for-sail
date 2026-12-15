# SPDX-License-Identifier: Apache-2.0
"""SAIL (PPU) subclasses for DeepSeek-V4 / V4.1 attention backends."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from sglang.srt.hardware_backend.sail.attention import flash_mla as sail_flash_mla
from sglang.srt.hardware_backend.sail.dsv4.config import (
    is_sail_q8kv8_sparse_prefill_supported,
    require_sail_q8kv8_flashmla_interface,
)
from sglang.srt.hardware_backend.sail.dsv4.indexer import (
    build_sail_indexer_request_indices,
    sail_paged_indexer_init_kwargs,
    sail_store_low_ratio_index_k,
)
from sglang.srt.hardware_backend.sail.dsv4.kv_layout import (
    sail_forward_prefill_sparse_q8kv8,
    sail_slice_attn_sink,
)
from sglang.srt.layers.attention.deepseek_v4_backend import (
    DeepseekV4AttnBackend,
    DeepseekV4MultiStepBackend,
)
from sglang.srt.layers.attention.deepseek_v4_mega_backend import (
    DeepseekV4MegaAttnBackend,
)
from sglang.srt.layers.attention.dsa.utils import can_dsa_prefill_cp_interleave
from sglang.srt.layers.attention.dsv4.sparse_prefill_utils import (
    use_dsv4_q8kv8_sparse_prefill,
)
from sglang.srt.runtime_context import get_exec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


class SailDeepseekV4AttnMixin:
    """SAIL-specific hooks for DeepSeek-V4 / V4.1 attention backends.

    Keeps SAIL FlashMLA bindings, Q8KV8 sparse prefill, CP sparse prefill
    admission, paged-indexer kwargs, low-ratio index-K store, and TP-local
    ``attn_sink`` slicing isolated from the shared CUDA base classes.
    """

    def _init_flashmla_functions(self) -> None:
        self._swa_interleaved = (
            self.token_to_kv_pool.get_swa_key_layout().is_interleaved
        )
        self._flash_mla_with_kvcache = functools.partial(
            sail_flash_mla.flash_mla_with_kvcache,
            use_legacy=not self._swa_interleaved,
        )
        self._flashmla_split_kv_min_topk = sail_flash_mla.SPLIT_KV_MIN_TOPK

    def _validate_q8kv8_sparse_prefill(self) -> None:
        if not is_sail_q8kv8_sparse_prefill_supported():
            raise ValueError(
                "DeepSeek-V4 flashmla_sparse_q8 prefill requires SM90 CUDA GPUs "
                "or SAIL sm89+ devices."
            )
        require_sail_q8kv8_flashmla_interface()

    def _c2_indexer_seq_lens(self, core_attn_metadata: Any) -> torch.Tensor:
        return core_attn_metadata.c2_topk_lengths_raw

    def _prepare_paged_indexer_kwargs(
        self,
        *,
        c_seq_lens: torch.Tensor,
        compress_ratio: int,
        build_paged_mqa_logits_metadata: bool,
        request_indices: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, bool, bool, dict[str, Any]]:
        c_seq_lens, req_idx, q_dtype, q_fp8_shape = sail_paged_indexer_init_kwargs(
            c_seq_lens=c_seq_lens,
            compress_ratio=compress_ratio,
            index_n_heads=self.index_n_heads,
            index_head_dim=self.index_head_dim,
            enable_deepseek_v4_fp4_indexer=self.enable_deepseek_v4_fp4_indexer,
            request_indices=request_indices,
        )
        extra = {
            "request_indices": req_idx,
            "build_paged_mqa_logits_metadata": build_paged_mqa_logits_metadata,
            "q_dtype": q_dtype,
            "q_fp8_shape": q_fp8_shape,
        }
        return c_seq_lens, compress_ratio in (1, 2), False, extra

    def _build_indexer_request_indices(
        self,
        req_pool_indices_repeated: torch.Tensor,
        num_tokens: int,
        *,
        cp_active: bool = False,
        cp_metadata: Any = None,
    ) -> torch.Tensor:
        return build_sail_indexer_request_indices(
            req_pool_indices_repeated,
            num_tokens,
            cp_active=cp_active,
            cp_metadata=cp_metadata,
        )

    def _allow_cp_sparse_prefill(self, forward_batch: ForwardBatch) -> bool:
        return can_dsa_prefill_cp_interleave(forward_batch)

    def _force_sparse_prefill_for_cp(self, cp_sparse_prefill: bool) -> bool:
        return False

    def _try_store_low_ratio_index_k(
        self,
        layer,
        latent: torch.Tensor,
        freqs: torch.Tensor,
        pool,
        slots: torch.Tensor,
    ) -> bool:
        return sail_store_low_ratio_index_k(
            layer.indexer,
            latent,
            freqs,
            pool,
            layer.layer_id,
            slots,
            layer.compress_ratio,
        )

    def _prepare_attn_sink(
        self, attn_sink: Optional[torch.Tensor], q_num_heads: int
    ) -> Optional[torch.Tensor]:
        return sail_slice_attn_sink(attn_sink, q_num_heads)

    def _use_native_q8kv8_sparse_prefill(self) -> bool:
        return (
            use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend)
            and not is_sail_q8kv8_sparse_prefill_supported()
        )

    def _call_flash_mla_sparse_fwd(
        self,
        *,
        q_flat: torch.Tensor,
        kv: torch.Tensor,
        combined_indices: torch.Tensor,
        combined_lens: torch.Tensor,
        attn_sink: Optional[torch.Tensor],
        layer_id: int,
        compress_ratio: int,
    ) -> torch.Tensor:
        if (
            use_dsv4_q8kv8_sparse_prefill(self.dsv4_prefill_backend)
            and is_sail_q8kv8_sparse_prefill_supported()
        ):
            return sail_forward_prefill_sparse_q8kv8(
                self,
                q_flat=q_flat,
                kv=kv,
                combined_indices=combined_indices,
                combined_lens=combined_lens,
                attn_sink=attn_sink,
                layer_id=layer_id,
                compress_ratio=compress_ratio,
            )
        o, _, _ = sail_flash_mla.flash_mla_sparse_fwd(
            q=q_flat,
            kv=kv,
            indices=combined_indices.unsqueeze(1),
            sm_scale=self.softmax_scale,
            d_v=self.head_dim_v,
            attn_sink=attn_sink,
            topk_length=combined_lens,
        )
        return o


class SailDeepseekV4AttnBackend(SailDeepseekV4AttnMixin, DeepseekV4AttnBackend):
    """DeepSeek-V4 / V4.1 attention backend running on SAIL FlashMLA."""


class SailDeepseekV4MegaAttnBackend(SailDeepseekV4AttnMixin, DeepseekV4MegaAttnBackend):
    """DeepSeek-V4.1 MegaAttention backend running on SAIL FlashMLA."""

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
        data, scale, _ = sail_flash_mla.flash_mla_mega_decode(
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
        data, scale, _, _ = sail_flash_mla.flash_mla_mega_prefill(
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


class SailDeepseekV4MultiStepBackend(
    SailDeepseekV4AttnMixin, DeepseekV4MultiStepBackend
):
    """Multi-step draft wrapper whose per-step backends use SAIL FlashMLA."""

    def _make_step_backend(
        self, model_runner: ModelRunner, step_id: int
    ) -> DeepseekV4AttnBackend:
        return create_sail_deepseek_v4_attn_backend(
            model_runner,
            speculative_step_id=step_id,
            topk=self.topk,
            speculative_num_steps=self.speculative_num_steps,
        )


def create_sail_deepseek_v4_attn_backend(
    model_runner: ModelRunner, **kwargs
) -> DeepseekV4AttnBackend:
    """Construct the SAIL DSV4 backend matching ``--dsv4-attn-backend``."""
    backend_name = get_exec().kernel.dsv4_attn_backend
    if backend_name == "trtllm":
        raise ValueError(
            "DeepSeek-V4 trtllm attention backend is not supported on SAIL."
        )
    cls = (
        SailDeepseekV4MegaAttnBackend
        if backend_name == "flashmla_mega"
        else SailDeepseekV4AttnBackend
    )
    return cls(model_runner, **kwargs)


def create_sail_deepseek_v4_multistep_backend(
    model_runner: ModelRunner, topk: int, speculative_num_steps: int
) -> DeepseekV4MultiStepBackend:
    """Construct the SAIL multi-step DSV4 draft attention backend."""
    if get_exec().kernel.dsv4_attn_backend == "trtllm":
        raise ValueError(
            "DeepSeek-V4 trtllm attention backend is not supported on SAIL."
        )
    return SailDeepseekV4MultiStepBackend(
        model_runner, topk=topk, speculative_num_steps=speculative_num_steps
    )

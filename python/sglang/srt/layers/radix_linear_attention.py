# Copyright 2025-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Radix linear attention."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch
from torch import nn

from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class RadixLinearAttention(nn.Module):
    """
    The Linear Attention Layer Implementation.
    """

    def __init__(
        self,
        layer_id: int,
        num_q_heads: int,
        num_k_heads: int,
        num_v_heads: int,
        head_q_dim: int,
        head_k_dim: int,
        head_v_dim: int,
        # GDN KDA Shared Weights
        conv_weights: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        bias: Optional[Union[torch.Tensor, Tuple[torch.Tensor, ...]]] = None,
        activation: str = "silu",
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
    ):
        super().__init__()
        self.layer_id = layer_id
        self.num_q_heads = num_q_heads
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_q_dim = head_q_dim
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.q_dim = num_q_heads * head_q_dim
        self.k_dim = num_k_heads * head_k_dim
        self.v_dim = num_v_heads * head_v_dim

        self.conv_weights = conv_weights
        self.bias = bias
        self.activation = activation

        self.A_log = A_log
        self.dt_bias = dt_bias
        self.lower_bound = lower_bound

    def refresh_conv_weights(self, weight: torch.Tensor) -> None:
        """Rebuild the cached convolution view after replacing its parameter."""
        if weight.dim() == 3 and weight.size(1) == 1:
            self.conv_weights = weight.view(weight.size(0), weight.size(2))
        else:
            self.conv_weights = weight.squeeze() if weight.dim() > 2 else weight

    def forward(
        self,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        output_norm=None,
    ) -> torch.Tensor:
        is_extend = forward_batch.forward_mode.is_extend()
        if (
            is_in_prefill_graph_scope()
            and is_extend
            and (
                is_in_full_prefill_graph()
                or (
                    is_in_breakable_cuda_graph()
                    and forward_batch.forward_mode.is_extend_without_speculative()
                )
            )
        ):
            # Output shape from linear attention: (1, seq_len, num_v_heads, head_v_dim)
            seq_len = mixed_qkv.shape[0]
            output = torch.empty(
                (1, seq_len, self.num_v_heads, self.head_v_dim),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )
            if is_in_breakable_cuda_graph() and _linear_extend_in_graph():
                if output_norm is not None:
                    raise ValueError(
                        "Chunk output normalization fusion does not support static prefill Graph"
                    )
                _linear_attention_with_output_impl(
                    mixed_qkv, a, b, output, self, forward_batch
                )
            else:
                self._eager_linear_attention(mixed_qkv, a, b, output, output_norm)
            return output

        # Target verify rebuilds query_start_loc from the physical padded input,
        # unlike ordinary extend where it retains the logical sequence ends.
        should_trim_padded_extend = (
            is_extend and not forward_batch.forward_mode.is_target_verify()
        )
        real_num_tokens = (
            forward_batch.global_num_token_non_padded_cpu
            if should_trim_padded_extend
            else None
        )
        if output_norm is not None or (
            real_num_tokens is not None and real_num_tokens < mixed_qkv.shape[0]
        ):
            # DP synchronization may append physical rows beyond the logical varlen
            # layout; compute its real prefix, then restore the downstream shape.
            output = torch.empty(
                (1, mixed_qkv.shape[0], self.num_v_heads, self.head_v_dim),
                dtype=mixed_qkv.dtype,
                device=mixed_qkv.device,
            )
            _linear_attention_with_output_impl(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                output=output,
                attention_layer=self,
                forward_batch=forward_batch,
                output_norm=output_norm,
            )
            return output

        return get_attn_backend().forward(
            layer=self,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
        )

    @eager_on_graph
    def _eager_linear_attention(self, mixed_qkv, a, b, output, output_norm=None):
        forward_batch = get_forward_batch()
        _linear_attention_with_output_impl(
            mixed_qkv, a, b, output, self, forward_batch, output_norm
        )


def _linear_attention_with_output_impl(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    attention_layer: RadixLinearAttention,
    forward_batch: ForwardBatch,
    output_norm=None,
) -> None:
    """Run the valid prefix, initialize padding and apply delegated normalization."""
    real_num_tokens = forward_batch.global_num_token_non_padded_cpu
    if real_num_tokens is None:
        real_num_tokens = mixed_qkv.shape[0]
    real_num_tokens = min(real_num_tokens, mixed_qkv.shape[0])
    if real_num_tokens == 0:
        # A fully masked batch (an idle DP rank) needs no attention or state
        # update, and GDN prefill kernels reject an empty varlen batch.
        output.zero_()
        return

    backend = get_attn_backend()
    norm_args = {}
    if output_norm is not None:
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        linear = (
            backend.linear_attn_backend
            if isinstance(backend, HybridLinearAttnBackend)
            else backend
        )
        z, norm = output_norm
        z = z[:real_num_tokens]
        # Check semantics before reducing the norm object to weight and eps.
        if (
            isinstance(linear, GDNAttnBackend)
            and norm.norm_before_gate
            and norm.activation == "sigmoid"
            and norm.group_size is None
            and norm.bias is None
            and linear.can_fuse_chunk_output_norm(
                attention_layer,
                forward_batch,
                mixed_qkv[:real_num_tokens],
                a.narrow(0 if a.ndim == 2 else 1, 0, real_num_tokens),
                b.narrow(0 if b.ndim == 2 else 1, 0, real_num_tokens),
                (z, norm.weight, norm.eps),
            )
        ):
            norm_args["output_norm"] = (z, norm.weight, norm.eps)

    original_out_cache_loc = forward_batch.out_cache_loc
    # Keep the original ForwardBatch object and only narrow cache locations for
    # this backend call so model/backend state is still written to the same batch.
    forward_batch.out_cache_loc = original_out_cache_loc[:real_num_tokens]
    logical_output = output[:, :real_num_tokens]
    try:
        ret = backend.forward(
            layer=attention_layer,
            forward_batch=forward_batch,
            mixed_qkv=mixed_qkv[:real_num_tokens],
            a=a.narrow(0 if a.ndim == 2 else 1, 0, real_num_tokens),
            b=b.narrow(0 if b.ndim == 2 else 1, 0, real_num_tokens),
            linear_attn_output=logical_output,
            **norm_args,
        )
    finally:
        forward_batch.out_cache_loc = original_out_cache_loc

    if output_norm is not None and not norm_args:
        ret = norm(ret.reshape(-1, ret.shape[-1]), z).view_as(logical_output)

    # FlashInfer GDN can write directly into the physical output's logical
    # prefix. Other backends return their own tensor and keep the copy fallback.
    if ret.data_ptr() != logical_output.data_ptr():
        logical_output.copy_(ret)
    # Physical padding participates in following residual, router, expert/MoE,
    # and collective operations. Keep those inputs finite and deterministic.
    output[:, real_num_tokens:].zero_()


def _linear_extend_in_graph() -> bool:
    """Whether the backend runs this breakable prefill capture's linear extend
    on static tables inside the graph (no eager break at the layer)."""
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    backend = get_attn_backend()
    return (
        isinstance(backend, HybridLinearAttnBackend)
        and backend.linear_extend_in_graph()
    )

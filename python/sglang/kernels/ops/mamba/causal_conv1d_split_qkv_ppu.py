# SPDX-License-Identifier: Apache-2.0
"""PPU SM89 Zero-Copy Split-QKV Causal Conv1D (width=4) CUDA JIT wrapper.

Reads strided `[T, q_dim + k_dim + v_dim]` BF16 `mixed_qkv` directly, updates
`conv_states` (`[num_slots, 3, D]`, dim-contiguous) in place without races,
and writes 3 separate contiguous `[T, q_dim]`, `[T, k_dim]`, `[T, v_dim]` BF16
outputs so downstream FlashKDA `q/k/v.contiguous()` calls become zero-copy
no-ops.

Controlled by `SGLANG_SAIL_KDA_SPLIT_QKV_CONV1D` (opt-in, default `"0"`).
When `packed_qkv=True`, writes into a single contiguous `[T, q_dim + k_dim + v_dim]`
buffer and returns strided views matching `causal_conv1d_fn`'s packed QKV layout
(required by SAIL PLA `flashkda_fwd` to keep the fast `bv=32` CP kernel path).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_BLOCK_D = 128


def causal_conv1d_split_qkv_ppu_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_KDA_SPLIT_QKV_CONV1D.get()


def causal_conv1d_split_qkv_ppu_covered(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    raw_conv_states: torch.Tensor,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    cache_indices: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
    activation: Optional[str] = "silu",
    cp_rank_major_size: int = 0,
) -> bool:
    if activation not in ("silu", "swish", None):
        return False
    if cache_indices is None or query_start_loc is None:
        return False
    if cp_rank_major_size > 1 and (mixed_qkv.shape[0] % int(cp_rank_major_size) != 0):
        return False
    total_dim = int(q_dim) + int(k_dim) + int(v_dim)
    if (
        q_dim <= 0
        or k_dim <= 0
        or v_dim <= 0
        or (q_dim % _BLOCK_D) != 0
        or (k_dim % _BLOCK_D) != 0
        or (v_dim % _BLOCK_D) != 0
    ):
        return False
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.shape[1] != total_dim
        or mixed_qkv.dtype != torch.bfloat16
        or not mixed_qkv.is_cuda
        or mixed_qkv.stride(1) != 1
        or (mixed_qkv.stride(0) % 4) != 0
        or (mixed_qkv.data_ptr() % 8) != 0
    ):
        return False
    dev = mixed_qkv.device
    if (
        not cache_indices.is_cuda
        or not query_start_loc.is_cuda
        or cache_indices.device != dev
        or query_start_loc.device != dev
    ):
        return False
    if (
        weight.ndim != 2
        or weight.shape != (total_dim, 4)
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or not weight.is_cuda
        or weight.device != dev
        or not weight.is_contiguous()
        or (weight.data_ptr() % (16 if weight.dtype == torch.float32 else 8)) != 0
    ):
        return False
    if bias is not None and (
        bias.ndim != 1
        or bias.shape[0] != total_dim
        or bias.dtype not in (torch.float32, torch.bfloat16)
        or not bias.is_cuda
        or bias.device != dev
        or not bias.is_contiguous()
        or (bias.data_ptr() % (16 if bias.dtype == torch.float32 else 8)) != 0
    ):
        return False
    if (
        raw_conv_states.ndim != 3
        or raw_conv_states.shape[1] != 3
        or raw_conv_states.shape[2] != total_dim
        or raw_conv_states.dtype != torch.bfloat16
        or not raw_conv_states.is_cuda
        or raw_conv_states.device != dev
        or raw_conv_states.stride(2) != 1
        or (raw_conv_states.stride(1) % 4) != 0
        or (raw_conv_states.stride(0) % 4) != 0
        or (raw_conv_states.data_ptr() % 8) != 0
    ):
        return False
    return True


def map_logical_to_rank_major_indices(
    indices: torch.Tensor,
    cp_size: int,
    rank_rows: int,
) -> torch.Tensor:
    """Map logical sequence token indices to flat CP rank-major physical row indices."""
    if cp_size <= 1:
        return indices
    return (indices % cp_size) * rank_rows + (indices // cp_size)


@cache_once
def _jit_causal_conv1d_split_qkv_ppu_module() -> Module:
    return load_jit(
        "causal_conv1d_split_qkv_ppu",
        cuda_files=["kimi_k3/causal_conv1d_split_qkv_ppu.cuh"],
        cuda_wrappers=[("run", "sglang::causal_conv1d_split_qkv_ppu::run")],
        extra_cuda_cflags=["-O3"],
    )


@register_custom_op(
    op_name="causal_conv1d_split_qkv_ppu",
    mutates_args=["raw_conv_states", "q_out", "k_out", "v_out"],
)
def _causal_conv1d_split_qkv_ppu_op(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    raw_conv_states: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    max_seqlen: int,
    has_bias: bool,
    has_init: bool,
    silu_activation: bool,
    cp_rank_major_size: int = 0,
) -> None:
    if mixed_qkv.shape[0] == 0 or q_out.shape[0] == 0 or max_seqlen <= 0:
        return
    module = _jit_causal_conv1d_split_qkv_ppu_module()
    module.run(
        mixed_qkv,
        weight,
        bias,
        raw_conv_states,
        has_initial_state,
        cache_indices,
        query_start_loc,
        q_out,
        k_out,
        v_out,
        int(q_dim),
        int(k_dim),
        int(v_dim),
        int(max_seqlen),
        bool(has_bias),
        bool(has_init),
        bool(silu_activation),
        int(cp_rank_major_size),
    )


def causal_conv1d_split_qkv_ppu(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    raw_conv_states: torch.Tensor,
    *,
    q_dim: int,
    k_dim: int,
    v_dim: int,
    has_initial_state: Optional[torch.Tensor],
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: Optional[Sequence[int]] = None,
    activation: Optional[str] = "silu",
    cp_rank_major_size: int = 0,
    output_tokens: Optional[int] = None,
    packed_qkv: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_tokens = int(mixed_qkv.shape[0])
    total_tokens = input_tokens if output_tokens is None else int(output_tokens)
    if packed_qkv:
        packed_out = torch.empty(
            (total_tokens, q_dim + k_dim + v_dim),
            dtype=mixed_qkv.dtype,
            device=mixed_qkv.device,
        )
        q_out, k_out, v_out = packed_out.split([q_dim, k_dim, v_dim], dim=-1)
    else:
        q_out = torch.empty(
            (total_tokens, q_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
        k_out = torch.empty(
            (total_tokens, k_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
        v_out = torch.empty(
            (total_tokens, v_dim), dtype=mixed_qkv.dtype, device=mixed_qkv.device
        )
    if total_tokens == 0 or input_tokens == 0:
        return q_out, k_out, v_out

    if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
        max_seqlen = int(max(seq_lens_cpu))
    else:
        max_seqlen = total_tokens

    has_init = has_initial_state is not None
    if has_init:
        init_u8 = (
            has_initial_state.view(torch.uint8)
            if has_initial_state.dtype == torch.bool
            else has_initial_state.to(torch.uint8)
        ).contiguous()
    else:
        init_u8 = torch.empty((0,), dtype=torch.uint8, device=mixed_qkv.device)

    ci_i32 = (
        cache_indices
        if cache_indices.dtype == torch.int32 and cache_indices.is_contiguous()
        else cache_indices.to(torch.int32).contiguous()
    )
    qsl_i32 = (
        query_start_loc
        if query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()
        else query_start_loc.to(torch.int32).contiguous()
    )
    bias_t = bias if bias is not None else weight

    _causal_conv1d_split_qkv_ppu_op(
        mixed_qkv,
        weight,
        bias_t,
        raw_conv_states,
        init_u8,
        ci_i32,
        qsl_i32,
        q_out,
        k_out,
        v_out,
        q_dim,
        k_dim,
        v_dim,
        max_seqlen,
        bias is not None,
        has_init,
        activation in ("silu", "swish"),
        int(cp_rank_major_size),
    )
    return q_out, k_out, v_out

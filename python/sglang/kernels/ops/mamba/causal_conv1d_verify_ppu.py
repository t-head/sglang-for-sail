# SPDX-License-Identifier: Apache-2.0
"""Zero-SMEM CUDA JIT Causal Conv1D (width=4, SiLU) verify wrapper for PPU KDA.

Reads strided `[B*T, D]` BF16 `mixed_qkv` directly without transpose, writes
contiguous `[B*T, D]` BF16 output, populates compact sliding-window scratch
(`[spec_slots+1, T+2, D]` via deduplicated `as_strided` view, or dense
`[spec_slots+1, T, 3, D]` fallback), and skips the redundant in-place
`conv_states` write during ReplaySSM verification.

Controlled by `SGLANG_SAIL_KDA_CONV1D_VERIFY` (default disabled `"0"`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_VEC = 8


def causal_conv1d_verify_ppu_enabled() -> bool:
    from sglang.srt.environ import envs

    return envs.SGLANG_SAIL_KDA_CONV1D_VERIFY.get()


def causal_conv1d_verify_ppu_covered(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: torch.Tensor,
    conv_state_indices: Optional[torch.Tensor],
    intermediate_conv_window: Optional[torch.Tensor],
    intermediate_state_indices: Optional[torch.Tensor],
    draft_token_num: int,
    activation: Optional[str] = "silu",
) -> bool:
    if activation not in ("silu", "swish"):
        return False
    if bias is not None:
        return False
    if (
        conv_state_indices is None
        or intermediate_conv_window is None
        or intermediate_state_indices is None
    ):
        return False
    if not (1 <= int(draft_token_num) <= 8):
        return False
    if (
        mixed_qkv.ndim != 2
        or mixed_qkv.dtype != torch.bfloat16
        or not mixed_qkv.is_cuda
        or mixed_qkv.stride(1) != 1
        or (mixed_qkv.stride(0) % _VEC) != 0
        or (mixed_qkv.data_ptr() % 16) != 0
    ):
        return False
    total_tokens, dim = mixed_qkv.shape
    if dim <= 0 or (dim % _VEC) != 0:
        return False
    batch_size = int(conv_state_indices.numel())
    dev = mixed_qkv.device
    if (
        conv_state_indices.ndim != 1
        or intermediate_state_indices.ndim != 1
        or not conv_state_indices.is_cuda
        or not intermediate_state_indices.is_cuda
        or conv_state_indices.device != dev
        or intermediate_state_indices.device != dev
        or intermediate_state_indices.numel() != batch_size
        or total_tokens != batch_size * int(draft_token_num)
    ):
        return False
    if (
        weight.ndim != 2
        or weight.shape != (dim, 4)
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or not weight.is_cuda
        or weight.device != dev
        or not weight.is_contiguous()
        or (weight.data_ptr() % 16) != 0
    ):
        return False
    if (
        conv_states.ndim != 3
        or conv_states.shape[1] != 3
        or conv_states.shape[2] != dim
        or conv_states.dtype != torch.bfloat16
        or not conv_states.is_cuda
        or conv_states.device != dev
        or conv_states.stride(2) != 1
        or (conv_states.stride(1) % _VEC) != 0
        or (conv_states.stride(0) % _VEC) != 0
        or (conv_states.data_ptr() % 16) != 0
    ):
        return False
    if (
        intermediate_conv_window.ndim != 4
        or intermediate_conv_window.shape[1] < int(draft_token_num)
        or intermediate_conv_window.shape[2] != 3
        or intermediate_conv_window.shape[3] != dim
        or intermediate_conv_window.dtype != torch.bfloat16
        or not intermediate_conv_window.is_cuda
        or intermediate_conv_window.device != dev
        or intermediate_conv_window.stride(3) != 1
        or (intermediate_conv_window.stride(2) % _VEC) != 0
        or (intermediate_conv_window.stride(1) % _VEC) != 0
        or (intermediate_conv_window.stride(0) % _VEC) != 0
        or (intermediate_conv_window.data_ptr() % 16) != 0
    ):
        return False
    return True


@cache_once
def _jit_causal_conv1d_verify_ppu_module() -> Module:
    return load_jit(
        "causal_conv1d_verify_ppu",
        cuda_files=["kimi_k3/causal_conv1d_verify_ppu.cuh"],
        cuda_wrappers=[("run", "sglang::causal_conv1d_verify_ppu::run")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


@register_custom_op(
    op_name="causal_conv1d_verify_ppu",
    mutates_args=["conv_states", "intermediate_conv_window", "out"],
)
def _causal_conv1d_verify_ppu_op(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    out: torch.Tensor,
    draft_token_num: int,
    update_conv_state: bool,
) -> None:
    if mixed_qkv.shape[0] == 0:
        return
    module = _jit_causal_conv1d_verify_ppu_module()
    module.run(
        mixed_qkv,
        weight,
        conv_states,
        conv_state_indices,
        intermediate_conv_window,
        intermediate_state_indices,
        out,
        int(draft_token_num),
        bool(update_conv_state),
    )


def causal_conv1d_verify_ppu(
    mixed_qkv: torch.Tensor,
    weight: torch.Tensor,
    conv_states: torch.Tensor,
    *,
    conv_state_indices: torch.Tensor,
    intermediate_conv_window: torch.Tensor,
    intermediate_state_indices: torch.Tensor,
    draft_token_num: int,
    update_conv_state: bool = False,
) -> torch.Tensor:
    out = torch.empty(
        (mixed_qkv.shape[0], mixed_qkv.shape[1]),
        dtype=mixed_qkv.dtype,
        device=mixed_qkv.device,
    )
    if mixed_qkv.shape[0] == 0:
        return out
    cs_idx = (
        conv_state_indices
        if conv_state_indices.dtype == torch.int32
        and conv_state_indices.is_contiguous()
        else conv_state_indices.to(torch.int32).contiguous()
    )
    inter_idx = (
        intermediate_state_indices
        if intermediate_state_indices.dtype == torch.int32
        and intermediate_state_indices.is_contiguous()
        else intermediate_state_indices.to(torch.int32).contiguous()
    )
    _causal_conv1d_verify_ppu_op(
        mixed_qkv,
        weight,
        conv_states,
        cs_idx,
        intermediate_conv_window,
        inter_idx,
        out,
        int(draft_token_num),
        bool(update_conv_state),
    )
    return out

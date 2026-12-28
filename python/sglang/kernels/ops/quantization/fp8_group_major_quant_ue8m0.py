from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


def make_name(name: str) -> str:
    return f"dpsk_v4_{name}"


_GROUP_SIZE = 128
_UE8M0_SCALES_PER_PACK = 4


@triton.jit
def _inverse_rope_quant_fp8(
    Input,
    Freq,
    Pos,
    Output,
    Scale,
    TOKEN_STRIDE: tl.constexpr,
    HEAD_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    columns = tl.arange(0, HEAD_DIM)
    row = Input + token.to(tl.int64) * TOKEN_STRIDE + head * HEAD_STRIDE
    tail = columns >= HEAD_DIM - ROPE_DIM
    pair = columns // 2 * 2
    position = tl.load(Pos + token).to(tl.int64)
    value = tl.load(row + columns, ~tail, 0).to(tl.float32)
    real = tl.load(row + pair, tail, 0).to(tl.float32)
    imag = tl.load(row + pair + 1, tail, 0).to(tl.float32)
    freq = Freq + position * ROPE_DIM + pair - (HEAD_DIM - ROPE_DIM)
    cos = tl.load(freq, tail, 1)
    sin = tl.load(freq + 1, tail, 0)
    rotated = tl.where(
        columns % 2 == 0,
        tl.fma(real, cos, imag * sin),
        tl.fma(imag, cos, -real * sin),
    )
    # Match the BF16 store of the standalone inverse RoPE before quantizing.
    value = tl.where(tail, rotated.to(tl.bfloat16).to(tl.float32), value)
    values = tl.reshape(value, (HEAD_DIM // BLOCK, BLOCK))
    amax = tl.maximum(tl.max(tl.abs(values), axis=1), 1.0e-10)
    scale = amax * (1.0 / 448.0)
    quantized = tl.clamp(values * (448.0 / amax)[:, None], -448.0, 448.0)
    row_id = token.to(tl.int64) * HEADS + head
    tl.store(Output + row_id * HEAD_DIM + columns, tl.reshape(quantized, (HEAD_DIM,)))
    tl.store(
        Scale + row_id * (HEAD_DIM // BLOCK) + tl.arange(0, HEAD_DIM // BLOCK), scale
    )


def inverse_rope_quant_fp8_wo_a(
    x: torch.Tensor, freqs_cis: torch.Tensor, positions: torch.Tensor, groups: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse 64-wide inverse RoPE and per-128 FP8 quantization with FP32 scales."""
    tokens, heads, head_dim = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1
    assert head_dim >= _GROUP_SIZE and triton.next_power_of_2(head_dim) == head_dim
    assert heads % groups == 0
    assert freqs_cis.dtype == torch.complex64 and freqs_cis.shape[1] == 32
    assert positions.shape == (tokens,) and positions.dtype in (
        torch.int32,
        torch.int64,
    )
    freqs = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    data = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    scales = x.new_empty((tokens, heads, head_dim // _GROUP_SIZE), dtype=torch.float32)
    if tokens:
        _inverse_rope_quant_fp8[(tokens, heads)](
            x,
            freqs,
            positions.contiguous(),
            data,
            scales,
            x.stride(0),
            x.stride(1),
            heads,
            head_dim,
            64,
            _GROUP_SIZE,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return data.view(tokens, groups, heads // groups * head_dim), scales.view(
        tokens, groups, heads // groups * (head_dim // _GROUP_SIZE)
    )


@cache_once
def _jit_module(in_dtype: torch.dtype, use_pdl: bool) -> Module:
    args = make_cpp_args(in_dtype, use_pdl)
    return load_jit(
        make_name("fp8_wo_a_group_major_quant_ue8m0"),
        *args,
        cuda_files=["deepseek_v4/fp8_wo_a_group_major_quant.cuh"],
        cuda_wrappers=[
            (
                "fp8_wo_a_group_major_quant_ue8m0",
                f"FP8WoAGroupMajorQuantUE8M0Kernel<{args}>::run",
            ),
            (
                "fp8_wo_a_group_major_quant_ue8m0_rope",
                f"FP8WoAGroupMajorQuantUE8M0RopeKernel<{args}>::run",
            ),
        ],
        # Match the AOT/JIT v2 quant path's fast-math build so FP8 rounding stays
        # bit-identical for the DSV4 wo_a replacement.
        extra_cuda_cflags=["--use_fast_math"],
    )


@register_custom_op(
    op_name="fp8_wo_a_group_major_quant_ue8m0",
    mutates_args=["output_q", "output_s"],
)
def _fp8_wo_a_group_major_quant_ue8m0_custom_op(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """Opaque custom-op boundary for the DeepSeek-V4 wo_a quant JIT kernel."""
    assert input.dtype in (torch.bfloat16, torch.float16)

    module = _jit_module(input.dtype, is_arch_support_pdl())
    module.fp8_wo_a_group_major_quant_ue8m0(input, output_q, output_s)


@debug_kernel_api
def fp8_wo_a_group_major_quant_ue8m0(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    _fp8_wo_a_group_major_quant_ue8m0_custom_op(input, output_q, output_s)


def sglang_per_token_group_quant_fp8_dsv4_wo_a(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize DSV4 wo_a activations for DeepGEMM fp8_einsum.

    The input is a [T, G, D] bf16/fp16 tensor whose hidden dimension is
    contiguous. The output codes are contiguous [T, G, D] fp8 values. Four
    UE8M0 scale exponent bytes are packed into each int32. The returned logical
    scale tensor has shape [T, G, ceil((D/128)/4)] and DeepGEMM's native
    TMA-aligned strides, so fp8_einsum can consume it without a scale-layout
    conversion kernel. Group size is fixed to 128 and the absmax floor is fixed
    to 1e-10.
    """
    x_q, x_s_storage, x_s = _allocate_wo_a_quant_outputs(x)

    if x.numel() > 0:
        fp8_wo_a_group_major_quant_ue8m0(x, x_q, x_s_storage)

    return x_q, x_s


@register_custom_op(
    op_name="fp8_wo_a_group_major_quant_ue8m0_rope",
    mutates_args=["output_q", "output_s"],
)
def _fp8_wo_a_group_major_quant_ue8m0_rope_custom_op(
    input: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    assert input.dtype == torch.bfloat16
    module = _jit_module(input.dtype, is_arch_support_pdl())
    module.fp8_wo_a_group_major_quant_ue8m0_rope(
        input, freqs_cis, positions, output_q, output_s
    )


@debug_kernel_api
def sglang_per_token_group_quant_fp8_dsv4_wo_a_with_rope(
    x: torch.Tensor,
    freqs_cis: torch.Tensor,
    positions: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fuse inverse RoPE into wo_a quantization with native packed UE8M0 scales.

    Each 512-dimensional head rotates its last 64 dimensions. Values round
    back to BF16 before absmax and FP8 conversion, matching the unfused path.
    Positions must index valid rows of freqs_cis.
    """
    if freqs_cis.is_complex():
        freqs_cis = torch.view_as_real(freqs_cis)
    freqs_cis = freqs_cis.flatten(1).contiguous()
    positions = positions.to(torch.int64).contiguous()
    assert x.dtype == torch.bfloat16 and x.shape[-1] % 512 == 0
    assert freqs_cis.dtype == torch.float32 and freqs_cis.shape[1] == 64
    x_q, x_s_storage, x_s = _allocate_wo_a_quant_outputs(x)
    if x.numel() > 0:
        _fp8_wo_a_group_major_quant_ue8m0_rope_custom_op(
            x, freqs_cis, positions, x_q, x_s_storage
        )
    return x_q, x_s


def _allocate_wo_a_quant_outputs(
    x: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_tokens, num_groups, hidden = x.shape
    hidden_groups = hidden // _GROUP_SIZE
    packed_hidden_groups = (
        hidden_groups + _UE8M0_SCALES_PER_PACK - 1
    ) // _UE8M0_SCALES_PER_PACK
    aligned_num_tokens = (
        (num_tokens + _UE8M0_SCALES_PER_PACK - 1)
        // _UE8M0_SCALES_PER_PACK
        * _UE8M0_SCALES_PER_PACK
    )
    x_q = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    x_s_storage = torch.empty(
        (num_groups, packed_hidden_groups, aligned_num_tokens),
        device=x.device,
        dtype=torch.int32,
    )

    # DeepGEMM consumes the logical [T, G, packed_hidden] view of this storage.
    x_s = x_s_storage.transpose(-1, -2)[:, :num_tokens, :].transpose(0, 1)
    return x_q, x_s_storage, x_s

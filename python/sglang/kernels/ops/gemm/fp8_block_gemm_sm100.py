"""Block-scaled FP8 GEMM on SM100 / SM103, bit-identical to the Triton W8A8 block-FP8 kernel.

e4m3 tokens with one fp32 scale per 128 K times e4m3 weights with one fp32 scale per
128 x 128 block, bf16 out: the contract of ``fp8_kernel.w8a8_block_fp8_matmul_triton``
with ``block_size == [128, 128]``, and the same arithmetic (four accumulating f8f6f4
MMAs of K 32 per 128-K tile, one fp32 multiply by the token scale, one fused
multiply-add by the weight scale, tiles in order). The operands reach the tensor core
as whole rows by TMA instead of a byte per thread.

Two tilings of that arithmetic: ``fp8_block_gemm_sm100`` puts 128 or 64 weight rows on
the MMA M axis and 16 tokens on N (small batches: one pass over the weights per 16 tokens),
and ``fp8_block_gemm_sm100_large`` puts 128 tokens on M against 128 weight rows in a
persistent kernel (everything else). ``use_small_batch_kernel`` picks between them and
``small_batch_weight_rows`` the small kernel's tile height.

Coverage: SM100 and SM103; K a multiple of 128 up to ``MAX_K``; bf16 out; contiguous
16-byte aligned operands. Everything else stays on the Triton kernel.

Kernel source: ``kernels/jit/csrc/gemm/fp8_block_gemm_sm100.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_K = 16384  # kMaxKTiles * 128: the small-batch kernel's shared-memory scale tables
# 32 and 64 never won: more CTAs of 16 tokens, or the large kernel, did
_TOKENS_PER_CTA = 16
_STAGES = {
    128: 8,
    64: 16,
}  # K tiles in flight by weight rows per CTA: 18 KB / 10 KB each
_LARGE_STAGES = 6  # 32 KB each


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


@cache_once
def num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def use_small_batch_kernel(num_tokens: int, num_out: int, k: int, sms: int) -> bool:
    """Whether the small-batch kernel beats the large-batch one here; both beat Triton.

    A small-batch CTA streams its 128 weight rows once per 16 tokens with a lighter pipeline
    than a large-batch tile, so it wins where streaming the weights is the whole cost: long
    reductions while one wave of CTAs covers the batch, and the shortest batches otherwise.
    Measured on B300 with a cold L2 (the eight GLM LoopLM shapes, M 1 to 8192); both kernels
    compute the same bits, so this only decides speed.
    """
    weight_tiles = -(-num_out // 128)
    if k >= 12288:
        one_wave = weight_tiles * -(-num_tokens // _TOKENS_PER_CTA) <= sms
        return num_tokens <= _TOKENS_PER_CTA or one_wave
    if k >= 6144:
        # past one wave of weight tiles the large kernel's tiles queue up too
        return num_tokens <= (_TOKENS_PER_CTA if weight_tiles > sms else 8)
    return False


def small_batch_weight_rows(num_tokens: int, num_out: int, sms: int) -> int:
    """64 weight rows per CTA while twice the CTAs still fit one wave, else 128.

    Halving a CTA's rows halves its share of the weight stream; on B300 that is 5-12% faster
    on the shapes the small-batch kernel serves, and slower once the grid spills a wave.
    """
    ctas = -(-num_out // 64) * -(-num_tokens // _TOKENS_PER_CTA)
    return 64 if ctas <= sms else 128


@cache_once
def _jit_module(weight_rows: int, stages: int) -> Module:
    if not is_supported_arch():
        raise RuntimeError("fp8_block_gemm_sm100 requires SM100 or SM103")
    args = make_cpp_args(weight_rows, _TOKENS_PER_CTA, stages, is_arch_support_pdl())
    return load_jit(
        "fp8_block_gemm_sm100",
        *args,
        cuda_files=["gemm/fp8_block_gemm_sm100.cuh"],
        cuda_wrappers=[("run", f"fp8_block_gemm<{args}>")],
    )


@cache_once
def _jit_large_module(stages: int) -> Module:
    if not is_supported_arch():
        raise RuntimeError("fp8_block_gemm_sm100 requires SM100 or SM103")
    args = make_cpp_args(stages, is_arch_support_pdl())
    return load_jit(
        "fp8_block_gemm_sm100_large",
        *args,
        cuda_files=["gemm/fp8_block_gemm_sm100.cuh"],
        cuda_wrappers=[("run", f"fp8_block_gemm_large<{args}>")],
    )


def fp8_block_gemm_sm100(
    x: torch.Tensor,  # [M, K] e4m3
    x_scale: torch.Tensor,  # [M, K / 128] fp32
    w: torch.Tensor,  # [N, K] e4m3
    w_scale: torch.Tensor,  # [ceil(N / 128), K / 128] fp32
    out: torch.Tensor,  # [M, N] bf16
    weight_rows: int = 128,  # 128 or 64 weight rows per CTA
) -> torch.Tensor:
    _jit_module(weight_rows, _STAGES[weight_rows]).run(out, x, x_scale, w, w_scale)
    return out


def fp8_block_gemm_sm100_large(
    x: torch.Tensor,  # [M, K] e4m3
    x_scale: torch.Tensor,  # [M, K / 128] fp32
    w: torch.Tensor,  # [N, K] e4m3
    w_scale: torch.Tensor,  # [ceil(N / 128), K / 128] fp32
    out: torch.Tensor,  # [M, N] bf16
) -> torch.Tensor:
    _jit_large_module(_LARGE_STAGES).run(out, x, x_scale, w, w_scale)
    return out

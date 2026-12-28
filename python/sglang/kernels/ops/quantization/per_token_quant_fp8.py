from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.jit.utils.compile.toolchain import cuda_home
from sglang.srt.environ import envs
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_per_token_quant_fp8_module(
    dtype: torch.dtype, use_sail_reg: bool = False
) -> Module:
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise RuntimeError(
            f"Unsupported dtype {dtype}. Supported: float16, bfloat16, float32"
        )
    # When SGLANG_SAIL_PER_TOKEN_QUANT_FP8_REG=1 on SAIL, use exact 0-ULP FP64
    # reciprocal helpers in the 1-pass register kernels instead of --use_fast_math.
    # Otherwise preserve stock release/v1.0.0 math mode and dispatch unchanged.
    use_fast_math = (
        False if use_sail_reg else (is_sail_runtime() or current_arch().is_sm(9, 0))
    )
    math_mode = (
        "sail_reg"
        if use_sail_reg
        else ("fast_math" if use_fast_math else "precise_math")
    )
    cuda_cflags = ["--use_fast_math"] if use_fast_math else []
    include_paths = []
    if is_sail_runtime():
        cuda_cflags.append("-DSGL_PER_TOKEN_QUANT_SAIL")
        if use_sail_reg:
            cuda_cflags.append("-DSGL_PER_TOKEN_QUANT_SAIL_REG")
        # Newer SAIL SDKs ship the bulk-copy PTX wrappers under include/cccl.
        if torch.cuda.get_device_capability()[0] >= 9:
            cccl = Path(cuda_home()) / "include" / "cccl"
            if (cccl / "cuda" / "ptx").is_file():
                cuda_cflags.append("-DSGL_PER_TOKEN_QUANT_SAIL_BULK")
                include_paths.append(str(cccl))
    args = make_cpp_args(dtype)
    cuda_wrappers = [
        ("per_token_quant_fp8", f"per_token_quant_fp8<{args}>"),
    ]
    if torch.version.hip is None:
        cuda_wrappers.extend(
            [
                (
                    "per_token_quant_fp8_interleave",
                    f"per_token_quant_fp8_interleave<{args}>",
                ),
                (
                    "per_token_quant_fp8_interleave_dual",
                    f"per_token_quant_fp8_interleave_dual<{args}>",
                ),
            ]
        )
    return load_jit(
        "per_token_quant_fp8",
        math_mode,
        *args,
        cuda_files=["gemm/per_token_quant_fp8.cuh"],
        cuda_wrappers=cuda_wrappers,
        extra_cuda_cflags=cuda_cflags,
        extra_include_paths=include_paths,
    )


def _view_scale_2d(output_s: torch.Tensor) -> torch.Tensor:
    return output_s.view(output_s.shape[0], 1) if output_s.ndim == 1 else output_s


@register_custom_op(
    op_name="per_token_quant_fp8",
    mutates_args=["output_q", "output_s"],
)
def per_token_quant_fp8(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
) -> None:
    """Dynamically quantize each row to FP8 E4M3."""
    use_sail_reg = is_sail_runtime() and envs.SGLANG_SAIL_PER_TOKEN_QUANT_FP8_REG.get()
    module = _jit_per_token_quant_fp8_module(input.dtype, use_sail_reg)
    module.per_token_quant_fp8(input, output_q, _view_scale_2d(output_s))


@register_custom_op(
    op_name="per_token_quant_fp8_interleave",
    mutates_args=["output_q", "output_s"],
)
def per_token_quant_fp8_interleave(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    cp_size: int,
    rank_rows: int,
    to_rank_major: bool,
) -> None:
    """Fused CP interleave_rows + dynamic per-token FP8 E4M3 quantization."""
    module = _jit_per_token_quant_fp8_module(input.dtype, is_sail_runtime())
    module.per_token_quant_fp8_interleave(
        input,
        output_q,
        _view_scale_2d(output_s),
        int(cp_size),
        int(rank_rows),
        bool(to_rank_major),
    )


@register_custom_op(
    op_name="per_token_quant_fp8_interleave_dual",
    mutates_args=["output_q", "output_s", "output_raw"],
)
def per_token_quant_fp8_interleave_dual(
    input: torch.Tensor,
    output_q: torch.Tensor,
    output_s: torch.Tensor,
    output_raw: torch.Tensor,
    cp_size: int,
    rank_rows: int,
    to_rank_major: bool,
) -> None:
    """Fused CP interleave_rows writing both FP8 E4M3 (+scale) and raw BF16 in one HBM read."""
    module = _jit_per_token_quant_fp8_module(input.dtype, is_sail_runtime())
    module.per_token_quant_fp8_interleave_dual(
        input,
        output_q,
        _view_scale_2d(output_s),
        output_raw,
        int(cp_size),
        int(rank_rows),
        bool(to_rank_major),
    )

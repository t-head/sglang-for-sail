"""Decode routed MoE (TP-MoE rank or one EP rank's local experts) for block-scaled FP8 checkpoints
(e4m3 weights, one fp32 scale per 128 x 128 block, read as the checkpoint stores them) x BF16
activations, SwiGLU, on SM100 / SM103 / SM107: a routing and a persistent FC1 + FC2 kernel
chained with PDL, launched by one call. The output is flashinfer's deferred-finalize contract
(permuted BF16 FC2 rows + expanded_idx).

Numerics: the weights are exact. Each FC input is rounded to e4m3 once, after the weight tile's
block scales are folded into it, with one scale per token (see the kernel source).

Kernel source: ``kernels/jit/csrc/moe/fp8_block_decode/moe_fp8_block.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_TOKENS = 256  # kMaxM: tokens per call
FC1_PREFETCH, FC2_PREFETCH = 2, 6


def is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(10, 7)


def is_supported_shape(num_experts: int, top_k: int, hidden: int, inter: int) -> bool:
    """Mirrors the static_asserts of the kernel source."""
    return (
        32 <= num_experts <= 1024
        and num_experts % 4 == 0
        and num_experts * MAX_TOKENS // 32 * 6 + 128 <= 48 * 1024
        and 1 <= top_k <= 4096 // MAX_TOKENS
        and hidden % 256 == 0
        and hidden <= 8192
        and inter % 128 == 0
    )


def cpp_activation(swiglu_limit: Optional[float]) -> tuple[str, str]:
    """The kernels' FC1 activation template argument and its JIT tag."""
    if swiglu_limit is None:
        return "silu_mul", "silu"
    limit = repr(float(swiglu_limit))
    return f"swiglu<{limit}f>", f"swiglu_{limit}".replace(".", "p")


@cache_once
def _jit_module(
    num_experts: int,
    top_k: int,
    hidden: int,
    inter: int,
    block_n: int,
    swiglu_limit: Optional[float] = None,
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = FC2_PREFETCH,
    domains: int = 1,
    tile_domains: bool = False,
    oversized: bool = False,
    mx: bool = False,
) -> tuple[Module, int]:
    activation, tag = cpp_activation(swiglu_limit)
    args = make_cpp_args(
        num_experts, top_k, hidden, inter, block_n, fc1_prefetch, fc2_prefetch
    )
    flags = ", ".join(str(f).lower() for f in (tile_domains, oversized, mx))
    cls = f"FP8BlockDecodeMoE<{args}, {activation}, {domains}, {flags}>"
    module = load_jit(
        "fp8_block_decode_moe",
        *args,
        tag,
        f"d{domains}",
        "tiles" if tile_domains else "experts",
        "os" if oversized else "std",
        "mx" if mx else "fold",
        cuda_files=["moe/fp8_block_decode/moe_fp8_block.cuh"],
        cuda_wrappers=[
            ("run", f"{cls}::run"),
            ("workspace_bytes", f"{cls}::workspace_bytes"),
        ],
    )
    return module, int(module.workspace_bytes())


def fp8_block_decode_moe(
    x: torch.Tensor,  # [T, H] bf16
    topk_ids: torch.Tensor,  # [T, top-k] int32 global ids, or the packed (id << 16) | bf16(weight) form
    w13: torch.Tensor,  # [E, 2 I, H] e4m3, [up; gate] in the flashinfer_trtllm runner's layout (MXFP8 one with mx)
    w13_scale: torch.Tensor,  # [E, 2 I / 128, H / 128] fp32; mx: [E, 2 I, H / 32] uint8 128x4 atoms
    w2: torch.Tensor,  # [E, H, I] e4m3
    w2_scale: torch.Tensor,  # [E, H / 128, I / 128] fp32; mx: [E, H, I / 32] uint8 128x4 atoms
    *,
    swiglu_limit: Optional[float] = None,
    expert_offset: int = 0,
    packed: bool = False,
    block_n: int = 16,  # tokens per virtual expert (MMA N); 32 measured slower at every T on SM107
    fc1_prefetch: int = FC1_PREFETCH,
    fc2_prefetch: int = FC2_PREFETCH,
    sm_domain: Optional[torch.Tensor] = None,
    tile_domains: bool = False,  # with sm_domain: the domains split each expert's tiles (MegaMoE's layout)
    oversized: bool = False,  # SM107: deeper pipeline in the oversized shared-memory carveout
    mx: bool = False,  # block-scaled MMA on the runner's MXFP8 experts; tokens and intermediate in MXFP8
    sm_margin: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Returns (gemm2_out [T * top-k, H] bf16, expanded_idx [T * top-k] int32, weights):
    out[t] = sum_k topk_weights[t, k] * gemm2_out[expanded_idx[t * top-k + k]], where expanded_idx is -1
    for ids outside the local experts [expert_offset, expert_offset + E). With `packed`, `weights` is
    the [T, top-k] bf16 half of the packed form, else None.

    `sm_domain` ([SMs] uint8, DeepGEMM's `get_sm_locality_domains()`): the experts are homed in two
    locality domains, [0, E / 2) and [E / 2, E) (`localize_fp8_block_experts`); each SM works on its
    domain's experts first. Without it the experts may live anywhere."""
    num_experts, top_k = w13.shape[0], topk_ids.shape[1]
    hidden, inter = x.shape[1], w13.shape[1] // 2
    module, workspace_bytes = _jit_module(
        num_experts,
        top_k,
        hidden,
        inter,
        block_n,
        swiglu_limit,
        fc1_prefetch,
        fc2_prefetch,
        1 if sm_domain is None else 2,
        tile_domains,
        oversized,
        mx,
    )
    num_tokens, device = x.shape[0], x.device
    rows = num_tokens * top_k
    gemm2_out = torch.empty(rows, hidden, dtype=torch.bfloat16, device=device)
    expanded_idx = torch.empty(rows, dtype=torch.int32, device=device)
    weights = (
        torch.empty(num_tokens, top_k, dtype=torch.bfloat16, device=device)
        if packed
        else None
    )
    workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
    module.run(
        x,
        topk_ids,
        w13.view(torch.uint8),
        w13_scale,
        w2.view(torch.uint8),
        w2_scale,
        expert_offset,
        workspace,
        gemm2_out,
        expanded_idx,
        weights,
        sm_domain,
        sm_margin,
    )
    return gemm2_out, expanded_idx, weights


def localize_fp8_block_experts(
    w13: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Copies of `w13` [E, 2 I, H] and `w2` [E, H, I] (same shape, strides and contents) with
    experts [0, E / 2) homed in locality domain 0 and [E / 2, E) in domain 1, for `sm_domain`."""
    from deep_gemm import locality_domain

    assert locality_domain.get_num_locality_domains() == 2
    return tuple(
        locality_domain.localize_rows(w.view(-1, w.shape[-1])).view(w.shape)
        for w in (w13, w2)
    )

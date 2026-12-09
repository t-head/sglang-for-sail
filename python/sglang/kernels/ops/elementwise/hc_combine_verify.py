"""Same-stream HC combine and branch norm for four-row M890P/M890P2 Target Verify."""

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _jit_module():
    return load_jit(
        "hc_combine_verify",
        cuda_files=["elementwise/hc_combine_verify.cuh"],
        cuda_wrappers=[
            ("gate128", "HcCombineVerify::gate128"),
            ("gate16", "HcCombineVerify::gate16"),
            ("apply_norm", "HcCombineVerify::apply_norm"),
            ("fused", "HcCombineVerify::fused"),
        ],
    )


def hc_combine_verify(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    inject_weight: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    *,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    module = _jit_module()
    combined = torch.empty_like(residual)
    normalized = torch.empty_like(residual)
    if mode == "gate_apply_norm":
        module.fused(
            block_output,
            residual,
            normed,
            inject_weight,
            norm_weight,
            combined,
            normalized,
            eps,
        )
    elif mode == "apply_norm":
        partials = torch.empty((4, 8, 4), device=residual.device, dtype=torch.float32)
        module.gate128(normed, inject_weight, partials)
        module.apply_norm(
            block_output, residual, partials, norm_weight, combined, normalized, eps
        )
    else:
        raise ValueError(f"Invalid four-row HC verify mode: {mode!r}")
    return combined, normalized

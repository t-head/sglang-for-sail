"""Request-relative QSA prefill logits from the M890 DeepGEMM AVG kernel."""

import logging
from functools import lru_cache

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.common import is_sail_runtime

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _resolve_fp8_avg_mqa_logits():
    if not is_sail_runtime() or not current_arch().is_sm(8, 9):
        return None
    try:
        from deep_gemm import fp8_mqa_avg_logits
    except ImportError:
        return None

    # Only the compressed-output ABI guarantees request-relative columns.
    signature = fp8_mqa_avg_logits.__doc__ or ""
    required = ("max_seqlen_k", "q_scale", "logits_dtype")
    if "clean_logits" in signature or not all(key in signature for key in required):
        return None
    return fp8_mqa_avg_logits


def can_use_fp8_avg_mqa(q: torch.Tensor, k: torch.Tensor) -> bool:
    return (
        q.is_cuda
        and q.device == k.device
        and q.dtype == k.dtype == torch.bfloat16
        and q.ndim == k.ndim == 3
        and q.shape[1] == 4
        and k.shape[1] == 1
        and q.shape[2] == k.shape[2]
        and q.shape[2] in (64, 128)
        and _resolve_fp8_avg_mqa_logits() is not None
    )


def _quantize_rows(x: torch.Tensor):
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8

    x = x.contiguous()
    values = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty((x.shape[0], 1), dtype=torch.float32, device=x.device)
    per_token_quant_fp8(x, values, scales)
    return values, scales.squeeze(1)


def qsa_fp8_avg_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_seqlen_k: int,
) -> torch.Tensor:
    """Score BF16 Q [M, 4, D] and packed K [N, 1, D] on SAIL SM89, D=64/128.

    The native reduction sums ReLU scores over heads and divides by sqrt(D).
    Each FP32 row starts at its own K offset. Only the first end-start
    columns are defined. The host bound must cover every compressed window.
    """
    if not isinstance(max_seqlen_k, int) or max_seqlen_k <= 0:
        raise ValueError("QSA AVG requires a positive integer max_seqlen_k")
    if not can_use_fp8_avg_mqa(q, k):
        raise ValueError("Unsupported SAIL FP8 AVG inputs or DeepGEMM interface")
    rows = q.shape[0]
    if row_starts.shape != (rows,) or row_ends.shape != (rows,):
        raise ValueError("QSA AVG requires one start and end per query row")
    if rows == 0 or k.shape[0] == 0:
        return q.new_empty((rows, max_seqlen_k), dtype=torch.float32)

    # Share one dequantization scale across all four heads of each query.
    q8, q_scale = _quantize_rows(q.flatten(1))
    k8, k_scales = _quantize_rows(k[:, 0])
    fp8_mqa_avg_logits = _resolve_fp8_avg_mqa_logits()
    logits = fp8_mqa_avg_logits(
        q8.view_as(q),
        (k8, k_scales),
        row_starts.to(device=q.device, dtype=torch.int32).contiguous(),
        row_ends.to(device=q.device, dtype=torch.int32).contiguous(),
        max_seqlen_k=max_seqlen_k,
        q_scale=q_scale,
        logits_dtype=torch.float32,
    )
    logger.info_once("QSA prefill indexer runs on SAIL DeepGEMM fp8_mqa_avg_logits")
    return logits

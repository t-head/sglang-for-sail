"""Prewarm the PPU DSV4.1 Router without running MoE or collectives."""

import logging
import time

logger = logging.getLogger(__name__)

# Bound aggregate GEMM work, not just the largest shape. This still permits
# the full 16K-chunk CP4/EP4 MegaMoE row domain (about 2.1M rows per rank).
_MAX_ROUTER_WARMUP_GEMM_ROWS = 4 << 20
# Reserve extra free memory for the GEMM library, beyond the input and output.
_ROUTER_WARMUP_RESERVE_BYTES = 256 << 20


def router_prefill_rows(
    chunk_size: int | None,
    *,
    cp_size: int,
    interleave: bool,
    attn_tp: int,
    attn_dp: int,
    tp: int,
    ep: int,
    page_size: int,
    moe_backend: str,
) -> range:
    """Return the Router's physical row domain for fixed-chunk eager prefill."""
    widths = (cp_size, attn_tp, attn_dp, tp, ep, page_size)
    if any(type(width) is not int or width < 1 for width in widths):
        return range(0)
    if type(chunk_size) is not int or not 0 < chunk_size <= 1 << 20:
        return range(0)
    if cp_size > 1:
        if (
            chunk_size < cp_size
            or not interleave
            or moe_backend not in ("none", "megamoe", "deepep", "mori")
        ):
            return range(0)
        # Interleave first distributes logical rows, then pads their common
        # physical extent to a CP-width multiple (layers/cp/padding.py).
        logical = (chunk_size + cp_size - 1) // cp_size
        max_rows = (logical + cp_size - 1) // cp_size * cp_size
        factor = cp_size if moe_backend == "none" else 1
        if max_rows * factor > 1 << 20:
            return range(0)
        return range(cp_size * factor, max_rows * factor + 1, cp_size * factor)
    if (
        attn_tp == 1
        and attn_dp == tp == ep
        and attn_dp > 1
        and moe_backend == "megamoe"
        and chunk_size % page_size == 0
    ):
        return range(1, chunk_size + 1)
    return range(0)


def prewarm_dsv41_router(
    *, model, chunk_size, is_mixed_chunk, page_size, stream
) -> None:
    from sglang.srt.layers.cp.base import get_cp_strategy, is_interleave
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    cfg = get_exec()
    parallel = get_parallel()
    if (
        is_mixed_chunk
        or get_schedule().enable_dynamic_chunking
        or cfg.features.enable_encoder_swa_bounded_replay
        or cfg.graph.cuda_graph_config.prefill.backend != Backend.DISABLED
    ):
        return
    strategy = get_cp_strategy()
    if strategy is None and parallel.enable_prefill_cp:
        return
    rows = router_prefill_rows(
        chunk_size,
        cp_size=1 if strategy is None else strategy.cp_size,
        interleave=is_interleave(),
        attn_tp=parallel.attn_tp_size,
        attn_dp=parallel.attn_dp_size,
        tp=parallel.tp_size,
        ep=parallel.moe_ep_size,
        page_size=page_size,
        moe_backend=get_moe_a2a_backend().value,
    )
    if not rows:
        return
    prepare_router(model.model.layers, rows=rows, stream=stream)


def prepare_router(layers, *, rows: range, stream) -> None:
    import torch

    from sglang.kernels.ops.gemm import bf16_fp32
    from sglang.srt.models import deepseek_v2

    # These are the guards in MoEGate.forward for its BF16 cuBLAS path.
    if (
        not deepseek_v2._is_cuda
        or deepseek_v2._use_aiter
        or deepseek_v2.get_exec().deterministic.enable_deterministic_inference
        or bf16_fp32._linear_bf16_fp32_algo != "cublas"
    ):
        return
    for layer in layers:
        mlp = getattr(layer, "mlp", None)
        gate = getattr(mlp, "gate", None)
        if getattr(mlp, "is_hash", True) or type(gate) is not deepseek_v2.MoEGate:
            continue
        weight = gate.weight
        if (
            weight.device.type == "cuda"
            and weight.dtype == torch.bfloat16
            and tuple(weight.shape) == (384, 5120)
            and weight.is_contiguous()
            and not deepseek_v2.use_intel_amx_backend(gate)
        ):
            break
    else:
        return
    skip = (gate.tiny_router_gemm_max_tokens - rows.start) // rows.step + 1
    rows = rows[max(0, skip) :]
    if not rows:
        return
    work = len(rows) * (rows[0] + rows[-1]) // 2
    if work > _MAX_ROUTER_WARMUP_GEMM_ROWS:
        logger.warning(
            "Skipping DSV4.1 PPU Router warmup: %d GEMM rows over the %d-row budget",
            work,
            _MAX_ROUTER_WARMUP_GEMM_ROWS,
        )
        return
    if stream is None or stream.device != weight.device:
        raise ValueError(
            "Router warmup must use the serving stream on its weight device"
        )
    tic = time.perf_counter()
    with torch.cuda.device(weight.device):
        caller = torch.cuda.current_stream()
        with torch.cuda.stream(stream), torch.inference_mode():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Router warmup must run outside graph capture")
            # BF16 input plus the largest FP32 result; this is a lower bound on
            # actual demand. A typed OOM is still possible after this check.
            row_bytes = weight.shape[1] * weight.element_size() + weight.shape[0] * 4
            required = rows[-1] * row_bytes + _ROUTER_WARMUP_RESERVE_BYTES
            free, _ = torch.cuda.mem_get_info(weight.device)
            if free < required:
                logger.warning(
                    "Skipping DSV4.1 PPU Router warmup: need at least %d free bytes, "
                    "have %d",
                    required,
                    free,
                )
                return
            if stream != caller:
                stream.wait_stream(caller)
            try:
                private = torch.zeros(
                    (rows[-1], weight.shape[1]),
                    dtype=weight.dtype,
                    device=weight.device,
                )
                for n in rows:
                    result = bf16_fp32.linear_bf16_fp32(private[:n], weight)
                    if result.dtype != torch.float32 or result.shape != (
                        n,
                        weight.shape[0],
                    ):
                        raise RuntimeError("Unexpected output from Router BF16 warmup")
                    del result
            except torch.OutOfMemoryError:
                logger.warning("Stopped optional DSV4.1 PPU Router warmup after OOM")
                stream.synchronize()
                return
            stream.synchronize()
    logger.info(
        "DSv4.1 PPU Router warmed %d row shapes in %.2fs",
        len(rows),
        time.perf_counter() - tic,
    )

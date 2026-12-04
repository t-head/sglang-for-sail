"""Compile the PPU DSV4.1 TF32 prenorm kernels before eager prefill."""

import logging
import time
from contextlib import contextmanager

logger = logging.getLogger(__name__)


def tf32_prefill_rows(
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
    min_rows: int,
) -> range:
    """Visit local logical tails as well as the physical padded CP extent."""
    widths = (cp_size, attn_tp, attn_dp, tp, ep, page_size, min_rows)
    if any(type(width) is not int or width < 1 for width in widths):
        return range(0)
    if type(chunk_size) is not int or chunk_size < 1:
        return range(0)
    if cp_size > 1:
        if (
            chunk_size < cp_size
            or not interleave
            or moe_backend not in ("none", "megamoe", "deepep", "mori")
        ):
            return range(0)
        logical = (chunk_size + cp_size - 1) // cp_size
        max_rows = (logical + cp_size - 1) // cp_size * cp_size
    elif (
        attn_tp == 1
        and attn_dp == tp == ep
        and attn_dp > 1
        and moe_backend == "megamoe"
        and chunk_size % page_size == 0
    ):
        max_rows = chunk_size
    else:
        return range(0)
    return range(max_rows, min_rows - 1, -1)


@contextmanager
def _compile_only(deep_gemm):
    previous = deep_gemm.get_compile_mode()
    try:
        deep_gemm.set_compile_mode(1)
        if deep_gemm.get_compile_mode() != 1:
            raise RuntimeError("DeepGEMM did not enter compile-only mode")
        yield
    finally:
        deep_gemm.set_compile_mode(previous)


def _compile_rows(deep_gemm, rows: range, weight, x, dot, sq, stream) -> None:
    with _compile_only(deep_gemm):
        for m in rows:
            # SAIL's serving ABI requires the explicit single split-k axis.
            deep_gemm.tf32_hc_prenorm_gemm(
                x[:m], weight, dot[:m].unsqueeze(0), sq[:m].unsqueeze(0), num_splits=1
            )
        stream.synchronize()


def _prepare_tf32(layers, *, rows: range, stream) -> None:
    import deep_gemm
    import torch

    if not all(
        callable(getattr(deep_gemm, name, None))
        for name in ("get_compile_mode", "set_compile_mode", "tf32_hc_prenorm_gemm")
    ):
        logger.warning("Skipping DSv4.1 PPU TF32 warmup: compile-only API unavailable")
        return
    for layer in layers:
        weight = getattr(layer, "hc_attn_fn", None)
        if (
            weight is not None
            and weight.device.type == "cuda"
            and weight.dtype == torch.float32
            and tuple(weight.shape) == (24, 20480)
            and weight.is_contiguous()
        ):
            break
    else:
        return
    if stream is None or stream.device != weight.device:
        raise ValueError("TF32 warmup must use the serving stream on its weight device")

    largest = rows[0]
    if largest > 32768:
        logger.warning(
            "Skipping DSv4.1 PPU TF32 warmup: %d local rows exceed 32768", largest
        )
        return
    n, k = weight.shape
    tic = time.perf_counter()
    with torch.cuda.device(weight.device):
        caller = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("TF32 warmup must run outside graph capture")
        with torch.cuda.stream(stream), torch.inference_mode():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("TF32 serving stream is capturing during warmup")
            free_bytes, _ = torch.cuda.mem_get_info(weight.device)
            workspace_bytes = largest * (2 * k + 4 * n + 4)
            if free_bytes < workspace_bytes + (256 << 20):
                logger.warning(
                    "Skipping DSv4.1 PPU TF32 warmup: insufficient device memory"
                )
                return
            if stream != caller:
                stream.wait_stream(caller)
            # No tensor values are read in compile-only mode.
            x = torch.empty((largest, k), dtype=torch.bfloat16, device=weight.device)
            dot = torch.empty((largest, n), dtype=torch.float32, device=weight.device)
            sq = torch.empty((largest,), dtype=torch.float32, device=weight.device)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                _compile_rows(deep_gemm, rows, weight, x, dot, sq, stream)
    logger.info(
        "DSv4.1 PPU TF32 prenorm warmed %d local row counts (%d–%d) in %.2fs",
        len(rows),
        rows[-1],
        largest,
        time.perf_counter() - tic,
    )


def resolve_dsv41_prefill_warmup(scheduler):
    """Return the published model, serving stream, and fixed eager row domain."""
    from sglang.srt.runtime_context import get_disagg, get_platform, get_serving

    if (
        not get_platform().is_sail
        or get_disagg().disaggregation_mode == "decode"
        or "prefill_shapes" not in (get_serving().warmups or "").split(",")
    ):
        return
    runner = scheduler.tp_worker.model_runner
    model = runner.model
    if (
        runner.is_draft_worker
        or getattr(getattr(model, "config", None), "model_type", None) != "deepseek_v41"
    ):
        return

    from sglang.srt.layers.cp.base import get_cp_strategy, is_interleave
    from sglang.srt.layers.deep_gemm_wrapper.configurer import ENABLE_JIT_DEEPGEMM
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    cfg = get_exec()
    parallel = get_parallel()
    if (
        not ENABLE_JIT_DEEPGEMM
        or scheduler.is_mixed_chunk
        or get_schedule().enable_dynamic_chunking
        or cfg.features.enable_encoder_swa_bounded_replay
        or cfg.graph.cuda_graph_config.prefill.backend != Backend.DISABLED
    ):
        return
    strategy = get_cp_strategy()
    if strategy is None and parallel.enable_prefill_cp:
        return
    rows = tf32_prefill_rows(
        scheduler.chunked_prefill_size,
        cp_size=1 if strategy is None else strategy.cp_size,
        interleave=is_interleave(),
        attn_tp=parallel.attn_tp_size,
        attn_dp=parallel.attn_dp_size,
        tp=parallel.tp_size,
        ep=parallel.moe_ep_size,
        page_size=scheduler.page_size,
        moe_backend=get_moe_a2a_backend().value,
        min_rows=1,
    )
    if rows:
        stream = (
            scheduler.forward_stream
            if scheduler.enable_overlap or parallel.pp_size > 1
            else scheduler.schedule_stream
        )
        return model, stream, rows


def prewarm_dsv41_tf32(scheduler) -> None:
    from sglang.srt.environ import envs

    if not envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get():
        return
    plan = resolve_dsv41_prefill_warmup(scheduler)
    if plan is None:
        return
    model, stream, rows = plan
    if not (
        envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        or envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.get()
    ):
        from sglang.srt.models.deepseek_v4 import _HC_PRENORM_DEEPGEMM_MIN_TOKENS

        rows = range(rows.start, _HC_PRENORM_DEEPGEMM_MIN_TOKENS - 1, -1)
    if rows:
        _prepare_tf32(model.model.layers, rows=rows, stream=stream)

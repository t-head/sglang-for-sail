"""Prepare BF16-only MegaMHC signatures on the PPU eager prefill stream."""

import logging
import time
from types import SimpleNamespace

from sglang.srt.models.deepseek_v4_tf32_warmup import (
    _compile_only,
    resolve_dsv41_prefill_warmup,
)

logger = logging.getLogger(__name__)
_SENTINEL = -128


def _compile_bf16_rows(deep_gemm, launch, rows, out, stream) -> bool:
    if deep_gemm.get_compile_mode() != 0:
        return False
    first = tuple(t[:1] for t in out)
    for tensor in out:
        tensor.fill_(_SENTINEL)

    def untouched(tensors):
        return all(bool((tensor == _SENTINEL).all()) for tensor in tensors)

    with _compile_only(deep_gemm):
        launch(1)
        stream.synchronize()
        if not untouched(first):
            return False
        for rows_local in rows:
            if rows_local != 1:
                launch(rows_local)
        stream.synchronize()
        if not untouched(out):
            return False
    # Native per-stream barriers need a real launch, not only a loaded binary.
    launch(1)
    stream.synchronize()
    return True


def _valid_boundary(hc, torch):
    if hc is None or hc.cfg.hidden != 5120 or hc.cfg.sinkhorn_iters < 1:
        return False
    weight = hc.norm.weight
    tensors = (
        (hc.fn, (24, 20480), torch.float32),
        (hc.scale, (3,), torch.float32),
        (hc.base, (24,), torch.float32),
        (weight, (5120,), torch.bfloat16),
    )
    return weight.device.type == "cuda" and all(
        t.device == weight.device
        and t.dtype == dtype
        and tuple(t.shape) == shape
        and t.is_contiguous()
        for t, shape, dtype in tensors
    )


def _prepare_bf16(hc, *, rows, stream):
    import deep_gemm
    import torch

    from sglang.kernels.ops.layernorm.mhc_mega import mhc_mega_boundary

    if not all(
        callable(getattr(deep_gemm, name, None))
        for name in ("get_compile_mode", "set_compile_mode")
    ):
        logger.warning("Skipping DSv4.1 BF16 MegaMHC warmup: no compile-only API")
        return
    largest = rows[0]
    if largest > 32768:
        logger.warning("Skipping DSv4.1 BF16 MegaMHC warmup: %d local rows", largest)
        return
    weight = hc.norm.weight
    device = weight.device
    if stream is None or stream.device != device:
        raise ValueError(
            "MegaMHC warmup must use the serving stream on its weight device"
        )
    tic = time.perf_counter()
    with torch.cuda.device(device):
        caller = torch.cuda.current_stream()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MegaMHC warmup must run outside graph capture")
        with torch.cuda.stream(stream), torch.inference_mode():
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MegaMHC serving stream is capturing during warmup")
            # BF16 x/residual and outputs, plus two FP32 4+4+16 mixes.
            private_bytes = largest * (20 * hc.cfg.hidden + 192)
            free_bytes, _ = torch.cuda.mem_get_info(device)
            if free_bytes < private_bytes + (512 << 20):
                logger.warning("Skipping DSv4.1 BF16 MegaMHC warmup: low device memory")
                return
            if stream != caller:
                stream.wait_stream(caller)
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                rr, h = largest, hc.cfg.hidden
                x = torch.zeros((rr, h), device=device, dtype=torch.bfloat16)
                residual = torch.zeros((rr, 4, h), device=device, dtype=torch.bfloat16)
                post = torch.zeros((rr, 4), device=device, dtype=torch.float32)
                pre = torch.ones_like(post)
                comb = torch.zeros((rr, 4, 4), device=device, dtype=torch.float32)
                next_pre = torch.empty((rr, 4, 1), device=device, dtype=torch.float32)
                out = (
                    torch.empty_like(residual),
                    torch.empty_like(x),
                    next_pre,
                    torch.empty_like(next_pre),
                    torch.empty_like(comb),
                )

                def launch(m):
                    mhc_mega_boundary(
                        x[:m],
                        residual[:m],
                        pre[:m],
                        post[:m],
                        comb[:m],
                        hc.fn,
                        hc.scale,
                        hc.base,
                        weight,
                        hc.cfg.rms_eps,
                        hc.cfg.eps,
                        hc.norm.variance_epsilon,
                        hc.cfg.sinkhorn_iters,
                        out=tuple(t[:m] for t in out),
                    )

                compiled = _compile_bf16_rows(deep_gemm, launch, rows, out, stream)
    if compiled:
        logger.info(
            "DSv4.1 BF16 MegaMHC warmed %d local row counts in %.2fs",
            len(rows),
            time.perf_counter() - tic,
        )
    else:
        logger.warning("Skipping DSv4.1 BF16 MegaMHC sweep: compile-only check failed")


def prewarm_dsv41_mega_mhc(
    *, model, chunk_size, is_mixed_chunk, page_size, stream
) -> None:
    from sglang.srt.environ import envs

    if not envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.get():
        return
    plan = resolve_dsv41_prefill_warmup(
        model=model,
        chunk_size=chunk_size,
        is_mixed_chunk=is_mixed_chunk,
        page_size=page_size,
        stream=stream,
    )
    if plan is None:
        return
    model, stream, rows = plan

    import torch

    from sglang.srt.layers.cp.base import is_interleave
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.deepseek_v4_mhc import _can_use_mega_mhc

    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=(
            InterleaveContextParallelMetadata() if is_interleave() else None
        ),
    )
    for layer in model.model.layers:
        hc = getattr(layer, "attn_hc", None)
        if _valid_boundary(hc, torch) and _can_use_mega_mhc(hc.cfg, batch):
            _prepare_bf16(hc, rows=rows, stream=stream)
            return

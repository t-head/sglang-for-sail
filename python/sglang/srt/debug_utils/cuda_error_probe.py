"""Inspect the calling thread's CUDA error state without clearing it."""

import ctypes
import logging
from contextlib import contextmanager
from functools import cache

import torch

logger = logging.getLogger(__name__)


@cache
def _load_peek():
    from sglang.srt.distributed.device_communicators.cuda_wrapper import (
        find_loaded_library,
    )

    try:
        path = find_loaded_library("libcudart")
        if not path or "stub" in path:
            raise OSError("no loaded CUDA runtime")
        peek = ctypes.CDLL(path).cudaPeekAtLastError
    except (OSError, AttributeError) as exc:
        logger.warning("[cuda-peek] cudaPeekAtLastError unavailable: %s", exc)
        return None
    peek.argtypes = []
    peek.restype = ctypes.c_int
    return peek


def peek_cuda_error():
    peek = _load_peek()
    return peek() if peek is not None else "unavailable"


@contextmanager
def trace_cuda_op(name: str, *, shape, dtype, device, count: int = 1):
    before = peek_cuda_error()
    try:
        yield
    finally:
        after = peek_cuda_error()
        # Query the stream after both probes so it cannot perturb the measurement.
        try:
            stream = torch.cuda.current_stream(device)
            handle = hex(stream.cuda_stream)
            device = stream.device
        except RuntimeError as exc:
            handle = f"unavailable ({exc})"
        logger.info(
            "[cuda-peek] op=%s stream=%s shape=%s dtype=%s device=%s count=%d "
            "before=%s after=%s",
            name,
            handle,
            tuple(shape),
            dtype,
            device,
            count,
            before,
            after,
        )

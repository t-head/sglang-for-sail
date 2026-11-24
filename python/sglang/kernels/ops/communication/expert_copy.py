"""Asynchronous copies into peer-visible expert staging memory."""

from functools import cache
from pathlib import Path


@cache
def load_expert_copy():
    """Preload during EP capability negotiation, before any transfer is issued."""
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    source = Path(__file__).resolve().parents[2] / "jit/csrc/eplb/copy_engine.cu"
    return load_extension_with_recovery(
        "sglang_eplb_copy_engine", [str(source)], extra_cuda_cflags=["-O3"]
    )


def enqueue_expert_copies(
    src: list[int], dst: list[int], sizes: list[int], stream: int
) -> None:
    """Enqueue byte ranges. The caller owns both allocations until stream completion."""
    load_expert_copy().enqueue_memcpy_batch(src, dst, sizes, stream)

"""Row-wise top-k of a score matrix, resolved once per platform."""

from __future__ import annotations

import torch

from sglang._lazy_import import LazyImport
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    # Resolved on first call, like the renorm kernels.
    _flashinfer_top_k = LazyImport("flashinfer", "top_k")
else:
    _flashinfer_top_k = None


def radix_topk(scores: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest values of each row of ``scores`` and their int64 ids,
    sorted descending.

    FlashInfer's radix select reads each row once and is several times faster
    than ``torch.topk`` on a large vocabulary. It runs in deterministic mode:
    when values tie at the k-th place, which of the tied ids are returned is
    fixed for a given input, but it may differ from ``torch.topk``'s choice.
    Without FlashInfer, or for a tensor that is not on the GPU, this is
    ``torch.topk``.
    """
    if _flashinfer_top_k is not None and scores.is_cuda:
        # FlashInfer only reads dense rows.
        return _flashinfer_top_k(
            scores.contiguous(), k, sorted=True, deterministic=True
        )
    return torch.topk(scores, k, dim=-1)


def ppu_deepselect_topk(
    scores: torch.Tensor, k: int, *, sorted: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select FP32 candidates with int32 indices using the PPU wheel."""
    try:
        from deep_select.interface import get_stride_requirement, topk
    except ImportError as exc:
        raise RuntimeError("PPU DeepSelect sampling requires its FP32 wheel.") from exc

    alignment, _ = get_stride_requirement()
    if scores.stride(1) != 1 or scores.stride(0) * scores.element_size() % alignment:
        # Keep the vocabulary length in the view; pad only its backing stride.
        width = scores.shape[1]
        multiple = alignment // scores.element_size()
        padded_width = ((width + multiple - 1) // multiple) * multiple
        padded = scores.new_empty((scores.shape[0], padded_width))[:, :width]
        padded.copy_(scores)
        scores = padded
    values, ids = topk(
        scores, k, sorted=sorted, sorted_index=False, indices_type=torch.int32
    )
    assert values is not None
    return values, ids


__all__ = ["ppu_deepselect_topk", "radix_topk"]

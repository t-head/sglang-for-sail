"""Experimental rank-local DSpark greedy accept replay for PPU Attention DP."""

import logging
from typing import NamedTuple

import torch

from .dspark_verify import AcceptOuts

logger = logging.getLogger(__name__)


class _Slot(NamedTuple):
    graph: torch.cuda.CUDAGraph
    inputs: tuple[torch.Tensor, ...]
    logits: torch.Tensor
    output: AcceptOuts


class PpuLocalAcceptGraph:
    def __init__(self, bs: int):
        self.bs = bs
        self.disabled = False
        self._slots: dict[int, _Slot] = {}
        self._next_slot = 0
        self._capture_stream = None

    def run(self, accept, *, logits, candidates, prefix_lens, draft_tokens):
        """Use only local live rows. The target Graph owns the logits storage."""
        if self.disabled or candidates.shape[0] != self.bs:
            return None
        if logits.shape[0] != candidates.numel() or prefix_lens.shape != (self.bs,):
            return None
        inputs = candidates, prefix_lens, draft_tokens
        slot_id = self._next_slot
        slot = self._slots.get(slot_id)
        if slot is None:
            # Warm and compare against the unchanged eager accept on the same step.
            expected = accept(*inputs)
            stable = tuple(torch.empty_like(t) for t in inputs)
            for dst, src in zip(stable, inputs, strict=True):
                dst.copy_(src)
            try:
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(device=logits.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(
                    graph,
                    stream=self._capture_stream,
                    capture_error_mode="thread_local",
                ):
                    captured = accept(*stable)
                graph.replay()
                for name in AcceptOuts.__struct_fields__:
                    if not torch.equal(
                        getattr(expected, name), getattr(captured, name)
                    ):
                        raise RuntimeError(f"eager/replay mismatch in {name}")
            except RuntimeError:
                self.disabled = True
                logger.exception("PPU DSpark local accept Graph disabled")
                return expected
            self._slots[slot_id] = _Slot(graph, stable, logits, captured)
            logger.info(
                "PPU DSpark local accept Graph validated: bs=%d slot=%d",
                self.bs,
                slot_id,
            )
            result = captured
        else:
            if (
                logits.data_ptr() != slot.logits.data_ptr()
                or logits.shape != slot.logits.shape
                or logits.stride() != slot.logits.stride()
            ):
                return None
            for dst, src in zip(slot.inputs, inputs, strict=True):
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    return None
                dst.copy_(src)
            slot.graph.replay()
            result = slot.output
        # Overlap retains one earlier result for asynchronous D2H. Do not let
        # the next replay overwrite that result's allocations.
        self._next_slot = 1 - slot_id
        return result

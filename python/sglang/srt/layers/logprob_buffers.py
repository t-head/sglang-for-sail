"""Contiguous output logprobs for overlapped Decode readback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from sglang.srt.utils.device import is_pin_memory_available


@dataclass
class PackedDecodeLogprobs:
    # One int32 word per scalar: selected FP32 logprob, top-k FP32 logprobs
    # (bit views), then top-k vocabulary IDs. Columns keep their sampler order.
    device_buffer: torch.Tensor | None
    batch_size: int
    rows_per_request: int
    top_counts: tuple[int, ...]
    host_buffer: torch.Tensor | None = None

    @classmethod
    def pack(
        cls,
        selected: torch.Tensor,
        top_values: torch.Tensor,
        top_ids: torch.Tensor,
        top_counts: Sequence[int],
    ) -> PackedDecodeLogprobs:
        assert selected.dtype == top_values.dtype == torch.float32
        assert top_values.shape == top_ids.shape
        assert top_values.shape[0] == selected.numel()
        assert len(top_counts) == selected.shape[0]
        width = top_values.shape[1]
        packed = torch.cat(
            (
                selected.reshape(-1, 1).view(torch.int32),
                top_values.contiguous().view(torch.int32),
                top_ids.to(torch.int32),
            ),
            dim=1,
        )
        return cls(
            packed,
            selected.shape[0],
            selected.shape[1],
            tuple(min(n, width) for n in top_counts),
        )

    def copy_to_host(self) -> None:
        src = self.device_buffer
        assert src is not None and self.host_buffer is None
        if src.is_cpu:
            self.host_buffer = src
        elif is_pin_memory_available(src.device):
            host = torch.empty_like(src, device="cpu", pin_memory=True)
            host.copy_(src, non_blocking=True)
            self.host_buffer = host
        else:
            self.host_buffer = src.cpu()
        # This batch owns src until the consumer waits for its copy_done event.
        # Holding it across that event makes allocator record_stream unnecessary.

    def host_words_after_copy(self) -> np.ndarray:
        host = self.host_buffer
        assert host is not None
        self.device_buffer = None
        return host.numpy()

    def unpack_after_copy(self) -> tuple[list, list, list]:
        host = self.host_buffer
        assert host is not None
        self.device_buffer = None
        width = (host.shape[1] - 1) // 2
        score_words = host.view(torch.float32)
        selected = score_words[:, 0]
        selected = selected.view(self.batch_size, self.rows_per_request).tolist()
        values = score_words[:, 1 : 1 + width].tolist()
        ids = host[:, 1 + width :].tolist()
        if any(n != width for n in self.top_counts):
            # Only mixed top-k counts need trimming, and only on the ready CPU data.
            for request, count in enumerate(self.top_counts):
                if count == width:
                    continue
                start = request * self.rows_per_request
                for row in range(start, start + self.rows_per_request):
                    values[row] = values[row][:count]
                    ids[row] = ids[row][:count]
        return selected, values, ids

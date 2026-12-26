"""Keep decode Top-K in owned CPU bytes until the output process."""

from collections import deque

import numpy as np

# Chunk offset in the emitted token slice, top-k width, then [rows, 2*k]
# native int32 words: FP32 score bits followed by vocabulary IDs.
PackedOutputTopLogprobs = list[tuple[int, int, bytes]]


class PackedTopLogprobHistory:
    __slots__ = ("width", "runs")

    def __init__(self, width: int):
        self.width = width
        self.runs: deque[tuple[int, bytearray]] = deque()

    def append(self, offset: int, words: np.ndarray, source_width: int) -> None:
        k = self.width
        if k == source_width:
            block = words[:, 1:].tobytes()
        else:
            narrowed = np.empty((len(words), 2 * k), dtype=np.int32)
            narrowed[:, :k] = words[:, 1 : 1 + k]
            narrowed[:, k:] = words[:, 1 + source_width : 1 + source_width + k]
            block = narrowed.tobytes()
        stride = 8 * k
        if self.runs:
            first, data = self.runs[-1]
            if first + len(data) // stride == offset:
                data.extend(block)
                return
        self.runs.append((offset, bytearray(block)))

    def take(self, start: int, end: int) -> PackedOutputTopLogprobs | None:
        """Copy the emitted slice into owned IPC bytes; release drained runs."""
        chunks = []
        stride = 8 * self.width
        while self.runs:
            first, data = self.runs[0]
            last = first + len(data) // stride
            if first >= end:
                break
            lo = max(start, first)
            hi = min(end, last)
            if lo < hi:
                chunk = bytes(
                    memoryview(data)[(lo - first) * stride : (hi - first) * stride]
                )
                chunks.append((lo - start, self.width, chunk))
            if last > end:
                # Release the sent prefix without resizing/copying the whole
                # history on every decode step.
                del data[: (end - first) * stride]
                self.runs[0] = (end, data)
                break
            self.runs.popleft()
        return chunks or None


def materialize_top_logprobs(chunks: PackedOutputTopLogprobs, values: list, ids: list):
    """Fill the packed placeholders in the tokenizer's received row slice."""
    for offset, width, block in chunks:
        words = np.frombuffer(block, dtype=np.int32).reshape(-1, width * 2)
        end = offset + len(words)
        values[offset:end] = words[:, :width].view(np.float32).tolist()
        ids[offset:end] = words[:, width:].tolist()

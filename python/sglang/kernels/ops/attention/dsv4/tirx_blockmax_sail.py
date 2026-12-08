"""Optional TIRx MXFP4 source scoring with fused eight-token candidate maxima."""

from functools import lru_cache
from inspect import signature

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail


@lru_cache(maxsize=1)
def _provider():
    try:
        from tirx_flash_mla.kernels.paged_mqa_logits_fp4_890p import (
            paged_mqa_logits_fp4_890p,
        )
    except ImportError:
        return None
    parameters = signature(paged_mqa_logits_fp4_890p).parameters
    required = {"block_max_size", "block_scores_out", "valid_blocks_out"}
    return paged_mqa_logits_fp4_890p if required <= parameters.keys() else None


class TirxBlockMaxScorer:
    def __init__(self):
        self._warmed = set()

    def __call__(self, q, kv, weights, lengths, table, owners, width):
        if not (
            envs.SGLANG_OPT_DSV41_TIRX_INDEXER_BLOCKMAX.get()
            and is_sail()
            and isinstance(q, tuple)
            and get_device_sm() == 89
        ):
            return None
        packed, scales = q
        rows = packed.shape[0]
        if not (
            packed.is_cuda
            and 0 < rows <= 1024
            and 0 < width <= 147456
            and packed.shape == (rows, 1, 32, 64)
            and packed.dtype in (torch.int8, torch.uint8)
            and scales.shape == (rows, 1, 32)
            and scales.dtype == torch.int32
            and kv.shape[0] > 0
            and kv.ndim == 4
            and kv.shape[1] in (64, 128)
            and kv.shape[2:] == (1, 68)
            and kv.dtype == torch.uint8
            and kv.stride()[1:] == (68, 68, 1)
            and kv.stride(0) % 16 == 0
            and kv.data_ptr() % 16 == 0
            and kv.storage_offset() % 16 == 0
            and weights.shape == (rows, 32)
            and weights.dtype in (torch.bfloat16, torch.float32)
            and lengths.numel() == rows
            and lengths.dtype == torch.int32
            and table.ndim == 2
            and table.shape[0] == rows
            and table.shape[1] * kv.shape[1] >= width
            and table.dtype == torch.int32
            and owners is not None
            and owners.shape == (rows,)
            and owners.dtype == torch.int32
            and all(
                t.device == packed.device
                for t in (scales, kv, weights, lengths, table, owners)
            )
        ):
            return None

        # Do not import or compile the optional provider in a cold capture. The
        # ordinary Verify Graph warmup calls this scorer before capture.
        key = (packed.device, rows, width, kv.shape[1], kv.stride(0))
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and key not in self._warmed:
            return None
        run = _provider()
        if run is None:
            return None

        # Like the existing selector, align each row for vectorized loads.
        maxima = torch.empty(
            (rows, ((width + 31) // 32) * 4),
            dtype=torch.bfloat16,
            device=packed.device,
        )
        counts = torch.empty(rows, dtype=torch.int32, device=packed.device)
        logits = run(
            q,
            kv,
            weights.to(torch.bfloat16),
            lengths,
            table,
            owners,
            width,
            block_max_size=8,
            block_scores_out=maxima,
            valid_blocks_out=counts,
        )
        if not capturing:
            self._warmed.add(key)
        return logits, maxima, counts

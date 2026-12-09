"""Small, ordered DSpark logprob Top-5 with direct vocabulary ID output."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.gate_topk import fpval_to_key


@triton.jit
def _logprob_top5_1024(
    Scores,
    TokenIds,
    OutScores,
    OutIds,
    SCORE_STRIDE: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    FLOOR: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, 1024)
    scores = tl.load(Scores + row * SCORE_STRIDE + slots)
    # Order by FP32 score, then by ascending slot (including +/- zero ties).
    canonical = tl.where(scores == 0.0, 0.0, scores)
    keys = fpval_to_key(canonical.to(tl.uint32, bitcast=True))
    keys = (keys.to(tl.uint64) << 10) | (1023 - slots).to(tl.uint64)
    winners = tl.topk(keys, 8)
    selected = (1023 - (winners & 1023)).to(tl.int32)
    out = tl.arange(0, 8)
    mask = out < 5
    values = tl.load(Scores + row * SCORE_STRIDE + selected, mask, other=0.0)
    token_ids = tl.load(TokenIds + row * ID_STRIDE + selected, mask, other=0)
    tl.store(OutScores + row * 5 + out, tl.where(values < FLOOR, FLOOR, values), mask)
    tl.store(OutIds + row * 5 + out, token_ids, mask)


def fused_logprob_top5(scores: torch.Tensor, token_ids: torch.Tensor):
    """Select Top-5 from FP32 [rows, 1024] scores and emit int32 vocab IDs."""
    rows = scores.shape[0]
    values = scores.new_empty((rows, 5))
    ids = token_ids.new_empty((rows, 5))
    if rows:
        _logprob_top5_1024[(rows,)](
            scores,
            token_ids,
            values,
            ids,
            scores.stride(0),
            token_ids.stride(0),
            torch.finfo(torch.float32).min,
            num_warps=4,
        )
    return values, ids

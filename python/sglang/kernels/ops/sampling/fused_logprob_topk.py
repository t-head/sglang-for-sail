"""Small, ordered DSpark logprob Top-5 with direct vocabulary ID output."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.gate_topk import fpval_to_key


@triton.jit
def _logprob_top5_1024(
    Scores,
    TokenIds,
    OutputTokens,
    OutScores,
    OutIds,
    SCORE_STRIDE: tl.constexpr,
    ID_STRIDE: tl.constexpr,
    FLOOR: tl.constexpr,
    PACKED: tl.constexpr,
):
    row = tl.program_id(0)
    slots = tl.arange(0, 1024)
    scores = tl.load(Scores + row * SCORE_STRIDE + slots)
    if PACKED:
        token = tl.load(OutputTokens + row)
        vocab = tl.load(TokenIds + row * ID_STRIDE + slots)
        chosen = tl.max(tl.where(vocab == token, scores, -float("inf")), 0)
        chosen = tl.where(chosen < FLOOR, FLOOR, chosen)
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
    values = tl.where(values < FLOOR, FLOOR, values)
    if PACKED:
        # PackedDecodeLogprobs: selected score, five scores, five vocab IDs.
        packed = OutScores + row * 11
        tl.store(packed, chosen.to(tl.int32, bitcast=True))
        tl.store(packed + 1 + out, values.to(tl.int32, bitcast=True), mask)
        tl.store(packed + 6 + out, token_ids, mask)
    else:
        tl.store(OutScores + row * 5 + out, values, mask)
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
            token_ids,  # Unused in the unpacked specialization.
            values,
            ids,
            scores.stride(0),
            token_ids.stride(0),
            torch.finfo(torch.float32).min,
            False,
            num_warps=4,
        )
    return values, ids


def fused_packed_logprob_top5(
    scores: torch.Tensor, token_ids: torch.Tensor, output_tokens: torch.Tensor
) -> torch.Tensor:
    """Write the selected and Top-5 logprobs in the host readback layout."""
    rows = scores.shape[0]
    packed = token_ids.new_empty((rows, 11))
    if rows:
        _logprob_top5_1024[(rows,)](
            scores,
            token_ids,
            output_tokens,
            packed,
            packed,  # OutIds is unused in the packed specialization.
            scores.stride(0),
            token_ids.stride(0),
            torch.finfo(torch.float32).min,
            True,
            num_warps=4,
        )
    return packed

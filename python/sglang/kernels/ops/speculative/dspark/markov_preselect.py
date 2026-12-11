"""PPU DSpark proposals that apply Markov bias only to base-logit candidates."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.speculative.dspark.markov_sample import (
    MarkovSampleStep,
    filter_markov_topk,
)


def preselect_markov_candidates(
    logits: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select BF16 candidates for every Draft position before the Markov walk."""
    from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2

    bs, gamma, vocab = logits.shape
    if logits.dtype != torch.bfloat16 or vocab != 129280:
        raise ValueError("Markov preselection requires a BF16 129280-token vocabulary.")
    scores = logits.reshape(bs * gamma, vocab).contiguous()
    lengths = torch.full((bs * gamma,), vocab, dtype=torch.int32, device=logits.device)
    ids = lengths.new_empty((bs * gamma, k))
    topk_transform_ragged_v2(
        scores,
        lengths,
        out_offsets=torch.zeros_like(lengths),
        out_indices=ids,
        deterministic=True,
    )
    # The native selector's emission order is not stable. Canonicalize it
    # before indexing W2 and stable sorting by the corrected scores.
    ids = ids.sort(dim=-1).values.long()
    return scores.gather(1, ids).view(bs, gamma, k), ids.view(bs, gamma, k)


@triton.jit
def _markov_candidate_scores(
    X, W, Base, Id, Out, STRIDE: tl.constexpr, K: tl.constexpr, TILE: tl.constexpr
):
    row = tl.program_id(0)
    cols = tl.program_id(1) * TILE + tl.arange(0, TILE)
    d = tl.arange(0, 256)
    x = tl.load(X + row * 256 + d).to(tl.float32)
    ids = tl.load(Id + row * STRIDE + cols, cols < K, other=0)
    w = tl.load(W + ids[:, None] * 256 + d[None, :], cols[:, None] < K, other=0).to(
        tl.float32
    )
    # Match the dtype boundary of the dense W2 projection before adding.
    bias = tl.sum(w * x[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
    base = tl.load(Base + row * STRIDE + cols, cols < K, other=0).to(tl.float32)
    tl.store(Out + row * K + cols, base + bias, cols < K)


def markov_preselected_step(
    *,
    latent: torch.Tensor,
    weight: torch.Tensor,
    base_values: torch.Tensor,
    candidate_ids: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    key: int,
    offset: torch.Tensor,
    step: int,
    logits_out: torch.Tensor,
) -> torch.Tensor:
    """Sample on the shortlist and scatter its exact proposal to Verify.

    The caller initializes every noncandidate logit to negative infinity.
    """
    rows, k = candidate_ids.shape
    scores = torch.empty((rows, k), device=latent.device, dtype=torch.float32)
    _markov_candidate_scores[(rows, triton.cdiv(k, 64))](
        latent.to(torch.bfloat16).contiguous(),
        weight,
        base_values,
        candidate_ids,
        scores,
        candidate_ids.stride(0),
        k,
        64,
        num_warps=8,
    )
    values, order = scores.sort(dim=-1, descending=True, stable=True)
    ids = candidate_ids.gather(1, order)
    kept = filter_markov_topk(values, temperatures, top_ks, top_ps)
    # The first corrected maximum is the lowest ID among tied candidates.
    greedy = (temperatures == 0).unsqueeze(1)
    greedy_logits = torch.where(
        torch.arange(k, device=values.device) == 0, values, -torch.inf
    )
    kept = torch.where(greedy, greedy_logits, kept)
    logits_out.scatter_(1, ids, kept)
    picked = MarkovSampleStep.execute(
        base_logits=kept,
        bias=torch.zeros_like(kept),
        temperatures=temperatures,
        key=key,
        offset=offset,
        step=step,
        step_dtype=torch.float32,
        has_sampled_rows=True,
    )
    return ids.gather(1, picked.unsqueeze(1)).squeeze(1)

"""One Markov draft step: add the step bias and pick one token per row, the
argmax at temperature 0 and a Gumbel-max sample otherwise."""

import functools
from typing import Callable, Optional

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.ops.sampling.topk import ppu_deepselect_topk
from sglang.kernels.ops.speculative.dspark.compact_draft import (
    CompactDraftProbs,
    filter_markov_and_save_probs,
)
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.kernels.ops.speculative.dspark.draft_unsorted_candidates import (
    _filter_unsorted_weights,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_npu, is_sail

_is_npu = is_npu()
_is_sail = is_sail()

# Measured fastest for 1-64 rows, where the per-block Philox work sets latency.
_BLOCK = 1024
_NO_INDEX = tl.constexpr(2147483647)
# 2**-32: maps a 32-bit Philox word to a uniform in (0, 1].
_UNIFORM_SCALE = tl.constexpr(2.3283064365386963e-10)
_PHILOX_ROUNDS = 10
_ROUND_CODE = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}


def markov_sample_topk(
    *,
    base_logits: torch.Tensor,
    bias: Optional[torch.Tensor],
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    force_topk: int,
    key: int,
    offset: torch.Tensor,
    step: int,
    logits_out: Optional[torch.Tensor],
    compact_out: Optional[CompactDraftProbs] = None,
    step_dtype: Optional[torch.dtype] = None,
    corrected_logits: Optional[torch.Tensor] = None,
    bias_cache=None,
) -> torch.Tensor:
    """Sample from a vocab-wide TopK, then truncate the temperature-scaled mass.

    Store either masked dense logits or the normalized compact distribution
    that Verify will use. The output shapes are fixed for graph replay.
    """
    assert bias is not None or corrected_logits is not None
    width = bias.shape[1] if corrected_logits is None else corrected_logits.shape[1]
    assert 0 < width <= base_logits.shape[1] and force_topk > 0
    assert (logits_out is None) != (compact_out is None)
    if logits_out is not None:
        assert logits_out.shape == base_logits.shape
        step_dtype = logits_out.dtype
    assert step_dtype is not None
    # Match MarkovSampleStep's rounding before selecting candidates.
    if corrected_logits is None:
        if (
            _is_sail
            and compact_out is not None
            and base_logits.is_cuda
            and base_logits.stride(1) == bias.stride(1) == 1
        ):
            corrected = torch.empty(
                (base_logits.shape[0], width),
                device=base_logits.device,
                dtype=step_dtype,
            )
            tile = 1024
            if bias_cache is not None:
                cache, slots, miss = bias_cache
                assert bias.stride(0) == cache.stride(0) == width
                _add_cached_markov_bias[(base_logits.shape[0], triton.cdiv(width, tile))](
                    base_logits, bias, cache, slots, miss, corrected,
                    base_logits.stride(0), width, tile,
                )
            else:
                _add_markov_bias[(base_logits.shape[0], triton.cdiv(width, tile))](
                    base_logits,
                    bias,
                    corrected,
                    base_logits.stride(0),
                    bias.stride(0),
                    width,
                    tile,
                )
        else:
            corrected = (base_logits[:, :width].float() + bias.float()).to(step_dtype)
    else:
        assert corrected_logits.shape == base_logits.shape
        assert corrected_logits.device == base_logits.device
        assert corrected_logits.dtype == step_dtype
        corrected = corrected_logits
    k = min(force_topk, width)
    compact_ppu = (
        _is_sail
        and compact_out is not None
        and corrected.is_cuda
        and corrected.dtype == torch.float32
        and k == 1024
    )
    use_deepselect = (
        _is_sail
        and corrected.is_cuda
        and corrected.dtype == torch.float32
        and k == 1024
        and envs.SGLANG_DSPARK_PPU_DEEPSELECT_DRAFT_TOP5.get()
    )
    unsorted = (
        compact_ppu
        and use_deepselect
        and envs.SGLANG_DSPARK_PPU_UNSORTED_DRAFT_TOPK.get()
    )
    if use_deepselect:
        values, indices = ppu_deepselect_topk(corrected, k, sorted=not unsorted)
    else:
        values, indices = torch.topk(corrected, k, dim=-1, sorted=True)
    if compact_ppu:
        tokens = torch.empty((len(values),), device=values.device, dtype=torch.int64)
        _filter_and_sample_compact[(len(values),)](
            corrected,
            values,
            indices,
            temperatures,
            top_ks,
            top_ps,
            offset,
            compact_out.token_ids,
            compact_out.probs,
            tokens,
            corrected.stride(0),
            corrected.shape[1],
            values.stride(0),
            indices.stride(0),
            compact_out.probs.stride(0),
            key,
            step,
            k,
            triton.next_power_of_2(k),
            UNSORTED=unsorted,
            num_warps=4,
        )
        return tokens
    indices = indices.long()
    greedy = (temperatures == 0).unsqueeze(1)

    # Preserve the lowest-token-ID tie rule and a one-hot proposal for greedy
    # rows, even if topk chose a different tied token at the cutoff.
    greedy_ids = corrected.argmax(dim=-1, keepdim=True)

    if compact_out is not None:
        values = filter_markov_and_save_probs(
            values, indices, temperatures, top_ks, top_ps, greedy_ids, compact_out
        )
    else:
        assert logits_out is not None
        values = filter_markov_topk(values, temperatures, top_ks, top_ps)
        logits_out.fill_(-torch.inf)
        logits_out.scatter_(1, indices, values.masked_fill(greedy, -torch.inf))
        logits_out.scatter_(
            1,
            greedy_ids,
            torch.where(
                greedy,
                corrected.gather(1, greedy_ids),
                logits_out.gather(1, greedy_ids),
            ),
        )

    picked = MarkovSampleStep.execute(
        base_logits=values,
        bias=torch.zeros_like(values),
        temperatures=temperatures,
        key=key,
        offset=offset,
        step=step,
        step_dtype=step_dtype,
        has_sampled_rows=True,
    )
    return torch.where(
        greedy, greedy_ids, indices.gather(1, picked.unsqueeze(1))
    ).squeeze(1)


@triton.jit
def _add_markov_bias(
    Base,
    Bias,
    Out,
    BS: tl.constexpr,
    WS: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = tl.load(Base + row * BS + i, i < WIDTH, 0).to(tl.float32)
    bias = tl.load(Bias + row * WS + i, i < WIDTH, 0).to(tl.float32)
    tl.store(Out + row * WIDTH + i, base + bias, i < WIDTH)


@triton.jit
def _add_cached_markov_bias(Base, Bias, Cache, Slots, Miss, Out,
                            BS: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(Slots + row)
    if tl.load(Miss) == 0:
        bias = tl.load(Cache + slot * WIDTH + i, i < WIDTH, 0)
    else:
        bias = tl.load(Bias + row * WIDTH + i, i < WIDTH, 0)
        tl.store(Cache + tl.maximum(slot, 0) * WIDTH + i, bias, (i < WIDTH) & (slot >= 0))
    base = tl.load(Base + row * BS + i, i < WIDTH, 0).to(tl.float32)
    tl.store(Out + row * WIDTH + i, base + bias.to(tl.float32), i < WIDTH)


@triton.jit
def _filter_and_sample_compact(
    Corrected,
    Values,
    Ids,
    Temps,
    Ks,
    Ps,
    Offset,
    OutIds,
    OutProbs,
    Tokens,
    CS: tl.constexpr,
    WIDTH: tl.constexpr,
    VS: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    KEY: tl.constexpr,
    STEP: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    UNSORTED: tl.constexpr = False,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < K
    temp = tl.load(Temps + row)
    v = tl.load(Values + row * VS + i, valid, -float("inf")).to(tl.float32)
    ids = tl.load(Ids + row * IS + i, valid, -1).to(tl.int32)
    # Non-greedy rows never read the full vocabulary again. Greedy rows
    # preserve lowest-vocabulary-ID ties even when TopK omits the winner.
    if temp == 0.0:
        best = tl.full((), -float("inf"), tl.float32)
        best_id = tl.full((), 2147483647, tl.int32)
        found_nan = tl.full((), False, tl.int1)
        for start in range(tl.cdiv(WIDTH, BLOCK)):
            j = start * BLOCK + i
            x = tl.load(Corrected + row * CS + j, j < WIDTH, -float("inf"))
            nan = (j < WIDTH) & (x != x)
            has_nan = tl.sum(nan.to(tl.int32), 0) > 0
            maximum = tl.max(tl.where(nan, -float("inf"), x), 0)
            winner = tl.min(
                tl.where(
                    tl.where(has_nan, nan, x == maximum) & (j < WIDTH), j, 2147483647
                ),
                0,
            )
            take = (has_nan & ~found_nan) | (~found_nan & ~has_nan & (maximum > best))
            best_id = tl.where(
                take,
                winner,
                tl.where(
                    (has_nan == found_nan) & (has_nan | (maximum == best)),
                    tl.minimum(best_id, winner),
                    best_id,
                ),
            )
            best = tl.where(take, maximum, best)
            found_nan = found_nan | has_nan
        tl.store(OutIds + row * OS + i, tl.where(i == 0, best_id, -1), valid)
        tl.store(OutProbs + row * OS + i, tl.where(i == 0, 1.0, 0.0), valid)
        tl.store(Tokens + row, best_id.to(tl.int64))
    else:
        scaled = tl.div_rn(v, temp)
        request_k, request_p = tl.load(Ks + row), tl.load(Ps + row)
        if UNSORTED:
            _, _, q, _ = _filter_unsorted_weights(
                scaled, request_p, request_k, i, K, BLOCK, DRAFT_RADIX4=True
            )
        else:
            weights = tl.exp(scaled - tl.max(scaled, 0))
            probs = tl.div_rn(weights, tl.sum(weights, 0))
            cdf = tl.cumsum(probs, 0)
            prev = tl.gather(cdf, tl.maximum(i - 1, 0), 0)
            keep = valid & (
                (i == 0)
                | (
                    ((request_p >= 1.0) | (prev < request_p))
                    & ((request_k <= 0) | (i < request_k))
                )
            )
            q = tl.where(keep, weights, 0.0)
        total = tl.sum(q, 0)
        tl.store(OutIds + row * OS + i, ids, valid)
        tl.store(OutProbs + row * OS + i, tl.div_rn(q, total), valid)
        if UNSORTED:
            # One categorical draw over unsorted slots. Keep the existing
            # row/step/replay Philox coordinates, but no per-slot Gumbel pass.
            bits, _, _, _ = tl.philox(
                KEY,
                tl.full((), 0, tl.uint32),
                row.to(tl.uint32),
                tl.full((), STEP, tl.uint32),
                (tl.load(Offset) & 0xFFFFFFFF).to(tl.uint32),
                10,
            )
            draw = (bits.to(tl.float32) + 0.5) * _UNIFORM_SCALE
            cdf = tl.cumsum(q, 0)
            target = draw * total
            support = valid & (q > 0.0)
            slot = tl.min(tl.where(support & (cdf > target), i, 2147483647), 0)
            # float32 rounding may put a draw exactly on the upper endpoint.
            slot = tl.where(slot < K, slot, tl.max(tl.where(support, i, 0), 0))
        else:
            # Preserve the legacy shortlist-position Gumbel sampling exactly.
            quad = tl.arange(0, BLOCK // 4)
            lane = tl.zeros([BLOCK // 4], tl.int64)
            w0, w1, w2, w3 = tl.philox(
                KEY,
                quad.to(tl.uint32),
                (lane + row).to(tl.uint32),
                (lane + STEP).to(tl.uint32),
                ((lane + tl.load(Offset)) & 0xFFFFFFFF).to(tl.uint32),
                10,
            )
            bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
            uniform = (bits.to(tl.float32) + 0.5) * _UNIFORM_SCALE
            noise = -libdevice.log1p(-uniform)
            score = tl.where(keep, v, -float("inf")) / temp - tl.log(noise)
            nan = valid & (score != score)
            has_nan = tl.sum(nan.to(tl.int32), 0) > 0
            maximum = tl.max(tl.where(valid & ~nan, score, -float("inf")), 0)
            wins = tl.where(has_nan, nan, valid & (score == maximum))
            slot = tl.min(tl.where(wins, i, 2147483647), 0)
        token = tl.sum(tl.where(i == slot, ids, 0), 0)
        tl.store(Tokens + row, token.to(tl.int64))


def filter_markov_topk(
    values: torch.Tensor,
    temperatures: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
) -> torch.Tensor:
    """Mask score-ordered candidates with the request's TopK and nucleus."""
    greedy = (temperatures == 0).unsqueeze(1)
    scaled = values.float() / torch.where(greedy, 1.0, temperatures.unsqueeze(1))
    probs = torch.softmax(scaled, dim=-1)
    # Keep the first candidate that brings the cumulative mass up to top-p.
    preceding_mass = probs.cumsum(dim=-1)[:, :-1]
    drop = (top_ps < 1).unsqueeze(1) & (preceding_mass >= top_ps.unsqueeze(1))
    # Request top-k intersects top-p; it does not change the mass used to
    # find the nucleus within the forced shortlist.
    ranks = torch.arange(1, values.shape[1], device=values.device)
    drop |= (top_ks > 0).unsqueeze(1) & (ranks >= top_ks.unsqueeze(1))
    return torch.cat(
        (values[:, :1], values[:, 1:].masked_fill(drop, -torch.inf)), dim=1
    )


@triton.jit
def _round_to_step_dtype(value, ROUND: tl.constexpr):
    if ROUND == 1:
        value = value.to(tl.bfloat16).to(tl.float32)
    if ROUND == 2:
        value = value.to(tl.float16).to(tl.float32)
    return value


@triton.jit
def _markov_sample_partial_kernel(
    B,
    X,
    T,
    OFFSET,
    L,
    P,
    BS,
    XS,
    LS,
    WIDTH,
    PADDED,
    VOCAB_START,
    PARTS,
    KEY,
    STEP,
    BLOCK: tl.constexpr,
    ROUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    STORE: tl.constexpr,
    SELECT: tl.constexpr,
    SAMPLE: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
):
    row, part = tl.program_id(0), tl.program_id(1)
    i = part * BLOCK + tl.arange(0, BLOCK)
    valid = i < WIDTH
    in_shard = i < PADDED
    value = tl.load(X + row * XS + i, in_shard, 0).to(tl.float32)
    if HAS_BIAS:
        value += tl.load(B + row * BS + i, valid, 0).to(tl.float32)
    value = _round_to_step_dtype(value, ROUND)
    if STORE:
        tl.store(L + row * LS + i, value.to(L.dtype.element_ty), in_shard)
    if SELECT:
        _select_block(
            value,
            T,
            OFFSET,
            P,
            row,
            part,
            i,
            valid,
            PARTS,
            KEY,
            STEP,
            VOCAB_START,
            BLOCK,
            SAMPLE,
            PHILOX_ROUNDS,
        )


@triton.jit
def _select_block(
    value,
    T,
    OFFSET,
    P,
    row,
    part,
    i,
    valid,
    PARTS,
    KEY,
    STEP,
    VOCAB_START,
    BLOCK: tl.constexpr,
    SAMPLE: tl.constexpr,
    PHILOX_ROUNDS: tl.constexpr,
):
    key = value
    if SAMPLE:
        temperature = tl.load(T + row)
    else:
        temperature = 0.0
    if temperature != 0.0:
        # One Philox call yields four words; word k goes to token 4 * q + k.
        quad = (part * BLOCK + VOCAB_START) // 4 + tl.arange(0, BLOCK // 4)
        lane = tl.zeros([BLOCK // 4], tl.int64)
        w0, w1, w2, w3 = tl.philox(
            KEY,
            quad.to(tl.uint32),
            (lane + row).to(tl.uint32),
            (lane + STEP).to(tl.uint32),
            ((lane + tl.load(OFFSET)) & 0xFFFFFFFF).to(tl.uint32),
            PHILOX_ROUNDS,
        )
        bits = tl.interleave(tl.interleave(w0, w2), tl.interleave(w1, w3))
        # Small words convert to FP32 exactly, so the winning small noise stays precise.
        uniform = (bits.to(tl.float32) + 0.5) * _UNIFORM_SCALE
        exp_noise = -libdevice.log1p(-uniform)
        key = value / temperature - tl.log(exp_noise)
    nan = valid & (key != key)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, key, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (key == maximum))
    idx = tl.min(tl.where(wins, i + VOCAB_START, _NO_INDEX), 0)
    maximum = tl.where(has_nan, float("nan"), maximum)
    tl.store(P + (row * PARTS + part) * 2, maximum)
    tl.store(P + (row * PARTS + part) * 2 + 1, idx.to(tl.float32, bitcast=True))


@triton.jit
def _markov_sample_finish_kernel(
    P,
    OUT,
    BS,
    PARTS: tl.constexpr,
    WORLD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    valid = i < PARTS * WORLD
    rank, part = i // PARTS, i % PARTS
    offset = ((rank * BS + row) * PARTS + part) * 2
    value = tl.load(P + offset, valid, -float("inf"))
    idx = tl.load(P + offset + 1, valid, 0).to(tl.int32, bitcast=True)
    # The NVLink push transport changes +0 to -0 as its Lamport sentinel.
    # Indices are nonnegative int32 bits, so strip that sign bit to recover ID 0.
    idx &= _NO_INDEX
    valid &= idx != _NO_INDEX
    nan = valid & (value != value)
    has_nan = tl.sum(nan.to(tl.int32), 0) > 0
    maximum = tl.max(tl.where(valid & ~nan, value, -float("inf")), 0)
    wins = tl.where(has_nan, nan, valid & (value == maximum))
    result = tl.min(tl.where(wins, idx, _NO_INDEX), 0)
    tl.store(OUT + row, result.to(tl.int64))


def _mul32(a: torch.Tensor, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    # (high, low) 32-bit words of a * b; b splits in halves so int64 never overflows.
    product_lo = a * (b & 0xFFFF)
    product_hi = a * (b >> 16)
    high = (product_hi + (product_lo >> 16)) >> 16
    low = (((product_hi & 0xFFFF) << 16) + product_lo) & 0xFFFFFFFF
    return high, low


def _philox(key: int, c0, c1, c2, c3) -> tuple[torch.Tensor, ...]:
    """Philox4x32-10, the same function as ``tl.philox``."""
    k0, k1 = key & 0xFFFFFFFF, (key >> 32) & 0xFFFFFFFF
    for _ in range(_PHILOX_ROUNDS):
        hi_b, lo_b = _mul32(c2, 0xCD9E8D57)
        hi_a, lo_a = _mul32(c0, 0xD2511F53)
        c0, c1, c2, c3 = hi_b ^ c1 ^ k0, lo_b, hi_a ^ c3 ^ k1, lo_a
        k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
        k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
    return c0, c1, c2, c3


def _launch_partial(
    base_logits,
    bias,
    *,
    width,
    store,
    temperatures,
    key,
    offset,
    step,
    step_dtype,
    has_sampled_rows,
    vocab_start=0,
    select=True,
):
    # Returns the [rows, parts * 2] (value, index bits) candidates of each block.
    rows, padded = base_logits.shape
    # The padded width fixes the transport shape on every rank; WIDTH masks padding.
    parts = triton.cdiv(padded, _BLOCK)
    assert parts > 0
    partial = torch.empty(
        (rows, parts, 2), device=base_logits.device, dtype=torch.float32
    )
    _markov_sample_partial_kernel[(rows, parts)](
        base_logits if bias is None else bias,
        base_logits,
        temperatures,
        offset,
        base_logits if store is None else store,
        partial,
        0 if bias is None else bias.stride(0),
        base_logits.stride(0),
        0 if store is None else store.stride(0),
        width,
        padded,
        vocab_start,
        parts,
        key,
        step,
        _BLOCK,
        _ROUND_CODE[step_dtype],
        bias is not None,
        store is not None,
        select,
        has_sampled_rows is not False,
        _PHILOX_ROUNDS,
        num_warps=4,
    )
    return partial.view(rows, parts * 2)


class MarkovSampleStep:
    """Returns global token ids. ``bias`` covers the first ``width`` columns of
    the rank's padded shard ``base_logits``. Sharded, ``gather`` exchanges
    per-block candidates, or ``gather_logits`` the kept ``logits_out`` whole;
    without ``gather_logits`` the kept logits stay on the shard.
    ``has_sampled_rows=False`` argmaxes every row."""

    @classmethod
    def execute(cls, **kwargs) -> torch.Tensor:
        if inputs_on_cuda(**kwargs):
            if _is_npu:
                from sgl_kernel_npu.operators.sample import markov_sample_step_triton

                return markov_sample_step_triton(**kwargs)
            return cls.triton(**kwargs)
        return cls.torch(**kwargs)

    @staticmethod
    def _check(
        base_logits,
        bias,
        temperatures,
        offset,
        step_dtype,
        vocab_start,
        gather,
        gather_logits,
        logits_out,
    ):
        assert base_logits.ndim == bias.ndim == 2
        assert bias.shape[0] == base_logits.shape[0]
        assert bias.shape[1] <= base_logits.shape[1]
        assert bias.stride(1) == base_logits.stride(1) == 1
        assert temperatures.shape == (base_logits.shape[0],)
        assert temperatures.dtype == torch.float32 and temperatures.stride(0) == 1
        assert offset.dtype == torch.int64 and offset.numel() == 1
        assert step_dtype in _ROUND_CODE, step_dtype
        # Philox words go to tokens in quads of global ids.
        assert vocab_start % 4 == 0, vocab_start
        if logits_out is not None:
            assert logits_out.dtype == step_dtype and logits_out.stride(1) == 1
            if gather_logits is None:
                assert logits_out.shape == base_logits.shape
            else:
                assert gather is not None
                assert logits_out.shape[0] == base_logits.shape[0]

    @classmethod
    def triton(
        cls,
        *,
        base_logits: torch.Tensor,
        bias: torch.Tensor,
        temperatures: torch.Tensor,
        key: int,
        offset: torch.Tensor,
        step: int,
        step_dtype: torch.dtype,
        vocab_start: int = 0,
        gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        gather_logits: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        logits_out: Optional[torch.Tensor] = None,
        has_sampled_rows: Optional[bool] = None,
    ) -> torch.Tensor:
        cls._check(
            base_logits,
            bias,
            temperatures,
            offset,
            step_dtype,
            vocab_start,
            gather,
            gather_logits,
            logits_out,
        )
        rows, width = bias.shape
        launch = functools.partial(
            _launch_partial,
            temperatures=temperatures,
            key=key,
            offset=offset,
            step=step,
            step_dtype=step_dtype,
            has_sampled_rows=has_sampled_rows,
        )
        if gather_logits is not None and logits_out is not None:
            local = torch.empty(
                base_logits.shape, device=base_logits.device, dtype=step_dtype
            )
            launch(base_logits, bias, width=width, store=local, select=False)
            full = gather_logits(local)[:, : logits_out.shape[1]]
            gathered = launch(full, None, width=full.shape[1], store=logits_out)
        else:
            partial = launch(
                base_logits,
                bias,
                width=width,
                store=logits_out,
                vocab_start=vocab_start,
            )
            gathered = partial if gather is None else gather(partial)
        parts = gathered.shape[1] // 2
        world = gathered.shape[0] // rows
        result = torch.empty(rows, device=base_logits.device, dtype=torch.int64)
        _markov_sample_finish_kernel[(rows,)](
            gathered,
            result,
            rows,
            parts,
            world,
            triton.next_power_of_2(parts * world),
            num_warps=4,
        )
        return result

    @classmethod
    def torch(
        cls,
        *,
        base_logits: torch.Tensor,
        bias: torch.Tensor,
        temperatures: torch.Tensor,
        key: int,
        offset: torch.Tensor,
        step: int,
        step_dtype: torch.dtype,
        vocab_start: int = 0,
        gather: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        gather_logits: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        logits_out: Optional[torch.Tensor] = None,
        has_sampled_rows: Optional[bool] = None,
    ) -> torch.Tensor:
        # None draws the noise for every row: reading the temperatures on the
        # host would break a graph capture.
        cls._check(
            base_logits,
            bias,
            temperatures,
            offset,
            step_dtype,
            vocab_start,
            gather,
            gather_logits,
            logits_out,
        )
        rows, width = bias.shape
        value = base_logits.to(torch.float32, copy=True)
        value[:, :width] += bias.float()
        value = value.to(step_dtype).float()
        if gather_logits is not None and logits_out is not None:
            full = gather_logits(value.to(step_dtype))[:, : logits_out.shape[1]]
            return cls.torch(
                base_logits=full,
                bias=torch.zeros_like(full),
                temperatures=temperatures,
                key=key,
                offset=offset,
                step=step,
                step_dtype=step_dtype,
                logits_out=logits_out,
                has_sampled_rows=has_sampled_rows,
            )
        padded = base_logits.shape[1]
        device = base_logits.device
        if logits_out is not None:
            logits_out.copy_(value)

        keys = value
        if has_sampled_rows is not False:
            quads = vocab_start // 4 + torch.arange(
                triton.cdiv(padded, 4), device=device, dtype=torch.int64
            )
            words = _philox(
                key,
                quads[None, :],
                torch.arange(rows, device=device, dtype=torch.int64)[:, None],
                torch.full((1, 1), step, device=device, dtype=torch.int64),
                offset.reshape(1, 1) & 0xFFFFFFFF,
            )
            words = torch.broadcast_tensors(*words)
            bits = torch.stack(words, dim=-1).reshape(rows, -1)[:, :padded]
            uniform = (bits.float() + 0.5) * _UNIFORM_SCALE.value
            exp_noise = -torch.log1p(-uniform)
            sampled = temperatures != 0
            safe_temperatures = torch.where(sampled, temperatures, 1.0)[:, None]
            noised = value / safe_temperatures - torch.log(exp_noise)
            keys = torch.where(sampled[:, None], noised, value)
        cols = torch.arange(padded, device=device)
        keys = torch.where(cols[None, :] < width, keys, -torch.inf)

        if width == 0:
            local_values = torch.full((rows,), -torch.inf, device=device)
            local_indices = torch.full(
                (rows,), _NO_INDEX.value, dtype=torch.int32, device=device
            )
        else:
            local = keys.argmax(dim=1)
            local_values = keys.gather(1, local[:, None]).squeeze(1)
            local_indices = (local + vocab_start).to(torch.int32)
        partial = torch.stack(
            [local_values.float(), local_indices.view(torch.float32)], dim=1
        )
        gathered = partial if gather is None else gather(partial)
        gathered = gathered.view(-1, rows, 2)
        values = gathered[..., 0].transpose(0, 1)
        indices = gathered[..., 1].contiguous().view(torch.int32) & _NO_INDEX.value
        indices = indices.transpose(0, 1).long()
        # Lowest index among the NaNs if any, else among the maxima.
        valid = indices != _NO_INDEX.value
        nan = valid & values.isnan()
        has_nan = nan.any(dim=-1, keepdim=True)
        finite = torch.where(valid & ~nan, values, -torch.inf)
        maximum = finite.amax(dim=-1, keepdim=True)
        wins = torch.where(has_nan, nan, valid & (finite == maximum))
        return torch.where(wins, indices, _NO_INDEX.value).amin(dim=-1)

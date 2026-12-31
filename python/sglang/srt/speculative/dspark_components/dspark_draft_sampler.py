from __future__ import annotations

import logging
import time
from typing import Optional

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.speculative.dspark.compact_draft import CompactDraftProbs
from sglang.kernels.ops.speculative.dspark.markov_walk import MAX_BS, MarkovWalker
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import megakernel_draft_sampler
from sglang.srt.kernel_plugins.nvidia.dspark_binding import (
    bind_dspark_draft_strategy,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.speculative.dspark_components.dspark_block_accept_estimator import (
    block_accept_estimate_enabled,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    DraftParams,
    draft_markov_block,
    resolve_draft_params,
    select_draft_hidden_without_anchor,
    step_logits_width,
)
from sglang.srt.speculative.online_acceptance_estimator import (
    OnlineAcceptanceEstimator,
)
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.utils import is_xpu
from sglang.srt.utils.device import is_sail

logger = logging.getLogger(__name__)

_is_xpu = is_xpu()


@triton.jit
def _pack_verify_ids(
    anchor,
    draft,
    normal,
    direct,
    use_direct,
    anchor_stride: tl.constexpr,
    rows: tl.constexpr,
    block: tl.constexpr,
):
    elem = tl.program_id(0) * block + tl.arange(0, block)
    row, col = elem // 4, elem % 4
    valid = row < rows
    a = tl.load(anchor + row * anchor_stride, valid & (col == 0), other=0)
    d = tl.load(draft + row * 3 + col - 1, valid & (col != 0), other=0)
    token = tl.where(col == 0, a, d)
    if tl.load(use_direct):
        tl.store(direct + elem, token, valid)
    else:
        tl.store(normal + elem, token, valid)


class VerifyIDsGraphOutput:
    """One graph tail per bucket, with separately owned copy and direct outputs."""

    def __init__(self, target: torch.Tensor):
        assert target.ndim == 2 and target.shape[1] == 4
        assert target.dtype == torch.int64 and target.is_contiguous()
        self.target = target
        self.normal = torch.empty_like(target)
        self._flag = torch.zeros((), device=target.device, dtype=torch.int32)
        self._direct = False

    def stage(self, direct: bool) -> None:
        # Enqueue only when the eligibility changes, on the draft replay stream.
        if direct != self._direct:
            self._flag.fill_(int(direct))
            self._direct = direct

    def write(self, anchor: torch.Tensor, draft: torch.Tensor) -> None:
        bs = anchor.shape[0]
        _pack_verify_ids[(triton.cdiv(bs * 4, 128),)](
            anchor,
            draft,
            self.normal,
            self.target,
            self._flag,
            anchor.stride(0),
            bs,
            128,
        )

    def read(self, bs: int) -> torch.Tensor:
        return (self.target if self._direct else self.normal)[:bs]


class DsparkDraftSampler:
    """The eager path's markov block, run as the draft cuda graph's tail."""

    verify_ids = None
    _verify_ids_graph_output = None

    def __init__(
        self,
        *,
        model,
        gamma,
        max_bs,
        device,
        noise: DraftNoise,
        tp_sync: SpecTpSync,
        greedy_draft: bool,
        sharded_accept: bool = False,
        out=None,
        acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
        markov_walker: Optional[MarkovWalker] = None,
        force_topk: int = 0,
        preselect_topk: bool = False,
        compact_draft_probs: bool = False,
        verify_ids_out: Optional[torch.Tensor | VerifyIDsGraphOutput] = None,
    ):
        self.model = model
        self.markov_head = model.markov_head
        self._compact_w2_cache = (
            force_topk == 1024
            and compact_draft_probs
            and not (preselect_topk or sharded_accept or greedy_draft)
            and envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_COMPACT_CACHE.get()
        )
        self._w2_row_cache_enabled = (
            markov_walker is None
            and not sharded_accept
            and (
                self._compact_w2_cache
                or (
                    not force_topk
                    and envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_CACHE.get()
                )
            )
        )
        self._w2_row_cache = None
        self._w2_cache_weight = None
        self.gamma = int(gamma)
        self.sample_from_anchor = bool(model.sample_from_anchor)
        self.query_token_num = self.gamma if self.sample_from_anchor else self.gamma + 1
        self.max_bs = int(max_bs)
        if out is not None:
            assert out.shape == (self.max_bs * self.gamma,)
            assert out.dtype == torch.int64
            self.out = out
        else:
            self.out = torch.empty(
                (self.max_bs * self.gamma,), dtype=torch.int64, device=device
            )
        # [max_bs, gamma + 1] verify ids ([anchor | draft tokens]) written by the
        # graph tail, so the step skips its eager concat (SGLANG_OPT_DSV41_DSPARK_MID_FOLD).
        self.verify_ids: Optional[torch.Tensor] = None
        if envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.get():
            if isinstance(verify_ids_out, VerifyIDsGraphOutput):
                assert verify_ids_out.target.shape == (self.max_bs, self.gamma + 1)
                self._verify_ids_graph_output = verify_ids_out
                self.verify_ids = verify_ids_out.normal
            elif verify_ids_out is not None:
                assert verify_ids_out.shape == (self.max_bs, self.gamma + 1)
                assert verify_ids_out.dtype == torch.int64
                assert verify_ids_out.is_contiguous()
                self.verify_ids = verify_ids_out
            else:
                self.verify_ids = torch.empty(
                    (self.max_bs, self.gamma + 1), dtype=torch.int64, device=device
                )
        confidence_head = model.confidence_head
        self.acceptance_estimator = acceptance_estimator
        self.acceptance_features_out: Optional[torch.Tensor] = None
        if acceptance_estimator is not None:
            self.acceptance_features_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_out = torch.empty_like(self.acceptance_features_out)
            self.confidence_raw_out = None
        elif confidence_head is None:
            self.confidence_out = self.confidence_raw_out = None
        else:
            self.confidence_out = torch.empty(
                (self.max_bs, self.gamma), dtype=torch.float32, device=device
            )
            self.confidence_raw_out = torch.empty(
                (self.max_bs, self.gamma),
                dtype=confidence_head.proj.weight.dtype,
                device=device,
            )
        self.greedy_draft = greedy_draft
        self.sharded_accept = sharded_accept
        self._force_topk = force_topk
        self._preselect_topk = preselect_topk
        self.compact_probs = (
            CompactDraftProbs.empty(
                self.max_bs,
                self.gamma,
                min(force_topk, self.markov_head.vocab_size),
                device,
            )
            if compact_draft_probs
            else None
        )
        self._noise = noise
        self._tp_sync = tp_sync
        # Staged before each replay.
        self.params = DraftParams(
            temperatures=torch.ones((self.max_bs,), dtype=torch.float32, device=device),
            greedy_mask=torch.ones((self.max_bs,), dtype=torch.bool, device=device),
            step_temperatures=torch.zeros(
                (self.max_bs,), dtype=torch.float32, device=device
            ),
            top_ks=(
                torch.ones(self.max_bs, dtype=torch.int32, device=device)
                if force_topk
                else None
            ),
            top_ps=(
                torch.ones(self.max_bs, dtype=torch.float32, device=device)
                if force_topk
                else None
            ),
        )
        # [max_bs, gamma, vocab] step logits for sampling accept. The stock path
        # sizes it on first use; a bound specialized path may allocate it now.
        bound_strategy = bind_dspark_draft_strategy(
            draft_model=self.model,
            gamma=self.gamma,
            max_bs=self.max_bs,
            greedy_draft=self.greedy_draft,
            noise=self._noise,
            draft_tokens=self.out,
            step_temperatures=self.params.step_temperatures,
            # Temperature-0 rows may be left unwritten, while mixed accept still
            # reads the entire buffer.
            allocate_step_logits=lambda: torch.zeros(
                (
                    self.max_bs,
                    self.gamma,
                    _step_logits_width(self.model, self.sharded_accept),
                ),
                dtype=self.markov_head.step_logits_dtype(torch.bfloat16),
                device=self.out.device,
            ),
            specialize=acceptance_estimator is None and not force_topk,
        )
        self._draft_strategy = bound_strategy.strategy
        self.step_logits = bound_strategy.step_logits
        self._markov_walker = markov_walker
        # With the int8 walker or TopK path: step temperatures are 0 from this row on.
        self._staged_bs = 0
        if markov_walker is not None:
            self._init_markov_walker(markov_walker)

    def _init_markov_walker(self, walker: MarkovWalker) -> None:
        assert walker.gamma == self.gamma, (walker.gamma, self.gamma)
        if not self.greedy_draft:
            # The kernel writes bf16 logits and leaves temperature-0 rows' unwritten; a
            # mixed accept still reads them.
            self.step_logits = torch.zeros(
                (self.max_bs, self.gamma, walker.vocab),
                dtype=torch.bfloat16,
                device=self.out.device,
            )
        self.markov_head._derived_weight_cache_error = (
            "Online weight updates are not supported with "
            "SGLANG_DSPARK_OPT_INT8_MARKOV_WALK: the draft walks an int8 copy of the "
            "markov head made at startup."
        )

    def _step_logits(self, base_logits: torch.Tensor) -> torch.Tensor:
        if self.step_logits is None:
            # The runner's warmup calls the tail eagerly before capture.
            # torch.cuda's capture query raises on XPU builds.
            capturing = (
                torch.xpu.is_current_stream_capturing()
                if _is_xpu
                else torch.cuda.is_current_stream_capturing()
            )
            assert not capturing
            width = _step_logits_width(self.model, self.sharded_accept)
            self.step_logits = torch.empty(
                (self.max_bs, self.gamma, width),
                dtype=self.markov_head.step_logits_dtype(base_logits.dtype),
                device=base_logits.device,
            )
        return self.step_logits

    def stage_sampling_params(self, *, bs: int, sampling_info) -> None:
        """Must run before the draft graph replay that reads these buffers."""
        resolve_draft_params(sampling_info=sampling_info, bs=bs, out=self.params)
        if self._markov_walker is not None or self._force_topk:
            # The graph walks the padded bucket, but staging writes only [:bs].
            # Clear stale sampling parameters when the live batch shrinks.
            if self._staged_bs > bs:
                self.params.step_temperatures[bs : self._staged_bs].zero_()
                if self.params.top_ks is not None:
                    self.params.top_ks[bs : self._staged_bs].fill_(1)
                if self.params.top_ps is not None:
                    self.params.top_ps[bs : self._staged_bs].fill_(1)
            self._staged_bs = bs

    def stage_verify_ids_destination(self, direct: bool) -> None:
        if self._verify_ids_graph_output is not None:
            self._verify_ids_graph_output.stage(direct)

    def verify_ids_for_replay(self, bs: int) -> Optional[torch.Tensor]:
        if self._verify_ids_graph_output is not None:
            return self._verify_ids_graph_output.read(bs)
        return None if self.verify_ids is None else self.verify_ids[:bs]

    def __call__(self, hidden_states, input_ids):
        bs = hidden_states.shape[0] // self.query_token_num
        if self.sample_from_anchor:
            model_hidden = hidden_states
            sample_hidden = hidden_states.view(bs, self.gamma, -1)
        else:
            model_hidden, sample_hidden = select_draft_hidden_without_anchor(
                hidden_states,
                bs=bs,
                gamma=self.gamma,
            )
        anchor = input_ids.view(bs, self.query_token_num)[:, 0]
        draft_tokens, confidence_features = self._draft_strategy.run(
            model_hidden=model_hidden,
            sample_hidden=sample_hidden,
            anchor_tokens=anchor,
            batch_size=bs,
            stock=self._markov_block,
        )
        if self.acceptance_estimator is not None:
            self.acceptance_estimator.predict(
                logits=self.step_logits[:bs],
                temperatures=self.params.step_temperatures[:bs],
                features_out=self.acceptance_features_out[:bs],
                predictions_out=self.confidence_out[:bs],
            )
        elif self.confidence_out is not None:
            confidence, confidence_raw = self.model.compute_confidence(
                anchor_tokens=anchor,
                draft_tokens=draft_tokens,
                confidence_features=confidence_features,
            )
            self.confidence_out[:bs].copy_(confidence)
            self.confidence_raw_out[:bs].copy_(confidence_raw)
        if self._verify_ids_graph_output is not None:
            self._verify_ids_graph_output.write(anchor, self.out)
        elif self.verify_ids is not None:
            torch.cat(
                [anchor.view(bs, 1), self.out[: bs * self.gamma].view(bs, self.gamma)],
                dim=1,
                out=self.verify_ids[:bs],
            )

    def _get_w2_cache(self, device):
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )
        from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead
        from sglang.srt.runtime_context import get_parallel

        head = self.markov_head
        if (
            not is_sail()
            or type(head) is not DSparkV4MarkovHead
            or not head._is_dsv41
            or not head._opt_markov_w2_bf16
            or (
                getattr(head, "_ppu_bf16_markov_w2", False)
                and not self._compact_w2_cache
            )
            or (self._compact_w2_cache and head.vocab_shard is not None)
            or head._tp_shard is None
            or torch.compiler.is_compiling()
            or get_parallel().attn_tp_size != 1
        ):
            return None
        # Keep the validated ordinary-cache support unchanged. Compact
        # sampling uses the existing, narrower 36-CU opt-in.
        num_cus = torch.cuda.get_device_properties(device).multi_processor_count
        if num_cus != 36 and (self._compact_w2_cache or num_cus != 39):
            return None
        shard = head._tp_shard
        weight = head.markov_w2.weight
        if (
            (shard.org_vocab_start, shard.org_vocab_end) != (0, 129280)
            or weight.shape != (129280, 256)
            or weight.dtype != torch.bfloat16
            or not weight.is_contiguous()
        ):
            return None
        if self._w2_cache_weight is not weight:
            if torch.cuda.is_current_stream_capturing():
                return None
            from sglang.kernels.ops.speculative.dspark.draft_markov_w2_cache import (
                MarkovW2Cache,
                W2Kernel,
            )

            try:
                kernel = W2Kernel()
            except (OSError, RuntimeError, AttributeError) as exc:
                logger.warning("Disabling the optional Draft Markov W2 cache: %s", exc)
                self._w2_row_cache_enabled = False
                return None
            self._w2_row_cache = MarkovW2Cache(device, kernel)
            self._w2_cache_weight = weight
            head._draft_w2_cache = self._w2_row_cache
        # The single full-B64 replay stream owns both dependent steps.
        return (self._w2_row_cache, weight) if get_is_capture_mode() else None

    def _markov_block(self, model_hidden, sample_hidden, anchor, bs: int):
        base_logits, confidence_features = self.model.compute_base_logits(model_hidden)
        base_logits = base_logits.view(bs, self.gamma, -1)
        # bs is the padded graph bucket, a Python int: fixed per captured graph.
        if self._markov_walker is not None and self._markov_walker.supports(bs):
            draft_tokens = self._markov_walker.walk(
                base_logits=base_logits,
                anchor=anchor,
                temps=None if self.greedy_draft else self.params.step_temperatures[:bs],
                tokens_out=self.out[: bs * self.gamma],
                corrected_out=None if self.greedy_draft else self.step_logits[:bs],
            )
            # Every rank walks all the steps; rank 0's tokens are kept, as after each
            # step of the default walk.
            draft_tokens = self._tp_sync.sync(SpecTpSyncSite.DSPARK_DRAFT, draft_tokens)
            return draft_tokens, confidence_features
        cached_bias = None
        if (
            self._w2_row_cache_enabled
            and bs == 64
            and self.gamma == 3
            and self._markov_walker is None
        ):
            cached_bias = self._get_w2_cache(anchor.device)
        draft_tokens, _ = draft_markov_block(
            markov_head=self.markov_head,
            base_logits=base_logits,
            anchor_tokens=anchor,
            draft_hidden=sample_hidden,
            step_temperatures=self.params.step_temperatures[:bs],
            noise=self._noise,
            tp_sync=self._tp_sync,
            logits_out=None
            if self.greedy_draft or self.compact_probs is not None
            else self._step_logits(base_logits)[:bs],
            greedy_draft=self.greedy_draft,
            sharded_accept=self.sharded_accept,
            force_topk=self._force_topk,
            preselect_topk=self._preselect_topk,
            top_ks=None if self.params.top_ks is None else self.params.top_ks[:bs],
            top_ps=None if self.params.top_ps is None else self.params.top_ps[:bs],
            compact_out=None
            if self.compact_probs is None
            else self.compact_probs.take(slice(bs)),
            cached_bias=cached_bias,
        )
        self.out[: draft_tokens.numel()].copy_(draft_tokens.reshape(-1))
        return draft_tokens, confidence_features


def _step_logits_width(model, sharded_accept: bool) -> int:
    if sharded_accept:
        return int(model.lm_head.num_embeddings_per_partition)
    # Unsharded base logits span the cropped vocab.
    return step_logits_width(model.markov_head, int(model.lm_head.org_vocab_size))


def maybe_build_draft_sampler(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    tp_rank: int,
    noise: DraftNoise,
    greedy_draft: bool,
    tp_sync: SpecTpSync,
    sharded_accept: bool = False,
    out=None,
    acceptance_estimator: Optional[OnlineAcceptanceEstimator] = None,
    force_topk: int = 0,
    preselect_topk: bool = False,
    compact_draft_probs: bool = False,
    verify_ids_out: Optional[torch.Tensor | VerifyIDsGraphOutput] = None,
) -> Optional[DsparkDraftSampler]:
    """Build the graph-folded draft sampler, or None (reason logged) when the
    proposal must stay eager."""

    def _eager(reason):
        if tp_rank == 0:
            logger.info("DSpark draft proposal kept eager (reason=%s).", reason)
        return None

    if gamma <= 0:
        return _eager("gamma<=0")
    if draft_model.markov_head is None:
        return _eager("no markov head")
    markov_walker = None
    if envs.SGLANG_DSPARK_OPT_INT8_MARKOV_WALK.get():
        markov_walker = _build_int8_markov_walker(
            draft_model=draft_model,
            gamma=gamma,
            max_bs=min(max_bs, MAX_BS),
            device=device,
            seed=noise.key,
            megakernel=megakernel_draft_sampler(draft_model) is not None,
            online_estimator=acceptance_estimator is not None,
            tp_rank=tp_rank,
        )
    sampler = DsparkDraftSampler(
        model=draft_model,
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        noise=noise,
        tp_sync=tp_sync,
        greedy_draft=greedy_draft,
        sharded_accept=sharded_accept,
        out=out,
        acceptance_estimator=acceptance_estimator,
        markov_walker=markov_walker,
        force_topk=force_topk,
        preselect_topk=preselect_topk,
        compact_draft_probs=compact_draft_probs,
        verify_ids_out=verify_ids_out,
    )
    if tp_rank == 0:
        logger.info(
            "DSpark draft proposal (%s) folded into the draft cuda graph%s.",
            "greedy draft" if greedy_draft else "sampling",
            sampler._draft_strategy.log_suffix,
        )
    return sampler


def _int8_markov_walk_unsupported_reason(
    *, draft_model, megakernel: bool, online_estimator: bool
) -> Optional[str]:
    """None when the int8 kernel computes this drafter's default walk, up to the
    int8 weights and bf16 rounding; MarkovWalker checks the GPU, rank and gamma."""
    if megakernel:
        return "the NVIDIA megakernel plugin runs the draft sampler"
    if block_accept_estimate_enabled():
        return "the block-accept estimator reads greedy rows' step logits"
    if online_estimator:
        return "the online acceptance estimator reads greedy rows' step logits"
    head = draft_model.markov_head
    if head.vocab_shard is not None:
        return "markov_w2 is vocab-sharded over the TP ranks"
    # The fused greedy step's test: the bias is exactly W2 W1[prev].
    if head.greedy_w2_weight() is None:
        return f"the {type(head).__name__} bias is not the markov_w2 GEMV"
    lm_head = draft_model.lm_head
    if not isinstance(lm_head, VocabParallelEmbedding):
        return f"lm_head is {type(lm_head).__name__}"
    vocab = int(lm_head.org_vocab_size)
    if head.vocab_size != vocab:
        return f"markov vocab {head.vocab_size} != lm_head vocab {vocab}"
    if lm_head.num_embeddings_padded != vocab:
        # The kernel reads base logits with row stride V, not a cropped slice.
        return f"lm_head vocab is padded to {lm_head.num_embeddings_padded}"
    if lm_head.weight.dtype != torch.bfloat16:
        return f"lm_head is {lm_head.weight.dtype}, the kernel reads bf16 base logits"
    return None


def _build_int8_markov_walker(
    *,
    draft_model,
    gamma: int,
    max_bs: int,
    device,
    seed: int,
    megakernel: bool,
    online_estimator: bool,
    tp_rank: int,
) -> MarkovWalker:
    reason = _int8_markov_walk_unsupported_reason(
        draft_model=draft_model,
        megakernel=megakernel,
        online_estimator=online_estimator,
    )
    if reason is not None:
        raise ValueError(
            f"SGLANG_DSPARK_OPT_INT8_MARKOV_WALK cannot run this setup: {reason}."
        )
    tic = time.perf_counter()
    head = draft_model.markov_head
    walker = MarkovWalker(
        w1=head.markov_w1.weight.detach(),
        w2=head.greedy_w2_weight().detach(),
        gamma=gamma,
        max_bs=max_bs,
        device=device,
        seed=seed,
    )
    walker.warmup()
    if tp_rank == 0:
        logger.info(
            "Build DSpark int8 markov walk end. max_bs=%d, elapsed=%.2f s, "
            "mem usage=%.2f GB.",
            walker.max_bs,
            time.perf_counter() - tic,
            walker.memory_bytes() / (1 << 30),
        )
    return walker

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.kernel_plugins.nvidia import dspark_binding
from sglang.srt.models.dspark import (
    GatedMarkovHead,
    Nemotron35VanillaMarkov,
    RNNHead,
    VanillaMarkov,
)
from sglang.srt.speculative.dspark_components import dspark_draft_sampler as ds
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftBlockProposer,
    DraftNoise,
    _draft_step,
    draft_markov_block,
    sample_draft_block,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VOCAB, RANK, HIDDEN, BS, GAMMA = 211, 8, 16, 4, 5


def _draft(head, sampling_info, offset, greedy_draft=False):
    torch.manual_seed(0)
    base = torch.randn(BS, GAMMA, VOCAB).to(torch.bfloat16)
    hidden = torch.randn(BS, GAMMA, HIDDEN).to(torch.bfloat16)
    anchor = torch.randint(0, VOCAB, (BS,))
    block = sample_draft_block(
        base_logits=base,
        anchor_tokens=anchor,
        draft_hidden=hidden,
        sampling_info=sampling_info,
        markov_head=head,
        noise=DraftNoise(key=3, offset=offset),
        device="cpu",
        tp_sync=SimpleNamespace(sync=lambda site, tokens: tokens),
        greedy_draft=greedy_draft,
    )
    return block, base, hidden, anchor


def _step_logits_along(head, base, hidden, anchor, tokens):
    state = head.init_state(hidden)
    prev = anchor
    rows = []
    for step in range(GAMMA):
        bias, state = head.step_bias(prev, hidden_states=hidden[:, step], state=state)
        rows.append(base[:, step] + bias)
        prev = tokens[:, step]
    return torch.stack(rows, dim=1)


class TestSampleDraftBlock(CustomTestCase):
    def test_compact_w2_cache_keeps_first_projection_and_rng_progression(self):
        base = torch.zeros(2, 3, 5)
        anchor = torch.tensor([1, 3])
        compact = Mock()

        def run(use_cache):
            # A deterministic sampling stand-in observes the same corrected
            # scores and RNG offset on the cached and uncached paths.
            def bias_for(ids):
                return ids[:, None] + torch.arange(5)

            head = SimpleNamespace(
                init_state=Mock(return_value=None),
                step_corrected_logits=Mock(
                    side_effect=lambda ids, x: x + bias_for(ids)
                ),
                step_bias=Mock(
                    side_effect=AssertionError("unexpected bias projection")
                ),
                get_prev_embeddings=Mock(),
                vocab_shard=None,
                step_logits_dtype=lambda _: torch.float32,
            )
            cache = Mock()
            cache.project.side_effect = lambda ids, *_: (bias_for(ids), None)
            offset = torch.zeros(1, dtype=torch.int64)
            scores = []

            def sample(**kw):
                corrected = kw["corrected_logits"]
                if corrected is None:
                    corrected = kw["base_logits"] + kw["bias"]
                scores.append((corrected.clone(), kw["step"], kw["offset"].item()))
                return (corrected.sum(dim=1).long() + kw["step"] + kw["key"]) % 5

            with patch(
                "sglang.srt.speculative.dspark_components.dspark_draft.markov_sample_topk",
                side_effect=sample,
            ):
                tokens, logits = draft_markov_block(
                    markov_head=head,
                    base_logits=base,
                    anchor_tokens=anchor,
                    draft_hidden=None,
                    step_temperatures=torch.full((2,), 0.3),
                    noise=DraftNoise(key=7, offset=offset),
                    tp_sync=SimpleNamespace(sync=lambda site, ids: ids),
                    force_topk=1024,
                    top_ks=torch.full((2,), 1024, dtype=torch.int32),
                    top_ps=torch.full((2,), 0.95),
                    compact_out=compact,
                    cached_bias=(cache, object()) if use_cache else None,
                )
            self.assertIsNone(logits)
            self.assertEqual(offset.item(), 1)
            self.assertEqual(
                head.step_corrected_logits.call_count, 1 if use_cache else 3
            )
            self.assertEqual(cache.project.call_count, 2 if use_cache else 0)
            self.assertTrue(
                torch.equal(
                    head.step_corrected_logits.call_args_list[0].args[0], anchor
                )
            )
            if use_cache:
                for step, call in enumerate(cache.project.call_args_list):
                    self.assertTrue(torch.equal(call.args[0], tokens[:, step]))
            return tokens, scores

        before, expected = run(False)
        after, actual = run(True)
        torch.testing.assert_close(before, after, atol=0, rtol=0)
        for (a, step, offset), (b, ref_step, ref_offset) in zip(
            actual, expected, strict=True
        ):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
            self.assertEqual((step, offset), (ref_step, ref_offset))

    def test_compact_step_uses_corrected_projection_or_bias_fallback(self):
        base = torch.zeros(2, 8)
        corrected = torch.ones_like(base)
        bias = torch.full_like(base, 2)
        tokens = torch.zeros(2, dtype=torch.int64)
        for result in (corrected, None):
            with self.subTest(fused=result is not None):
                head = SimpleNamespace(
                    step_corrected_logits=Mock(return_value=result),
                    step_bias=Mock(return_value=(bias, None)),
                    vocab_shard=None,
                    step_logits_dtype=lambda _: torch.float32,
                )
                with patch(
                    "sglang.srt.speculative.dspark_components.dspark_draft.markov_sample_topk",
                    return_value=tokens,
                ) as sample:
                    output, _ = _draft_step(
                        head,
                        tokens,
                        base,
                        hidden_states=None,
                        state=None,
                        temperatures=torch.ones(2),
                        noise=DraftNoise(
                            key=3, offset=torch.zeros(1, dtype=torch.int64)
                        ),
                        step=0,
                        logits_out=None,
                        sharded_accept=False,
                        force_topk=4,
                        top_ks=torch.full((2,), 4),
                        top_ps=torch.ones(2),
                        compact_out=SimpleNamespace(),
                    )
                self.assertIs(output, tokens)
                self.assertIs(sample.call_args.kwargs["corrected_logits"], result)
                self.assertIs(
                    sample.call_args.kwargs["bias"], bias if result is None else None
                )
                self.assertEqual(head.step_bias.call_count, int(result is None))

    def test_greedy_rows_take_the_argmax_and_keep_their_logits(self):
        for head in (
            VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK),
            RNNHead(vocab_size=VOCAB, markov_rank=RANK, hidden_size=HIDDEN),
        ):
            head = head.to(torch.bfloat16)
            # top_k <= 1 marks a greedy request; rows 0 and 2 are greedy.
            sampling_info = SimpleNamespace(
                is_all_greedy=False,
                temperatures=torch.tensor([[0.7], [1.0], [1.0], [1.3]]),
                top_ks=torch.tensor([1, 50, 1, 50]),
            )
            offset = torch.zeros(1, dtype=torch.int64)
            block, base, hidden, anchor = _draft(head, sampling_info, offset)
            logits = _step_logits_along(head, base, hidden, anchor, block.draft_tokens)
            self.assertEqual(block.corrected_logits.dtype, logits.dtype)
            self.assertTrue(torch.equal(block.corrected_logits, logits))
            greedy = torch.tensor([True, False, True, False])
            self.assertTrue(
                torch.equal(
                    block.draft_tokens[greedy], logits[greedy].float().argmax(-1)
                )
            )
            # The sampled rows drew noise: they leave the argmax somewhere.
            self.assertFalse(
                torch.equal(
                    block.draft_tokens[~greedy], logits[~greedy].float().argmax(-1)
                )
            )
            self.assertEqual(block.greedy_mask.tolist(), greedy.tolist())
            self.assertEqual(offset.item(), 1)

    def test_greedy_draft_takes_every_argmax_and_keeps_no_logits(self):
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(torch.bfloat16)
        # Sampling requests too: a greedy draft ignores their temperatures.
        sampling_info = SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.tensor([[0.7], [1.0], [1.0], [1.3]]),
            top_ks=torch.tensor([50, 50, 1, 50]),
        )
        offset = torch.zeros(1, dtype=torch.int64)
        block, base, hidden, anchor = _draft(
            head, sampling_info, offset, greedy_draft=True
        )
        logits = _step_logits_along(head, base, hidden, anchor, block.draft_tokens)
        self.assertTrue(torch.equal(block.draft_tokens, logits.float().argmax(-1)))
        self.assertIsNone(block.corrected_logits)
        self.assertTrue(block.greedy_draft)


class TestFusedGreedyEligibility(CustomTestCase):
    def test_only_the_plain_w2_gemv_head_fuses(self):
        # A head that changes the bias must keep the shared op.
        heads = (
            (VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK), True),
            (
                Nemotron35VanillaMarkov(
                    vocab_size=VOCAB, markov_rank=RANK, quant_config=None, prefix=""
                ),
                False,
            ),
            (
                GatedMarkovHead(vocab_size=VOCAB, markov_rank=RANK, hidden_size=HIDDEN),
                False,
            ),
            (RNNHead(vocab_size=VOCAB, markov_rank=RANK, hidden_size=HIDDEN), False),
        )
        for head, fuses in heads:
            with self.subTest(head=type(head).__name__):
                self.assertIs(head.greedy_w2_weight() is not None, fuses)


def _folded_draft_model():
    """A draft model for the folded proposal."""
    model = SimpleNamespace(
        markov_head=VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK),
        sample_from_anchor=True,
        confidence_head=SimpleNamespace(proj=SimpleNamespace(weight=torch.zeros(1))),
        lm_head=SimpleNamespace(org_vocab_size=VOCAB),
        compute_base_logits=Mock(
            side_effect=lambda h: (torch.zeros(h.shape[0], VOCAB), h + 1)
        ),
        compute_confidence=Mock(
            side_effect=lambda **kw: (torch.zeros(BS, GAMMA), torch.zeros(BS, GAMMA))
        ),
    )
    return model


def _build(model, *, greedy_draft, factory=None, agree=None, verify_ids_out=None):
    """maybe_build_draft_sampler, with factory as the megakernel's draft sampler."""
    with (
        patch.object(dspark_binding, "megakernel_draft_sampler", return_value=factory),
        patch.object(dspark_binding, "megakernel_agree", agree or Mock()),
        patch.object(dspark_binding, "get_dp_tp_group", return_value="draft tp group"),
    ):
        return ds.maybe_build_draft_sampler(
            draft_model=model,
            gamma=GAMMA,
            max_bs=2 * BS,
            device="cpu",
            tp_rank=1,
            noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
            greedy_draft=greedy_draft,
            tp_sync="sync",
            verify_ids_out=verify_ids_out,
        )


class TestMegakernelDraftSampler(CustomTestCase):
    def test_w2_cache_flags_do_not_enable_unsupported_sampling_modes(self):
        ordinary = ds.envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_CACHE
        compact = ds.envs.SGLANG_EXPERIMENT_PPU_DSV41_DRAFT_MARKOV_W2_COMPACT_CACHE
        cases = (
            (False, False, 1024, True, False, False, False),
            (True, False, 1024, True, False, False, False),
            (False, True, 1024, True, False, False, True),
            (False, True, 512, True, False, False, False),
            (False, True, 1024, False, False, False, False),
            (False, True, 1024, True, True, False, False),
            (False, True, 1024, True, False, True, False),
            (True, False, 0, False, False, False, True),
        )
        for (
            ordinary_on,
            compact_on,
            k,
            compact_probs,
            preselect,
            sharded,
            expect,
        ) in cases:
            with (
                self.subTest(
                    ordinary=ordinary_on,
                    compact=compact_on,
                    k=k,
                    compact_probs=compact_probs,
                    preselect=preselect,
                    sharded=sharded,
                ),
                ordinary.override(ordinary_on),
                compact.override(compact_on),
                patch.object(
                    ds,
                    "bind_dspark_draft_strategy",
                    return_value=SimpleNamespace(strategy=None, step_logits=None),
                ),
            ):
                sampler = ds.DsparkDraftSampler(
                    model=_folded_draft_model(),
                    gamma=3,
                    max_bs=64,
                    device="cpu",
                    noise=DraftNoise(key=3, offset=torch.zeros(1, dtype=torch.int64)),
                    greedy_draft=False,
                    tp_sync=None,
                    force_topk=k,
                    preselect_topk=preselect,
                    sharded_accept=sharded,
                    compact_draft_probs=compact_probs,
                )
                self.assertEqual(sampler._w2_row_cache_enabled, expect)

    def test_mid_fold_writes_verify_ids_into_the_supplied_view(self):
        arena = torch.full((2 * BS, GAMMA + 1), -1, dtype=torch.int64)
        ids = torch.arange(BS * GAMMA)
        tokens = torch.full((BS, GAMMA), 11)
        with (
            ds.envs.SGLANG_OPT_DSV41_DSPARK_MID_FOLD.override(True),
            patch.object(ds, "draft_markov_block", return_value=(tokens, None)),
        ):
            sampler = _build(
                _folded_draft_model(), greedy_draft=True, verify_ids_out=arena
            )
            self.assertIs(sampler.verify_ids, arena)
            sampler(torch.ones(BS * GAMMA, HIDDEN), ids)
        self.assertTrue(torch.equal(arena[:BS, 0], ids[::GAMMA]))
        self.assertTrue(torch.equal(arena[:BS, 1:], tokens))
        self.assertTrue(arena[BS:].eq(-1).all())

    def test_the_megakernel_step_runs_only_on_the_batch_sizes_every_rank_serves(self):
        """A served batch size runs the megakernel's step in place of the base
        logits and the Markov block, writing SGLang's buffers; every other size runs
        SGLang's block. The served sizes are agreed over the token-sync group, since
        a rank on SGLang's block waits in a sync its peers never enter."""
        hidden, input_ids = torch.randn(BS * GAMMA, HIDDEN), torch.arange(BS * GAMMA)
        step = Mock(side_effect=lambda h, anchor: ("tokens", h * 2))
        factory = Mock(return_value=lambda bs: step if bs == BS else None)
        agree, model = Mock(), _folded_draft_model()
        with patch.object(ds, "draft_markov_block", side_effect=AssertionError):
            sampler = _build(model, greedy_draft=False, factory=factory, agree=agree)
            sampler(hidden, input_ids)
        agree.assert_called_once_with(
            (BS,), what="draft sampler batch sizes", group="draft tp group"
        )
        model.compute_base_logits.assert_not_called()
        self.assertIs(factory.call_args.kwargs["draft_tokens"], sampler.out)
        self.assertIs(factory.call_args.kwargs["step_logits"], sampler.step_logits)
        self.assertTrue(torch.equal(step.call_args.args[1], input_ids[::GAMMA]))

        declined = Mock(return_value=lambda bs: None)
        tokens = torch.full((BS, GAMMA), 7)
        with (
            patch.object(
                ds, "draft_markov_block", return_value=(tokens, None)
            ) as stock,
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        ):
            sampler = _build(
                _folded_draft_model(), greedy_draft=False, factory=declined
            )
            sampler(torch.ones(BS * GAMMA, HIDDEN), input_ids)
        stock.assert_called_once()
        self.assertTrue(sampler.out[: BS * GAMMA].eq(7).all())

    def test_absent_provider_uses_the_always_present_stock_strategy(self):
        tokens = torch.full((BS, GAMMA), 11)
        input_ids = torch.arange(BS * GAMMA)
        with patch.object(
            ds, "draft_markov_block", return_value=(tokens, None)
        ) as stock:
            sampler = _build(_folded_draft_model(), greedy_draft=True)
            sampler(torch.ones(BS * GAMMA, HIDDEN), input_ids)
        stock.assert_called_once()
        self.assertTrue(sampler.out[: BS * GAMMA].eq(11).all())


class TestDraftParamsRestage(CustomTestCase):
    def test_the_draft_params_are_restaged_only_when_their_inputs_change(self):
        """The draft graph's sampling params are copied from the batch's temperature /
        top-k tensors; a step whose sampler, bs and tensors are the ones last staged
        skips the copy, and any change (a rebound tensor after filter / merge, a new
        bs, another sampler) restages."""

        proposer = SimpleNamespace(
            _force_topk=0,
            _staged_params_key=None,
            num_staged_params_skips=0,
            num_staged_params_calls=0,
        )
        staged = []
        sampler = SimpleNamespace(
            stage_sampling_params=lambda **kw: staged.append(
                (kw["bs"], kw["sampling_info"])
            )
        )
        info = SimpleNamespace(temperatures=torch.ones(4), top_ks=torch.ones(4))

        def stage(sampler, bs, sampling_info):
            DraftBlockProposer._stage_sampling_params(
                proposer, sampler, bs=bs, sampling_info=sampling_info
            )

        stage(sampler, 4, info)
        stage(sampler, 4, info)  # unchanged: skipped
        info.temperatures = info.temperatures[:3]  # rebound, as filter_batch does
        stage(sampler, 3, info)
        stage(sampler, 2, info)  # another bs
        other = SimpleNamespace(stage_sampling_params=sampler.stage_sampling_params)
        stage(other, 2, info)  # another sampler
        stage(other, 2, None)
        stage(other, 2, None)  # no sampling info twice: skipped
        self.assertEqual([bs for bs, _ in staged], [4, 3, 2, 2, 2])
        self.assertEqual(proposer.num_staged_params_skips, 2)
        self.assertEqual(proposer.num_staged_params_calls, 7)

    def test_top_p_rebinding_restages_an_opted_in_graph(self):
        proposer = SimpleNamespace(
            _force_topk=2,
            _staged_params_key=None,
            num_staged_params_skips=0,
            num_staged_params_calls=0,
        )
        sampler = Mock()
        info = SimpleNamespace(
            temperatures=torch.ones(2), top_ks=torch.full((2,), 8), top_ps=torch.ones(2)
        )
        for _ in range(2):
            DraftBlockProposer._stage_sampling_params(
                proposer, sampler, bs=2, sampling_info=info
            )
        sampler.stage_sampling_params.assert_called_once()
        info.top_ps = torch.tensor([0.7, 0.9])
        DraftBlockProposer._stage_sampling_params(
            proposer, sampler, bs=2, sampling_info=info
        )
        self.assertEqual(sampler.stage_sampling_params.call_count, 2)


if __name__ == "__main__":
    unittest.main()

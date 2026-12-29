import unittest
from contextlib import ExitStack, contextmanager
from types import MethodType, SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

import sglang.srt.layers.quantization.unquant as unquant
import sglang.srt.models.deepseek_v4  # noqa: F401  (import side-effect)
import sglang.srt.models.deepseek_v4_dspark as dspark_v4_module
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import (
    MarkovGreedyStep,
)
from sglang.srt.models.deepseek_v4_dspark import (
    DSparkV4MarkovHead,
    MarkovW2ShardGeometry,
)
from sglang.srt.models.dspark import (
    DSparkConfidenceHead,
    DSparkDraftMixin,
    VanillaMarkov,
)
from sglang.srt.speculative.dspark_components.dspark_draft import (
    DraftNoise,
    draft_markov_block,
    sample_draft_block,
)
from sglang.srt.speculative.dspark_components.dspark_draft_sampler import (
    DsparkDraftSampler,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-small")

DEVICE = torch.device("cuda")
VOCAB, RANK, BS, GAMMA = 10000, 16, 8, 5


class TestDSparkV4MarkovW2SailRoute(CustomTestCase):
    VOCAB, RANK = 256, 32

    def _make_head(self):
        torch.manual_seed(19)
        head = object.__new__(DSparkV4MarkovHead)
        torch.nn.Module.__init__(head)
        head.vocab_size = self.VOCAB
        head.markov_rank = self.RANK
        head._is_dsv41 = False
        head._opt_markov_w2_bf16 = True
        head._opt_markov_w2_tp_shard = True
        head._opt_markov_w2_deepgemm = True
        head._tp_shard = None
        head._shard_group = None
        head._markov_w2_warmup_m = None
        head.vocab_shard = None
        head.markov_w1 = torch.nn.Embedding(self.VOCAB, self.RANK).to(
            device=DEVICE, dtype=torch.bfloat16
        )
        head.markov_w2 = torch.nn.Linear(
            self.RANK, self.VOCAB, bias=False, dtype=torch.bfloat16
        ).to(DEVICE)
        return head

    def _configure_shard(self, head):
        head._tp_shard = MarkovW2ShardGeometry(
            tp_size=2,
            org_vocab_start=32,
            org_vocab_end=160,
            num_embeddings_per_partition=128,
            num_embeddings_padded=256,
        )

    @contextmanager
    def _route(
        self,
        *,
        ppu=True,
        jit=True,
        backend=None,
        batch_invariant=False,
        compiling=False,
        sm=89,
    ):
        if backend is None:
            backend = unquant.Bf16GemmBackend.AUTO
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(unquant, "_is_ppu", ppu))
            stack.enter_context(
                mock.patch.object(unquant, "_PPU_BF16_DENSE_DEVICE_SM", sm)
            )
            stack.enter_context(
                mock.patch.object(unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit)
            )
            stack.enter_context(
                mock.patch.object(
                    unquant, "get_bf16_gemm_backend", return_value=backend
                )
            )
            stack.enter_context(
                mock.patch.object(
                    unquant,
                    "is_batch_invariant_mode_enabled",
                    return_value=batch_invariant,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    torch.compiler, "is_compiling", return_value=compiling
                )
            )
            stack.enter_context(
                mock.patch.object(
                    dspark_v4_module, "get_exec", side_effect=ValueError("unpublished")
                )
            )
            yield

    def test_project_bias_dispatches_through_shared_helper(self):
        head = self._make_head()
        latent = torch.randn(3, self.RANK, device=DEVICE, dtype=torch.bfloat16)
        seen = []
        warmups = []

        def shared(x, w, **kwargs):
            seen.append((tuple(x.shape), tuple(w.shape)))
            warmups.append(kwargs.get("warmup_m_list"))
            return F.linear(x, w)

        with (
            self._route(),
            mock.patch.object(
                unquant, "_ppu_bf16_dense_linear", side_effect=shared
            ) as shared_mock,
        ):
            out = head.project_bias(latent)
        self.assertEqual(seen, [((3, self.RANK), (self.VOCAB, self.RANK))])
        self.assertEqual(shared_mock.call_count, 1)
        self.assertIsNotNone(warmups[0])
        self.assertIn(3, warmups[0])
        self.assertLessEqual(max(warmups[0]), 64)
        self.assertNotIn(16384, warmups[0])
        expected = F.linear(latent, head.markov_w2.weight).float()
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(torch.equal(out, expected))

    def test_tp_sharded_step_bias_dispatches_through_shared_helper(self):
        head = self._make_head()
        self._configure_shard(head)
        prev = torch.randint(0, self.VOCAB, (4,), device=DEVICE)
        latent = head.get_prev_embeddings(prev)
        weight_local = head.markov_w2.weight[32:160]
        with (
            self._route(),
            mock.patch.object(
                unquant,
                "_ppu_bf16_dense_linear",
                side_effect=lambda x, w, **kwargs: F.linear(x, w),
            ) as shared_mock,
        ):
            bias, state = head.step_bias(prev, hidden_states=None, state=None)
        self.assertEqual(shared_mock.call_count, 1)
        self.assertIsNone(state)
        warmup = shared_mock.call_args.kwargs["warmup_m_list"]
        self.assertIn(4, warmup)
        self.assertLessEqual(max(warmup), 64)
        self.assertNotIn(16384, warmup)
        expected = F.linear(latent, weight_local)
        self.assertEqual(bias.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(bias, expected))

    def test_markov_warmup_list_tracks_decode_graph_buckets(self):
        decode = SimpleNamespace(bs=[1, 2, 4, 8], max_bs=8)
        graph = SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
        with mock.patch.object(
            dspark_v4_module,
            "get_exec",
            return_value=SimpleNamespace(graph=graph),
        ):
            rows = dspark_v4_module._markov_w2_warmup_m_list()
        self.assertEqual(rows, (1, 2, 4, 8))
        self.assertLess(max(rows), 16384)

    def test_markov_warmup_list_falls_back_without_runtime_context(self):
        with mock.patch.object(
            dspark_v4_module, "get_exec", side_effect=ValueError("not published")
        ):
            rows = dspark_v4_module._markov_w2_warmup_m_list()
        self.assertEqual(rows, tuple(range(1, 65)))
        self.assertNotIn(16384, rows)

    def test_opt_outs_keep_linear_fallback(self):
        head = self._make_head()
        self._configure_shard(head)
        latent = torch.randn(3, self.RANK, device=DEVICE, dtype=torch.bfloat16)
        prev = torch.randint(0, self.VOCAB, (4,), device=DEVICE)
        for name, kwargs in (
            ("not sail", dict(ppu=False)),
            # SM80 (810E) is below the helper's SM89 floor: both projections
            # must bypass the kernel and keep their F.linear outputs.
            ("sm80", dict(sm=80)),
            ("jit disabled", dict(jit=False)),
            ("torch backend", dict(backend=unquant.Bf16GemmBackend.TORCH)),
            ("deterministic", dict(batch_invariant=True)),
            ("compiling", dict(compiling=True)),
        ):
            with (
                self.subTest(name=name),
                self._route(**kwargs),
                mock.patch.object(
                    unquant,
                    "_ppu_bf16_dense_linear",
                    side_effect=AssertionError("must not route"),
                ) as shared_mock,
            ):
                out = head.project_bias(latent)
                bias, state = head.step_bias(prev, hidden_states=None, state=None)
            self.assertEqual(shared_mock.call_count, 0)
            self.assertIsNone(state)
            expected_out = F.linear(latent, head.markov_w2.weight).float()
            self.assertTrue(torch.equal(out, expected_out))
            expected_bias = F.linear(
                head.get_prev_embeddings(prev), head.markov_w2.weight[32:160]
            )
            self.assertTrue(torch.equal(bias, expected_bias))

    def test_backend_errors_fall_back_to_linear_with_diagnostics(self):
        head = self._make_head()
        self._configure_shard(head)
        latent = torch.randn(3, self.RANK, device=DEVICE, dtype=torch.bfloat16)
        prev = torch.randint(0, self.VOCAB, (4,), device=DEVICE)
        expected_out = F.linear(latent, head.markov_w2.weight).float()
        expected_bias = F.linear(
            head.get_prev_embeddings(prev), head.markov_w2.weight[32:160]
        )
        saved_stats = dict(unquant._ppu_bf16_dense_stats())
        try:
            for error in (
                ImportError("missing kernel"),
                AttributeError("no backend"),
                RuntimeError("boom"),
            ):
                with self.subTest(error=type(error).__name__):
                    unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
                    with (
                        self._route(),
                        mock.patch.object(
                            unquant, "_ppu_gemm_nt_bf16", side_effect=error
                        ),
                        mock.patch.object(unquant.logger, "warning"),
                    ):
                        out = head.project_bias(latent)
                        bias, state = head.step_bias(
                            prev, hidden_states=None, state=None
                        )
                    self.assertIsNone(state)
                    self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 2)
                    self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 0)
                    self.assertTrue(torch.equal(out, expected_out))
                    self.assertTrue(torch.equal(bias, expected_bias))
        finally:
            unquant._ppu_bf16_dense_stats().update(saved_stats)


class TestDraftMarkovBlockGraph(CustomTestCase):
    def test_captured_block_matches_eager(self):
        # Same tokens and logits as eager; the noise counter advances per replay.
        torch.manual_seed(0)
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(DEVICE)
        head = head.to(torch.bfloat16)
        base = torch.randn(BS, GAMMA, VOCAB, device=DEVICE).to(torch.bfloat16)
        anchor = torch.randint(0, VOCAB, (BS,), device=DEVICE)
        temperatures = torch.rand(BS, device=DEVICE) + 0.3
        temperatures[::2] = 0.0
        noise = DraftNoise(
            key=11, offset=torch.zeros(1, dtype=torch.int64, device=DEVICE)
        )
        logits_out = torch.empty(BS, GAMMA, VOCAB, dtype=torch.bfloat16, device=DEVICE)
        tokens_out = torch.empty(BS, GAMMA, dtype=torch.int64, device=DEVICE)

        def block():
            tokens, _ = draft_markov_block(
                markov_head=head,
                base_logits=base,
                anchor_tokens=anchor,
                draft_hidden=None,
                step_temperatures=temperatures,
                noise=noise,
                tp_sync=SimpleNamespace(sync=lambda site, value: value),
                logits_out=logits_out,
            )
            tokens_out.copy_(tokens)

        block()  # warm up the triton kernels outside the capture
        noise.offset.zero_()
        block()
        eager_tokens, eager_logits = tokens_out.clone(), logits_out.clone()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            block()
        noise.offset.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(tokens_out, eager_tokens))
        self.assertTrue(torch.equal(logits_out, eager_logits))
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(noise.offset.item(), 2)
        self.assertFalse(torch.equal(tokens_out[1::2], eager_tokens[1::2]))
        self.assertTrue(torch.equal(tokens_out[::2], eager_tokens[::2]))

    def test_one_greedy_row_matches_eager_and_fp32_reference(self):
        # The fused one-row kernel runs; the graph replays eager; both match FP32.
        torch.manual_seed(2)
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(DEVICE)
        head = head.to(torch.bfloat16)
        base = torch.randn(1, GAMMA, VOCAB, device=DEVICE).to(torch.bfloat16)
        anchor = torch.randint(0, VOCAB, (1,), device=DEVICE)
        noise = DraftNoise(
            key=3, offset=torch.zeros(1, dtype=torch.int64, device=DEVICE)
        )
        tokens_out = torch.empty(1, GAMMA, dtype=torch.int64, device=DEVICE)

        def block():
            tokens, logits = draft_markov_block(
                markov_head=head,
                base_logits=base,
                anchor_tokens=anchor,
                draft_hidden=None,
                step_temperatures=torch.zeros(1, device=DEVICE),
                noise=noise,
                tp_sync=SimpleNamespace(sync=lambda site, value: value),
                greedy_draft=True,
            )
            assert logits is None
            tokens_out.copy_(tokens)

        with mock.patch.object(
            MarkovGreedyStep, "execute", wraps=MarkovGreedyStep.execute
        ) as fused:
            block()
        self.assertEqual(fused.call_count, GAMMA)
        eager_tokens = tokens_out.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            block()
        tokens_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(tokens_out, eager_tokens))

        prev = anchor
        for step in range(GAMMA):
            bias = head.markov_w1(prev).float() @ head.markov_w2.weight.float().T
            prev = (base[:, step].float() + bias).argmax(-1)
            self.assertEqual(eager_tokens[0, step].item(), prev.item())

    def test_captured_sampler_matches_eager_block(self):
        # The real tail (staging, static buffers, [:bs] views) against eager.
        torch.manual_seed(1)
        head = VanillaMarkov(vocab_size=VOCAB, markov_rank=RANK).to(DEVICE)
        head = head.to(torch.bfloat16)
        weight = torch.randn(VOCAB, 64, device=DEVICE).to(torch.bfloat16)
        model = SimpleNamespace(
            markov_head=head,
            confidence_head=DSparkConfidenceHead(hidden_size=64, markov_rank=RANK).to(
                DEVICE
            ),
            sample_from_anchor=True,
            lm_head=SimpleNamespace(org_vocab_size=VOCAB, weight=weight),
            compute_base_logits=lambda hidden: (hidden @ weight.T, hidden),
        )
        model.compute_confidence = MethodType(
            DSparkDraftMixin.compute_confidence, model
        )
        tp_sync = SimpleNamespace(sync=lambda site, value: value)
        noise = DraftNoise(
            key=5, offset=torch.zeros(1, dtype=torch.int64, device=DEVICE)
        )
        sampler = DsparkDraftSampler(
            model=model,
            gamma=GAMMA,
            max_bs=2 * BS,
            device=DEVICE,
            noise=noise,
            tp_sync=tp_sync,
            greedy_draft=False,
        )
        hidden = torch.randn(BS * GAMMA, 64, device=DEVICE).to(torch.bfloat16)
        input_ids = torch.randint(0, VOCAB, (BS * GAMMA,), device=DEVICE)
        sampling_info = SimpleNamespace(
            is_all_greedy=False,
            temperatures=(torch.rand(BS, 1, device=DEVICE) + 0.3),
            top_ks=torch.tensor([1, 40] * (BS // 2), device=DEVICE),
        )
        sampler.stage_sampling_params(bs=BS, sampling_info=sampling_info)
        sampler(hidden, input_ids)  # warm up outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            sampler(hidden, input_ids)
        noise.offset.zero_()
        graph.replay()
        torch.cuda.synchronize()

        eager_noise = DraftNoise(
            key=5, offset=torch.zeros(1, dtype=torch.int64, device=DEVICE)
        )
        eager = sample_draft_block(
            base_logits=model.compute_base_logits(hidden)[0].view(BS, GAMMA, -1),
            anchor_tokens=input_ids.view(BS, GAMMA)[:, 0],
            draft_hidden=hidden.view(BS, GAMMA, -1),
            sampling_info=sampling_info,
            markov_head=head,
            noise=eager_noise,
            device=DEVICE,
            tp_sync=tp_sync,
            greedy_draft=False,
        )
        self.assertTrue(
            torch.equal(sampler.out[: BS * GAMMA].view(BS, GAMMA), eager.draft_tokens)
        )
        self.assertTrue(torch.equal(sampler.step_logits[:BS], eager.corrected_logits))
        self.assertEqual(noise.offset.item(), eager_noise.offset.item())
        # Folded steps carry the confidence the eager proposal computes.
        confidence, confidence_raw = model.compute_confidence(
            anchor_tokens=input_ids.view(BS, GAMMA)[:, 0],
            draft_tokens=eager.draft_tokens,
            confidence_features=hidden,
        )
        self.assertTrue(torch.equal(sampler.confidence_out[:BS], confidence))
        self.assertTrue(torch.equal(sampler.confidence_raw_out[:BS], confidence_raw))


if __name__ == "__main__":
    unittest.main()

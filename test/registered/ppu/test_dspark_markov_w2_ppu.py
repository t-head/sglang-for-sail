"""PPU DeepGEMM BF16 real-kernel tests for the DSpark Markov w2 projection.

Unlike the route-gate tests in test_dspark_draft_graph.py, these exercise the
actual `sail_deepgemm_bf16_linear` helper and DeepGEMM BF16 kernel through
`DSparkV4MarkovHead.project_bias` and the TP-sharded `step_bias`. Each test
warms the kernel before CUDA Graph capture, changes inputs between replays and
asserts kernel hits with zero backend errors so a silent F.linear fallback
cannot pass.
"""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

import sglang.srt.layers.deep_gemm_wrapper.compile_utils as compile_utils
import sglang.srt.layers.quantization.unquant as unquant
from sglang.srt.models.deepseek_v4_dspark import (
    DSparkV4MarkovHead,
    MarkovW2ShardGeometry,
)
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")

DEVICE = torch.device("cuda")
VOCAB, RANK = 512, 256


@unittest.skipUnless(
    torch.cuda.is_available()
    and is_sail()
    and unquant.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
    and get_platform().device_sm >= 89,
    "requires a SAIL SM89+ device with the DeepGEMM JIT enabled",
)
class TestDSparkMarkovW2PpuKernel(CustomTestCase):
    def setUp(self):
        self._saved_stats = dict(unquant._ppu_bf16_dense_stats())
        unquant._ppu_bf16_dense_stats().update(hit=0, fallback=0, error=0)
        # Exercise the serving warmup path: the eager call must run the
        # bounded BF16 sweep and the ONLY_COMPILE mode transition before
        # capture. An isolated initialization dictionary keeps the sweep off
        # already-warmed keys and restores global state afterwards; the
        # Markov warmup list bounds it away from the generic 16K-row sweep.
        self._init_dict = {}
        for name, value in (
            ("_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
            ("_DO_COMPILE_ALL", True),
            ("_INITIALIZATION_DICT", self._init_dict),
            ("_WARMUP_FAILURE_COUNTS", {}),
        ):
            scoped = patch.object(compile_utils, name, value)
            scoped.start()
            self.addCleanup(scoped.stop)
        if not unquant.get_bf16_gemm_backend().is_auto():
            raise unittest.SkipTest("BF16 gemm backend is not AUTO")
        if unquant.is_batch_invariant_mode_enabled():
            raise unittest.SkipTest("deterministic inference disables this route")

    def tearDown(self):
        unquant._ppu_bf16_dense_stats().update(self._saved_stats)

    def _make_head(self):
        torch.manual_seed(19)
        head = object.__new__(DSparkV4MarkovHead)
        torch.nn.Module.__init__(head)
        head.vocab_size = VOCAB
        head.markov_rank = RANK
        head._is_dsv41 = False
        head._opt_markov_w2_bf16 = True
        head._opt_markov_w2_tp_shard = True
        head._opt_markov_w2_deepgemm = True
        head._tp_shard = None
        head._shard_group = None
        head._markov_w2_warmup_m = None
        head.vocab_shard = None
        head.markov_w1 = torch.nn.Embedding(VOCAB, RANK).to(
            device=DEVICE, dtype=torch.bfloat16
        )
        head.markov_w2 = torch.nn.Linear(
            RANK, VOCAB, bias=False, dtype=torch.bfloat16
        ).to(DEVICE)
        # Unit-normal weights, as in test_ppu_bf16_dense_gemm.py: the default
        # Linear init shrinks outputs to ~0.58, where atol=2e-2 would still
        # admit large relative errors; unit-normal weights put the output
        # scale near sqrt(RANK) so the replay tolerances stay strict.
        with torch.no_grad():
            head.markov_w2.weight.normal_()
        return head

    def _assert_kernel_ran(self, hits_before, errors_before):
        stats = unquant._ppu_bf16_dense_stats()
        self.assertEqual(stats["error"], errors_before)
        self.assertGreater(stats["hit"], hits_before)

    def test_project_bias_real_kernel_matches_linear_across_graph_replays(self):
        head = self._make_head()
        rows = 3
        latent_a = torch.randn(rows, RANK, device=DEVICE, dtype=torch.bfloat16)
        latent_b = torch.randn(rows, RANK, device=DEVICE, dtype=torch.bfloat16)
        latent_c = torch.randn(rows, RANK, device=DEVICE, dtype=torch.bfloat16)
        static_latent = torch.empty_like(latent_a)
        static_out = torch.empty(rows, VOCAB, dtype=torch.float32, device=DEVICE)

        def run():
            static_out.copy_(head.project_bias(static_latent))

        static_latent.copy_(latent_a)
        run()  # bounded warmup sweep + JIT compile before capture
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)
        self.assertLess(max(head._markov_w2_warmup_m), 16384)
        # The eager call ran the bounded precompile sweep, not the generic
        # dense M list, and marked only its own warmup key complete.
        self.assertEqual(len(self._init_dict), 1)
        (warmup_key,) = self._init_dict
        self.assertIn(("m_list", head._markov_w2_warmup_m), warmup_key)

        hits_before = unquant._ppu_bf16_dense_stats()["hit"]
        errors_before = unquant._ppu_bf16_dense_stats()["error"]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        self._assert_kernel_ran(hits_before, errors_before)

        for latent in (latent_b, latent_c):
            static_latent.copy_(latent)
            graph.replay()
            torch.cuda.synchronize()
            expected = F.linear(latent, head.markov_w2.weight).float()
            torch.testing.assert_close(static_out, expected, rtol=2e-2, atol=2e-2)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)

    def test_tp_sharded_step_bias_real_kernel_across_graph_replays(self):
        head = self._make_head()
        head._tp_shard = MarkovW2ShardGeometry(
            tp_size=2,
            org_vocab_start=128,
            org_vocab_end=384,
            num_embeddings_per_partition=256,
            num_embeddings_padded=512,
        )
        rows = 4
        weight_local = head.markov_w2.weight[128:384]
        prev_a = torch.randint(0, VOCAB, (rows,), device=DEVICE)
        prev_b = torch.randint(0, VOCAB, (rows,), device=DEVICE)
        prev_c = torch.randint(0, VOCAB, (rows,), device=DEVICE)
        static_prev = torch.empty_like(prev_a)
        static_out = torch.empty(rows, 256, dtype=torch.bfloat16, device=DEVICE)

        def run():
            bias, state = head.step_bias(static_prev, hidden_states=None, state=None)
            assert state is None
            static_out.copy_(bias)

        static_prev.copy_(prev_a)
        run()  # bounded warmup sweep + JIT compile before capture
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["hit"], 1)
        self.assertEqual(len(self._init_dict), 1)
        (warmup_key,) = self._init_dict
        self.assertIn(("m_list", head._markov_w2_warmup_m), warmup_key)

        hits_before = unquant._ppu_bf16_dense_stats()["hit"]
        errors_before = unquant._ppu_bf16_dense_stats()["error"]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        self._assert_kernel_ran(hits_before, errors_before)

        for prev in (prev_b, prev_c):
            static_prev.copy_(prev)
            graph.replay()
            torch.cuda.synchronize()
            latent = head.get_prev_embeddings(prev)
            expected = F.linear(latent, weight_local)
            torch.testing.assert_close(static_out, expected, rtol=2e-2, atol=2e-2)
        self.assertEqual(unquant._ppu_bf16_dense_stats()["error"], 0)


if __name__ == "__main__":
    unittest.main()

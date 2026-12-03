import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

from sglang.srt.layers.engram import _PPUEngramWKV
from sglang.srt.layers.quantization import unquant
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    unquant._PPU_BF16_DENSE_DEVICE_SM == 89
    and unquant.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM,
    "requires M890P and DeepGEMM",
)
class TestEngramWKV(CustomTestCase):
    @torch.inference_mode()
    def test_markov_midrange_replay_and_fallback(self):
        import deep_gemm
        from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead

        with torch.device("cuda"):
            w = torch.randn(129280, 256, dtype=torch.bfloat16)
            x = torch.randn(128, 256, dtype=torch.bfloat16)
            ids = torch.arange(128)
        head = SimpleNamespace(
            _tp_shard=SimpleNamespace(org_vocab_start=0, org_vocab_end=w.shape[0]),
            _opt_markov_w2_bf16=True,
            _ppu_bf16_markov_w2=True,
            get_prev_embeddings=lambda t: x[: t.shape[0]],
            markov_w2=SimpleNamespace(weight=w),
        )

        def run(rows):
            y, state = DSparkV4MarkovHead.step_bias(
                head, ids[:rows], hidden_states=None, state=ids
            )
            self.assertIs(state, ids)
            return y

        with patch.object(
            deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt
        ) as op:
            for rows in (64, 128, 16, 32, 63):
                torch.testing.assert_close(run(rows), F.linear(x[:rows], w))
            self.assertEqual(op.call_count, 2)
            head._ppu_bf16_markov_w2 = False
            run(64)
            self.assertEqual(op.call_count, 2)
        head._ppu_bf16_markov_w2 = True
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            y = run(64)
        x.normal_()
        graph.replay()
        torch.testing.assert_close(y, F.linear(x[:64], w))

    @torch.inference_mode()
    def test_large_wkv(self):
        import deep_gemm

        with torch.device("cuda"):
            layer = _PPUEngramWKV(6144, 25600, bias=False, params_dtype=torch.bfloat16)
            layer.weight.normal_(std=0.01)
            x = torch.randn(1024, 6144, dtype=torch.bfloat16)
        with patch.object(
            deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt
        ) as op:
            y, _ = layer(x)
            op.assert_called_once()
            torch.testing.assert_close(
                y, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )
            layer(x[:-1])
            op.assert_called_once()

    @torch.inference_mode()
    def test_large_lm_heads(self):
        import deep_gemm
        from sglang.kernels.ops.gemm.ppu_bf16_projection import try_large_lm_head
        from sglang.srt.environ import envs
        from sglang.srt.layers.logits_processor import LogitsProcessor
        from sglang.srt.models import dspark

        with torch.device("cuda"):
            w = torch.randn(129280, 5120, dtype=torch.bfloat16)
            x = torch.randn(1024, 5120, dtype=torch.bfloat16)
            buf = torch.empty((1024, 129280), dtype=torch.float32)
        head = SimpleNamespace(weight=w, quant_method=None)
        proc = SimpleNamespace(
            use_fp32_lm_head=True,
            use_fp32_lm_head_output=False,
            rl_on_policy_target=None,
        )
        spec = SimpleNamespace(speculative_dspark_lm_head_dtype=None)
        with (
            patch.object(dspark, "get_spec", return_value=spec),
            envs.SGLANG_OPT_PPU_DSV41_LARGE_BF16_LM_HEAD.override(True),
            patch.object(deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt) as op,
        ):

            def run():
                self.assertIs(
                    LogitsProcessor._compute_lm_head(proc, x, head, out=buf), buf
                )
                return dspark.project_through_lm_head(x[:768], head)

            run()
            self.assertEqual(op.call_count, 2)
            self.assertIsNone(try_large_lm_head(x[:768], w, torch.float32))
            self.assertIsNone(try_large_lm_head(x, w, torch.float32, out=buf[:, ::2]))
            self.assertIsNone(try_large_lm_head(x[:-1], w, torch.float32))
            with envs.SGLANG_OPT_PPU_DSV41_LARGE_BF16_LM_HEAD.override(False):
                run()
            self.assertEqual(op.call_count, 2)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                draft = run()
            x.normal_()
            g.replay()
            torch.testing.assert_close(
                buf, torch.mm(x, w.T, out_dtype=torch.float32), rtol=1e-4, atol=1e-3
            )
            torch.testing.assert_close(
                draft, F.linear(x[:768], w), rtol=0.02, atol=0.02
            )

    @torch.inference_mode()
    def test_graph_and_fallback(self):
        import deep_gemm

        with torch.device("cuda"):
            layer = _PPUEngramWKV(6144, 25600, bias=False, params_dtype=torch.bfloat16)
            layer.weight.normal_(std=0.01)
            x = torch.randn(32, 6144, dtype=torch.bfloat16)

        with patch.object(
            deep_gemm, "bf16_gemm_nt", wraps=deep_gemm.bf16_gemm_nt
        ) as op:
            y, bias = layer(x)
            self.assertIsNone(bias)
            op.assert_called_once()
            torch.testing.assert_close(
                y, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )
            for other in (x[:-1], x[:0]):
                result, _ = layer(other)
                torch.testing.assert_close(result, F.linear(other, layer.weight))
            with patch.object(
                unquant, "is_batch_invariant_mode_enabled", return_value=True
            ):
                layer(x)
            op.assert_called_once()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed, _ = layer(x)
        for _ in range(3):
            x.normal_()
            graph.replay()
            torch.testing.assert_close(
                replayed, F.linear(x, layer.weight), rtol=0.02, atol=0.02
            )


if __name__ == "__main__":
    unittest.main()

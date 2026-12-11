"""Preserve LM Head output precision and graph output ownership on PPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm.ppu_bf16_lm_head import try_ppu_bf16_lm_head
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.models import dspark
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU DeepGEMM")
class TestPPUBF16LMHead(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(731)
        cls.weight = (
            torch.randn((129280, 5120), device="cuda", dtype=torch.bfloat16) * 0.01
        )
        cls.head = SimpleNamespace(weight=cls.weight, quant_method=None)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "head"):
            del cls.head, cls.weight
        torch.cuda.empty_cache()

    @torch.inference_mode()
    def test_compute_lm_head_graph_precision_and_output_buffer(self):
        for fp32, fp32_output in ((False, False), (True, False), (False, True)):
            processor = SimpleNamespace(
                use_fp32_lm_head=fp32,
                use_fp32_lm_head_output=fp32_output,
                rl_on_policy_target=None,
            )
            dtype = torch.float32 if fp32 or fp32_output else torch.bfloat16
            for m in (8, 9, 16, 24, 32):
                with self.subTest(rows=m, flags=(fp32, fp32_output)):
                    x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16)
                    outputs = [
                        torch.empty((m, 129280), device="cuda", dtype=dtype)
                        for _ in range(2)
                    ]
                    graphs = []
                    for enabled, output in zip((False, True), outputs):
                        with envs.SGLANG_OPT_PPU_DSV41_BF16_LM_HEAD.override(enabled):
                            for _ in range(3):
                                self.assertIs(
                                    LogitsProcessor._compute_lm_head(
                                        processor, x, self.head, out=output
                                    ),
                                    output,
                                )
                            torch.cuda.synchronize()
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph):
                                LogitsProcessor._compute_lm_head(
                                    processor, x, self.head, out=output
                                )
                            graphs.append(graph)
                    for iteration in range(8):
                        x.normal_() if iteration else x.zero_()
                        for graph in graphs:
                            graph.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(*outputs, rtol=0, atol=0)
                    del graphs, outputs

    @torch.inference_mode()
    def test_draft_graph_and_explicit_precision_precedence(self):
        spec = SimpleNamespace(speculative_dspark_lm_head_dtype=None)
        with patch.object(dspark, "get_spec", return_value=spec):
            for m in (1, 8, 17, 24, 32, 33):
                x = torch.randn((m, 5120), device="cuda", dtype=torch.bfloat16)
                outputs, graphs = [], []
                for enabled in (False, True):
                    with envs.SGLANG_OPT_PPU_DSV41_BF16_LM_HEAD.override(enabled):
                        for _ in range(3):
                            dspark.project_through_lm_head(x, self.head)
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            output = dspark.project_through_lm_head(x, self.head)
                        graphs.append(graph)
                        outputs.append(output)
                for iteration in range(8):
                    x.normal_() if iteration else x.zero_()
                    for graph in graphs:
                        graph.replay()
                    torch.cuda.synchronize()
                    torch.testing.assert_close(*outputs, rtol=0, atol=0)
                del graphs, outputs
            for mode, symbol in (
                ("fp8", "_fp8_lm_head_matmul"),
                ("mxfp8", "_mxfp8_lm_head_matmul"),
            ):
                spec.speculative_dspark_lm_head_dtype = mode
                sentinel = torch.ones((33, 2), device="cuda")
                with (
                    envs.SGLANG_OPT_PPU_DSV41_BF16_LM_HEAD.override(True),
                    patch.object(dspark, symbol, return_value=sentinel),
                ):
                    self.assertIs(
                        dspark.project_through_lm_head(x, self.head), sentinel
                    )

    @torch.inference_mode()
    def test_unsupported_inputs_preserve_fallback(self):
        x = torch.ones((33, 5120), device="cuda", dtype=torch.bfloat16)
        for value in (x, x[:1], x[:0], x[:8, ::2], x[:8].float()):
            self.assertIsNone(try_ppu_bf16_lm_head(value, self.weight, torch.bfloat16))
        x = x[:8]
        self.assertIsNone(try_ppu_bf16_lm_head(x, self.weight[:128], torch.bfloat16))
        self.assertIsNone(try_ppu_bf16_lm_head(x, self.weight, torch.float16))
        self.assertIsNone(try_ppu_bf16_lm_head(x, self.weight, torch.bfloat16, bias=x))
        wrong = torch.empty((8, 129280), device="cuda", dtype=torch.float32)
        self.assertIsNone(
            try_ppu_bf16_lm_head(x, self.weight, torch.bfloat16, out=wrong)
        )


if __name__ == "__main__":
    unittest.main()

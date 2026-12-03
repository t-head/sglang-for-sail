import unittest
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

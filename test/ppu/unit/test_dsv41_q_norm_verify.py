import unittest

import torch

from sglang.kernels.jit.utils.common import is_sail_runtime
from sglang.kernels.ops.layernorm.rmsnorm_per_token_quant import (
    fused_q_lora_verify_fp8,
    fused_rmsnorm_per_token_quant_fp8,
)


@unittest.skipUnless(is_sail_runtime(), "requires PPU")
class TestVerifyQNorm(unittest.TestCase):
    def test_quantized_outputs_and_graph_writeback(self):
        torch.manual_seed(103)
        buf = torch.randn(32, 1792, device="cuda", dtype=torch.bfloat16)
        x = buf[:, :1280]
        weight = torch.randn_like(x[0])
        for write_y in (False, True):

            def run():
                return fused_q_lora_verify_fp8(x, weight, 1e-6, write_y=write_y)

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                y, q, s = run()
            for _ in range(3):
                buf.normal_()
                buf[0].zero_()
                graph.replay()
                ref, rq, rs = fused_rmsnorm_per_token_quant_fp8(x, weight, 1e-6)
                self.assertTrue(torch.equal(q.view(torch.uint8), rq.view(torch.uint8)))
                self.assertTrue(torch.equal(s, rs))
                if write_y:
                    self.assertTrue(torch.equal(y, ref))
                else:
                    self.assertIsNone(y)


if __name__ == "__main__":
    unittest.main()

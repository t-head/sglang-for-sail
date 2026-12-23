# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSailMxfp4TP(unittest.TestCase):
    def test_split_expert_on_scale_boundaries(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.quantization import mxfp4

        method = object.__new__(mxfp4.Mxfp4MoEMethod)
        method.use_deep_gemm = True
        method.use_mega_moe = method.use_marlin = False
        method.use_deepgemm_mxfp4_w4a16_mma = False
        method.use_deepgemm_mxfp4_w4a16_valu = False
        layer = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        layer.quant_method = method
        layer.quant_config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        layer.moe_tp_size = 8
        layer.use_presharded_weights = layer.use_flashinfer_trtllm_moe = False
        layer.num_local_experts = 1
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        layer.hidden_size = hidden = 128
        for width in (640, 1024):
            with self.subTest(width=width), patch.object(mxfp4, "_is_sail", True):
                layer.__dict__.pop("_sail_mxfp4_padded_tp", None)
                layer.__dict__.pop("use_padded_loading", None)
                layer.intermediate_size_per_partition = width // 8
                method.create_weights(layer, 1, hidden, width // 8, torch.bfloat16)
                self.assertEqual(layer.use_padded_loading, width == 640)
                for name, proj, dim, shape in (
                    ("w13_weight", "w1", 0, (width, hidden // 2)),
                    ("w13_weight", "w3", 0, (width, hidden // 2)),
                    ("w13_weight_scale", "w1", 0, (width, hidden // 32)),
                    ("w13_weight_scale", "w3", 0, (width, hidden // 32)),
                    ("w2_weight", "w2", 1, (hidden, width // 2)),
                    ("w2_weight_scale", "w2", 1, (hidden, width // 32)),
                ):
                    raw = torch.randint(1, 255, shape, dtype=torch.uint8)
                    shards = []
                    for rank in range(8):
                        layer.moe_tp_rank = rank
                        dst = getattr(layer, name).data[0]
                        dst.fill_(255)
                        if proj == "w2":
                            layer._load_w2(dst, dim, proj, raw)
                        else:
                            layer._load_w13(dst, dim, proj, raw)
                            dst = dst.chunk(2, 0)[int(proj == "w3")]
                        shards.append(dst.clone())
                    result = torch.cat(shards, dim)
                    actual, padding = result.split(
                        [shape[dim], result.size(dim) - shape[dim]], dim
                    )
                    self.assertTrue(torch.equal(actual, raw), (name, proj))
                    self.assertEqual(padding.count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main()

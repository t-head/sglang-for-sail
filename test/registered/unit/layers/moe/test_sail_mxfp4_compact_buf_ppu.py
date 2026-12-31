"""PPU numerical parity tests for compact SAIL MXFP4 MoE buffers."""

import unittest

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.moe import deepgemm_moe
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(
    is_sail() and torch.cuda.is_available(),
    "Requires PPU SAIL MXFP4 DeepGEMM kernels",
)
class TestSailMxfp4CompactBufPPU(CustomTestCase):
    def _run_case(self, active_rows: int, *, k: int = 256, n: int = 512):
        from sglang.kernels.ops.quantization.sail_mxfp4 import downcast_to_mxfp4

        torch.manual_seed(0)
        device = torch.device("cuda")
        num_tokens, num_experts, top_k = 4096, 4, 8
        hidden = torch.randn((num_tokens, k), dtype=torch.bfloat16, device=device) * 0.1
        w1_bf16 = torch.randn((num_experts, n, k), dtype=torch.bfloat16, device=device) * 0.1
        w2_bf16 = (
            torch.randn((num_experts, k, n // 2), dtype=torch.bfloat16, device=device)
            * 0.1
        )
        w1, w1_scale = downcast_to_mxfp4(
            w1_bf16.reshape(-1, k), axis=1, enable_fused_moe=True
        )
        w1 = w1.reshape(num_experts, n, -1)
        w1_scale = w1_scale.reshape(num_experts, n, -1)
        w2, w2_scale = downcast_to_mxfp4(
            w2_bf16.reshape(-1, n // 2), axis=1, enable_fused_moe=True
        )
        w2 = w2.reshape(num_experts, k, -1)
        w2_scale = w2_scale.reshape(num_experts, k, -1)

        topk_weights = torch.full(
            (num_tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=device
        )
        topk_ids = torch.full((num_tokens, top_k), -1, dtype=torch.int32, device=device)
        if active_rows > 0:
            topk_ids.view(-1)[:active_rows] = (
                torch.arange(active_rows, dtype=torch.int32, device=device)
                % num_experts
            )

        def _exec(compact_on: bool):
            out = torch.empty_like(hidden)
            with (
                envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True),
                envs.SGLANG_SAIL_MOE_COMPACT_MXFP4_BUF.override(compact_on),
                get_parallel().override(moe_ep_size=8),
            ):
                deepgemm_moe.deep_moe_impl_fused(
                    hidden_states=hidden,
                    w1=w1,
                    w2=w2,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    block_shape=[32, 32],
                    use_mxfp4=True,
                    out_hidden_states=out,
                )
            return out

        out_on = _exec(True)
        out_off = _exec(False)
        torch.testing.assert_close(out_on, out_off, rtol=0.0, atol=0.0)

    def test_compact_matches_noncompact_across_boundaries_and_empty_rank(self):
        for active_rows in (0, 127, 128, 129, 255):
            with self.subTest(active_rows=active_rows):
                self._run_case(active_rows)


if __name__ == "__main__":
    unittest.main()

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.layernorm import mhc as mhc_ops
from sglang.srt.environ import envs
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.runtime_context import get_context, get_platform
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=18, suite="extra-test-1-gpu-ppu")


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = fn()
    return graph, output


class TestPPUSmallMhcStats(CustomTestCase):
    def test_opt_in_graph_replay_matches_split_statistics(self):
        platform = get_platform()
        if not platform.is_sail or platform.device_sm != 89:
            self.skipTest("requires PPU SM89")
        torch.manual_seed(20261203)
        env = envs.SGLANG_EXPERIMENT_PPU_DSV41_MHC_FUSED_STATS_SMALL
        for rows in (24, 32):
            with self.subTest(rows=rows):
                x = torch.randn(rows, 4, 5120, device="cuda", dtype=torch.bfloat16)
                hc = mhc.HcSubLayer(
                    mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False),
                    torch.randn(24, 4 * 5120, device="cuda") * 0.02,
                    torch.randn(3, device="cuda") * 0.1,
                    torch.randn(24, device="cuda"),
                    None,
                )
                with (
                    get_context().override_server_args(model_path="unused"),
                    patch.object(
                        mhc_ops,
                        "hc_mix_stats_sinkhorn",
                        wraps=mhc_ops.hc_mix_stats_sinkhorn,
                    ) as fused,
                ):
                    with env.override(False):
                        baseline, expected = capture(lambda: mhc._mix_stats_impl(hc, x))
                    fused.assert_not_called()
                    with env.override(True):
                        candidate, actual = capture(lambda: mhc._mix_stats_impl(hc, x))
                    self.assertEqual(fused.call_count, 2)
                    for factor in (0, 1, 1e-9, 1):
                        x.copy_(
                            (torch.randn(x.shape, device="cuda") * factor).bfloat16()
                        )
                        baseline.replay()
                        candidate.replay()
                        torch.cuda.synchronize()
                        torch.testing.assert_close(
                            actual, expected, rtol=2e-4, atol=2e-5
                        )


if __name__ == "__main__":
    unittest.main()

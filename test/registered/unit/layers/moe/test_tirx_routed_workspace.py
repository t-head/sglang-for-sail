import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe import mega_moe_tirx as tirx
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestTirxRoutedWorkspace(unittest.TestCase):
    def test_supported_geometry(self):
        args = dict(
            ep=64,
            experts=448,
            topk=6,
            hidden=5120,
            inter=2304,
            cap=4096,
            shared=0,
            mma_type="mxf4xmxf4",
            activation="swiglu",
        )
        self.assertTrue(tirx.TirxRoutedWorkspace.supports(**args))
        for change in (
            dict(experts=128, topk=3),
            dict(ep=32),
            dict(mma_type="fp8xfp8"),
            dict(shared=1),
            dict(cap=4097),
            dict(activation="swiglu_oai"),
        ):
            with self.subTest(change=change):
                self.assertFalse(tirx.TirxRoutedWorkspace.supports(**(args | change)))

    def test_prepare_and_forward(self):
        provider = Mock()
        group = object()
        with patch.object(tirx, "_load_provider", return_value=provider):
            ws = tirx.TirxRoutedWorkspace(group, 4096)
        provider.MegaMoE890PEPWorkspace.create.assert_called_once_with(
            group, 4096, 448, 6, 5120, 2304, enable_expert_balance=False
        )
        prepared = provider.compile_mega_moe_fp4_ep_890p.call_args.kwargs
        self.assertEqual(prepared["geometry"], (5120, 2304, 448, 6, 64))
        self.assertIs(
            ws.buffer, provider.MegaMoE890PEPWorkspace.create.return_value.sym_buf
        )
        experts = SimpleNamespace(mega_l1_weights=object(), mega_l2_weights=object())
        for rows in (0, 32):
            x = torch.empty((rows, 5120), dtype=torch.bfloat16)
            ids = torch.empty((rows, 6), dtype=torch.int64)
            weights = torch.empty_like(ids, dtype=torch.float32)
            stats = torch.zeros(7, dtype=torch.int32)
            y = ws.forward(x, ids, weights, experts, stats, 10.0)
            call = provider.fp4_fp4_mega_moe_ep_890p.call_args
            self.assertIs(call.args[5], y)
            self.assertIs(
                call.args[6], provider.MegaMoE890PEPWorkspace.create.return_value
            )
            self.assertIs(call.kwargs["cumulative_local_expert_recv_stats"], stats)
            self.assertEqual(call.kwargs["activation_clamp"], 10.0)
            self.assertTrue(call.kwargs["push_disp"])
            for name in tirx._SCHEDULE:
                self.assertEqual(call.kwargs[name], prepared[name])
            self.assertEqual(y.shape, x.shape)


if __name__ == "__main__":
    unittest.main()

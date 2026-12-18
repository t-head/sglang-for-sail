"""Check FP8-activation MoE against dequantized Kimi SiTU experts on SAIL."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import get_device_sm, is_sail
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(est_time={"sm89": 20, "sm80": 1}, suite="extra-test-1-gpu-ppu")


def _unpack(packed, scales):
    indices = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=packed.device
    )
    return (
        values[indices & 7]
        * torch.where(indices < 8, 1.0, -1.0)
        * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)
    )


@unittest.skipUnless(is_sail() and get_device_sm() >= 89, "Requires SAIL SM89+")
class TestSailMxfp4Situ(unittest.TestCase):
    def test_fused_situ(self):
        from sglang.srt.hardware_backend.sail.quantization.mxfp4_situ import (
            prepare_situ_w4a8,
            validate_situ_w4a8,
        )
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

        config = MoeRunnerConfig(
            activation="situ",
            gate_up_interleaved=False,
            gemm1_alpha=4.0,
            gemm1_clamp_limit=25.0,
        )
        with envs.SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED.override(True):
            validate_situ_w4a8()
        gen = torch.Generator(device="cuda").manual_seed(545)
        # Kimi-K3 routes in a 3584-wide latent space with 3072 / TP4 columns.
        experts, hidden, intermediate, tokens, topk = 16, 3584, 768, 32, 4
        layer = torch.nn.Module()
        original = {}
        for name, n, k in (
            ("w13_weight", 2 * intermediate, hidden),
            ("w2_weight", hidden, intermediate),
        ):
            packed = torch.randint(
                0,
                256,
                (experts, n, k // 2),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            scale = torch.randint(
                118,
                122,
                (experts, n, k // 32),
                dtype=torch.uint8,
                device="cuda",
                generator=gen,
            )
            original[name] = packed.clone(), scale.clone()
            layer.register_buffer(name, packed)
            layer.register_buffer(name + "_scale", scale)
        prepare_situ_w4a8(layer, config, with_bias=False)
        method = Mxfp4MoEMethod.__new__(Mxfp4MoEMethod)
        method.use_sail_situ_w4a8 = True
        method.moe_runner_config = config
        x = torch.randn(
            tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=gen
        )
        scores, ids = torch.rand(tokens, experts, device="cuda", generator=gen).topk(
            topk
        )
        weights = scores.softmax(-1)
        dispatch = SimpleNamespace(
            hidden_states=x, topk_output=(weights, ids.int(), None)
        )
        actual = method.apply(layer, dispatch).hidden_states
        expected = torch.zeros_like(x, dtype=torch.float32)
        for e in range(experts):
            idx, route = torch.where(ids == e)
            w13, w2 = (_unpack(w[e], s[e]) for w, s in original.values())
            gate, up = (x[idx].float() @ w13.T).chunk(2, -1)
            z = 4 * (gate / 4).tanh() * gate.sigmoid() * 25 * (up / 25).tanh()
            expected[idx] += (z @ w2.T) * weights[idx, route, None]
        relative_error = (actual.float() - expected).norm() / expected.norm()
        self.assertLess(relative_error.item(), 0.07)


if __name__ == "__main__":
    unittest.main()

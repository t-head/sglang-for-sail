"""Check FP8-activation MoE against dequantized Kimi SiTU experts on SAIL."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )
        from sglang.srt.hardware_backend.sail.moe import permute
        from sglang.srt.hardware_backend.sail.moe.dispatcher_quant import (
            build_early_dispatcher_quant_config,
        )
        from sglang.srt.layers.moe.token_dispatcher.deepep import (
            DeepEPLLDispatchOutput,
            DeepEPNormalDispatchOutput,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )

        layer.quant_method = method
        self.assertEqual(
            build_early_dispatcher_quant_config(layer),
            {"dispatcher_output_dtype": "fp8", "is_channel_quant": True},
        )
        dispatch = StandardDispatchOutput(x, None, (weights, ids.int(), None))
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

        # Feed identical tokens through the normal and masked DeepEP layouts.
        # Scatter may release its input buffers, so use private copies.
        a, scales = sglang_per_token_quant_fp8(x)
        counts = torch.bincount(ids.flatten(), minlength=experts)
        normal = DeepEPNormalDispatchOutput(
            a.clone(), scales.clone(), ids, weights, counts.tolist()
        )
        settings = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with (
            patch.object(permute, "get_exec", return_value=settings),
            patch.object(
                permute,
                "get_offloader",
                return_value=SimpleNamespace(forbid_copy_engine_usage=False),
            ),
        ):
            combined = method.apply(layer, normal).hidden_states
            # Split through expert intervals and leave a short last slice.
            with patch(
                "sglang.srt.hardware_backend.sail.quantization.mxfp4_situ."
                "_SITU_NORMAL_MAX_ROWS",
                48,
            ):
                split = DeepEPNormalDispatchOutput(
                    a.clone(), scales.clone(), ids, weights, counts.tolist()
                )
                tiled = method.apply(layer, split).hidden_states
                torch.testing.assert_close(tiled, combined, atol=0, rtol=0)
        self.assertLess(
            ((combined.float() - expected).norm() / expected.norm()).item(), 0.07
        )

        capacity = 128
        slab = a.new_zeros((experts, capacity, hidden))
        slab_scale = scales.new_zeros((experts, capacity, 1))
        for e in range(experts):
            idx = torch.where(ids == e)[0]
            slab[e, : len(idx)].copy_(a.view(torch.uint8)[idx].view(a.dtype))
            slab_scale[e, : len(idx)].copy_(scales[idx].reshape(-1, 1))
        ll = DeepEPLLDispatchOutput(
            slab, slab_scale, ids, weights, counts.int(), tokens * topk // experts
        )
        masked = method.apply(layer, ll).hidden_states
        # Bound the workspace to six experts and exercise a shorter final tile.
        with patch(
            "sglang.srt.hardware_backend.sail.quantization.mxfp4_situ."
            "_SITU_MASKED_WORKSPACE_BYTES",
            6 * capacity * 2 * intermediate * 2,
        ):
            tiled_ll = method.apply(layer, ll).hidden_states
        combined = torch.zeros_like(expected)
        for e in range(experts):
            idx, route = torch.where(ids == e)
            torch.testing.assert_close(
                tiled_ll[e, : len(idx)], masked[e, : len(idx)], atol=0, rtol=0
            )
            combined[idx] += masked[e, : len(idx)].float() * weights[idx, route, None]
        self.assertLess(((combined - expected).norm() / expected.norm()).item(), 0.07)


if __name__ == "__main__":
    unittest.main()

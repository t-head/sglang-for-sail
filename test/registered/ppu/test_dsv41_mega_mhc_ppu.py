"""PPU numerical and CUDA Graph acceptance tests for shifted MegaMHC.

Run on PPU SM80+ with a compatible DeepGEMM mega_mhc backend installed.
The FP32 reference follows DeepGEMM's third-party/tilelang_ops/ref_mhc.py.
"""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-unit-test-1-gpu-ppu")


class TestMegaMHCPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() < 80:
            raise unittest.SkipTest("SAIL SM80+ is required")
        from sglang.kernels.ops.layernorm.mhc_mega import can_use_mega_mhc_prefill
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cls.batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        with envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            if not can_use_mega_mhc_prefill(cls.batch):
                raise unittest.SkipTest("compatible JIT DeepGEMM MegaMHC is required")
        cls.torch = torch
        cls.mhc = mhc
        cls.envs = envs

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_context

        context = get_context().override_server_args(model_path="dummy")
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)

    def boundary(
        self,
        x,
        residual,
        pre,
        post,
        comb,
        fn,
        scale,
        base,
        weight,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
    ):
        mhc = self.mhc
        cfg = mhc.HcConfig(4, sinkhorn_iters, hc_eps, rms_eps, x.shape[1], True, False)
        norm = SimpleNamespace(
            weight=weight,
            variance_epsilon=norm_eps,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        hc = mhc.HcSubLayer(cfg, fn, scale, base, norm)
        next_boundary = mhc.make_boundary(
            norm, accepts_mxfp8=False, hc=hc, extend=mhc.is_local_extend(self.batch)
        )
        with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            state = mhc._post_fusion(
                hc, x, residual, (pre, post, comb), next_boundary, self.batch
            )
        self.assertIs(state.pre, pre)
        self.assertIsInstance(state.input, mhc.HcNormed, "valid inputs must fuse")
        self.assertIsNotNone(state.stats, "the next sublayer must receive its stats")
        return state

    def make_inputs(self, rows):
        torch = self.torch
        torch.manual_seed(42808)
        hidden = 5120
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        return [
            rand((rows, hidden)).bfloat16(),
            rand((rows, 4, hidden)).bfloat16(),
            rand((rows, 4)).sigmoid(),
            rand((rows, 4)).sigmoid() * 2,
            rand((rows, 4, 4)).softmax(-1),
            rand((24, 4 * hidden)) * 0.02,
            rand((3,)) * 0.1,
            rand((24,)),
            rand((hidden,)).bfloat16(),
        ]

    def reference(self, args, *, rms_eps=1e-6, sinkhorn_iters=10):
        torch = self.torch
        x, residual, pre, post, comb, fn, scale, base, weight = args
        updated = (
            x.float().unsqueeze(1) * post.unsqueeze(-1)
            + torch.einsum("tij,tih->tjh", comb, residual.float())
        ).bfloat16()
        collapsed = (updated.float() * pre.unsqueeze(-1)).sum(1).bfloat16()
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            mixes = updated.flatten(1).float() @ fn.T
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
        mixes *= torch.rsqrt(updated.float().square().mean((1, 2)) + rms_eps)[:, None]
        scales = torch.cat(
            [scale[0].expand(4), scale[1].expand(4), scale[2].expand(16)]
        )
        mixes = mixes * scales + base
        next_pre = mixes[:, :4].sigmoid() + 1e-6
        next_post = mixes[:, 4:8].sigmoid() * 2
        next_comb = mixes[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1e-6
        next_comb /= next_comb.sum(-2, keepdim=True) + 1e-6
        for _ in range(sinkhorn_iters - 1):
            next_comb /= next_comb.sum(-1, keepdim=True) + 1e-6
            next_comb /= next_comb.sum(-2, keepdim=True) + 1e-6
        normalized = (
            collapsed.float()
            * torch.rsqrt(collapsed.float().square().mean(1) + rms_eps)[:, None]
            * weight.float()
        ).bfloat16()
        return updated, normalized, next_pre, next_post, next_comb

    def flatten_result(self, state):
        self.assertIsInstance(state, self.mhc.HcState)
        return (state.residual, state.input.rows, *state.stats)

    def assert_numerics(self, actual, expected):
        torch = self.torch
        for name, got, want in zip(
            ("residual", "normalized", "pre", "post", "comb"), actual, expected
        ):
            with self.subTest(output=name):
                self.assertEqual(got.shape, want.shape)
                self.assertEqual(got.dtype, want.dtype)
                self.assertTrue(torch.isfinite(got).all().item())
                # DeepGEMM's symmetric relative squared error / PyTorch threshold.
                got, want = got.double(), want.double()
                diff = (
                    (got - want).square().sum()
                    / (got.square() + want.square()).sum().clamp_min(1e-30)
                ).item()
                self.assertLess(diff, 5e-5)

    def test_decode_and_verify_numerics(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
            for mode, rows in (
                (ForwardMode.DECODE, 1),
                (ForwardMode.DECODE, 65),
                (ForwardMode.TARGET_VERIFY, 32),
                (ForwardMode.TARGET_VERIFY, 256),
            ):
                with self.subTest(mode=mode, rows=rows):
                    self.batch = SimpleNamespace(forward_mode=mode)
                    args = self.make_inputs(rows)
                    state = self.boundary(*args, 1e-20, 1e-6, 1e-20, 20)
                    expected = self.reference(args, rms_eps=1e-20, sinkhorn_iters=20)
                    self.assert_numerics(self.flatten_result(state), expected)

    def test_two_shifted_boundaries(self):
        with self.torch.no_grad():
            for rows in (1, 65, 2496, 4096):
                with self.subTest(rows=rows):
                    args = self.make_inputs(rows)
                    original = args[1].clone()
                    actual = self.flatten_result(
                        self.boundary(*args, 1e-6, 1e-6, 1e-6, 10)
                    )
                    self.assert_numerics(actual, self.reference(args))
                    self.assertTrue(self.torch.equal(original, args[1]))
                    second = self.make_inputs(rows)
                    second[1], second[2], second[3], second[4] = (
                        actual[0],
                        actual[2],
                        actual[3],
                        actual[4],
                    )
                    self.assert_numerics(
                        self.flatten_result(
                            self.boundary(*second, 1e-6, 1e-6, 1e-6, 10)
                        ),
                        self.reference(second),
                    )

    def test_capture_stream_warmup_and_replay_with_changed_input(self):
        torch = self.torch
        args = self.make_inputs(65)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # DeepGEMM initializes its barriers on this same stream before capture.
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self.boundary(*args, 1e-6, 1e-6, 1e-6, 10)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            result = self.boundary(*args, 1e-6, 1e-6, 1e-6, 10)
        for factor in (1.0, 0.5, -0.75):
            args[0].copy_(args[0] * factor)
            graph.replay()
            torch.cuda.synchronize()
            self.assert_numerics(self.flatten_result(result), self.reference(args))

    def test_sm89_replays_independent_and_precomputed_stats(self):
        from sglang.kernels.ops.layernorm.mhc import split_bf16_hc_weight
        from sglang.srt.hardware_backend.sail.attention import (  # noqa: F401
            ppu_mhc_prenorm_hooks,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.models import deepseek_v4_boundary as boundary
        from sglang.srt.plugins.hook_registry import HookRegistry

        mhc, torch = self.mhc, self.torch
        if not mhc.supports_sail_decode_stats():
            self.skipTest("SAIL SM89 is required")
        HookRegistry.apply_hooks()
        args = self.make_inputs(32)
        x, residual, pre, post, comb, fn, scale, base, weight = args
        norm = SimpleNamespace(
            weight=weight,
            variance_epsilon=1e-6,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, False)
        hc = mhc.HcSubLayer(cfg, fn, scale, base, norm, None, split_bf16_hc_weight(fn))
        stats_stream = torch.cuda.Stream()
        layer = SimpleNamespace(
            boundary_pre_from_prev=True,
            hc_cfg=cfg,
            attn_hc=hc,
            hc_stats_stream=stats_stream,
            self_attn=SimpleNamespace(
                use_mega_attention=True,
                accepts_mxfp8_swizzled_input=lambda: False,
                attn_tp_size=1,
            ),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        read = boundary.HcRead(layer, True).bind(batch, None)
        update = boundary.HcUpdate(layer, True)

        def forward(overlap):
            layer.hc_stats_stream = stats_stream if overlap else None
            outputs = []
            for stats in (None, (pre, post, comb)):
                rows, carry = read.read(
                    mhc.HcState(residual, pre, mhc.HcNormed(x), stats), norm
                )
                self.assertIs(
                    carry.stats_stream,
                    stats_stream if overlap and stats is None else None,
                )
                mhc.run_deferred_attn_stats_fork()
                outputs.append(update.post(rows, carry).residual)
            return outputs

        capture_stream = torch.cuda.Stream()
        capture_stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(capture_stream):
            forward(True)
        torch.cuda.current_stream().wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=capture_stream):
            actual = forward(True)
        for factor in (0.5, -0.75, 1.25):
            residual.mul_(factor)
            graph.replay()
            expected = forward(False)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

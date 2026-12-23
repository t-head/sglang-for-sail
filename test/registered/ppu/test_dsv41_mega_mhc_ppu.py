"""PPU numerical and CUDA Graph acceptance tests for shifted MegaMHC.

Run on PPU SM80+ with a compatible DeepGEMM mega_mhc backend installed.
The FP32 reference follows DeepGEMM's third-party/tilelang_ops/ref_mhc.py.
"""

import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=120, suite="extra-test-1-gpu-ppu")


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

    def require_mega_mhc_direct_write(self):
        from sglang.kernels.ops.layernorm.mhc_mega import mega_mhc_capabilities

        if not all(mega_mhc_capabilities()):
            self.skipTest("MegaMHC token-FP8 and MXFP4 outputs are required")

    def require_shared_expert(self):
        from sglang.kernels.ops.layernorm.mhc_mega import (
            mega_mhc_supports_shared_expert,
        )

        if not mega_mhc_supports_shared_expert():
            self.skipTest("MegaMHC shared_expert fusion requires a #313+ wheel")

    def make_shared(self, rows):
        torch = self.torch
        torch.manual_seed(917)
        return torch.randn((rows, 5120), device="cuda", dtype=torch.bfloat16)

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
        shared=None,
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
                hc, x, residual, (pre, post, comb), next_boundary, self.batch, shared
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

    def reference(
        self, args, *, rms_eps=1e-6, sinkhorn_iters=10, shared=None, round_shared=True
    ):
        torch = self.torch
        x, residual, pre, post, comb, fn, scale, base, weight = args
        if shared is not None:
            # The shared expert folds into the routed rows in BF16 before the
            # residual update, exactly as the kernel's shared_expert epilogue does.
            # round_shared=False keeps the add in FP32 (no intermediate rounding)
            # so a rounding-sensitive case can tell the two hypotheses apart.
            x = x + shared if round_shared else x.float() + shared.float()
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

    def test_shared_add_and_routed_mxfp4_replay(self):
        import tempfile

        import deep_gemm
        import torch.distributed as dist

        from sglang.kernels.ops.layernorm import mhc_mega

        torch = self.torch
        if not mhc_mega.mega_mhc_supports_shared_expert():
            self.skipTest("full-M shared add required")
        if not getattr(deep_gemm._C, "mega_moe_supports_prequant_fp4", False):
            self.skipTest("MXFP4 pre-dispatch required")
        if dist.is_initialized():
            self.skipTest("requires an isolated single-rank process")
        with tempfile.TemporaryDirectory() as tmp:
            dist.init_process_group(
                backend="nccl",
                init_method=f"file://{tmp}/store",
                rank=0,
                world_size=1,
                device_id=torch.device("cuda", torch.cuda.current_device()),
            )
            try:
                with (
                    torch.inference_mode(),
                    self.envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True),
                    self.envs.SGLANG_SAIL_OPT_DSV41_MEGA_MHC_SHARED_ADD.override(True),
                    self.envs.SGLANG_OPT_DSV41_MEGA_MHC_ROUTED_MXFP4.override(True),
                ):
                    for rows in (64, 192, 256):
                        with self.subTest(rows=rows):
                            self._check_routed_graph(
                                rows, mhc_mega, deep_gemm, dist.group.WORLD
                            )
            finally:
                dist.destroy_process_group()

    def _check_routed_graph(self, rows, adapter, dg, group):
        torch = self.torch
        args = self.make_inputs(rows)
        x = args[0]
        shared = torch.randn_like(x)
        self.assertTrue(adapter.can_fuse_mega_mhc_shared_expert(x, shared, 20))
        ids = torch.arange(6, device="cuda").expand(rows, -1).contiguous()
        weights = torch.rand((rows, 6), device="cuda")
        sf = torch.empty((rows, 160), device="cuda", dtype=torch.uint8)
        buffers = []

        def launch(fused):
            buf = buffers[int(fused)]
            kwargs = (
                dict(shared_expert=shared, y_fp4=buf.x[:rows], y_fp4_sf=sf)
                if fused
                else {}
            )
            out = adapter.try_mhc_mega_boundary(
                x if fused else x + shared, *args[1:], 1e-6, 1e-6, 1e-6, 20, **kwargs
            )
            self.assertIsNotNone(out)
            dg.mega_moe_pre_dispatch(
                out[1],
                ids,
                weights,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                num_tokens=rows,
                group_size=32,
                mma_type="fp4xfp4",
                **({"prequant_x_sf": sf} if fused else {}),
            )
            scales = buf.x_sf[0, 0].reshape(-1).view(torch.uint8)[: rows * 160]
            return (
                *out[:2],
                *out[2],
                buf.x[:rows],
                scales,
                buf.topk_idx[:rows],
                buf.topk_weights[:rows],
            )

        try:
            for _ in range(2):
                buffers.append(
                    dg.SymmBuffer(
                        group,
                        8,
                        256,
                        6,
                        5120,
                        256,
                        activation="swiglu",
                        mma_type="fp4xfp4",
                    )
                )
                buffers[-1].buffer.zero_()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for fused in (False, True):
                    launch(fused)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    reference, candidate = launch(False), launch(True)
            torch.cuda.current_stream().wait_stream(stream)
            previous = None
            for _ in range(2):
                x.normal_()
                shared.normal_()
                weights.uniform_()
                graph.replay()
                torch.cuda.synchronize()
                for expected, actual in zip(reference, candidate):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                if previous is not None:
                    self.assertFalse(torch.equal(previous, candidate[5]))
                previous = candidate[5].clone()
        finally:
            torch.cuda.synchronize()
            for buf in buffers:
                buf.destroy()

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

    def direct_write(self, args, rows, capacity=None):
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        capacity = capacity or max(rows, 128)
        y_fp8 = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        y_sf = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
        x_buf = torch.zeros((capacity, 2560), device="cuda", dtype=torch.uint8)
        sf_buf = torch.zeros((2, 1, capacity, 80), device="cuda", dtype=torch.uint16)
        out = try_mhc_mega_boundary(
            *args,
            1e-6,
            1e-6,
            1e-20,
            20,
            y_fp8=y_fp8,
            y_token_sf=y_sf,
            y_fp4=x_buf[:rows],
            y_fp4_sf=sf_buf[0, 0, :rows],
        )
        self.assertIsNotNone(out, "both direct-write outputs must be accepted")
        return out, y_fp8, y_sf, x_buf, sf_buf

    def mxfp4_dequant(self, packed, scales):
        torch = self.torch
        codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6], device=packed.device, dtype=torch.float32
        )
        values = lut[codes & 7] * torch.where(codes < 8, 1.0, -1.0)
        raw = scales.view(torch.uint8).reshape(packed.shape[0], -1)
        return values * torch.exp2(raw.float() - 127.0).repeat_interleave(32, dim=-1)

    @staticmethod
    def rel_l2(actual, expected):
        return (
            (actual.float() - expected.float()).norm() / expected.float().norm()
        ).item()

    def test_token_fp8_and_mxfp4_direct_write_numerics(self):
        self.require_mega_mhc_direct_write()
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        torch = self.torch
        for rows in (65, 257):
            with self.subTest(rows=rows):
                args = self.make_inputs(rows)
                out, y_fp8, y_sf, x_buf, sf_buf = self.direct_write(args, rows)
                _, normalized, _ = out

                ref_q, ref_s = sglang_per_token_quant_fp8(normalized)
                self.assertLess(
                    (
                        (y_sf.flatten() - ref_s.flatten()).abs()
                        / ref_s.flatten().clamp_min(1e-12)
                    )
                    .max()
                    .item(),
                    1e-6,
                )
                dequant = y_fp8.float() * y_sf
                ref_dequant = ref_q.float() * ref_s
                self.assertLess(self.rel_l2(dequant, ref_dequant), 1e-2)
                self.assertLess(self.rel_l2(dequant, normalized), 5e-2)

                weight = torch.randn((5120, 256), device="cuda", dtype=torch.float32)
                ref_proj = normalized.float() @ weight
                self.assertLess(self.rel_l2(dequant @ weight, ref_proj), 5e-2)

                packed = x_buf[:rows]
                scales = sf_buf[0, 0, :rows]
                self.assertEqual(packed.shape, (rows, 2560))
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertEqual(scales.shape, (rows, 80))
                self.assertEqual(scales.dtype, torch.uint16)
                self.assertGreater(int((scales != 0).sum()), 0)
                self.assertLess(
                    self.rel_l2(self.mxfp4_dequant(packed, scales), normalized), 0.2
                )
                self.assertEqual(int((x_buf[rows:] != 0).sum()), 0)
                self.assertEqual(int((sf_buf[0, 0, rows:] != 0).sum()), 0)

    def test_skip_pre_dispatch_inputs_match_pre_dispatch(self):
        self.require_mega_mhc_direct_write()
        import os
        import random

        import torch.distributed as dist

        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        if not dist.is_available():
            self.skipTest("torch.distributed is required")
        owns_group = not dist.is_initialized()
        if not owns_group and dist.get_world_size() != 1:
            self.skipTest("a single-rank process group is required")
        if owns_group:
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", str(random.randint(20000, 40000)))
            dist.init_process_group("nccl", rank=0, world_size=1)
        try:
            import deep_gemm

            rows = 65
            args = self.make_inputs(rows)
            buf = deep_gemm.get_symm_buffer_for_mega_moe(
                dist.group.WORLD,
                8,
                128,
                8,
                5120,
                2304,
                mma_type="fp4xfp4",
            )
            out = try_mhc_mega_boundary(
                *args,
                1e-6,
                1e-6,
                1e-20,
                20,
                y_fp8=torch.empty(
                    (rows, 5120), device="cuda", dtype=torch.float8_e4m3fn
                ),
                y_token_sf=torch.empty((rows, 1), device="cuda", dtype=torch.float32),
                y_fp4=buf.x[:rows],
                y_fp4_sf=buf.x_sf[0, 0, :rows],
            )
            self.assertIsNotNone(out)
            direct_x = buf.x[:rows].clone()
            direct_sf = buf.x_sf[0, 0, :rows].clone()
            normalized = out[1]
            buf.x.zero_()
            buf.x_sf.zero_()
            order = torch.argsort(torch.rand((rows, 8), device="cuda"), dim=-1).to(
                torch.int32
            )
            topk_w = torch.rand((rows, 8), device="cuda")
            topk_w /= topk_w.sum(-1, keepdim=True)
            deep_gemm.mega_moe_pre_dispatch(
                normalized.contiguous(),
                order,
                topk_w,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                num_tokens=rows,
                group_size=32,
                mma_type="fp4xfp4",
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(buf.x[:rows], direct_x))
            self.assertTrue(torch.equal(buf.x_sf[0, 0, :rows], direct_sf))

            # The routed kernel consumes the same bytes on both paths, so its
            # output must agree with the normal pre-dispatch path.
            torch.manual_seed(7)
            w13 = torch.randint(
                0, 256, (8, 2 * 2304, 2560), device="cuda", dtype=torch.uint8
            )
            s13 = torch.randint(
                124, 131, (8, 2 * 2304, 160), device="cuda", dtype=torch.uint8
            )
            w2_w = torch.randint(
                0, 256, (8, 5120, 1152), device="cuda", dtype=torch.uint8
            )
            s2_s = torch.randint(
                124, 131, (8, 5120, 72), device="cuda", dtype=torch.uint8
            )
            l1, l2 = deep_gemm.transform_weights_for_mega_moe(
                (w13, s13), (w2_w, s2_s), activation="swiglu"
            )
            topk_idx = buf.topk_idx.clone()
            topk_w = buf.topk_weights.clone()
            y_normal = torch.empty((rows, 5120), device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp4_fp4_mega_moe(
                y_normal, l1, l2, buf, recipe=(1, 1, 32), activation="swiglu"
            )
            buf.x[:rows].copy_(direct_x)
            buf.x_sf[0, 0, :rows].copy_(direct_sf)
            buf.topk_idx.copy_(topk_idx)
            buf.topk_weights.copy_(topk_w)
            y_direct = torch.empty((rows, 5120), device="cuda", dtype=torch.bfloat16)
            deep_gemm.fp4_fp4_mega_moe(
                y_direct, l1, l2, buf, recipe=(1, 1, 32), activation="swiglu"
            )
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(y_direct).all())
            self.assertLess(self.rel_l2(y_direct, y_normal), 1e-6)
        finally:
            if owns_group:
                dist.destroy_process_group()

    def test_graph_replay_with_changed_inputs_writes_fp8_and_fp4(self):
        self.require_mega_mhc_direct_write()
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        rows = 65
        args = self.make_inputs(rows)
        static_args = [arg.clone() for arg in args]
        y_fp8 = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        y_sf = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
        x_buf = torch.zeros((128, 2560), device="cuda", dtype=torch.uint8)
        sf_buf = torch.zeros((2, 1, 128, 80), device="cuda", dtype=torch.uint16)

        def run():
            return try_mhc_mega_boundary(
                *static_args,
                1e-6,
                1e-6,
                1e-20,
                20,
                y_fp8=y_fp8,
                y_token_sf=y_sf,
                y_fp4=x_buf[:rows],
                y_fp4_sf=sf_buf[0, 0, :rows],
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            run()
        first = (
            y_fp8.clone(),
            y_sf.clone(),
            x_buf[:rows].clone(),
            sf_buf[0, 0, :rows].clone(),
        )

        new_args = [torch.randn_like(args[0]), torch.randn_like(args[1])] + args[2:]
        static_args[0].copy_(new_args[0])
        static_args[1].copy_(new_args[1])
        graph.replay()
        torch.cuda.synchronize()

        eager_y_fp8 = torch.empty_like(y_fp8)
        eager_sf = torch.empty_like(y_sf)
        eager_buf = torch.zeros_like(x_buf)
        eager_sf_buf = torch.zeros_like(sf_buf)
        self.assertIsNotNone(
            try_mhc_mega_boundary(
                *new_args,
                1e-6,
                1e-6,
                1e-20,
                20,
                y_fp8=eager_y_fp8,
                y_token_sf=eager_sf,
                y_fp4=eager_buf[:rows],
                y_fp4_sf=eager_sf_buf[0, 0, :rows],
            )
        )
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(first[0], y_fp8))
        self.assertTrue(torch.equal(y_fp8, eager_y_fp8))
        self.assertTrue(torch.equal(y_sf, eager_sf))
        self.assertTrue(torch.equal(x_buf[:rows], eager_buf[:rows]))
        self.assertTrue(torch.equal(sf_buf[0, 0, :rows], eager_sf_buf[0, 0, :rows]))

    def test_shared_expert_boundary_numerics(self):
        self.require_shared_expert()
        from sglang.srt.model_executor.forward_mode import ForwardMode

        with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
            for mode, rows in (
                (ForwardMode.DECODE, 1),
                (ForwardMode.DECODE, 65),
                (ForwardMode.TARGET_VERIFY, 32),
                (ForwardMode.EXTEND, 257),
                (ForwardMode.EXTEND, 2496),
            ):
                with self.subTest(mode=mode, rows=rows):
                    self.batch = SimpleNamespace(forward_mode=mode)
                    args = self.make_inputs(rows)
                    shared = self.make_shared(rows)
                    original_x = args[0].clone()
                    state = self.boundary(*args, 1e-6, 1e-6, 1e-6, 20, shared=shared)
                    expected = self.reference(
                        args, rms_eps=1e-6, sinkhorn_iters=20, shared=shared
                    )
                    self.assert_numerics(self.flatten_result(state), expected)
                    # The fused epilogue reads x and shared without mutating either.
                    self.assertTrue(self.torch.equal(original_x, args[0]))

    def test_shared_expert_graph_replay(self):
        self.require_shared_expert()
        torch = self.torch
        rows = 65
        args = self.make_inputs(rows)
        shared = self.make_shared(rows)
        static_args = [arg.clone() for arg in args]
        static_shared = shared.clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                self.boundary(*static_args, 1e-6, 1e-6, 1e-6, 20, shared=static_shared)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            result = self.boundary(
                *static_args, 1e-6, 1e-6, 1e-6, 20, shared=static_shared
            )
        for factor in (1.0, 0.5, -0.75):
            static_args[0].copy_(args[0] * factor)
            static_shared.copy_(shared * factor)
            graph.replay()
            torch.cuda.synchronize()
            expected = self.reference(
                static_args, rms_eps=1e-6, sinkhorn_iters=20, shared=static_shared
            )
            self.assert_numerics(self.flatten_result(result), expected)

    def test_shared_expert_try_boundary_contract(self):
        self.require_shared_expert()
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        rows = 65
        args = self.make_inputs(rows)
        shared = self.make_shared(rows)

        def call(sh, iters=20):
            return try_mhc_mega_boundary(
                *args, 1e-6, 1e-6, 1e-6, iters, shared_expert=sh
            )

        self.assertIsNotNone(call(shared), "a valid shared expert must fuse")
        # iters != 20 fails the shared contract even though the boundary is valid.
        self.assertIsNone(call(shared, iters=10))
        self.assertIsNone(
            call(torch.randn((rows, 5121), device="cuda", dtype=torch.bfloat16))
        )
        self.assertIsNone(call(shared.float()))
        noncontig = torch.randn((rows, 5120 * 2), device="cuda", dtype=torch.bfloat16)[
            :, ::2
        ]
        self.assertFalse(noncontig.is_contiguous())
        self.assertIsNone(call(noncontig))

    def test_shared_contract_failure_still_hits_mega_boundary(self):
        # iters=10 fails the shared-fusion contract on every wheel, so the add
        # falls back to a non-inplace BF16 add while the MegaMHC boundary still
        # hits (the seam is not demoted to the plain mHC post). Passes on old wheels.
        torch = self.torch
        for rows in (1, 65, 2496):
            with self.subTest(rows=rows):
                args = self.make_inputs(rows)
                shared = self.make_shared(rows)
                expected = self.reference(
                    args, rms_eps=1e-6, sinkhorn_iters=10, shared=shared
                )
                x_before = args[0].clone()
                state = self.boundary(*args, 1e-6, 1e-6, 1e-6, 10, shared=shared)
                self.assert_numerics(self.flatten_result(state), expected)
                # The fallback add is non-inplace: the producer's routed rows stay
                # pristine so a consume=False re-read cannot double-add.
                torch.testing.assert_close(args[0], x_before, atol=0, rtol=0)

    def test_closed_seam_adds_shared_exactly_once(self):
        # next=None closes the seam: no MegaMHC boundary takes the add, so the
        # explicit BF16 fallback owns it exactly once before the plain mHC post.
        torch = self.torch
        mhc = self.mhc
        rows = 65
        args = self.make_inputs(rows)
        shared = self.make_shared(rows)
        x, residual, pre, post, comb, fn, scale, base, weight = args
        x_before = x.clone()
        cfg = mhc.HcConfig(4, 20, 1e-6, 1e-6, 5120, True, False)
        norm = SimpleNamespace(
            weight=weight,
            variance_epsilon=1e-6,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        hc = mhc.HcSubLayer(cfg, fn, scale, base, norm)
        with self.envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(True):
            state = mhc._post_fusion(
                hc, x, residual, (pre, post, comb), None, self.batch, shared
            )
        # Non-inplace: the routed rows are never mutated, so a later re-read adds
        # shared only once rather than into an already-polluted tensor.
        torch.testing.assert_close(x, x_before, atol=0, rtol=0)
        self.assertIsInstance(state, mhc.HcState)
        self.assertIs(state.pre, pre)
        expected_updated = (
            (x_before + shared).float().unsqueeze(1) * post.unsqueeze(-1)
            + torch.einsum("tij,tih->tjh", comb, residual.float())
        ).bfloat16()
        # A double add would shift the residual by a whole extra shared term.
        self.assertLess(self.rel_l2(state.residual, expected_updated), 1e-3)

    def test_shared_expert_token_fp8_joint_output(self):
        # Medium #3: shared_expert and the per-token FP8 pair are independent
        # epilogues; the same fused call must add shared once and quantize the
        # resulting BF16 rows, matching an explicit x+shared reference.
        self.require_shared_expert()
        self.require_mega_mhc_direct_write()
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        torch = self.torch
        for rows in (65, 257):
            with self.subTest(rows=rows):
                args = self.make_inputs(rows)
                shared = self.make_shared(rows)
                original_x = args[0].clone()
                y_fp8 = torch.empty(
                    (rows, 5120), device="cuda", dtype=torch.float8_e4m3fn
                )
                y_sf = torch.empty((rows, 1), device="cuda", dtype=torch.float32)
                out = try_mhc_mega_boundary(
                    *args,
                    1e-6,
                    1e-6,
                    1e-6,
                    20,
                    y_fp8=y_fp8,
                    y_token_sf=y_sf,
                    shared_expert=shared,
                )
                self.assertIsNotNone(out, "shared + token-FP8 joint output must fuse")
                updated, normalized, stats = out
                expected = self.reference(
                    args, rms_eps=1e-6, sinkhorn_iters=20, shared=shared
                )
                self.assert_numerics((updated, normalized, *stats), expected)
                # The FP8 pair is the per-token quantization of those same rows.
                ref_q, ref_s = sglang_per_token_quant_fp8(normalized)
                self.assertLess(
                    (
                        (y_sf.flatten() - ref_s.flatten()).abs()
                        / ref_s.flatten().clamp_min(1e-12)
                    )
                    .max()
                    .item(),
                    1e-6,
                )
                dequant = y_fp8.float() * y_sf
                self.assertLess(self.rel_l2(dequant, ref_q.float() * ref_s), 1e-2)
                self.assertLess(self.rel_l2(dequant, normalized), 5e-2)
                # The epilogue reads x and shared without mutating either.
                self.assertTrue(torch.equal(original_x, args[0]))

    def test_shared_expert_token_fp8_graph_replay(self):
        # Medium #3: capture the joint shared + token-FP8 output, then modify only
        # some shared rows and replay; the recomputed FP8 pair must match an eager
        # call on the same modified shared bit-for-bit.
        self.require_shared_expert()
        self.require_mega_mhc_direct_write()
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        rows = 65
        args = self.make_inputs(rows)
        shared = self.make_shared(rows)
        static_args = [arg.clone() for arg in args]
        static_shared = shared.clone()
        y_fp8 = torch.empty((rows, 5120), device="cuda", dtype=torch.float8_e4m3fn)
        y_sf = torch.empty((rows, 1), device="cuda", dtype=torch.float32)

        def run():
            return try_mhc_mega_boundary(
                *static_args,
                1e-6,
                1e-6,
                1e-6,
                20,
                y_fp8=y_fp8,
                y_token_sf=y_sf,
                shared_expert=static_shared,
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
            run()
        first_fp8 = y_fp8.clone()
        # Perturb only the even shared rows; replay must recompute the joint add.
        static_shared[::2].copy_(shared[::2] * -0.75)
        graph.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(first_fp8, y_fp8))
        eager_fp8 = torch.empty_like(y_fp8)
        eager_sf = torch.empty_like(y_sf)
        self.assertIsNotNone(
            try_mhc_mega_boundary(
                *static_args,
                1e-6,
                1e-6,
                1e-6,
                20,
                y_fp8=eager_fp8,
                y_token_sf=eager_sf,
                shared_expert=static_shared,
            )
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(y_fp8, eager_fp8))
        self.assertTrue(torch.equal(y_sf, eager_sf))

    def test_shared_expert_bf16_intermediate_rounding(self):
        # Medium #3: a rounding-sensitive probe. At a BF16 base of 256 the ULP is
        # 2, so x +/- 1 lands on a tie that rounds back to 256: BF16 intermediate
        # rounding yields a uniform 256 while an FP32 accumulate keeps the +/-1
        # spread. The fused kernel must match the BF16-rounding reference and be
        # clearly distinguishable from the no-rounding FP32 reference.
        self.require_shared_expert()
        from sglang.kernels.ops.layernorm.mhc_mega import try_mhc_mega_boundary

        torch = self.torch
        rows = 65
        args = self.make_inputs(rows)
        args[0] = torch.full((rows, 5120), 256.0, device="cuda", dtype=torch.bfloat16)
        shared = torch.where(
            torch.rand((rows, 5120), device="cuda") > 0.5, 1.0, -1.0
        ).bfloat16()
        out = try_mhc_mega_boundary(*args, 1e-6, 1e-6, 1e-6, 20, shared_expert=shared)
        self.assertIsNotNone(out, "the rounding-sensitive shared contract must fuse")
        normalized = out[1]
        bf16_ref = self.reference(args, rms_eps=1e-6, sinkhorn_iters=20, shared=shared)[
            1
        ]
        fp32_ref = self.reference(
            args, rms_eps=1e-6, sinkhorn_iters=20, shared=shared, round_shared=False
        )[1]
        # The two hypotheses must themselves be distinguishable on these inputs.
        self.assertGreater(self.rel_l2(bf16_ref, fp32_ref), 5e-4)
        err_bf16 = self.rel_l2(normalized, bf16_ref)
        err_fp32 = self.rel_l2(normalized, fp32_ref)
        # The kernel rounds x+shared to BF16 before the residual update.
        self.assertLess(err_bf16, err_fp32)
        self.assertLess(err_bf16, 1e-3)


if __name__ == "__main__":
    unittest.main()

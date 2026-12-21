"""PPU numerical and dispatch acceptance tests for the SAIL Engram gate kernels.

The fused gate and fused post+shared+gate kernels run on SAIL SM89+; other
platforms keep the Triton gate and the separate mHC post. This covers both
kernels against their reference paths, including shared-expert output, image
token masks, empty batches, unaligned views, singleton-stride contiguous views,
strided fallback operands, FP32 weights, growing shapes with dynamic shared
memory opt-in, the post-gate feature switch, and a declined-fusion fallback
without a published server context.
"""

import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=90, suite="extra-test-1-gpu-ppu")


class TestEngramGatePPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest("torch is not installed")
        if not torch.cuda.is_available():
            raise unittest.SkipTest("PPU is required")
        from sglang.srt.utils.device import get_device_sm, is_sail

        if not is_sail() or get_device_sm() < 89:
            raise unittest.SkipTest("SAIL SM89+ is required")
        import triton

        from sglang.kernels.ops.embeddings import engram_gate, engram_gather
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cls.torch = torch
        cls.triton = triton
        cls.engram_gate = engram_gate
        cls.engram_gather = engram_gather
        cls.mhc = mhc
        cls.eps = 1e-6
        cls.clamp = 1e-6

    def setUp(self):
        super().setUp()
        self.torch.manual_seed(20261220)

    def published_server_context(self):
        from sglang.srt.runtime_context import get_context

        return get_context().override_server_args(model_path="dummy")

    def make_inputs(
        self,
        t,
        hc,
        d,
        *,
        shared=True,
        ids_mode=None,
        weight_dtype=None,
    ):
        torch = self.torch
        dtype = torch.bfloat16
        x = torch.randn((t, hc, d), device="cuda", dtype=dtype)
        y = torch.randn((t, d), device="cuda", dtype=dtype)
        shared_out = torch.randn((t, d), device="cuda", dtype=dtype) if shared else None
        post_mix = torch.rand((t, hc), device="cuda", dtype=torch.float32) * 2.0
        comb = torch.rand((t, hc, hc), device="cuda", dtype=torch.float32)
        comb = comb / comb.sum(-2, keepdim=True).clamp_min(1e-6)
        kv = torch.randn((t, (hc + 1) * d), device="cuda", dtype=dtype)
        weight_dtype = weight_dtype or dtype
        qw = torch.randn((hc, d), device="cuda", dtype=weight_dtype)
        kw = torch.randn((hc, d), device="cuda", dtype=weight_dtype)
        ids = None
        image_id = None
        if ids_mode is not None:
            self.assertIn(ids_mode, ("int32", "int64"))
            ids_dtype = torch.int32 if ids_mode == "int32" else torch.int64
            ids = torch.randint(0, 5, (t,), device="cuda", dtype=ids_dtype)
            image_id = 2
            if t:
                ids[0] = image_id
            if t > 1:
                ids[1] = 0
        return x, y, shared_out, post_mix, comb, kv, qw, kw, ids, image_id

    def gate_reference(self, x, kv, qw, kw, eps, clamp, ids=None, image_id=None):
        torch = self.torch
        t, hc, d = x.shape
        if t == 0:
            return torch.empty_like(x)
        key, value = kv.split([hc * d, d], dim=-1)
        key = key.float().view(t, hc, d)
        value = value.float()
        weight = qw.float() * kw.float()
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(-1) + eps) * torch.rsqrt(
            key.square().mean(-1) + eps
        )
        dot = (xf * weight * key).sum(-1) * rstd * (float(d) ** -0.5)
        gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(clamp).sqrt(), dot))
        out = (xf + gate.unsqueeze(-1) * value.unsqueeze(-2)).to(x.dtype)
        if ids is not None:
            out = torch.where((ids == image_id)[:, None, None], x, out)
        return out

    def post_reference(
        self,
        x,
        y,
        shared,
        post_mix,
        comb,
        kv,
        qw,
        kw,
        eps,
        clamp,
        ids=None,
        image_id=None,
    ):
        torch = self.torch
        t, hc, d = x.shape
        if t == 0:
            return torch.empty_like(x)
        if shared is None:
            yf = y.float()
        else:
            yf = (y.float() + shared.float()).to(torch.bfloat16).float()
        acc = post_mix.float().unsqueeze(-1) * yf.unsqueeze(1)
        acc = acc + torch.einsum("tjh,tjc->thc", comb.float(), x.float())
        residual = acc.to(torch.bfloat16)
        return self.gate_reference(residual, kv, qw, kw, eps, clamp, ids, image_id)

    def separate_post_gate(
        self,
        x,
        y,
        shared,
        post_mix,
        comb,
        kv,
        qw,
        kw,
        ids=None,
        image_id=None,
    ):
        t, hc, d = x.shape
        cfg = self.mhc.HcConfig(
            mult=hc,
            sinkhorn_iters=0,
            eps=0.0,
            rms_eps=0.0,
            hidden=d,
            pre_from_prev=False,
            cp_prefill=False,
        )
        y_total = y if shared is None else y + shared
        residual = self.mhc.post(cfg, y_total, x, post_mix, comb)
        return self.engram_gate.fused_engram_gate(
            residual, kv, qw, kw, self.eps, self.clamp, ids, image_id
        )

    def triton_gate_reference(self, x, kv, qw, kw, eps, clamp, ids=None, image_id=None):
        torch = self.torch
        t, hc, d = x.shape
        out = torch.empty_like(x)
        if t == 0:
            return out
        self.engram_gate._engram_gate_kernel[(t * hc,)](
            x,
            kv,
            qw,
            kw,
            ids,
            out,
            image_id,
            d,
            hc,
            eps,
            clamp,
            self.triton.next_power_of_2(d),
            ids is not None,
            num_warps=4,
            enable_fp_fusion=False,
        )
        return out

    def assert_close(self, got, want, *, rel_tol=5e-4, max_abs=0.0625):
        torch = self.torch
        self.assertEqual(got.shape, want.shape)
        self.assertEqual(got.dtype, want.dtype)
        self.assertTrue(torch.isfinite(got).all().item())
        diff = (got.float() - want.float()).abs()
        rel = (diff.norm() / want.float().norm().clamp_min(1e-12)).item()
        self.assertLess(rel, rel_tol, f"rel_l2={rel:.3e}")
        if max_abs is not None:
            self.assertLessEqual(
                diff.max().item(), max_abs, f"max_abs={diff.max().item():.6g}"
            )

    def test_fused_engram_gate_matches_reference(self):
        gate = self.engram_gate
        for t, hc, d, ids_mode in (
            (17, 2, 256, None),
            (129, 4, 512, "int32"),
            (65, 4, 512, "int64"),
            (33, 8, 128, "int32"),
        ):
            with self.subTest(t=t, hc=hc, d=d, ids=ids_mode):
                x, _, _, _, _, kv, qw, kw, ids, image_id = self.make_inputs(
                    t, hc, d, ids_mode=ids_mode
                )
                original = gate._engram_gate_sail_module
                with patch.object(
                    gate, "_engram_gate_sail_module", wraps=original
                ) as spy:
                    out = gate.fused_engram_gate(
                        x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                    )
                self.assertGreaterEqual(spy.call_count, 1)
                ref = self.gate_reference(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                self.assert_close(out, ref)

        x, _, _, _, _, kv, qw, kw, ids, image_id = self.make_inputs(
            33, 4, 256, ids_mode="int32"
        )
        sail_out = gate.fused_engram_gate(
            x, kv, qw, kw, self.eps, self.clamp, ids, image_id
        )
        triton_out = self.triton_gate_reference(
            x, kv, qw, kw, self.eps, self.clamp, ids, image_id
        )
        self.assert_close(sail_out, triton_out)

    def test_fused_engram_post_gate_matches_separate_post_and_gate(self):
        gate = self.engram_gate
        for t, hc, d, with_shared, ids_mode in (
            (17, 4, 512, True, "int32"),
            (33, 2, 128, False, None),
        ):
            with self.subTest(t=t, hc=hc, d=d, shared=with_shared, ids=ids_mode):
                args = self.make_inputs(t, hc, d, shared=with_shared, ids_mode=ids_mode)
                x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                original = gate._engram_post_gate_sail_module
                with patch.object(
                    gate, "_engram_post_gate_sail_module", wraps=original
                ) as spy:
                    out = gate.fused_engram_post_gate(
                        x,
                        y,
                        shared,
                        post_mix,
                        comb,
                        kv,
                        qw,
                        kw,
                        self.eps,
                        self.clamp,
                        ids,
                        image_id,
                    )
                self.assertGreaterEqual(spy.call_count, 1)
                self.assertTrue(gate.engram_post_gate_available(x, y, shared))
                with self.published_server_context():
                    separate = self.separate_post_gate(
                        x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id
                    )
                self.assert_close(out, separate)
                ref = self.post_reference(
                    x,
                    y,
                    shared,
                    post_mix,
                    comb,
                    kv,
                    qw,
                    kw,
                    self.eps,
                    self.clamp,
                    ids,
                    image_id,
                )
                self.assert_close(out, ref)

        for t, hc, d, with_shared, ids_mode in (
            (1, 1, 64, True, None),
            (33, 2, 128, False, "int64"),
            (17, 4, 512, True, None),
            (9, 8, 64, True, "int32"),
            (7, 3, 256, False, "int64"),
        ):
            with self.subTest(
                t=t, hc=hc, d=d, shared=with_shared, ids=ids_mode, ref="torch"
            ):
                args = self.make_inputs(t, hc, d, shared=with_shared, ids_mode=ids_mode)
                x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                self.assertTrue(gate.engram_post_gate_available(x, y, shared))
                out = gate.fused_engram_post_gate(
                    x,
                    y,
                    shared,
                    post_mix,
                    comb,
                    kv,
                    qw,
                    kw,
                    self.eps,
                    self.clamp,
                    ids,
                    image_id,
                )
                ref = self.post_reference(
                    x,
                    y,
                    shared,
                    post_mix,
                    comb,
                    kv,
                    qw,
                    kw,
                    self.eps,
                    self.clamp,
                    ids,
                    image_id,
                )
                self.assert_close(out, ref)

    def test_empty_batch(self):
        torch = self.torch
        gate = self.engram_gate
        for with_shared in (False, True):
            with self.subTest(shared=with_shared):
                t, hc, d = 0, 4, 256
                args = self.make_inputs(t, hc, d, shared=with_shared, ids_mode="int32")
                x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                out_gate = gate.fused_engram_gate(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                self.assertEqual(out_gate.shape, x.shape)
                self.assertEqual(out_gate.dtype, torch.bfloat16)
                out_post = gate.fused_engram_post_gate(
                    x,
                    y,
                    shared,
                    post_mix,
                    comb,
                    kv,
                    qw,
                    kw,
                    self.eps,
                    self.clamp,
                    ids,
                    image_id,
                )
                self.assertEqual(out_post.shape, x.shape)
                self.assertEqual(out_post.dtype, torch.bfloat16)

    def test_unaligned_bf16_views_fall_back(self):
        torch = self.torch
        gate = self.engram_gate
        t, hc, d = 33, 4, 256
        x, _, _, _, _, kv, qw, kw, ids, image_id = self.make_inputs(
            t, hc, d, ids_mode="int32"
        )

        storage = torch.randn(t * hc * d + 1, device="cuda", dtype=torch.bfloat16)
        x_unaligned = storage[1:].view(t, hc, d)
        self.assertTrue(x_unaligned.is_contiguous())
        self.assertNotEqual(x_unaligned.data_ptr() % 16, 0)
        with patch.object(
            gate,
            "_engram_gate_sail_module",
            side_effect=AssertionError("SAIL gate must not run"),
        ):
            out = gate.fused_engram_gate(
                x_unaligned, kv, qw, kw, self.eps, self.clamp, ids, image_id
            )
        ref = self.gate_reference(
            x_unaligned, kv, qw, kw, self.eps, self.clamp, ids, image_id
        )
        self.assert_close(out, ref)

        y_storage = torch.randn(t * d + 1, device="cuda", dtype=torch.bfloat16)
        y_unaligned = y_storage[1:].view(t, d)
        self.assertTrue(y_unaligned.is_contiguous())
        self.assertNotEqual(y_unaligned.data_ptr() % 16, 0)
        shared = torch.randn(t, d, device="cuda", dtype=torch.bfloat16)
        post_mix = torch.rand((t, hc), device="cuda", dtype=torch.float32)
        comb = torch.rand((t, hc, hc), device="cuda", dtype=torch.float32)
        comb = comb / comb.sum(-2, keepdim=True).clamp_min(1e-6)
        with patch.object(
            gate,
            "_engram_post_gate_sail_module",
            side_effect=AssertionError("SAIL post-gate must not run"),
        ):
            out = gate.fused_engram_post_gate(
                x,
                y_unaligned,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                image_id,
            )
        ref = self.post_reference(
            x,
            y_unaligned,
            shared,
            post_mix,
            comb,
            kv,
            qw,
            kw,
            self.eps,
            self.clamp,
            ids,
            image_id,
        )
        self.assert_close(out, ref)

    def test_fp32_weight_fallback(self):
        torch = self.torch
        gate = self.engram_gate
        for hc in (2, 4):
            for with_shared in (False, True):
                with self.subTest(hc=hc, shared=with_shared):
                    t, d = 17, 128
                    args = self.make_inputs(
                        t,
                        hc,
                        d,
                        shared=with_shared,
                        ids_mode="int32",
                        weight_dtype=torch.float32,
                    )
                    x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                    with (
                        patch.object(
                            gate,
                            "_engram_gate_sail_module",
                            side_effect=AssertionError("SAIL gate must not run"),
                        ),
                        patch.object(
                            gate,
                            "_engram_post_gate_sail_module",
                            side_effect=AssertionError("SAIL post-gate must not run"),
                        ),
                    ):
                        out_gate = gate.fused_engram_gate(
                            x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                        )
                        out_post = gate.fused_engram_post_gate(
                            x,
                            y,
                            shared,
                            post_mix,
                            comb,
                            kv,
                            qw,
                            kw,
                            self.eps,
                            self.clamp,
                            ids,
                            image_id,
                        )
                    ref_gate = self.gate_reference(
                        x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                    )
                    self.assert_close(out_gate, ref_gate, max_abs=0.125)
                    ref_post = self.post_reference(
                        x,
                        y,
                        shared,
                        post_mix,
                        comb,
                        kv,
                        qw,
                        kw,
                        self.eps,
                        self.clamp,
                        ids,
                        image_id,
                    )
                    self.assert_close(out_post, ref_post, max_abs=0.125)

    def test_growing_shapes_expand_dynamic_smem(self):
        gate = self.engram_gate
        t, hc = 2, 4
        original_gate = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original_gate) as spy:
            for d in (128, 6400, 8192):
                x, _, _, _, _, kv, qw, kw, ids, image_id = self.make_inputs(
                    t, hc, d, ids_mode="int32"
                )
                out = gate.fused_engram_gate(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                ref = self.gate_reference(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                self.assert_close(out, ref)
        self.assertGreaterEqual(spy.call_count, 3)

        t = 2
        original_post = gate._engram_post_gate_sail_module
        with patch.object(
            gate, "_engram_post_gate_sail_module", wraps=original_post
        ) as spy:
            for hc in range(1, 9):
                large_d = ((25000 // hc + 7) // 8) * 8
                for d in (64, large_d):
                    args = self.make_inputs(t, hc, d, shared=True, ids_mode=None)
                    x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                    out = gate.fused_engram_post_gate(
                        x,
                        y,
                        shared,
                        post_mix,
                        comb,
                        kv,
                        qw,
                        kw,
                        self.eps,
                        self.clamp,
                        ids,
                        image_id,
                    )
                    ref = self.post_reference(
                        x,
                        y,
                        shared,
                        post_mix,
                        comb,
                        kv,
                        qw,
                        kw,
                        self.eps,
                        self.clamp,
                        ids,
                        image_id,
                    )
                    self.assert_close(out, ref)
        self.assertGreaterEqual(spy.call_count, 16)

    def test_post_gate_env_switch_disables_fusion(self):
        from sglang.srt.environ import envs

        gate = self.engram_gate
        t, hc, d = 17, 4, 512
        args = self.make_inputs(t, hc, d, shared=True, ids_mode="int32")
        x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
        with envs.SGLANG_OPT_SAIL_ENGRAM_POST_GATE.override(True):
            self.assertTrue(gate.engram_post_gate_available(x, y, shared))
        with envs.SGLANG_OPT_SAIL_ENGRAM_POST_GATE.override(False):
            self.assertFalse(gate.engram_post_gate_available(x, y, shared))
            with patch.object(
                gate,
                "_engram_post_gate_sail_module",
                side_effect=AssertionError("SAIL post-gate must not run"),
            ):
                out = gate.fused_engram_post_gate(
                    x,
                    y,
                    shared,
                    post_mix,
                    comb,
                    kv,
                    qw,
                    kw,
                    self.eps,
                    self.clamp,
                    ids,
                    image_id,
                )
            ref = self.post_reference(
                x,
                y,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                image_id,
            )
            self.assert_close(out, ref)
            with self.published_server_context():
                separate = self.separate_post_gate(
                    x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id
                )
            self.assert_close(out, separate)

    def test_singleton_stride_views_use_sail(self):
        torch = self.torch
        gate = self.engram_gate
        hc, d = 4, 256
        dtype = torch.bfloat16
        x = torch.randn(1, 2 * hc, d, device="cuda", dtype=dtype)[:, :hc]
        kv = torch.randn(1, 2 * (hc + 1) * d, device="cuda", dtype=dtype)[
            :, : (hc + 1) * d
        ]
        y = torch.randn(1, 2 * d, device="cuda", dtype=dtype)[:, :d]
        shared = torch.randn(1, 2 * d, device="cuda", dtype=dtype)[:, :d]
        post_mix = torch.rand(1, 2 * hc, device="cuda", dtype=torch.float32)[:, :hc]
        comb = torch.rand(1, 2 * hc, hc, device="cuda", dtype=torch.float32)[:, :hc]
        qw = torch.randn(hc, d, device="cuda", dtype=dtype)
        kw = torch.randn(hc, d, device="cuda", dtype=dtype)
        ids = torch.zeros(1, device="cuda", dtype=torch.int32)
        for tensor in (x, kv, y, shared, post_mix, comb):
            self.assertTrue(tensor.is_contiguous())
        self.assertNotEqual(x.stride(0), hc * d)
        original_gate = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original_gate) as spy:
            out = gate.fused_engram_gate(x, kv, qw, kw, self.eps, self.clamp, ids, 2)
        self.assertGreaterEqual(spy.call_count, 1)
        self.assert_close(
            out, self.gate_reference(x, kv, qw, kw, self.eps, self.clamp, ids, 2)
        )
        original_post = gate._engram_post_gate_sail_module
        with patch.object(
            gate, "_engram_post_gate_sail_module", wraps=original_post
        ) as spy:
            out = gate.fused_engram_post_gate(
                x,
                y,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                2,
            )
        self.assertGreaterEqual(spy.call_count, 1)
        self.assert_close(
            out,
            self.post_reference(
                x, y, shared, post_mix, comb, kv, qw, kw, self.eps, self.clamp, ids, 2
            ),
        )

        # hc == 1: singleton middle dimensions may carry arbitrary strides.
        t, hc, d = 5, 1, 128
        x = torch.randn(t, hc, d, device="cuda", dtype=dtype).as_strided(
            (t, hc, d), (d, 999, 1)
        )
        qw = torch.randn(hc, d, device="cuda", dtype=dtype).as_strided(
            (hc, d), (777, 1)
        )
        kw = torch.randn(hc, d, device="cuda", dtype=dtype).as_strided(
            (hc, d), (777, 1)
        )
        kv = torch.randn(t, (hc + 1) * d, device="cuda", dtype=dtype)
        y = torch.randn(t, d, device="cuda", dtype=dtype)
        shared = torch.randn(t, d, device="cuda", dtype=dtype)
        post_mix = torch.rand(t, hc, device="cuda", dtype=torch.float32).as_strided(
            (t, hc), (hc, 555)
        )
        comb = torch.rand(t, hc, hc, device="cuda", dtype=torch.float32).as_strided(
            (t, hc, hc), (hc * hc, 333, 222)
        )
        ids = torch.randint(0, 5, (t,), device="cuda", dtype=torch.int32)
        ids[0] = 2
        for tensor in (x, qw, kw, post_mix, comb):
            self.assertTrue(tensor.is_contiguous())
        original_gate = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original_gate) as spy:
            out = gate.fused_engram_gate(x, kv, qw, kw, self.eps, self.clamp, ids, 2)
        self.assertGreaterEqual(spy.call_count, 1)
        self.assert_close(
            out, self.gate_reference(x, kv, qw, kw, self.eps, self.clamp, ids, 2)
        )
        original_post = gate._engram_post_gate_sail_module
        with patch.object(
            gate, "_engram_post_gate_sail_module", wraps=original_post
        ) as spy:
            out = gate.fused_engram_post_gate(
                x,
                y,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                2,
            )
        self.assertGreaterEqual(spy.call_count, 1)
        self.assert_close(
            out,
            self.post_reference(
                x, y, shared, post_mix, comb, kv, qw, kw, self.eps, self.clamp, ids, 2
            ),
        )

    def test_strided_fallback_operands_are_normalized(self):
        torch = self.torch
        gate = self.engram_gate
        t, hc, d = 9, 2, 128
        args = self.make_inputs(t, hc, d, shared=True, ids_mode="int32")
        x, y, shared, post_mix, comb, _, _, _, ids, image_id = args
        kv = torch.randn(t, 2 * (hc + 1) * d, device="cuda", dtype=torch.bfloat16)[
            :, ::2
        ]
        qw = torch.randn(hc, 2 * d, device="cuda", dtype=torch.bfloat16)[:, ::2]
        kw = torch.randn(hc, 2 * d, device="cuda", dtype=torch.bfloat16)[:, ::2]
        ids = ids.repeat_interleave(2)[::2]
        for tensor in (kv, qw, kw, ids):
            self.assertFalse(tensor.is_contiguous())
        with patch.object(
            gate,
            "_engram_post_gate_sail_module",
            side_effect=AssertionError("SAIL post-gate must not run"),
        ):
            out = gate.fused_engram_post_gate(
                x,
                y,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                image_id,
            )
        ref = self.post_reference(
            x,
            y,
            shared,
            post_mix,
            comb,
            kv,
            qw,
            kw,
            self.eps,
            self.clamp,
            ids,
            image_id,
        )
        self.assert_close(out, ref)

        # A strided id row must mask the right tokens on both gate routes.
        for weight_dtype, max_abs in ((torch.bfloat16, 0.0625), (torch.float32, 0.125)):
            with self.subTest(weight_dtype=weight_dtype):
                args = self.make_inputs(
                    t, hc, d, ids_mode="int64", weight_dtype=weight_dtype
                )
                x, _, _, _, _, kv, qw, kw, ids, image_id = args
                ids = ids.repeat_interleave(2)[::2]
                self.assertFalse(ids.is_contiguous())
                out = gate.fused_engram_gate(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                ref = self.gate_reference(
                    x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                )
                self.assert_close(out, ref, max_abs=max_abs)

    def test_post_gate_fallback_without_runtime_context(self):
        from sglang.srt.runtime_context import get_parallel

        gate = self.engram_gate
        # No server context is published for this test; the declined-fusion
        # fallback must not read one.
        with self.assertRaises((ValueError, RuntimeError, AttributeError)):
            get_parallel().cp_strategy
        t, hc, d = 7, 2, 128
        args = self.make_inputs(
            t, hc, d, shared=True, ids_mode="int32", weight_dtype=self.torch.float32
        )
        x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
        with patch.object(
            gate,
            "_engram_post_gate_sail_module",
            side_effect=AssertionError("SAIL post-gate must not run"),
        ):
            out = gate.fused_engram_post_gate(
                x,
                y,
                shared,
                post_mix,
                comb,
                kv,
                qw,
                kw,
                self.eps,
                self.clamp,
                ids,
                image_id,
            )
        ref = self.post_reference(
            x,
            y,
            shared,
            post_mix,
            comb,
            kv,
            qw,
            kw,
            self.eps,
            self.clamp,
            ids,
            image_id,
        )
        self.assert_close(out, ref, max_abs=0.125)

    def test_engram_gather_rows_per_program_is_32(self):
        self.assertEqual(self.engram_gather._gather_rows_per_program(), 32)


if __name__ == "__main__":
    unittest.main()

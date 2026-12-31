"""PPU numerical and dispatch acceptance tests for the SAIL Engram gate kernels.

The fused gate and fused post+shared+gate kernels run on SAIL SM89+; other
platforms keep the Triton gate and the separate mHC post. This covers both
kernels against their reference paths, including shared-expert output, image
token masks, empty batches, unaligned views, singleton-stride contiguous views,
strided fallback operands, FP32 weights, growing shapes with dynamic shared
memory opt-in, the post-gate feature switch, a declined-fusion fallback
without a published server context, NaN-key/weight parity with the torch
reference, cancellation-order parity of the declined-fusion fallback, gate
FMA-contraction cancellation parity against the non-fused Triton reference, and
32-row vs 1-row MXFP4 gather bit parity for ragged batches and out-of-shard
ids.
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

    def assert_nan_parity(self, got, want):
        torch = self.torch
        got_nan = torch.isnan(got)
        self.assertTrue(torch.equal(got_nan, torch.isnan(want)))
        self.assertTrue(got_nan.any().item(), "expected NaN rows in the output")
        finite = ~got_nan
        self.assertTrue(torch.isfinite(want[finite]).all().item())
        diff = (got[finite].float() - want[finite].float()).abs()
        self.assertLessEqual(
            diff.max().item(), 0.0625, f"max_abs={diff.max().item():.6g}"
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

    def test_large_image_id_masking_is_exact(self):
        torch = self.torch
        gate = self.engram_gate
        # 2**53 + 1 rounds to 2**53 in float64; the launcher must carry the
        # image id as int64 so only the exact row keeps its residual.
        image_id = 2**53 + 1
        neighbor = 2**53
        t, hc, d = 9, 4, 256
        x, y, shared, post_mix, comb, kv, qw, kw, _, _ = self.make_inputs(
            t, hc, d, shared=True, ids_mode="int64"
        )
        ids = torch.full((t,), neighbor, device="cuda", dtype=torch.int64)
        ids[0] = image_id
        ids[1] = neighbor
        ids[2] = image_id + 2
        kept = ids == image_id

        original = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original) as spy:
            out = gate.fused_engram_gate(
                x, kv, qw, kw, self.eps, self.clamp, ids, image_id
            )
        self.assertGreaterEqual(spy.call_count, 1)
        ref = self.gate_reference(x, kv, qw, kw, self.eps, self.clamp, ids, image_id)
        self.assert_close(out, ref)
        # The exact-id row keeps x bit for bit; the 2**53 neighbor is gated.
        self.assertTrue(
            torch.equal(out[kept].view(torch.int16), x[kept].view(torch.int16))
        )
        self.assertFalse(
            torch.equal(out[~kept].view(torch.int16), x[~kept].view(torch.int16))
        )

        yf = (y.float() + shared.float()).to(torch.bfloat16).float()
        acc = post_mix.float().unsqueeze(-1) * yf.unsqueeze(1)
        acc = acc + torch.einsum("tjh,tjc->thc", comb.float(), x.float())
        residual = acc.to(torch.bfloat16)
        original = gate._engram_post_gate_sail_module
        with patch.object(gate, "_engram_post_gate_sail_module", wraps=original) as spy:
            post_out = gate.fused_engram_post_gate(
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
        post_ref = self.post_reference(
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
        self.assert_close(post_out, post_ref)
        self.assertTrue(
            torch.equal(
                post_out[kept].view(torch.int16), residual[kept].view(torch.int16)
            )
        )
        self.assertFalse(
            torch.equal(
                post_out[~kept].view(torch.int16), residual[~kept].view(torch.int16)
            )
        )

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
        with envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True):
            self.assertTrue(gate.engram_post_gate_available(x, y, shared))
        with envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(False):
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

    def test_nan_key_and_weight_parity(self):
        torch = self.torch
        gate = self.engram_gate
        t, hc, d = 5, 2, 128
        for target in ("key", "q_weight"):
            with self.subTest(target=target):
                args = self.make_inputs(t, hc, d, shared=True, ids_mode="int32")
                x, y, shared, post_mix, comb, kv, qw, kw, ids, image_id = args
                ids[2] = 0  # the NaN-key token must be unmasked
                if target == "key":
                    kv[2, : hc * d] = float("nan")
                else:
                    qw[1, :] = float("nan")
                original_gate = gate._engram_gate_sail_module
                with patch.object(
                    gate, "_engram_gate_sail_module", wraps=original_gate
                ) as spy:
                    out = gate.fused_engram_gate(
                        x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                    )
                self.assertGreaterEqual(spy.call_count, 1)
                self.assert_nan_parity(
                    out,
                    self.gate_reference(
                        x, kv, qw, kw, self.eps, self.clamp, ids, image_id
                    ),
                )
                # The masked token keeps x even with a NaN key or weight.
                self.assertTrue(torch.isfinite(out[0]).all().item())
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
                        image_id,
                    )
                self.assertGreaterEqual(spy.call_count, 1)
                self.assert_nan_parity(
                    out,
                    self.post_reference(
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
                    ),
                )
                self.assertTrue(torch.isfinite(out[0]).all().item())

    def test_post_gate_cancellation_matches_sequential_accumulation(self):
        torch = self.torch
        gate = self.engram_gate
        t, hc, d = 1, 2, 64
        x = torch.ones(t, hc, d, device="cuda", dtype=torch.bfloat16)
        y = torch.full((t, d), 2.0**24, device="cuda", dtype=torch.bfloat16)
        post_mix = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.float32)
        comb = torch.tensor(
            [[[1.0, 0.0], [-(2.0**24), 1.0]]], device="cuda", dtype=torch.float32
        )
        kv = torch.zeros(t, (hc + 1) * d, device="cuda", dtype=torch.bfloat16)
        # Stream 0 is 2^24 + 1 - 2^24: sequential FP32 rounds 2^24 + 1 back to
        # 2^24 and cancels to 0, while summing the streams first would give 1.
        # Zero kv leaves the gate adding nothing, so the output is the post.
        for weight_dtype in (torch.bfloat16, torch.float32):
            with self.subTest(weight_dtype=weight_dtype):
                qw = torch.zeros(hc, d, device="cuda", dtype=weight_dtype)
                kw = torch.zeros(hc, d, device="cuda", dtype=weight_dtype)
                if weight_dtype == torch.bfloat16:
                    original_post = gate._engram_post_gate_sail_module
                    guard = patch.object(
                        gate, "_engram_post_gate_sail_module", wraps=original_post
                    )
                else:
                    guard = patch.object(
                        gate,
                        "_engram_post_gate_sail_module",
                        side_effect=AssertionError("SAIL post-gate must not run"),
                    )
                with guard as spy:
                    out = gate.fused_engram_post_gate(
                        x, y, None, post_mix, comb, kv, qw, kw, self.eps, self.clamp
                    )
                if weight_dtype == torch.bfloat16:
                    self.assertGreaterEqual(spy.call_count, 1)
                self.assertTrue(
                    torch.equal(out[0, 0], torch.zeros_like(out[0, 0])),
                    "sequential FP32 accumulation must cancel stream 0 to 0",
                )
                self.assertTrue(torch.equal(out[0, 1], torch.ones_like(out[0, 1])))

    def test_gate_fma_contraction_matches_non_fused_reference(self):
        torch = self.torch
        gate = self.engram_gate
        # D=8, u=129/128 (exact in bf16). x=(-u,u,0,...), key=(u,u,0,...),
        # both weights u*2^20, value=1. The two dot-product terms are equal and
        # opposite: non-contracted rounding cancels them to 0 (gate=0.5 with
        # clamp=0), while FMA contraction keeps a residual that drives the gate
        # to ~1.0. The zero-x output elements expose the gate value directly.
        t, hc, d = 1, 1, 8
        u = 129.0 / 128.0
        clamp = 0.0
        x = torch.zeros(t, hc, d, device="cuda", dtype=torch.bfloat16)
        x[0, 0, 0] = -u
        x[0, 0, 1] = u
        kv = torch.zeros(t, (hc + 1) * d, device="cuda", dtype=torch.bfloat16)
        kv[0, 0] = u
        kv[0, 1] = u
        kv[0, hc * d :] = 1.0
        w = u * (2.0**20)
        qw = torch.full((hc, d), w, device="cuda", dtype=torch.bfloat16)
        kw = torch.full((hc, d), w, device="cuda", dtype=torch.bfloat16)
        half = torch.full((d - 2,), 0.5, device="cuda", dtype=torch.bfloat16)

        original_gate = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original_gate) as spy:
            out = gate.fused_engram_gate(x, kv, qw, kw, self.eps, clamp)
        self.assertGreaterEqual(spy.call_count, 1)
        ref = self.gate_reference(x, kv, qw, kw, self.eps, clamp)
        triton_out = self.triton_gate_reference(x, kv, qw, kw, self.eps, clamp)
        self.assert_close(out, ref)
        self.assert_close(out, triton_out)
        self.assertTrue(
            torch.equal(out[0, 0, 2:], half),
            "non-contracted gate must cancel to 0.5, not the contracted ~1.0",
        )

        # post_mix=0 and comb=identity make the post residual equal x, so the
        # fused post+gate sees the same cancellation pattern in its gate pass.
        y = torch.zeros(t, d, device="cuda", dtype=torch.bfloat16)
        post_mix = torch.zeros(t, hc, device="cuda", dtype=torch.float32)
        comb = torch.ones(t, hc, hc, device="cuda", dtype=torch.float32)
        original_post = gate._engram_post_gate_sail_module
        with patch.object(
            gate, "_engram_post_gate_sail_module", wraps=original_post
        ) as spy:
            post_out = gate.fused_engram_post_gate(
                x, y, None, post_mix, comb, kv, qw, kw, self.eps, clamp
            )
        self.assertGreaterEqual(spy.call_count, 1)
        post_ref = self.post_reference(
            x, y, None, post_mix, comb, kv, qw, kw, self.eps, clamp
        )
        self.assert_close(post_out, post_ref)
        self.assert_close(post_out, ref)
        self.assertTrue(
            torch.equal(post_out[0, 0, 2:], half),
            "fused post+gate must cancel to 0.5, not the contracted ~1.0",
        )

    def test_gate_small_term_cancellation_reduction_order(self):
        """Regression for the reviewer's small-term-cancellation repro.

        T=HC=1, D=5120, eps=clamp=1e-6. x/key are 1 at [0,1,4]; q_weight is
        [8192,1,-8192], k_weight [8192,1,8192], value=1. The three dot-product
        terms are 2^26, 1, -2^26. A thread-local sequential FP32 sum rounds
        2^26+1 back to 2^26 and cancels to 0 (gate 0.5); an order that cancels
        the large terms before adding the 1 keeps dot=1 (gate ~0.9921875).

        Measured on SAIL SM89+: all four routes -- the SAIL gate, the fused
        post+gate (post_mix=0, comb=I), the Triton fallback, and the device
        torch reference -- return gate 0.5 on this input, so the sequential
        rounding is shared, not a SAIL regression. Assert SAIL == Triton
        bit for bit, post+gate == gate, and the reviewer's torch bound.
        """
        torch = self.torch
        gate = self.engram_gate
        t, hc, d = 1, 1, 5120
        bf = torch.bfloat16
        x = torch.zeros(t, hc, d, device="cuda", dtype=bf)
        kv = torch.zeros(t, (hc + 1) * d, device="cuda", dtype=bf)
        qw = torch.zeros(hc, d, device="cuda", dtype=bf)
        kw = torch.zeros(hc, d, device="cuda", dtype=bf)
        for i in (0, 1, 4):
            x[0, 0, i] = 1.0
            kv[0, i] = 1.0
        qw[0, 0], qw[0, 1], qw[0, 4] = 8192.0, 1.0, -8192.0
        kw[0, 0], kw[0, 1], kw[0, 4] = 8192.0, 1.0, 8192.0
        kv[0, hc * d :] = 1.0

        original_gate = gate._engram_gate_sail_module
        with patch.object(gate, "_engram_gate_sail_module", wraps=original_gate) as spy:
            sail = gate.fused_engram_gate(x, kv, qw, kw, self.eps, self.clamp)
        self.assertGreaterEqual(spy.call_count, 1)
        triton = self.triton_gate_reference(x, kv, qw, kw, self.eps, self.clamp)
        ref = self.gate_reference(x, kv, qw, kw, self.eps, self.clamp)

        # post_mix=0, comb=I make the post residual equal x, so the fused
        # post+gate runs the identical gate reduction pass.
        y = torch.zeros(t, d, device="cuda", dtype=bf)
        post_mix = torch.zeros(t, hc, device="cuda", dtype=torch.float32)
        comb = torch.ones(t, hc, hc, device="cuda", dtype=torch.float32)
        original_post = gate._engram_post_gate_sail_module
        with patch.object(
            gate, "_engram_post_gate_sail_module", wraps=original_post
        ) as spy:
            post = gate.fused_engram_post_gate(
                x, y, None, post_mix, comb, kv, qw, kw, self.eps, self.clamp
            )
        self.assertGreaterEqual(spy.call_count, 1)

        # Production invariant: the SAIL gate matches the Triton fallback it
        # replaces bit for bit, and the fused post+gate matches the gate.
        self.assertTrue(
            torch.equal(sail.view(torch.int16), triton.view(torch.int16)),
            "SAIL gate must match the Triton fallback on the cancellation case",
        )
        self.assertTrue(
            torch.equal(post.view(torch.int16), sail.view(torch.int16)),
            "fused post+gate (post_mix=0, comb=I) must match the standalone gate",
        )

        # All four routes share the sequential rounding on this input (gate
        # 0.5), so the reviewer's torch bound holds with zero gap.
        gap = (sail.float() - ref.float()).abs().max().item()
        self.assertLessEqual(gap, 0.0625)
        self.assertLessEqual((post.float() - ref.float()).abs().max().item(), 0.0625)

    def test_engram_gather_32_row_matches_one_row(self):
        torch = self.torch
        gather = self.engram_gather
        self.assertEqual(gather._gather_rows_per_program(), 32)
        dim, block, rows = 256, 32, 1024
        packed = torch.randint(
            0, 256, (rows, dim // 2), device="cuda", dtype=torch.uint8
        )
        packed[:2] = torch.arange(256, dtype=torch.uint8, device="cuda").view(
            2, dim // 2
        )
        exps = torch.randint(
            120, 135, (rows, dim // block), device="cuda", dtype=torch.uint8
        )
        row_lo, row_hi = 3000, 3000 + rows
        gen = torch.Generator(device="cuda").manual_seed(1)

        def run(rows_per_program, table, mxfp4, ids, sort_ids):
            out = torch.full(
                (ids.numel(), dim), float("nan"), dtype=torch.bfloat16, device="cuda"
            )
            with patch.object(
                gather, "_gather_rows_per_program", return_value=rows_per_program
            ):
                gather.engram_gather(
                    weight_ptr=table.data_ptr(),
                    scale_ptr=exps.data_ptr(),
                    ids=ids,
                    out=out,
                    dim=dim,
                    block_size=block,
                    row_lo=row_lo,
                    row_hi=row_hi,
                    sort_ids=sort_ids,
                    mxfp4=mxfp4,
                )
            return out

        # SM89+ batches 32 rows for both decode paths: the packed MXFP4 nibble
        # path and the widened E4M3 table (float8e4nv loads), so compare each
        # against the forced 1-row selection.
        tables = (
            ("mxfp4", packed, True),
            ("e4m3", gather.unpack_mxfp4_rows(packed), False),
        )
        for table_name, table, mxfp4 in tables:
            for sort_ids in (False, True):
                for n in (1, 31, 32, 33, 65, 1000, 4099):
                    with self.subTest(table=table_name, sort_ids=sort_ids, n=n):
                        # About a quarter of the ids fall in this shard, as under
                        # 4-way DP; the first entries probe both shard edges.
                        ids = torch.randint(
                            0, 4 * rows, (n,), device="cuda", generator=gen
                        ) + (row_lo - rows)
                        ids[0] = row_lo - 1
                        if n > 1:
                            ids[1] = row_hi
                        if n > 2:
                            ids[2] = row_lo
                        if n > 3:
                            ids[3] = row_hi - 1
                        out32 = run(32, table, mxfp4, ids, sort_ids)
                        out1 = run(1, table, mxfp4, ids, sort_ids)
                        self.assertTrue(
                            torch.equal(out32.view(torch.int16), out1.view(torch.int16))
                        )
                        outside = (ids < row_lo) | (ids >= row_hi)
                        self.assertTrue(
                            torch.equal(
                                out32[outside], torch.zeros_like(out32[outside])
                            )
                        )

    def test_materialize_engram_real_handoff_fuses_and_consumes_once(self):
        torch = self.torch
        from types import SimpleNamespace
        from unittest.mock import Mock

        from sglang.srt.environ import envs
        from sglang.srt.layers import engram as engram_mod
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.models import deepseek_v4_boundary as boundary

        gate = self.engram_gate
        t, hc, d = 5, 2, 64
        x, y, shared, post_mix, comb, kv, qw, kw, _, _ = self.make_inputs(
            t, hc, d, shared=False, ids_mode=None
        )
        ids = torch.arange(t, device="cuda", dtype=torch.int32)
        pre = torch.randn(t, hc, device="cuda", dtype=torch.float32)
        triplet = (pre, post_mix, comb)
        cfg = self.mhc.HcConfig(
            mult=hc,
            sinkhorn_iters=0,
            eps=0.0,
            rms_eps=0.0,
            hidden=d,
            pre_from_prev=True,
            cp_prefill=False,
        )

        # A real Engram whose table lookup and WKV projection are fixed tensors,
        # so the materialize_engram -> Engram.forward gate handoff is what runs.
        n_cols = 3
        emb = torch.randn(t, n_cols, d, device="cuda", dtype=torch.bfloat16)
        hash_ids = torch.zeros(t, n_cols, device="cuda", dtype=torch.int64)
        engram = engram_mod.Engram.__new__(engram_mod.Engram)
        torch.nn.Module.__init__(engram)
        engram.layer_hash_index = 0
        engram.image_token_id = None
        engram.eps = self.eps
        engram.clamp_value = self.clamp
        engram.q_weight = qw
        engram.k_weight = kw
        engram.embed = Mock(return_value=emb)
        engram.embed.staged_by_scheduler = False
        engram.wkv = Mock(return_value=(kv, None))

        layer = SimpleNamespace(
            boundary_pre_from_prev=True,
            boundary_mhc_fusions=True,
            ffn_hc=SimpleNamespace(cfg=cfg),
        )
        batch = SimpleNamespace(
            forward_batch_id=1, residual_stream=None, engram_staged_rows=None
        )
        state = SimpleNamespace(
            streams=x, stats=triplet, stats_stream=None, batch=batch
        )
        stream = ResidualStream(state)
        batch.residual_stream = stream
        update = boundary.HcUpdate(layer, False)
        hidden = stream.record(y, update)
        pending = stream.pending

        sail_post = gate._engram_post_gate_sail_module
        with (
            self.published_server_context(),
            envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            envs.SGLANG_SAIL_OPT_DSV41_ENGRAM_BF16_DEEPGEMM.override(False),
            patch.object(
                engram_mod,
                "fused_engram_post_gate",
                wraps=engram_mod.fused_engram_post_gate,
            ) as fused_spy,
            patch.object(
                engram_mod, "engram_gate", wraps=engram_mod.engram_gate
            ) as gate_spy,
            patch.object(
                gate, "_engram_post_gate_sail_module", wraps=sail_post
            ) as kernel_spy,
        ):
            fused_state = boundary.materialize_engram(
                hidden, batch, engram=engram, hash_ids=hash_ids, input_ids=ids
            )
        # Fusion really dispatched through the SAIL post+gate kernel: not the
        # separate gate, and not the eager post fallback.
        self.assertIsNotNone(fused_state)
        fused_spy.assert_called_once()
        gate_spy.assert_not_called()
        self.assertGreaterEqual(kernel_spy.call_count, 1)
        # The pending residual update was consumed exactly once.
        self.assertIsNone(stream.pending)
        self.assertIsNone(pending.value)
        self.assertIsNone(pending.update)
        self.assertIs(stream.residual, fused_state)

        # The regular materialize-then-Engram path through the same real forward.
        with (
            self.published_server_context(),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            envs.SGLANG_SAIL_OPT_DSV41_ENGRAM_BF16_DEEPGEMM.override(False),
            patch.object(
                engram_mod,
                "fused_engram_post_gate",
                wraps=engram_mod.fused_engram_post_gate,
            ) as fused_spy2,
            patch.object(
                engram_mod, "engram_gate", wraps=engram_mod.engram_gate
            ) as gate_spy2,
        ):
            regular_residual = self.mhc.post(cfg, y, x, post_mix, comb)
            regular_out = engram(regular_residual, hash_ids, None, input_ids=ids)
        gate_spy2.assert_called_once()
        fused_spy2.assert_not_called()
        self.assert_close(fused_state.residual, regular_out)

    def test_materialize_engram_deferred_shared_reaches_fused_gate(self):
        # The deferred shared add rides materialize_engram into the fused kernel
        # itself, so the kernel must add it with the same bf16 rounding as the
        # separate post+gate sequence, without pre-adding or copying the rows.
        torch = self.torch
        from types import SimpleNamespace
        from unittest.mock import Mock

        from sglang.srt.environ import envs
        from sglang.srt.layers import engram as engram_mod
        from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
        from sglang.srt.layers.moe.mega_moe import DeferredSharedOutput
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.models import deepseek_v4_boundary as boundary

        gate = self.engram_gate
        t, hc, d = 5, 2, 64
        x, y, shared, post_mix, comb, kv, qw, kw, _, _ = self.make_inputs(
            t, hc, d, shared=True, ids_mode=None
        )
        original_y, original_shared = y.clone(), shared.clone()
        ids = torch.arange(t, device="cuda", dtype=torch.int32)
        pre = torch.randn(t, hc, device="cuda", dtype=torch.float32)
        triplet = (pre, post_mix, comb)
        cfg = self.mhc.HcConfig(
            mult=hc,
            sinkhorn_iters=0,
            eps=0.0,
            rms_eps=0.0,
            hidden=d,
            pre_from_prev=True,
            cp_prefill=False,
        )

        n_cols = 3
        emb = torch.randn(t, n_cols, d, device="cuda", dtype=torch.bfloat16)
        hash_ids = torch.zeros(t, n_cols, device="cuda", dtype=torch.int64)
        engram = engram_mod.Engram.__new__(engram_mod.Engram)
        torch.nn.Module.__init__(engram)
        engram.layer_hash_index = 0
        engram.image_token_id = None
        engram.eps = self.eps
        engram.clamp_value = self.clamp
        engram.q_weight = qw
        engram.k_weight = kw
        engram.embed = Mock(return_value=emb)
        engram.embed.staged_by_scheduler = False
        engram.wkv = Mock(return_value=(kv, None))

        layer = SimpleNamespace(
            boundary_pre_from_prev=True,
            boundary_mhc_fusions=True,
            ffn_hc=SimpleNamespace(cfg=cfg),
        )
        batch = SimpleNamespace(
            forward_batch_id=1, residual_stream=None, engram_staged_rows=None
        )
        state = SimpleNamespace(
            streams=x, stats=triplet, stats_stream=None, batch=batch
        )
        stream = ResidualStream(state)
        batch.residual_stream = stream
        update = boundary.HcUpdate(layer, False)
        hidden = stream.record(DeferredSharedOutput(y, shared), update)
        pending = stream.pending

        sail_post = gate._engram_post_gate_sail_module
        with (
            self.published_server_context(),
            envs.SGLANG_SAIL_OPT_ENGRAM_POST_GATE.override(True),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
            envs.SGLANG_SAIL_OPT_DSV41_ENGRAM_BF16_DEEPGEMM.override(False),
            patch.object(
                boundary, "get_moe_a2a_backend", return_value=MoeA2ABackend.MEGAMOE
            ),
            patch.object(
                engram_mod,
                "fused_engram_post_gate",
                wraps=engram_mod.fused_engram_post_gate,
            ) as fused_spy,
            patch.object(
                engram_mod, "engram_gate", wraps=engram_mod.engram_gate
            ) as gate_spy,
            patch.object(
                gate, "_engram_post_gate_sail_module", wraps=sail_post
            ) as kernel_spy,
        ):
            fused_state = boundary.materialize_engram(
                hidden, batch, engram=engram, hash_ids=hash_ids, input_ids=ids
            )
        self.assertIsNotNone(fused_state)
        fused_spy.assert_called_once()
        gate_spy.assert_not_called()
        self.assertGreaterEqual(kernel_spy.call_count, 1)
        # Both original tensors reach the fused op untouched: y is not pre-added
        # and shared is handed over as its own operand, not folded away.
        self.assertIs(fused_spy.call_args.args[1], y)
        self.assertIs(fused_spy.call_args.args[2], shared)
        self.assertTrue(torch.equal(y, original_y))
        self.assertTrue(torch.equal(shared, original_shared))
        self.assertIsNone(stream.pending)
        self.assertIsNone(pending.value)
        self.assertIsNone(pending.update)
        self.assertIs(stream.residual, fused_state)

        with (
            self.published_server_context(),
            envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(True),
        ):
            # image_token_id is None, so the gate sees no ids on either path.
            expected = self.separate_post_gate(x, y, shared, post_mix, comb, kv, qw, kw)
        self.assert_close(fused_state.residual, expected)


if __name__ == "__main__":
    unittest.main()

"""PPU numerical and CUDA Graph acceptance for the remaining mHC fusion work.

Run on PPU SM80+ (M890P, SM89). Three checks:

1. The SAIL SM89 fused split-K/Sinkhorn path (``hc_mix_stats_sinkhorn``) is as
   accurate as the explicit ``hc_mix_stats`` + ``hc_split_sinkhorn`` split at the
   192/256-row decode shapes that the fast path now serves.
2. That fused path replays bit-for-bit under a CUDA Graph with changed input.
3. When the decode/verify seam gate from PR #629 is present, a draft-style
   boundary fuses in TARGET_VERIFY mode even with ``extend=False``. This case is
   skipped on a tree without that gate, so the test is meaningful only once the
   change is stacked on #629.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=300, suite="extra-test-1-gpu-ppu")

MHC = (
    Path(__file__).resolve().parents[4] / "python/sglang/srt/models/deepseek_v4_mhc.py"
)


def _seam_gate_present():
    """True when _post_fusion admits decode/verify without requiring next.extend."""
    tree = ast.parse(MHC.read_text(encoding="utf-8"))
    fusion = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_post_fusion"
    )
    for node in ast.walk(fusion):
        if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
            for value in node.values:
                if (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Name)
                    and value.func.id == "can_use_mega_mhc_decode"
                ):
                    return True
    return False


SEAM_GATE = _seam_gate_present()


class _PPUSailBase(CustomTestCase):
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
        from sglang.srt.environ import envs
        from sglang.srt.models import deepseek_v4_mhc as mhc

        cls.torch = torch
        cls.mhc = mhc
        cls.envs = envs

    def setUp(self):
        super().setUp()
        from sglang.srt.runtime_context import get_context

        context = get_context().override_server_args(model_path="dummy")
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)


class TestSailFusedStatsPPU(_PPUSailBase):
    def make_hc(self, rows, hidden=5120):
        torch = self.torch
        mhc = self.mhc
        torch.manual_seed(20261204)
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        cfg = mhc.HcConfig(4, 10, 1e-6, 1e-6, hidden, True, False)
        norm = SimpleNamespace(
            weight=rand((hidden,)).bfloat16(),
            variance_epsilon=1e-6,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        hc = mhc.HcSubLayer(
            cfg, rand((24, 4 * hidden)) * 0.02, rand((3,)) * 0.1, rand((24,)), norm
        )
        x = rand((rows, 4, hidden)).bfloat16()
        return hc, x

    def fused(self, hc, x):
        # SAIL SM89 dispatches to hc_mix_stats_sinkhorn for every row count.
        return self.mhc._mix_stats_impl(hc, x)

    def split(self, hc, x):
        from sglang.kernels.ops.layernorm.mhc import (
            hc_mix_stats,
            hc_split_sinkhorn,
        )

        cfg = hc.cfg
        mixes = hc_mix_stats(x.flatten(1), hc.fn, cfg.rms_eps).unsqueeze(1)
        pre, post, comb = hc_split_sinkhorn(
            mixes, hc.scale, hc.base, cfg.mult, cfg.sinkhorn_iters, cfg.eps
        )
        return pre.squeeze(1), post.squeeze(1), comb.squeeze(1)

    def reference(self, hc, x):
        torch = self.torch
        cfg = hc.cfg
        flat = x.flatten(1).float()
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            mixes = flat @ hc.fn.T
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old
        mixes *= torch.rsqrt(flat.square().mean(1, keepdim=True) + cfg.rms_eps)
        scales = torch.cat(
            [hc.scale[0].expand(4), hc.scale[1].expand(4), hc.scale[2].expand(16)]
        )
        mixes = mixes * scales + hc.base
        pre = mixes[:, :4].sigmoid() + 1e-6
        post = mixes[:, 4:8].sigmoid() * 2
        comb = mixes[:, 8:].reshape(-1, 4, 4).softmax(-1) + 1e-6
        comb /= comb.sum(-2, keepdim=True) + 1e-6
        for _ in range(9):
            comb /= comb.sum(-1, keepdim=True) + 1e-6
            comb /= comb.sum(-2, keepdim=True) + 1e-6
        return pre, post, comb

    def rel_sq(self, got, want):
        got, want = got.double(), want.double()
        return (
            (got - want).square().sum()
            / (got.square() + want.square()).sum().clamp_min(1e-30)
        ).item()

    def test_fused_matches_split_and_reference_at_192_256(self):
        torch = self.torch
        with torch.no_grad():
            for rows in (192, 256):
                with self.subTest(rows=rows):
                    hc, x = self.make_hc(rows)
                    ref = self.reference(hc, x)
                    fused = self.fused(hc, x)
                    split = self.split(hc, x)
                    for name, f, s, r in zip(
                        ("pre", "post", "comb"), fused, split, ref
                    ):
                        self.assertEqual(f.shape, r.shape)
                        self.assertFalse(torch.isnan(f).any().item(), (name, rows))
                        fe = self.rel_sq(f, r)
                        se = self.rel_sq(s, r)
                        # Fused must stay as accurate as the explicit split path.
                        self.assertLessEqual(
                            fe, max(3.0 * se, 5e-5), (name, rows, fe, se)
                        )

    def test_fused_replays_under_cuda_graph(self):
        torch = self.torch
        hc, x = self.make_hc(256)
        with torch.no_grad():
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.fused(hc, x)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = self.fused(hc, x)
            for factor in (1.0, 0.5, -0.75):
                x.mul_(factor)
                graph.replay()
                torch.cuda.synchronize()
                eager = self.fused(hc, x)
                for got, want in zip(captured, eager, strict=True):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)


class TestDraftBoundarySeam(_PPUSailBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        try:
            from sglang.kernels.ops.layernorm.mhc_mega import can_use_mega_mhc_decode
        except ImportError:
            raise unittest.SkipTest("mega_mhc adapter unavailable")
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: True,
                is_target_verify=lambda: False,
                is_extend_without_speculative=lambda: False,
            )
        )
        with cls.envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
            if not can_use_mega_mhc_decode(batch):
                raise unittest.SkipTest("compatible JIT DeepGEMM MegaMHC is required")
        cls.batch = batch

    @unittest.skipUnless(SEAM_GATE, "requires the PR #629 decode/verify seam gate")
    def test_target_verify_boundary_fuses_without_extend(self):
        torch = self.torch
        mhc = self.mhc
        torch.manual_seed(42808)
        hidden = 5120
        rows = 192
        rand = lambda shape: torch.randn(shape, device="cuda", dtype=torch.float32)
        x = rand((rows, hidden)).bfloat16()
        residual = rand((rows, 4, hidden)).bfloat16()
        pre = rand((rows, 4)).sigmoid()
        post = rand((rows, 4)).sigmoid() * 2
        comb = rand((rows, 4, 4)).softmax(-1)
        fn = rand((24, 4 * hidden)) * 0.02
        scale = rand((3,)) * 0.1
        base = rand((24,))
        weight = rand((hidden,)).bfloat16()
        cfg = mhc.HcConfig(4, 10, 1e-6, 1e-6, hidden, True, False)
        norm = SimpleNamespace(
            weight=weight,
            variance_epsilon=1e-6,
            cast_x_before_out_mul=False,
            variance_size_override=None,
        )
        hc = mhc.HcSubLayer(cfg, fn, scale, base, norm)
        # extend=False models the draft seam seen in TARGET_VERIFY/DECODE.
        boundary = mhc.make_boundary(norm, accepts_mxfp8=False, hc=hc, extend=False)
        # A real TARGET_VERIFY batch is not a decode batch; setting is_decode to
        # False makes the test take the verify branch of the seam gate instead of
        # being short-circuited by can_use_mega_mhc_decode()'s decode predicate.
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_decode=lambda: False,
                is_target_verify=lambda: True,
                is_extend_without_speculative=lambda: False,
            )
        )
        with torch.no_grad(), self.envs.SGLANG_OPT_DSV41_MEGA_MHC_DECODE.override(True):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    mhc._post_fusion(
                        hc, x, residual, (pre, post, comb), boundary, batch
                    )
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = mhc._post_fusion(
                    hc, x, residual, (pre, post, comb), boundary, batch
                )
            self.assertIsInstance(result.input, mhc.HcNormed, "seam must fuse")
            self.assertIsNotNone(result.stats, "fused seam must supply next stats")
            for factor in (1.0, 0.5, -0.75):
                x.mul_(factor)
                graph.replay()
                torch.cuda.synchronize()
                # The captured state must follow the new input, so compare every
                # replayed tensor against a fresh eager run on the same input.
                eager = mhc._post_fusion(
                    hc, x, residual, (pre, post, comb), boundary, batch
                )
                self.assertIsInstance(eager.input, mhc.HcNormed)
                self.assertIsNotNone(eager.stats)
                torch.testing.assert_close(
                    result.streams, eager.streams, rtol=0, atol=0, msg="residual"
                )
                torch.testing.assert_close(
                    result.input.rows, eager.input.rows, rtol=0, atol=0, msg="normed"
                )
                for name, got, want in zip(
                    ("pre", "post", "comb"), result.stats, eager.stats, strict=True
                ):
                    torch.testing.assert_close(
                        got, want, rtol=0, atol=0, msg=f"stats.{name}"
                    )


if __name__ == "__main__":
    unittest.main()

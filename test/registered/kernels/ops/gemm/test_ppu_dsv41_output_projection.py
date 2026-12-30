"""Check row-scale rounding, barrier reuse and per-stream workspace ownership."""

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.layers import ppu_dsv41_output_projection as fused
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=100, suite="extra-test-1-gpu-ppu")


@unittest.skipUnless(is_sail(), "requires PPU cooperative Triton launch")
class TestPPUOutputProjection(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(732)
        raw_a = torch.randn((8192, 4096), device="cuda", dtype=torch.bfloat16) * 0.01
        a, sa = sglang_per_token_quant_fp8(raw_a)
        cls.a, cls.sa = a.view(8, 1024, 4096), sa.view(8, 1024)
        raw_b = torch.randn((5120, 8192), device="cuda", dtype=torch.bfloat16) * 0.01
        cls.b, cls.sb = sglang_per_token_quant_fp8(raw_b)

    @classmethod
    def tearDownClass(cls):
        for name in ("a", "sa", "b", "sb"):
            if hasattr(cls, name):
                delattr(cls, name)
        torch.cuda.empty_cache()

    def make_attn(self):
        return SimpleNamespace(
            attn_tp_size=1,
            wo_b=SimpleNamespace(
                weight=self.b.t(), weight_scale=self.sb, input_scale=None, bias=None
            ),
        )

    @torch.inference_mode()
    def test_changing_inputs_graph_replay_and_weight_reuse(self):
        import deep_gemm

        attn = self.make_attn()
        packed_identity = None
        with envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.override(True):
            for m in (1, 8, 24, 32):
                raw = torch.randn((m * 8, 4096), device="cuda", dtype=torch.bfloat16)
                x, sx = sglang_per_token_quant_fp8(raw)
                x, sx = x.view(m, 8, 4096), sx.view(m, 8)
                x0, sx0 = x.clone(), sx.clone()
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.stream(stream):
                    fused.try_project(attn, x, sx, self.a, self.sa)
                    with torch.cuda.graph(graph, stream=stream):
                        value = fused.try_project(attn, x, sx, self.a, self.sa)
                torch.cuda.synchronize()
                packed = tuple(t.data_ptr() for t in attn._ppu_fused_wo_cache["packed"])
                if packed_identity is None:
                    packed_identity = packed
                self.assertEqual(packed, packed_identity)
                work = attn._ppu_fused_wo_cache["workspaces"][(stream.cuda_stream, m)]
                mid = torch.empty((m, 8, 1024), device="cuda", dtype=torch.bfloat16)
                expected = torch.empty((m, 5120), device="cuda", dtype=torch.bfloat16)
                for step in range(48):
                    sx.copy_(sx0 * (0.25 * (1 + step % 7)))
                    if step % 3 == 0:
                        sx[step % m].zero_()
                    x.copy_((x0.float() * (-1 if step % 2 else 1)).to(x.dtype))
                    graph.replay()
                    deep_gemm.fp8_einsum(
                        "bhr,hdr->bhd",
                        (x, sx[:, :, None]),
                        (self.a, self.sa[:, :, None]),
                        mid,
                        recipe=(1, 1, 4096),
                    )
                    q, sf = sglang_per_token_quant_fp8(mid.flatten(1))
                    deep_gemm.fp8_gemm_nt(
                        (q, sf), (self.b, self.sb), expected, recipe=(1, 1, 8192)
                    )
                    torch.cuda.synchronize()
                    self.assertEqual(work[3][-1].item(), 0)
                    self.assertEqual(work[-1].count_nonzero().item(), 0)
                    self.assertTrue(torch.isfinite(value.tensor).all().item())
                    relative_l2 = (
                        value.tensor.float() - expected.float()
                    ).norm() / expected.float().norm().clamp_min(1e-12)
                    self.assertLess(relative_l2.item(), 0.005)
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]
                ) as prof:
                    for _ in range(3):
                        graph.replay()
                    torch.cuda.synchronize()
                kernels = [
                    e.name
                    for e in prof.events()
                    if e.device_type == torch.autograd.DeviceType.CUDA
                ]
                self.assertEqual(len(kernels), 3)
                self.assertTrue(all("_fused_balast" in name for name in kernels))

    @torch.inference_mode()
    def test_opt_in_shape_guards_and_reload_rejection(self):
        attn = self.make_attn()
        x = torch.zeros((33, 8, 4096), device="cuda", dtype=torch.float8_e4m3fn)
        sx = torch.ones((33, 8), device="cuda")
        with envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.override(False):
            self.assertIsNone(fused.try_project(attn, x[:8], sx[:8], self.a, self.sa))
        with envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.override(True):
            self.assertIsNone(fused.try_project(attn, x, sx, self.a, self.sa))
            attn.attn_tp_size = 2
            self.assertIsNone(fused.try_project(attn, x[:8], sx[:8], self.a, self.sa))
            attn.attn_tp_size = 1
            self.assertIsNotNone(
                fused.try_project(attn, x[:8], sx[:8], self.a, self.sa)
            )
            torch.cuda.synchronize()
            self.assertIsNone(
                fused.try_project(attn, x[:8], sx[:8], self.a.clone(), self.sa)
            )
            with torch.inference_mode(False):
                reloaded = self.a.clone()
            with self.assertRaisesRegex(RuntimeError, "online weight reload"):
                fused.try_project(attn, x[:8], sx[:8], reloaded, self.sa)


if __name__ == "__main__":
    unittest.main()

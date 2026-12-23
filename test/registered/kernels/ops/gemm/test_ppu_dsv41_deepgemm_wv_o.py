"""Check the opt-in Wv/O adapter on PPU."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8
from sglang.srt.environ import envs
from sglang.srt.layers import ppu_dsv41_deepgemm_wv_o as fused
from sglang.srt.layers import ppu_dsv41_output_projection as small
from sglang.srt.utils.device import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


class TestNativeWvODispatch(CustomTestCase):
    def test_priority_and_fallback(self):
        args = tuple(object() for _ in range(5))
        wide_output = fused.ProjectedOutput(object())
        small_output = fused.ProjectedOutput(object())
        for wide_flag, small_flag, wide_eligible, small_eligible, expected in (
            (False, False, True, True, None),
            (True, True, True, True, wide_output),
            (True, True, False, True, small_output),
            (True, True, False, False, None),
            (False, True, True, True, small_output),
            (True, False, False, True, None),
        ):
            with (
                self.subTest(wide=wide_flag, small=small_flag, wide_eligible=wide_eligible),
                envs.SGLANG_OPT_PPU_DSV41_DEEPGEMM_WV_O.override(wide_flag),
                envs.SGLANG_OPT_PPU_DSV41_FUSED_OUTPUT_PROJECTION.override(small_flag),
                patch.object(fused, "try_project", return_value=wide_output if wide_eligible else None) as wide_call,
                patch.object(small, "try_project", return_value=small_output if small_eligible else None) as small_call,
            ):
                self.assertIs(fused.try_project_native(*args), expected)
                self.assertEqual(wide_call.call_count, int(wide_flag))
                self.assertEqual(
                    small_call.call_count,
                    int(small_flag and not (wide_flag and wide_eligible)),
                )


@unittest.skipUnless(is_sail(), "requires PPU")
class TestDeepGemmWvO(CustomTestCase):
    @torch.inference_mode()
    def test_guards_and_graph_replay(self):
        import deep_gemm

        if fused.get_platform().device_sm != 89:
            self.skipTest("requires PPU1.5")

        def quant(rows, cols):
            src = torch.randn((rows, cols), device="cuda", dtype=torch.bfloat16)
            return sglang_per_token_quant_fp8(src * 0.01)

        m = 8
        a, sa = quant(8192, 4096)
        a, sa = a.view(8, 1024, 4096), sa.view(8, 1024, 1)
        b, sb = quant(5120, 8192)
        x, sx = quant(m * 8, 4096)
        x, sx = x.view(m, 8, 4096), sx.view(m, 8)
        attn = SimpleNamespace(
            attn_tp_size=1,
            wo_b=SimpleNamespace(weight=b.t(), weight_scale=sb, input_scale=None),
        )
        with patch.object(deep_gemm, "experimental", None, create=True):
            self.assertIsNone(fused.try_project(attn, x, sx, a, sa))
        api = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)
        if not callable(api):
            self.skipTest("requires DeepGEMM's experimental Wv/O operator")
        attn.attn_tp_size = 2
        self.assertIsNone(fused.try_project(attn, x, sx, a, sa))
        attn.attn_tp_size = 1
        self.assertIsNone(fused.try_project(attn, x, sx.half(), a, sa))

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            self.assertIsInstance(
                fused.try_project(attn, x, sx, a, sa), fused.ProjectedOutput
            )
            with torch.cuda.graph(graph, stream=stream):
                value = fused.try_project(attn, x, sx, a, sa)
        torch.cuda.current_stream().wait_stream(stream)
        expected = torch.empty_like(value.tensor)
        mid = torch.empty((m, 8, 1024), device="cuda", dtype=torch.bfloat16)
        for factor in (1.0, 0.5, 4.0):
            sx.mul_(factor)
            graph.replay()
            eager = fused.try_project(attn, x, sx, a, sa).tensor
            self.assertTrue(
                torch.equal(value.tensor.view(torch.uint8), eager.view(torch.uint8))
            )
            deep_gemm.fp8_einsum(
                "bhr,hdr->bhd", (x, sx.unsqueeze(-1)), (a, sa), mid, recipe=(1, 1, 4096)
            )
            values = mid.flatten(1).float()
            sf = (values.abs().amax(dim=1, keepdim=True).cpu().double() / 448).float()
            inverse = torch.where(sf != 0, sf.double().reciprocal().float(), 0)
            q = (values * inverse.to(values.device)).clamp(-448, 448).to(x.dtype)
            deep_gemm.fp8_gemm_nt(
                (q, sf.to(q.device)), (b, sb), expected, recipe=(1, 1, 8192)
            )
            rel_l2 = (value.tensor.float() - expected.float()).norm()
            rel_l2 /= expected.float().norm().clamp_min(1e-12)
            self.assertLess(rel_l2.item(), 0.005)


if __name__ == "__main__":
    unittest.main()

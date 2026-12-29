import unittest
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=45, suite="extra-test-1-gpu-ppu")


class TestDeepSeekV41DeepGemmProjectionsPPU(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from sglang.srt.utils.device import get_device_sm, is_sail

        if not torch.cuda.is_available() or not is_sail() or get_device_sm() != 89:
            raise unittest.SkipTest("requires a SAIL SM89 device")
        cls.torch = torch
        cls.device = torch.device("cuda")

    def projection(self, name):
        try:
            import deep_gemm
        except ImportError:
            self.skipTest("DeepGEMM is unavailable")
        projection = getattr(getattr(deep_gemm, "experimental", None), name, None)
        if not callable(projection):
            self.skipTest(f"the DeepGEMM build lacks {name}")
        return projection

    def quantize(self, values):
        scale = values.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 448
        return (values / scale).to(self.torch.float8_e4m3fn), scale

    @staticmethod
    def dequantize(pair):
        return pair[0].float() * pair[1]

    def assert_projection_close(self, actual, expected):
        torch = self.torch
        actual = actual.float().flatten()
        expected = expected.float().flatten()
        cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=0)
        mean_error = (actual - expected).abs().mean() / expected.abs().mean()
        self.assertGreater(cosine.item(), 0.997)
        self.assertLess(mean_error.item(), 0.06)

    def test_qkv_reference_and_paged_slots(self):
        fused_qkv = self.projection("v41f_qkv_lora")
        torch = self.torch
        torch.manual_seed(21403)
        qkv = self.quantize(torch.randn((1792, 5120), device=self.device) * 0.02)
        qb = self.quantize(torch.randn((32768, 1280), device=self.device) * 0.02)
        q_norm = torch.full((1280,), 0.5, dtype=torch.bfloat16, device=self.device)
        kv_norm = torch.ones((512,), dtype=torch.bfloat16, device=self.device)
        cos_sin = torch.zeros((1, 64), dtype=torch.float32, device=self.device)
        cos_sin[:, :32] = 1
        eps = 1e-6

        def rms(values):
            return values * torch.rsqrt(values.square().mean(-1, keepdim=True) + eps)

        for rows in (2, 64):
            with self.subTest(rows=rows):
                pair = self.quantize(torch.randn((rows, 5120), device=self.device))
                q = torch.empty((rows, 32768), dtype=torch.bfloat16, device=self.device)
                cache = torch.full(
                    (3, 64, 1, 528), 71, dtype=torch.uint8, device=self.device
                )
                slots = (
                    2 * torch.arange(rows, device=self.device, dtype=torch.int32) + 1
                ).flip(0)
                slots[0] = -1
                positions = torch.zeros(rows, dtype=torch.int32, device=self.device)
                fused_qkv(
                    pair,
                    qkv,
                    qb,
                    q_norm,
                    kv_norm,
                    positions,
                    cos_sin,
                    slots,
                    q,
                    cache,
                    eps,
                )

                qa_ref, kv_ref = (self.dequantize(pair) @ self.dequantize(qkv).T).split(
                    (1280, 512), dim=-1
                )
                q_ref = (
                    self.dequantize(self.quantize(rms(qa_ref))) @ self.dequantize(qb).T
                )
                self.assert_projection_close(q, q_ref)

                raw = cache.view(-1, 528)
                valid_slots = slots[1:].long()
                live = raw.index_select(0, valid_slots)
                kv_values = (
                    live[:, :512]
                    .contiguous()
                    .view(torch.float8_e4m3fn)
                    .float()
                    .view(-1, 16, 32)
                )
                kv_scales = torch.exp2(live[:, 512:].float() - 127)
                self.assert_projection_close(
                    (kv_values * kv_scales[..., None]).flatten(1), rms(kv_ref[1:])
                )
                untouched = torch.ones(len(raw), dtype=torch.bool, device=self.device)
                untouched[valid_slots] = False
                self.assertTrue(torch.all(raw[untouched] == 71).item())

    def test_wv_o_reference(self):
        fused_wv_o = self.projection("v41f_wv_o_proj")
        torch = self.torch
        torch.manual_seed(33289)
        wv = self.quantize(torch.randn((8, 1024, 4096), device=self.device) * 0.02)
        wo = self.quantize(torch.randn((5120, 8192), device=self.device) * 0.02)
        for rows in (2, 64):
            with self.subTest(rows=rows):
                pair = self.quantize(torch.randn((rows, 8, 4096), device=self.device))
                y = torch.empty((rows, 5120), dtype=torch.bfloat16, device=self.device)
                fused_wv_o(pair, wv, wo, y)
                mid = torch.einsum(
                    "mgk,grk->mgr", self.dequantize(pair), self.dequantize(wv)
                )
                reference = (
                    self.dequantize(self.quantize(mid.flatten(1)))
                    @ self.dequantize(wo).T
                )
                self.assert_projection_close(y, reference)

    def test_tail_direct_output_breakable_graph_rows_and_padding(self):
        fused_wv_o = self.projection("v41f_wv_o_proj")
        from unittest import mock

        import deep_gemm
        import torch.nn.functional as F

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
            BreakableCUDAGraph,
            BreakableCUDAGraphCapture,
        )
        from sglang.srt.models import deepseek_v4
        from sglang.srt.models.deepseek_v4 import MQALayer

        torch = self.torch
        torch.manual_seed(44891)
        wv = self.quantize(torch.randn((8, 1024, 4096), device=self.device) * 0.02)
        wo = self.quantize(torch.randn((5120, 8192), device=self.device) * 0.02)
        wo_bf16 = self.dequantize(wo).to(torch.bfloat16)
        max_rows = 12
        data_pool = torch.randn((max_rows, 8, 4096), device=self.device).to(
            torch.float8_e4m3fn
        )
        scale_pool = torch.rand((max_rows, 8, 1), device=self.device) * 0.01 + 0.01
        backend = SimpleNamespace(
            forward=lambda **kwargs: (
                data_pool[: kwargs["q"].shape[0]],
                scale_pool[: kwargs["q"].shape[0]],
            )
        )

        def make_layer(*, direct):
            class TailProjectionLayer(MQALayer):
                def __init__(self):
                    torch.nn.Module.__init__(self)

            layer = TailProjectionLayer()
            layer.attn_tp_size = 1
            layer._v41f_o_weight = wo if direct else None
            layer.wo_b = SimpleNamespace(deepgemm_mxfp8_input=False)
            layer.mega_wo_a = wv
            layer.mega_wo_a_recipe = (1, 1, 4096)
            layer.n_local_groups = 8
            layer.compress_ratio = 0
            layer.mega_cos_sin_cache = None
            layer.attn_mqa = object()
            layer._v41f_reported = set()
            layer._log_v41f_projection = lambda *a, **k: None
            layer._project_wo_b = lambda o, defer=False: F.linear(
                o.flatten(1).float(), wo_bf16.float()
            ).to(torch.bfloat16)
            return layer

        layer = make_layer(direct=True)
        fallback_layer = make_layer(direct=False)
        query = torch.randn((max_rows, 64, 512), device=self.device).to(torch.bfloat16)
        sink = torch.randn((64,), device=self.device, dtype=torch.float32) * 0.1
        output = torch.zeros((max_rows, 5120), dtype=torch.bfloat16, device=self.device)
        context = SimpleNamespace(
            forward_batch=SimpleNamespace(global_num_token_non_padded_cpu=max_rows)
        )
        graph = BreakableCUDAGraph()
        stream = torch.cuda.Stream()
        fallback = torch.empty_like(output)
        with (
            mock.patch.object(
                deepseek_v4,
                "get_tc_piecewise_forward_context",
                return_value=context,
            ),
            mock.patch.object(deepseek_v4, "get_attn_backend", return_value=backend),
        ):
            with BreakableCUDAGraphCapture(graph, stream=stream):
                deepseek_v4.bcg_deepseek_v4_mega_attention_with_output(
                    layer, query, output, sink
                )
            output_ptr = output.data_ptr()
            for rows in (1, 3, 7, max_rows):
                with self.subTest(rows=rows):
                    context.forward_batch = SimpleNamespace(
                        global_num_token_non_padded_cpu=rows
                    )
                    output.fill_(-7)
                    # A silent _mega_core fallback would still pass the numeric
                    # comparison, so require exactly one real projection call
                    # writing straight into the graph-owned output rows.
                    with mock.patch.object(
                        deep_gemm.experimental, "v41f_wv_o_proj", wraps=fused_wv_o
                    ) as wv_o_spy:
                        graph.replay()
                        torch.cuda.synchronize()
                    self.assertEqual(wv_o_spy.call_count, 1)
                    proj_out = wv_o_spy.call_args.args[3]
                    self.assertEqual(proj_out.data_ptr(), output[:rows].data_ptr())
                    self.assertEqual(tuple(proj_out.shape), (rows, 5120))
                    self.assertEqual(proj_out.dtype, torch.bfloat16)
                    self.assertEqual(output.data_ptr(), output_ptr)
                    if rows < max_rows:
                        self.assertTrue((output[rows:] == 0).all())
                    fallback_layer._mega_core(
                        query[:rows],
                        sink,
                        SimpleNamespace(forward_mode=ForwardMode.EXTEND),
                        backend,
                        out=fallback[:rows],
                    )
                    torch.cuda.synchronize()
                    self.assert_projection_close(output[:rows], fallback[:rows])

    def test_cp_packed_cache_scatter(self):
        torch = self.torch
        from sglang.kernels.ops.attention.dsv4.v41f_swa import store_rank_ordered_rows

        gathered = (
            torch.arange(6 * 528, device=self.device, dtype=torch.int32)
            .to(torch.uint8)
            .view(6, 528)
        )
        slots = torch.tensor([4, 0, 1, 6, 3, -1], device=self.device, dtype=torch.int32)
        indices = torch.tensor([0, 4, 2, 3, 1, 5], device=self.device)
        cache = torch.full((2, 1600), 99, dtype=torch.uint8, device=self.device)
        store_rank_ordered_rows(
            gathered, slots, indices, cache, rank_rows=2, cp_size=3, page_size=3
        )

        expected = torch.full_like(cache, 99)
        expected[1, 528:1056] = gathered[0]
        expected[0, 528:1056] = gathered[2]
        expected[1, :528] = gathered[1]
        torch.testing.assert_close(cache, expected)


if __name__ == "__main__":
    unittest.main()
